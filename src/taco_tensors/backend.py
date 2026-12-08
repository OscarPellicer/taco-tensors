"""Where the reader meets TACO: every call into ``taco`` goes through here.

:class:`taco_tensors.Dataset` needs six things from a container, and nothing
else: its collection document, its metadata levels, which archive each row
belongs to, where each payload's bytes are, the bytes themselves, and a path
GDAL can open them by. A backend provides them. :class:`ForkBackend` does it
with the TACO 0.8 reader (``taco.reader.dataset.Dataset.level``) and by reading
the archives' own tables; :class:`UpstreamBackend` with upstream TACO 4.0.0.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import pyarrow as pa

#: Which partition a TACOCAT row came from (spec 7.5).
SOURCE_COLUMN = "internal:source_file"

#: Which archive a row of a multi-archive read came from.
PART_COLUMN = "source_file"

SAMPLE_LEVEL = "sample"


class Backend(Protocol):
    """What :class:`taco_tensors.Dataset` reads a container through.

    A *part* is one archive (or FOLDER) of the container, named by its file name.
    A sample is addressed as ``(part, local id)``, the id it has inside its part.
    A payload is addressed as ``(part, relative path)``, the path being
    ``<local id>/<leaf>`` as the container's tables store it.
    """

    #: What the dataset was opened from: the catalog, or the first part.
    path: str
    #: Part name -> the archive or folder that holds that part's payloads.
    files: dict[str, str]
    #: The collection document of each part, in part order (one for a catalog).
    documents: list[dict[str, Any]]
    #: True where the rows come from a consolidated TACOCAT.
    is_catalog: bool
    #: The underlying TACO reader, for callers that need more than this API.
    reader: Any

    def level_names(self) -> Sequence[str]:
        """The container's metadata levels, ``"sample"`` first."""

    def level(self, name: str) -> pa.Table:
        """All rows of one metadata level, with ``internal:current_id`` and,
        below the sample, ``internal:parent_id`` and ``internal:relative_path``."""

    def sample_rows(self, table: pa.Table) -> list[tuple[str, int]]:
        """``(part, local id)`` of each row of the sample level."""

    def row_parts(self, table: pa.Table) -> list[str]:
        """The part each row of a level belongs to."""

    def payloads(self) -> dict[str, dict[str, tuple[int, int]]]:
        """Each part's payload paths, mapped to ``(offset, size)``; ``(0, -1)`` for a
        whole file."""

    def read_bytes(self, part: str, relative_path: str, offset: int, size: int) -> bytes:
        """One payload's bytes."""

    def gdal_path(self, part: str, relative_path: str, offset: int, size: int) -> str:
        """A path GDAL opens one payload by."""


def _tacocat(source: str) -> Path | None:
    """The `.tacocat/` directory `source` names, directly or as its dataset directory."""
    path = Path(source)
    for candidate in (path, path / ".tacocat"):
        document = candidate / "COLLECTION.json"
        if candidate.is_dir() and document.is_file() and "taco:sources" in json.loads(document.read_text()):
            return candidate
    return None


class ForkBackend:
    """A container read with TACO 0.8's reader: one archive, the parts of one
    collection, a FOLDER, or a TACOCAT."""

    sample_level = SAMPLE_LEVEL

    def __init__(self, parts: Sequence[str]) -> None:
        from taco.reader.dataset import Dataset as _Reader

        # A TACOCAT (spec 7.5): the `.tacocat/` directory, or the dataset directory
        # holding it. Its consolidated tables are read once, through the catalog,
        # and payloads come from the partitions it names.
        catalog = _tacocat(parts[0]) if len(parts) == 1 else None
        self.catalog = catalog
        self.is_catalog = catalog is not None
        if catalog is not None:
            document = json.loads((catalog / "COLLECTION.json").read_text())
            names = [entry["file"] for entry in document["taco:sources"]["partitions"]]
            self.parts = tuple(str(catalog.parent / name) for name in names)
            self.path = str(catalog)
            self.reader = _Reader(str(catalog))
            self.files = dict(zip(names, self.parts, strict=True))
            self.documents = [document]
            return
        names = [Path(part).name for part in parts]
        if len(set(names)) != len(names):
            raise ValueError(f"parts must have distinct file names, got {names}")
        self.parts = tuple(parts)
        self.path = parts[0]
        self.reader = _Reader(list(parts) if len(parts) > 1 else parts[0])
        self.files = dict(zip(names, parts, strict=True))
        self.documents = []
        for part in parts:
            if Path(part).is_dir():               # a FOLDER container
                self.documents.append(json.loads((Path(part) / "COLLECTION.json").read_text()))
                continue
            with zipfile.ZipFile(part) as archive:
                self.documents.append(json.loads(archive.read("COLLECTION.json")))

    # -- metadata -----------------------------------------------------------
    def level_names(self) -> Sequence[str]:
        return list(self.reader.contract.levels)

    def level(self, name: str) -> pa.Table:
        return self.reader.level(name)

    def sample_rows(self, table: pa.Table) -> list[tuple[str, int]]:
        if self.catalog is not None:
            # A catalog renumbers rows globally but keeps each partition's own
            # relative paths, whose first component is the local sample id.
            return list(zip(table.column(SOURCE_COLUMN).to_pylist(),
                            (int(path.split("/")[0]) for path
                             in table.column("internal:relative_path").to_pylist()),
                            strict=True))
        ids = table.column("internal:current_id").to_pylist()
        if len(self.parts) == 1:
            return [(next(iter(self.files)), int(i)) for i in ids]
        return list(zip(table.column(PART_COLUMN).to_pylist(), (int(i) for i in ids), strict=True))

    def row_parts(self, table: pa.Table) -> list[str]:
        if self.catalog is not None:
            return table.column(SOURCE_COLUMN).to_pylist()
        if len(self.parts) > 1:
            return table.column(PART_COLUMN).to_pylist()
        return [next(iter(self.files))] * table.num_rows

    # -- payloads -----------------------------------------------------------
    def payloads(self) -> dict[str, dict[str, tuple[int, int]]]:
        """Covers every metadata level below `sample`, because a sample may nest: a
        group of files is a row with no byte range of its own, and its members
        are described one level further down."""
        import pyarrow.parquet as pq

        out: dict[str, dict[str, tuple[int, int]]] = {}
        if self.catalog is not None:
            # One read of the consolidated tables, which carry every partition's
            # offsets beside the partition they belong to.
            out = {part: {} for part in self.files}
            for level in sorted(self.catalog.glob("*.parquet")):
                if level.name == "sample.parquet":
                    continue
                table = pq.read_table(level)
                if "internal:offset" not in table.column_names:
                    continue
                for part, relative, offset, size in zip(
                        table.column(SOURCE_COLUMN).to_pylist(),
                        table.column("internal:relative_path").to_pylist(),
                        table.column("internal:offset").to_pylist(),
                        table.column("internal:size").to_pylist(), strict=True):
                    if offset is not None:
                        out[part][relative] = (offset, size)
            return out
        for part, path in self.files.items():
            found = out[part] = {}
            if Path(path).is_dir():
                # A FOLDER container stores no byte ranges: a payload is the file
                # `DATA/<relative_path>` itself (spec 3.2), read whole. The paths come
                # from the metadata, not from stat-ing millions of files.
                for level in sorted((Path(path) / "METADATA").glob("*.parquet")):
                    if level.name == "sample.parquet":
                        continue
                    table = pq.read_table(level, columns=["internal:relative_path"])
                    found.update((relative, (0, -1)) for relative
                                 in table.column("internal:relative_path").to_pylist()
                                 if relative)
                continue
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    if not (name.startswith("METADATA/") and name.endswith(".parquet")):
                        continue
                    if name == "METADATA/sample.parquet":
                        continue
                    table = pq.read_table(io.BytesIO(archive.read(name)))
                    if "internal:offset" not in table.column_names:
                        continue
                    paths = table.column("internal:relative_path").to_pylist()
                    offsets = table.column("internal:offset").to_pylist()
                    sizes = table.column("internal:size").to_pylist()
                    found.update({p: (o, s) for p, o, s in zip(paths, offsets, sizes, strict=True)
                                  if o is not None})
        return out

    def _is_folder(self, part: str) -> bool:
        return Path(self.files[part]).is_dir()

    def holder(self, part: str, relative_path: str) -> str:
        """The file a payload's bytes live in: the archive, or `DATA/<path>` of a folder."""
        if self._is_folder(part):
            return str(Path(self.files[part]) / "DATA" / relative_path)
        return self.files[part]

    def read_bytes(self, part: str, relative_path: str, offset: int, size: int) -> bytes:
        with Path(self.holder(part, relative_path)).open("rb") as handle:
            handle.seek(offset)
            return handle.read(size)          # a folder's payload: offset 0, size -1

    def gdal_path(self, part: str, relative_path: str, offset: int, size: int) -> str:
        if self._is_folder(part):
            return self.holder(part, relative_path)
        return f"/vsisubfile/{offset}_{size},{self.files[part]}"


class UpstreamBackend:
    """A TACO 4.0.0 container read with upstream TACO (``taco-eo`` 0.17): one ZIP or
    FOLDER, the ZIP partitions of one collection, or a TACOCAT. Its levels are
    ``samples``, ``sample`` and ``sample/<folder>``.

    Upstream numbers the rows of several partitions, and of a TACOCAT, globally;
    :meth:`level` turns ``internal:current_id`` and ``internal:parent_id`` back into
    each partition's own, which is what its payload paths (``<id>/<leaf>``) use.

    Rumi payloads keep their header in the level's ``rumi:header`` column; it is
    collected here so a payload is decoded without reading the file twice.
    """

    sample_level = "samples"

    def __init__(self, parts: Sequence[str]) -> None:
        import taco

        catalog = _tacocat(str(parts[0])) if len(parts) == 1 else None
        self.catalog = catalog
        self.is_catalog = catalog is not None
        if catalog is not None:
            document = json.loads((catalog / "COLLECTION.json").read_text())
            names = [entry["file"] for entry in document["taco:sources"]["partitions"]]
            self.parts = tuple(str(catalog.parent / name) for name in names)
            self.path = str(catalog)
            self.files = dict(zip(names, self.parts, strict=True))
            self.documents = [document]
            self.reader = taco.open_dataset(str(catalog))
            self._source = "internal:source_file"
        else:
            names = [Path(part).name for part in parts]
            if len(set(names)) != len(names):
                raise ValueError(f"parts must have distinct file names, got {names}")
            self.parts = tuple(str(part) for part in parts)
            self.path = self.parts[0]
            self.files = dict(zip(names, self.parts, strict=True))
            self.documents = [_document(part) for part in self.parts]
            self.reader = taco.open_dataset(list(self.parts) if len(self.parts) > 1 else self.parts[0])
            self._source = "source_file" if len(self.parts) > 1 else None
        #: Per (part, Rumi payload), its header.
        self.headers: dict[tuple[str, str], bytes] = {}
        #: Per (part, Rumi payload), the nodata each source file (each Cube frame) tagged.
        self.nodata: dict[tuple[str, str], list[float | None]] = {}

    def level_names(self) -> Sequence[str]:
        return list(self.documents[0]["taco:metadata"])

    def level(self, name: str) -> pa.Table:
        table = self.reader.sql(f'SELECT * FROM "{name}" ORDER BY "internal:current_id"')
        if self._source is None:
            return table
        # Partitions keep their order and their rows', so a partition's own id is
        # the global one less the global id of its first row, in this level and in
        # the parent level.
        table = self._local(table, "internal:current_id", table)
        if "internal:parent_id" in table.column_names:
            parent = "samples" if name == "sample" else name.rsplit("/", 1)[0]
            parents = self.reader.sql(f'SELECT "internal:current_id", "{self._source}" FROM "{parent}"')
            table = self._local(table, "internal:parent_id", parents)
        return table

    def _local(self, table: pa.Table, column: str, reference: pa.Table) -> pa.Table:
        first: dict[str, int] = {}
        for part, row in zip(reference.column(self._source).to_pylist(),
                             reference.column("internal:current_id").to_pylist(), strict=True):
            first[part] = min(row, first.get(part, row))
        values = [None if value is None else value - first[part] for part, value
                  in zip(table.column(self._source).to_pylist(), table.column(column).to_pylist(), strict=True)]
        position = table.schema.get_field_index(column)
        return table.set_column(position, table.schema.field(column), pa.array(values, table.column(column).type))

    def _parts_of(self, table: pa.Table) -> list[str]:
        if self._source is None:
            return [next(iter(self.files))] * table.num_rows
        return table.column(self._source).to_pylist()

    def sample_rows(self, table: pa.Table) -> list[tuple[str, int]]:
        return list(zip(self._parts_of(table), (int(i) for i in table.column("internal:current_id").to_pylist()),
                        strict=True))

    def row_parts(self, table: pa.Table) -> list[str]:
        return self._parts_of(table)

    def payloads(self) -> dict[str, dict[str, tuple[int, int]]]:
        found: dict[str, dict[str, tuple[int, int]]] = {part: {} for part in self.files}
        for name in self.level_names():
            if name == self.sample_level:
                continue
            table = self.level(name)
            parts = self._parts_of(table)
            paths = table.column("internal:relative_path").to_pylist()
            if "internal:offset" in table.column_names:
                offsets = table.column("internal:offset").to_pylist()
                sizes = table.column("internal:size").to_pylist()
                for part, path, offset, size in zip(parts, paths, offsets, sizes, strict=True):
                    if offset is not None:
                        found[part][path] = (offset, size)
            else:
                # A FOLDER stores no byte ranges: a payload is `DATA/<path>`, read whole.
                for part, path in zip(parts, paths, strict=True):
                    if path and Path(self.files[part], "DATA", path).is_file():
                        found[part][path] = (0, -1)
            keys = list(zip(parts, paths, strict=True))
            if "rumi:header" in table.column_names:
                self.headers.update(zip(keys, table.column("rumi:header").to_pylist(), strict=True))
            if "tensor:stored_nodata" in table.column_names:
                self.nodata.update(zip(keys, table.column("tensor:stored_nodata").to_pylist(), strict=True))
        return found

    def holder(self, part: str, relative_path: str) -> str:
        if Path(self.files[part]).is_dir():
            return str(Path(self.files[part]) / "DATA" / relative_path)
        return self.files[part]

    def read_bytes(self, part: str, relative_path: str, offset: int, size: int) -> bytes:
        with Path(self.holder(part, relative_path)).open("rb") as handle:
            handle.seek(offset)
            return handle.read(size)

    def gdal_path(self, part: str, relative_path: str, offset: int, size: int) -> str:
        if Path(self.files[part]).is_dir():
            return self.holder(part, relative_path)
        return f"/vsisubfile/{offset}_{size},{self.files[part]}"


def _document(path: str) -> dict[str, Any]:
    """The COLLECTION.json of one archive or folder."""
    if Path(path).is_dir():
        return json.loads((Path(path) / "COLLECTION.json").read_text())
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read("COLLECTION.json"))


def _taco_version(path: str) -> str | None:
    """The `taco:version` of one archive, folder or TACOCAT."""
    try:
        if Path(path).is_dir():
            catalog = _tacocat(path)
            document = (catalog or Path(path)) / "COLLECTION.json"
            return json.loads(document.read_text()).get("taco:version") if document.is_file() else None
        return _document(path).get("taco:version")
    except (OSError, KeyError, zipfile.BadZipFile, json.JSONDecodeError):
        return None


def open_backend(parts: Sequence[str]) -> Backend:
    """The backend for a container named by one path or by its parts: upstream TACO
    for a 4.0.0 container, the TACO 0.8 fork otherwise."""
    if (_taco_version(str(parts[0])) or "").startswith("4."):
        return UpstreamBackend(parts)
    return ForkBackend(parts)


__all__ = ["Backend", "ForkBackend", "UpstreamBackend", "open_backend"]
