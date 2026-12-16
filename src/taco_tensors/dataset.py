"""Read one sample as typed arrays, using the collection's ML contract."""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from .backend import SAMPLE_LEVEL, Backend, open_backend
from .contract import CONTRACT_KEYS, SCHEME_CLASSES, Calibration, MLContract, Variable, VariableKind, contract_key
from .tensor import decode as decode_tensor
from .tensor import is_tensor

DATA_DIR = "DATA"

#: Namespaces a contract's bare column name may be stored under, preferred first.
#: `ds` holds a TACO 4 dataset's own columns.
COLUMN_NAMESPACES = ("tensor", "ml", "ds")

#: `prefix*[a,b].ext`, the spec's declaration of a leaf whose file count varies
#: from sample to sample. The bracket is the permitted RANGE of that count, not
#: a character class.
VARYING_LEAF = re.compile(r"(?P<stem>.*?)\*\[\d+\s*,\s*\d+\](?P<ext>\.[^.]+)")

#: How many numbers make one object, for geometry stored as a flat list.
GEOMETRY_WIDTH = {VariableKind.BBOX_2D: 4, VariableKind.BBOX_OBB: 5, VariableKind.POINT_2D: 2}

#: Kinds whose values are pixel positions in the raster beside them.
PIXEL_GEOMETRY = (VariableKind.BBOX_2D, VariableKind.BBOX_OBB, VariableKind.POLYGON, VariableKind.POINT_2D)

#: Kinds that cover the picture, and so must keep lining up with each other.
SPATIAL = (VariableKind.RASTER, VariableKind.RASTER_SERIES, VariableKind.MASK, VariableKind.MASK_SERIES,
           VariableKind.MASK_SET, VariableKind.INSTANCE_ID)

#: Kinds whose metadata value is a list that is really an array.
ARRAY_FIELDS = (VariableKind.CLASS_MULTIHOT, VariableKind.CLASS_SEQUENCE, VariableKind.CLASS_DISTRIBUTION,
                VariableKind.POINT_2D, VariableKind.BBOX_2D, VariableKind.BBOX_OBB, VariableKind.POLYGON)


@dataclass
class VariableValue:
    """One named piece of a sample, together with what it means.

    A variable is one part of a sample: an image, a mask, a set of boxes, a caption.
    This pairs the decoded array with the variable's declaration, so the numbers can
    be read without going back to the contract -- what they measure, which unit
    they are in, and what the class indices stand for.
    """

    variable: Variable
    array: Any
    sample: int
    counts: list[int] | None = None
    """How many values belong to each object, where the variable declares a
    ``counts_field``. Geometry is stored as one flat run of coordinates, and this
    is what divides it back into objects."""

    members: list[str] | None = None
    """What each member of a set is, where the variable declares a ``members_field``.
    A mask set holds one mask per object referred to, and ``classes`` names the
    pixel values rather than the members, so without this a member is only an
    index."""

    tasks: list[str] | None = None
    """The task of each text item, where the variable declares a ``task_field``. One
    list of questions may mix counting, grounding and plain answers."""

    times: list[Any] | None = None
    """When each frame was acquired, where the variable declares a ``time_field``."""

    frames: int | None = None
    """How many frames a video holds, from the variable's ``frames_field``. The video
    is returned undecoded, so this is the only way to know before opening it."""

    sample_rate: int | None = None
    """Samples per second, for audio."""

    @property
    def slot(self) -> Variable:
        """Deprecated name of :attr:`variable`, kept for one release."""
        import warnings
        warnings.warn("VariableValue.slot is deprecated; use .variable", DeprecationWarning, stacklevel=2)
        return self.variable

    @slot.setter
    def slot(self, value: Variable) -> None:
        import warnings
        warnings.warn("VariableValue.slot is deprecated; use .variable", DeprecationWarning, stacklevel=2)
        self.variable = value

    @property
    def name(self) -> str:
        return self.variable.name

    @property
    def kind(self) -> VariableKind:
        return self.variable.kind

    @property
    def role(self) -> str | None:
        return self.variable.role

    @property
    def classes(self) -> tuple[str, ...] | None:
        """Class names as a model sees them: descriptions where they exist."""
        names = self.variable.classes
        if names is None:
            return None
        described = self.variable.class_descriptions or []
        return tuple(str(described[i]) if i < len(described) and described[i] else name
                     for i, name in enumerate(names))

    @property
    def scheme_classes(self) -> tuple[str, ...] | None:
        """The classes of the variable's shared scheme, when it names one we know."""
        return SCHEME_CLASSES.get(self.variable.class_scheme) if self.variable.class_scheme else None

    @property
    def in_scheme(self):
        """The labels moved onto the variable's shared scheme through its ``class_map``.

        A mask or class index holds the dataset's own class numbers. Two datasets
        can only be trained together once both use the same numbers, and
        ``class_map`` says which shared class each of this dataset's classes is.
        Without a map the labels are returned as they are.
        """
        if self.variable.class_map is None:
            return self.array
        lookup = np.asarray(self.variable.class_map)
        stored = np.ma.getdata(self.array)
        moved = lookup[np.clip(stored, 0, len(lookup) - 1)]
        return np.ma.array(moved, mask=np.ma.getmaskarray(self.array)) \
            if np.ma.isMaskedArray(self.array) else moved

    @property
    def valid(self):
        """True where a pixel holds an observation, False where it is nodata or ignored."""
        if not hasattr(self.array, "shape"):
            return None
        return ~np.ma.getmaskarray(self.array)

    @property
    def physical(self):
        """The array converted to the unit the variable declares, such as reflectance
        or kelvin.

        Raises unless `scale_factor` and `scale_offset` invert the transform the
        values were stored with. They do not when that transform was non-linear
        or computed per image -- a quantile stretch, a gamma curve, an 8-bit
        quicklook -- nor when the stored value is already an index such as NDVI.
        Those variables are `render`, and no multiplication recovers the quantity.

        Pixels equal to the variable's ``nodata``, or to their band's, are not observations, so they come
        back as NaN rather than as the sentinel scaled into a plausible value.
        When the dataset was opened with ``masked=True`` the result is a masked
        array as well, masking those pixels and whatever was already masked.
        """
        if self.variable.calibration in (Calibration.RENDER, Calibration.DIGITAL_NUMBER,
                                     Calibration.REQUANTISED, Calibration.UNDECLARED):
            raise ValueError(
                f"{self.name}: calibration is {self.variable.calibration.value!r}, so the "
                f"values do not convert to {self.variable.units or 'a physical unit'}")
        scale = 1.0 if self.variable.scale_factor is None else self.variable.scale_factor
        offset = 0.0 if self.variable.scale_offset is None else self.variable.scale_offset
        stored = np.asarray(np.ma.getdata(self.array))
        values = np.array(stored, dtype="float64") * scale + offset
        own = [(position, band) for position, band in enumerate(self.variable.bands)
               if band.scale_factor is not None or band.scale_offset is not None]
        if own:
            # A band with its own scale or offset (values:files can differ per band).
            if stored.ndim < 3 or stored.shape[-3] != len(self.variable.bands):
                raise ValueError(f"{self.name}: bands scale differently, but the array has no band axis "
                                 f"of {len(self.variable.bands)}")
            for position, band in own:
                factor = scale if band.scale_factor is None else band.scale_factor
                shift = offset if band.scale_offset is None else band.scale_offset
                values[..., position, :, :] = np.asarray(stored[..., position, :, :], "float64") * factor + shift
        invalid = np.ma.getmaskarray(self.array).copy() if np.ma.isMaskedArray(self.array) \
            else np.zeros(values.shape, bool)
        # The sentinel must be found in the stored values, before scaling moves it.
        invalid |= _nodata_pixels(stored, self.variable)
        values[invalid] = np.nan
        if np.ma.isMaskedArray(self.array):
            return np.ma.array(values, mask=invalid | np.isnan(values))
        return values[()] if values.ndim == 0 else values

    def __repr__(self) -> str:
        shape = getattr(self.array, "shape", None)
        return (f"<VariableValue {self.name} {self.kind.value}"
                + (f" {tuple(shape)}" if shape else "")
                + (f" [{self.role}]" if self.role else "") + ">")


def _nodata_pixels(stored: np.ndarray, variable: Variable) -> np.ndarray:
    """True where a stored value is the variable's nodata, or its own band's.

    The variable's ``nodata`` applies to every band; a band's ``nodata`` to that band
    only, on the band axis (third from last: ``(C, H, W)`` or ``(T, C, H, W)``).
    A NaN sentinel marks every non-finite value, as masked_invalid does.
    """
    stored = np.asarray(stored)
    if stored.dtype.kind not in "biuf":
        return np.zeros(stored.shape, bool)
    fills = [band.nodata for band in variable.bands]
    invalid = _equal(stored, variable.nodata) if variable.nodata is not None else None
    if all(fill is None for fill in fills):
        return np.zeros(stored.shape, bool) if invalid is None else invalid
    if invalid is None:
        invalid = np.zeros(stored.shape, bool)
    if stored.ndim >= 3 and stored.shape[-3] == len(fills):
        for position, fill in enumerate(fills):
            if fill is not None:
                invalid[..., position, :, :] |= _equal(stored[..., position, :, :], fill)
    elif len(fills) == 1:
        # One band, stored without a band axis: a scalar or an (H, W) plane.
        invalid |= _equal(stored, fills[0])
    return invalid


def _with_mask(array, extra: np.ndarray):
    """`array` (plain or masked) with `extra` masked too, without copying the data;
    `nomask` when nothing at all is masked."""
    data = np.ma.getdata(array)
    mask = np.ma.getmask(array)
    if extra.any():
        mask = extra if mask is np.ma.nomask else (mask | extra)
    return np.ma.MaskedArray(data, mask=mask, copy=False)


def _absent(value: Any) -> bool:
    """Whether a metadata value says "nothing here": null, or NaN in a float column."""
    if value is None:
        return True
    return isinstance(value, float) and math.isnan(value)


class Dataset:
    """A TACO collection read as model-ready samples.

    Indexing returns one sample as a mapping of variable name to :class:`VariableValue`,
    with rasters decoded to arrays and metadata columns read alongside them. The
    collection must declare an ML contract, which is what says how to
    interpret each variable. It is read from ``tensor:contract`` where the collection
    has one, and from ``ml:contract`` otherwise.

    With ``masked=True`` rasters come back as masked arrays: pixels equal to the
    variable's ``nodata`` or their band's ``nodata`` and, for labels, to its ``ignore_index`` or one of its
    ``ignore_classes`` are masked, so a
    loss or a statistic never counts them by accident.

    With ``max_pixels``, a raster larger than that is read at a half, a quarter
    or an eighth of its size, the first that fits; a JPEG does this inside its
    decoder, so the full picture is never held in memory. It only happens where
    nothing else in the sample depends on the raster's size: no variable holds pixel
    coordinates, and no other variable is a picture that would stop lining up.
    """

    def __init__(self, source: str | PathLike[str]
                 | Sequence[str | PathLike[str]], *, masked: bool = False,
                 max_pixels: int | None = None) -> None:
        # One archive, or the parts of one collection that was split across
        # several. Parts are what a large collection is written as, and each
        # numbers its own samples from 0; the reader merges their tables into
        # one, ordered part by part, and `_locate` routes a row back to the
        # archive that holds its payloads. A TACOCAT is opened by its directory.
        if isinstance(source, (str, PathLike)):
            parts = (str(source),)
        else:
            parts = tuple(str(part) for part in source)
        if not parts:
            raise ValueError("taco_tensors.Dataset needs at least one archive")
        self.masked = masked
        self.max_pixels = max_pixels
        backend: Backend = open_backend(parts)
        self._backend = backend
        self._catalog = getattr(backend, "catalog", None)
        self.parts = tuple(backend.files.values())
        self.path = backend.path
        self.reader = backend.reader
        self._files = backend.files
        names = list(backend.files)
        document = backend.documents[0]
        self._sample_level = getattr(backend, "sample_level", SAMPLE_LEVEL)
        if is_tensor(document):
            # A TACO 4.0.0 collection: the contract is spread over ml:, labels:,
            # instrument: and tensor:, and is assembled from them.
            self.collection = document
            self._labelled = tuple(document.get("labels:files") or ())
            self._init_contract(document, None)
            return
        self._labelled = ()
        key = contract_key(document)
        if key is None:
            wanted = ("tensor:version" if str(document.get("taco:version", "")).startswith("4.")
                      else " or ".join(CONTRACT_KEYS))
            raise ValueError(f"{self.path} declares no {wanted}; "
                             f"taco_tensors needs one to type its samples")
        # A catalog has one document; separate parts must all declare one contract.
        others = [] if backend.is_catalog else zip(names[1:], backend.documents[1:], strict=True)
        for name, other in others:
            if other.get(key) != document[key]:
                raise ValueError(f"{name} declares a different {key} "
                                 f"from {names[0]}; they are not parts of one "
                                 f"collection")
        self._init_contract(document, key)

    def _init_contract(self, document: dict[str, Any], key: str) -> None:
        self.collection = document
        self.contract = decode_tensor(document) if key is None else MLContract.model_validate(document[key])
        variables = list(self.contract.inputs) + list(self.contract.targets)
        self._shrinkable = (not any(variable.kind in PIXEL_GEOMETRY for variable in variables)
                            and sum(variable.kind in SPATIAL for variable in variables) == 1)
        self._levels: dict[str, pa.Table] = {}
        self._parents: dict[str, dict[tuple[str, int], list[int]]] = {}
        self._level_names = frozenset(self._backend.level_names())

    # -- metadata -----------------------------------------------------------
    @cached_property
    def table(self) -> pa.Table:
        """One row per sample: the sample level's metadata."""
        return self.level(self._sample_level)

    def level(self, name: str) -> pa.Table:
        """One metadata level's rows, read once and kept."""
        if name not in self._levels:
            self._levels[name] = self._backend.level(name)
        return self._levels[name]

    def metadata(self, index: int) -> dict[str, Any]:
        """The sample level's row for one sample, as a dict."""
        return {name: self.table.column(name)[index].as_py() for name in self.table.column_names}

    @cached_property
    def _rows(self) -> list[tuple[str, int]]:
        """`(part, local sample id)` for each sample."""
        return self._backend.sample_rows(self.table)

    def _locate(self, index: int) -> tuple[str, int]:
        """The archive holding row `index`, and the sample's id inside it."""
        return self._rows[index]

    def _children(self, level: str) -> dict[tuple[str, int], list[int]]:
        """For a level below `sample`: `(part, parent id)` -> its rows, in stored order."""
        if level not in self._parents:
            table = self.level(level)
            parts = self._backend.row_parts(table)
            index: dict[tuple[str, int], list[int]] = {}
            for row, (part, parent) in enumerate(zip(parts, table.column("internal:parent_id").to_pylist(),
                                                     strict=True)):
                index.setdefault((part, int(parent)), []).append(row)
            self._parents[level] = index
        return self._parents[level]

    def _level_rows(self, index: int, level: str) -> list[int]:
        """The rows of `level` that belong to one sample, walking down from the sample."""
        part, local = self._locate(index)
        steps = level.split("/")
        found = [local]
        for depth in range(1, len(steps) + 1):
            step = "/".join(steps[:depth])
            table = self.level(step)
            ids = table.column("internal:current_id").to_pylist()
            rows = [row for parent in found for row in self._children(step).get((part, parent), ())]
            if step == level:
                return rows
            found = [int(ids[row]) for row in rows]
        return []

    def _reference(self, spec: str) -> tuple[str, str]:
        """Split a companion reference `[level:]column` into its level and column.

        The part before the colon is a level only when it names one of this
        collection's metadata levels; otherwise the colon belongs to the column
        name, as in `ml:split`.
        """
        level, colon, column = spec.partition(":")
        if colon and level in self._level_names:
            return level, column
        return self._sample_level, spec

    @staticmethod
    def _column(table: pa.Table, name: str) -> str | None:
        """The stored column for a contract name: as written, or in the `tensor` or
        `ml` namespace, in that order."""
        for candidate in (name, *(f"{namespace}:{name}" for namespace in COLUMN_NAMESPACES)):
            if candidate in table.column_names:
                return candidate
        return None

    def lookup(self, index: int, reference: str) -> Any:
        """Read the metadata a contract reference names, for one sample.

        A reference is `[level:]column`, the form a variable's `field` and its
        `*_field` companions take. At the sample level it gives one value; at a
        level below it, one value per row belonging to the sample, in stored order.
        """
        level, name = self._reference(reference)
        table = self.level(level)
        column = self._column(table, name)
        if column is None:
            raise KeyError(f"{reference!r} is not a column of level {level!r}")
        if level == self._sample_level:
            return table.column(column)[index].as_py()
        values = table.column(column)
        return [values[row].as_py() for row in self._level_rows(index, level)]

    def column(self, reference: str) -> pa.ChunkedArray:
        """A whole sample-level column, named as a contract reference names it."""
        level, name = self._reference(reference)
        column = self._column(self.level(level), name) if level == self._sample_level else None
        if column is None:
            raise KeyError(f"{reference!r} is not a column of the sample level")
        return self.table.column(column)

    def _lookup(self, index: int, reference: str, *, variable: Variable) -> Any:
        try:
            return self.lookup(index, reference)
        except KeyError as error:
            raise KeyError(f"variable {variable.name!r}: {error.args[0]}") from None

    # -- payloads -----------------------------------------------------------
    @cached_property
    def _payloads(self) -> dict[str, dict[str, tuple[int, int]]]:
        """Each part's payload paths, mapped to their byte ranges in it."""
        return self._backend.payloads()

    def __len__(self) -> int:
        return self.table.num_rows

    def __repr__(self) -> str:
        return (f"taco_tensors.Dataset({self.collection.get('id')!r}, {len(self)} samples, "
                f"{len(self.contract.inputs)} inputs, {len(self.contract.targets)} targets)")

    def _resolve(self, part: str, local: int, pattern: str) -> list[str]:
        """Payload names for one variable of one sample.

        A variable holding a varying number of files is declared `prefix*[a,b].ext`
        (spec 5.2). The `*` is NOT a filesystem glob: it is a cardinal index, so
        the files are `prefix0.ext`, `prefix1.ext`, ... `prefix(k-1).ext` with
        `a <= k <= b` for this sample. Reading it as a glob matches only the
        names whose digits happen to fall in the bracket -- `m*[3,9].tif`
        against `m0..m7` finds one file of eight, and against `m0..m2` none.
        """
        payloads = self._payloads[part]
        prefix = f"{local}/"
        literal = prefix + pattern
        if literal in payloads:
            return [literal]
        match = VARYING_LEAF.fullmatch(pattern)
        if match is None:
            return [literal]                      # let `_where` raise with the name
        stem, extension = match.group("stem"), match.group("ext")
        found, position = [], 0
        while f"{prefix}{stem}{position}{extension}" in payloads:
            found.append(f"{prefix}{stem}{position}{extension}")
            position += 1
        return found

    def _where(self, part: str, relative_path: str) -> tuple[int, int]:
        where = self._payloads[part].get(relative_path)
        if where is None:
            raise KeyError(f"{relative_path}: no payload in {self._files[part]}")
        return where

    def _blob(self, part: str, relative_path: str) -> bytes:
        offset, size = self._where(part, relative_path)
        return self._backend.read_bytes(part, relative_path, offset, size)

    def _gdal_path(self, part: str, relative_path: str) -> str:
        """A path GDAL opens for one payload: a byte range of the archive, or the file."""
        offset, size = self._where(part, relative_path)
        return self._backend.gdal_path(part, relative_path, offset, size)

    def _raster(self, part: str, relative_path: str, *, bands: int | None = None,
                window: Sequence[int] | None = None, steps: Sequence[int] | None = None):
        """Decode one raster payload, reading it in place inside the archive.

        `bands` is how many channels the variable declares, and the file is brought
        to it by one rule (:func:`_fit_bands`): channels past it (an alpha the
        publisher never used) are dropped, a palette picture is expanded to its
        colours, and a grey picture under a colour variable is repeated into each
        channel. Any other count is an error.

        `window` is ``(row, column, height, width)`` in the file's pixels, and
        `steps` the time steps of a Rumi Cube; a Rumi file decodes only the tiles
        and steps they touch.

        Rumi files are read by Rumi and pictures (JPEG, PNG, ...) by Pillow; only
        another format (a GeoTIFF or JPEG 2000 stored as it was shipped) needs
        rasterio, which is imported then and only then.
        """
        if relative_path.endswith(".rumi"):
            return self._rumi(part, relative_path, bands=bands, window=window, steps=steps)
        lower = relative_path.lower()
        if lower.endswith(PICTURES):
            # A PNG decodes faster through GDAL (unmasked) than through Pillow
            # (0.6 vs 2.4 ms for a 512 x 512 RGB label), so GDAL is used for PNGs
            # where rasterio is installed; JPEGs are faster through Pillow.
            if not (lower.endswith(".png") and _has_rasterio()):
                array = _picture(self._blob(part, relative_path), relative_path, bands, self._shrink, window)
                if array is not None:
                    return np.ma.MaskedArray(array, copy=False) if self.masked else array
            return self._gdal(part, relative_path, bands=bands, window=window, picture=True)
        return self._gdal(part, relative_path, bands=bands, window=window)

    def _gdal(self, part: str, relative_path: str, *, bands: int | None = None,
              window: Sequence[int] | None = None, picture: bool = False):
        """A payload decoded by GDAL: a GeoTIFF or JPEG 2000 kept as shipped, or a
        PNG. A mask is read only where a georeferenced file has one; a picture's
        transparency (a PNG's tRNS colour) is a property of the picture, not
        nodata, and is never asked for."""
        import warnings

        try:
            import rasterio
            from rasterio.enums import ColorInterp, MaskFlags
            from rasterio.errors import NotGeoreferencedWarning
        except ImportError:
            raise ImportError(f"{relative_path}: this format needs rasterio, which is not installed "
                              f"(pip install rasterio)") from None
        from rasterio.windows import Window

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with rasterio.open(self._gdal_path(part, relative_path)) as source:
                masks = self.masked and not picture and any(MaskFlags.all_valid not in flags for flags in source.mask_flag_enums)
                if window is not None:
                    row, col, height, width = (int(v) for v in window)
                    array = source.read(masked=masks, window=Window(col, row, width, height))
                else:
                    shrink = self._shrink(source.width, source.height)
                    array = source.read(masked=masks, out_shape=(
                        source.count, source.height // shrink, source.width // shrink))
                palette = None
                if bands and bands > 1 and source.count == 1 and source.colorinterp[0] == ColorInterp.palette:
                    colours = source.colormap(1)
                    palette = np.array([colours.get(i, (0, 0, 0, 0)) for i in range(256)], dtype="uint8")
        mask = np.ma.getmask(array)
        array = _fit_bands(np.ma.getdata(array), bands, relative_path, palette)
        if self.masked:
            if mask is not np.ma.nomask and mask.shape[0] != array.shape[0]:
                mask = np.broadcast_to(mask[:1], array.shape) if mask.shape[0] == 1 else mask[:array.shape[0]]
            return np.ma.MaskedArray(array, mask=mask, copy=False)
        return array

    def _rumi(self, part: str, relative_path: str, *, bands: int | None = None,
              window: Sequence[int] | None = None, steps: Sequence[int] | None = None):
        """Decode one Rumi payload in place: (B, H, W) for an Image, (T, B, H, W)
        for a Cube, or the `window` and `steps` asked for. The header comes from
        the level's `rumi:header` column.

        Rumi stores no nodata, so the value each source file tagged as nodata
        (one per time step) is the row value `tensor:stored_nodata`, and is
        masked here as GDAL masks a GeoTIFF's tag. A mask is built only where a
        step has such a value; otherwise the array is returned as decoded.
        """
        import rumi

        header = self._backend.headers.get((part, relative_path))
        path = self._gdal_path(part, relative_path)
        if header is None:
            header = rumi.info(source=path).header
        options: dict[str, Any] = {}
        if window is not None:
            options["window"] = tuple(int(v) for v in window)
        if steps is not None:
            options["time"] = [int(k) for k in steps]
        array = np.asarray(rumi.read(path, header, **options))
        if bands and array.shape[-3] > bands:
            array = array[..., :bands, :, :]
        if not self.masked:
            return array
        # A labelled file's codes without ground truth are said by labels: (nodata
        # classes), not by a tag its source file carried: a release may tag a code
        # that is a class (Kuro Siwo tags 0, "invalid", in its observation mask).
        labelled = any(relative_path == ref or relative_path.endswith("/" + ref) for ref in self._labelled)
        fills = [] if labelled else list(getattr(self._backend, "nodata", {}).get((part, relative_path)) or [])
        if steps is not None and array.ndim == 4 and len(fills) > 1:
            fills = [fills[int(k)] for k in steps]
        return _masked(array, fills)

    def _steps(self, part: str, relative_path: str) -> int:
        """How many time steps a Rumi payload holds, from its header alone."""
        import rumi

        header = self._backend.headers.get((part, relative_path))
        if header is None:
            header = rumi.info(source=self._gdal_path(part, relative_path)).header
        shape = rumi.info(header=header).shape
        return int(shape[0]) if len(shape) == 4 else 1

    def _shrink(self, width: int, height: int) -> int:
        """How much to reduce a raster when it is read: 1, 2, 4 or 8."""
        if self.max_pixels is None or not self._shrinkable:
            return 1
        factor = 1
        while factor < 8 and (width // factor) * (height // factor) > self.max_pixels:
            factor *= 2
        return factor

    def _payload_paths(self, part: str, local: int, variable: Variable) -> list[str]:
        paths = [variable.path] if isinstance(variable.path, str) else list(variable.path or ())
        return [name for pattern in paths for name in self._resolve(part, local, pattern)]

    def _mask_nodata(self, array, variable: Variable):
        """Mask the variable's declared nodata value, and each band's, on top of
        whatever the file tags."""
        if not self.masked or not hasattr(array, "shape") or (
                variable.nodata is None and all(band.nodata is None for band in variable.bands)):
            return array
        return _with_mask(array, _nodata_pixels(np.ma.getdata(array), variable))

    def _mask_ignored(self, array, variable: Variable):
        """Mask the label values a loss must not score: ``ignore_index`` and
        ``ignore_classes``."""
        ignored = [] if variable.ignore_index is None else [variable.ignore_index]
        ignored += list(variable.ignore_classes or ())
        if not self.masked or not ignored:
            return array
        data = np.ma.getdata(array)
        hit = data == ignored[0] if len(ignored) == 1 else np.isin(data, ignored)
        return _with_mask(array, hit)

    def _sample_shape(self, part: str, local: int) -> tuple[int, int]:
        """This sample's picture size, for a set or series that has no member here.

        An empty set still covers the image it would have marked, so its
        `(0, H, W)` takes H and W from the first fixed raster of the sample.
        """
        for variable in list(self.contract.inputs) + list(self.contract.targets):
            for pattern in ([variable.path] if isinstance(variable.path, str) else list(variable.path or ())):
                if "*" in pattern:
                    continue
                try:
                    array = self._raster(part, f"{local}/{pattern}")
                except (KeyError, ValueError):
                    continue
                if array.ndim >= 2:
                    return int(array.shape[-2]), int(array.shape[-1])
        return 0, 0

    # -- one variable -----------------------------------------------------------
    def _field(self, variable: Variable, index: int) -> Any:
        """A variable stored in the metadata rather than as a file."""
        value = self._lookup(index, variable.field, variable=variable)
        if variable.kind not in ARRAY_FIELDS or not isinstance(value, (list, tuple)):
            return value
        if variable.kind is VariableKind.POLYGON and value and isinstance(value[0], (list, tuple)):
            # One ring per polygon, as TACO 4's annotation stores them: (k, 2) each.
            return [np.asarray(ring, dtype="float64").reshape(-1, 2) for ring in value]
        array = np.asarray(value)
        if variable.kind is VariableKind.CLASS_DISTRIBUTION:
            # One number per class of the legend. If the two lengths differ,
            # every value after the gap would be read as the wrong class.
            array = array.astype("float64", copy=False)
            if variable.classes is not None and array.size != len(variable.classes):
                raise ValueError(f"variable {variable.name!r}: {array.size} values for "
                                 f"{len(variable.classes)} classes")
            return array
        if variable.kind is VariableKind.POLYGON:
            return array.astype("float64", copy=False)
        width = GEOMETRY_WIDTH.get(variable.kind)
        if width and array.size:
            if array.size % width:
                raise ValueError(f"variable {variable.name!r}: {array.size} numbers do not make "
                                 f"whole objects of {width}")
            array = array.reshape(-1, width)
        return array

    def _file(self, variable: Variable, index: int, frames: Sequence[int] | None = None,
              window: Sequence[int] | None = None) -> Any:
        """A variable stored as one or more files of the sample.

        `frames` keeps only those positions of a series: the files of a series
        stored one file per frame, or the time steps of a Rumi Cube (only those
        steps are decoded). `window` is ``(row, column, height, width)`` in
        pixels, applied to every raster of the variable.
        """
        part, local = self._locate(index)
        names = self._payload_paths(part, local, variable)
        steps = None
        if frames is not None:
            cube = len(names) == 1 and names[0].endswith(".rumi")
            if variable.kind not in (VariableKind.MASK_SERIES, VariableKind.RASTER_SERIES, VariableKind.MASK_SET) \
                    or variable.frames_field or not (cube or (isinstance(variable.path, str)
                                                          and VARYING_LEAF.fullmatch(variable.path))):
                raise ValueError(f"variable {variable.name!r}: frames can be chosen only in a series "
                                 f"stored one file per frame or as one Rumi Cube")
            count = self._steps(part, names[0]) if cube else len(names)
            if any(not 0 <= int(k) < count for k in frames):
                raise IndexError(f"variable {variable.name!r}: frames {list(frames)} outside 0..{count - 1}")
            if cube:
                steps = [int(k) for k in frames]
            else:
                names = [names[int(k)] for k in frames]
        bands = len(variable.bands) or None

        if variable.kind is VariableKind.VIDEO:
            # Returned as the file's bytes. Decoding every frame would take many
            # times the stored size, and which frames to use is the reader's call.
            return self._blob(part, names[0])

        if variable.kind is VariableKind.AUDIO:
            return _wave(self._blob(part, names[0]), names[0])        # (samples, rate)

        if variable.kind is VariableKind.MASK_SET:
            if isinstance(variable.path, str) and not VARYING_LEAF.fullmatch(variable.path):
                # One file with one band per class: a set whose size is fixed by
                # the legend rather than by the sample.
                array = np.asarray(self._raster(part, names[0], window=window))
                if variable.classes and array.shape[0] != len(variable.classes):
                    raise ValueError(f"variable {variable.name!r}: {array.shape[0]} bands for "
                                     f"{len(variable.classes)} classes")
                return array.astype(bool)
            members = [np.asarray(self._raster(part, name, window=window)) for name in names]
            if not members:
                return np.zeros((0, *self._sample_shape(part, local)), dtype=bool)
            return np.stack([m.reshape(m.shape[-2:]).astype(bool) for m in members])

        if variable.kind in (VariableKind.MASK_SERIES, VariableKind.RASTER_SERIES) and variable.frames_field:
            # All frames in one file, stacked on the band axis. The frame count
            # comes from the metadata, so a truncated file is caught rather than
            # silently reshaped into fewer frames.
            array = self._raster(part, names[0], window=window)
            frames = int(self._lookup(index, variable.frames_field, variable=variable))
            channels = 1 if variable.kind is VariableKind.MASK_SERIES else (bands or 1)
            if array.shape[0] != frames * channels:
                raise ValueError(f"variable {variable.name!r}: {array.shape[0]} bands, but "
                                 f"{variable.frames_field!r} says {frames} frames of {channels}")
            if variable.kind is VariableKind.MASK_SERIES:
                return self._mask_ignored(_to_classes(array, variable), variable)
            return self._mask_nodata(array.reshape(frames, channels, *array.shape[1:]), variable)

        if len(names) == 1 and names[0].endswith(".rumi") and variable.kind in (
                VariableKind.MASK_SERIES, VariableKind.RASTER_SERIES, VariableKind.MASK_SET):
            # A Rumi Cube holds the whole series in one file, (T, B, H, W).
            array = self._raster(part, names[0], bands=None if variable.kind is not VariableKind.RASTER_SERIES else bands,
                                 window=window, steps=steps)
            if array.ndim == 3:
                array = array[None]
            if variable.kind is VariableKind.RASTER_SERIES:
                return self._mask_nodata(array, variable)
            array = array[:, 0]
            if variable.kind is VariableKind.MASK_SET:
                return np.asarray(array).astype(bool)
            return self._mask_ignored(_to_classes(array, variable), variable)

        if variable.kind in (VariableKind.MASK_SERIES, VariableKind.RASTER_SERIES) or len(names) > 1:
            label = variable.kind is VariableKind.MASK_SERIES
            frames = [self._raster(part, name, bands=None if label else bands, window=window) for name in names]
            if label:
                frames = [self._mask_ignored(_to_classes(f.reshape(f.shape[-2:]), variable), variable) for f in frames]
            else:
                frames = [self._mask_nodata(f, variable) for f in frames]
            if not frames:
                height, width = self._sample_shape(part, local)
                shape = (0, height, width) if label else (0, bands or 1, height, width)
                return np.zeros(shape, dtype="float32")
            # Frames of one series may differ in size as the publisher shipped
            # them. They are returned as a list then; bringing them to one size
            # is the consumer's decision.
            if len({f.shape for f in frames}) > 1:
                return frames
            stack = np.ma.stack if self.masked else np.stack
            return stack(frames)

        if not names:
            return None
        array = self._raster(part, names[0], bands=bands, window=window)
        if variable.kind in (VariableKind.MASK, VariableKind.INSTANCE_ID):
            # A mask is (H, W); a raster keeps its band axis.
            array = array[0] if array.ndim == 3 and array.shape[0] == 1 else array
            return self._mask_ignored(_to_classes(array, variable), variable)
        return self._mask_nodata(array, variable)

    def _counts(self, variable: Variable, index: int, value: Any) -> list[int] | None:
        """The per-object lengths a variable points at, read from the metadata."""
        if not variable.counts_field:
            return None
        counts = self._lookup(index, variable.counts_field, variable=variable)
        if counts is None:
            return None
        counts = [int(n) for n in np.atleast_1d(counts)]
        # For boxes and mask sets a count is how many objects one query names,
        # so the counts must add up to the objects there are.
        if variable.kind in (VariableKind.BBOX_2D, VariableKind.BBOX_OBB, VariableKind.MASK_SET):
            objects = 0 if value is None else len(value)
            if sum(counts) != objects:
                raise ValueError(f"variable {variable.name!r}: {objects} objects, but "
                                 f"{variable.counts_field!r} adds up to {sum(counts)}")
        return counts

    def _members(self, variable: Variable, index: int, value: Any) -> list[str] | None:
        """The names a set's members carry, read from the variable's `members_field`."""
        if not variable.members_field:
            return None
        names = self._lookup(index, variable.members_field, variable=variable)
        if names is None:
            return None
        names = [str(name) for name in np.atleast_1d(names)]
        members = len(value) if value is not None else len(names)
        if len(names) != members:
            raise ValueError(
                f"variable {variable.name!r}: {variable.members_field!r} holds "
                f"{len(names)} names for {members} members, and it is "
                f"declared to hold one per member")
        return names

    def _tasks(self, variable: Variable, index: int, value: Any) -> list[str] | None:
        """The task of each text item, from the variable's `task_field`."""
        if not variable.task_field:
            return None
        tasks = self._lookup(index, variable.task_field, variable=variable)
        if variable.kind is VariableKind.TEXT:
            return [str(tasks)] if tasks else None
        tasks = [str(task) for task in (tasks or ())]
        if value is not None and len(tasks) != len(value):
            raise ValueError(f"variable {variable.name!r}: {len(value)} text items, but "
                             f"{variable.task_field!r} names {len(tasks)} tasks")
        return tasks

    def _times(self, variable: Variable, index: int, value: Any,
               frames: Sequence[int] | None = None) -> list[Any] | None:
        """When each frame was acquired, from the variable's `time_field`."""
        if not variable.time_field:
            return None
        level, _ = self._reference(variable.time_field)
        times = self._lookup(index, variable.time_field, variable=variable)
        if level != self._sample_level and isinstance(variable.path, str) and VARYING_LEAF.fullmatch(variable.path):
            # One date per frame file. Put them in the frames' own order, which
            # is the number in each file name, not the order the rows were stored.
            times = self._in_frame_order(index, level, variable.path, times)
        times = list(times) if isinstance(times, (list, tuple)) else [times]
        if frames is not None:
            times = [times[int(k)] for k in frames]
        expected = len(value) if variable.kind is VariableKind.RASTER_SERIES and value is not None else 1
        if len(times) != expected:
            raise ValueError(f"variable {variable.name!r}: {expected} frames, but "
                             f"{variable.time_field!r} holds {len(times)} times")
        return times

    def _in_frame_order(self, index: int, level: str, pattern: str, values: list[Any]) -> list[Any]:
        match = VARYING_LEAF.fullmatch(pattern)
        stem = Path(match.group("stem")).name
        numbered = re.compile(re.escape(stem) + r"(\d+)" + re.escape(match.group("ext")) + "$")
        paths = self.level(level).column("internal:relative_path")
        keys = []
        for row in self._level_rows(index, level):
            found = numbered.search(paths[row].as_py())
            keys.append(int(found.group(1)) if found else -1)
        return [value for _, value in sorted(zip(keys, values, strict=True), key=lambda pair: pair[0])]

    def __getitem__(self, index: int) -> dict[str, VariableValue]:
        return self.read(index)

    def read(self, index: int, variables: Sequence[str] | None = None,
             frames: Mapping[str, Sequence[int]] | None = None,
             window: Sequence[int] | None = None, *,
             slots: Sequence[str] | None = None) -> dict[str, VariableValue]:
        """One sample, decoding only the variables named, or all of them.

        Decoding is most of the cost of a sample, so a caller that needs the
        label alone should not pay for a 13-band image. `frames` maps a series
        to the frame positions to decode: files of a series stored one file per
        frame, or time steps of a Rumi Cube, so one crop of a sample holding
        thousands is one file read.

        `window` is ``(row, column, height, width)`` in pixels, applied to every
        raster variable read: a Rumi file decodes only the tiles it touches (a
        2 GB scene read as a 512 x 512 crop decodes about one tile per step);
        other files are decoded and cropped. Geometry (boxes, polygons, points)
        stays in the whole raster's pixel coordinates.
        """
        if slots is not None:
            import warnings
            warnings.warn("read(slots=) is deprecated; use read(variables=)", DeprecationWarning, stacklevel=2)
            if variables is not None:
                raise TypeError("pass variables= or the deprecated slots=, not both")
            variables = slots
        frames = dict(frames or {})
        if window is not None and (len(window) != 4 or any(int(v) < 0 for v in window)
                                   or int(window[2]) <= 0 or int(window[3]) <= 0):
            raise ValueError(f"window {window!r} is not (row, column, height, width)")
        if index < 0:
            index += len(self)
        declared = list(self.contract.inputs) + list(self.contract.targets)
        if unknown := set(frames) - {variable.name for variable in declared}:
            raise KeyError(f"no variable(s) {sorted(unknown)} in {self.path}")
        if variables is not None:
            unknown = set(variables) - {variable.name for variable in declared}
            if unknown:
                raise KeyError(f"no variable(s) {sorted(unknown)} in {self.path}")
            declared = [variable for variable in declared if variable.name in variables]
        sample: dict[str, VariableValue] = {}
        for variable in declared:
            try:
                value = (self._field(variable, index) if variable.field
                         else self._file(variable, index, frames.get(variable.name), window))
            except KeyError:
                if variable.optional:
                    continue
                raise
            if _absent(value):
                continue
            rate = None
            if variable.kind is VariableKind.AUDIO:
                value, rate = value
            sample[variable.name] = VariableValue(
                variable=variable, array=value, sample=index,
                counts=self._counts(variable, index, value),
                members=self._members(variable, index, value),
                tasks=self._tasks(variable, index, value),
                times=self._times(variable, index, value, frames.get(variable.name)),
                frames=(int(self._lookup(index, variable.frames_field, variable=variable))
                        if variable.kind is VariableKind.VIDEO and variable.frames_field else None),
                sample_rate=rate)
        return sample


#: Pictures Pillow decodes: no map grid, and no mask to ask GDAL for.
PICTURES = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp")

#: Pillow modes decoded as GDAL decodes them (same values and dtype). Others (a
#: 16-bit colour PNG, which Pillow narrows to 8 bits; 32-bit or float pictures)
#: go to GDAL.
_PIL_MODES = ("1", "L", "LA", "P", "PA", "RGB", "RGBA", "I;16")


def _has_rasterio() -> bool:
    global _RASTERIO
    if _RASTERIO is None:
        import importlib.util

        _RASTERIO = importlib.util.find_spec("rasterio") is not None
    return _RASTERIO


_RASTERIO: bool | None = None


def _fit_bands(array: np.ndarray, bands: int | None, name: str, palette: np.ndarray | None = None) -> np.ndarray:
    """A decoded (C, H, W) file brought to the `bands` its variable declares.

    The rule for a leaf whose files do not all have the variable's channel count:
    channels past the variable's are dropped (an alpha band on some files); a single
    channel under a variable of several is a palette expanded to its colours (`palette`,
    256 x 4) or a grey picture repeated into every channel (a grey JPEG among
    colour ones); any other count is an error.
    """
    if not bands or array.shape[0] == bands:
        return array
    if array.shape[0] > bands:
        return array[:bands]
    if array.shape[0] == 1:
        if palette is not None:
            return np.moveaxis(palette[np.asarray(array[0], dtype="uint8")], -1, 0)[:bands]
        return np.broadcast_to(array, (bands, *array.shape[1:]))
    raise ValueError(f"{name}: {array.shape[0]} channels, but the variable declares {bands}")


def _png_wide(blob: bytes) -> bool:
    """A PNG with 16-bit colour or grey-and-alpha samples, which Pillow narrows."""
    return (blob[:8] == b"\x89PNG\r\n\x1a\n" and len(blob) > 25 and blob[24] == 16
            and blob[25] in (2, 4, 6))


def _picture(blob: bytes, name: str, bands: int | None, shrink, window: Sequence[int] | None):
    """A JPEG, PNG or other picture decoded with Pillow to (C, H, W), or None when
    only GDAL decodes it as stored (see `_PIL_MODES`).

    No mask: a picture has no nodata tag, and an alpha channel is a band like
    any other. A large picture is read reduced (`shrink`): a JPEG inside its
    decoder (`draft`), others by `reduce`.
    """
    import io

    from PIL import Image

    if _png_wide(blob):
        return None
    with Image.open(io.BytesIO(blob)) as image:
        if image.mode not in _PIL_MODES:
            return None
        width, height = image.size
        factor = 1 if window is not None else shrink(width, height)
        if factor > 1:
            # Every `factor`-th pixel, as GDAL decimates; a JPEG first decodes at
            # the smallest DCT scale still at least that size.
            target = (width // factor, height // factor)
            if image.format == "JPEG":
                image.draft(image.mode, target)
            if image.size != target:
                image = image.resize(target, Image.Resampling.NEAREST)
        if image.mode in ("P", "PA") and bands and bands > 1:
            # Palette positions expanded to their colours, alpha last.
            image = image.convert("RGBA")
        array = np.asarray(image)
    if array.dtype == bool:
        array = array.astype("uint8")
    if array.dtype.byteorder not in "=|":
        array = array.astype(array.dtype.newbyteorder("="))
    array = array[None] if array.ndim == 2 else np.moveaxis(array, -1, 0)
    if window is not None:
        row, col, h, w = (int(v) for v in window)
        array = array[:, row:row + h, col:col + w]
    return _fit_bands(array, bands, name)


def _to_classes(array, variable: Variable):
    """A mask stored with the publisher's own codes (``variable.class_codes``, code ->
    class index) as class indices, in the dtype the variable gives (``class_dtype``),
    so a loss sees 0..n-1 whatever the release wrote (0/255, 10..70, a palette).
    A code the legend does not list is an error, not a silent class."""
    if not variable.class_codes:
        return array
    data = np.ma.getdata(array)
    codes = np.array(sorted(variable.class_codes), dtype="int64")
    indices = np.array([variable.class_codes[int(c)] for c in codes], dtype="int64")
    dtype = np.dtype(variable.class_dtype or ("uint8" if indices.max() < 256 else "int64"))
    if data.dtype.kind in "ub" and data.dtype.itemsize <= 2:
        table = np.full(256 ** data.dtype.itemsize, -1, dtype="int64")
        table[codes[(codes >= 0) & (codes < table.size)]] = indices[(codes >= 0) & (codes < table.size)]
        found = table[data]
    else:
        at = np.clip(np.searchsorted(codes, data), 0, len(codes) - 1)
        found = np.where(codes[at] == data, indices[at], -1)
    if (found < 0).any():
        unknown = sorted(set(np.unique(data[found < 0]).tolist()))[:8]
        raise ValueError(f"variable {variable.name!r}: codes {unknown} are not in its legend")
    out = found.astype(dtype)
    mask = np.ma.getmask(array)
    return out if mask is np.ma.nomask and not np.ma.isMaskedArray(array) \
        else np.ma.MaskedArray(out, mask=mask, copy=False)


def _equal(values: np.ndarray, fill: float) -> np.ndarray:
    """Where `values` hold `fill`; a NaN fill marks every non-finite value."""
    return ~np.isfinite(values) if math.isnan(fill) else values == fill


def _masked(array: np.ndarray, fills: Sequence[float | None]):
    """`array` as a MaskedArray masking the stored nodata of each step, without
    copying the data. One value for every step is one comparison over the whole
    array; no value, or no pixel holding it, gives `nomask`."""
    values = [None if f is None else float(f) for f in fills]
    present = [f for f in values if f is not None]
    mask: Any = np.ma.nomask
    if present and array.dtype.kind in "biuf":
        same = len({"nan" if math.isnan(f) else f for f in present}) == 1
        if array.ndim == 3 or (same and len(present) == len(values)):
            mask = _equal(array, present[0])
            for fill in present[1:]:
                if not same:
                    mask |= _equal(array, fill)
        else:
            mask = np.zeros(array.shape, bool)
            for step, fill in enumerate(values[:array.shape[0]]):
                if fill is not None:
                    mask[step] = _equal(array[step], fill)
        if not mask.any():
            mask = np.ma.nomask
    return np.ma.MaskedArray(array, mask=mask, copy=False)


def _wave(blob: bytes, name: str) -> tuple[np.ndarray, int]:
    """Decode a WAV file to (channels, samples) floats in [-1, 1), and its sample rate.

    Python's `wave` module reads integer PCM only, and field recordings are
    often stored as floats, so the chunks are walked here.
    """
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError(f"{name}: not a WAV file")
    fmt = data = None
    at = 12
    while at + 8 <= len(blob) and (fmt is None or data is None):
        chunk, size = blob[at:at + 4], int.from_bytes(blob[at + 4:at + 8], "little")
        body = blob[at + 8:at + 8 + size]
        if chunk == b"fmt ":
            tag, channels, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE and size >= 40:            # WAVE_FORMAT_EXTENSIBLE
                tag = int.from_bytes(body[24:26], "little")
            fmt = (tag, channels, rate, bits)
        elif chunk == b"data":
            data = body
        at += 8 + size + (size & 1)
    if fmt is None or data is None:
        raise ValueError(f"{name}: no fmt or data chunk")
    tag, channels, rate, bits = fmt
    if tag == 3 and bits in (32, 64):
        samples = np.frombuffer(data, dtype=f"<f{bits // 8}").astype("float32")
    elif tag == 1 and bits == 8:                        # 8-bit PCM is unsigned
        samples = (np.frombuffer(data, dtype="u1").astype("float32") - 128.0) / 128.0
    elif tag == 1 and bits in (16, 32):
        samples = np.frombuffer(data, dtype=f"<i{bits // 8}").astype("float32") / float(2 ** (bits - 1))
    else:
        raise ValueError(f"{name}: unsupported WAV encoding (format {tag}, {bits} bits)")
    return samples.reshape(-1, channels).T.copy(), int(rate)


__all__ = ["Dataset", "VariableValue"]


_dataclass_init = VariableValue.__init__


def _init_accepting_slot(self, *args, slot: Variable | None = None, **kwargs) -> None:
    # `slot=` is the name before the rename. In dataclasses.replace(value, slot=x) the
    # old `variable` is passed too, and the explicit `slot` is the change, so it wins.
    if slot is not None:
        import warnings
        warnings.warn("VariableValue(slot=) is deprecated; use variable=", DeprecationWarning, stacklevel=2)
        kwargs["variable"] = slot
    _dataclass_init(self, *args, **kwargs)


VariableValue.__init__ = _init_accepting_slot


def __getattr__(name: str) -> Any:
    if name == "SlotValue":
        import warnings
        warnings.warn("taco_tensors.dataset.SlotValue is deprecated; use VariableValue",
                      DeprecationWarning, stacklevel=2)
        return VariableValue
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
