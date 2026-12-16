"""Small TACO 4 containers written with upstream taco (taco-eo 0.18.0), for the reader tests.

A test states its variable contract the way the variable model does (inputs, targets,
paths, fields); :func:`collection` splits it over ``ml:``, ``labels:``,
``annotation:``, ``instrument:``, ``values:`` and ``tensor:`` with
:func:`taco_tensors.tensor.encode`, as a builder does, so the reader sees what a
real container holds. Every contract a test states is also checked to come back
exactly from the document it is written as (:func:`assert_roundtrip`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import taco

from taco_tensors.contract import MLContract
from taco_tensors.tensor import decode, document

NAMESPACE = "ds"


def tif(path: Path, array: np.ndarray, *, nodata: float | None = None) -> Path:
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    bands, height, width = array.shape
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=bands,
                       dtype=array.dtype, nodata=nodata, crs="EPSG:4326",
                       transform=rasterio.transform.from_origin(0, height, 1, 1)) as sink:
        sink.write(array)
    return path


def collection(contract: dict[str, Any], structure: list[str], levels: dict[str, type] | None = None, *,
               where: dict[str, str] | None = None, namespace: str = NAMESPACE,
               geometry: dict[str, dict[str, Any]] | None = None,
               legends: dict[str, dict[str, str]] | None = None, tensor: bool = True,
               instruments: dict[str, list] | None = None, band_counts: dict[str, int] | None = None,
               extra_levels: list[taco.Level] | None = None, id: str = "reading",
               codes: dict[str, dict[int, int]] | None = None,
               code_dtypes: dict[str, str] | None = None) -> taco.Collection:
    """A collection declaring `contract`. A field variable, and a bare column pointer such
    as ``counts_field``, is read from ``<namespace>:<name>`` at the ``samples`` level
    unless `where` says otherwise. With ``tensor=False`` nothing of the contract is
    written, as in a container that declares none. `codes` keeps a mask's release
    codes in its file ({code: class index}), as `encode` takes them."""
    from taco.extensions.collection.annotation import Annotation
    from taco.extensions.collection.instrument import Instrument
    from taco.extensions.collection.labels import Label, Labels, Legend
    from taco.extensions.collection.ml import ML
    from taco.extensions.collection.values import Values

    levels = levels or {}
    declared = taco.Contract(structure=structure,
                             metadata=[*(taco.Level(name, **{namespace: model}) for name, model in levels.items()),
                                       *(extra_levels or ())])
    groups: dict[str, Any] = {}
    if tensor:
        parsed = MLContract.model_validate(contract)
        refs = dict(where or {})
        for variable in (*parsed.inputs, *parsed.targets):
            refs.setdefault(variable.name, variable.path if variable.path else f"{namespace}:{variable.field}")
            for pointer in (variable.counts_field, variable.time_field, variable.task_field, variable.members_field):
                if pointer and ":" not in pointer:
                    refs.setdefault(pointer, f"{namespace}:{pointer}")
        types = {name: str(spec.type) for fields in declared.metadata.values() for name, spec in fields.items()}
        # One band per file unless the variable lists its bands or the test says otherwise.
        counts = {refs[variable.name]: 1 for variable in (*parsed.inputs, *parsed.targets)
                  if variable.path and not variable.bands}
        counts.update(band_counts or {})
        encoded = taco_tensors_encode(parsed, refs, types, geometry, legends, instruments, counts,
                                      codes, code_dtypes)
        assert_roundtrip(parsed, encoded, refs, types, codes, code_dtypes)
        groups["ml"] = ML(inputs=encoded.inputs, targets=encoded.targets)

        def labels(table):
            return {ref: {code: Label(name, description, nodata=nodata) for code, (name, description, nodata)
                          in codes.items()} for ref, codes in table.items()} or None

        if encoded.labels_files or encoded.labels_columns:
            groups["labels"] = Labels(files=labels(encoded.labels_files), columns=labels(encoded.labels_columns),
                                      legends={ref: Legend(**value) for ref, value in encoded.legends.items()}
                                      or None)
        if encoded.annotation:
            groups["annotation"] = Annotation(columns=encoded.annotation)
        if encoded.instrument_files:
            groups["instrument"] = Instrument(files=encoded.instrument_files, instruments=encoded.instrument_custom)
        if encoded.values_files:
            groups["values"] = Values(files=encoded.values_files)
        groups["tensor"] = {key.split(":", 1)[1]: value for key, value in encoded.tensor.items()}
    return taco.Collection(contract=declared, id=id, description="Fixture for taco_tensors reading",
                           licenses=["CC-BY-4.0"], providers=["Asterisk Labs"], **groups)


def taco_tensors_encode(parsed, refs, types, geometry, legends, instruments=None, band_counts=None,
                        codes=None, code_dtypes=None):
    from taco_tensors.tensor import encode

    axes = {ref: "byx" for ref in refs.values() if ref.endswith(".rumi")}
    return encode(parsed, where=refs, axes=axes, column_types=types, geometry=geometry, legends=legends,
                  instruments=instruments, band_counts=band_counts, codes=codes, code_dtypes=code_dtypes)


#: Variable fields decode does not read back from the collection: the CRS and the
#: frame count are read from the payloads and the metadata.
NOT_STORED = ("crs", "frames_field")


def _same(a: Any, b: Any, where: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for key in sorted(set(a) | set(b)) for d in _same(a.get(key), b.get(key), f"{where}.{key}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{where}: {a!r} != {b!r}"]
        return [d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in _same(x, y, f"{where}[{i}]")]
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return []
    return [] if a == b else [f"{where}: {a!r} != {b!r}"]


def assert_roundtrip(contract: MLContract, encoded, where: dict[str, str], types: dict[str, str],
                     codes: dict | None = None, code_dtypes: dict | None = None) -> None:
    """`contract`, written as collection keys and read back, is the same contract,
    with paths and fields under their new references, and a coded mask's codes."""
    decoded = decode(document(encoded, types))
    expected = contract.model_dump(mode="python")
    for role in ("inputs", "targets"):
        for variable in expected[role]:
            ref = where[variable["name"]]
            variable["path" if variable["path"] is not None else "field"] = ref
            for pointer in ("counts_field", "time_field", "task_field", "members_field", "crs_field"):
                if variable[pointer]:
                    variable[pointer] = where.get(variable[pointer], variable[pointer])
            for key in NOT_STORED:
                variable[key] = None
            if codes and variable["name"] in codes:
                variable["class_codes"] = dict(codes[variable["name"]])
                variable["class_dtype"] = (code_dtypes or {}).get(variable["name"])
    got = decoded.model_dump(mode="python")
    got["tasks"] = expected["tasks"]          # tasks are the collection's own field
    problems = _same(expected, got)
    assert not problems, "the contract does not come back from its document:\n" + "\n".join(problems)


def write(path: Path, collection: taco.Collection, samples: list[taco.Sample]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with taco.open_writer(collection, path) as writer:
        writer.extend(samples)
        writer.run()
    return path


def sample(index: int | str, files: dict[str, Path] | list[taco.Asset], namespace: str = NAMESPACE,
           **metadata: Any) -> taco.Sample:
    """A sample with the given files (declaration -> local path, or assets) and, at the
    ``samples`` level, one metadata model instance."""
    assets = files if isinstance(files, list) else [taco.Asset(local, path=declared)
                                                    for declared, local in files.items()]
    values = {namespace: metadata["model"]} if "model" in metadata else {}
    return taco.Sample(id=f"s{index}", assets=assets, metadata=taco.Metadata(**values))
