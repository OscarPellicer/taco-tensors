"""Small TACO 4.0.0 containers written with upstream taco, for the reader tests.

A test states its slot contract the way the slot model does (inputs, targets,
paths, fields); :func:`collection` splits it over ``ml:``, ``labels:``,
``annotation:`` and ``tensor:`` with :func:`taco_tensors.tensor.encode`, as a
builder does, so the reader sees what a real container holds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import taco

from taco_tensors.contract import MLContract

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
               id: str = "reading") -> taco.Collection:
    """A collection declaring `contract`. A field slot, and a bare column pointer such
    as ``counts_field``, is read from ``<namespace>:<name>`` at the ``samples`` level
    unless `where` says otherwise. With ``tensor=False`` nothing of the contract is
    written, as in a container that declares none."""
    from taco.extensions.collection.annotation import Annotation
    from taco.extensions.collection.labels import Label, Labels, Legend
    from taco.extensions.collection.ml import ML

    levels = levels or {}
    declared = taco.Contract(structure=structure,
                             metadata=[taco.Level(name, **{namespace: model}) for name, model in levels.items()])
    groups: dict[str, Any] = {}
    if tensor:
        parsed = MLContract.model_validate(contract)
        refs = dict(where or {})
        for slot in (*parsed.inputs, *parsed.targets):
            refs.setdefault(slot.name, slot.path if slot.path else f"{namespace}:{slot.field}")
            for pointer in (slot.counts_field, slot.time_field, slot.task_field, slot.members_field):
                if pointer and ":" not in pointer:
                    refs.setdefault(pointer, f"{namespace}:{pointer}")
        types = {name: str(spec.type) for fields in declared.metadata.values() for name, spec in fields.items()}
        encoded = taco_tensors_encode(parsed, refs, types, geometry, legends)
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
        groups["tensor"] = {key.split(":", 1)[1]: value for key, value in encoded.tensor.items()}
    return taco.Collection(contract=declared, id=id, description="Fixture for taco_tensors reading",
                           licenses=["CC-BY-4.0"], providers=["Asterisk Labs"], **groups)


def taco_tensors_encode(parsed, refs, types, geometry, legends):
    from taco_tensors.tensor import encode

    axes = {ref: "byx" for ref in refs.values() if ref.endswith(".rumi")}
    return encode(parsed, where=refs, axes=axes, column_types=types, geometry=geometry, legends=legends)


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
