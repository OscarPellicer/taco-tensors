"""A collection read through its parts, and where its contract and columns are found."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fixtures4 import collection, sample, tif, write
from pydantic import BaseModel

from taco_tensors import Dataset

rasterio = pytest.importorskip("rasterio")

CONTRACT = {
    "inputs": [{"name": "image", "kind": "raster", "modality": "optical", "path": "image.tif"}],
    "targets": [{"name": "label", "kind": "class_index", "field": "label", "classes": ["a", "b"]}],
    "tasks": ["scene-classification"],
}


class Label(BaseModel):
    label: int


def _write(path: Path, indices: range, tmp: Path, namespace: str = "ds", tensor: bool = True) -> Path:
    samples = []
    for index in indices:
        # Filled with the GLOBAL index, so a row routed to the wrong part shows.
        image = tif(tmp / "src" / f"{index}.tif", np.full((1, 4, 4), index, dtype="uint8"))
        samples.append(sample(index, {"image.tif": image}, namespace=namespace, model=Label(label=index % 2)))
    declared = collection(CONTRACT, ["image.tif"], {"samples": Label}, namespace=namespace, tensor=tensor,
                          id="ml-parts")
    return write(path, declared, samples)


def test_parts_read_as_one_collection(tmp_path: Path) -> None:
    parts = [_write(tmp_path / "x.0000.zip", range(3), tmp_path),
             _write(tmp_path / "x.0001.zip", range(3, 5), tmp_path)]
    whole = Dataset(parts)
    assert len(whole) == 5
    for index in range(5):
        sample = whole[index]
        assert int(sample["image"].array[0, 0, 0]) == index
        assert sample["label"].array == index % 2
    # A single archive is still read on its own, with its own numbering.
    assert int(Dataset(parts[1])[0]["image"].array[0, 0, 0]) == 3


def test_parts_need_distinct_file_names(tmp_path: Path) -> None:
    first = _write(tmp_path / "a.zip", range(1), tmp_path)
    second = _write(tmp_path / "b" / "a.zip", range(1, 2), tmp_path)
    with pytest.raises(ValueError, match="distinct file names"):
        Dataset([first, second])


def test_a_collection_without_a_contract_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "none.zip", range(1), tmp_path, tensor=False)
    with pytest.raises(ValueError, match=r"declares no tensor:version"):
        Dataset(path)


def test_a_field_is_found_in_the_tensor_namespace(tmp_path: Path) -> None:
    dataset = Dataset(_write(tmp_path / "tensor.zip", range(2), tmp_path, namespace="tensor"))
    assert "tensor:label" in dataset.table.column_names
    assert [dataset[index]["label"].array for index in range(2)] == [0, 1]
    assert dataset.lookup(1, "label") == 1


def test_polygons_given_as_a_list_are_drawn_ring_by_ring():
    from types import SimpleNamespace

    from taco_tensors.viz import _rings

    square = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
    rings = _rings(SimpleNamespace(array=[square, square + 10, square[:3] + 20], counts=None))
    assert [len(ring) for ring in rings] == [4, 4, 3]
    np.testing.assert_array_equal(rings[1], square + 10)
