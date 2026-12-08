"""The slot contract stated as TACO 4.0.0 keys: labels 1.3.0 and annotation 1.0.0."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import taco
from fixtures4 import collection, sample, tif, write
from pydantic import BaseModel

from taco_tensors import Dataset
from taco_tensors.contract import MLContract, SlotKind
from taco_tensors.tensor import decode, encode, orient, restore

pytest.importorskip("rasterio")

IMAGE = {"name": "image", "kind": "raster", "path": "image.tif"}


def test_polygons_are_made_clockwise_and_open_and_come_back_exactly() -> None:
    # On screen y grows downwards, so (0,0) (0,1) (1,1) (1,0) runs anticlockwise.
    rings = [[0, 0, 1, 0, 1, 1, 0, 1], [0, 0, 0, 1, 1, 1, 1, 0], [0, 0, 0, 1, 1, 1, 0, 0]]
    stored, flipped, closed = orient(rings)
    assert stored == [[0, 0, 1, 0, 1, 1, 0, 1], [1, 0, 1, 1, 0, 1, 0, 0], [1, 1, 0, 1, 0, 0]]
    assert (flipped, closed) == ([1, 2], [2])
    assert restore(stored, flipped, closed) == rings
    with pytest.raises(ValueError, match="pairs"):
        orient([[0, 0, 1]])


class Shapes(BaseModel):
    outlines: list[list[float]]
    reversed: list[int]
    closed: list[int]
    oriented: list[list[float]]


def test_geometry_goes_to_upstream_annotation(tmp_path: Path) -> None:
    contract = {"inputs": [IMAGE],
                "targets": [{"name": "outlines", "kind": "polygon", "field": "outlines"},
                            {"name": "oriented", "kind": "bbox_obb", "field": "oriented"}]}
    angle = {"unit": "radians", "direction": "clockwise", "range": [-1.5707963, 1.5707963], "convention": "le90"}
    rings, flipped, closed = orient([[0, 0, 0, 2, 2, 2, 2, 0], [1, 1, 3, 1, 2, 3]])
    image = tif(tmp_path / "image.tif", np.zeros((1, 4, 4), "uint8"))
    row = sample(0, {"image.tif": image},
                 model=Shapes(outlines=rings, reversed=flipped, closed=closed, oriented=[[2, 2, 2, 1, 0.5]]))
    declared = collection(contract, ["image.tif"], {"samples": Shapes},
                          geometry={"outlines": {"reversed": "ds:reversed", "closed": "ds:closed"},
                                    "oriented": {"angle": angle}})
    dataset = Dataset(write(tmp_path / "x.zip", declared, [row]))
    assert taco.validate(dataset.path).ok
    assert dataset.collection["annotation:columns"] == {
        "ds:outlines": {"format": "polygon", "coordinates": "pixel", "file": "image.tif"},
        "ds:oriented": {"format": "cxcywha", "coordinates": "pixel", "file": "image.tif", "angle": angle}}
    assert dataset.collection["tensor:annotation"] == {"ds:outlines": {"reversed": "ds:reversed", "closed": "ds:closed"}}
    kinds = {slot.name: slot.kind for slot in dataset.contract.targets}
    assert kinds == {"outlines": SlotKind.POLYGON, "oriented": SlotKind.BBOX_OBB}
    value = dataset[0]
    assert [ring.shape for ring in value["outlines"].array] == [(4, 2), (3, 2)]
    assert value["oriented"].array.shape == (1, 5)
    assert restore(dataset.lookup(0, "outlines"), dataset.lookup(0, "reversed"),
                   dataset.lookup(0, "closed")) == [[0, 0, 0, 2, 2, 2, 2, 0], [1, 1, 3, 1, 2, 3]]


def test_an_oriented_box_needs_its_angle_and_a_box_its_file() -> None:
    oriented = MLContract.model_validate({"inputs": [IMAGE], "targets": [{"name": "obb", "kind": "bbox_obb",
                                                                         "field": "obb"}]})
    with pytest.raises(ValueError, match="angle convention"):
        encode(oriented, where={"image": "image.tif", "obb": "ds:obb"}, axes={})
    two = MLContract.model_validate({"inputs": [IMAGE, {**IMAGE, "name": "other", "path": "other.tif"}],
                                     "targets": [{"name": "boxes", "kind": "bbox_2d", "field": "boxes"}]})
    where = {"image": "image.tif", "other": "other.tif", "boxes": "ds:boxes"}
    with pytest.raises(ValueError, match="which file"):
        encode(two, where=where, axes={})
    chosen = encode(two, where=where, axes={}, geometry={"boxes": {"file": "other.tif"}})
    assert chosen.annotation["ds:boxes"]["file"] == "other.tif"


def test_geometry_in_metres_stays_in_tensor() -> None:
    contract = MLContract.model_validate({"inputs": [IMAGE], "targets": [
        {"name": "parcels", "kind": "polygon", "field": "polygon_xy", "counts_field": "polygon_len",
         "units": "m", "crs": "EPSG:32631"}]})
    encoded = encode(contract, where={"image": "image.tif", "parcels": "ds:polygon_xy",
                                     "polygon_len": "ds:polygon_len"}, axes={})
    assert encoded.annotation == {}
    assert encoded.tensor["tensor:annotation"]["ds:polygon_xy"] == {
        "geometry": "polygon", "format": "polygon", "units": "m", "counts": "ds:polygon_len"}
    document = {"ml:inputs": encoded.inputs, "ml:targets": encoded.targets, **encoded.tensor}
    slot = decode(document).targets[0]
    assert (slot.kind, slot.units, slot.counts_field) == (SlotKind.POLYGON, "m", "ds:polygon_len")


def test_a_standard_legend_is_named_in_labels() -> None:
    contract = MLContract.model_validate({"inputs": [IMAGE], "targets": [
        {"name": "label", "kind": "mask", "path": "label.tif", "classes": ["no_water", "water"],
         "ignore_index": 255}]})
    legend = {"name": "Kuro Siwo", "url": "https://github.com/Orion-AI-Lab/KuroSiwo"}
    encoded = encode(contract, where={"image": "image.tif", "label": "label.tif"}, axes={},
                     legends={"label": legend})
    assert encoded.legends == {"label.tif": legend}
    assert encoded.labels_files["label.tif"][255] == ("unlabelled", None, True)
    assert "tensor:labels" not in encoded.tensor


def test_radar_bands_are_matched_to_aeoi_by_polarisation() -> None:
    contract = MLContract.model_validate({"inputs": [{
        "name": "sar", "kind": "raster", "path": "sar.tif", "modality": "sar",
        "bands": [{"index": 0, "polarisation": "VV", "gsd_m": 10.0},
                  {"index": 1, "polarisation": "VH", "gsd_m": 10.0}]}]})
    encoded = encode(contract, where={"sar": "sar.tif"}, axes={},
                     instruments={"sar.tif": ["CSAR_S1A", "CSAR_S1B"]})
    assert encoded.instrument_files == {"sar.tif": (["CSAR_S1A", "CSAR_S1B"], ["VV", "VH"])}
    # AEOI gives a radar band no pixel size, so the product's own is kept beside it.
    assert encoded.tensor["tensor:instrument"] == {"sar.tif": {"gsd_m": {"0": 10.0, "1": 10.0}}}
    document = {"ml:inputs": encoded.inputs, "taco:structure": ["sar.tif"], **encoded.tensor,
                "instrument:files": {"sar.tif": {"instruments": ["CSAR_S1A", "CSAR_S1B"], "bands": ["VV", "VH"]}}}
    slot = decode(document).inputs[0]
    assert slot.modality.value == "sar"
    assert [(band.polarisation, band.gsd_m) for band in slot.bands] == [("VV", 10.0), ("VH", 10.0)]
