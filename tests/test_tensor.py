"""The variable contract stated as TACO 4 keys: labels 1.3.0, annotation 1.0.0, instrument 1.1.0, values 1.0.0."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import taco
from fixtures4 import assert_roundtrip, collection, sample, tif, write
from pydantic import BaseModel

from taco_tensors import Dataset
from taco_tensors.contract import MLContract, VariableKind
from taco_tensors.tensor import decode, document, encode, orient, restore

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
    kinds = {variable.name: variable.kind for variable in dataset.contract.targets}
    assert kinds == {"outlines": VariableKind.POLYGON, "oriented": VariableKind.BBOX_OBB}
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
    variable = decode(document).targets[0]
    assert (variable.kind, variable.units, variable.counts_field) == (VariableKind.POLYGON, "m", "ds:polygon_len")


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
    assert encoded.instrument_files == {"sar.tif": {"instruments": ["CSAR_S1A", "CSAR_S1B"], "bands": ["VV", "VH"]}}
    # AEOI gives a radar band no pixel size, so the product's own is kept beside it.
    assert encoded.tensor["tensor:instrument"] == {"sar.tif": {"gsd_m": {"0": 10.0, "1": 10.0}}}
    document = {"ml:inputs": encoded.inputs, "taco:structure": ["sar.tif"], **encoded.tensor,
                "instrument:files": {"sar.tif": {"instruments": ["CSAR_S1A", "CSAR_S1B"], "bands": ["VV", "VH"]}}}
    variable = decode(document).inputs[0]
    assert variable.modality.value == "sar"
    assert [(band.polarisation, band.gsd_m) for band in variable.bands] == [("VV", 10.0), ("VH", 10.0)]


#: Sentinel-2 bands as AEOI records them; a band matched to an instrument is read back with its record.
S2_RED = {"common_name": "red", "center_wavelength": 664.6, "full_width_half_max": 30.0, "gsd_m": 10.0}
S2_NIR = {"common_name": "nir", "center_wavelength": 832.8, "full_width_half_max": 118.0, "gsd_m": 10.0}


def _roundtrip(contract: dict, where: dict[str, str], **options) -> tuple[dict, MLContract]:
    """Encode `contract`, check it decodes back exactly, and return the document."""
    parsed = MLContract.model_validate(contract)
    encoded = encode(parsed, where=where, axes={}, **options)
    assert_roundtrip(parsed, encoded, where, {})
    return document(encoded), decode(document(encoded))


def test_scale_offset_unit_and_nodata_go_to_values_once_per_band() -> None:
    contract = {"inputs": [{"name": "s2", "kind": "raster", "path": "s2.tif", "calibration": "scaled",
                            "scale_factor": 1e-4, "scale_offset": -0.1, "units": "1", "nodata": 0,
                            "bands": [{**S2_RED, "index": 0}, {**S2_NIR, "index": 1}]}]}
    doc, _ = _roundtrip(contract, {"s2": "s2.tif"}, instruments={"s2.tif": ["MSI_S2A", "MSI_S2B"]})
    assert doc["values:files"] == {"s2.tif": [{"band": "B4", "scale": 0.0001, "offset": -0.1, "nodata": 0.0},
                                              {"band": "B8", "scale": 0.0001, "offset": -0.1, "nodata": 0.0}]}
    # Nothing values holds is repeated in tensor:; "1" (dimensionless) is not a values unit.
    assert doc["tensor:raster"]["s2.tif"] == {"calibration": "scaled", "units": "1"}


def test_a_labelled_file_keeps_its_nodata_out_of_values() -> None:
    contract = {"inputs": [], "targets": [{"name": "label", "kind": "mask", "path": "label.tif",
                                          "classes": ["land", "water"], "nodata": 255, "units": "1"}]}
    doc, variable = _roundtrip(contract, {"label": "label.tif"})
    assert "values:files" not in doc or "label.tif" not in doc["values:files"]
    assert doc["tensor:raster"]["label.tif"] == {"nodata": 255.0, "units": "1"}
    assert variable.targets[0].nodata == 255


def test_a_labelled_file_may_still_have_a_unit_in_values() -> None:
    contract = {"inputs": [], "targets": [{"name": "depth", "kind": "mask", "path": "depth.tif",
                                          "classes": ["shallow", "deep"], "units": "m", "nodata": 9}]}
    doc, _ = _roundtrip(contract, {"depth": "depth.tif"}, band_counts={"depth.tif": 1})
    assert doc["values:files"]["depth.tif"] == [{"band": "depth", "unit": "m"}]
    assert doc["tensor:raster"]["depth.tif"] == {"nodata": 9.0}


def test_nan_nodata_is_the_string_nan() -> None:
    contract = {"inputs": [{"name": "dem", "kind": "raster", "path": "dem.tif", "units": "m",
                            "nodata": float("nan"),
                            "bands": [{"index": 0, "variable": "surface_altitude", "unit": "m",
                                       "nodata": float("nan"), "gsd_m": 30.0}]}]}
    doc, variable = _roundtrip(contract, {"dem": "dem.tif"})
    assert doc["values:files"]["dem.tif"] == [{"band": "surface_altitude", "unit": "m", "nodata": "nan"}]
    # The band states unit and nodata itself and so does the variable: flagged, not repeated.
    assert doc["tensor:raster"]["dem.tif"] == {
        "variable_values": ["unit", "nodata"],
        "bands": [{"index": 0, "variable": "surface_altitude", "gsd_m": 30.0, "values": ["unit", "nodata"]}]}
    assert math.isnan(variable.inputs[0].nodata)
    assert math.isnan(variable.inputs[0].bands[0].nodata)


def test_the_keys_written_before_0_3_0_still_decode() -> None:
    # Containers written before the rename keep "slots" and "slot_values" until rewritten.
    contract = {"inputs": [{"name": "dem", "kind": "raster", "path": "dem.tif", "units": "m",
                            "nodata": float("nan"), "task": "regression",
                            "bands": [{"index": 0, "variable": "surface_altitude", "unit": "m",
                                       "nodata": float("nan"), "gsd_m": 30.0}]}]}
    doc, current = _roundtrip(contract, {"dem": "dem.tif"})
    assert set(doc["tensor:policy"]) == {"variables"}
    old = json.loads(json.dumps(doc))
    old["tensor:policy"] = {"slots": old["tensor:policy"].pop("variables")}
    old["tensor:raster"]["dem.tif"]["slot_values"] = old["tensor:raster"]["dem.tif"].pop("variable_values")
    assert decode(old).model_dump_json() == current.model_dump_json()


def test_bands_that_scale_differently_keep_their_own_scale() -> None:
    # Landsat surface reflectance and surface temperature in one file.
    contract = {"inputs": [{"name": "landsat", "kind": "raster", "path": "l8.tif", "calibration": "scaled",
                            "scale_factor": 2.75e-5, "scale_offset": -0.2, "nodata": 0,
                            "bands": [{"index": 0, "variable": "reflectance"},
                                      {"index": 1, "variable": "reflectance"},
                                      {"index": 2, "variable": "surface_temperature", "unit": "K",
                                       "scale_factor": 0.00341802, "scale_offset": 149.0}]}]}
    doc, _ = _roundtrip(contract, {"landsat": "l8.tif"})
    assert doc["values:files"]["l8.tif"] == [
        {"band": "reflectance", "scale": 2.75e-5, "offset": -0.2, "nodata": 0.0},
        {"band": "reflectance", "scale": 2.75e-5, "offset": -0.2, "nodata": 0.0},
        {"band": "surface_temperature", "scale": 0.00341802, "offset": 149.0, "unit": "K", "nodata": 0.0}]


def test_values_a_band_has_and_the_variable_has_not() -> None:
    # Every band states the same nodata, the variable none: not to be read as the variable's.
    contract = {"inputs": [{"name": "image", "kind": "raster", "path": "image.tif",
                            "bands": [{"index": 0, "nodata": -1}, {"index": 1, "nodata": -1}]}]}
    doc, variable = _roundtrip(contract, {"image": "image.tif"})
    assert variable.inputs[0].nodata is None
    # The variable's value differs from every band's own: kept beside them.
    contract["inputs"][0]["nodata"] = 7
    doc, variable = _roundtrip(contract, {"image": "image.tif"})
    assert doc["tensor:raster"]["image.tif"]["nodata"] == 7.0


def test_a_collection_without_tensor_values_reads_shared_values_as_the_variables() -> None:
    # As another writer would store Landsat: no tensor: marker at all.
    doc = {"ml:inputs": ["l8.tif"], "taco:structure": ["l8.tif"],
           "values:files": {"l8.tif": [{"band": "SR_B1", "scale": 2.75e-5, "offset": -0.2, "nodata": 0},
                                       {"band": "ST_B10", "scale": 0.00341802, "offset": 149.0, "unit": "K",
                                        "nodata": 0}]}}
    variable = decode(doc).inputs[0]
    assert (variable.nodata, variable.scale_factor, variable.units) == (0.0, None, None)
    assert [(b.scale_factor, b.scale_offset, b.unit) for b in variable.bands] == [
        (2.75e-5, -0.2, None), (0.00341802, 149.0, "K")]


def test_an_integer_nodata_beyond_two_to_the_53_is_read_from_its_string() -> None:
    doc = {"ml:inputs": ["x.tif"], "taco:structure": ["x.tif"],
           "values:files": {"x.tif": [{"band": "b0", "nodata": "18446744073709551615"}]}}
    assert decode(doc).inputs[0].nodata == float(2**64 - 1)


def test_values_need_the_band_count_of_a_file_without_bands() -> None:
    contract = MLContract.model_validate({"inputs": [{"name": "h", "kind": "raster", "path": "h.tif",
                                                      "units": "m"}]})
    with pytest.raises(ValueError, match="band_counts"):
        encode(contract, where={"h": "h.tif"}, axes={})


def test_values_and_instrument_must_name_the_same_bands() -> None:
    # An instrument file with an alpha band: instrument:files lists three of four bands.
    contract = MLContract.model_validate({"inputs": [{
        "name": "rgba", "kind": "raster", "path": "rgba.tif", "nodata": 0,
        "bands": [{"index": 0, "common_name": "red", "center_wavelength": 664.6},
                  {"index": 1, "common_name": "green", "center_wavelength": 559.8},
                  {"index": 2, "common_name": "blue", "center_wavelength": 492.4},
                  {"index": 3, "variable": "alpha"}]}]})
    with pytest.raises(ValueError, match="lists 3 of its 4 bands"):
        encode(contract, where={"rgba": "rgba.tif"}, axes={}, instruments={"rgba.tif": ["MSI_S2A"]})


def test_a_file_assembled_from_several_instruments_lists_each_band() -> None:
    contract = {"inputs": [{"name": "stack", "kind": "raster", "path": "stack.tif", "nodata": 0,
                            "bands": [{**S2_RED, "index": 0}, {"index": 1, "polarisation": "VV", "gsd_m": 10.0}]}]}
    doc, variable = _roundtrip(contract, {"stack": "stack.tif"},
                           instruments={"stack.tif": [["MSI_S2A", "MSI_S2B"], ["CSAR_S1A"]]})
    assert doc["instrument:files"]["stack.tif"] == [{"band": "B4", "instruments": ["MSI_S2A", "MSI_S2B"]},
                                                    {"band": "VV", "instruments": ["CSAR_S1A"]}]
    assert doc["values:files"]["stack.tif"] == [{"band": "B4", "nodata": 0.0}, {"band": "VV", "nodata": 0.0}]
    assert [b.polarisation for b in variable.inputs[0].bands] == [None, "VV"]


def test_values_written_through_upstream_validate(tmp_path: Path) -> None:
    contract = {"inputs": [{"name": "image", "kind": "raster", "path": "image.tif", "calibration": "scaled",
                            "scale_factor": 1e-4, "nodata": float("nan"),
                            "bands": [{"index": 0, "common_name": "red", "center_wavelength": 664.6},
                                      {"index": 1, "variable": "cloud_probability", "unit": "%"}]}],
                "targets": [{"name": "label", "kind": "mask", "path": "label.tif", "classes": ["a", "b"],
                             "ignore_index": 255, "nodata": 255}]}
    image = tif(tmp_path / "image.tif", np.full((2, 2, 2), np.nan, "float32"))
    label = tif(tmp_path / "label.tif", np.zeros((1, 2, 2), "uint8"))
    path = write(tmp_path / "x.zip", collection(contract, ["image.tif", "label.tif"]),
                 [sample(0, {"image.tif": image, "label.tif": label})])
    assert taco.validate(path).ok
    dataset = Dataset(path)
    assert dataset.collection["values:files"]["image.tif"] == [
        {"band": "red", "scale": 0.0001, "nodata": "nan"},
        {"band": "cloud_probability", "scale": 0.0001, "unit": "%", "nodata": "nan"}]
    assert dataset.contract.inputs[0].bands[1].unit == "%"
