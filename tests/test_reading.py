"""What `taco_tensors.Dataset` makes of each kind of variable, on small TACO 4.0.0 archives."""

from __future__ import annotations

import dataclasses
import io
import struct
import wave
from pathlib import Path

import numpy as np
import pytest
import taco
from fixtures4 import collection, sample, tif, write
from pydantic import BaseModel

import taco_tensors
import taco_tensors.contract
import taco_tensors.dataset
import taco_tensors.viz
from taco_tensors import Dataset, VariableValue
from taco_tensors.contract import Task, Variable, VariableKind
from taco_tensors.dataset import _wave

rasterio = pytest.importorskip("rasterio")


def _archive(path: Path, structure: list[str], contract: dict, samples: list[taco.Sample],
             levels: dict[str, type] | None = None, **options) -> Path:
    return write(path, collection(contract, structure, levels, **options), samples)


class Boxes(BaseModel):
    boxes: list[list[float]]
    per_query: list[int]


class Frames(BaseModel):
    frames: int


class Date(BaseModel):
    date: str


def test_names_print_as_they_are_stored() -> None:
    assert str(Task.COUNTING) == f"{Task.COUNTING}" == "counting"
    assert f"{VariableKind.MASK:>6}" == "  mask"


def test_boxes_come_back_one_per_row_and_their_counts_must_add_up(tmp_path: Path) -> None:
    image = tif(tmp_path / "src" / "image.tif", np.zeros((1, 4, 4), "uint8"))
    contract = {"inputs": [{"name": "image", "kind": "raster", "path": "image.tif"}],
                "targets": [{"name": "boxes", "kind": "bbox_2d", "field": "boxes",
                             "counts_field": "per_query"}]}

    def build(name: str, counts: list[int]) -> Dataset:
        row = sample(0, {"image.tif": image}, model=Boxes(boxes=[[0, 0, 1, 1], [2, 2, 3, 3]], per_query=counts))
        return Dataset(_archive(tmp_path / name, ["image.tif"], contract, [row], {"samples": Boxes}))

    good = build("good.zip", [1, 1])
    value = good[0]["boxes"]
    assert value.array.shape == (2, 4)
    assert value.counts == [1, 1]
    # The boxes are declared through upstream's annotation extension.
    assert good.collection["annotation:columns"]["ds:boxes"] == {
        "format": "xyxy", "coordinates": "pixel", "file": "image.tif"}
    with pytest.raises(ValueError, match="adds up to 3"):
        build("bad.zip", [1, 2])[0]


def test_masked_hides_nodata_and_ignored_labels(tmp_path: Path) -> None:
    image = tif(tmp_path / "src" / "image.tif", np.array([[[0, 5], [6, 7]]], "uint16"))
    label = tif(tmp_path / "src" / "label.tif", np.array([[[1, 255], [0, 1]]], "uint8"))
    contract = {"inputs": [{"name": "image", "kind": "raster", "path": "image.tif", "nodata": 0}],
                "targets": [{"name": "label", "kind": "mask", "path": "label.tif",
                             "classes": ["a", "b"], "ignore_index": 255}]}
    path = _archive(tmp_path / "x.zip", ["image.tif", "label.tif"], contract,
                    [sample(0, {"image.tif": image, "label.tif": label})])
    dataset = Dataset(path, masked=True)
    # The ignore index is a `nodata` code of labels 1.3.0, named since 255 is no class.
    assert dataset.collection["labels:files"]["label.tif"]["255"] == {"name": "unlabelled", "nodata": True}
    assert dataset.contract.targets[0].classes == ["a", "b"]
    masked = dataset[0]
    assert masked["image"].valid.tolist() == [[[False, True], [True, True]]]
    assert masked["label"].valid.tolist() == [[True, False], [True, True]]
    assert not np.ma.isMaskedArray(Dataset(path)[0]["image"].array)


def test_physical_values_leave_nodata_out(tmp_path: Path) -> None:
    # The sentinel scaled is a plausible-looking value (-3.2768), so it must not survive.
    image = tif(tmp_path / "src" / "image.tif", np.array([[[-32768, 100], [200, 300]]], "int16"))
    contract = {"inputs": [{"name": "image", "kind": "raster", "path": "image.tif",
                            "calibration": "scaled", "scale_factor": 1e-4, "nodata": -32768}],
                "targets": []}
    path = _archive(tmp_path / "x.zip", ["image.tif"], contract, [sample(0, {"image.tif": image})])
    plain = Dataset(path)[0]["image"].physical
    assert not np.ma.isMaskedArray(plain)
    assert np.isnan(plain[0, 0, 0])
    assert np.allclose(plain[0].ravel()[1:], [0.01, 0.02, 0.03])
    masked = Dataset(path, masked=True)[0]["image"].physical
    assert np.ma.getmaskarray(masked).tolist() == [[[True, False], [False, False]]]
    assert np.allclose(masked.compressed(), [0.01, 0.02, 0.03])


def test_band_nodata_is_masked_on_its_own_band(tmp_path: Path) -> None:
    # As geonrw declares its elevation target: -9999 on the band, none on the variable.
    elevation = tif(tmp_path / "src" / "dem.tif", np.array([[[-9999, 50], [60, 70]]], "float32"))
    image = tif(tmp_path / "src" / "image.tif",
                np.array([[[0, 1], [2, 3]], [[0, 5], [5, 0]]], "uint16"))
    contract = {"inputs": [{"name": "image", "kind": "raster", "path": "image.tif", "nodata": 3,
                            "bands": [{"index": 0}, {"index": 1, "nodata": 5}]}],
                "targets": [{"name": "elevation", "kind": "raster", "path": "dem.tif",
                             "calibration": "physical", "units": "m",
                             "bands": [{"index": 0, "nodata": -9999}]}]}
    path = _archive(tmp_path / "x.zip", ["image.tif", "dem.tif"], contract,
                    [sample(0, {"image.tif": image, "dem.tif": elevation})])
    masked = Dataset(path, masked=True)[0]
    assert masked["elevation"].valid.tolist() == [[[False, True], [True, True]]]
    assert masked["elevation"].physical.compressed().tolist() == [50, 60, 70]
    # The variable's nodata applies to every band; a band's only to that band.
    assert masked["image"].valid.tolist() == [[[True, True], [True, False]],
                                              [[True, False], [False, True]]]
    plain = Dataset(path)[0]
    assert not np.ma.isMaskedArray(plain["elevation"].array)
    assert np.isnan(plain["elevation"].physical[0, 0, 0])
    assert np.allclose(plain["elevation"].physical[0].ravel()[1:], [50, 60, 70])


def test_masked_hides_ignored_classes_beside_the_ignore_index(tmp_path: Path) -> None:
    label = tif(tmp_path / "src" / "label.tif", np.array([[[0, 1], [2, 3]]], "uint8"))
    contract = {"inputs": [],
                "targets": [{"name": "label", "kind": "mask", "path": "label.tif",
                             "classes": ["unlabelled", "a", "unused", "b"],
                             "ignore_index": 0, "ignore_classes": [2]}]}
    path = _archive(tmp_path / "x.zip", ["label.tif"], contract, [sample(0, {"label.tif": label})])
    dataset = Dataset(path, masked=True)
    # Code 0 has no ground truth (labels nodata); code 2 is left out by our policy only.
    codes = dataset.collection["labels:files"]["label.tif"]
    assert codes["0"].get("nodata") is True
    assert "nodata" not in codes["2"]
    assert dataset[0]["label"].valid.tolist() == [[False, True], [False, True]]


def test_several_nodata_codes_are_all_ignored(tmp_path: Path) -> None:
    from taco.extensions.collection.labels import Label, Labels
    from taco.extensions.collection.ml import ML

    label = tif(tmp_path / "src" / "label.tif", np.array([[[0, 1], [2, 255]]], "uint8"))
    codes = {0: Label("water"), 1: Label("land"), 2: Label("cloud", nodata=True), 255: Label("fill", nodata=True)}
    declared = taco.Collection(contract=taco.Contract(structure=["label.tif"]), id="codes", description="Codes",
                               licenses=["MIT"], providers=["me"], ml=ML(targets=["label.tif"]),
                               labels=Labels(files={"label.tif": codes}), tensor={"version": "0.1.0"})
    dataset = Dataset(write(tmp_path / "x.zip", declared, [sample(0, {"label.tif": label})]), masked=True)
    variable = dataset.contract.targets[0]
    # Classes stay positional: 2 is named, and ignored; 255 lies past them.
    assert (variable.classes, variable.ignore_index, variable.ignore_classes) == (["water", "land", "cloud"], 2, [255])
    assert dataset[0]["label"].valid.tolist() == [[True, True], [False, False]]


def _cube(path: Path, array: np.ndarray, times: list[str]) -> Path:
    rumi = pytest.importorskip("rumi")
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = rumi.frames(np.ascontiguousarray(array), "t b (row h) (col w) -> row col (t b h w)", tile_size=512)
    for frame in frames:
        graph = rumi.geozl.graph(frame.data, "delta_1d>sparse", planes=array.shape[0] * array.shape[1])
        frame.compressed = rumi.geozl.compress(frame.data, graph=graph)
    rumi.write(str(path), frames, bands=[f"b{i}" for i in range(array.shape[1])], time=times)
    return path


def test_a_series_stacked_in_one_rumi_cube_comes_back_frame_by_frame(tmp_path: Path) -> None:
    # A TACO 4 series is one Rumi Cube, (T, B, H, W); a GeoTIFF stacked on its band
    # axis and cut by a frame-count column is the 3.0.0 layout.
    stack = np.arange(3 * 2 * 2 * 2, dtype="uint8").reshape(3, 2, 2, 2)      # 3 frames x 2 bands
    cube = _cube(tmp_path / "src" / "series.rumi", stack, ["2020-01-01", "2020-02-01", "2020-03-01"])
    contract = {"inputs": [{"name": "series", "kind": "raster_series", "path": "rumi/series.rumi",
                            "structure": "series", "bands": [{"index": 0}, {"index": 1}]}]}
    path = write(tmp_path / "x.zip", collection(contract, ["rumi/series.rumi"]),
                 [sample(0, {"rumi/series.rumi": cube})])
    array = Dataset(path)[0]["series"].array
    assert array.shape == (3, 2, 2, 2)
    assert array[2, 1].tolist() == stack[2, 1].tolist()


class _Tags(BaseModel):
    stored_nodata: list[float | None] | None = None


def test_a_source_tag_is_masked_except_on_a_labelled_file(tmp_path: Path) -> None:
    # Rumi stores no nodata, so each file's source tag is the row value
    # tensor:stored_nodata. On a labelled file the codes without ground truth are
    # labels: nodata classes instead: Kuro Siwo tags 0 in its observation mask,
    # where 0 is the class "invalid".
    from pydantic import ConfigDict
    from taco.extensions.sample.rumi import Rumi

    class Row(_Tags):
        model_config = ConfigDict(extra="forbid", frozen=True)

    stack = np.array([[[[0, 1], [2, 3]]]], "uint8")
    image = _cube(tmp_path / "src" / "image.rumi", stack, ["2020-01-01"])
    valid = _cube(tmp_path / "src" / "valid.rumi", stack, ["2020-01-01"])
    contract = {"inputs": [{"name": "image", "kind": "raster", "path": "rumi/image.rumi"},
                           {"name": "valid", "kind": "mask", "path": "rumi/valid.rumi",
                            "classes": ["invalid", "valid", "x", "y"]}]}
    declared = collection(contract, ["rumi/image.rumi", "rumi/valid.rumi"],
                          extra_levels=[taco.Level("sample/rumi", rumi=Rumi(), tensor=Row)])
    assets = [taco.Asset(local, path=f"rumi/{local.name}", metadata=taco.Metadata(tensor=Row(stored_nodata=[0.0])))
              for local in (image, valid)]
    dataset = Dataset(write(tmp_path / "x.zip", declared, [sample(0, assets)]), masked=True)
    assert dataset[0]["image"].valid.tolist() == [[[False, True], [True, True]]]
    assert dataset[0]["valid"].valid.tolist() == [[True, True], [True, True]]


def _frames(tmp_path: Path) -> list[taco.Asset]:
    return [taco.Asset(tif(tmp_path / "src" / f"t{i}.tif", np.full((1, 2, 2), i, "uint8")),
                       path=f"s2/t{i}.tif", metadata=taco.Metadata(ds=Date(date=f"2020-{i + 1:02d}-01")))
            for i in range(12)]


SERIES = {"inputs": [{"name": "s2", "kind": "raster_series", "path": "s2/t*[1,12].tif",
                      "structure": "series", "time_field": "sample/s2:ds:date"}]}


def test_per_frame_dates_follow_the_frame_numbers(tmp_path: Path) -> None:
    # Twelve frames, so name order (t0, t1, t10, t11, t2, ...) and the frame
    # numbers disagree about the order.
    path = _archive(tmp_path / "x.zip", ["s2/t*[1,12].tif"], SERIES, [sample(0, _frames(tmp_path))],
                    {"sample/s2": Date})
    value = Dataset(path)[0]["s2"]
    assert [int(frame[0, 0, 0]) for frame in value.array] == list(range(12))
    assert value.times == [f"2020-{i + 1:02d}-01" for i in range(12)]


def _two_variable_samples(root: Path, offset: int = 0) -> list[taco.Sample]:
    out = []
    for index in range(3):
        value = offset + index
        image = tif(root / f"image{value}.tif", np.full((2, 3, 3), value, "uint8"))
        frames = [taco.Asset(tif(root / f"t{value}_{i}.tif", np.full((1, 2, 2), 100 + value, "uint8")),
                             path=f"s2/t{i}.tif") for i in range(index + 1)]
        out.append(sample(value, [taco.Asset(image, path="image.tif"), *frames]))
    return out


TWO_VARIABLES = {"inputs": [{"name": "image", "kind": "raster", "path": "image.tif"},
                        {"name": "s2", "kind": "raster_series", "path": "s2/t*[1,3].tif",
                         "structure": "series"}]}


def test_a_folder_container_reads_like_its_zip(tmp_path: Path) -> None:
    # The same samples written as ZIP and as FOLDER decode to the same arrays: a
    # folder's payload is DATA/<relative_path> itself, with no byte range to seek.
    structure = ["image.tif", "s2/t*[1,3].tif"]
    zipped = Dataset(_archive(tmp_path / "x.zip", structure, TWO_VARIABLES, _two_variable_samples(tmp_path / "a")))
    folder = Dataset(_archive(tmp_path / "x", structure, TWO_VARIABLES, _two_variable_samples(tmp_path / "b")))
    assert Path(folder.path).is_dir()
    assert len(folder) == len(zipped) == 3
    for index in range(3):
        for name in ("image", "s2"):
            assert np.array_equal(np.asarray(folder[index][name].array),
                                  np.asarray(zipped[index][name].array))
    assert len(folder[2]["s2"].array) == 3


def test_a_tacocat_reads_like_its_partitions(tmp_path: Path) -> None:
    # Two partitions consolidated into `.tacocat/`: opening the catalog, or the
    # dataset directory holding it, gives the same samples in partition order as
    # the list of archives, series frames included.
    structure = ["image.tif", "s2/t*[1,3].tif"]
    root = tmp_path / "ds"
    parts = [_archive(root / f"x.{part:04d}.zip", structure, TWO_VARIABLES,
                      _two_variable_samples(tmp_path / "src", 10 * part)) for part in range(2)]
    catalog = taco.consolidate([str(part) for part in parts])
    listed = Dataset(parts)
    for opened in (Dataset(catalog), Dataset(root)):
        assert len(opened) == len(listed) == 6
        for index in range(6):
            for name in ("image", "s2"):
                assert np.array_equal(np.asarray(opened[index][name].array),
                                      np.asarray(listed[index][name].array))
    assert [int(Dataset(root)[i]["image"].array[0, 0, 0]) for i in range(6)] == [0, 1, 2, 10, 11, 12]
    assert [len(Dataset(root)[i]["s2"].array) for i in range(6)] == [1, 2, 3, 1, 2, 3]


def test_a_reference_names_a_level_only_when_it_is_one(tmp_path: Path) -> None:
    image = tif(tmp_path / "src" / "image.tif", np.zeros((1, 2, 2), "uint8"))
    contract = {"inputs": [{"name": "image", "kind": "raster", "path": "image.tif"}],
                "targets": [{"name": "frames", "kind": "scalar", "field": "frames"}]}
    path = _archive(tmp_path / "x.zip", ["image.tif"], contract,
                    [sample(0, {"image.tif": image}, model=Frames(frames=7))], {"samples": Frames})
    dataset = Dataset(path)
    assert dataset[0]["frames"].array == 7
    # `ds:frames` is a column name with a namespace, not a level called `ds`.
    assert dataset.lookup(0, "ds:frames") == dataset.lookup(0, "frames") == dataset.lookup(0, "samples:ds:frames") == 7
    assert dataset.column("frames").to_pylist() == [7]


def test_read_decodes_only_the_variables_asked_for(tmp_path: Path) -> None:
    image = tif(tmp_path / "src" / "image.tif", np.zeros((1, 2, 2), "uint8"))
    contract = {"inputs": [{"name": "image", "kind": "raster", "path": "image.tif"}],
                "targets": [{"name": "frames", "kind": "scalar", "field": "frames"}]}
    dataset = Dataset(_archive(tmp_path / "x.zip", ["image.tif"], contract,
                               [sample(0, {"image.tif": image}, model=Frames(frames=7))], {"samples": Frames}))
    assert set(dataset.read(0, ["frames"])) == {"frames"}
    assert set(dataset.read(0, variables=["frames"])) == {"frames"}
    with pytest.raises(KeyError, match="no variable"):
        dataset.read(0, ["nothing"])


def test_the_names_before_the_rename_still_work_with_a_warning(tmp_path: Path, monkeypatch) -> None:
    image = tif(tmp_path / "src" / "image.tif", np.zeros((1, 2, 2), "uint8"))
    contract = {"inputs": [{"name": "image", "kind": "raster", "path": "image.tif"}],
                "targets": [{"name": "frames", "kind": "scalar", "field": "frames"}]}
    dataset = Dataset(_archive(tmp_path / "x.zip", ["image.tif"], contract,
                               [sample(0, {"image.tif": image}, model=Frames(frames=7))], {"samples": Frames}))
    with pytest.warns(DeprecationWarning, match="slots="):
        assert set(dataset.read(0, slots=["frames"])) == {"frames"}
    with pytest.raises(TypeError), pytest.warns(DeprecationWarning, match="slots="):
        dataset.read(0, variables=["frames"], slots=["frames"])
    value = dataset[0]["frames"]
    with pytest.warns(DeprecationWarning, match=r"\.variable"):
        assert value.slot is value.variable
    with pytest.warns(DeprecationWarning, match="variable="):
        copy = type(value)(slot=value.variable, array=value.array, sample=value.sample)
    assert copy.variable is value.variable
    other = value.variable.model_copy(update={"name": "other"})
    with pytest.warns(DeprecationWarning, match="variable="):
        moved = dataclasses.replace(value, slot=other)
    assert moved.variable is other
    with pytest.warns(DeprecationWarning, match=r"\.variable"):
        moved.slot = value.variable
    assert moved.variable is value.variable
    with pytest.warns(DeprecationWarning, match="VariableValue"):
        assert taco_tensors.SlotValue is VariableValue
    with pytest.warns(DeprecationWarning, match="VariableValue"):
        assert taco_tensors.dataset.SlotValue is VariableValue
    with pytest.warns(DeprecationWarning, match="Variable"):
        assert taco_tensors.contract.Slot is Variable
    with pytest.warns(DeprecationWarning, match="VariableKind"):
        assert taco_tensors.contract.SlotKind is VariableKind
    monkeypatch.setattr(taco_tensors.viz, "plot_variable", lambda value, axis: value.name)
    with pytest.warns(DeprecationWarning, match="plot_variable"):
        assert taco_tensors.plot_slot(value, None) == "frames"


def test_wave_files_decode_to_channels_and_a_sample_rate() -> None:
    samples = np.array([[0, 16384], [-16384, 32767]], dtype="<i2")     # 2 frames x 2 channels
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as sink:
        sink.setnchannels(2)
        sink.setsampwidth(2)
        sink.setframerate(8000)
        sink.writeframes(samples.tobytes())
    array, rate = _wave(buffer.getvalue(), "clip.wav")
    assert rate == 8000
    assert array.shape == (2, 2)
    assert array[0].tolist() == pytest.approx([0.0, -0.5])
    assert struct.unpack("<4s", buffer.getvalue()[:4])[0] == b"RIFF"


def test_a_large_raster_is_read_smaller_only_when_nothing_depends_on_its_size(tmp_path: Path) -> None:
    image = tif(tmp_path / "src" / "image.tif", np.arange(64, dtype="uint8").reshape(1, 8, 8))
    alone = {"inputs": [{"name": "image", "kind": "raster", "path": "image.tif"}]}
    path = _archive(tmp_path / "x.zip", ["image.tif"], alone, [sample(0, {"image.tif": image})])
    assert Dataset(path)[0]["image"].array.shape == (1, 8, 8)
    assert Dataset(path, max_pixels=16)[0]["image"].array.shape == (1, 4, 4)

    boxed = dict(alone, targets=[{"name": "boxes", "kind": "bbox_2d", "field": "boxes"}])
    with_boxes = sample(0, {"image.tif": image}, model=Boxes(boxes=[[0, 0, 8, 8]], per_query=[1]))
    path = _archive(tmp_path / "y.zip", ["image.tif"], boxed, [with_boxes], {"samples": Boxes})
    # The boxes are in the full-size picture's pixels, so it stays full size.
    assert Dataset(path, max_pixels=16)[0]["image"].array.shape == (1, 8, 8)


def test_frames_decodes_only_the_chosen_files_of_a_series(tmp_path: Path) -> None:
    path = _archive(tmp_path / "x.zip", ["s2/t*[1,12].tif"], SERIES, [sample(0, _frames(tmp_path))],
                    {"sample/s2": Date})
    dataset = Dataset(path)
    value = dataset.read(0, frames={"s2": [10, 3]})["s2"]
    assert [int(frame[0, 0, 0]) for frame in value.array] == [10, 3]
    assert value.times == ["2020-11-01", "2020-04-01"]
    with pytest.raises(IndexError, match="outside"):
        dataset.read(0, frames={"s2": [12]})
    with pytest.raises(KeyError, match="no variable"):
        dataset.read(0, frames={"nothing": [0]})


def _png(path: Path, array: np.ndarray, mode: str, palette: list[int] | None = None) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(array, mode=None if mode == "P" else mode)
    if mode == "P":
        image = Image.fromarray(array).convert("P")
        image.putpalette(palette)
    image.save(path)
    return path


RGB = {"inputs": [{"name": "image", "kind": "raster", "path": "image.png",
                   "bands": [{"index": 0, "common_name": "red"}, {"index": 1, "common_name": "green"},
                             {"index": 2, "common_name": "blue"}]}]}


@pytest.mark.parametrize("gdal", [True, False])
def test_a_picture_fits_its_declared_bands(tmp_path: Path, monkeypatch, gdal: bool) -> None:
    # One file per sample, read through PIL or GDAL: grey replicated, a palette
    # expanded, an alpha channel dropped; a picture is never masked.
    import taco_tensors.dataset as module

    monkeypatch.setattr(module, "_has_rasterio", lambda: gdal)
    grey = np.arange(16, dtype="uint8").reshape(4, 4)
    rgba = np.dstack([grey, grey + 1, grey + 2, np.full_like(grey, 7)])
    codes = np.array([[0, 1], [1, 0]], "uint8")
    palette = [10, 20, 30, 40, 50, 60] + [0] * 762
    rows = [sample(0, {"image.png": _png(tmp_path / "src" / "grey.png", grey, "L")}),
            sample(1, {"image.png": _png(tmp_path / "src" / "rgba.png", rgba, "RGBA")}),
            sample(2, {"image.png": _png(tmp_path / "src" / "pal.png", codes, "P", palette)})]
    dataset = Dataset(_archive(tmp_path / "x.zip", ["image.png"], RGB, rows), masked=True)
    out = [dataset[i]["image"].array for i in range(3)]
    assert all(a.shape[0] == 3 for a in out)
    assert np.array_equal(np.ma.getdata(out[0]), np.broadcast_to(grey, (3, 4, 4)))
    assert np.array_equal(np.ma.getdata(out[1]), rgba.transpose(2, 0, 1)[:3])
    assert np.ma.getdata(out[2])[:, 0, 1].tolist() == [40, 50, 60]
    assert all(np.ma.getmask(a) is np.ma.nomask for a in out)


def test_a_band_count_outside_the_rule_is_refused(tmp_path: Path) -> None:
    two = np.zeros((4, 4, 2), "uint8")
    rows = [sample(0, {"image.png": _png(tmp_path / "src" / "la.png", two, "LA")})]
    contract = {"inputs": [{"name": "image", "kind": "raster", "path": "image.png",
                            "bands": [{"index": k} for k in range(4)]}]}
    dataset = Dataset(_archive(tmp_path / "x.zip", ["image.png"], contract, rows))
    with pytest.raises(ValueError, match="2 channels, but the variable declares 4"):
        dataset[0]


def test_a_window_and_chosen_steps_of_a_cube_equal_the_full_read(tmp_path: Path) -> None:
    stack = np.arange(4 * 2 * 8 * 8, dtype="uint16").reshape(4, 2, 8, 8)
    cube = _cube(tmp_path / "src" / "series.rumi", stack, ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"])
    contract = {"inputs": [{"name": "series", "kind": "raster_series", "path": "rumi/series.rumi",
                            "structure": "series", "bands": [{"index": 0}, {"index": 1}]}]}
    path = write(tmp_path / "x.zip", collection(contract, ["rumi/series.rumi"]),
                 [sample(0, {"rumi/series.rumi": cube})])
    dataset = Dataset(path)
    full = np.asarray(dataset[0]["series"].array)
    window = np.asarray(dataset.read(0, window=(2, 3, 4, 5))["series"].array)
    assert np.array_equal(window, full[..., 2:6, 3:8])
    steps = dataset.read(0, frames={"series": [3, 1]}, window=(0, 0, 2, 2))["series"].array
    assert np.array_equal(np.asarray(steps), full[[3, 1], :, 0:2, 0:2])
    with pytest.raises(ValueError, match="window"):
        dataset.read(0, window=(0, 0, 0, 4))


def test_a_window_of_a_geotiff_and_a_picture(tmp_path: Path) -> None:
    array = np.arange(3 * 6 * 6, dtype="uint8").reshape(3, 6, 6)
    rows = [sample(0, {"image.tif": tif(tmp_path / "src" / "i.tif", array),
                       "image.png": _png(tmp_path / "src" / "i.png", array.transpose(1, 2, 0).copy(), "RGB")})]
    contract = {"inputs": [{"name": "tiff", "kind": "raster", "path": "image.tif",
                            "bands": [{"index": k} for k in range(3)]},
                           {"name": "png", "kind": "raster", "path": "image.png",
                            "bands": [{"index": k} for k in range(3)]}]}
    dataset = Dataset(_archive(tmp_path / "x.zip", ["image.tif", "image.png"], contract, rows,
                               band_counts={"image.tif": 3, "image.png": 3}))
    got = dataset.read(0, window=(1, 2, 3, 4))
    for name in ("tiff", "png"):
        assert np.array_equal(np.ma.getdata(got[name].array), array[:, 1:4, 2:6])


def test_release_codes_come_back_as_class_indices(tmp_path: Path) -> None:
    from taco_tensors.contract import MLContract
    from taco_tensors.dataset import _to_classes
    from taco_tensors.tensor import decode, document, encode, release_codes

    contract = MLContract.model_validate(
        {"inputs": [{"name": "image", "kind": "raster", "path": "image.tif"}],
         "targets": [{"name": "label", "kind": "mask", "path": "label.tif", "classes": ["land", "water", "cloud"],
                      "ignore_index": 255}]})
    codes = {0: 0, 100: 1, 200: 2, 99: 255}
    encoded = encode(contract, where={"image": "image.tif", "label": "label.tif"}, axes={},
                     codes={"label": codes}, code_dtypes={"label": "int64"})
    files = encoded.labels_files["label.tif"]
    assert sorted(files) == [0, 99, 100, 200]
    assert files[99][2] is True                                                # 99 is the no-data code
    variable = decode(document(encoded)).targets[0]
    assert variable.classes == ["land", "water", "cloud"]
    assert variable.ignore_index == 255
    stored = np.array([[0, 100], [200, 99]], "uint8")
    assert _to_classes(stored, variable).tolist() == [[0, 1], [2, 255]]
    assert _to_classes(stored.astype("int32"), variable).tolist() == [[0, 1], [2, 255]]
    assert _to_classes(stored, variable).dtype == np.int64
    with pytest.raises(ValueError, match="code"):
        _to_classes(np.array([[5]], "uint8"), variable)
    with pytest.raises(ValueError, match="have no stored code"):
        release_codes(contract.targets[0], {0: 0, 100: 1})                     # "cloud" has no code
    # Read through a container: the file holds the codes, the reader gives indices.
    image = tif(tmp_path / "src" / "image.tif", np.zeros((1, 2, 2), "uint8"))
    label = tif(tmp_path / "src" / "label.tif", stored[None])
    declared = collection(contract.model_dump(mode="json", exclude_none=True), ["image.tif", "label.tif"],
                          codes={"label": codes}, code_dtypes={"label": "int64"})
    path = write(tmp_path / "x.zip", declared, [sample(0, {"image.tif": image, "label.tif": label})])
    value = Dataset(path, masked=True)[0]["label"].array
    assert np.ma.getdata(value).tolist() == [[0, 1], [2, 255]]
    assert np.ma.getmaskarray(value).tolist() == [[False, False], [False, True]]
