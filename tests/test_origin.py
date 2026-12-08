"""The origin extension, written and checked with upstream taco."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

taco = pytest.importorskip("taco")
pytest.importorskip("jsonschema")
split_module = pytest.importorskip("taco.extensions.sample.split")
if not hasattr(taco, "Level"):  # pragma: no cover - TACO before 4.0.0
    pytest.skip("the origin extension needs TACO 4.0.0", allow_module_level=True)

from pydantic import ValidationError  # noqa: E402

from taco_tensors import origin  # noqa: E402

Split = split_module.Split
ROOT = Path(__file__).resolve().parents[1]
DESCRIPTION = "The release has train, tier3, hold and test. tier3 joined train and hold became validation."


def collection(**groups: Any) -> Any:
    return taco.Collection(
        contract=taco.Contract(
            structure=["a.tif"],
            metadata=[taco.Level("samples", split=Split, origin=origin.Origin | None)],
        ),
        id="origin",
        description="Origin",
        licenses=["MIT"],
        providers=["me"],
        extensions=[origin.IDENTIFIER],
        **groups,
    )


def write(path: Path, rows: list[tuple[str, str | None]], **groups: Any) -> Path:
    with taco.open_writer(collection(**groups), path) as writer:
        for index, (partition, label) in enumerate(rows):
            metadata = {"split": Split(split=partition)}
            if label is not None:
                metadata["origin"] = origin.Origin(split=label)
            writer.add(taco.Sample(id=f"s{index}", assets=b"x", metadata=taco.Metadata(**metadata)))
        writer.run()
    return path


def rewrite(path: Path, change: Any) -> None:
    file = path / "COLLECTION.json"
    document = json.loads(file.read_text())
    change(document)
    file.write_text(json.dumps(document))


ROWS = [("train", "tier3"), ("validation", "hold"), ("train", None), ("test", None)]


def test_the_schema_in_the_package_is_the_published_one() -> None:
    published = json.loads((ROOT / "extensions/origin/v1.0.0/schema.json").read_text())
    assert published == origin.schema()
    assert published["$id"] == origin.IDENTIFIER


def test_the_label_and_description_are_stored_and_pass(tmp_path: Path) -> None:
    path = write(tmp_path / "dataset", ROWS, origin=origin.Description(description=DESCRIPTION))
    document = json.loads((path / "COLLECTION.json").read_text())
    assert origin.IDENTIFIER in document["taco:extensions"]
    assert document["origin:description"] == DESCRIPTION
    assert document["taco:metadata"]["samples"]["origin:split"]["nullable"] is True
    table = taco.open_dataset(path).read().select(["split:split", "origin:split"])
    assert table.to_pylist() == [{"split:split": s, "origin:split": o} for s, o in ROWS]
    assert origin.check(path) == []
    report = taco.validate(path)
    assert report.ok
    # Upstream neither fetches nor checks a schema it does not bundle.
    assert any(origin.IDENTIFIER in issue.message for issue in report.warnings)


def test_a_description_alone_is_enough(tmp_path: Path) -> None:
    path = write(tmp_path / "dataset", [("train", None)], origin=origin.Description(description=DESCRIPTION))
    assert origin.check(path) == []


def test_the_writer_refuses_a_label_equal_to_the_partition(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="origin:split 'train' repeats split:split"):
        write(tmp_path / "dataset", [("test", "test_challenge"), ("train", "train")])


def test_check_finds_a_stored_label_equal_to_the_partition(tmp_path: Path) -> None:
    path = write(tmp_path / "dataset", ROWS)
    parquet = pytest.importorskip("pyarrow.parquet")
    file = path / "METADATA" / "samples.parquet"
    table = parquet.read_table(file)
    column = table.schema.get_field_index("origin:split")
    table = table.set_column(column, table.schema.field(column), [["train", "hold", None, None]])
    parquet.write_table(table, file)
    assert origin.check(path) == [
        "samples: origin:split repeats split:split in 1 rows (first 's0': 'train'); store null instead"
    ]


def test_check_needs_the_identifier_listed(tmp_path: Path) -> None:
    path = write(tmp_path / "dataset", ROWS)
    rewrite(path, lambda d: d["taco:extensions"].remove(origin.IDENTIFIER))
    assert origin.check(path) == [f"origin fields need {origin.IDENTIFIER} in taco:extensions"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update({"origin:description": " "}), "origin:description breaks"),
        (lambda d: d.update({"origin:counts": 1}), "COLLECTION.json breaks"),
        (lambda d: d["taco:metadata"]["samples"]["origin:split"].update(nullable=False), "samples/origin:split"),
        (lambda d: d["taco:metadata"]["samples"].pop("origin:split"), "COLLECTION.json breaks"),
    ],
)
def test_check_applies_the_schema(tmp_path: Path, change: Any, message: str) -> None:
    path = write(tmp_path / "dataset", ROWS)
    rewrite(path, change)
    assert any(message in issue for issue in origin.check(path))


def test_the_schema_requires_the_split_extension() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    document = {
        "taco:extensions": [origin.IDENTIFIER],
        "taco:metadata": {"samples": {"split:split": {}}},
        "origin:description": DESCRIPTION,
    }
    assert not jsonschema.Draft202012Validator(origin.schema()).is_valid(document)
    document["taco:extensions"].append("https://asterisk.coop/taco/spec/extensions/split/v2.0.0/schema.json")
    assert jsonschema.Draft202012Validator(origin.schema()).is_valid(document)


def test_the_contract_needs_split() -> None:
    with pytest.raises(Exception, match=r"require missing fields \['split:split'\]"):
        taco.Contract(structure=["a.tif"], metadata=[taco.Level("samples", origin=origin.Origin | None)])
    with pytest.raises(Exception, match="origin description needs split=Split"):
        taco.Collection(
            contract=taco.Contract(structure=["a.tif"]),
            id="origin",
            description="Origin",
            licenses=["MIT"],
            providers=["me"],
            origin=origin.Description(description=DESCRIPTION),
        )


def test_origin_stays_at_the_samples_level() -> None:
    with pytest.raises(Exception, match="can only be used at metadata level 'samples'"):
        taco.Contract(
            structure=["a.tif"],
            metadata=[taco.Level("samples", split=Split), taco.Level("sample", origin=origin.Origin | None)],
        )


@pytest.mark.parametrize("value", [{"split": " "}, {"split": "a", "fold": 3}])
def test_invalid_labels_are_refused(value: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        origin.Origin(**value)
    with pytest.raises(ValidationError):
        origin.Description(description=" ")


def test_the_example_follows_the_schema() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    example = json.loads((ROOT / "extensions/origin/examples/COLLECTION.json").read_text())
    jsonschema.Draft202012Validator(origin.schema()).validate(example)
