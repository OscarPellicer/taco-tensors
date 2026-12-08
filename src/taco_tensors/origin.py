"""The ``origin`` extension: the publisher's own split label of each sample.

TACO's ``split`` extension holds four partitions (``train``, ``validation``,
``test``, ``excluded``). A release often has others (``val``, ``tier3``,
``test_challenge``, ``fold3``). ``origin:split`` keeps that label verbatim on
each sample, null when it equals ``split:split``, and ``origin:description``
says in the collection how the published split became ``split:split``.

    import taco
    from taco.extensions.sample.split import Split
    from taco_tensors import origin

    contract = taco.Contract(structure=[...], metadata=[
        taco.Level("samples", split=Split, origin=origin.Origin | None),
    ])
    collection = taco.Collection(
        contract=contract, ...,
        origin=origin.Description(description="tier3 joined train; hold became validation"),
        extensions=[origin.IDENTIFIER],
    )
    taco.Metadata(split=Split(split="train"), origin=origin.Origin(split="tier3"))

Upstream ``taco.validate`` does not know this extension: it warns that it
cannot check it and passes. :func:`check` validates ``COLLECTION.json``
against the schema and the stored rows against the rule the schema cannot
express.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from os import PathLike
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from taco import Extension, ExtensionContext

if TYPE_CHECKING:  # pragma: no cover - typing only
    from taco import Contract

VERSION = "1.0.0"
IDENTIFIER = (
    f"https://raw.githubusercontent.com/OscarPellicer/taco-tensors/main/extensions/origin/v{VERSION}/schema.json"
)
SPLIT = "split:split"
ORIGIN = "origin:split"

_Text = Annotated[str, StringConstraints(pattern=r"\S")]
_SPLIT_DESCRIPTION = "The publisher's split label of the sample, verbatim; null when it equals split:split"


class Origin(BaseModel):
    """The publisher's split label of one sample; bind it as ``origin=Origin | None``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    __taco_levels__: ClassVar[frozenset[str]] = frozenset({"samples"})
    __taco_namespace__: ClassVar[str] = "origin"

    split: _Text | None = Field(default=None, description=_SPLIT_DESCRIPTION)


@dataclass(frozen=True)
class OriginCheck(Extension):
    """Stores ``origin:split`` and refuses a label that repeats ``split:split``.

    The writer runs it for every ``Origin`` group; producers do not bind it.
    """

    __taco_scopes__: ClassVar[frozenset[str]] = frozenset({"sample"})
    __taco_levels__: ClassVar[frozenset[str]] = frozenset({"samples"})
    __taco_namespace__: ClassVar[str | None] = "origin"
    __taco_row_local__: ClassVar[bool] = True

    @property
    def input_model(self) -> type[BaseModel]:
        return Origin

    @property
    def requires(self) -> tuple[str, ...]:
        return (SPLIT,)

    @property
    def fields(self) -> pa.Schema:
        description = _SPLIT_DESCRIPTION.encode()
        return pa.schema([pa.field("split", pa.string(), nullable=True, metadata={b"description": description})])

    def run(self, context: ExtensionContext) -> Mapping[str, Sequence[Any]]:
        labels = list(context.columns[ORIGIN])
        for label, partition in zip(labels, context.columns[SPLIT], strict=True):
            if label is not None and label == partition:
                raise ValueError(f"origin:split {label!r} repeats split:split; store null instead")
        return {"split": labels}


# Binding Origin makes the writer run OriginCheck on its rows.
Origin.__taco_operation__ = OriginCheck  # type: ignore[attr-defined]


class Description(BaseModel):
    """How the published split became ``split:split``, stored as ``origin:description``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    __taco_scopes__: ClassVar[frozenset[str]] = frozenset({"collection"})
    __taco_namespace__: ClassVar[str] = "origin"

    description: _Text

    def __taco_check_contract__(self, contract: Contract) -> None:
        if SPLIT not in contract.metadata.get("samples", {}):
            raise ValueError("origin description needs split=Split in the samples level")


@cache
def schema() -> dict[str, Any]:
    """The extension's JSON Schema."""
    text = files("taco_tensors").joinpath(f"schemas/origin_v{VERSION}.json").read_text(encoding="utf-8")
    loaded: dict[str, Any] = json.loads(text)
    return loaded


def check(path: str | PathLike[str]) -> list[str]:
    """Problems with the ``origin`` extension in a dataset; empty when it is valid or unused."""
    import jsonschema
    import taco
    from taco.reader.inspect import collection

    document = collection(path)
    listed = IDENTIFIER in document.get("taco:extensions", ())
    used = any(key.startswith("origin:") for key in document) or any(
        key.startswith("origin:") for level in document.get("taco:metadata", {}).values() for key in level
    )
    if not listed:
        return [f"origin fields need {IDENTIFIER} in taco:extensions"] if used else []
    issues = []
    for error in jsonschema.Draft202012Validator(schema()).iter_errors(document):
        where = "/".join(str(part) for part in error.absolute_path) or "COLLECTION.json"
        issues.append(f"{where} breaks {IDENTIFIER}: {error.message}")
    samples = document.get("taco:metadata", {}).get("samples", {})
    if ORIGIN in samples and SPLIT in samples:
        repeated = taco.open_dataset(path).sql(
            f'SELECT id, "{SPLIT}" AS split FROM dataset WHERE "{ORIGIN}" = "{SPLIT}"'
        )
        if repeated.num_rows:
            first = repeated.slice(0, 1).to_pylist()[0]
            issues.append(
                f"samples: origin:split repeats split:split in {repeated.num_rows} rows "
                f"(first {first['id']!r}: {first['split']!r}); store null instead"
            )
    return issues


__all__ = ["IDENTIFIER", "VERSION", "Description", "Origin", "OriginCheck", "check", "schema"]
