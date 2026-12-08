# Origin Extension

- **Title:** Origin
- **Identifier:** `https://raw.githubusercontent.com/OscarPellicer/taco-tensors/main/extensions/origin/v1.0.0/schema.json`
- **Namespace:** `origin`
- **Scope:** Sample, Collection
- **Requires:** [Split](https://asterisk.coop/taco/spec/extensions/split.html) 2.x
- **Maturity:** Proposal
- **Owner:** Image and Signal Processing Group (ISP), Universitat de València

[JSON Schema](v1.0.0/schema.json) · [Example](examples/COLLECTION.json)

The `split` extension holds four partitions: `train`, `validation`, `test` and `excluded`. A release often has others, such as `val`, `tier3`, `test_challenge` or `fold3`. This extension keeps the publisher's label beside the partition and says how one became the other.

## Sample fields

| Field | Type | Nullable | Description |
| --- | --- | --- | --- |
| `origin:split` | `string` | Yes | The publisher's split label of the sample, verbatim; null when it equals `split:split` |

`origin:split` MUST appear only at the `samples` level, beside `split:split`. A non-null value MUST differ from the sample's `split:split`, so a release whose labels are already the four partitions stores nulls or leaves the field out.

## Collection fields

| Field | Type | Description |
| --- | --- | --- |
| `origin:description` | string | How the published split became `split:split`, in free text |

A dataset that lists this extension MUST store `origin:split`, `origin:description` or both, and MUST also list Split 2.x.

## Writer

```python
import taco
from taco.extensions.sample.split import Split, Strategy
from taco_tensors import origin

contract = taco.Contract(
    structure=["image.tif"],
    metadata=[taco.Level("samples", split=Split, origin=origin.Origin | None)],
)
collection = taco.Collection(
    contract=contract, ...,
    split=Strategy(strategy="manual"),
    origin=origin.Description(description="tier3 joined train and hold became validation."),
    extensions=[origin.IDENTIFIER],
)
taco.Metadata(split=Split(split="train"), origin=origin.Origin(split="tier3"))
taco.Metadata(split=Split(split="test"))            # same label: no origin group
```

The writer refuses a sample whose `origin:split` repeats its `split:split`. List `origin.IDENTIFIER` in `extensions`: upstream TACO adds only its own identifiers.

## Validation

`taco.validate()` (taco-eo 0.17) does not fetch or check a schema it does not bundle: it warns `cannot check extensions this version does not know` and passes. `origin.check(path)` checks `COLLECTION.json` against the schema and the stored rows against the rule above, and returns a list of problems.
