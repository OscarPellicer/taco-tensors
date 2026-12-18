# taco-tensors

Read [TACO](https://github.com/asterisk-labs/taco) containers as decoded arrays.

A TACO container says how a dataset is stored. A collection that also declares an
ML contract says how it is used: which variables a model reads and predicts,
and what the values mean (bands, units, calibration, classes, nodata). This
package holds that contract's model and a reader that returns each sample as
typed, decoded arrays.

```python
from taco_tensors import Dataset, plot_sample

ds = Dataset("scenes.zip")            # one archive, its parts, a FOLDER or a .tacocat/
sample = ds[0]                        # {variable name: VariableValue}
image = sample["image"].array         # (C, H, W)
plot_sample(sample)
```

- `taco_tensors.contract`: the contract's model (`MLContract`, `Variable`, `Band`, `VariableKind`,
  `Modality`, `Task`, `ClassScheme`). In a TACO 4.0.0 container it is assembled from
  `ml:`, `labels:` (1.3.0 `nodata` codes are the ignore index), `annotation:`,
  `instrument:` and `tensor:` (`taco_tensors.tensor`); in older containers it is read
  from `tensor:contract` or `ml:contract`.
- `taco_tensors.Dataset`: rasters, masks, series, mask sets, geometry, text, audio
  and video, with `masked=`, `max_pixels=`, `read(variables=, frames=)`, and
  `VariableValue.physical` / `in_scheme`.
- Renamed from "slot" to "variable": `Slot`, `SlotKind`, `SlotValue`, `plot_slot`,
  `read(slots=)` and `VariableValue.slot` still work with a `DeprecationWarning` and go
  in the next release. Collections written before tensor 0.3.0 store `tensor:policy`
  `slots` and `tensor:raster` `slot_values`; both are still read.
- `taco_tensors.backend`: the only module that calls into `taco`.
- `taco_tensors.origin`: the `origin` TACO extension, which keeps a publisher's own
  split label beside `split:split` ([spec](extensions/origin/README.md)).

Needs TACO 0.18.0 or later (tested on 0.18.0 and 0.19.0) and Rumi. Install with
`pip install -e .`, or `pip install -e ".[gdal]"` to also read GeoTIFF and JPEG 2000
files stored verbatim. Tests: `python -m pytest tests`.
