# taco-tensors

Read [TACO](https://github.com/asterisk-labs/taco) containers as decoded arrays.

A TACO container says how a dataset is stored. A collection that also declares a
slot contract says how it is used: which assets a model reads, what it predicts,
and what the values mean (bands, units, calibration, classes, nodata). This
package holds that contract's model and a reader that returns each sample as
typed, decoded arrays.

```python
from taco_tensors import Dataset, plot_sample

ds = Dataset("scenes.zip")            # one archive, its parts, a FOLDER or a .tacocat/
sample = ds[0]                        # {slot name: SlotValue}
image = sample["image"].array         # (C, H, W)
plot_sample(sample)
```

- `taco_tensors.contract`: the slot model (`MLContract`, `Slot`, `Band`, `SlotKind`,
  `Modality`, `Task`, `ClassScheme`). In a TACO 4.0.0 container it is assembled from
  `ml:`, `labels:` (1.3.0 `nodata` codes are the ignore index), `annotation:`,
  `instrument:` and `tensor:` (`taco_tensors.tensor`); in older containers it is read
  from `tensor:contract` or `ml:contract`.
- `taco_tensors.Dataset`: rasters, masks, series, mask sets, geometry, text, audio
  and video, with `masked=`, `max_pixels=`, `read(slots=, frames=)`, and
  `SlotValue.physical` / `in_scheme`.
- `taco_tensors.backend`: the only module that calls into `taco`.
- `taco_tensors.origin`: the `origin` TACO extension, which keeps a publisher's own
  split label beside `split:split` ([spec](extensions/origin/README.md)).

Install next to TACO: `pip install -e .`. Tests: `python -m pytest tests`.
