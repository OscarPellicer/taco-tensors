# taco-tensors

Read [TACO](https://github.com/asterisk-labs/taco) containers as decoded arrays.

A TACO container says how a dataset is stored. A collection that also declares an
ML contract says how it is used: which variables a model reads and predicts,
and what the values mean (bands, units, calibration, classes, nodata). This
package holds that contract's model and a reader that returns each sample as
typed, decoded arrays, so one loader serves every dataset.

## Install

```bash
pip install taco-tensors
```

Use `pip install "taco-tensors[gdal]"` to also read GeoTIFF and JPEG 2000 files
stored verbatim. It needs Python 3.11 or later, TACO 0.18.0 or later (tested on 0.18.0 and 0.19.0)
and Rumi; pip installs both.

## Reading a dataset

```python
from taco_tensors import Dataset, plot_sample

# One archive, its parts, a FOLDER or a .tacocat/
ds = Dataset("copernicus-bench-flood-s1.zip")
len(ds)                           # 5000

sample = ds[26]                   # {variable name: VariableValue}
list(sample)                      # ['sar', 'dem', 'valid', 'flood']
sample["sar"].role                # 'input'
sample["sar"].array.shape         # (3, 2, 224, 224): 3 dates, VV and VH
sample["flood"].role              # 'target'
sample["flood"].classes[:3]
# ('No Water', 'Permanent Waters', 'Floods')

plot_sample(sample)
```

![A flood sample: three SAR dates, the elevation model, the valid mask and the flood classes](https://raw.githubusercontent.com/OscarPellicer/taco-tensors/main/docs/flood_s1.png)

The same two lines draw a dataset with a different layout. Here is IDTReeS, with
an RGB picture, a canopy height model, tree crowns as polygons (coloured by
species) and one species per crown:

![An IDTReeS sample: RGB with crown polygons, canopy height and the species list](https://raw.githubusercontent.com/OscarPellicer/taco-tensors/main/docs/idtrees_crowns.png)

Samples can be chosen from the metadata before any raster is read, and only the
variables asked for are decoded:

```python
flood = ds.column("flood_frac").to_pylist()
keep = [i for i, f in enumerate(flood) if f > 0.4]
len(keep)                         # 324
sar = ds.read(keep[0], variables=["sar"])["sar"]
```

## What is in the package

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
  split label beside `split:split` ([spec](https://github.com/OscarPellicer/taco-tensors/blob/main/extensions/origin/README.md)).

## Development

```bash
pip install -e ".[dev,gdal]"
python -m pytest tests
```

## Data in the figures

- Flood sample: Copernicus-Bench Flood-S1 (Wang et al., 2025), built from Kuro Siwo
  (Bountos et al., 2024). Copernicus-Bench lists it under the MIT licence, and
  Kuro Siwo releases its data under CC BY.
- Tree sample: IDTReeS 2020 competition data (Weinstein et al., 2021), CC BY 4.0,
  [Zenodo record 3934932](https://zenodo.org/records/3934932).
