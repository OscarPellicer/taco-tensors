"""The ``tensor:`` namespace: what a model needs that TACO does not say yet.

A TACO 4 collection (taco-eo 0.18.0) already states which files and columns a
model reads and predicts (``ml:inputs``, ``ml:targets``), what a label code means
(``labels:files``, ``labels:columns``), which instrument bands a file holds
(``instrument:files``, 1.1.0), each band's scale, offset, unit and nodata
(``values:files``, 1.0.0), the split and the citation. The slot contract
(:class:`~taco_tensors.contract.MLContract`) is split across those keys, and only
the remainder goes under ``tensor:``. The remainder is grouped by where each
field is expected to move upstream, so it can move without rewriting data:

``tensor:raster``
    Per file, what ``values:`` cannot hold: calibration, processing level, the
    array axes of a Rumi file (``byx`` or ``tbyx``), per-band variables that have
    no wavelength (elevation, backscatter, NDVI), the dimensionless unit ``"1"``
    (``values:`` omits the unit of a unitless band, so "declared dimensionless"
    and "not stated" would read the same), the nodata of a labelled file
    (``values:`` leaves it to ``labels:``), and which of the values are a band's
    own rather than the slot's (``bands[i].values``, and ``slot_values`` where
    every band has its own and the slot states the same value too). Scale,
    offset, unit and nodata themselves are in ``values:files``, once per band.
``tensor:annotation``
    Per geometry column, what upstream's ``annotation:`` (1.0.0) does not hold: the
    column of per-query object counts, and, for polygons, the columns saying which
    rings were reversed or reopened to make them clockwise and open, so the
    release's vertex order comes back exactly. A geometry in units other than
    pixels (metres in a CRS) has no place in ``annotation:`` yet and is described
    here in full.
``tensor:instrument``
    Per file whose bands no ``instrument:`` record can describe: nominal bands of
    a rendered picture, and a product's own per-band GSD where it is not the
    sensor's.
``tensor:labels``
    Per labelled file or column: our shared legend (``class_scheme`` +
    ``class_map``). Codes without ground truth are ``nodata`` classes of
    ``labels:`` (1.3.0), and a publisher's standard legend is ``labels:legends``.
``tensor:policy``
    Training policy, ours only: slot names, classes a benchmark protocol excludes,
    approximate DN to physical mappings, per-target task and per-record task
    column, other column pointers, and kind, modality or structure where they
    cannot be derived from the rest.

Derivable fields are not stored: modality (from the instrument, the raster
variables and the labels), optionality, frame counts, per-object counts and CRS.
:func:`decode` derives them; :func:`encode` stores an override in
``tensor:policy`` only where the derivation would give something else.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from .contract import Band, Calibration, MLContract, Modality, ProcessingLevel, Slot, SlotKind

VERSION = "0.2.0"
KEYS = ("tensor:raster", "tensor:annotation", "tensor:instrument", "tensor:labels", "tensor:policy")

#: Kinds whose value is a raster file.
_FILE_KINDS = (SlotKind.RASTER, SlotKind.RASTER_SERIES, SlotKind.MASK, SlotKind.MASK_SERIES,
               SlotKind.MASK_SET, SlotKind.INSTANCE_ID)
_MASK_KINDS = (SlotKind.MASK, SlotKind.MASK_SERIES, SlotKind.MASK_SET, SlotKind.INSTANCE_ID)
_GEOMETRY = {SlotKind.BBOX_2D: "xyxy", SlotKind.BBOX_OBB: "cxcywha", SlotKind.POINT_2D: "xy",
             SlotKind.POLYGON: "polygon"}
#: upstream annotation format -> the kind it is read as
_FORMATS = {"xyxy": SlotKind.BBOX_2D, "xywh": SlotKind.BBOX_2D, "cxcywh": SlotKind.BBOX_2D,
            "cxcywha": SlotKind.BBOX_OBB, "xyxyxyxy": SlotKind.BBOX_OBB, "xy": SlotKind.POINT_2D,
            "polygon": SlotKind.POLYGON, "xy-rings": SlotKind.POLYGON}
#: Radar polarisations the slot model's Band holds.
_POLARISATIONS = ("VV", "VH", "HH", "HV")
#: Name given to an ignored code that the slot's classes do not name.
_UNNAMED_NODATA = "unlabelled"
_TEXT = (SlotKind.TEXT, SlotKind.TEXT_SEQUENCE)
_VIDEO = (".mp4", ".webm", ".mov", ".avi", ".mkv")
_AUDIO = (".wav", ".flac", ".mp3", ".ogg")


def _json_number(value: float | None) -> float | str | None:
    """JSON has no NaN or infinity, so those are written as strings."""
    if value is None or math.isfinite(value):
        return value
    return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")


def _derived(band: Band) -> bool:
    """A band that is a quantity (elevation, an alpha mask), not an instrument channel."""
    return band.center_wavelength is None and not band.common_name and not band.polarisation


def _number(value: Any) -> float | None:
    return None if value is None else float(value)


def _clean(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if value not in (None, [], {})}


def legend_codes(slot: Slot) -> dict[int, tuple[str, str | None, bool]]:
    """The slot's classes as ``labels:`` codes, ``ignore_index`` marked ``nodata``.

    An ignored code the classes do not name (255 beside classes 0..k) is added,
    as ``labels:`` needs every code it marks to be a class.
    """
    descriptions = slot.class_descriptions or []
    codes = {i: (name, descriptions[i] if i < len(descriptions) else None, i == slot.ignore_index)
             for i, name in enumerate(slot.classes or [])}
    if slot.ignore_index is not None and slot.ignore_index not in codes:
        names = {name for name, _, _ in codes.values()}
        name = _UNNAMED_NODATA
        while name in names:
            name = f"{name}_{slot.ignore_index}"
        codes[slot.ignore_index] = (name, None, True)
    return codes


def release_codes(slot: Slot, codes: dict[int, int]) -> dict[int, tuple[str, str | None, bool]]:
    """``labels:`` codes of a mask stored with the publisher's own codes: each code
    (`codes`: stored code -> the slot's class index) named as its class, and marked
    ``nodata`` where its class is the slot's ignore index. Every class must have a
    code, so the classes come back in order."""
    positional = legend_codes(slot)
    missing = [i for i in range(len(slot.classes or [])) if i not in codes.values() and i != slot.ignore_index]
    if missing:
        raise ValueError(f"slot {slot.name!r}: classes {missing} have no stored code")
    out = {}
    for code, index in sorted(codes.items()):
        if index not in positional:
            raise ValueError(f"slot {slot.name!r}: code {code} maps to {index}, which is no class")
        out[int(code)] = positional[index]
    return out


def _ring_area(ring: Any) -> float:
    """Twice the signed area, positive when the ring runs clockwise on screen (y down)."""
    xs, ys = [float(v) for v in ring[0::2]], [float(v) for v in ring[1::2]]
    return sum(xs[i] * ys[(i + 1) % len(xs)] - xs[(i + 1) % len(xs)] * ys[i] for i in range(len(xs)))


def orient(rings: list[list[float]]) -> tuple[list[list[float]], list[int], list[int]]:
    """Polygons as ``annotation:`` 1.0.0 stores them: clockwise as seen on screen,
    without the first vertex repeated at the end.

    Returns the rings, the positions of those that were reversed, and of those
    whose repeated closing vertex was dropped; :func:`restore` undoes both.
    Reversing keeps nothing but the order, so a ring comes back exactly.
    """
    out, reversed_, closed = [], [], []
    for position, ring in enumerate(rings):
        ring = list(ring)
        if len(ring) % 2:
            raise ValueError(f"polygon {position}: {len(ring)} numbers are not x, y pairs")
        if len(ring) >= 8 and ring[:2] == ring[-2:]:
            ring = ring[:-2]
            closed.append(position)
        if _ring_area(ring) < 0:
            pairs = [ring[i:i + 2] for i in range(0, len(ring), 2)]
            ring = [v for pair in reversed(pairs) for v in pair]
            reversed_.append(position)
        out.append(ring)
    return out, reversed_, closed


def restore(rings: list[list[float]], reversed_: list[int] | None,
            closed: list[int] | None) -> list[list[float]]:
    """The rings as the release gave them, from :func:`orient`'s output."""
    out = []
    flip, shut = set(reversed_ or ()), set(closed or ())
    for position, ring in enumerate(rings):
        ring = list(ring)
        if position in flip:
            pairs = [ring[i:i + 2] for i in range(0, len(ring), 2)]
            ring = [v for pair in reversed(pairs) for v in pair]
        if position in shut:
            ring = ring + ring[:2]
        out.append(ring)
    return out


@dataclass
class Encoded:
    """A slot contract stated as TACO 4 collection keys."""

    inputs: list[str] = field(default_factory=list)
    targets: list[str] = field(default_factory=list)
    #: ref -> code -> (name, description, nodata), for ``labels:files`` / ``labels:columns``
    labels_files: dict[str, dict[int, tuple[str, str | None, bool]]] = field(default_factory=dict)
    labels_columns: dict[str, dict[int, tuple[str, str | None, bool]]] = field(default_factory=dict)
    #: ref -> {name, version, url}, for ``labels:legends``
    legends: dict[str, dict[str, str]] = field(default_factory=dict)
    #: field -> {format, coordinates, file, angle, classes}, for ``annotation:columns``
    annotation: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: file -> its ``instrument:files`` entry (1.1.0): ``{"instruments": [...], "bands": [...]}``
    #: when every band comes from the same instruments, else ``[{"band", "instruments"}, ...]``
    instrument_files: dict[str, dict[str, Any] | list[dict[str, Any]]] = field(default_factory=dict)
    #: instruments missing from AEOI, for ``instrument:instruments``
    instrument_custom: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: file -> one ``{band, scale?, offset?, unit?, nodata?}`` per band in file order, for ``values:files``
    values_files: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    tensor: dict[str, Any] = field(default_factory=dict)


def _aeoi_bands(identifier: str) -> dict[str, dict[str, Any]]:
    from taco.extensions._builtin.instrument.models import _aeoi_record

    return _aeoi_record(identifier)["bands"]


def _instrument_bands(identifier: str, records: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """An instrument's band records: a custom or stored record, else AEOI's."""
    return ((records or {}).get(identifier) or {}).get("bands") or _aeoi_bands(identifier)


def instrument_pairs(entry: Any) -> list[tuple[str, list[str]]]:
    """Each band of an ``instrument:files`` entry, in file order, with the instruments
    that can provide it: the object form (one set of instruments for every band) or
    the list form of a file assembled from several instruments (instrument 1.1.0)."""
    if isinstance(entry, dict):
        return [(name, list(entry["instruments"])) for name in entry["bands"]]
    return [(item["band"], list(item["instruments"])) for item in entry or ()]


def match_instrument(bands: list[Band], candidates: list[str], tolerance_nm: float = 15.0,
                     custom: dict[str, dict[str, Any]] | None = None) -> list[str] | None:
    """Instrument band names for the spectral or radar `bands` of a file, matched
    against the first candidate instrument (AEOI, or a custom record in `custom`): a
    radar band by its polarisation (instrument 1.1.0), a spectral band by common name
    where both carry one, else by centre wavelength. Bands with no wavelength, name or
    polarisation (an alpha or a derived layer) are not instrument bands and are
    skipped; the names come back in file order. None when a band has no match."""
    custom = custom or {}
    spectral = [b for b in bands if (b.center_wavelength is not None or b.common_name) and not b.polarisation]
    radar = [b for b in bands if b.polarisation]
    if not candidates or (not spectral and not radar) or (spectral and radar):
        return None
    table = _instrument_bands(candidates[0], custom)
    names = []
    for band in radar:
        named = [n for n, r in table.items() if r.get("polarization") == band.polarisation]
        if len(named) != 1:
            return None
        names.append(named[0])
    for band in spectral:
        named = [n for n, r in table.items() if band.common_name and r.get("common_name") == band.common_name]
        if len(named) == 1:
            names.append(named[0])
            continue
        if band.center_wavelength is None:
            return None
        optical = [item for item in table.items() if "center_wavelength" in item[1]]
        if not optical:
            return None
        name, record = min(optical, key=lambda item: abs(item[1]["center_wavelength"] - band.center_wavelength))
        if abs(record["center_wavelength"] - band.center_wavelength) > tolerance_nm:
            return None
        names.append(name)
    if len(set(names)) != len(names):
        return None
    for other in candidates[1:]:
        if not set(names) <= set(_instrument_bands(other, custom)):
            return None
    return names


def _instrument_entry(slot: Slot, candidates: list[Any], custom: dict[str, dict[str, Any]] | None
                      ) -> dict[str, Any] | list[dict[str, Any]] | None:
    """The ``instrument:files`` entry of a file, or None when its bands do not match.

    `candidates` is a list of instrument ids for the object form, or one list of ids
    per instrument band (in file order) for a file assembled from several instruments."""
    if not candidates:
        return None
    if all(isinstance(item, (list, tuple)) for item in candidates):
        channels = [b for b in slot.bands if not _derived(b)]
        if len(channels) != len(candidates):
            raise ValueError(f"slot {slot.name!r}: {len(candidates)} instrument lists for "
                             f"{len(channels)} instrument bands")
        entry = []
        for band, ids in zip(channels, candidates, strict=True):
            names = match_instrument([band], list(ids), custom=custom)
            if names is None:
                return None
            entry.append({"band": names[0], "instruments": list(ids)})
        return entry
    names = match_instrument(list(slot.bands), list(candidates), custom=custom)
    return None if names is None else {"instruments": list(candidates), "bands": names}


#: (values:files key, slot field, band field) for each value ``values:`` holds.
_VALUE_FIELDS = (("scale", "scale_factor", "scale_factor"), ("offset", "scale_offset", "scale_offset"),
                 ("unit", "units", "unit"), ("nodata", "nodata", "nodata"))
#: The dimensionless unit. ``values:`` omits the unit of a unitless band.
_UNITLESS = "1"


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _expressible(key: str, value: Any, labelled: bool) -> bool:
    """Whether ``values:`` can state `value` for `key`."""
    if value is None:
        return False
    if key == "unit" and value == _UNITLESS:
        return False
    return not (key == "nodata" and labelled)


def _stored(key: str, value: Any) -> Any:
    return _json_number(float(value)) if key in ("nodata", "scale", "offset") else value


def _loaded(key: str, value: Any) -> Any:
    return None if value is None else (value if key == "unit" else float(value))


def _band_names(slot: Slot, count: int, instrument: Any) -> list[str]:
    """Band names for ``values:files``: the instrument's, else a name per band."""
    if instrument is not None:
        names = [name for name, _ in instrument_pairs(instrument)]
        if len(names) != count:
            raise ValueError(f"slot {slot.name!r}: instrument:files lists {len(names)} of its {count} bands, "
                             f"but values:files must list every band under the same names")
        return names
    bands = {band.index: band for band in slot.bands}
    names = []
    for index in range(count):
        band = bands.get(index)
        name = band and (band.variable or band.common_name or band.polarisation)
        names.append(name or (slot.name if count == 1 else f"b{index}"))
    return names


def _split_values(slot: Slot, count: int | None, labelled: bool, instrument: Any
                  ) -> tuple[list[dict[str, Any]] | None, dict[str, Any], dict[int, dict[str, Any]]]:
    """A file slot's scale, offset, unit and nodata as ``values:files`` entries, the
    slot-level remainder for ``tensor:raster``, and the per-band remainder.

    ``values:`` holds each band's effective value: its own where it has one, else
    the slot's. What it cannot hold stays in ``tensor:`` (unit "1", a labelled
    file's nodata), together with which bands state a value of their own
    (``values``) and, where every band does, whether the slot states it too
    (``slot_values``), so :func:`decode` rebuilds the contract exactly.
    """
    bands = {band.index: band for band in slot.bands}
    needed = any(_expressible(key, getattr(slot, attr), labelled)
                 or any(_expressible(key, getattr(band, own), labelled) for band in slot.bands)
                 for key, attr, own in _VALUE_FIELDS)
    if needed and count is None:
        raise ValueError(f"slot {slot.name!r}: say how many bands its file holds (band_counts)")
    count = count or 0
    if bands and max(bands) >= count:
        raise ValueError(f"slot {slot.name!r}: band index {max(bands)} beyond the file's {count} bands")
    entries: list[dict[str, Any]] = [{} for _ in range(count)]
    record: dict[str, Any] = {}
    per_band: dict[int, dict[str, Any]] = {}
    slot_too: list[str] = []
    for key, attr, own in _VALUE_FIELDS:
        common = getattr(slot, attr)
        owners = {i: getattr(b, own) for i, b in bands.items() if getattr(b, own) is not None}
        for i in range(count):
            value = owners.get(i, common)
            if _expressible(key, value, labelled):
                entries[i][key] = _stored(key, value)
        for i, value in owners.items():
            if _expressible(key, value, labelled):
                per_band.setdefault(i, {}).setdefault("values", []).append(key)
            else:
                per_band.setdefault(i, {})[own] = _stored(key, value)
        if common is None:
            continue
        inherit = [i for i in range(count) if i not in owners]
        if not _expressible(key, common, labelled):
            record[attr] = _stored(key, common)
        elif not inherit:
            # Every band states its own value, so the slot's cannot be read off a band
            # that inherits it: flag it where it equals theirs, else keep it here.
            if all(_expressible(key, v, labelled) and _same(v, common) for v in owners.values()):
                slot_too.append(key)
            else:
                record[attr] = _stored(key, common)
    if slot_too:
        record["slot_values"] = slot_too
    if not any(entries):
        return None, record, per_band
    names = _band_names(slot, count, instrument)
    return [{"band": name, **entry} for name, entry in zip(names, entries, strict=True)], record, per_band


def encode(contract: MLContract, *, where: dict[str, str], axes: dict[str, str],
           instruments: dict[str, list[Any]] | None = None,
           custom: dict[str, dict[str, Any]] | None = None,
           column_types: dict[str, str] | None = None,
           legends: dict[str, dict[str, str]] | None = None,
           geometry: dict[str, dict[str, Any]] | None = None,
           band_counts: dict[str, int] | None = None,
           codes: dict[str, dict[int, int]] | None = None,
           code_dtypes: dict[str, str] | None = None) -> Encoded:
    """State `contract` as TACO 4 keys plus the ``tensor:`` remainder.

    `where` maps each slot name to its new reference: a structure declaration or a
    qualified column (``ds:question``, ``sample/rumi:ds:date``). Column pointers
    (``time_field`` and the like) are mapped with the same table, keyed by the old
    reference. `axes` gives ``byx`` or ``tbyx`` for each raster file. `instruments`
    lists the AEOI instruments a file's bands may come from, or, for a file
    assembled from several instruments, one such list per instrument band.
    `legends` names the publisher's standard legend of a labelled file or column
    (``labels:legends``). `geometry` adds, per geometry slot name, what
    ``annotation:`` needs and the contract does not say: ``file`` (else the one
    fixed raster input), ``angle`` (required for oriented boxes), ``classes``, and
    the ``reversed`` and ``closed`` columns :func:`orient` fills for polygons.
    `band_counts` gives the number of bands of each file whose slot lists no
    bands, where ``values:files`` needs one entry per band. `codes` gives, per slot
    name, the codes a mask file keeps as the publisher wrote them (stored code ->
    class index): ``labels:files`` then lists those codes, and ``tensor:labels``
    the map (``class_codes``) and the dtype of the indices a reader returns
    (`code_dtypes`).
    """
    codes = codes or {}
    code_dtypes = code_dtypes or {}
    geometry = geometry or {}
    band_counts = band_counts or {}
    fixed = [where[s.name] for s in contract.inputs
             if s.path is not None and s.kind is SlotKind.RASTER and "*" not in where[s.name]]
    instruments = instruments or {}
    out = Encoded()
    raster: dict[str, Any] = {}
    annotation: dict[str, Any] = {}
    amended: dict[str, Any] = {}
    labels: dict[str, Any] = {}
    policy: dict[str, Any] = {}
    for slot in (*contract.inputs, *contract.targets):
        ref = where[slot.name]
        (out.inputs if slot.role == "input" else out.targets).append(ref)
        is_file = slot.path is not None
        rules: dict[str, Any] = {}

        if is_file and slot.kind not in _TEXT:
            entry = _instrument_entry(slot, instruments.get(ref, []), custom)
            if entry is not None:
                out.instrument_files[ref] = entry
                pairs = instrument_pairs(entry)
                for identifier in dict.fromkeys(i for _, ids in pairs for i in ids):
                    if identifier in (custom or {}):
                        out.instrument_custom[identifier] = custom[identifier]
                # The product's own pixel size where it is not the sensor's (a mosaic
                # resampled to 4.78 m from 3 m scenes): an amendment per band index.
                channels = [b for b in slot.bands if not _derived(b)]
                gsd = {str(b.index): b.gsd_m for b, (name, ids) in zip(channels, pairs, strict=True)
                       if b.gsd_m is not None and b.gsd_m != _instrument_bands(ids[0], custom).get(name, {}).get("gsd")}
                if gsd:
                    amended[ref] = {"gsd_m": gsd}
            elif any(not _derived(b) for b in slot.bands):
                # Bands TACO's instrument extension cannot hold: nominal channels of
                # a camera whose response is not published.
                amended[ref] = {"bands": [_clean({
                    "index": b.index, "common_name": b.common_name,
                    "center_wavelength": b.center_wavelength, "full_width_half_max": b.full_width_half_max,
                    "polarisation": b.polarisation, "gsd_m": b.gsd_m})
                    for b in slot.bands if not _derived(b)]}
            count = band_counts.get(ref) or (max(b.index for b in slot.bands) + 1 if slot.bands else None)
            values, rest, per_band = _split_values(slot, count, slot.classes is not None, entry)
            if values is not None:
                out.values_files[ref] = values
            record = _clean({
                "axes": axes.get(ref),
                "calibration": slot.calibration.value if slot.calibration else None,
                "processing_level": slot.processing_level.value if slot.processing_level else None,
                **rest,
            })
            # A band that is a quantity rather than a channel of an instrument (a
            # DEM, an alpha mask) is described here in full, GSD included.
            variables = [_clean({"index": b.index, "variable": b.variable,
                                 "gsd_m": b.gsd_m if _derived(b) else None, **per_band.get(b.index, {})})
                         for b in slot.bands if b.variable or _derived(b) or b.index in per_band]
            if variables:
                record["bands"] = variables
            raster[ref] = record

        if slot.kind in _GEOMETRY:
            extra = geometry.get(slot.name, {})
            counts = where.get(slot.counts_field or "", slot.counts_field)
            if slot.units in (None, "pixel", "pixels", "normalized"):
                file = extra.get("file") or (fixed[0] if len(fixed) == 1 else None)
                if file is None:
                    raise ValueError(f"slot {slot.name!r}: say which file its pixels belong to "
                                     f"(geometry={{{slot.name!r}: {{'file': ...}}}})")
                if slot.kind is SlotKind.BBOX_OBB and "angle" not in extra:
                    raise ValueError(f"slot {slot.name!r}: an oriented box needs its angle convention")
                out.annotation[ref.split(":", 1)[1] if ref.count(":") > 1 else ref] = _clean({
                    "format": _GEOMETRY[slot.kind],
                    "coordinates": "normalized" if slot.units == "normalized" else "pixel",
                    "file": file, "angle": extra.get("angle"), "classes": extra.get("classes")})
                # Per-polygon vertex counts are the ring lengths themselves now.
                record = _clean({"counts": None if slot.kind is SlotKind.POLYGON else counts,
                                 "reversed": extra.get("reversed"), "closed": extra.get("closed")})
            else:
                record = _clean({"geometry": slot.kind.value, "format": _GEOMETRY[slot.kind],
                                 "units": slot.units, "counts": counts})
            if record:
                annotation[ref] = record

        if slot.classes is not None:
            own = codes.get(slot.name)
            if own is not None and not is_file:
                raise ValueError(f"slot {slot.name!r}: stored codes apply to a mask file")
            (out.labels_files if is_file else out.labels_columns)[ref] = (
                release_codes(slot, own) if own is not None else legend_codes(slot))
            if slot.name in (legends or {}):
                out.legends[ref] = legends[slot.name]
            marker = _clean({"class_scheme": slot.class_scheme, "class_map": slot.class_map,
                             "class_codes": None if own is None else {str(c): int(i) for c, i in sorted(own.items())},
                             "class_dtype": code_dtypes.get(slot.name) if own is not None else None})
            if marker:
                labels[ref] = marker
        if slot.ignore_classes:
            rules["ignore_classes"] = list(slot.ignore_classes)
        if slot.approx_scale_factor is not None or slot.approx_scale_offset is not None:
            rules["approx_scale_factor"] = slot.approx_scale_factor
            rules["approx_scale_offset"] = slot.approx_scale_offset
        for pointer in ("time_field", "task_field", "members_field", "crs_field"):
            value = getattr(slot, pointer)
            if value:
                rules[pointer] = where.get(value, value)
        if slot.task:
            rules["task"] = slot.task
        rules["name"] = slot.name
        policy[ref] = rules

    out.tensor = {"tensor:version": VERSION, "tensor:raster": raster, "tensor:annotation": annotation,
                  "tensor:instrument": amended, "tensor:labels": labels, "tensor:policy": {"slots": policy}}
    # Store kind, modality or structure only where the derivation disagrees.
    document = _document(out, column_types or {})
    decoded = decode(document)
    derived = {slot.name: slot for slot in (*decoded.inputs, *decoded.targets)}
    for slot in (*contract.inputs, *contract.targets):
        got = derived[slot.name]
        rules = policy[where[slot.name]]
        for name in ("kind", "modality", "structure"):
            mine, theirs = getattr(slot, name), getattr(got, name)
            if mine != theirs:
                rules[name] = mine.value if hasattr(mine, "value") else mine
    out.tensor = {key: value for key, value in out.tensor.items() if value}
    return out


def document(encoded: Encoded, column_types: dict[str, str] | None = None) -> dict[str, Any]:
    """The collection keys `encoded` produces, as they read back from COLLECTION.json."""
    return json.loads(json.dumps(_document(encoded, column_types or {})))


def _document(encoded: Encoded, column_types: dict[str, str]) -> dict[str, Any]:
    def legend(table):
        return {ref: {str(code): _clean({"name": name, "description": description, "nodata": nodata or None})
                      for code, (name, description, nodata) in codes.items()} for ref, codes in table.items()}
    used = dict.fromkeys(i for entry in encoded.instrument_files.values()
                         for _, ids in instrument_pairs(entry) for i in ids)
    doc: dict[str, Any] = {"ml:inputs": encoded.inputs, "ml:targets": encoded.targets,
                           "labels:files": legend(encoded.labels_files),
                           "labels:columns": legend(encoded.labels_columns),
                           "annotation:columns": encoded.annotation,
                           "instrument:files": encoded.instrument_files,
                           "instrument:instruments": {
                               identifier: encoded.instrument_custom.get(identifier)
                               or {"bands": _aeoi_bands(identifier)} for identifier in used},
                           "values:files": encoded.values_files,
                           "taco:metadata": {"_": {name: {"type": kind} for name, kind in column_types.items()}}}
    doc.update(encoded.tensor)
    return doc


def _column_type(document: dict[str, Any], ref: str) -> str | None:
    """The stored type of a column reference, ``ns:column`` or ``level:ns:column``."""
    level, column = ref.split(":", 1) if ref.count(":") > 1 else ("", ref)
    for name, fields in document.get("taco:metadata", {}).items():
        if level and name not in (level, "_"):
            continue
        if column in fields:
            return fields[column]["type"]
    return None


def _modality(kind: SlotKind, raster: dict[str, Any], amended: dict[str, Any] | None,
              pairs: list[tuple[str, list[str]]], records: dict[str, Any]) -> Modality | None:
    if kind in _TEXT:
        return Modality.TEXT
    if kind in _MASK_KINDS:
        return Modality.LABEL_RASTER
    if kind not in (SlotKind.RASTER, SlotKind.RASTER_SERIES):
        return None
    variables = {band.get("variable") for band in raster.get("bands", [])}
    if amended and any(band.get("polarisation") for band in amended.get("bands", ())):
        return Modality.SAR
    if any("polarization" in _instrument_bands(ids[0], records)[name] for name, ids in pairs):
        return Modality.SAR
    if "surface_altitude" in variables or "height_above_mean_sea_level" in variables:
        return Modality.ELEVATION
    count = len(pairs) if pairs else len(amended.get("bands", ())) if amended else 0
    if count == 0:
        return None
    if (pairs and records.get(pairs[0][1][0], {}).get("type") == "hyperspectral") or count >= 50:
        return Modality.HYPERSPECTRAL
    return Modality.OPTICAL if count <= 4 else Modality.MULTISPECTRAL


def _kind(ref: str, is_file: bool, document: dict[str, Any], raster: dict[str, Any]) -> SlotKind:
    if is_file:
        lower = ref.lower()
        if lower.endswith(_VIDEO):
            return SlotKind.VIDEO
        if lower.endswith(_AUDIO):
            return SlotKind.AUDIO
        series = raster.get("axes") == "tbyx" or "*[" in ref
        if ref in document.get("labels:files", {}):
            return SlotKind.MASK_SERIES if series else SlotKind.MASK
        return SlotKind.RASTER_SERIES if series else SlotKind.RASTER
    upstream = document.get("annotation:columns", {}).get(ref.split(":", 1)[1] if ref.count(":") > 1 else ref)
    if upstream:
        return _FORMATS[upstream["format"]]
    annotation = document.get("tensor:annotation", {}).get(ref)
    if annotation and "geometry" in annotation:
        return SlotKind(annotation["geometry"])
    kind = _column_type(document, ref) or ""
    if ref in document.get("labels:columns", {}):
        return SlotKind.CLASS_SEQUENCE if kind.startswith("list") else SlotKind.CLASS_INDEX
    if kind.startswith(("list<string", "list<large_string")):
        return SlotKind.TEXT_SEQUENCE
    if kind in ("string", "large_string"):
        return SlotKind.TEXT
    if kind.startswith("list"):
        return SlotKind.VECTOR
    return SlotKind.SCALAR


def _geometry_units(document: dict[str, Any], ref: str) -> str | None:
    upstream = document.get("annotation:columns", {}).get(ref.split(":", 1)[1] if ref.count(":") > 1 else ref)
    if upstream:
        return "normalized" if upstream["coordinates"] == "normalized" else None
    return document.get("tensor:annotation", {}).get(ref, {}).get("units")


def _float(value: Any) -> float | None:
    return None if value is None else float(value)


def _read_values(raster: dict[str, Any], entries: list[dict[str, Any]], bands: list[Band]
                 ) -> tuple[dict[str, Any], list[Band]]:
    """The slot-level scale, offset, units and nodata, and the bands with their own,
    from ``values:files`` and the ``tensor:raster`` remainder (see :func:`_split_values`).

    A collection written by others carries no ``tensor:`` marker: a value every band
    shares is the slot's, and one that differs between bands is each band's own."""
    marked: dict[int, set[str]] = {int(extra["index"]): set(extra.get("values", ()))
                                   for extra in raster.get("bands", [])}
    slot: dict[str, Any] = {}
    bands = list(bands)
    for key, attr, own in _VALUE_FIELDS:
        present = {i: _loaded(key, entry[key]) for i, entry in enumerate(entries) if key in entry}
        owners = {i for i, keys in marked.items() if key in keys}
        inherit = {i: v for i, v in present.items() if i not in owners}
        others = len(entries) - len([i for i in owners if i < len(entries)])
        if attr in raster:
            common = _loaded(key, raster[attr])
        elif key in raster.get("slot_values", ()):
            common = next(iter(present.values()))
        elif inherit and len(inherit) == others and all(_same(v, next(iter(inherit.values())))
                                                         for v in inherit.values()):
            common = next(iter(inherit.values()))
        else:
            common = None
            owners |= set(inherit)
        slot[attr] = common
        for i in sorted(owners):
            if i not in present:
                continue
            while len(bands) <= i:
                bands.append(Band(index=len(bands)))
            bands[i] = bands[i].model_copy(update={own: present[i]})
    return slot, bands


def decode(document: dict[str, Any]) -> MLContract:
    """The slot contract a TACO 4 collection document states."""
    structure = set(document.get("taco:structure", ()))
    raster_all = document.get("tensor:raster", {})
    amended_all = document.get("tensor:instrument", {})
    labels_all = document.get("tensor:labels", {})
    policy_all = document.get("tensor:policy", {}).get("slots", {})
    aeoi_files = document.get("instrument:files", {})
    aeoi_records = document.get("instrument:instruments", {})
    values_all = document.get("values:files", {})
    slots: dict[str, list[Slot]] = {"input": [], "target": []}
    for role, refs in (("input", document.get("ml:inputs", [])), ("target", document.get("ml:targets", []))):
        for ref in refs:
            is_file = ref in structure or ref in raster_all or ("." in ref.rsplit("/", 1)[-1] and ":" not in ref)
            raster = raster_all.get(ref, {})
            policy = dict(policy_all.get(ref, {}))
            kind = SlotKind(policy.pop("kind")) if "kind" in policy else _kind(ref, is_file, document, raster)
            pairs = instrument_pairs(aeoi_files.get(ref))
            bands: list[Band] = []
            for index, (name, ids) in enumerate(pairs):
                record = _instrument_bands(ids[0], aeoi_records)[name]
                radar = record.get("polarization") in _POLARISATIONS
                bands.append(Band(index=index, common_name=record.get("common_name"),
                                  center_wavelength=record.get("center_wavelength"),
                                  # a radar band's bandwidth is in MHz, not a width in nm
                                  full_width_half_max=None if radar else record.get("bandwidth"),
                                  polarisation=record["polarization"] if radar else None,
                                  gsd_m=record.get("gsd")))
            if pairs:
                for index, value in amended_all.get(ref, {}).get("gsd_m", {}).items():
                    bands[int(index)] = bands[int(index)].model_copy(update={"gsd_m": value})
            elif ref in amended_all:
                bands = [Band(**band) for band in amended_all[ref]["bands"]]
            for extra in raster.get("bands", []):
                index = extra["index"]
                while len(bands) <= index:
                    bands.append(Band(index=len(bands)))
                # Containers written before values:files keep unit and nodata here.
                update = {key: (_float(extra[key]) if key in ("nodata", "scale_factor", "scale_offset")
                                else extra[key])
                          for key in ("variable", "unit", "nodata", "gsd_m", "scale_factor", "scale_offset")
                          if key in extra}
                bands[index] = bands[index].model_copy(update=update)
            values, bands = _read_values(raster, values_all.get(ref) or [], bands)
            legend = (document.get("labels:files", {}) if is_file else document.get("labels:columns", {})).get(ref)
            classes = descriptions = None
            marker = labels_all.get(ref, {})
            no_data = list(marker.get("no_data") or [])     # containers written before labels 1.3.0
            class_codes = {int(c): int(i) for c, i in (marker.get("class_codes") or {}).items()} or None
            if legend and class_codes:
                # The file keeps the publisher's codes; each names its class index.
                by_index: dict[int, dict[str, Any]] = {}
                for code in sorted(class_codes):
                    entry = legend[str(code)]
                    index = class_codes[code]
                    if entry.get("nodata") and index not in no_data:
                        no_data.append(index)
                    by_index.setdefault(index, entry)
                count = 0
                while count in by_index:
                    count += 1
                classes = [by_index[k]["name"] for k in range(count)]
                described = [by_index[k].get("description") for k in range(count)]
                descriptions = described if any(described) else None
            elif legend:
                codes = sorted(int(code) for code in legend)
                no_data += [code for code in codes if legend[str(code)].get("nodata")]
                # Classes are positional, 0..k-1; a nodata code past them (255) is
                # only the ignore index.
                prefix = [code for position, code in enumerate(codes) if code == position]
                named = prefix + [code for code in codes[len(prefix):] if not legend[str(code)].get("nodata")]
                classes = [legend[str(code)]["name"] for code in named]
                described = [legend[str(code)].get("description") for code in named]
                descriptions = described if any(described) else None
            ignored = list(policy.pop("ignore_classes", None) or [])
            ignored += [code for code in no_data[1:] if code not in ignored]
            override = policy.pop("modality", ...)
            modality = ((None if override is None else Modality(override)) if override is not ...
                        else _modality(kind, raster, amended_all.get(ref), pairs, aeoi_records))
            structure_name = policy.pop("structure", "series" if kind is SlotKind.RASTER_SERIES else "single")
            slots[role].append(Slot(
                name=policy.pop("name", ref.rsplit("/", 1)[-1].split(".")[0].split(":")[-1]),
                kind=kind, role=role, modality=modality, structure=structure_name,
                path=ref if is_file else None, field=None if is_file else ref,
                bands=bands,
                calibration=Calibration(raster["calibration"]) if "calibration" in raster else None,
                scale_factor=values["scale_factor"], scale_offset=values["scale_offset"],
                approx_scale_factor=policy.pop("approx_scale_factor", None),
                approx_scale_offset=policy.pop("approx_scale_offset", None),
                processing_level=(ProcessingLevel(raster["processing_level"])
                                  if "processing_level" in raster else None),
                units=values["units"] or _geometry_units(document, ref), nodata=values["nodata"],
                classes=classes, class_descriptions=descriptions,
                class_scheme=marker.get("class_scheme"), class_map=marker.get("class_map"),
                class_codes=class_codes, class_dtype=marker.get("class_dtype"),
                ignore_index=no_data[0] if no_data else None,
                ignore_classes=ignored or None,
                counts_field=document.get("tensor:annotation", {}).get(ref, {}).get("counts"),
                optional="*[0," in ref,
                **{key: policy.pop(key) for key in ("time_field", "task_field", "members_field",
                                                    "crs_field", "task") if key in policy}))
    return MLContract(inputs=slots["input"], targets=slots["target"],
                      tasks=list(document.get("tasks", [])))


def is_tensor(document: dict[str, Any]) -> bool:
    return "tensor:version" in document


__all__ = ["KEYS", "VERSION", "Encoded", "decode", "document", "encode", "instrument_pairs", "is_tensor",
           "legend_codes", "match_instrument", "orient", "release_codes", "restore"]
