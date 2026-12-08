"""The ``tensor:`` namespace: what a model needs that TACO 4.0.0 does not say yet.

A TACO 4.0.0 collection already states which files and columns a model reads and
predicts (``ml:inputs``, ``ml:targets``), what a label code means
(``labels:files``, ``labels:columns``), which instrument bands a file holds
(``instrument:files``), the split and the citation. The slot contract
(:class:`~taco_tensors.contract.MLContract`) is split across those keys, and only
the remainder goes under ``tensor:``. The remainder is grouped by where each
field is expected to move upstream, so it can move without rewriting data:

``tensor:raster``
    Per file: calibration, scale and offset, units, nodata, processing level, the
    array axes of a Rumi file (``byx`` or ``tbyx``), and per-band variables that
    have no wavelength (elevation, backscatter, NDVI). A proposed raster extension,
    named after STAC ``raster:``.
``tensor:annotation``
    Per geometry column, what upstream's ``annotation:`` (1.0.0) does not hold: the
    column of per-query object counts, and, for polygons, the columns saying which
    rings were reversed or reopened to make them clockwise and open, so the
    release's vertex order comes back exactly. A geometry in units other than
    pixels (metres in a CRS) has no place in ``annotation:`` yet and is described
    here in full.
``tensor:instrument``
    Per file whose bands no ``instrument:`` record can describe: radar
    polarisations, nominal bands of a rendered picture, per-band GSD.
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

import math
from dataclasses import dataclass, field
from typing import Any

from .contract import Band, Calibration, MLContract, Modality, ProcessingLevel, Slot, SlotKind

VERSION = "0.1.0"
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
    """A slot contract stated as TACO 4.0.0 collection keys."""

    inputs: list[str] = field(default_factory=list)
    targets: list[str] = field(default_factory=list)
    #: ref -> code -> (name, description, nodata), for ``labels:files`` / ``labels:columns``
    labels_files: dict[str, dict[int, tuple[str, str | None, bool]]] = field(default_factory=dict)
    labels_columns: dict[str, dict[int, tuple[str, str | None, bool]]] = field(default_factory=dict)
    #: ref -> {name, version, url}, for ``labels:legends``
    legends: dict[str, dict[str, str]] = field(default_factory=dict)
    #: field -> {format, coordinates, file, angle, classes}, for ``annotation:columns``
    annotation: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: file -> (AEOI instrument ids, band names), for ``instrument:files``
    instrument_files: dict[str, tuple[list[str], list[str]]] = field(default_factory=dict)
    #: instruments missing from AEOI, for ``instrument:instruments``
    instrument_custom: dict[str, dict[str, Any]] = field(default_factory=dict)
    tensor: dict[str, Any] = field(default_factory=dict)


def _aeoi_bands(identifier: str) -> dict[str, dict[str, Any]]:
    from taco.extensions._builtin.instrument.models import _aeoi_record

    return _aeoi_record(identifier)["bands"]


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
    table = custom[candidates[0]]["bands"] if candidates[0] in custom else _aeoi_bands(candidates[0])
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
        other_bands = custom[other]["bands"] if other in custom else _aeoi_bands(other)
        if not set(names) <= set(other_bands):
            return None
    return names


def encode(contract: MLContract, *, where: dict[str, str], axes: dict[str, str],
           instruments: dict[str, list[str]] | None = None,
           custom: dict[str, dict[str, Any]] | None = None,
           column_types: dict[str, str] | None = None,
           legends: dict[str, dict[str, str]] | None = None,
           geometry: dict[str, dict[str, Any]] | None = None) -> Encoded:
    """State `contract` as TACO 4.0.0 keys plus the ``tensor:`` remainder.

    `where` maps each slot name to its new reference: a structure declaration or a
    qualified column (``ds:question``, ``sample/rumi:ds:date``). Column pointers
    (``time_field`` and the like) are mapped with the same table, keyed by the old
    reference. `axes` gives ``byx`` or ``tbyx`` for each raster file. `instruments`
    lists the AEOI instruments a file's bands may come from. `legends` names the
    publisher's standard legend of a labelled file or column (``labels:legends``).
    `geometry` adds, per geometry slot name, what ``annotation:`` needs and the
    contract does not say: ``file`` (else the one fixed raster input), ``angle``
    (required for oriented boxes), ``classes``, and the ``reversed`` and ``closed``
    columns :func:`orient` fills for polygons.
    """
    geometry = geometry or {}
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
            record = _clean({
                "axes": axes.get(ref),
                "calibration": slot.calibration.value if slot.calibration else None,
                "scale_factor": slot.scale_factor, "scale_offset": slot.scale_offset,
                "units": slot.units, "nodata": _json_number(_number(slot.nodata)),
                "processing_level": slot.processing_level.value if slot.processing_level else None,
            })
            # A band that is a quantity rather than a channel of an instrument (a
            # DEM, an alpha mask) is described here in full, GSD included.
            variables = [_clean({"index": b.index, "variable": b.variable, "unit": b.unit,
                                 "nodata": _json_number(_number(b.nodata)),
                                 "gsd_m": b.gsd_m if _derived(b) else None})
                         for b in slot.bands if b.variable or b.unit or b.nodata is not None or _derived(b)]
            if variables:
                record["bands"] = variables
            raster[ref] = record
            names = match_instrument(list(slot.bands), instruments.get(ref, []), custom=custom)
            if names is not None:
                out.instrument_files[ref] = (instruments[ref], names)
                for identifier in instruments[ref]:
                    if identifier in (custom or {}):
                        out.instrument_custom[identifier] = custom[identifier]
                # The product's own pixel size where it is not the sensor's (a mosaic
                # resampled to 4.78 m from 3 m scenes): an amendment per band index.
                first = instruments[ref][0]
                table = (custom or {}).get(first, {}).get("bands") or _aeoi_bands(first)
                bands = [b for b in slot.bands if not _derived(b)]
                gsd = {str(b.index): b.gsd_m for b, name in zip(bands, names, strict=True)
                       if b.gsd_m is not None and b.gsd_m != table.get(name, {}).get("gsd")}
                if gsd:
                    amended[ref] = {"gsd_m": gsd}
            elif any(not _derived(b) for b in slot.bands):
                # Temporary: bands TACO's instrument extension cannot hold yet, radar
                # polarisations above all (instrument 1.0.0 requires a wavelength), and
                # nominal channels of a camera whose response is not published.
                amended[ref] = {"bands": [_clean({
                    "index": b.index, "common_name": b.common_name,
                    "center_wavelength": b.center_wavelength, "full_width_half_max": b.full_width_half_max,
                    "polarisation": b.polarisation, "gsd_m": b.gsd_m})
                    for b in slot.bands if not _derived(b)]}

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
            (out.labels_files if is_file else out.labels_columns)[ref] = legend_codes(slot)
            if slot.name in (legends or {}):
                out.legends[ref] = legends[slot.name]
            marker = _clean({"class_scheme": slot.class_scheme, "class_map": slot.class_map})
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
    derived = {slot.name: slot for slot in (*decode(document).inputs, *decode(document).targets)}
    for slot in (*contract.inputs, *contract.targets):
        got = derived[slot.name]
        rules = policy[where[slot.name]]
        for name in ("kind", "modality", "structure"):
            mine, theirs = getattr(slot, name), getattr(got, name)
            if mine != theirs:
                rules[name] = mine.value if hasattr(mine, "value") else mine
    out.tensor = {key: value for key, value in out.tensor.items() if value}
    return out


def _document(encoded: Encoded, column_types: dict[str, str]) -> dict[str, Any]:
    """The collection keys `encoded` produces, as they read back from COLLECTION.json."""
    def legend(table):
        return {ref: {str(code): _clean({"name": name, "description": description, "nodata": nodata or None})
                      for code, (name, description, nodata) in codes.items()} for ref, codes in table.items()}
    doc: dict[str, Any] = {"ml:inputs": encoded.inputs, "ml:targets": encoded.targets,
                           "labels:files": legend(encoded.labels_files),
                           "labels:columns": legend(encoded.labels_columns),
                           "annotation:columns": encoded.annotation,
                           "instrument:files": {ref: {"instruments": ids, "bands": names}
                                                for ref, (ids, names) in encoded.instrument_files.items()},
                           "instrument:instruments": {
                               identifier: encoded.instrument_custom.get(identifier)
                               or {"bands": _aeoi_bands(identifier)}
                               for ids, _ in encoded.instrument_files.values() for identifier in ids},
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
              aeoi: tuple[list[str], list[str]] | None, types: dict[str, Any]) -> Modality | None:
    if kind in _TEXT:
        return Modality.TEXT
    if kind in _MASK_KINDS:
        return Modality.LABEL_RASTER
    if kind not in (SlotKind.RASTER, SlotKind.RASTER_SERIES):
        return None
    variables = {band.get("variable") for band in raster.get("bands", [])}
    if amended and any(band.get("polarisation") for band in amended.get("bands", ())):
        return Modality.SAR
    if aeoi and any("polarization" in (types.get(aeoi[0][0], {}).get("bands") or _aeoi_bands(aeoi[0][0]))[name]
                    for name in aeoi[1]):
        return Modality.SAR
    if "surface_altitude" in variables or "height_above_mean_sea_level" in variables:
        return Modality.ELEVATION
    count = len(aeoi[1]) if aeoi else len(amended.get("bands", ())) if amended else 0
    if count == 0:
        return None
    if (aeoi and types.get(aeoi[0][0], {}).get("type") == "hyperspectral") or count >= 50:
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


def decode(document: dict[str, Any]) -> MLContract:
    """The slot contract a TACO 4.0.0 collection document states."""
    structure = set(document.get("taco:structure", ()))
    raster_all = document.get("tensor:raster", {})
    amended_all = document.get("tensor:instrument", {})
    labels_all = document.get("tensor:labels", {})
    policy_all = document.get("tensor:policy", {}).get("slots", {})
    aeoi_files = document.get("instrument:files", {})
    aeoi_records = document.get("instrument:instruments", {})
    slots: dict[str, list[Slot]] = {"input": [], "target": []}
    for role, refs in (("input", document.get("ml:inputs", [])), ("target", document.get("ml:targets", []))):
        for ref in refs:
            is_file = ref in structure or ref in raster_all or ("." in ref.rsplit("/", 1)[-1] and ":" not in ref)
            raster = raster_all.get(ref, {})
            policy = dict(policy_all.get(ref, {}))
            kind = SlotKind(policy.pop("kind")) if "kind" in policy else _kind(ref, is_file, document, raster)
            files = aeoi_files.get(ref)
            aeoi = (files["instruments"], files["bands"]) if files else None
            bands: list[Band] = []
            if aeoi:
                table = aeoi_records.get(aeoi[0][0], {}).get("bands") or _aeoi_bands(aeoi[0][0])
                for index, name in enumerate(aeoi[1]):
                    record = table[name]
                    radar = record.get("polarization") in _POLARISATIONS
                    bands.append(Band(index=index, common_name=record.get("common_name"),
                                      center_wavelength=record.get("center_wavelength"),
                                      # a radar band's bandwidth is in MHz, not a width in nm
                                      full_width_half_max=None if radar else record.get("bandwidth"),
                                      polarisation=record["polarization"] if radar else None,
                                      gsd_m=record.get("gsd")))
                for index, value in amended_all.get(ref, {}).get("gsd_m", {}).items():
                    bands[int(index)] = bands[int(index)].model_copy(update={"gsd_m": value})
            elif ref in amended_all:
                bands = [Band(**band) for band in amended_all[ref]["bands"]]
            for extra in raster.get("bands", []):
                index = extra["index"]
                while len(bands) <= index:
                    bands.append(Band(index=len(bands)))
                bands[index] = bands[index].model_copy(update={
                    "variable": extra.get("variable"), "unit": extra.get("unit"),
                    "nodata": _float(extra.get("nodata")),
                    **({"gsd_m": extra["gsd_m"]} if "gsd_m" in extra else {})})
            legend = (document.get("labels:files", {}) if is_file else document.get("labels:columns", {})).get(ref)
            classes = descriptions = None
            marker = labels_all.get(ref, {})
            no_data = list(marker.get("no_data") or [])     # containers written before labels 1.3.0
            if legend:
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
                        else _modality(kind, raster, amended_all.get(ref), aeoi, aeoi_records))
            structure_name = policy.pop("structure", "series" if kind is SlotKind.RASTER_SERIES else "single")
            slots[role].append(Slot(
                name=policy.pop("name", ref.rsplit("/", 1)[-1].split(".")[0].split(":")[-1]),
                kind=kind, role=role, modality=modality, structure=structure_name,
                path=ref if is_file else None, field=None if is_file else ref,
                bands=bands,
                calibration=Calibration(raster["calibration"]) if "calibration" in raster else None,
                scale_factor=raster.get("scale_factor"), scale_offset=raster.get("scale_offset"),
                approx_scale_factor=policy.pop("approx_scale_factor", None),
                approx_scale_offset=policy.pop("approx_scale_offset", None),
                processing_level=(ProcessingLevel(raster["processing_level"])
                                  if "processing_level" in raster else None),
                units=raster.get("units") or _geometry_units(document, ref), nodata=_float(raster.get("nodata")),
                classes=classes, class_descriptions=descriptions,
                class_scheme=marker.get("class_scheme"), class_map=marker.get("class_map"),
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


__all__ = ["KEYS", "VERSION", "Encoded", "decode", "encode", "is_tensor", "legend_codes", "match_instrument",
           "orient", "restore"]
