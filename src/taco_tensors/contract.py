"""The ML contract: which assets a model reads, and what it predicts.

``taco:structure`` says how a dataset is stored. This says how it is used: the
role of each asset, the shape of each target, and the physical meaning of the
values.

In a TACO 4 collection the contract is assembled from several extensions (see
:mod:`taco_tensors.tensor`). Older collections store it whole under
``tensor:contract`` or ``ml:contract``, and :func:`contract_of` reads either.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ScopedModel(BaseModel):
    """A frozen model that refuses unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


CollectionModel = ScopedModel


class _Vocabulary(str, Enum):
    """A list of names that prints as the name itself, the way a contract stores it.

    Without this, `str(Task.COUNTING)` and f-strings give `Task.COUNTING`, and any
    key, file name or prompt built from a value would quietly change spelling.
    """

    def __str__(self) -> str:
        return self.value

    __format__ = str.__format__      # so f"{value:>12}" pads the name, too


class Calibration(_Vocabulary):
    """Whether the stored values convert back to a physical quantity."""

    PHYSICAL = "physical"                #: already in `units`, e.g. 284.3 K
    SCALED = "scaled"                    #: `value * scale_factor + scale_offset` gives `units`
    DIGITAL_NUMBER = "digital_number"    #: a real quantity, but no conversion published here
    REQUANTISED = "requantised"          #: rescaled to fit a storage type, original range lost
    RENDER = "render"                    #: an 8-bit picture of the data, e.g. a SAR quicklook
    UNDECLARED = "undeclared"            #: the publisher does not say


class ProcessingLevel(_Vocabulary):
    """How far the values have been processed from raw sensor output."""

    TOA = "toa"                          #: top of atmosphere, e.g. Sentinel-2 L1C
    BOA = "boa"                          #: bottom of atmosphere, e.g. Sentinel-2 L2A
    DERIVED = "derived"                  #: computed from another product, e.g. an index
    NA = "n/a"                           #: not applicable, e.g. an annotation raster
    UNKNOWN = "unknown"                  #: not stated


class VariableKind(_Vocabulary):
    """What a variable holds, and therefore how it is read or predicted."""

    RASTER = "raster"                    #: (C, H, W), e.g. a 3x512x512 RGB tile
    RASTER_SERIES = "raster_series"      #: (T, C, H, W), e.g. 12 monthly Sentinel-2 scenes
    MASK = "mask"                        #: (H, W) class indices, e.g. 0..10 land cover
    MASK_SERIES = "mask_series"          #: (T, H, W) class indices, one per date
    MASK_SET = "mask_set"                #: (N, H, W) binary masks, one per object
    INSTANCE_ID = "instance_id"          #: (H, W) object ids, e.g. 499 field parcels
    SCALAR = "scalar"                    #: one number, e.g. 12.4 (canopy height, m)
    CLASS_INDEX = "class_index"          #: one index, e.g. 3 -> "farmland"
    CLASS_MULTIHOT = "class_multihot"    #: (K,) of 0/1, e.g. 4 of 19 land-cover labels
    CLASS_SEQUENCE = "class_sequence"    #: (N,) indices, one per object or question
    CLASS_DISTRIBUTION = "class_distribution"  #: (K,) floats, one per class, e.g. species encounter rates
    BBOX_2D = "bbox_2d"                  #: (N, 4) x0, y0, x1, y1 in pixels
    BBOX_OBB = "bbox_obb"                #: (N, 5) cx, cy, w, h, angle; angle in radians
    POLYGON = "polygon"                  #: flat (x, y) pixel vertices plus a per-ring length
    POINT_2D = "point_2d"                #: (N, 2) x, y in pixels
    TEXT = "text"                        #: one string, e.g. a caption
    TEXT_SEQUENCE = "text_sequence"      #: (N,) strings, e.g. questions and answers
    AUDIO = "audio"                      #: (channels, samples), e.g. 1 x 220500 at 44.1 kHz
    VIDEO = "video"                      #: an encoded clip, read frame by frame
    VECTOR = "vector"                    #: (D,) embedding, e.g. 768 floats
    GRAPH = "graph"                      #: nodes and edges


class Modality(_Vocabulary):
    """What the values are a measurement of."""

    OPTICAL = "optical"                  #: RGB or RGB-NIR, e.g. aerial or PlanetScope
    MULTISPECTRAL = "multispectral"      #: a few to tens of bands, e.g. Sentinel-2
    HYPERSPECTRAL = "hyperspectral"      #: hundreds of contiguous bands, e.g. EnMAP
    SAR = "sar"                          #: radar backscatter, e.g. Sentinel-1 VV/VH
    THERMAL = "thermal"                  #: emitted radiance, e.g. Landsat ST_B10
    ELEVATION = "elevation"              #: terrain or surface height, e.g. a DEM
    ATMOSPHERIC = "atmospheric"          #: column or profile, e.g. Sentinel-5P NO2
    BIOPHYSICAL = "biophysical"          #: a modelled quantity, e.g. biomass, yield
    LABEL_RASTER = "label_raster"        #: annotation, not a measurement
    MAP_RENDER = "map_render"            #: a rendered map or basemap tile
    VISUAL_PROMPT = "visual_prompt"      #: a drawn point, box or mask marking the region a question is about
    TEXT = "text"
    AUDIO = "audio"
    VIDEO = "video"
    VECTOR = "vector"
    OTHER = "other"


class Task(_Vocabulary):
    """Task names that tools know about.

    The first group are the STAC MLM task names, unchanged. MLM has no words for
    vision-language work, so the second group adds them in the same style. A
    contract may name a task that is not listed here; it still validates.
    """

    REGRESSION = "regression"
    CLASSIFICATION = "classification"                        #: per pixel
    SCENE_CLASSIFICATION = "scene-classification"            #: one label per image
    DETECTION = "detection"
    OBJECT_DETECTION = "object-detection"
    SEGMENTATION = "segmentation"
    SEMANTIC_SEGMENTATION = "semantic-segmentation"
    INSTANCE_SEGMENTATION = "instance-segmentation"
    PANOPTIC_SEGMENTATION = "panoptic-segmentation"
    SIMILARITY_SEARCH = "similarity-search"
    GENERATIVE = "generative"
    IMAGE_CAPTIONING = "image-captioning"
    SUPER_RESOLUTION = "super-resolution"
    DOWNSCALING = "downscaling"

    ORIENTED_OBJECT_DETECTION = "oriented-object-detection"  #: rotated boxes
    CHANGE_DETECTION = "change-detection"
    VISUAL_QUESTION_ANSWERING = "visual-question-answering"
    REGION_CAPTIONING = "region-captioning"                  #: describe one marked region
    CHANGE_CAPTIONING = "change-captioning"                  #: describe what changed between two dates
    GROUNDED_DESCRIPTION = "grounded-description"            #: a caption with boxes for what it mentions
    VISUAL_GROUNDING = "visual-grounding"                    #: find the box a phrase refers to
    REFERRING_SEGMENTATION = "referring-segmentation"        #: find the mask a phrase refers to
    REASONING_SEGMENTATION = "reasoning-segmentation"        #: the same, when the phrase only implies the object
    RELATION_PREDICTION = "relation-prediction"              #: how two objects relate
    COUNTING = "counting"
    IMAGE_TEXT_RETRIEVAL = "image-text-retrieval"
    OBJECT_TRACKING = "object-tracking"                      #: one given object's box in every frame
    PREFERENCE_RANKING = "preference-ranking"                #: which of several answers people preferred


class ClassScheme(_Vocabulary):
    """Shared legends that datasets can map their own classes onto.

    A variable keeps its own legend in `classes`. Declaring a scheme with a `class_map`
    says where each of those classes lands in the shared one, so two datasets can
    be trained together on the same label space. No scheme means the dataset's
    own legend is the only one. Other schemes may be named, in their own
    namespace; only the ones listed here come with their classes.
    """

    LC11 = "ml:lc11"                     #: ESA WorldCover's land-cover classes
    BINARY = "ml:binary"                 #: negative and positive, e.g. flood or no flood


# The classes of each scheme, in index order. Index 0 of LC11 is kept for pixels
# with no data, so a class that maps nowhere is never counted as a real one.
SCHEME_CLASSES: dict[ClassScheme, tuple[str, ...]] = {
    ClassScheme.LC11: (
        "no_data", "tree_cover", "shrubland", "grassland", "cropland", "built_up",
        "bare_sparse_vegetation", "snow_and_ice", "permanent_water", "herbaceous_wetland",
        "mangroves", "moss_and_lichen",
    ),
    ClassScheme.BINARY: ("negative", "positive"),
}


class Band(ScopedModel):
    """One band of a variable. Spectral and radar fields are both optional, so one
    band table serves every modality."""

    index: int
    common_name: str | None = None
    center_wavelength: float | None = Field(default=None, description="Centre wavelength, in nm")
    full_width_half_max: float | None = Field(
        default=None, description="Full width at half maximum, in nm")
    variable: str | None = Field(
        default=None, description="Quantity this band measures, preferably a CF standard name "
                                  "(a band property, not a contract Variable)")
    polarisation: Literal["VV", "VH", "HH", "HV", "VV-VH", "HH-HV"] | None = Field(
        default=None, description="Radar transmit and receive polarisation")
    unit: str | None = None
    gsd_m: float | None = Field(default=None, description="Ground sample distance, in metres")
    nodata: float | None = None
    scale_factor: float | None = Field(
        default=None, description="This band's multiplicative factor, where it is not the variable's")
    scale_offset: float | None = Field(
        default=None, description="This band's offset, where it is not the variable's")


class Variable(ScopedModel):
    """One thing a model reads or predicts."""

    name: str
    kind: VariableKind
    role: Literal["input", "target"] | None = Field(
        default=None, description="Set from the list the variable appears in")
    modality: Modality | None = None
    structure: Literal["single", "bitemporal", "series", "video", "mosaic", "cross-view"] = "single"

    path: str | list[str] | None = Field(
        default=None,
        description="Asset path within the sample; a list for a series, in temporal order")
    field: str | None = Field(default=None, description="Metadata column holding the value")

    bands: list[Band] = Field(default_factory=list)
    calibration: Calibration | None = None
    scale_factor: float | None = Field(
        default=None, description="Multiplicative factor used to unpack values")
    scale_offset: float | None = Field(
        default=None, description="Offset used to unpack values")
    approx_scale_factor: float | None = Field(
        default=None,
        description="Approximate multiplicative factor, where no exact conversion is published")
    approx_scale_offset: float | None = Field(
        default=None, description="Offset paired with `approx_scale_factor`")
    processing_level: ProcessingLevel | None = None
    units: str | None = None
    nodata: float | None = None

    classes: list[str] | None = Field(
        default=None, description="Class names as stored, index-aligned to the values")
    class_descriptions: list[str | None] | None = Field(
        default=None,
        description="Readable name per class, index-aligned to `classes`; null keeps the stored name")
    class_scheme: str | None = Field(
        default=None, description="Shared legend these classes map onto, through `class_map`")
    class_map: list[int] | None = Field(
        default=None, description="Native class index to canonical class index")
    ignore_index: int | None = Field(
        default=None, description="Class a loss must not score, such as unannotated pixels")
    ignore_classes: list[int] | None = Field(
        default=None, description="Further classes a loss must not score")
    class_codes: dict[int, int] | None = Field(
        default=None,
        description="Stored code -> class index, where a mask file keeps the publisher's own codes "
                    "(0/255, 10..70, palette positions); the reader returns class indices")
    class_dtype: str | None = Field(
        default=None, description="Dtype of the class indices the reader returns for `class_codes`")

    crs: str | None = Field(
        default=None,
        description="CRS of this variable's grid, constant over the variable, such as EPSG:32631; "
                    "`crs_field` when it varies per sample")
    crs_field: str | None = Field(default=None, description="Column holding this variable's CRS")
    time_field: str | None = Field(default=None, description="Column holding acquisition times")
    counts_field: str | None = Field(default=None, description="Column holding per-object counts")
    members_field: str | None = Field(
        default=None,
        description="Column naming the members of a set, one entry per member in member order")
    task_field: str | None = Field(default=None, description="Column naming the task of each record")
    frames_field: str | None = Field(default=None, description="Column holding the number of frames")
    task: str | None = Field(
        default=None,
        description="The task this target serves, where the collection lists several, "
                    "such as change-detection beside semantic-segmentation")
    optional: bool = Field(default=False, description="Whether samples may omit this variable")


class MLContract(CollectionModel):
    """What a model reads and what it predicts, for this collection."""

    inputs: list[Variable]
    targets: list[Variable] = Field(default_factory=list)
    tasks: list[str] = Field(
        default_factory=list, description="Tasks these target variables can serve")

    @model_validator(mode="after")
    def _stamp_roles(self) -> MLContract:
        """Fill each variable's role from the list it appears in, and reject a mismatch."""
        for role, variables in (("input", self.inputs), ("target", self.targets)):
            for variable in variables:
                if variable.role is None:
                    object.__setattr__(variable, "role", role)
                elif variable.role != role:
                    raise ValueError(f"variable {variable.name!r} is declared {variable.role!r} "
                                     f"but appears under {role}s")
        return self


# Collection keys a contract may be stored under, preferred first.
CONTRACT_KEYS = ("tensor:contract", "ml:contract")


def contract_key(collection: dict[str, Any]) -> str | None:
    """The key a collection document stores its contract under, or None."""
    return next((key for key in CONTRACT_KEYS if key in collection), None)


def contract_of(collection: dict[str, Any]) -> MLContract:
    """The contract a collection document declares, under `tensor:` or `ml:`."""
    key = contract_key(collection)
    if key is None:
        raise KeyError(f"declares no {' or '.join(CONTRACT_KEYS)}")
    return MLContract.model_validate(collection[key])


# Names before the rename to "variable", kept for one release.
_DEPRECATED = {"Slot": "Variable", "SlotKind": "VariableKind"}


def __getattr__(name: str) -> Any:
    if name in _DEPRECATED:
        import warnings
        warnings.warn(f"taco_tensors.contract.{name} is deprecated; use {_DEPRECATED[name]}",
                      DeprecationWarning, stacklevel=2)
        return globals()[_DEPRECATED[name]]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CONTRACT_KEYS",
    "SCHEME_CLASSES",
    "Band",
    "Calibration",
    "ClassScheme",
    "MLContract",
    "Modality",
    "ProcessingLevel",
    "Task",
    "Variable",
    "VariableKind",
    "contract_key",
    "contract_of",
]
