"""Versioned data contracts for offline and simulated perception.

Boxes use continuous XYXY edges in the original image, with a top-left origin
and valid edges in ``[0, W] x [0, H]`` after clipping. Images are NumPy HWC
arrays of RGB uint8 pixels, shaped ``(H, W, 3)``. Class masks are integer
``(H, W)`` arrays. Confidence and depth maps are floating-point ``(H, W)``
arrays. Model-specific tensors stay inside the model adapters.

Relative inverse depth is non-metric. Larger values indicate closer objects
within the same depth representation. Source timestamps, age, and velocity
use seconds. Fields ending in ``_ms`` measure processing time in milliseconds.

Array fields hold read-only views without copying. Producers own the storage
and must keep the backing buffers unchanged while consumers use the results.
``to_dict()`` summarizes arrays by shape and dtype, expands nested contracts
and enums, and represents non-finite scalar values as JSON null. Metadata may
contain string-keyed mappings, sequences, and JSON or NumPy scalar values.

An absent component is represented by ``None``. A present result carries an
explicit validity status and its source frame and timestamp, even when stale.
A valid empty detection or tracking list means the component ran with no
observations. Errors may include a diagnostic message alongside the status.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from math import isfinite
from numbers import Integral, Real
from typing import Any

import numpy as np

SCHEMA_VERSION = "2.0.0"
COORDINATE_CONVENTION = "pixel_xyxy_top_left_origin"
COLOR_CONVENTION = "RGB_uint8"
TIME_UNITS = "seconds"
DEPTH_SEMANTICS_RELATIVE_INVERSE = "relative_inverse_depth_higher_is_closer_non_metric"


class ValidityStatus(str, Enum):
    VALID = "valid"
    STALE = "stale"
    MISSING = "missing"
    INVALID = "invalid"
    DISABLED = "disabled"
    ERROR = "error"


class TrackLifecycleState(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    EXPIRED = "expired"


class ObservationStatus(str, Enum):
    OBSERVED = "observed"
    PREDICTED = "predicted"


class TrafficLightState(str, Enum):
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    OFF = "off"
    UNKNOWN = "unknown"


class DegradedModeStatus(str, Enum):
    NOMINAL = "nominal"
    PARTIAL = "partial"
    DEGRADED = "degraded"
    FAILED = "failed"


def _json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return _json_value(value.value)
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _json_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Perception metadata keys must be strings")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if isfinite(number) else None
    raise TypeError(f"Unsupported perception metadata type {type(value).__name__}")


class _JsonContract:
    def to_dict(self) -> dict[str, Any]:
        """Return JSON-ready values and array summaries without copying buffers."""
        return _json_value(self)


def _readonly_view(array: np.ndarray | None) -> np.ndarray | None:
    if array is None:
        return None
    if not isinstance(array, np.ndarray):
        raise ValueError("Perception buffers must be NumPy arrays")
    view = array.view()
    view.setflags(write=False)
    return view


def _is_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


@dataclass(frozen=True)
class BoundingBoxXYXY(_JsonContract):
    """Finite, positive-area XYXY box, possibly awaiting clipping to a frame."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for name in ("x1", "y1", "x2", "y2"):
            value = getattr(self, name)
            if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value):
                raise ValueError("Bounding box coordinates must be finite numbers")
            object.__setattr__(self, name, float(value))
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Bounding box requires x2 > x1 and y2 > y1")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.width / 2, self.y1 + self.height / 2)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def clip(self, height: int, width: int) -> BoundingBoxXYXY | None:
        """Intersect with the image bounds and return None for zero overlap."""
        if not (_is_integer(height) and _is_integer(width)) or min(height, width) < 0:
            raise ValueError("Image height and width must be non-negative integers")
        x1, y1 = max(self.x1, 0.0), max(self.y1, 0.0)
        x2, y2 = min(self.x2, width), min(self.y2, height)
        return BoundingBoxXYXY(x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None

    def iou(self, other: BoundingBoxXYXY) -> float:
        intersection_width = min(self.x2, other.x2) - max(self.x1, other.x1)
        intersection_height = min(self.y2, other.y2) - max(self.y1, other.y1)
        if intersection_width <= 0 or intersection_height <= 0:
            return 0.0
        intersection = intersection_width * intersection_height
        return intersection / (self.area + other.area - intersection)


@dataclass
class FramePacket(_JsonContract):
    stream_id: str
    frame_id: int
    source_timestamp: float
    original_image_shape: tuple[int, int, int]
    source_metadata: dict[str, Any] = field(default_factory=dict)
    image_rgb: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not _is_integer(self.frame_id) or self.frame_id < 0:
            raise ValueError("frame_id must be a non-negative integer")
        timestamp = self.source_timestamp
        if (not isinstance(timestamp, Real) or isinstance(timestamp, bool)
                or not isfinite(timestamp) or timestamp < 0):
            raise ValueError("source_timestamp must be finite and non-negative")
        shape = self.original_image_shape
        if (not isinstance(shape, tuple) or len(shape) != 3
                or not all(_is_integer(size) for size in shape)
                or min(shape[:2]) <= 0 or shape[2] != 3):
            raise ValueError("original_image_shape must be (H, W, 3) with positive H and W")
        if self.image_rgb is not None:
            if not isinstance(self.image_rgb, np.ndarray) or self.image_rgb.shape != shape:
                raise ValueError("image_rgb shape must match original_image_shape")
            if self.image_rgb.dtype != np.uint8:
                raise ValueError("image_rgb must use RGB uint8 pixels")
            self.image_rgb = _readonly_view(self.image_rgb)


@dataclass
class SegmentationResult(_JsonContract):
    source_frame_id: int
    source_timestamp: float
    class_mask: np.ndarray | None
    confidence_summary: dict[str, Any]
    model_id: str
    validity_status: ValidityStatus
    confidence_map: np.ndarray | None = None
    inference_ms: float = 0.0
    error_message: str | None = None

    def __post_init__(self) -> None:
        self.class_mask = _readonly_view(self.class_mask)
        self.confidence_map = _readonly_view(self.confidence_map)


@dataclass
class TrafficLightAssessment(_JsonContract):
    state: TrafficLightState
    confidence: float
    reason: str
    crop_hw: tuple[int, int]


@dataclass
class Detection(_JsonContract):
    frame_id: int
    timestamp: float
    bbox: BoundingBoxXYXY
    canonical_class: str
    source_class_id: int
    source_class_name: str
    confidence: float
    model_id: str
    traffic_light: TrafficLightAssessment | None = None


@dataclass
class DetectionResult(_JsonContract):
    source_frame_id: int
    source_timestamp: float
    detections: list[Detection]
    model_id: str
    validity_status: ValidityStatus
    inference_ms: float = 0.0
    error_message: str | None = None


@dataclass
class ObjectRelativeDepth(_JsonContract):
    relative_depth: float | None
    valid_pixel_coverage: float
    depth_dispersion: float | None
    depth_frame_id: int
    depth_timestamp: float
    validity_status: ValidityStatus
    sampling_method: str = "bbox_trimmed"
    semantics: str = DEPTH_SEMANTICS_RELATIVE_INVERSE


@dataclass
class TrackState(_JsonContract):
    track_id: int
    stream_id: str
    canonical_class: str
    bbox: BoundingBoxXYXY
    detection_confidence: float
    first_seen_timestamp: float
    last_seen_timestamp: float
    first_seen_frame_id: int
    last_seen_frame_id: int
    age_frames: int
    hits: int
    time_since_update: int
    lifecycle_state: TrackLifecycleState
    observation_status: ObservationStatus
    image_plane_velocity_px_per_s: tuple[float, float] = (0.0, 0.0)
    history_centers: list[tuple[float, float]] = field(default_factory=list)
    relative_depth: ObjectRelativeDepth | None = None
    traffic_light: TrafficLightAssessment | None = None


@dataclass
class TrackingResult(_JsonContract):
    source_frame_id: int
    source_timestamp: float
    stream_id: str
    active_tracks: list[TrackState]
    tracker_id: str
    validity_status: ValidityStatus
    update_ms: float = 0.0
    error_message: str | None = None

    @property
    def observed_track_count(self) -> int:
        return sum(track.observation_status == ObservationStatus.OBSERVED for track in self.active_tracks)

    @property
    def predicted_track_count(self) -> int:
        return sum(track.observation_status == ObservationStatus.PREDICTED for track in self.active_tracks)


@dataclass
class DepthResult(_JsonContract):
    source_frame_id: int
    source_timestamp: float
    relative_depth_map: np.ndarray | None
    representation_type: str
    normalization_metadata: dict[str, float]
    model_id: str
    validity_status: ValidityStatus
    inference_ms: float = 0.0
    error_message: str | None = None

    def __post_init__(self) -> None:
        self.relative_depth_map = _readonly_view(self.relative_depth_map)


@dataclass
class ComponentFreshness(_JsonContract):
    component: str
    source_frame_id: int | None
    source_timestamp: float | None
    frame_lag: int | None
    age_sec: float | None
    is_stale: bool
    validity_status: ValidityStatus


@dataclass
class PerceptionFrame(_JsonContract):
    frame_packet: FramePacket
    segmentation: SegmentationResult | None = None
    detection: DetectionResult | None = None
    tracking: TrackingResult | None = None
    depth: DepthResult | None = None
    object_depths: dict[str, ObjectRelativeDepth] = field(default_factory=dict)
    timing_ms: dict[str, float] = field(default_factory=dict)
    freshness: dict[str, ComponentFreshness] = field(default_factory=dict)
    model_versions: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    degraded_mode_status: DegradedModeStatus = DegradedModeStatus.NOMINAL
    schema_version: str = SCHEMA_VERSION
