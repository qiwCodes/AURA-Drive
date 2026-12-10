"""Camera-specific ego-hood evidence for offline spatial fusion."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, floor
from numbers import Integral

import numpy as np

from src.contracts.perception import Detection, TrackState, _JsonContract
from src.geometry import CameraProfile

_LOGGER = logging.getLogger(__name__)
_PROTECTED_CLASSES = frozenset({
    "person", "bicycle", "motorcycle", "cyclist", "motorcyclist", "traffic_light", "stop_sign",
})
# Geometry without segmentation needs substantially stronger ROI agreement.
_GEOMETRY_ONLY_MIN_OVERLAP = 0.80


@dataclass(frozen=True)
class EgoMaskConfig:
    my_car_class_id: int = 4
    road_class_id: int = 0
    movable_class_id: int = 3
    temporal_ema_alpha: float = 0.25
    min_my_car_overlap_ratio: float = 0.35
    min_roi_overlap_ratio: float = 0.50
    bottom_edge_margin_frac: float = 0.92
    ego_vehicle_classes: tuple[str, ...] = ("car", "truck", "bus")
    max_plausible_ego_top_frac: float = 0.60
    min_ego_box_width_frac: float = 0.28
    min_temporal_stability_prob: float = 0.50
    exclude_ego_from_depth_viz: bool = True

    def __post_init__(self) -> None:
        class_ids = (self.my_car_class_id, self.road_class_id, self.movable_class_id)
        if len(set(class_ids)) != len(class_ids):
            raise ValueError("my_car, road, and movable class IDs must differ")
        for name in (
            "temporal_ema_alpha", "min_my_car_overlap_ratio", "min_roi_overlap_ratio",
            "bottom_edge_margin_frac", "max_plausible_ego_top_frac", "min_ego_box_width_frac",
            "min_temporal_stability_prob",
        ):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")


@dataclass
class SuppressionDecision(_JsonContract):
    item_id: str
    source_track_id: int | None
    canonical_class: str
    bbox_xyxy: tuple[float, float, float, float]
    suppressed: bool
    reason_code: str
    confidence: float
    roi_overlap_ratio: float
    my_car_overlap_ratio: float
    touches_bottom_edge: bool
    ambiguous: bool = False
    notes: str = ""


@dataclass
class EgoMaskResult:
    verified_ego_mask: np.ndarray
    camera_roi_mask: np.ndarray
    raw_my_car_mask: np.ndarray | None
    excluded_area_ratio: float
    false_my_car_outside_roi_ratio: float
    depth_viz_exclusion_mask: np.ndarray
    decisions: list[SuppressionDecision]
    kept_indices: list[int]
    suppressed_indices: list[int]
    ambiguous_indices: list[int]
    uncertainty_notes: list[str]


def _roi_polygon(profile: CameraProfile) -> tuple[tuple[float, float], ...]:
    spec = profile.ego_hood_roi_norm
    if not isinstance(spec, dict):
        raise ValueError("camera has no ego hood ROI definition")
    polygon = spec.get("polygon_xy_norm")
    if polygon is None:
        x1, y1, x2, y2 = (float(spec[key]) for key in ("x_min", "y_min", "x_max", "y_max"))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("ego hood ROI edges must enclose a positive area")
        polygon = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
    vertices = np.asarray(polygon, dtype=np.float64)
    if (vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3
            or not ((0 <= vertices) & (vertices <= 1)).all()):
        raise ValueError("ego hood ROI requires at least three normalized XY vertices")
    x, y = vertices.T
    if np.dot(x, np.roll(y, -1)) == np.dot(y, np.roll(x, -1)):
        raise ValueError("ego hood ROI polygon must enclose a positive area")
    return tuple((float(u), float(v)) for u, v in vertices)


def _rasterize_roi(image_hw: tuple[int, int], polygon: tuple[tuple[float, float], ...]) -> np.ndarray:
    height, width = image_hw
    roi = np.zeros(image_hw, dtype=bool)
    x = (np.arange(width) + 0.5) / width
    y = (np.arange(height) + 0.5) / height
    # Even-odd ray casting over pixel centers avoids rounding the hood edge into the road.
    for (u1, v1), (u2, v2) in zip(polygon, polygon[1:] + polygon[:1]):
        start, stop = y.searchsorted([min(v1, v2), max(v1, v2)])
        if start < stop:
            crossings = u1 + ((y[start:stop] - v1) / (v2 - v1)) * (u2 - u1)
            roi[start:stop] ^= x < crossings[:, None]
    roi.setflags(write=False)
    return roi


def _overlap(region: np.ndarray, footprint: np.ndarray | None, pixel_count: int) -> float:
    if not pixel_count:
        return 0.0
    return np.count_nonzero(region if footprint is None else region & footprint) / pixel_count


class EgoMaskEvaluator:
    """Evaluate ordered frames of an active stream and reset when the stream or ROI changes."""

    def __init__(self, config: EgoMaskConfig = EgoMaskConfig()) -> None:
        self.config = config
        self.reset()

    def reset(self, stream_id: str | None = None) -> None:
        """Clear the hood history and optionally select the next stream."""
        self._stream_id = stream_id
        self._roi_key = None
        self._roi = None
        self._ema = None

    def _stable_pixels(self, roi: np.ndarray, raw: np.ndarray | None) -> np.ndarray:
        alpha = self.config.temporal_ema_alpha
        if self._ema is not None:
            self._ema *= 1 - alpha
            if raw is not None:
                self._ema[raw & roi] += alpha
        elif raw is not None:
            # A trusted camera ROI provides a prior even on the first frame.
            self._ema = (raw & roi).astype(np.float32)
        if self._ema is None:
            return np.zeros_like(roi)
        return roi & (self._ema >= self.config.min_temporal_stability_prob)

    def evaluate(
        self,
        items: Sequence[Detection | TrackState],
        profile: CameraProfile,
        image_hw: tuple[int, int],
        *,
        seg_mask: np.ndarray | None = None,
        stream_id: str | None = None,
        detection_masks: Sequence[np.ndarray | None] | None = None,
    ) -> EgoMaskResult:
        """Return index-aligned decisions and masks without changing the input buffers.

        Overlaps use the visible bbox pixels or the optional instance footprint
        within the box. The reported my_car overlap counts only pixels in the ROI.
        Without an explicit stream ID, tracks identify the active stream.
        """
        if len(image_hw) != 2 or any(
            not isinstance(size, Integral) or isinstance(size, bool) or size <= 0 for size in image_hw
        ):
            raise ValueError("image_hw must be (H, W) with positive integers")
        input_streams = {item.stream_id for item in items if isinstance(item, TrackState)}
        if len(input_streams) > 1:
            raise ValueError("ego mask evaluation requires tracks from a single stream")
        if stream_id is None:
            stream_id = next(iter(input_streams), self._stream_id or "default")
        if not isinstance(stream_id, str) or not stream_id:
            raise ValueError("stream_id must be a non-empty string")
        if detection_masks is not None and (len(detection_masks) != len(items) or any(
            mask is not None and (not isinstance(mask, np.ndarray) or mask.shape != image_hw or mask.dtype != np.bool_)
            for mask in detection_masks
        )):
            raise ValueError("detection_masks must align with items and contain bool (H, W) masks or None")

        cfg = self.config
        height, width = image_hw
        notes: list[str] = []
        polygon = ()
        if profile.has_visible_ego_hood:
            try:
                polygon = _roi_polygon(profile)
            except (KeyError, TypeError, ValueError):
                notes.append("invalid_or_missing_ego_hood_roi")
        if stream_id != self._stream_id:
            self.reset(stream_id)
        roi_key = (profile.camera_id, image_hw, polygon)
        if roi_key != self._roi_key or self._roi is None:
            self._roi = _rasterize_roi(image_hw, polygon)
            self._roi_key = roi_key
            self._ema = None
        roi = self._roi

        raw = None
        if seg_mask is not None and (
            not isinstance(seg_mask, np.ndarray) or seg_mask.shape != image_hw or seg_mask.dtype.kind not in "iu"
        ):
            notes.append("invalid_segmentation_mask")
            seg_mask = None
        if seg_mask is not None:
            raw = seg_mask == cfg.my_car_class_id
        elif polygon and not notes:
            notes.append("my_car_segmentation_unavailable")
        raw_count = np.count_nonzero(raw) if raw is not None else 0
        in_roi = raw & roi if polygon and raw is not None else None
        inside_count = np.count_nonzero(in_roi) if in_roi is not None else 0
        false_ratio = (raw_count - inside_count) / raw_count if raw_count else 0.0
        if false_ratio > 0:
            notes.append("my_car_outside_camera_roi")
            _LOGGER.debug("stream=%s camera=%s false_my_car_outside_roi_ratio=%.6f",
                          stream_id, profile.camera_id, false_ratio)

        geometry_pixels = roi
        if polygon and seg_mask is not None:
            # Current road/movable evidence vetoes both historical and ROI-only pixels.
            geometry_pixels = roi & (seg_mask != cfg.road_class_id) & (seg_mask != cfg.movable_class_id)
        stable = self._stable_pixels(roi, raw) & geometry_pixels if polygon else roi
        verified = stable.copy()
        decisions: list[SuppressionDecision] = []
        for index, item in enumerate(items):
            is_track = isinstance(item, TrackState)
            label = item.canonical_class
            box = item.bbox.clip(height, width)
            crop = (slice(0, 0), slice(0, 0)) if box is None else (
                slice(floor(box.y1), ceil(box.y2)), slice(floor(box.x1), ceil(box.x2)),
            )
            instance_mask = detection_masks[index] if detection_masks is not None else None
            footprint = instance_mask[crop] if instance_mask is not None else None
            roi_region = roi[crop]
            count = roi_region.size if footprint is None else np.count_nonzero(footprint)
            roi_overlap = _overlap(roi_region, footprint, count) if polygon else 0.0
            my_car_overlap = _overlap(in_roi[crop], footprint, count) if in_roi is not None else 0.0
            touches_bottom = box is not None and box.y2 >= height * cfg.bottom_edge_margin_frac

            if not profile.has_visible_ego_hood:
                reason = "kept_no_ego_hood_on_camera"
            elif label in _PROTECTED_CLASSES or label not in cfg.ego_vehicle_classes:
                reason = "kept_non_ego_class"
            elif roi_overlap < cfg.min_roi_overlap_ratio:
                reason = "kept_outside_ego_roi"
            elif (box is None or not touches_bottom or box.y1 < height * cfg.max_plausible_ego_top_frac
                  or box.width < width * cfg.min_ego_box_width_frac):
                reason = "kept_genuine_nearby_vehicle_plausibility"
            elif (in_roi is not None and my_car_overlap >= cfg.min_my_car_overlap_ratio
                  and _overlap(stable[crop] & in_roi[crop], footprint, count) >= cfg.min_my_car_overlap_ratio):
                reason = "suppressed_ego_hood_roi_and_my_car"
            elif (_overlap(geometry_pixels[crop], footprint, count)
                  >= max(cfg.min_roi_overlap_ratio, _GEOMETRY_ONLY_MIN_OVERLAP)):
                reason = "suppressed_ego_hood_verified_roi_geometry"
                verified[crop] |= geometry_pixels[crop] if footprint is None else geometry_pixels[crop] & footprint
            else:
                reason = "kept_ambiguous_conservative"

            decisions.append(SuppressionDecision(
                item_id=f"track:{item.track_id}" if is_track else f"det:{index}",
                source_track_id=item.track_id if is_track else None,
                canonical_class=label,
                bbox_xyxy=item.bbox.as_tuple(),
                suppressed=reason.startswith("suppressed_"),
                reason_code=reason,
                confidence=item.detection_confidence if is_track else item.confidence,
                roi_overlap_ratio=roi_overlap,
                my_car_overlap_ratio=my_car_overlap,
                touches_bottom_edge=touches_bottom,
                ambiguous=reason == "kept_ambiguous_conservative",
            ))

        exclusion = verified if cfg.exclude_ego_from_depth_viz else np.zeros_like(verified)
        for mask in (verified, exclusion, raw):
            if mask is not None:
                mask.setflags(write=False)
        return EgoMaskResult(
            verified, roi.view(), raw, np.count_nonzero(verified) / verified.size, false_ratio, exclusion, decisions,
            [i for i, decision in enumerate(decisions) if not decision.suppressed],
            [i for i, decision in enumerate(decisions) if decision.suppressed],
            [i for i, decision in enumerate(decisions) if decision.ambiguous],
            notes,
        )


def compute_ego_excluded_depth_normalization(
    relative_depth_map: np.ndarray,
    exclusion_mask: np.ndarray,
    low_pct: float = 2.0,
    high_pct: float = 98.0,
) -> dict[str, float]:
    """Compute Phase 02 display metadata over finite pixels outside the ego mask.

    Undefined percentiles are NaN, with zero finite coverage when no pixels remain.
    """
    depth = np.asarray(relative_depth_map)
    if depth.ndim != 2 or depth.dtype.kind not in "fiu":
        raise ValueError("relative_depth_map must be a numeric (H, W) array")
    if exclusion_mask.shape != depth.shape or exclusion_mask.dtype != np.bool_:
        raise ValueError("exclusion_mask must be bool and match the depth map shape")
    if not 0 <= low_pct < high_pct <= 100:
        raise ValueError("percentiles must satisfy 0 <= low_pct < high_pct <= 100")

    # Boolean indexing owns this buffer, so percentile selection can reorder it.
    samples = depth[np.isfinite(depth) & ~exclusion_mask].astype(np.float64, copy=False)
    p_low = median = p_high = minimum = maximum = float("nan")
    if samples.size:
        p_low, median, p_high = map(float, np.percentile(samples, (low_pct, 50, high_pct), overwrite_input=True))
        minimum, maximum = float(samples.min()), float(samples.max())
    return {
        "p_low": p_low, "p_high": p_high, "min": minimum, "max": maximum, "median": median,
        "finite_ratio": samples.size / depth.size if depth.size else 0.0,
        "low_pct": float(low_pct), "high_pct": float(high_pct),
    }
