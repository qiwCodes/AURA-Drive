"""Summarize closer-is-higher relative inverse depth in original-frame boxes."""

from __future__ import annotations

from collections.abc import Iterable
from math import ceil, floor
from numbers import Integral
from typing import TypedDict, Unpack

import numpy as np

from src.contracts import (
    DEPTH_SEMANTICS_RELATIVE_INVERSE,
    BoundingBoxXYXY,
    DepthResult,
    Detection,
    ObjectRelativeDepth,
    TrackState,
    ValidityStatus,
)

_MOVABLE_CLASSES = frozenset({"car", "truck", "bus", "motorcycle", "bicycle", "person"})


class _SamplingOptions(TypedDict, total=False):
    movable_class_id: int
    canonical_class: str | None
    inner_crop_ratio: float
    trim_fraction: float
    min_valid_pixels: int
    min_seg_overlap_ratio: float


class _DepthComparison(TypedDict):
    bbox: ObjectRelativeDepth
    robust: ObjectRelativeDepth
    relative_depth_shift: float | None
    dispersion_reduction: float | None


def _finite_values(region: np.ndarray) -> np.ndarray:
    return region[np.isfinite(region)]


def _select_pixels(
    region: np.ndarray,
    movable_mask: np.ndarray | None,
    inner_crop_ratio: float,
    min_valid_pixels: int,
    min_seg_overlap_ratio: float,
) -> tuple[np.ndarray, str]:
    if movable_mask is not None and np.count_nonzero(movable_mask) / region.size >= min_seg_overlap_ratio:
        movable = _finite_values(region[movable_mask])
        if movable.size >= min_valid_pixels:
            return movable, "seg_movable_intersection"

    if inner_crop_ratio < 1.0:
        height, width = region.shape
        inner_h = max(1, round(height * inner_crop_ratio))
        inner_w = max(1, round(width * inner_crop_ratio))
        y, x = (height - inner_h) // 2, (width - inner_w) // 2
        center = _finite_values(region[y:y + inner_h, x:x + inner_w])
        if center.size >= min_valid_pixels:
            return center, "eroded_center_roi"

    return _finite_values(region), "bbox_trimmed"


def summarize_object_relative_depth(
    bbox: BoundingBoxXYXY,
    depth_result: DepthResult | None,
    segmentation_mask: np.ndarray | None = None,
    *,
    movable_class_id: int = 3,
    canonical_class: str | None = None,
    inner_crop_ratio: float = 0.6,
    trim_fraction: float = 0.15,
    min_valid_pixels: int = 9,
    min_seg_overlap_ratio: float = 0.15,
) -> ObjectRelativeDepth:
    """Summarize finite depths with a median and full selected-region IQR.

    The semantic movable label can include multiple overlapping objects. The
    median limits the influence of minority background or neighboring pixels.
    Symmetric trimming by ``trim_fraction`` preserves the same median, computed
    directly alongside the IQR. Static classes and misaligned or insufficient
    masks use a centered crop. The full-box fallback accepts any finite support.
    Coverage is relative to the rasterized, clipped bounding box. A missing
    depth result uses frame ID and timestamp zero with status MISSING.
    """
    if not 0 < inner_crop_ratio <= 1 or not 0 <= trim_fraction < 0.5:
        raise ValueError("inner_crop_ratio must be in (0, 1] and trim_fraction in [0, 0.5)")
    if not isinstance(min_valid_pixels, Integral) or isinstance(min_valid_pixels, bool) or min_valid_pixels < 1:
        raise ValueError("min_valid_pixels must be a positive integer")
    if not 0 <= min_seg_overlap_ratio <= 1:
        raise ValueError("min_seg_overlap_ratio must be in [0, 1]")

    summary = ObjectRelativeDepth(
        relative_depth=None,
        valid_pixel_coverage=0.0,
        depth_dispersion=None,
        depth_frame_id=depth_result.source_frame_id if depth_result is not None else 0,
        depth_timestamp=depth_result.source_timestamp if depth_result is not None else 0.0,
        validity_status=depth_result.validity_status if depth_result is not None else ValidityStatus.MISSING,
        semantics=DEPTH_SEMANTICS_RELATIVE_INVERSE,
    )
    if depth_result is None or depth_result.validity_status != ValidityStatus.VALID:
        return summary
    raw = depth_result.relative_depth_map
    if raw is None:
        return summary

    summary.validity_status = ValidityStatus.INVALID
    if raw.ndim != 2 or raw.dtype.kind not in "fiu" or depth_result.representation_type != summary.semantics:
        return summary
    clipped = bbox.clip(*raw.shape)
    if clipped is None:
        return summary
    rows = slice(floor(clipped.y1), ceil(clipped.y2))
    cols = slice(floor(clipped.x1), ceil(clipped.x2))
    region = raw[rows, cols]
    movable_mask = None
    if (canonical_class in _MOVABLE_CLASSES and isinstance(segmentation_mask, np.ndarray)
            and segmentation_mask.shape == raw.shape):
        movable_mask = segmentation_mask[rows, cols] == movable_class_id

    finite, method = _select_pixels(region, movable_mask, inner_crop_ratio, min_valid_pixels, min_seg_overlap_ratio)
    summary.sampling_method = method
    if finite.size:
        q25, median, q75 = np.percentile(finite.astype(np.float64, copy=False), (25, 50, 75))
        summary.relative_depth = float(median)
        summary.valid_pixel_coverage = finite.size / region.size
        summary.depth_dispersion = float(q75 - q25)
        summary.validity_status = ValidityStatus.VALID
    return summary


def summarize_objects_relative_depth(
    boxes_or_detections_or_tracks: Iterable[BoundingBoxXYXY | Detection | TrackState],
    depth_result: DepthResult | None,
    segmentation_mask: np.ndarray | None = None,
    **sampling_options: Unpack[_SamplingOptions],
) -> dict[str, ObjectRelativeDepth]:
    """Use string track IDs and positional ``box:N`` or ``detection:N`` keys."""
    summaries = {}
    for index, item in enumerate(boxes_or_detections_or_tracks):
        options = sampling_options.copy()
        if isinstance(item, BoundingBoxXYXY):
            bbox, key = item, f"box:{index}"
        else:
            bbox = item.bbox
            options["canonical_class"] = item.canonical_class
            key = str(item.track_id) if isinstance(item, TrackState) else f"detection:{index}"
        if key in summaries:
            raise ValueError(f"Duplicate track ID {key} in object depth inputs")
        summaries[key] = summarize_object_relative_depth(bbox, depth_result, segmentation_mask, **options)
    return summaries


def compare_bbox_vs_robust_depth(
    bbox: BoundingBoxXYXY,
    depth_result: DepthResult | None,
    segmentation_mask: np.ndarray | None = None,
    **sampling_options: Unpack[_SamplingOptions],
) -> _DepthComparison:
    """Compare the full-box median/IQR with robust sampling on the same map.

    ``relative_depth_shift`` is robust minus full-box median. A positive
    ``dispersion_reduction`` means the robust ROI has a smaller IQR.
    """
    baseline = summarize_object_relative_depth(bbox, depth_result, inner_crop_ratio=1.0, trim_fraction=0.0)
    robust = summarize_object_relative_depth(bbox, depth_result, segmentation_mask, **sampling_options)
    shift = None
    if baseline.relative_depth is not None and robust.relative_depth is not None:
        shift = robust.relative_depth - baseline.relative_depth
    reduction = None
    if baseline.depth_dispersion is not None and robust.depth_dispersion is not None:
        reduction = baseline.depth_dispersion - robust.depth_dispersion
    return {"bbox": baseline, "robust": robust, "relative_depth_shift": shift, "dispersion_reduction": reduction}
