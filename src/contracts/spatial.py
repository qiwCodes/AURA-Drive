"""Versioned spatial metadata for offline perception and simulation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np

from .perception import ComponentFreshness, DegradedModeStatus, _JsonContract, _readonly_view

if TYPE_CHECKING:
    from src.fusion.localization import LocalizedObject


SPATIAL_SCHEMA_VERSION = "3.0.0"
VEHICLE_COORDINATE_FRAME = "vehicle_x_forward_y_left_z_up"

__all__ = [
    "SPATIAL_SCHEMA_VERSION", "VEHICLE_COORDINATE_FRAME", "SpatialMode", "ObservedRoadRegion",
    "UnknownRegion", "ValidProjectionRegion", "SpatialObjectContract", "SceneUncertaintySummary",
    "BEVSceneFrame", "BEVScenePayload", "spatial_object_from_localized",
]


class SpatialMode(str, Enum):
    METRIC_ESTIMATED = "metric_estimated"
    NON_METRIC = "non_metric"
    IMAGE_PLANE_ONLY = "image_plane_only"


@dataclass
class ObservedRoadRegion(_JsonContract):
    available: bool
    is_metric: bool
    label: str = "observed_semantic_road_not_verified_free_space"
    bev_coverage_ratio: float = 0.0
    polygon_xy: list[list[float]] | None = None


@dataclass
class UnknownRegion(_JsonContract):
    region_type: str
    description: str
    polygon_xy: list[list[float]]
    reason: str


@dataclass
class ValidProjectionRegion(_JsonContract):
    available: bool
    is_metric: bool
    max_reliable_x_m: float | None
    bev_bounds_m: dict[str, float] | None
    fov_polygon_xy: list[list[float]]
    valid_pixel_ratio: float


@dataclass
class SpatialObjectContract(_JsonContract):
    object_id: str
    source_track_id: int | None
    canonical_class: str
    observation_status: str
    source_frame_id: int
    source_timestamp: float
    bbox_xyxy: tuple[float, float, float, float]
    detection_confidence: float
    position_x_forward_m: float | None
    position_y_lateral_m: float | None
    non_metric_bev_x: float | None
    non_metric_bev_y: float | None
    position_validity: str
    projection_method: str
    covariance_or_error_bounds: dict[str, Any] | None
    relative_depth: dict[str, Any] | None
    uncertainty_reasons: list[str]
    freshness: dict[str, Any]
    footprint_type: str
    estimated_footprint_lwh_m: tuple[float, float, float] | None
    is_image_plane_only: bool
    history_xy: list[list[float]] = field(default_factory=list)
    composite_member_track_ids: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        metric = (self.position_x_forward_m, self.position_y_lateral_m)
        nominal = (self.non_metric_bev_x, self.non_metric_bev_y)
        for label, pair in (("metric", metric), ("non-metric", nominal)):
            if pair != (None, None):
                if any(not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) for value in pair):
                    raise ValueError(f"{label} BEV coordinates require a finite x/y pair")
                if self.is_image_plane_only:
                    raise ValueError("Image-plane-only objects cannot carry BEV coordinates")
        if metric[0] is not None and nominal[0] is not None:
            raise ValueError("An object cannot carry both metric and non-metric coordinates")


@dataclass
class SceneUncertaintySummary(_JsonContract):
    overall_reliability: str
    calibration_uncertainty_summary: dict[str, Any]
    high_uncertainty_object_count: int
    unreliable_reasons: list[str]
    is_calibrated_probability_interval: bool = False


@dataclass(kw_only=True)
class BEVSceneFrame(_JsonContract):
    schema_version: str = SPATIAL_SCHEMA_VERSION
    stream_id: str
    frame_id: int
    source_timestamp: float
    camera_profile_id: str
    coordinate_frame: str = VEHICLE_COORDINATE_FRAME
    calibration_status: str
    spatial_mode: SpatialMode
    ego_pose: dict[str, Any]
    ego_motion_source: str
    observed_road_region: ObservedRoadRegion
    lane_boundaries: list[dict[str, Any]]
    lane_topology_status: str
    spatial_objects: list[SpatialObjectContract]
    image_plane_only_objects: list[SpatialObjectContract]
    suppressed_ego_detections: list[dict[str, Any]]
    unknown_regions: list[UnknownRegion]
    valid_projection_region: ValidProjectionRegion
    uncertainty: SceneUncertaintySummary
    component_freshness: dict[str, ComponentFreshness]
    model_versions: dict[str, str]
    timing: dict[str, float]
    warnings: list[str]
    degraded_mode_status: DegradedModeStatus
    source_perception_schema_version: str = "2.0.0"

    def __post_init__(self) -> None:
        self.spatial_mode = SpatialMode(self.spatial_mode)
        self.degraded_mode_status = DegradedModeStatus(self.degraded_mode_status)
        if self.calibration_status not in {"verified", "estimated", "missing", "invalid"}:
            raise ValueError("Unknown camera calibration status")
        if self.spatial_mode == SpatialMode.METRIC_ESTIMATED:
            if self.calibration_status != "verified":
                raise ValueError("Metric-estimated scenes require verified calibration")
        elif any(obj.position_x_forward_m is not None or obj.position_y_lateral_m is not None
                 for obj in self.spatial_objects):
            raise ValueError("Metric coordinates require metric-estimated mode")
        if self.spatial_mode == SpatialMode.IMAGE_PLANE_ONLY and self.spatial_objects:
            raise ValueError("Image-plane-only scenes cannot carry spatial objects")
        if any(not obj.is_image_plane_only for obj in self.image_plane_only_objects):
            raise ValueError("Image-plane-only object list requires image-plane-only observations")


@dataclass
class BEVScenePayload:
    """Array views for consumers of dense data. Producers own the backing storage."""

    bev_road_mask: np.ndarray | None = None
    bev_lane_mask: np.ndarray | None = None
    stabilized_bev_lane_mask: np.ndarray | None = None
    verified_ego_mask: np.ndarray | None = None
    depth_viz_exclusion_mask: np.ndarray | None = None
    ego_excluded_depth_norm_meta: dict[str, float | None] | None = None

    def __post_init__(self) -> None:
        for name in ("bev_road_mask", "bev_lane_mask", "stabilized_bev_lane_mask",
                     "verified_ego_mask", "depth_viz_exclusion_mask"):
            setattr(self, name, _readonly_view(getattr(self, name)))


def spatial_object_from_localized(
    loc: LocalizedObject, history_xy: Sequence[Sequence[float]] | None = None,
) -> SpatialObjectContract:
    """Adapt a localization estimate without treating relative depth as a distance."""
    bounds = dict(loc.covariance_or_error_bounds or {})
    if (estimate := loc.uncertainty) is not None:
        bounds.update(
            sigma_x_m=estimate.sigma_x_m, sigma_y_m=estimate.sigma_y_m,
            bound_x_m=estimate.bound_x_m, bound_y_m=estimate.bound_y_m, cov_xy_m2=estimate.cov_xy_m2,
            is_calibrated_probability_interval=estimate.is_calibrated_probability_interval,
            reliability_status=estimate.reliability_status,
        )
    return SpatialObjectContract(
        object_id=loc.object_id, source_track_id=loc.source_track_id, canonical_class=loc.canonical_class,
        observation_status=loc.observation_status, source_frame_id=loc.source_frame_id,
        source_timestamp=loc.source_timestamp, bbox_xyxy=loc.bbox_xyxy, detection_confidence=loc.detection_confidence,
        position_x_forward_m=loc.position_x_forward_m, position_y_lateral_m=loc.position_y_lateral_m,
        non_metric_bev_x=loc.non_metric_bev_x, non_metric_bev_y=loc.non_metric_bev_y,
        position_validity=loc.position_validity, projection_method=loc.projection_method,
        covariance_or_error_bounds=bounds or None, relative_depth=None if loc.relative_depth is None else loc.relative_depth.copy(),
        uncertainty_reasons=loc.uncertainty_reasons.copy(), freshness=loc.freshness.copy(),
        footprint_type=loc.footprint_type, estimated_footprint_lwh_m=loc.estimated_footprint_lwh_m,
        is_image_plane_only=loc.is_image_plane_only,
        history_xy=[] if history_xy is None else [list(map(float, point)) for point in history_xy],
        composite_member_track_ids=loc.composite_member_track_ids.copy(),
    )
