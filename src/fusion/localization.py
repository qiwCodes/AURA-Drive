"""Ground-contact localization for offline images and simulation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from math import ceil, floor, isfinite
from numbers import Integral
from typing import Any

import cv2
import numpy as np

from src.contracts.perception import (
    BoundingBoxXYXY,
    Detection,
    ObjectRelativeDepth,
    ObservationStatus,
    TrackState,
    _JsonContract,
)
from src.geometry import (
    CalibrationStatus,
    CameraProfile,
    SpatialUncertaintyEstimate,
    UncertaintyConfig,
    project_pixel_to_ground,
    propagate_ground_projection_uncertainty,
)

from .rider_association import AssociatedEntity, RiderAssociationStatus


class ContactPointMethod(str, Enum):
    BBOX_BOTTOM_CENTER = "bbox_bottom_center"
    ROBUST_LOWER_REGION = "robust_lower_region"
    SEG_SUPPORTED_CONTACT = "seg_supported_contact"


# Length, width, height in meters for visualization templates only. These
# constants are class priors and do not measure any observed object's dimensions.
CLASS_FOOTPRINT_TEMPLATES_M: dict[str, tuple[float, float, float]] = {
    "car": (4.5, 1.8, 1.5),
    "truck": (8.0, 2.5, 3.2),
    "bus": (10.0, 2.5, 3.2),
    "person": (0.45, 0.55, 1.7),
    "bicycle": (1.8, 0.6, 1.0),
    "motorcycle": (2.1, 0.75, 1.15),
    "cyclist": (1.8, 0.65, 1.7),
    "motorcyclist": (2.1, 0.8, 1.65),
}


@dataclass
class LocalizedObject(_JsonContract):
    object_id: str
    source_track_id: int | None
    source_detection_index: int | None
    canonical_class: str
    observation_status: str
    source_frame_id: int
    source_timestamp: float
    bbox_xyxy: tuple[float, float, float, float]
    detection_confidence: float
    contact_uv: tuple[float, float] | None
    contact_occluded: bool
    position_x_forward_m: float | None
    position_y_lateral_m: float | None
    non_metric_bev_x: float | None
    non_metric_bev_y: float | None
    position_validity: str
    projection_method: str
    uncertainty: SpatialUncertaintyEstimate | None
    covariance_or_error_bounds: dict[str, Any] | None
    relative_depth: dict[str, Any] | None
    uncertainty_reasons: list[str]
    freshness: dict[str, Any]
    footprint_type: str
    estimated_footprint_lwh_m: tuple[float, float, float] | None
    is_image_plane_only: bool
    composite_member_track_ids: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class LocalizationConfig:
    contact_method: ContactPointMethod = ContactPointMethod.ROBUST_LOWER_REGION
    min_x_m: float = 1.5
    max_x_m: float = 60.0
    max_abs_y_m: float = 20.0
    min_horizon_margin_px: float = 10.0
    elevated_classes: tuple[str, ...] = ("traffic_light", "stop_sign")
    bottom_clip_margin_px: float = 3.0
    movable_class_id: int = 3
    road_class_id: int = 0
    uncertainty_config: UncertaintyConfig = UncertaintyConfig()

    def __post_init__(self) -> None:
        object.__setattr__(self, "contact_method", ContactPointMethod(self.contact_method))
        for name in ("min_x_m", "max_x_m", "max_abs_y_m", "min_horizon_margin_px", "bottom_clip_margin_px"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.max_x_m < self.min_x_m:
            raise ValueError("max_x_m must be greater than or equal to min_x_m")
        if self.movable_class_id == self.road_class_id:
            raise ValueError("movable and road class IDs must differ")


class SpatialLocalizer:
    """Project a ground contact under the camera profile's declared spatial mode."""

    def __init__(self, config: LocalizationConfig = LocalizationConfig()) -> None:
        self.config = config

    def _segmentation_contact(
        self, box: BoundingBoxXYXY, clipped: BoundingBoxXYXY, seg_mask: np.ndarray,
    ) -> tuple[float, float] | None:
        x1, x2 = floor(clipped.x1), ceil(clipped.x2)
        y1 = floor(max(clipped.y1, box.y2 - 0.35 * box.height))
        region = seg_mask[y1:ceil(clipped.y2), x1:x2]
        foreground = region if region.dtype == np.bool_ else region == self.config.movable_class_id
        min_area = max(4, ceil(foreground.size * 0.05))
        if np.count_nonzero(foreground) < min_area:
            return None

        _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), connectivity=8)
        areas = stats[:, cv2.CC_STAT_AREA]
        supported = np.flatnonzero(areas[1:] >= min_area) + 1
        if not len(supported):
            return None
        bottom_rows = stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT] - 1
        component = max(supported, key=lambda label: (bottom_rows[label], areas[label]))
        row = int(bottom_rows[component])
        columns = np.flatnonzero(labels[row] == component)
        spans = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
        below = None
        if region.dtype != np.bool_ and y1 + row + 1 < seg_mask.shape[0]:
            below = seg_mask[y1 + row + 1, x1:x2] == self.config.road_class_id
        contact_span = max(spans, key=lambda span: (
            np.count_nonzero(below[span]) if below is not None else 0, len(span),
        ))
        return x1 + float(contact_span.mean()), float(y1 + row)

    def estimate_contact_point(
        self,
        bbox: BoundingBoxXYXY,
        image_hw: tuple[int, int],
        method: ContactPointMethod | str | None = None,
        seg_mask: np.ndarray | None = None,
        ego_mask: np.ndarray | None = None,
    ) -> tuple[tuple[float, float] | None, str, bool]:
        """Estimate the visible contact, returning its method and occlusion flag.

        A boolean segmentation mask can supply an object-specific foreground.
        Integer segmentation masks use the configured movable and road labels.
        """
        height, width = image_hw
        if min(image_hw) <= 0:
            raise ValueError("image_hw must be (H, W) with positive integers")
        if ego_mask is not None and (
            not isinstance(ego_mask, np.ndarray) or ego_mask.shape != image_hw or ego_mask.dtype != np.bool_
        ):
            raise ValueError("ego_mask must be a bool (H, W) mask")
        requested = self.config.contact_method if method is None else ContactPointMethod(method)
        actual = (ContactPointMethod.ROBUST_LOWER_REGION if requested == ContactPointMethod.SEG_SUPPORTED_CONTACT
                  else requested)
        clipped = bbox.clip(height, width)
        if clipped is None or bbox.y2 >= height - self.config.bottom_clip_margin_px:
            return None, actual.value, True

        left = clipped.x1 + 0.2 * clipped.width
        right = clipped.x2 - 0.2 * clipped.width
        u = left + (right - left) / 2
        v = clipped.y2 if actual == ContactPointMethod.BBOX_BOTTOM_CENTER else clipped.y2 - 0.02 * clipped.height
        if ego_mask is not None:
            bottom_row = ceil(clipped.y2) - 1
            bottom_band = ego_mask[bottom_row, floor(left):ceil(right)]
            if (ego_mask[bottom_row, floor(u)] or ego_mask[floor(clipped.y2), floor(u)]
                    or np.count_nonzero(bottom_band) * 2 >= bottom_band.size):
                return None, actual.value, True

        if (requested == ContactPointMethod.SEG_SUPPORTED_CONTACT and isinstance(seg_mask, np.ndarray)
                and seg_mask.shape == image_hw and seg_mask.dtype.kind in "biu"):
            contact = self._segmentation_contact(bbox, clipped, seg_mask)
            if contact is not None:
                u, v = contact
                actual = requested
        if ego_mask is not None and ego_mask[floor(v), floor(u)]:
            return None, actual.value, True
        return (u, v), actual.value, False

    def localize_object(
        self,
        item: Detection | TrackState | AssociatedEntity,
        profile: CameraProfile,
        image_hw: tuple[int, int],
        *,
        seg_mask: np.ndarray | None = None,
        ego_mask: np.ndarray | None = None,
        source_detection_index: int | None = None,
        relative_depth: ObjectRelativeDepth | None = None,
        frame_id: int | None = None,
        timestamp: float | None = None,
    ) -> LocalizedObject:
        """Localize one observation. Association results require their fusion frame and time.

        The camera profile explicitly selects non_metric mode for eligible
        estimated calibration. Nominal BEV coordinates use this camera prior
        and are visualization coordinates. Relative depth remains a separate cue.
        """
        if frame_id is not None and (not isinstance(frame_id, Integral) or isinstance(frame_id, bool) or frame_id < 0):
            raise ValueError("frame_id must be a nonnegative integer")
        if timestamp is not None and (not isfinite(timestamp) or timestamp < 0):
            raise ValueError("timestamp must be finite and nonnegative")
        source_track_id = None
        member_track_ids: list[int] = []
        track_lag = None
        if isinstance(item, TrackState):
            source_track_id = item.track_id
            object_id = f"track:{item.track_id}"
            source_frame_id, source_timestamp = item.last_seen_frame_id, item.last_seen_timestamp
            observation_status = ObservationStatus(item.observation_status).value
            track_lag = item.time_since_update
            confidence = item.detection_confidence
            if relative_depth is None:
                relative_depth = item.relative_depth
        elif isinstance(item, AssociatedEntity):
            if frame_id is None or timestamp is None:
                raise ValueError("frame_id and timestamp are required to localize an associated entity")
            object_id = item.entity_id
            source_frame_id, source_timestamp = frame_id, timestamp
            observation_status, confidence = ObservationStatus(item.observation_status).value, item.confidence
            if item.status in (RiderAssociationStatus.CYCLIST, RiderAssociationStatus.MOTORCYCLIST):
                member_track_ids = item.original_track_ids.copy()
                source_detection_index = None
            elif item.rider_index is not None:
                source_track_id = item.rider_track_id
                source_detection_index = item.rider_index if source_track_id is None else None
            elif item.vehicle_index is not None:
                source_track_id = item.vehicle_track_id
                source_detection_index = item.vehicle_index if source_track_id is None else None
            if relative_depth is None:
                relative_depth = item.relative_depth
        else:
            object_id = f"det:{source_detection_index if source_detection_index is not None else 0}"
            source_frame_id, source_timestamp = item.frame_id, item.timestamp
            observation_status, confidence = ObservationStatus.OBSERVED.value, item.confidence

        if not 0 <= confidence <= 1:
            raise ValueError("detection confidence must be in [0, 1]")
        predicted = observation_status == ObservationStatus.PREDICTED
        age_sec = None if timestamp is None else timestamp - source_timestamp
        frame_lag = track_lag if frame_id is None else frame_id - source_frame_id
        if isinstance(item, AssociatedEntity) and predicted:
            # The association knows its fusion time, and its members' ages are unknown.
            age_sec = frame_lag = None
        if ((age_sec is not None and (not isfinite(age_sec) or age_sec < 0))
                or (frame_lag is not None and frame_lag < 0)):
            raise ValueError("localization time and frame must not precede the source observation")
        result = LocalizedObject(
            object_id=object_id, source_track_id=source_track_id, source_detection_index=source_detection_index,
            canonical_class=item.canonical_class, observation_status=observation_status,
            source_frame_id=source_frame_id, source_timestamp=source_timestamp, bbox_xyxy=item.bbox.as_tuple(),
            detection_confidence=confidence, contact_uv=None, contact_occluded=False,
            position_x_forward_m=None, position_y_lateral_m=None, non_metric_bev_x=None, non_metric_bev_y=None,
            position_validity="image_plane_only", projection_method="none", uncertainty=None,
            covariance_or_error_bounds=None, relative_depth=None if relative_depth is None else relative_depth.to_dict(),
            uncertainty_reasons=[],
            freshness={"source_frame_id": source_frame_id, "source_timestamp": source_timestamp,
                       "frame_lag": frame_lag, "age_sec": age_sec,
                       "is_stale": predicted or (frame_lag or 0) > 0 or (age_sec or 0) > 0},
            footprint_type="image_plane_only", estimated_footprint_lwh_m=None, is_image_plane_only=True,
            composite_member_track_ids=member_track_ids,
        )
        cfg = self.config
        if result.canonical_class in {"traffic_light", "stop_sign"} or result.canonical_class in cfg.elevated_classes:
            result.uncertainty_reasons.append("elevated_image_plane_only_class")
            return result

        uv, method, occluded = self.estimate_contact_point(item.bbox, image_hw, cfg.contact_method, seg_mask, ego_mask)
        result.contact_uv, result.contact_occluded = uv, occluded
        if occluded:
            result.uncertainty_reasons.append("occluded_ground_contact")
        elif method != cfg.contact_method.value:
            result.uncertainty_reasons.append("segmentation_contact_fallback")
        if predicted:
            result.uncertainty_reasons.append("predicted_observation")

        metric = profile.is_metric_valid
        non_metric = (profile.calibration_status == CalibrationStatus.ESTIMATED
                      and profile.spatial_mode_capability == "non_metric" and profile.is_projectable)
        if not (metric or non_metric):
            result.position_validity = "missing_calibration"
            result.uncertainty_reasons.append(
                "missing_calibration" if profile.calibration_status == CalibrationStatus.MISSING else "invalid_calibration"
            )
            return result
        if non_metric:
            result.uncertainty_reasons.append("non_metric_camera_calibration")
        if uv is None or occluded or (predicted and isinstance(item, AssociatedEntity)):
            result.position_validity = "occluded_or_unreliable"
            if predicted and isinstance(item, AssociatedEntity):
                result.uncertainty_reasons.append("association_member_ages_unavailable")
            return result

        # A resolution change is assumed to be a full-frame resize.
        image_wh = (image_hw[1], image_hw[0])
        if profile.native_resolution_wh != image_wh:
            profile = profile.for_image_resolution(*image_wh)
        result.projection_method = "ground_plane_ray_intersection" if metric else "nominal_ground_plane_ray_intersection"
        projection = project_pixel_to_ground(
            *uv, profile, min_horizon_margin_px=cfg.min_horizon_margin_px, min_x_m=cfg.min_x_m,
            max_x_m=cfg.max_x_m, max_abs_y_m=cfg.max_abs_y_m,
        )
        x, y = projection.x_forward_m, projection.y_lateral_m
        if not projection.valid or x is None or y is None or not (isfinite(x) and isfinite(y)):
            result.position_validity = "invalid_projection"
            result.uncertainty_reasons.append(projection.reason if not projection.valid else "non_finite_projection")
            return result

        if metric:
            uncertainty = propagate_ground_projection_uncertainty(
                *uv, profile, cfg.uncertainty_config, detection_confidence=confidence, staleness_sec=age_sec or 0.0,
            )
            result.uncertainty = uncertainty
            result.uncertainty_reasons.extend(uncertainty.uncertainty_reasons)
            if uncertainty.cov_xy_m2 is not None:
                result.covariance_or_error_bounds = {
                    "cov_xy_m2": uncertainty.cov_xy_m2, "bound_x_m": uncertainty.bound_x_m,
                    "bound_y_m": uncertainty.bound_y_m,
                }
            if uncertainty.reliability_status in {"unknown", "unreliable"}:
                result.position_validity = "occluded_or_unreliable"
                return result
            result.position_x_forward_m, result.position_y_lateral_m = x, y
            result.position_validity = "metric_valid"
        else:
            result.non_metric_bev_x, result.non_metric_bev_y = x, y
            result.position_validity = "non_metric_estimated"

        result.is_image_plane_only = False
        template = CLASS_FOOTPRINT_TEMPLATES_M.get(result.canonical_class)
        result.estimated_footprint_lwh_m = template
        result.footprint_type = "estimated_template" if template is not None else "unknown"
        return result

    def localize_batch(
        self,
        items: Sequence[Detection | TrackState | AssociatedEntity],
        profile: CameraProfile,
        image_hw: tuple[int, int],
        *,
        seg_mask: np.ndarray | None = None,
        ego_mask: np.ndarray | None = None,
        object_depths: Mapping[str, ObjectRelativeDepth] | None = None,
        frame_id: int | None = None,
        timestamp: float | None = None,
    ) -> tuple[list[LocalizedObject], list[LocalizedObject]]:
        """Partition results by whether they have a usable spatial coordinate."""
        spatial: list[LocalizedObject] = []
        image_plane: list[LocalizedObject] = []
        for index, item in enumerate(items):
            detection_index = index if isinstance(item, Detection) else None
            if isinstance(item, TrackState):
                depth_key = f"track:{item.track_id}"
            elif isinstance(item, AssociatedEntity):
                depth_key = item.entity_id
            else:
                depth_key = f"det:{index}"
            result = self.localize_object(
                item, profile, image_hw, seg_mask=seg_mask, ego_mask=ego_mask, source_detection_index=detection_index,
                relative_depth=None if object_depths is None else object_depths.get(depth_key),
                frame_id=frame_id, timestamp=timestamp,
            )
            target = image_plane if result.is_image_plane_only else spatial
            target.append(result)
        return spatial, image_plane
