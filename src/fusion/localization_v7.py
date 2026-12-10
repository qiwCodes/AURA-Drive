"""CPU-only ground-contact and center localization for Phase 07 research."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from math import ceil, floor, hypot, isfinite, radians
from typing import Any, Protocol

import numpy as np

from src.contracts.perception import (
    BoundingBoxXYXY, Detection, ObjectRelativeDepth, ObservationStatus, TrackState, ValidityStatus, _JsonContract,
)
from src.geometry import (
    R_CAMERA_FROM_VEHICLE_NOMINAL,
    CameraProfile,
    UncertaintyConfig,
    camera_extrinsics_from_mount,
    euler_zyx_from_rotation,
    project_pixel_to_ground,
    propagate_ground_projection_uncertainty,
)

from .ego_motion import EgoMotionDelta, EgoMotionSource, warp_bev_points_2d
from .localization import CLASS_FOOTPRINT_TEMPLATES_M, ContactPointMethod, SpatialLocalizer


class LocalizationV7Method(str, Enum):
    BASELINE_ROBUST_LOWER = "baseline_robust_lower"
    EXACT_BOTTOM_CONTACT = "exact_bottom_contact"
    REAR_FACE_CENTER_COMPENSATED = "rear_face_center_compensated"
    SEG_CONTACT_CENTER_COMPENSATED = "seg_contact_center_compensated"


@dataclass(frozen=True)
class LocalizationV7Config:
    method: LocalizationV7Method = LocalizationV7Method.REAR_FACE_CENTER_COMPENSATED
    enable_temporal_smoothing: bool = True
    ema_alpha: float = 0.45
    max_track_gap_sec: float = 0.5
    contact_v_sigma_px: float = 1.5
    pitch_sigma_rad: float = 0.004
    height_sigma_m: float = 0.02
    length_prior_rel_sigma: float = 0.25
    max_x_m: float = 60.0
    min_x_m: float = 1.5
    max_abs_y_m: float = 20.0
    min_horizon_margin_px: float = 6.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", LocalizationV7Method(self.method))
        if not 0 < self.ema_alpha <= 1:
            raise ValueError("ema_alpha must be in (0, 1]")
        for name in ("contact_v_sigma_px", "pitch_sigma_rad", "height_sigma_m", "length_prior_rel_sigma",
                     "max_x_m", "min_x_m", "max_abs_y_m", "min_horizon_margin_px", "max_track_gap_sec"):
            if not isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.max_x_m <= self.min_x_m or self.max_abs_y_m == 0 or self.max_track_gap_sec == 0:
            raise ValueError("localization requires ordered spatial bounds and a positive track gap limit")

    def _in_range(self, x: float, y: float) -> bool:
        return self.min_x_m <= x <= self.max_x_m and abs(y) <= self.max_abs_y_m


@dataclass(frozen=True)
class LocalizedObjectV7(_JsonContract):
    canonical_class: str
    bbox: BoundingBoxXYXY
    method: LocalizationV7Method
    track_id: int | None = None
    source_frame_id: int | None = None
    source_timestamp: float | None = None
    observation_status: str = ObservationStatus.OBSERVED.value
    position_validity: str = "unresolved"
    position_x_forward_m: float | None = None
    position_y_lateral_m: float | None = None
    contact_uv: tuple[float, float] | None = None
    contact_x_m: float | None = None
    contact_y_m: float | None = None
    center_offset_applied_m: float = 0.0
    assumption: str | None = None
    sigma_x_prior_m: float = 0.0
    sigma_x_m: float | None = None
    sigma_y_m: float | None = None
    bound_x_95_m: float | None = field(init=False)
    bound_y_95_m: float | None = field(init=False)
    pitch_sensitivity_m_per_deg: float | None = None
    relative_depth_non_metric_cue: float | None = None
    depth_is_metric: bool = field(default=False, init=False)
    is_unresolved: bool = field(init=False)
    temporal_smoothing_applied: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "is_unresolved", self.position_x_forward_m is None or self.position_y_lateral_m is None)
        object.__setattr__(self, "bound_x_95_m", None if self.sigma_x_m is None else 1.96 * self.sigma_x_m)
        object.__setattr__(self, "bound_y_95_m", None if self.sigma_y_m is None else 1.96 * self.sigma_y_m)

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        return self.bbox.as_tuple()

    @property
    def object_id(self) -> str:
        if self.track_id is not None:
            return f"track:{self.track_id}"
        pixels = ",".join(map(str, self.bbox_xyxy))
        return f"det:{self.source_frame_id}:{self.canonical_class}:{pixels}"

    @property
    def estimated_footprint_lwh_m(self) -> tuple[float, float, float] | None:
        return CLASS_FOOTPRINT_TEMPLATES_M.get(self.canonical_class)


def _seg_contact(
    bbox: BoundingBoxXYXY, seg_mask: np.ndarray, image_hw: tuple[int, int], ego_mask: np.ndarray | None,
) -> tuple[float, float] | None:
    height, width = image_hw
    if seg_mask.shape != image_hw or seg_mask.dtype.kind not in "iu":
        raise ValueError("seg_mask must be an integer class mask shaped like the image")
    clipped = bbox.clip(height, width)
    if clipped is None:
        return None
    left, right = floor(clipped.x1), ceil(clipped.x2)
    top = floor(clipped.y1)
    bottom = min(ceil(clipped.y2), height - 1)
    movable = seg_mask[top:bottom, left:right] == 3
    below = seg_mask[top + 1:bottom + 1, left:right]
    supported = movable & ((below == 0) | (below == 1))
    if ego_mask is not None:
        supported &= ~(ego_mask[top:bottom, left:right] | ego_mask[top + 1:bottom + 1, left:right])
    rows, cols = np.nonzero(supported)
    if not rows.size:
        return None
    column = min(cols[rows == rows[-1]], key=lambda col: abs(col + left - clipped.center[0]))
    return float(column + left), float(rows[-1] + top)


def _ground_ray_direction(contact_xy: np.ndarray, profile: CameraProfile) -> np.ndarray:
    ray = contact_xy - profile.extrinsics_vehicle_from_cam.translation[:2]
    length = hypot(*ray)
    return ray / length if length > 1e-9 else np.zeros(2)


def _pitch_sensitivity(uv: tuple[float, float], profile: CameraProfile, offset: float) -> float | None:
    mount = profile.extrinsics_vehicle_from_cam
    roll, pitch, yaw = euler_zyx_from_rotation(mount.rotation @ R_CAMERA_FROM_VEHICLE_NOMINAL)
    perturbed_x = []
    for delta in (-radians(0.5), radians(0.5)):
        to_camera, to_vehicle = camera_extrinsics_from_mount(mount.translation, roll, pitch + delta, yaw)
        perturbed = replace(profile, extrinsics_cam_from_vehicle=to_camera, extrinsics_vehicle_from_cam=to_vehicle)
        contact = project_pixel_to_ground(*uv, perturbed, min_horizon_margin_px=0, max_x_m=1e6, max_abs_y_m=1e6)
        if not contact.valid:
            return None
        xy = np.array([contact.x_forward_m, contact.y_lateral_m])
        perturbed_x.append(xy[0] + offset * _ground_ray_direction(xy, perturbed)[0])
    return float(abs(perturbed_x[1] - perturbed_x[0]))


class SpatialLocalizerV7:
    """Project camera observations onto the calibrated ground plane."""

    def __init__(self, config: LocalizationV7Config = LocalizationV7Config()) -> None:
        self.config = config
        self._contact_estimator = SpatialLocalizer()
        self._temporal = TemporalObjectLocalizerV7(config)
        self._uncertainty = UncertaintyConfig(
            pixel_sigma_v=config.contact_v_sigma_px, pitch_sigma_rad=config.pitch_sigma_rad,
            camera_height_sigma_m=config.height_sigma_m, min_horizon_margin_px=config.min_horizon_margin_px,
            roll_sigma_rad=0.0, ground_slope_sigma_rad=0.0,
        )

    def localize_object(
        self, item: Detection | TrackState, camera_profile: CameraProfile, image_hw: tuple[int, int], *,
        seg_mask: np.ndarray | None = None, ego_mask: np.ndarray | None = None,
        relative_depth: ObjectRelativeDepth | float | None = None, contact_occluded: bool = False,
        frame_id: int | None = None, timestamp: float | None = None,
    ) -> LocalizedObjectV7:
        cfg = self.config
        track = item if isinstance(item, TrackState) else None
        if relative_depth is None and track is not None:
            relative_depth = track.relative_depth
        if isinstance(relative_depth, ObjectRelativeDepth):
            relative_depth = relative_depth.relative_depth if relative_depth.validity_status == ValidityStatus.VALID else None
        cue = float(relative_depth) if relative_depth is not None and isfinite(relative_depth) else None
        result = LocalizedObjectV7(
            item.canonical_class, item.bbox, cfg.method, track_id=track.track_id if track is not None else None,
            source_frame_id=track.last_seen_frame_id if track is not None else item.frame_id,
            source_timestamp=track.last_seen_timestamp if track is not None else item.timestamp,
            observation_status=ObservationStatus(track.observation_status).value if track is not None
            else ObservationStatus.OBSERVED.value,
            relative_depth_non_metric_cue=cue,
        )
        if (track is not None and (track.observation_status != ObservationStatus.OBSERVED or track.time_since_update > 0)
                or (frame_id is not None and frame_id != result.source_frame_id)
                or (timestamp is not None and timestamp != result.source_timestamp)):
            return replace(result, position_validity="predicted_or_stale_observation")
        if item.canonical_class in {"traffic_light", "stop_sign"}:
            return replace(result, position_validity="elevated_image_plane_only_class")
        if contact_occluded:
            return replace(result, position_validity="occluded_ground_contact")
        if not camera_profile.is_metric_valid:
            return replace(result, position_validity="non_metric_camera_calibration")

        baseline = cfg.method == LocalizationV7Method.BASELINE_ROBUST_LOWER
        uv, _, occluded = self._contact_estimator.estimate_contact_point(
            item.bbox, image_hw,
            ContactPointMethod.ROBUST_LOWER_REGION if baseline else ContactPointMethod.BBOX_BOTTOM_CENTER,
            ego_mask=ego_mask,
        )
        if occluded or uv is None:
            return replace(result, position_validity="occluded_ground_contact")
        if cfg.method == LocalizationV7Method.SEG_CONTACT_CENTER_COMPENSATED:
            supported = None if seg_mask is None else _seg_contact(item.bbox, seg_mask, image_hw, ego_mask)
            if supported is None:
                result = replace(result, method=LocalizationV7Method.REAR_FACE_CENTER_COMPENSATED)
            else:
                uv = supported
        result = replace(result, contact_uv=uv)
        height, width = image_hw
        profile = camera_profile
        if profile.native_resolution_wh != (width, height):
            profile = profile.for_image_resolution(width, height)
        projected = project_pixel_to_ground(
            *uv, profile, min_horizon_margin_px=cfg.min_horizon_margin_px,
            min_x_m=cfg.min_x_m, max_x_m=cfg.max_x_m, max_abs_y_m=cfg.max_abs_y_m,
        )
        if not projected.valid:
            return replace(result, position_validity=projected.reason)

        contact = np.array([projected.x_forward_m, projected.y_lateral_m])
        result = replace(result, contact_x_m=float(contact[0]), contact_y_m=float(contact[1]))
        compensated = result.method in {
            LocalizationV7Method.REAR_FACE_CENTER_COMPENSATED, LocalizationV7Method.SEG_CONTACT_CENTER_COMPENSATED,
        }
        template = CLASS_FOOTPRINT_TEMPLATES_M.get(item.canonical_class) if compensated else None
        offset = template[0] / 2 if template is not None else 0.0
        direction = _ground_ray_direction(contact, profile)
        if template is not None and not direction.any():
            return replace(result, position_validity="undefined_ground_ray_offset")
        x, y = map(float, contact + offset * direction)
        if not cfg._in_range(x, y):
            return replace(result, position_validity="center_outside_valid_range")

        confidence = track.detection_confidence if track is not None else item.confidence
        uncertainty = propagate_ground_projection_uncertainty(*uv, profile, self._uncertainty, detection_confidence=confidence)
        if uncertainty.sigma_x_m is None or uncertainty.sigma_y_m is None:
            return replace(result, position_validity="uncertainty_unresolved")
        sigma_x_prior, sigma_y_prior = offset * cfg.length_prior_rel_sigma * np.abs(direction)
        return replace(
            result, position_validity="metric_estimated", position_x_forward_m=x, position_y_lateral_m=y,
            center_offset_applied_m=offset, assumption="class_prior_half_length_along_ray" if template else None,
            sigma_x_prior_m=float(sigma_x_prior), sigma_x_m=hypot(uncertainty.sigma_x_m, sigma_x_prior),
            sigma_y_m=hypot(uncertainty.sigma_y_m, sigma_y_prior),
            pitch_sensitivity_m_per_deg=_pitch_sensitivity(uv, profile, offset),
        )

    localize = localize_object

    def localize_batch(
        self, items: Sequence[Detection | TrackState], camera_profile: CameraProfile, image_hw: tuple[int, int], *,
        stream_id: str, timestamp: float, ego_motion: EgoMotionDelta | None = None,
        seg_mask: np.ndarray | None = None, ego_mask: np.ndarray | None = None,
    ) -> list[LocalizedObjectV7]:
        """Localize one complete frame and apply the optional causal track smoother."""
        if any(isinstance(item, TrackState) and item.stream_id != stream_id for item in items):
            raise ValueError("tracks must belong to the requested stream")
        predictions = [self.localize_object(
            item, camera_profile, image_hw, seg_mask=seg_mask, ego_mask=ego_mask, timestamp=timestamp,
        ) for item in items]
        return self._temporal.update(predictions, stream_id=stream_id, timestamp=timestamp, ego_motion=ego_motion)


@dataclass(frozen=True)
class _TrackPosition:
    xy: tuple[float, float]
    sigma_xy: tuple[float, float]
    timestamp: float
    canonical_class: str


class TemporalObjectLocalizerV7:
    """Causal EMA of resolved track measurements in the current vehicle frame."""

    def __init__(self, config: LocalizationV7Config = LocalizationV7Config()) -> None:
        self.config = config
        self.reset()

    def reset(self, stream_id: str | None = None) -> None:
        self._stream_id = stream_id
        self._timestamp: float | None = None
        self._tracks: dict[int, _TrackPosition] = {}

    def smooth(
        self, predictions: Sequence[LocalizedObjectV7], *, timestamp: float, ego_motion: EgoMotionDelta | None = None,
    ) -> list[LocalizedObjectV7]:
        """Smooth a frame in the stream selected by reset()."""
        return self.update(predictions, stream_id=self._stream_id or "default", timestamp=timestamp, ego_motion=ego_motion)

    def update(
        self, predictions: Sequence[LocalizedObjectV7], *, stream_id: str, timestamp: float,
        ego_motion: EgoMotionDelta | None = None,
    ) -> list[LocalizedObjectV7]:
        """Consume one frame, with optional observed odometry from the previous update."""
        if not stream_id or not isfinite(timestamp) or timestamp < 0:
            raise ValueError("a stream_id and a finite nonnegative timestamp are required")
        if not self.config.enable_temporal_smoothing:
            return list(predictions)
        ids = [item.track_id for item in predictions if item.track_id is not None]
        if len(ids) != len(set(ids)):
            raise ValueError("track IDs must be unique within a frame")
        dt = None if self._timestamp is None else timestamp - self._timestamp
        if (stream_id != self._stream_id or dt is None or not 0 < dt <= self.config.max_track_gap_sec
                or ego_motion is None or not ego_motion.can_warp_bev
                or ego_motion.source == EgoMotionSource.SYNTHETIC_GROUND_TRUTH
                or (ego_motion.dt_sec is not None and not abs(ego_motion.dt_sec - dt) <= 1e-3)):
            self.reset(stream_id)
        self._timestamp = timestamp

        self._tracks = {key: state for key, state in self._tracks.items()
                        if timestamp - state.timestamp <= self.config.max_track_gap_sec}
        if self._tracks:
            states = list(self._tracks.values())
            warped = warp_bev_points_2d(np.asarray([state.xy for state in states]), ego_motion)
            rotation = ego_motion.T_curr_from_prev_vehicle.rotation[:2, :2]
            sigmas = np.asarray([state.sigma_xy for state in states]) @ np.abs(rotation).T
            for key, xy, sigma in zip(self._tracks, warped, sigmas, strict=True):
                self._tracks[key] = replace(self._tracks[key], xy=tuple(xy), sigma_xy=tuple(sigma))

        output = []
        alpha = self.config.ema_alpha
        for item in predictions:
            if item.track_id is None or item.is_unresolved or item.sigma_x_m is None or item.sigma_y_m is None:
                output.append(item)
                continue
            xy = (item.position_x_forward_m, item.position_y_lateral_m)
            sigma = (item.sigma_x_m, item.sigma_y_m)
            prior = self._tracks.get(item.track_id)
            if prior is not None and prior.canonical_class == item.canonical_class:
                blended = tuple(alpha * new + (1 - alpha) * old for new, old in zip(xy, prior.xy, strict=True))
                if self.config._in_range(*blended):
                    xy = blended
                    # Shared camera geometry biases are correlated across observations.
                    sigma = tuple(max(new, old) for new, old in zip(sigma, prior.sigma_xy, strict=True))
                    item = replace(item, position_x_forward_m=xy[0], position_y_lateral_m=xy[1],
                                   sigma_x_m=sigma[0], sigma_y_m=sigma[1], temporal_smoothing_applied=True)
            self._tracks[item.track_id] = _TrackPosition(xy, sigma, timestamp, item.canonical_class)
            output.append(item)
        return output


class _GroundTruthObject(Protocol):
    @property
    def canonical_class(self) -> str: ...

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]: ...

    @property
    def ground_x_ego_m(self) -> float: ...

    @property
    def ground_y_ego_m(self) -> float: ...


def _error_summary(errors: np.ndarray) -> dict[str, float | None]:
    dx, dy = errors.T
    distance = np.hypot(dx, dy)
    return {
        "mean_euclidean_error_m": float(distance.mean()) if len(distance) else None,
        "median_euclidean_error_m": float(np.median(distance)) if len(distance) else None,
        "p90_euclidean_error_m": float(np.percentile(distance, 90)) if len(distance) else None,
        "mean_abs_longitudinal_error_m": float(np.abs(dx).mean()) if len(dx) else None,
        "signed_longitudinal_bias_m": float(dx.mean()) if len(dx) else None,
        "mean_abs_lateral_error_m": float(np.abs(dy).mean()) if len(dy) else None,
        "signed_lateral_bias_m": float(dy.mean()) if len(dy) else None,
    }


def evaluate_localization_errors(
    predictions: Sequence[LocalizedObjectV7], gt_objects: Sequence[_GroundTruthObject], *, iou_threshold: float = 0.30,
) -> dict[str, Any]:
    """Offline per-frame evaluation with class-aware, one-to-one descending-IoU matching.

    Calibration rates are empirical joint XY coverage among resolved matches with bounds.
    """
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    candidates = []
    for gt_index, gt in enumerate(gt_objects):
        if not (isfinite(gt.ground_x_ego_m) and isfinite(gt.ground_y_ego_m)):
            raise ValueError("ground truth XY must be finite")
        box = BoundingBoxXYXY(*gt.bbox_xyxy)
        for pred_index, pred in enumerate(predictions):
            if pred.canonical_class == gt.canonical_class:
                iou = pred.bbox.iou(box)
                if iou >= iou_threshold:
                    candidates.append((-iou, gt_index, pred_index))

    seen_gt, seen_preds = set(), set()
    errors, resolved_ranges, matched_ranges, calibration = [], [], [], []
    for _, gt_index, pred_index in sorted(candidates):
        if gt_index in seen_gt or pred_index in seen_preds:
            continue
        seen_gt.add(gt_index)
        seen_preds.add(pred_index)
        gt, pred = gt_objects[gt_index], predictions[pred_index]
        distance = hypot(gt.ground_x_ego_m, gt.ground_y_ego_m)
        matched_ranges.append(distance)
        if pred.is_unresolved:
            continue
        dx = pred.position_x_forward_m - gt.ground_x_ego_m
        dy = pred.position_y_lateral_m - gt.ground_y_ego_m
        errors.append((dx, dy))
        resolved_ranges.append(distance)
        if pred.sigma_x_m is not None and pred.sigma_y_m is not None:
            calibration.append((
                abs(dx) <= pred.sigma_x_m and abs(dy) <= pred.sigma_y_m,
                abs(dx) <= pred.bound_x_95_m and abs(dy) <= pred.bound_y_95_m,
            ))

    error_xy = np.asarray(errors, dtype=np.float64).reshape(-1, 2)
    matched, resolved = len(matched_ranges), len(error_xy)
    range_edges = [15.0, 30.0, np.nextafter(50.0, np.inf)]
    matched_bins = np.digitize(matched_ranges, range_edges)
    resolved_bins = np.digitize(resolved_ranges, range_edges)
    bins = {}
    for index, label in enumerate(("0-15m", "15-30m", "30-50m", ">50m")):
        subset = error_xy[resolved_bins == index]
        count = int((matched_bins == index).sum())
        bins[label] = {
            "total_matched_gt": count, "resolved_count": len(subset), "unresolved_count": count - len(subset),
            "coverage_ratio": len(subset) / count if count else 0.0, **_error_summary(subset),
        }
    return {
        "total_matched_gt": matched, "resolved_count": resolved, "unresolved_count": matched - resolved,
        "coverage_ratio": resolved / matched if matched else 0.0, **_error_summary(error_xy),
        "calibration_within_1sigma_rate": float(np.mean(np.asarray(calibration)[:, 0])) if calibration else None,
        "calibration_within_95pct_rate": float(np.mean(np.asarray(calibration)[:, 1])) if calibration else None,
        "distance_binned_errors": bins,
    }
