"""CPU-only perception experiments with auditable raw and filtered outputs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from math import exp, isfinite, log, log1p
from numbers import Integral
from typing import Any

import cv2
import numpy as np

from src.contracts.perception import BoundingBoxXYXY, Detection
from src.geometry import CameraProfile, GroundPlane, horizon_row_for_column


_VEHICLES = {"car", "truck", "bus"}
_GROUND_SUPPORTED = _VEHICLES | {"person", "bicycle", "motorcycle", "cyclist", "motorcyclist"}


@dataclass(frozen=True)
class PerceptionRobustnessConfig:
    enable_ego_hood_recovery: bool = True
    enable_dusk_photometric_norm: bool = True
    dusk_luma_threshold: float = 78.0
    dusk_gamma: float = 0.68
    dusk_clahe_clip_limit: float = 2.4
    enable_horizon_sky_filter: bool = True
    horizon_margin_px: float = 4.0
    enable_cross_class_vehicle_nms: bool = True
    vehicle_nms_iou: float = 0.60
    enable_temporal_confirmation: bool = True
    confirm_min_hits: int = 2
    confirm_iou_threshold: float = 0.25
    confirm_max_gap_frames: int = 2
    immediate_pass_confidence: float = 0.58
    close_range_bypass_v_frac: float = 0.72
    protected_immediate_classes: tuple[str, ...] = (
        "person", "bicycle", "motorcycle", "cyclist", "motorcyclist", "traffic_light", "stop_sign",
    )
    enable_confidence_calibration: bool = True
    calibration_temperature: float = 1.15

    def __post_init__(self) -> None:
        for name in ("dusk_gamma", "dusk_clahe_clip_limit", "calibration_temperature"):
            if not isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("vehicle_nms_iou", "confirm_iou_threshold"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        for name in ("immediate_pass_confidence", "close_range_bypass_v_frac"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("confirm_min_hits", "confirm_max_gap_frames"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= self.dusk_luma_threshold <= 255:
            raise ValueError("dusk_luma_threshold must be in [0, 255]")
        if not isfinite(self.horizon_margin_px) or self.horizon_margin_px < 0:
            raise ValueError("horizon_margin_px must be finite and nonnegative")


def preprocess_rgb_for_robust_detection(
    image_rgb: np.ndarray, cfg: PerceptionRobustnessConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Gate the dusk branch on lower-half RGB luminance and log image contrast."""
    if (image_rgb.ndim != 3 or image_rgb.shape[2] != 3
            or not min(image_rgb.shape[:2]) or image_rgb.dtype != np.uint8):
        raise ValueError("image_rgb must be a nonempty H x W x 3 uint8 RGB image")
    lower = slice(image_rgb.shape[0] // 2, None)
    luma = cv2.cvtColor(image_rgb[lower], cv2.COLOR_RGB2GRAY)
    before = float(luma.mean())
    applied = cfg.enable_dusk_photometric_norm and before < cfg.dusk_luma_threshold
    output = image_rgb
    if applied:
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        lightness = cv2.createCLAHE(clipLimit=cfg.dusk_clahe_clip_limit, tileGridSize=(8, 8)).apply(lab[..., 0])
        gamma_lut = np.rint(255 * (np.arange(256) / 255) ** cfg.dusk_gamma).astype(np.uint8)
        lab[..., 0] = cv2.LUT(lightness, gamma_lut)
        output = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return output, {
        "applied": applied,
        "mean_luma_before": before,
        "mean_luma_after": float(cv2.cvtColor(output[lower], cv2.COLOR_RGB2GRAY).mean()) if applied else before,
        "lower_luma_std": float(luma.std()),
        "lower_highlight_fraction": float((luma >= 245).mean()),
        "reason": ("low_light_dusk_enhancement" if applied else
                   "sufficient_lower_half_luminance" if cfg.enable_dusk_photometric_norm else "disabled"),
    }


def recover_hallucinated_my_car_segmentation(
    raw_mask: np.ndarray, top2: tuple[np.ndarray, np.ndarray] | None,
    camera_profile: CameraProfile, cfg: PerceptionRobustnessConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Use ranked class IDs from the backend's (IDs, probabilities) output."""
    if raw_mask.ndim != 2 or not raw_mask.size or raw_mask.dtype.kind not in "iu":
        raise ValueError("raw_mask must be a nonempty 2D integer class mask")
    corrected = raw_mask.copy()
    hood = raw_mask == 4
    replacements = np.empty(0, dtype=raw_mask.dtype)
    if cfg.enable_ego_hood_recovery and not camera_profile.has_visible_ego_hood and hood.any():
        if top2 is None:
            replacements = np.full(int(hood.sum()), 2, dtype=raw_mask.dtype)
        else:
            ids, probabilities = top2
            if (ids.ndim != 3 or ids.shape[0] != 2 or not ids.size or ids.dtype.kind not in "iu"
                    or probabilities.shape != ids.shape):
                raise ValueError("top2 must contain (2, H, W) integer IDs and matching probabilities")
            second = np.where((ids[1] >= 0) & (ids[1] < 4), ids[1], 2).astype(np.uint8)
            if second.shape != raw_mask.shape:
                second = cv2.resize(second, raw_mask.shape[::-1], interpolation=cv2.INTER_NEAREST)
            replacements = second[hood]
        corrected[hood] = replacements
    return corrected, {
        "raw_my_car_ratio": float(hood.mean()),
        "corrected_my_car_ratio": float((corrected == 4).mean()),
        "recovered_to_road_ratio": int((replacements == 0).sum()) / raw_mask.size,
        "recovered_to_lane_ratio": int((replacements == 1).sum()) / raw_mask.size,
        "recovered_to_undrivable_ratio": int((replacements == 2).sum()) / raw_mask.size,
        "recovered_to_movable_ratio": int((replacements == 3).sum()) / raw_mask.size,
    }


@dataclass
class RobustDetection(Detection):
    calibrated_confidence: float | None = None


@dataclass(frozen=True)
class DetectionSuppressionRecord:
    raw_index: int
    reason_code: str
    bbox: BoundingBoxXYXY
    canonical_class: str
    confidence: float
    calibrated_confidence: float | None


@dataclass(frozen=True)
class RobustDetectionOutput:
    raw_detections: tuple[Detection, ...]
    kept_detections: tuple[RobustDetection, ...]
    suppressed_records: tuple[DetectionSuppressionRecord, ...]
    summary_counts: dict[str, int]
    horizon_row_px: float | None

    def summary(self) -> dict[str, Any]:
        return {
            **self.summary_counts,
            "horizon_row_px": self.horizon_row_px,
            "suppressed_records": [asdict(record) for record in self.suppressed_records],
        }


@dataclass(frozen=True)
class _Confirmation:
    bbox: BoundingBoxXYXY
    canonical_class: str
    frame_id: int
    hits: int


def _forward_horizon(profile: CameraProfile) -> float | None:
    # shortcut: skip lens-distorted views until their full curved horizon can be bounded.
    if not profile.is_projectable or profile.intrinsics.has_distortion:
        return None
    _, camera_y, camera_z = profile.extrinsics_cam_from_vehicle.rotation[:, 0]
    if camera_z <= 1e-8:
        return None
    return float(profile.intrinsics.cy + profile.intrinsics.fy * camera_y / camera_z)


def _above_horizon(box: BoundingBoxXYXY, profile: CameraProfile, horizon: float, margin: float) -> bool:
    if box.y2 >= horizon - margin:
        return False
    try:
        normal = profile.ground_plane_vehicle_normal
        plane = GroundPlane.from_vehicle_plane(
            (0.0, 0.0, 1.0) if normal is None else normal, profile.ground_plane_vehicle_d or 0.0,
        )
    except ValueError:
        return False
    rows = [horizon_row_for_column(u, profile.intrinsics, profile.extrinsics_cam_from_vehicle, plane)
            for u in (box.x1, box.x2)]
    return all(row is not None and box.y2 < min(horizon, row) - margin for row in rows)


def _calibrated_confidence(confidence: float, cfg: PerceptionRobustnessConfig) -> float | None:
    if not 0 <= confidence <= 1:
        raise ValueError("raw detection confidence must be in [0, 1]")
    if not cfg.enable_confidence_calibration:
        return None
    if confidence in (0, 1):
        return float(confidence)
    logit = (log(confidence) - log1p(-confidence)) / cfg.calibration_temperature
    exp_abs = exp(-abs(logit))
    return 1 / (1 + exp_abs) if logit >= 0 else exp_abs / (1 + exp_abs)


class RobustDetectionFilterV7:
    """Keep a bounded window for one stream, keyed by explicit reset(stream_id)."""

    def __init__(self, config: PerceptionRobustnessConfig = PerceptionRobustnessConfig()) -> None:
        self.config = config
        self.reset(None)

    def reset(self, stream_id: str | None) -> None:
        self.stream_id = stream_id
        self._frame_id: int | None = None
        self._timestamp: float | None = None
        self._camera_id: str | None = None
        self._image_hw: tuple[int, int] | None = None
        self._confirmation: list[_Confirmation] = []

    def filter_detections(
        self, raw_detections: Sequence[Detection], camera_profile: CameraProfile,
        image_hw: tuple[int, int], *, frame_id: int, timestamp: float, seg_mask: np.ndarray | None = None,
    ) -> RobustDetectionOutput:
        """Run horizon, cross-class NMS and confirmation using raw confidence and boxes."""
        height, width = image_hw
        if (any(isinstance(size, bool) or not isinstance(size, Integral) or size <= 0 for size in image_hw)
                or isinstance(frame_id, bool) or not isinstance(frame_id, Integral) or frame_id < 0
                or not isfinite(timestamp) or timestamp < 0):
            raise ValueError("positive image dimensions and nonnegative frame_id/timestamp are required")
        if seg_mask is not None and seg_mask.shape != image_hw:
            raise ValueError("seg_mask must match image_hw")
        cfg = self.config
        raw = tuple(raw_detections)
        calibrated = [_calibrated_confidence(det.confidence, cfg) for det in raw]
        if self._frame_id is not None and (
            frame_id <= self._frame_id or timestamp <= self._timestamp
            or camera_profile.camera_id != self._camera_id or image_hw != self._image_hw
        ):
            self.reset(self.stream_id)
        profile = camera_profile
        if profile.native_resolution_wh != (width, height):
            profile = profile.for_image_resolution(width, height)
        horizon = _forward_horizon(profile) if cfg.enable_horizon_sky_filter else None
        reasons: dict[int, str] = {}
        eligible = []
        for index, det in enumerate(raw):
            if (horizon is not None and det.canonical_class in _GROUND_SUPPORTED
                    and _above_horizon(det.bbox, profile, horizon, cfg.horizon_margin_px)):
                reasons[index] = "above_calibrated_horizon_sky_fp"
            else:
                eligible.append(index)

        accepted_vehicles: list[Detection] = []
        if cfg.enable_cross_class_vehicle_nms:
            for index in sorted(eligible, key=lambda index: -raw[index].confidence):
                det = raw[index]
                if det.canonical_class not in _VEHICLES:
                    continue
                if any(det.canonical_class != kept.canonical_class and det.bbox.iou(kept.bbox) >= cfg.vehicle_nms_iou
                       for kept in accepted_vehicles):
                    reasons[index] = "cross_class_vehicle_nms_duplicate"
                else:
                    accepted_vehicles.append(det)

        if cfg.enable_temporal_confirmation:
            previous = [track for track in self._confirmation if frame_id - track.frame_id <= cfg.confirm_max_gap_frames]
            current = []
            for index in sorted(eligible, key=lambda index: -raw[index].confidence):
                if index in reasons:
                    continue
                det = raw[index]
                overlap, match = max((
                    (det.bbox.iou(track.bbox), pos) for pos, track in enumerate(previous)
                    if track.canonical_class == det.canonical_class
                ), default=(0.0, -1))
                hits = min(cfg.confirm_min_hits, previous.pop(match).hits + 1) if overlap >= cfg.confirm_iou_threshold else 1
                current.append(_Confirmation(det.bbox, det.canonical_class, frame_id, hits))
                if (hits < cfg.confirm_min_hits and det.confidence < cfg.immediate_pass_confidence
                        and det.bbox.y2 < height * cfg.close_range_bypass_v_frac
                        and det.canonical_class not in cfg.protected_immediate_classes):
                    reasons[index] = "unconfirmed_single_frame_low_conf"
            self._confirmation = current + previous

        self._frame_id, self._timestamp = frame_id, timestamp
        self._camera_id, self._image_hw = camera_profile.camera_id, image_hw
        kept = tuple(RobustDetection(
            **{field.name: getattr(det, field.name) for field in fields(Detection)}, calibrated_confidence=calibrated[index],
        ) for index, det in enumerate(raw) if index not in reasons)
        suppressed = tuple(DetectionSuppressionRecord(
            index, reasons[index], det.bbox, det.canonical_class, det.confidence, calibrated[index],
        ) for index, det in enumerate(raw) if index in reasons)
        counts = {"raw": len(raw), "kept": len(kept), "suppressed": len(suppressed), **Counter(reasons.values())}
        return RobustDetectionOutput(raw, kept, suppressed, counts, horizon)
