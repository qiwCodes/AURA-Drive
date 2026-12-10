"""Causal lane stabilization for offline perception and simulation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import linear_sum_assignment

from src.geometry import BEVGridSpec

from .ego_motion import EgoMotionDelta, warp_bev_points_2d
from .lane_geometry import (
    LaneBoundaryEstimate,
    LaneEvidenceStatus,
    LaneReconstructionResult,
    LaneTopologyStatus,
    _lane_side,
)


_NOMINAL_WARNING = "Temporal lane stabilization uses non-metric nominal BEV coordinates."


@dataclass(frozen=True)
class TemporalBEVConfig:
    base_ema_alpha: float = 0.42
    min_ema_alpha: float = 0.25
    max_ema_alpha: float = 0.78
    high_yaw_rate_rad_s: float = 0.15
    max_missing_frames: int = 5
    max_stale_seconds: float = 0.45
    lane_association_gate_m: float = 1.25
    kalman_process_noise: float = 0.04
    kalman_measurement_noise: float = 0.12
    filter_mode: str = "adaptive_kalman_ema"
    reproject_stabilized_bev_mask_half_width_m: float = 0.25
    allow_non_metric_stabilization: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.min_ema_alpha <= self.base_ema_alpha <= self.max_ema_alpha <= 1:
            raise ValueError("EMA gains must be ordered within [0, 1]")
        if (not isinstance(self.max_missing_frames, Integral) or isinstance(self.max_missing_frames, bool)
                or self.max_missing_frames < 0):
            raise ValueError("maximum missing frames must be a nonnegative integer")
        positive = (self.high_yaw_rate_rad_s, self.max_stale_seconds, self.lane_association_gate_m,
                    self.kalman_measurement_noise, self.reproject_stabilized_bev_mask_half_width_m)
        if any(not isfinite(value) or value <= 0 for value in positive):
            raise ValueError("temporal thresholds and measurement noise must be finite and positive")
        if not isfinite(self.kalman_process_noise) or self.kalman_process_noise < 0:
            raise ValueError("Kalman process noise must be finite and nonnegative")
        if self.filter_mode not in {"adaptive_kalman_ema", "confidence_ema", "kalman", "raw_passthrough"}:
            raise ValueError(f"unknown temporal filter mode {self.filter_mode!r}")


@dataclass
class TemporalStabilizationResult:
    """Lane estimates with separate observation and prediction counts.

    Topology comes from current-frame evidence. The effective alpha is the
    mean gain for matched observations, one when all observations are fresh
    initializations, and zero on frames without observations.
    """

    stabilized_lanes: list[LaneBoundaryEstimate]
    stabilized_bev_lane_mask: np.ndarray | None
    topology_status: LaneTopologyStatus
    motion_compensated: bool
    observed_lane_count: int
    predicted_lane_count: int
    expired_lane_count: int
    effective_alpha_used: float
    warnings: list[str]


@dataclass
class _LaneTrack:
    lane: LaneBoundaryEstimate
    observed_frame_id: int
    observed_timestamp: float
    variance_m2: float


def _copy_lane(lane: LaneBoundaryEstimate) -> LaneBoundaryEstimate:
    warnings = lane.warnings.copy()
    if not lane.is_metric and _NOMINAL_WARNING not in warnings:
        warnings.append(_NOMINAL_WARNING)
    return replace(
        lane,
        poly_coeffs_y_of_x=None if lane.poly_coeffs_y_of_x is None else lane.poly_coeffs_y_of_x.copy(),
        sampled_points_xy=lane.sampled_points_xy.copy(),
        observed_segment_points_xy=lane.observed_segment_points_xy.copy(),
        warnings=warnings,
    )


def _fresh_fits(result: LaneReconstructionResult, allow_non_metric: bool = False) -> list[LaneBoundaryEstimate]:
    if not result.is_metric and not allow_non_metric:
        return []
    observations = []
    for lane in result.boundaries:
        coefficients = lane.poly_coeffs_y_of_x
        if (lane.evidence_status == LaneEvidenceStatus.FITTED_BOUNDARY and lane.is_metric == result.is_metric
                and lane.age_frames == 0 and lane.staleness_sec == 0 and coefficients is not None
                and lane.poly_degree in (1, 2) and len(coefficients) == lane.poly_degree + 1
                and np.isfinite(coefficients).all() and isfinite(lane.x_min_m) and isfinite(lane.x_max_m)
                and lane.x_max_m > lane.x_min_m and 0 <= lane.confidence <= 1):
            observations.append(lane)
    return observations


def _fit_coefficients(xs: np.ndarray, ys: np.ndarray, degree: int) -> list[float] | None:
    if len(xs) <= degree or xs[-1] - xs[0] < 1e-3:
        return None
    fit, (_, rank, _, _) = np.polynomial.Polynomial.fit(xs, ys, degree, domain=[xs[0], xs[-1]], full=True)
    if rank <= degree:
        return None
    coefficients = fit.convert().coef
    return np.pad(coefficients, (0, degree + 1 - len(coefficients)))[::-1].tolist()


def _sample_x(lane: LaneBoundaryEstimate) -> np.ndarray:
    xs = np.asarray([point[0] for point in lane.sampled_points_xy], dtype=np.float64)
    if (len(xs) <= lane.poly_degree or xs[0] != lane.x_min_m or xs[-1] != lane.x_max_m
            or not (np.diff(xs) > 0).all()):
        return np.linspace(lane.x_min_m, lane.x_max_m, max(3, len(xs)))
    return xs


def _points_on_curve(xs: np.ndarray, coefficients: Sequence[float]) -> list[tuple[float, float]]:
    return list(zip(xs.tolist(), np.polyval(coefficients, xs).tolist(), strict=True))


def _warp_lane(
    lane: LaneBoundaryEstimate, motion: EgoMotionDelta, grid_spec: BEVGridSpec | None,
) -> LaneBoundaryEstimate | None:
    points = np.asarray(lane.sampled_points_xy, dtype=np.float64).reshape(-1, 2)
    if len(points) <= lane.poly_degree:
        points = np.asarray(_points_on_curve(_sample_x(lane), lane.poly_coeffs_y_of_x))
    xs, ys = warp_bev_points_2d(points, motion).T
    if not (np.diff(xs) > 1e-6).all():
        return None  # The warped curve has folded or reversed in longitudinal x.
    x_min, x_max = float(xs[0]), float(xs[-1])
    if grid_spec is not None:
        x_min, x_max = max(x_min, grid_spec.x_min_m), min(x_max, grid_spec.x_max_m)
    if x_max - x_min < 1e-3:
        return None
    coefficients = _fit_coefficients(xs, ys, lane.poly_degree)
    if coefficients is None:
        return None
    # Preserve the prior sampling density after clipping to the current grid.
    fraction = (x_max - x_min) / (xs[-1] - xs[0])
    samples = np.linspace(x_min, x_max, max(lane.poly_degree + 1, 1 + round((len(xs) - 1) * fraction)))
    points = _points_on_curve(samples, coefficients)
    return replace(
        lane, side=_lane_side(points[0][1]), poly_coeffs_y_of_x=coefficients, x_min_m=x_min, x_max_m=x_max,
        visible_range_m=x_max - x_min, sampled_points_xy=points,
    )


def _match_lanes(
    priors: list[_LaneTrack], observations: list[LaneBoundaryEstimate], gate_m: float,
) -> dict[int, tuple[int, float]]:
    if not priors or not observations:
        return {}
    # A finite rejection cost keeps the problem feasible even with empty rows or
    # columns, and prioritizes the number of gated matches before lateral cost.
    rejected = (min(len(priors), len(observations)) + 1) * gate_m
    costs = np.full((len(priors), len(observations)), rejected)
    for prior_id, track in enumerate(priors):
        prior = track.lane
        for observed_id, observation in enumerate(observations):
            lower = max(prior.x_min_m, observation.x_min_m)
            upper = min(prior.x_max_m, observation.x_max_m)
            if upper - lower < 1.0:
                continue
            xs = np.linspace(lower, upper, 9)
            distance = np.mean(np.abs(np.polyval(prior.poly_coeffs_y_of_x, xs)
                                      - np.polyval(observation.poly_coeffs_y_of_x, xs)))
            if distance <= gate_m:
                costs[prior_id, observed_id] = distance
    rows, cols = linear_sum_assignment(costs)
    return {int(col): (int(row), float(costs[row, col])) for row, col in zip(rows, cols, strict=True) if costs[row, col] <= gate_m}


def _rasterize_lanes(
    lanes: list[LaneBoundaryEstimate], grid: BEVGridSpec | None, half_width_m: float,
) -> np.ndarray | None:
    if grid is None:
        return None
    rows, cols = np.arange(grid.height_px), np.arange(grid.width_px)
    xs, ys = grid.bev_rc_to_vehicle_xy(rows, cols)
    mask = np.zeros((grid.height_px, grid.width_px), dtype=bool)
    for lane in lanes:
        visible = (xs >= lane.x_min_m - 1e-9) & (xs <= lane.x_max_m + 1e-9)
        center = np.polyval(lane.poly_coeffs_y_of_x, xs[visible])
        mask[visible] |= np.abs(ys - center[:, None]) <= half_width_m + 1e-9
    mask.setflags(write=False)
    return mask


class TemporalBEVStabilizer:
    """Track current and past lane evidence within one ordered stream.

    A supplied ego delta must map the previous update frame to this update's
    frame. A missing metric delta holds prior geometry stationary, increasing
    process uncertainty and reducing confidence. One instance owns one stream.
    """

    def __init__(self, config: TemporalBEVConfig | None = None) -> None:
        self.config = config if config is not None else TemporalBEVConfig()
        self.reset()

    def reset(self, stream_id: str | None = None) -> None:
        """Discard all tracking state and optionally set the stream ID."""
        self._stream_id = stream_id
        self._last_frame_id: int | None = None
        self._last_timestamp: float | None = None
        self._tracks: list[_LaneTrack] = []
        self._next_lane_id = 0

    def _filter(
        self, prior: _LaneTrack, observed: LaneBoundaryEstimate, distance_m: float,
        motion_compensated: bool, high_yaw: bool, ambiguous: bool,
    ) -> tuple[LaneBoundaryEstimate, float, float]:
        config = self.config
        measured_variance = config.kalman_measurement_noise / max(0.1, observed.confidence)
        kalman_gain = prior.variance_m2 / (prior.variance_m2 + measured_variance)
        prior_confidence = prior.lane.confidence * (1.0 if motion_compensated else 0.75)
        fresh_weight = config.base_ema_alpha * observed.confidence
        prior_weight = (1 - config.base_ema_alpha) * prior_confidence
        confidence_alpha = fresh_weight / (fresh_weight + prior_weight) if fresh_weight + prior_weight else config.base_ema_alpha
        if config.filter_mode == "kalman":
            alpha = kalman_gain
        elif config.filter_mode == "confidence_ema":
            alpha = float(np.clip(confidence_alpha, config.min_ema_alpha, config.max_ema_alpha))
        else:
            alpha = float(np.clip((kalman_gain + confidence_alpha) / 2, config.min_ema_alpha, config.max_ema_alpha))
            if (high_yaw or ambiguous or distance_m >= 0.45 * config.lane_association_gate_m
                    or observed.confidence - prior.lane.confidence >= 0.35):
                alpha = config.max_ema_alpha

        xs = _sample_x(observed)
        ys = np.polyval(observed.poly_coeffs_y_of_x, xs)
        overlap = (xs >= prior.lane.x_min_m) & (xs <= prior.lane.x_max_m)
        # Fresh observations control the curve outside the prior's support.
        ys[overlap] += (1 - alpha) * (np.polyval(prior.lane.poly_coeffs_y_of_x, xs[overlap]) - ys[overlap])
        coefficients = _fit_coefficients(xs, ys, observed.poly_degree)
        if coefficients is None:
            coefficients = observed.poly_coeffs_y_of_x.copy()
            alpha = 1.0
        retained_confidence = prior.lane.confidence if observed.is_metric else prior_confidence
        filtered = replace(
            _copy_lane(observed), lane_id=prior.lane.lane_id,
            poly_coeffs_y_of_x=coefficients, sampled_points_xy=_points_on_curve(xs, coefficients),
            confidence=alpha * observed.confidence + (1 - alpha) * retained_confidence,
        )
        posterior = (1 - alpha)**2 * prior.variance_m2 + alpha**2 * measured_variance
        return filtered, alpha, posterior

    def update(
        self, stream_id: str, frame_id: int, timestamp: float, lane_result: LaneReconstructionResult,
        ego_motion: EgoMotionDelta | None = None, grid_spec: BEVGridSpec | None = None,
    ) -> TemporalStabilizationResult:
        """Consume one frame and emit stabilized geometry without future input."""
        if (not isinstance(stream_id, str) or not isinstance(frame_id, Integral)
                or isinstance(frame_id, bool) or frame_id < 0 or not isfinite(timestamp)):
            raise ValueError("temporal update requires a stream ID, nonnegative integer frame ID, and finite timestamp")
        config = self.config
        warnings = lane_result.warnings.copy()
        if self._stream_id != stream_id:
            if self._last_timestamp is not None:
                warnings.append("Temporal lane history reset on stream change.")
            self.reset(stream_id)
        elif self._last_timestamp is not None and self._last_frame_id is not None:
            dt = timestamp - self._last_timestamp
            if dt <= 0 or frame_id <= self._last_frame_id or dt > 2 * config.max_stale_seconds:
                warnings.append("Temporal lane history reset on a frame or timestamp discontinuity.")
                self.reset(stream_id)
        frame_step = 1 if self._last_frame_id is None else frame_id - self._last_frame_id
        observations = _fresh_fits(lane_result, allow_non_metric=config.allow_non_metric_stabilization)
        if config.allow_non_metric_stabilization and not lane_result.is_metric:
            warnings.append(_NOMINAL_WARNING)
        if config.filter_mode == "raw_passthrough":
            self._last_timestamp, self._last_frame_id = timestamp, frame_id
            return TemporalStabilizationResult(
                [_copy_lane(lane) for lane in observations],
                _rasterize_lanes(observations, grid_spec, config.reproject_stabilized_bev_mask_half_width_m),
                lane_result.topology_status, False, len(observations), 0, 0, float(bool(observations)), warnings,
            )

        metric_motion = ego_motion if ego_motion is not None and ego_motion.can_warp_bev else None
        high_yaw = bool(ego_motion is not None and ego_motion.valid and ego_motion.yaw_rate_rad_s is not None
                        and abs(ego_motion.yaw_rate_rad_s) >= config.high_yaw_rate_rad_s)
        ambiguous = lane_result.topology_status == LaneTopologyStatus.AMBIGUOUS
        growth = config.kalman_process_noise * frame_step * (1.0 if metric_motion is not None else 2.5)
        priors = []
        expired = 0
        for track in self._tracks:
            if config.allow_non_metric_stabilization and track.lane.is_metric != lane_result.is_metric:
                expired += 1
                continue
            age_frames = frame_id - track.observed_frame_id
            staleness = timestamp - track.observed_timestamp
            if age_frames - 1 > config.max_missing_frames or staleness > config.max_stale_seconds + 1e-9:
                expired += 1
                continue
            lane = _warp_lane(track.lane, metric_motion, grid_spec) if metric_motion is not None else track.lane
            if lane is None:
                expired += 1
                continue
            priors.append(replace(track, lane=lane, variance_m2=track.variance_m2 + growth))
        motion_compensated = metric_motion is not None and bool(priors)
        if priors and not motion_compensated:
            warnings.append("Metric ego motion unavailable. Prior geometry is held with reduced confidence.")

        gate_m = config.lane_association_gate_m * (0.6 if ambiguous else 1.0)
        matches = _match_lanes(priors, observations, gate_m)
        tracks = []
        gains = []
        for index, observation in enumerate(observations):
            if index in matches:
                prior_index, distance = matches[index]
                lane, gain, variance = self._filter(priors[prior_index], observation, distance, motion_compensated, high_yaw, ambiguous)
                gains.append(gain)
            else:
                lane = replace(_copy_lane(observation), lane_id=f"lane_{self._next_lane_id}")
                self._next_lane_id += 1
                variance = config.kalman_measurement_noise / max(0.1, lane.confidence)
            tracks.append(_LaneTrack(lane, frame_id, timestamp, variance))

        matched_priors = {index for index, _ in matches.values()}
        for index, track in enumerate(priors):
            if index in matched_priors:
                continue
            age_frames = frame_id - track.observed_frame_id
            if ambiguous or age_frames > config.max_missing_frames:
                expired += 1
                continue
            decay = 0.85 if motion_compensated else 0.70
            predicted = replace(
                track.lane, evidence_status=LaneEvidenceStatus.TEMPORALLY_PREDICTED,
                observed_segment_points_xy=[], fit_residual_rmse_m=None, inlier_ratio=0.0, point_count=0,
                age_frames=age_frames, staleness_sec=timestamp - track.observed_timestamp,
                confidence=track.lane.confidence * decay**frame_step,
            )
            tracks.append(replace(track, lane=predicted))

        lanes = [_copy_lane(track.lane) for track in tracks]
        mask = _rasterize_lanes(lanes, grid_spec, config.reproject_stabilized_bev_mask_half_width_m)
        self._tracks = tracks
        self._last_timestamp, self._last_frame_id = timestamp, frame_id
        return TemporalStabilizationResult(
            stabilized_lanes=lanes, stabilized_bev_lane_mask=mask, topology_status=lane_result.topology_status,
            motion_compensated=motion_compensated, observed_lane_count=len(observations),
            predicted_lane_count=len(tracks) - len(observations), expired_lane_count=expired,
            effective_alpha_used=float(np.mean(gains)) if gains else float(bool(observations)), warnings=warnings,
        )


def non_causal_offline_smooth_lane_series(series: ArrayLike, window: int = 5) -> np.ndarray:
    """NON-CAUSAL OFFLINE REFERENCE ONLY, using past and future samples.

    Accept one aligned lane's lateral samples (N,) or fixed-degree coefficient
    rows (N, K). Average over a centered window clipped at the series ends.
    With an even window, the earlier side receives one extra sample.
    """
    if not isinstance(window, Integral) or isinstance(window, bool) or window < 1:
        raise ValueError("offline window must be a positive integer")
    values = np.asarray(series, dtype=np.float64)
    if values.ndim not in (1, 2) or not np.isfinite(values).all():
        raise ValueError("offline lane series must be a finite (N,) or (N, K) array")
    ids = np.arange(len(values))
    left = np.maximum(0, ids - window // 2)
    right = np.minimum(len(values), ids + (window - 1) // 2 + 1)
    cumulative = np.concatenate((np.zeros((1, *values.shape[1:])), np.cumsum(values, axis=0)))
    count = (right - left).reshape((-1,) + (1,) * (values.ndim - 1))
    return (cumulative[right] - cumulative[left]) / count
