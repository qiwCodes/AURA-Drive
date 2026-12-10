"""Interpretable motion hypotheses & metric velocity estimation for simulated objects (Workstream D).

Enforces strict epistemic separation:
- Never converts image-plane velocity (px/s) or relative inverse depth into metric speed (m/s).
- Missing velocity remains VelocityProvenance.UNKNOWN and expands a conservative uncertainty envelope.
- Predicted/coasted tracks remain distinct from fresh observations via extra uncertainty margin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from src.contracts.perception import _JsonContract
from src.contracts.planning import SimObstacleObservation, VelocityProvenance


class MotionHypothesisType(str, Enum):
    STATIC = "static"
    CONSTANT_VELOCITY = "constant_velocity"
    BOUNDED_ALTERNATIVE = "bounded_alternative"


@dataclass(frozen=True)
class MotionPredictionConfig:
    horizon_sec: float = 4.0
    dt_sec: float = 0.20
    default_hypothesis: MotionHypothesisType = MotionHypothesisType.BOUNDED_ALTERNATIVE
    unknown_velocity_max_speed_mps: float = 2.5
    bounded_longitudinal_accel_mps2: float = 2.0
    bounded_lateral_speed_mps: float = 0.6
    predicted_track_extra_margin_m: float = 0.35
    max_prediction_uncertainty_m: float = 4.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "default_hypothesis", MotionHypothesisType(self.default_hypothesis))
        if self.horizon_sec <= 0.0 or self.dt_sec <= 0.0 or self.dt_sec > self.horizon_sec:
            raise ValueError("Invalid prediction horizon_sec / dt_sec")


@dataclass(frozen=True)
class PredictedPose(_JsonContract):
    t_sec: float
    x_m: float
    y_m: float
    yaw_rad: float
    radius_x_m: float
    radius_y_m: float


@dataclass(frozen=True)
class PredictedObjectTrajectory(_JsonContract):
    object_id: str
    canonical_class: str
    hypothesis_type: MotionHypothesisType
    velocity_provenance: VelocityProvenance
    observation_status: str
    vx_used_mps: float | None
    vy_used_mps: float | None
    length_m: float
    width_m: float
    poses: tuple[PredictedPose, ...]
    is_calibrated_probability_interval: bool = False
    assumptions: dict[str, Any] = field(default_factory=dict)


def _bounded_growth_rates(assumptions: Mapping[str, Any]) -> tuple[float, float, float]:
    """Return the modeled longitudinal speed, longitudinal acceleration and lateral speed bounds."""
    if assumptions["is_barrier"]:
        return 0.0, 0.0, 0.0
    vru_factor = assumptions["vru_factor"]
    if not assumptions["has_valid_metric_velocity"]:
        speed = assumptions["unknown_velocity_bound_mps"]
        return speed, 0.0, (0.65 if vru_factor > 1.0 else 0.35) * speed * vru_factor
    if assumptions["is_known_stationary_vehicle"]:
        return 0.06, 0.0, 0.04
    lateral_scale = vru_factor if vru_factor > 1.0 else 0.30
    return 0.0, assumptions["longitudinal_accel_bound_mps2"], assumptions["lateral_speed_bound_mps"] * lateral_scale


def _prediction_pose_arrays(pred: PredictedObjectTrajectory) -> tuple[np.ndarray, ...]:
    """Pack interpolation inputs in a shared order for collision and accuracy evaluation."""
    arrays = tuple(np.fromiter((getattr(p, name) for p in pred.poses), dtype=np.float64, count=len(pred.poses))
                   for name in ("t_sec", "x_m", "y_m", "yaw_rad", "radius_x_m", "radius_y_m"))
    t, x, y, yaw, rx, ry = arrays
    return t, x, y, np.unwrap(yaw), rx, ry


@dataclass
class _MetricTrackHistory:
    last_x_m: float
    last_y_m: float
    last_t_sec: float
    vx_mps: float | None = None
    vy_mps: float | None = None
    observations: int = 1
    window: list[tuple[float, float, float]] = field(default_factory=list)


class SimulatedMetricTrackEstimator:
    """Estimates metric object velocity strictly from sequential metric BEV observations.

    Handles temporary occlusion, track ID switches, and abrupt motion changes without
    fabricating velocity on the first observation or converting image-plane velocity.
    """

    def __init__(
        self,
        *,
        ema_alpha: float = 0.55,
        abrupt_change_alpha: float = 0.85,
        abrupt_dv_threshold_mps: float = 3.0,
        max_gap_sec: float = 0.65,
        max_speed_mps: float = 35.0,
    ) -> None:
        self.ema_alpha = ema_alpha
        self.abrupt_change_alpha = abrupt_change_alpha
        self.abrupt_dv_threshold_mps = abrupt_dv_threshold_mps
        self.max_gap_sec = max_gap_sec
        self.max_speed_mps = max_speed_mps
        self._tracks: dict[str, _MetricTrackHistory] = {}
        self._stream_key: str | tuple[str, ...] | None = None
        self._last_timestamp_sec: float | None = None

    def reset(self, stream_key: str | tuple[str, ...] | None = None) -> None:
        self._tracks.clear()
        self._stream_key = stream_key
        self._last_timestamp_sec = None

    def update(
        self,
        stream_key: str | tuple[str, ...],
        timestamp_sec: float,
        observations: Sequence[SimObstacleObservation],
    ) -> list[SimObstacleObservation]:
        """Return updated observations enriching UNKNOWN velocities when sequential metric history permits."""
        if stream_key != self._stream_key:
            self.reset(stream_key)
        if self._last_timestamp_sec is not None and timestamp_sec < self._last_timestamp_sec:
            return list(observations)
        self._last_timestamp_sec = timestamp_sec

        # Prune expired tracks
        self._tracks = {
            oid: h for oid, h in self._tracks.items() if 0.0 <= (timestamp_sec - h.last_t_sec) <= self.max_gap_sec
        }

        enriched: list[SimObstacleObservation] = []
        for obs in observations:
            if obs.is_unresolved_image_plane or not obs.is_metric or obs.x_m is None or obs.y_m is None:
                enriched.append(obs)
                continue

            # Preserve explicit velocity provenance if already provided (e.g., SIM_ORACLE)
            if obs.velocity_provenance != VelocityProvenance.UNKNOWN:
                enriched.append(obs)
                continue

            # Do NOT update velocity from predicted/coasted or stale observations!
            if obs.observation_status != "observed" or obs.is_stale:
                hist = self._tracks.get(obs.object_id)
                if hist is not None and hist.vx_mps is not None and hist.vy_mps is not None:
                    enriched.append(replace(
                        obs, vx_mps=hist.vx_mps, vy_mps=hist.vy_mps,
                        velocity_provenance=VelocityProvenance.ESTIMATED_METRIC_TRACK,
                        is_calibrated_probability_interval=False,
                        uncertainty_reasons=obs.uncertainty_reasons + ("coasted_metric_velocity_prior",),
                    ))
                else:
                    enriched.append(obs)
                continue

            hist = self._tracks.get(obs.object_id)
            if hist is None:
                self._tracks[obs.object_id] = _MetricTrackHistory(
                    obs.x_m, obs.y_m, timestamp_sec, window=[(timestamp_sec, obs.x_m, obs.y_m)]
                )
                enriched.append(obs)  # First observation -> velocity remains UNKNOWN!
                continue

            dt = timestamp_sec - hist.last_t_sec
            if dt <= 1e-4:
                if (obs.x_m, obs.y_m) == (hist.last_x_m, hist.last_y_m) and hist.vx_mps is not None:
                    obs = replace(obs, vx_mps=hist.vx_mps, vy_mps=hist.vy_mps,
                                  velocity_provenance=VelocityProvenance.ESTIMATED_METRIC_TRACK)
                enriched.append(obs)
                continue

            hist.window.append((timestamp_sec, obs.x_m, obs.y_m))
            # Retain sliding window of up to 0.85 s for noise-robust finite differences
            hist.window = [s for s in hist.window if (timestamp_sec - s[0]) <= 0.85][-5:]

            noisy_obs = obs.sigma_x_m > 0.25 or obs.sigma_y_m > 0.20
            if noisy_obs and len(hist.window) >= 3:
                t_old, x_old, y_old = hist.window[0]
                dt_win = max(1e-4, timestamp_sec - t_old)
                raw_vx = (obs.x_m - x_old) / dt_win
                raw_vy = (obs.y_m - y_old) / dt_win
            else:
                raw_vx = (obs.x_m - hist.last_x_m) / dt
                raw_vy = (obs.y_m - hist.last_y_m) / dt

            speed = math.hypot(raw_vx, raw_vy)
            if speed > self.max_speed_mps:
                # Implausible jump (track ID switch or severe outlier) -> reset to UNKNOWN
                self._tracks[obs.object_id] = _MetricTrackHistory(
                    obs.x_m, obs.y_m, timestamp_sec, window=[(timestamp_sec, obs.x_m, obs.y_m)]
                )
                enriched.append(obs)
                continue

            if hist.vx_mps is None or hist.vy_mps is None:
                est_vx, est_vy = raw_vx, raw_vy
            elif noisy_obs:
                # Never amplify noisy IPM spikes via abrupt_change_alpha; smooth conservatively
                alpha = 0.35
                est_vx = alpha * raw_vx + (1.0 - alpha) * hist.vx_mps
                est_vy = alpha * raw_vy + (1.0 - alpha) * hist.vy_mps
            else:
                dv = math.hypot(raw_vx - hist.vx_mps, raw_vy - hist.vy_mps)
                alpha = self.abrupt_change_alpha if dv >= self.abrupt_dv_threshold_mps else self.ema_alpha
                est_vx = alpha * raw_vx + (1.0 - alpha) * hist.vx_mps
                est_vy = alpha * raw_vy + (1.0 - alpha) * hist.vy_mps

            hist.last_x_m = obs.x_m
            hist.last_y_m = obs.y_m
            hist.last_t_sec = timestamp_sec
            hist.vx_mps = est_vx
            hist.vy_mps = est_vy
            hist.observations += 1

            enriched.append(replace(
                obs, vx_mps=est_vx, vy_mps=est_vy,
                velocity_provenance=VelocityProvenance.ESTIMATED_METRIC_TRACK,
                is_calibrated_probability_interval=False,
            ))
        return enriched


class MotionPredictor:
    """Produces interpretable time-indexed motion hypotheses with conservative uncertainty growth."""

    def __init__(self, config: MotionPredictionConfig | None = None) -> None:
        self.config = config or MotionPredictionConfig()

    def time_grid(self, horizon_sec: float | None = None) -> np.ndarray:
        horizon = self.config.horizon_sec if horizon_sec is None else horizon_sec
        n_steps = int(math.ceil(horizon / self.config.dt_sec - 1e-9))
        return np.minimum(np.arange(n_steps + 1, dtype=np.float64) * self.config.dt_sec, horizon)

    def predict_object(
        self,
        obs: SimObstacleObservation,
        hypothesis: MotionHypothesisType | None = None,
        *,
        horizon_sec: float | None = None,
    ) -> PredictedObjectTrajectory | None:
        if obs.is_unresolved_image_plane or not obs.is_metric or obs.x_m is None or obs.y_m is None:
            return None

        cfg = self.config
        hyp = hypothesis or cfg.default_hypothesis
        ts = self.time_grid(horizon_sec)
        has_vel = obs.velocity_provenance != VelocityProvenance.UNKNOWN and obs.vx_mps is not None and obs.vy_mps is not None

        base_rx = max(0.15, obs.bound_x_m)
        base_ry = max(0.15, obs.bound_y_m)
        inflated = obs.observation_status == "predicted" or obs.is_stale
        if inflated:
            base_rx += cfg.predicted_track_extra_margin_m
            base_ry += cfg.predicted_track_extra_margin_m

        # Vulnerable road users (pedestrians/cyclists) carry wider lateral uncertainty
        is_vru = obs.canonical_class in {"person", "pedestrian", "cyclist", "bicycle"}
        is_barrier = obs.canonical_class == "barrier"
        vru_factor = 1.25 if is_vru else 1.0

        vx = float(obs.vx_mps) if has_vel and hyp != MotionHypothesisType.STATIC else 0.0
        vy = float(obs.vy_mps) if has_vel and hyp != MotionHypothesisType.STATIC else 0.0
        vx_used = vx if has_vel and hyp != MotionHypothesisType.STATIC else None
        vy_used = vy if has_vel and hyp != MotionHypothesisType.STATIC else None
        speed_mag = math.hypot(vx, vy) if has_vel else None
        is_known_stationary_vehicle = (speed_mag is not None and speed_mag < 0.25 and not is_vru)
        bound_model = {
            "has_valid_metric_velocity": has_vel,
            "base_rx_m": base_rx,
            "base_ry_m": base_ry,
            "longitudinal_accel_bound_mps2": cfg.bounded_longitudinal_accel_mps2,
            "lateral_speed_bound_mps": cfg.bounded_lateral_speed_mps,
            "unknown_velocity_bound_mps": cfg.unknown_velocity_max_speed_mps,
            "vru_factor": vru_factor,
            "is_barrier": is_barrier,
            "is_known_stationary_vehicle": is_known_stationary_vehicle,
        }
        spread_speed, spread_accel, lateral_speed = _bounded_growth_rates(bound_model)

        def spreads(t: float) -> tuple[float, float]:
            if hyp == MotionHypothesisType.STATIC or is_barrier:
                return 0.0, 0.0
            if hyp == MotionHypothesisType.CONSTANT_VELOCITY:
                if has_vel:
                    return 0.15 * t, 0.10 * t
                grow = cfg.unknown_velocity_max_speed_mps * t * 0.5
                return grow, grow * 0.6
            return spread_speed * t + 0.5 * spread_accel * t**2, lateral_speed * t

        # Rebase aged measurements on the planning tick. Preserve the extra uncertainty
        # accrued during their age even when it already exceeds the horizon growth cap.
        age = obs.age_sec
        age_rx, age_ry = spreads(age)
        base_rx += age_rx
        base_ry += age_ry
        cap = cfg.max_prediction_uncertainty_m
        certified_horizon = 0.0
        horizon_capped = False
        poses: list[PredictedPose] = []
        for t in ts.tolist():
            elapsed = age + t
            span_x, span_y = spreads(elapsed)
            rx, ry = base_rx + (span_x - age_rx), base_ry + (span_y - age_ry)
            if rx > cap or ry > cap:
                horizon_capped = True
            elif not horizon_capped:
                certified_horizon = t
            poses.append(PredictedPose(
                t, obs.x_m + vx * elapsed, obs.y_m + vy * elapsed, obs.yaw_rad,
                max(base_rx, min(cap, rx)), max(base_ry, min(cap, ry)),
            ))

        return PredictedObjectTrajectory(
            object_id=obs.object_id,
            canonical_class=obs.canonical_class,
            hypothesis_type=hyp,
            velocity_provenance=obs.velocity_provenance,
            observation_status=obs.observation_status,
            vx_used_mps=vx_used,
            vy_used_mps=vy_used,
            length_m=obs.length_m,
            width_m=obs.width_m,
            poses=tuple(poses),
            is_calibrated_probability_interval=False,
            assumptions={
                **bound_model,
                "predicted_track_inflated": inflated,
                "observation_age_sec": age,
                "horizon_envelope_capped": horizon_capped,
                "certified_horizon_sec": certified_horizon,
            },
        )

    def predict_all(
        self,
        obstacles: Sequence[SimObstacleObservation],
        hypothesis: MotionHypothesisType | None = None,
        *,
        horizon_sec: float | None = None,
    ) -> list[PredictedObjectTrajectory]:
        out: list[PredictedObjectTrajectory] = []
        for obs in obstacles:
            pred = self.predict_object(obs, hypothesis=hypothesis, horizon_sec=horizon_sec)
            if pred is not None:
                out.append(pred)
        return out


def evaluate_prediction_accuracy(
    predictions: Sequence[PredictedObjectTrajectory],
    gt_future_xy_by_id: Mapping[str, Mapping[float, tuple[float, float]]],
    horizons_sec: Sequence[float] = (0.5, 1.0, 2.0, 3.0),
) -> dict[str, Any]:
    """Evaluate multi-horizon ADE/FDE and analytical envelope coverage against simulator GT."""
    per_h_errs: dict[float, list[float]] = {float(h): [] for h in horizons_sec}
    per_h_cov: dict[float, list[bool]] = {float(h): [] for h in horizons_sec}
    all_errs: list[float] = []
    final_errs: list[float] = []

    for pred in predictions:
        gt_map = gt_future_xy_by_id.get(pred.object_id)
        if not gt_map or not pred.poses:
            continue
        ts, *pose_values = _prediction_pose_arrays(pred)
        obj_errs: list[float] = []
        for horizon in sorted(horizons_sec):
            h = float(horizon)
            if h < ts[0] - 1e-9 or h > ts[-1] + 1e-9:
                continue
            truth = gt_map.get(h)
            if truth is None:
                gt_key = min(gt_map, key=lambda key: abs(key - h))
                if abs(gt_key - h) > 1e-9:
                    continue
                truth = gt_map[gt_key]
            px, py, yaw, rx, ry = (float(np.interp(h, ts, values)) for values in pose_values)
            gx, gy = truth
            dx, dy = gx - px, gy - py
            c, s = math.cos(yaw), math.sin(yaw)
            err = math.hypot(dx, dy)
            per_h_errs[h].append(err)
            per_h_cov[h].append(abs(dx * c + dy * s) <= rx + 1e-6 and abs(-dx * s + dy * c) <= ry + 1e-6)
            obj_errs.append(err)
        if obj_errs:
            all_errs.extend(obj_errs)
            final_errs.append(obj_errs[-1])

    horizons_report = {}
    for h in horizons_sec:
        vals = per_h_errs[float(h)]
        covs = per_h_cov[float(h)]
        horizons_report[f"{float(h):.1f}s"] = {
            "count": len(vals),
            "mean_error_m": round(float(np.mean(vals)), 4) if vals else None,
            "p95_error_m": round(float(np.percentile(vals, 95)), 4) if vals else None,
            "envelope_coverage_ratio": round(float(np.mean(covs)), 4) if covs else None,
        }
    return {
        "ade_m": round(float(np.mean(all_errs)), 4) if all_errs else None,
        "fde_m": round(float(np.mean(final_errs)), 4) if final_errs else None,
        "horizons": horizons_report,
    }
