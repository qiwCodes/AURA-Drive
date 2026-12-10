"""Closed-loop selection on synthetic development paths for the software simulator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil, cos, remainder, sin, sqrt, tau
from random import Random
from statistics import fmean
from time import perf_counter_ns
from typing import Any

import numpy as np

from simulation.dynamics import KinematicBicycleModel, KinematicVehicleModel, SimpleReferenceKinematicModel
from src.contracts.planning import _require_nonneg_int
from src.contracts.simulation import (
    SIMULATION_ONLY_STAMP,
    ObservedEgoState,
    SimControlCommand,
    SimVehicleState,
    VehicleParameters,
)

from .lateral import LateralController, PurePursuitController, ReferenceWaypoint, SimpleReferenceLateralController, StanleyController
from .longitudinal import LongitudinalController, PIDSpeedController, ProportionalSpeedController

_DT_SEC = 0.02
_PLAN_DT_SEC = 0.20
_PLAN_STEPS = round(_PLAN_DT_SEC / _DT_SEC)
_TRUTH_SPACING_M = 0.10
_STOP_LINE_M = 50.0
_STOP_HOLD_SEC = 1.0
_STOP_DECEL_MPS2 = 2.0
_RESTART_SPEED_MPS = 8.0
_RESTART_ACCEL_MPS2 = 2.0
_RESTART_MIN_TARGET_MPS = 0.20
_STOP_TOLERANCE_M = 0.50


@dataclass(frozen=True, slots=True)
class _Case:
    name: str
    speed_mps: float
    length_m: float
    curvature_rad_per_m: float = 0.0
    sine_amplitude_m: float = 0.0
    initial_offset_m: float = 0.0
    initial_heading_error_rad: float = 0.0
    delay_sec: float = 0.0
    noise_burst: bool = False
    stop_and_go: bool = False
    duration_sec: float | None = None


_CASES = (
    _Case("straight_cruise", 10.0, 80.0),
    _Case("constant_radius_left", 8.0, 80.0, curvature_rad_per_m=1.0 / 25.0),
    _Case("constant_radius_right", 8.0, 80.0, curvature_rad_per_m=-1.0 / 25.0),
    _Case("s_curve_medium", 10.0, 80.0, sine_amplitude_m=1.8),
    _Case("speed_range_high", 15.0, 120.0, curvature_rad_per_m=1.0 / 60.0),
    _Case("initial_lateral_offset", 8.0, 80.0, initial_offset_m=0.8),
    _Case("heading_perturbation", 8.0, 80.0, initial_heading_error_rad=0.20),
    _Case("delayed_plan_updates", 8.0, 80.0, sine_amplitude_m=1.8, delay_sec=0.20),
    _Case("temporary_perception_noise", 8.0, 80.0, sine_amplitude_m=1.8, noise_burst=True),
    _Case("stop_and_go_stop_line", 10.0, 140.0, stop_and_go=True, duration_sec=21.0),
)


class _SyntheticPath:
    """Measure truth on a dense path and give controllers a rolling 5 Hz reference."""

    def __init__(self, case: _Case) -> None:
        before = round(8.0 / _TRUTH_SPACING_M)
        after = ceil((case.length_m + 5.0 * case.speed_mps) / _TRUTH_SPACING_M)
        u = np.arange(-before, after + 1) * _TRUTH_SPACING_M
        if case.sine_amplitude_m:
            frequency = tau / 45.0
            self.x = u
            self.y = case.sine_amplitude_m * np.sin(frequency * u)
            slope = case.sine_amplitude_m * frequency * np.cos(frequency * u)
            self.yaw = np.arctan(slope)
            curvature = -(frequency**2) * self.y / (1.0 + slope**2) ** 1.5
        elif case.curvature_rad_per_m:
            k = case.curvature_rad_per_m
            self.yaw = k * u
            self.x = np.sin(self.yaw) / k
            self.y = (1.0 - np.cos(self.yaw)) / k
            curvature = np.full_like(u, k)
        else:
            self.x, self.y, self.yaw, curvature = u, np.zeros_like(u), np.zeros_like(u), np.zeros_like(u)

        dx, dy = np.diff(self.x), np.diff(self.y)
        self.segment_lengths = np.hypot(dx, dy)
        self.unit_x, self.unit_y = dx / self.segment_lengths, dy / self.segment_lengths
        stations = np.r_[0.0, np.cumsum(self.segment_lengths)]
        self.stations = stations - stations[before]
        self.initial_yaw_rad = float(self.yaw[before])
        self.plan_spacing_m = case.speed_mps * _PLAN_DT_SEC
        plan_stations = np.arange(-2.0 * self.plan_spacing_m, self.stations[-1], self.plan_spacing_m)
        self.waypoints = tuple(
            ReferenceWaypoint(float(x), float(y), float(yaw), case.speed_mps, float(k), i * _PLAN_DT_SEC)
            for i, (x, y, yaw, k) in enumerate(zip(
                *(np.interp(plan_stations, self.stations, values) for values in (self.x, self.y, self.yaw, curvature)),
                strict=True,
            ))
        )

    def measure(self, state: SimVehicleState) -> tuple[float, float, float]:
        offset_x, offset_y = state.x_m - self.x[:-1], state.y_m - self.y[:-1]
        along = np.clip(offset_x * self.unit_x + offset_y * self.unit_y, 0.0, self.segment_lengths)
        dx, dy = offset_x - along * self.unit_x, offset_y - along * self.unit_y
        i = int(np.argmin(dx * dx + dy * dy))
        station = self.stations[i] + along[i]
        weight = along[i] / self.segment_lengths[i]
        yaw = float(self.yaw[i] + weight * (self.yaw[i + 1] - self.yaw[i]))
        cte = cos(yaw) * float(dy[i]) - sin(yaw) * float(dx[i])
        return float(station), cte, remainder(yaw - state.yaw_rad, tau)

    def plan_at(self, station_m: float) -> tuple[ReferenceWaypoint, ...]:
        start = max(0, min(int(station_m / self.plan_spacing_m), len(self.waypoints) - 2))
        return self.waypoints[start:start + 23]


def _ideal_stop_station(time_sec: float, speed_mps: float) -> float:
    brake_time = speed_mps / _STOP_DECEL_MPS2
    coast_time = _STOP_LINE_M / speed_mps - 0.5 * brake_time
    if time_sec <= coast_time:
        return time_sec * speed_mps
    braking = min(brake_time, time_sec - coast_time)
    if braking < brake_time:
        return coast_time * speed_mps + braking * (speed_mps - 0.5 * _STOP_DECEL_MPS2 * braking)
    elapsed = max(0.0, time_sec - coast_time - brake_time - _STOP_HOLD_SEC)
    ramp = min(elapsed, _RESTART_SPEED_MPS / _RESTART_ACCEL_MPS2)
    return _STOP_LINE_M + 0.5 * _RESTART_ACCEL_MPS2 * ramp**2 + _RESTART_SPEED_MPS * (elapsed - ramp)


def _latencies(samples: list[float]) -> dict[str, float]:
    p50, p95 = np.percentile(samples, (50, 95))
    return {"latency_p50_ms": float(p50), "latency_p95_ms": float(p95), "latency_max_ms": max(samples)}


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


@dataclass(slots=True)
class _Trial:
    metrics: dict[str, float | None]
    latencies_ms: list[float]


def _run_trial(
    case: _Case, path: _SyntheticPath, model: KinematicVehicleModel,
    lateral: LateralController, longitudinal: LongitudinalController, seed: int,
) -> _Trial:
    state = SimVehicleState(
        0.0, case.initial_offset_m, path.initial_yaw_rad + case.initial_heading_error_rad,
        min(case.speed_mps, model.params.max_speed_mps), 0.0, 0.0, 0.0, 0.0, 0.0,
    )
    duration = case.duration_sec if case.duration_sec is not None else case.length_m / case.speed_mps
    steps = round(duration / _DT_SEC)
    delay_steps = round(case.delay_sec / _DT_SEC)
    hold_steps = round(_STOP_HOLD_SEC / _DT_SEC)
    history = deque([state], maxlen=delay_steps + 1)
    plan = path.plan_at(0.0)
    pending_plans: deque[tuple[int, tuple[ReferenceWaypoint, ...]]] = deque()
    rng = Random(seed)
    stop_step: int | None = None
    stop_error = hold_drift = None
    samples: list[tuple[float, float, float, float, float, float]] = []
    latencies: list[float] = []

    for step in range(steps + 1):
        time_sec = step * _DT_SEC
        station, cte, heading_error = path.measure(state)
        source = history[0]
        target = case.speed_mps
        distance = None
        desired_speed, desired_station = target, target * time_sec
        if case.stop_and_go:
            if stop_step is None and state.speed_mps == 0.0:
                stop_step, stop_error = step, station - _STOP_LINE_M
            desired_station = _ideal_stop_station(time_sec, case.speed_mps)
            if stop_step is None:
                distance = _STOP_LINE_M - source.x_m
                desired_speed = min(target, sqrt(2.0 * _STOP_DECEL_MPS2 * max(0.0, _STOP_LINE_M - station)))
            elif step < stop_step + hold_steps:
                target = desired_speed = 0.0
            else:
                if step == stop_step + hold_steps and stop_error is not None:
                    hold_drift = station - _STOP_LINE_M - stop_error
                restart_time = (step - stop_step - hold_steps) * _DT_SEC
                target = desired_speed = max(
                    _RESTART_MIN_TARGET_MPS, min(_RESTART_SPEED_MPS, _RESTART_ACCEL_MPS2 * restart_time),
                )

        samples.append((cte, heading_error, desired_speed - state.speed_mps, max(0.0, desired_station - station),
                        state.accel_mps2, state.steering_rate_rad_s))
        if step == steps:
            break

        if step % _PLAN_STEPS == 0:
            pending_plans.append((step + delay_steps, path.plan_at(station)))
        if pending_plans and pending_plans[0][0] == step:
            _, plan = pending_plans.popleft()
        noisy = case.noise_burst and 2.0 <= time_sec < 4.0
        observation: SimVehicleState | ObservedEgoState = state
        if delay_steps or noisy:
            position_std, heading_std = (0.15, 0.03) if noisy else (0.0, 0.0)
            observation = ObservedEgoState(
                x_m=source.x_m + rng.gauss(0.0, position_std), y_m=source.y_m + rng.gauss(0.0, position_std),
                yaw_rad=source.yaw_rad + rng.gauss(0.0, heading_std), speed_mps=source.speed_mps,
                accel_mps2=source.accel_mps2, yaw_rate_rad_s=source.yaw_rate_rad_s,
                timestamp_sec=state.timestamp_sec, source_timestamp_sec=source.timestamp_sec, is_ground_truth=False,
                position_noise_std_m=position_std, heading_noise_std_rad=heading_std,
            )

        started = perf_counter_ns()
        steer = lateral.compute(observation, plan, _DT_SEC)
        accel = longitudinal.compute(observation, target, _DT_SEC, stop_distance_m=distance)
        latencies.append((perf_counter_ns() - started) / 1_000_000.0)
        command = SimControlCommand(
            accel.accel_mps2, steer.steering_rad, state.timestamp_sec, None, f"{lateral.name}+{longitudinal.name}",
            "controller_comparison", case.name,
        )
        state = model.step(state, command, _DT_SEC)
        history.append(state)

    cte, heading, speed_error, lag, accel, steer_rate = np.asarray(samples, dtype=float).T
    rates = steer_rate[np.abs(steer_rate) > 0.02]
    reversals = int(np.count_nonzero(rates[1:] * rates[:-1] < 0.0))
    overshoot = settling = None
    if case.initial_offset_m or case.initial_heading_error_rad:
        excursion = np.flatnonzero(np.abs(cte) > 1e-6)
        if excursion.size:
            overshoot = max(0.0, -float(np.min(np.sign(cte[excursion[0]]) * cte)))
        else:
            overshoot = 0.0
        outside = np.flatnonzero(np.abs(cte) > 0.10)
        if outside.size == 0:
            settling = 0.0
        elif outside[-1] < steps:
            settling = (int(outside[-1]) + 1) * _DT_SEC

    return _Trial({
        "cross_track_rmse_m": _rms(cte),
        "max_abs_cross_track_m": float(np.max(np.abs(cte))),
        "heading_rmse_rad": _rms(heading),
        "max_abs_heading_error_rad": float(np.max(np.abs(heading))),
        "speed_rmse_mps": _rms(speed_error),
        "max_abs_speed_error_mps": float(np.max(np.abs(speed_error))),
        "oscillation_index": reversals / (steps * _DT_SEC),
        "overshoot_m": overshoot,
        "settling_time_sec": settling,
        "tracking_lag_m": _rms(lag),
        "rms_jerk_mps3": _rms(np.diff(accel) / _DT_SEC),
        "rms_steer_rate_rad_s": _rms(steer_rate[1:]),
        "stop_position_error_m": stop_error,
        "abs_stop_position_error_m": abs(stop_error) if stop_error is not None else None,
        "stop_hold_duration_sec": _STOP_HOLD_SEC if hold_drift is not None else None,
        "stop_hold_drift_m": hold_drift,
        "final_speed_mps": state.speed_mps,
        **_latencies(latencies),
    }, latencies)


def _aggregate(trials: dict[str, _Trial]) -> dict[str, float | None]:
    results: dict[str, float | None] = _latencies([ms for trial in trials.values() for ms in trial.latencies_ms])
    for key in (
        "cross_track_rmse_m", "heading_rmse_rad", "speed_rmse_mps", "oscillation_index", "tracking_lag_m",
        "rms_jerk_mps3", "rms_steer_rate_rad_s",
    ):
        results[key] = fmean(trial.metrics[key] for trial in trials.values())
    for key in ("max_abs_cross_track_m", "max_abs_heading_error_rad", "max_abs_speed_error_mps", "overshoot_m"):
        results[key] = max((trial.metrics[key] for trial in trials.values() if trial.metrics[key] is not None), default=None)
    settling = [trials[name].metrics["settling_time_sec"] for name in ("initial_lateral_offset", "heading_perturbation")]
    results["settling_time_sec"] = None if None in settling else max(settling)
    for key in ("stop_position_error_m", "abs_stop_position_error_m", "stop_hold_duration_sec", "stop_hold_drift_m"):
        results[key] = trials["stop_and_go_stop_line"].metrics[key]
    return results


def _rank_lateral(summary: dict[str, dict[str, float | None]]) -> dict[str, Any]:
    fields = ("cross_track_rmse_m", "heading_rmse_rad", "rms_steer_rate_rad_s")
    ordered = sorted(summary, key=lambda name: tuple(summary[name][field] for field in fields))
    return {
        "paired_with": "pid", "order_ascending": list(fields),
        "ranked": [{"name": name, **{field: summary[name][field] for field in fields}} for name in ordered],
    }


def _rank_longitudinal(summary: dict[str, dict[str, float | None]]) -> dict[str, Any]:
    ranked = []
    for name, metrics in summary.items():
        error = metrics["abs_stop_position_error_m"]
        ranked.append({
            "name": name,
            "stop_failed": int(error is None or error >= _STOP_TOLERANCE_M or metrics["stop_hold_duration_sec"] is None),
            "speed_rmse_mps": metrics["speed_rmse_mps"],
            "abs_stop_position_error_m": error,
        })
    ranked.sort(key=lambda row: (row["stop_failed"], row["speed_rmse_mps"], row["abs_stop_position_error_m"] is None,
                                 row["abs_stop_position_error_m"] or 0.0))
    return {
        "paired_with": "stanley", "stop_tolerance_m": _STOP_TOLERANCE_M,
        "order_ascending": ["stop_failed", "speed_rmse_mps", "abs_stop_position_error_m"], "ranked": ranked,
    }


def run_controller_comparison_suite(vehicle_params: VehicleParameters | None = None, seed: int = 42) -> dict[str, Any]:
    """Run all six pairs on ten synthetic development cases and rank the primaries."""
    seed = _require_nonneg_int("seed", seed)
    if vehicle_params is not None and not isinstance(vehicle_params, VehicleParameters):
        raise ValueError("vehicle_params must be a simulation VehicleParameters record")
    params = vehicle_params if vehicle_params is not None else VehicleParameters()
    lateral_types = {cls.name: cls for cls in (PurePursuitController, StanleyController, SimpleReferenceLateralController)}
    speed_types = {cls.name: cls for cls in (ProportionalSpeedController, PIDSpeedController)}
    paths = {case.name: _SyntheticPath(case) for case in _CASES}
    matrix = {}
    for lateral_name, lateral_type in lateral_types.items():
        matrix[lateral_name] = {}
        for speed_name, speed_type in speed_types.items():
            trials = {
                case.name: _run_trial(case, paths[case.name], KinematicBicycleModel(params),
                                      lateral_type(vehicle_params=params), speed_type(vehicle_params=params), seed)
                for case in _CASES
            }
            matrix[lateral_name][speed_name] = {
                "cases": {name: trial.metrics for name, trial in trials.items()}, "aggregate": _aggregate(trials),
            }

    lateral_summary = {name: pairs["pid"]["aggregate"] for name, pairs in matrix.items()}
    longitudinal_summary = {name: pair["aggregate"] for name, pair in matrix["stanley"].items()}
    lateral_ranking = _rank_lateral(lateral_summary)
    speed_ranking = _rank_longitudinal(longitudinal_summary)
    selected_lateral = lateral_ranking["ranked"][0]["name"]
    selected_speed = speed_ranking["ranked"][0]["name"]
    reference_cases = {
        case.name: _run_trial(case, paths[case.name], SimpleReferenceKinematicModel(params),
                              lateral_types[selected_lateral](vehicle_params=params),
                              speed_types[selected_speed](vehicle_params=params), seed).metrics
        for case in _CASES if case.name in ("constant_radius_left", "stop_and_go_stop_line")
    }
    return {
        "provenance": SIMULATION_ONLY_STAMP,
        "suite": "synthetic_development",
        "seed": seed,
        "physics_dt_sec": _DT_SEC,
        "planner_dt_sec": _PLAN_DT_SEC,
        "case_names": list(paths),
        "matrix": matrix,
        "lateral_summary": lateral_summary,
        "longitudinal_summary": longitudinal_summary,
        "selected_primary_lateral": selected_lateral,
        "selected_primary_longitudinal": selected_speed,
        "selection_rationale": {"lateral": lateral_ranking, "longitudinal": speed_ranking},
        "reference_model_check": {"model": "SimpleReferenceKinematicModel", "cases": reference_cases},
        "metric_definitions": {
            "tracking_errors": "True center and body yaw against the dense reference; speed against the scenario target.",
            "restart_profile": "After the stop and hold, both controllers track the same 2 m/s² target ramp to 8 m/s without external acceleration feedforward.",
            "oscillation_index": "Realized steering-rate sign reversals per second above 0.02 rad/s.",
            "overshoot_m": "Peak cross-track excursion opposite to the initial excursion in perturbation cases.",
            "settling_time_sec": "First time after which cross-track error stays within 0.10 m; null if never settled.",
            "tracking_lag_m": "RMS of positive progress deficit relative to ideal time-indexed station.",
            "stop_position_error_m": "First stationary station minus 50 m; positive is past the line.",
            "latency_ms": "Wall time for both compute calls, pooled across ticks for aggregate percentiles.",
            "aggregation": "Case means for RMS and oscillation, worst maxima and perturbations, stop metrics from the stop case.",
        },
    }
