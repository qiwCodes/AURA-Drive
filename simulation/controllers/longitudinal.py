"""Speed and stop-position control for software simulation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import cos, isfinite, sin, sqrt
from operator import attrgetter
from time import perf_counter_ns

from src.contracts.planning import TrajectoryPoint
from src.contracts.simulation import ObservedEgoState, SimVehicleState, VehicleParameters, _finite, _finite_fields

from .lateral import _clamp, _project_reference, _validate_ego_state, _validate_step

_STOPPED_PLAN_SPEED_MPS = 1e-6


@dataclass(frozen=True, slots=True)
class LongitudinalControlOutput:
    accel_mps2: float
    speed_error_mps: float
    target_speed_mps: float
    integrator_state: float
    anti_windup_active: bool
    standstill_hold_active: bool
    saturated: bool
    compute_latency_ms: float


class LongitudinalController(ABC):
    name: str

    def __init__(self, vehicle_params: VehicleParameters | None = None) -> None:
        if vehicle_params is not None and not isinstance(vehicle_params, VehicleParameters):
            raise ValueError("vehicle_params must be a simulation VehicleParameters record")
        self.vehicle_params = vehicle_params if vehicle_params is not None else VehicleParameters()

    @abstractmethod
    def reset(self) -> None:
        """Reset controller history before starting a simulation run."""

    @abstractmethod
    def compute(
        self, ego_state: SimVehicleState | ObservedEgoState, target_speed_mps: float, dt_sec: float,
        *, stop_distance_m: float | None = None, reference_accel_mps2: float = 0.0,
    ) -> LongitudinalControlOutput:
        """Return a simulated longitudinal acceleration target in m/s²."""


def _validate_gains_and_stop(config: ProportionalSpeedConfig | PIDSpeedConfig) -> None:
    _finite_fields(config, "kp", "stop_hold_speed_mps", min_val=0.0)
    _finite_fields(config, "comfort_decel_mps2", positive=True)
    _finite_fields(config, "stop_hold_decel_mps2", max_val=0.0)


@dataclass(frozen=True, slots=True)
class ProportionalSpeedConfig:
    kp: float = 1.1
    comfort_decel_mps2: float = 2.0
    stop_hold_speed_mps: float = 0.15
    stop_hold_decel_mps2: float = -2.0

    def __post_init__(self) -> None:
        _validate_gains_and_stop(self)


@dataclass(frozen=True, slots=True)
class PIDSpeedConfig:
    kp: float = 1.25
    ki: float = 0.25
    kd: float = 0.12
    integrator_min: float = -3.0
    integrator_max: float = 3.0
    stop_hold_speed_mps: float = 0.15
    stop_hold_decel_mps2: float = -2.0
    comfort_decel_mps2: float = 2.0
    derivative_filter_tau_sec: float = 0.10
    max_jerk_mps3: float | None = None

    def __post_init__(self) -> None:
        _validate_gains_and_stop(self)
        _finite_fields(self, "ki", "kd", "integrator_max", min_val=0.0)
        _finite_fields(self, "integrator_min", max_val=0.0)
        _finite_fields(self, "derivative_filter_tau_sec", positive=True)
        _finite_fields(self, "max_jerk_mps3", positive=True, optional=True)


def _speed_request(
    speed_mps: float, target_speed_mps: float, stop_distance_m: float | None, reference_accel_mps2: float,
    comfort_decel_mps2: float, max_decel_mps2: float, *, stop_margin_m: float = 0.0,
) -> tuple[float, float, float | None]:
    target = _finite("target_speed_mps", target_speed_mps, min_val=0.0)
    feedforward = _finite("reference_accel_mps2", reference_accel_mps2)
    if stop_distance_m is None:
        return target, feedforward, None
    distance = max(0.0, _finite("stop_distance_m", stop_distance_m) - stop_margin_m)
    speed_squared = 2.0 * (comfort_decel_mps2 * distance)
    stop_speed = sqrt(speed_squared) if isfinite(speed_squared) else sqrt(comfort_decel_mps2) * sqrt(distance) * sqrt(2.0)
    if stop_speed <= max(target, speed_mps):
        # d(v_stop)/dt = -comfort_decel * v_ego / v_stop on the stopping envelope.
        profile_decel = comfort_decel_mps2 * (speed_mps / stop_speed) if stop_speed else max_decel_mps2
        profile_accel = -min(max_decel_mps2, profile_decel)
        feedforward = min(feedforward, profile_accel)
    return min(target, stop_speed), feedforward, stop_speed


class ProportionalSpeedController(LongitudinalController):
    name = "proportional"

    def __init__(
        self, config: ProportionalSpeedConfig | None = None, vehicle_params: VehicleParameters | None = None,
    ) -> None:
        super().__init__(vehicle_params)
        self.config = config if config is not None else ProportionalSpeedConfig()

    def reset(self) -> None:
        """The proportional controller has no history."""

    def compute(
        self, ego_state: SimVehicleState | ObservedEgoState, target_speed_mps: float, dt_sec: float,
        *, stop_distance_m: float | None = None, reference_accel_mps2: float = 0.0,
    ) -> LongitudinalControlOutput:
        started = perf_counter_ns()
        _validate_step(ego_state, dt_sec)
        cfg, params = self.config, self.vehicle_params
        speed = ego_state.speed_mps
        target, feedforward, _ = _speed_request(
            speed, target_speed_mps, stop_distance_m, reference_accel_mps2,
            cfg.comfort_decel_mps2, params.max_decel_mps2,
        )
        error = target - speed
        hold = max(speed, target) <= cfg.stop_hold_speed_mps
        raw = cfg.stop_hold_decel_mps2 if hold else cfg.kp * error + feedforward
        raw = _finite("accel_mps2", raw)
        accel = _clamp(raw, -params.max_decel_mps2, params.max_accel_mps2)
        return LongitudinalControlOutput(
            accel, error, target, 0.0, False, hold, accel != raw,
            (perf_counter_ns() - started) / 1_000_000.0,
        )


class PIDSpeedController(LongitudinalController):
    name = "pid"

    def __init__(self, config: PIDSpeedConfig | None = None, vehicle_params: VehicleParameters | None = None) -> None:
        super().__init__(vehicle_params)
        self.config = config if config is not None else PIDSpeedConfig()
        self.reset()

    def reset(self) -> None:
        self._integrator = 0.0
        self._speed_rate_mps2 = 0.0
        self._previous_speed_mps: float | None = None
        self._previous_command_mps2: float | None = None

    def compute(
        self, ego_state: SimVehicleState | ObservedEgoState, target_speed_mps: float, dt_sec: float,
        *, stop_distance_m: float | None = None, reference_accel_mps2: float = 0.0,
    ) -> LongitudinalControlOutput:
        started = perf_counter_ns()
        dt = _validate_step(ego_state, dt_sec)
        cfg, params = self.config, self.vehicle_params
        speed = ego_state.speed_mps
        # Reserve one near-standstill step of travel before the exact stop station.
        target, feedforward, stop_speed = _speed_request(
            speed, target_speed_mps, stop_distance_m, reference_accel_mps2,
            cfg.comfort_decel_mps2, params.max_decel_mps2,
            stop_margin_m=cfg.stop_hold_speed_mps * dt,
        )
        error = target - speed
        hold = max(speed, target) <= cfg.stop_hold_speed_mps
        lower, upper = -params.max_decel_mps2, params.max_accel_mps2
        integrator, speed_rate = self._integrator, self._speed_rate_mps2
        anti_windup = False

        if hold:
            # Hold owns the command, so clearing both terms here is bumpless for the integrator and filter.
            raw, integrator, speed_rate = cfg.stop_hold_decel_mps2, 0.0, 0.0
        else:
            if dt and self._previous_speed_mps is not None:
                filter_time = cfg.derivative_filter_tau_sec + dt
                speed_rate = (speed_rate * (cfg.derivative_filter_tau_sec / filter_time)
                              + (speed - self._previous_speed_mps) / filter_time)
            if stop_speed is not None and stop_speed < speed:
                # Above the envelope, v²/(2*d) is the minimum braking effort to reach the stop.
                ratio = speed / stop_speed if stop_speed else float("inf")
                upper = -min(params.max_decel_mps2, cfg.comfort_decel_mps2 * ratio * ratio)
            if dt and cfg.max_jerk_mps3 is not None:
                last = self._previous_command_mps2
                last = _clamp(ego_state.accel_mps2, lower, params.max_accel_mps2) if last is None else last
                change = cfg.max_jerk_mps3 * dt
                upper = min(upper, last + change)
                if feedforward >= -cfg.comfort_decel_mps2 and upper >= last - change:
                    lower = max(lower, last - change)

            base = _finite("PID acceleration", cfg.kp * error - cfg.kd * speed_rate + feedforward)
            requested_integral = integrator + error * dt if cfg.ki else 0.0
            integrated = _clamp(requested_integral, cfg.integrator_min, cfg.integrator_max)
            candidate = _finite("PID acceleration", base + cfg.ki * integrated)
            blocked = (candidate > upper and error > 0.0) or (candidate < lower and error < 0.0)
            anti_windup = bool(dt and cfg.ki and (blocked or integrated != requested_integral))
            if not blocked:
                integrator = integrated
            raw = base + cfg.ki * integrator

        raw = _finite("accel_mps2", raw)
        accel = _clamp(raw, lower, upper)
        if dt:
            self._integrator, self._speed_rate_mps2 = integrator, speed_rate
            self._previous_speed_mps = speed
            self._previous_command_mps2 = accel
        return LongitudinalControlOutput(
            accel, error, target, integrator, anti_windup, hold, accel != raw,
            (perf_counter_ns() - started) / 1_000_000.0,
        )


def extract_target_speed_and_stop(
    ego_state: SimVehicleState | ObservedEgoState,
    trajectory: Sequence[TrajectoryPoint],
    current_plan_age_sec: float = 0.0,
) -> tuple[float, float, float | None]:
    """Interpolate a selected candidate's points by age and measure stop distance from the ego pose.

    Stop distance is the first pending zero-speed knot's path station minus the
    ego station projected onto the polyline. An initial zero followed by motion
    is a launch. Terminal and held zeros remain stop targets.
    """
    _validate_ego_state(ego_state)
    age = _finite("current_plan_age_sec", current_plan_age_sec, min_val=0.0)
    if not isinstance(trajectory, Sequence) or not trajectory or not all(isinstance(p, TrajectoryPoint) for p in trajectory):
        raise ValueError("trajectory must be a nonempty sequence of TrajectoryPoint records")
    if any(right.t_sec <= left.t_sec for left, right in pairwise(trajectory)):
        raise ValueError("trajectory times must be strictly increasing")

    index = max(0, bisect_right(trajectory, age, key=attrgetter("t_sec")) - 1)
    start, end = trajectory[index], trajectory[min(index + 1, len(trajectory) - 1)]
    weight = max(0.0, (age - start.t_sec) / (end.t_sec - start.t_sec)) if end is not start else 0.0
    speed = max(0.0, _finite("target_speed_mps", (1.0 - weight) * start.speed_mps + weight * end.speed_mps))
    accel = _finite("reference_accel_mps2", (1.0 - weight) * start.accel_mps2 + weight * end.accel_mps2)

    if speed <= _STOPPED_PLAN_SPEED_MPS and start.speed_mps <= _STOPPED_PLAN_SPEED_MPS and (
        index > 0 or end.speed_mps <= _STOPPED_PLAN_SPEED_MPS
    ):
        stop = start
    else:
        stop = next((point for point in trajectory[index + 1:] if point.speed_mps <= _STOPPED_PLAN_SPEED_MPS), None)
    if stop is None:
        return speed, accel, None
    projection = _project_reference(ego_state.x_m, ego_state.y_m, trajectory)
    left = trajectory[projection.segment_index]
    right = trajectory[min(projection.segment_index + 1, len(trajectory) - 1)]
    ego_s = (1.0 - projection.fraction) * left.s_m + projection.fraction * right.s_m
    if projection.segment_index == 0 and projection.fraction == 0.0:
        # A plan can start ahead of the ego; extend its first tangent behind the first knot.
        offset = ((ego_state.x_m - left.x_m) * cos(projection.yaw_rad)
                  + (ego_state.y_m - left.y_m) * sin(projection.yaw_rad))
        ego_s += min(0.0, _finite("ego station offset", offset))
    return speed, accel, max(0.0, _finite("stop_distance_m", stop.s_m - ego_s))
