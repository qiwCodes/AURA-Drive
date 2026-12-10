"""Synthetic kinematic bicycle dynamics with a geometric-center reference point."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Iterator
from dataclasses import replace
from itertools import pairwise
from math import atan, ceil, copysign, cos, expm1, hypot, inf, isfinite, log1p, remainder, sin, tan, tau
from typing import Any

import numpy as np

from src.contracts.simulation import SimControlCommand, SimVehicleState, VehicleParameters, _finite

_STANDSTILL_MPS = 1e-6


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


class KinematicVehicleModel(ABC):
    """Step a center-referenced vehicle with yaw CCW from world +x and y to the left.

    The rear axle is modeled L/2 behind the geometric center for wheelbase L.
    For steering delta, beta = atan(0.5 * tan(delta)) and curvature k =
    tan(delta) * cos(beta) / L. Center velocity is v * (cos(yaw + beta),
    sin(yaw + beta)), yaw rate is v * k, and the turn radius is 1 / abs(k).
    Body corners are rotated by yaw around the geometric center.
    """

    def __init__(self, params: VehicleParameters | None = None) -> None:
        self.params = params if params is not None else VehicleParameters()
        if not isinstance(self.params, VehicleParameters) or self.params.is_synthetic_simulator_parameter is not True:
            raise ValueError("VehicleParameters must describe a synthetic simulator vehicle")

    @abstractmethod
    def reset(self) -> None:
        """Clear model history before using an initial state for a new run."""

    @abstractmethod
    def step(self, state: SimVehicleState, command: SimControlCommand, dt_sec: float) -> SimVehicleState:
        """Accept a held command at the state's timestamp and advance one interval."""

    def footprint_corners(self, state: SimVehicleState) -> np.ndarray:
        """Return world-frame [front-left, front-right, rear-right, rear-left]."""
        half_length = self.params.length_m / 2
        half_width = self.params.width_m / 2
        corners = np.array([
            [half_length, half_width], [half_length, -half_width],
            [-half_length, -half_width], [-half_length, half_width],
        ])
        c, s = cos(state.yaw_rad), sin(state.yaw_rad)
        return corners @ np.array([[c, s], [-s, c]]) + (state.x_m, state.y_m)

    def _geometry(self, steering_rad: float) -> tuple[float, float]:
        steer_tangent = tan(steering_rad)
        beta = atan(0.5 * steer_tangent)
        return beta, steer_tangent * cos(beta) / self.params.wheelbase_m

    def _step_inputs(
        self, state: SimVehicleState, command: SimControlCommand, dt_sec: float,
    ) -> tuple[float, float, float, float]:
        if not isinstance(state, SimVehicleState):
            raise ValueError("vehicle dynamics require a SimVehicleState")
        if not isinstance(command, SimControlCommand) or command.simulation_only is not True:
            raise ValueError("vehicle dynamics require a simulation-only SimControlCommand")
        dt_sec = _finite("dt_sec", dt_sec, positive=True)
        end_sec = _finite("step end timestamp", state.timestamp_sec + dt_sec)
        if end_sec <= state.timestamp_sec:
            raise ValueError("dt_sec must advance the vehicle timestamp")
        p = self.params
        accel = _clamp(_finite("target_accel_mps2", command.target_accel_mps2), -p.max_decel_mps2, p.max_accel_mps2)
        steer = _clamp(_finite("target_steering_rad", command.target_steering_rad), -p.max_steer_rad, p.max_steer_rad)
        return dt_sec, end_sec, accel, steer

    def _result(
        self, initial: SimVehicleState, pose: tuple[float, float, float], speed: float,
        accel: float, steer: float, end_sec: float, dt_sec: float,
    ) -> SimVehicleState:
        max_steer = self.params.max_steer_rad
        if speed <= _STANDSTILL_MPS and accel <= 0.0:
            speed, accel = 0.0, 0.0
        if speed >= self.params.max_speed_mps and accel > 0.0:
            accel = 0.0
        _, curvature = self._geometry(steer)
        return SimVehicleState(
            x_m=pose[0], y_m=pose[1], yaw_rad=remainder(pose[2], tau), speed_mps=speed,
            accel_mps2=accel, steering_angle_rad=steer,
            steering_rate_rad_s=(steer - _clamp(initial.steering_angle_rad, -max_steer, max_steer)) / dt_sec,
            yaw_rate_rad_s=speed * curvature, timestamp_sec=end_sec,
        )


class SimpleReferenceKinematicModel(KinematicVehicleModel):
    """Apply saturated targets instantly and integrate constant-steer arcs exactly."""

    def reset(self) -> None:
        """The ideal model retains no history across steps."""

    def step(self, state: SimVehicleState, command: SimControlCommand, dt_sec: float) -> SimVehicleState:
        dt_sec, end_sec, accel, steer = self._step_inputs(state, command, dt_sec)
        max_speed = self.params.max_speed_mps
        speed = min(state.speed_mps, max_speed)
        if speed <= _STANDSTILL_MPS and accel <= 0.0:
            speed = 0.0
        ramp_sec = dt_sec
        if accel > 0.0:
            ramp_sec = min(dt_sec, (max_speed - speed) / accel)
        elif accel < 0.0:
            ramp_sec = min(dt_sec, -speed / accel)
        final_speed = _clamp(speed + accel * ramp_sec, 0.0, max_speed)
        distance = (speed + final_speed) * 0.5 * ramp_sec + final_speed * (dt_sec - ramp_sec)
        beta, curvature = self._geometry(steer)
        turn = curvature * distance
        half_turn = turn / 2
        chord = distance * (sin(half_turn) / half_turn) if half_turn else distance
        heading = state.yaw_rad + beta + half_turn
        pose = (state.x_m + chord * cos(heading), state.y_m + chord * sin(heading), state.yaw_rad + turn)
        return self._result(state, pose, final_speed, accel, steer, end_sec, dt_sec)


class _TransportDelay:
    """Zero-order hold with timestamped changes and exact within-step release."""

    def __init__(self, delay_sec: float) -> None:
        self.delay_sec = delay_sec
        self.target = 0.0
        self.pending: deque[tuple[float, float]] = deque()

    def submit(self, time_sec: float, target: float) -> None:
        previous = self.pending[-1][1] if self.pending else self.target
        if target != previous:
            self.pending.append((time_sec + self.delay_sec, target))

    def release(self, time_sec: float) -> None:
        while self.pending and self.pending[0][0] <= time_sec:
            _, self.target = self.pending.popleft()

    @property
    def next_release_sec(self) -> float:
        return self.pending[0][0] if self.pending else inf


class KinematicBicycleModel(KinematicVehicleModel):
    """Integrate center pose with RK4 using the actuator values at each stage.

    Each input channel has an independent transport delay. The lag and
    rate-limited steering response are solved within each held-target segment.
    Initial actuator values come from the first state's steering and acceleration.
    The reported steering rate is the change in steering over the physics step.
    """

    def __init__(self, params: VehicleParameters | None = None) -> None:
        super().__init__(params)
        self.reset()

    def reset(self) -> None:
        self._steering_delay = _TransportDelay(self.params.steering_delay_sec)
        self._accel_delay = _TransportDelay(self.params.accel_delay_sec)
        self._actuators: tuple[float, float] | None = None
        self._previous_step_start: float | None = None

    def _steering_at(self, initial: float, target: float, elapsed: float) -> float:
        rate = self.params.max_steer_rate_rad_s
        tau_sec = self.params.steering_tau_sec
        error = target - initial
        linear_sec = max(0.0, abs(error) / rate - tau_sec)
        if elapsed <= linear_sec or tau_sec == 0.0:
            return initial + copysign(min(abs(error), rate * elapsed), error)
        at_transition = initial + copysign(rate * linear_sec, error)
        return at_transition + (target - at_transition) * -expm1(-(elapsed - linear_sec) / tau_sec)

    def _pose_rate(self, yaw: float, speed: float, steering: float) -> tuple[float, float, float]:
        beta, curvature = self._geometry(steering)
        return speed * cos(yaw + beta), speed * sin(yaw + beta), speed * curvature

    def _integrate_segment(
        self, pose: tuple[float, float, float], speed: float, steer: float, accel: float, dt: float,
    ) -> tuple[tuple[float, float, float], float, float, float]:
        target_accel = self._accel_delay.target
        target_steer = self._steering_delay.target
        accel_tau = self.params.accel_tau_sec
        max_speed = self.params.max_speed_mps
        if not accel_tau:
            accel = target_accel
        if speed <= _STANDSTILL_MPS and accel <= 0.0:
            speed = 0.0

        def speed_change(elapsed: float) -> float:
            if not accel_tau:
                return target_accel * elapsed
            lag_sec = min(elapsed, accel_tau * -expm1(-elapsed / accel_tau))
            return accel * lag_sec + target_accel * (elapsed - lag_sec)

        # Split the velocity integral at any acceleration sign change so a speed
        # clamp discards only acceleration that acted while the bound was active.
        opposite_signs = accel < 0.0 < target_accel or target_accel < 0.0 < accel
        reversal = accel_tau * log1p(abs(accel / target_accel)) if accel_tau and opposite_signs else inf
        change_at_reversal = speed_change(reversal) if reversal < dt else 0.0

        def speed_at(elapsed: float) -> float:
            change = speed_change(elapsed)
            if elapsed > reversal:
                at_reversal = _clamp(speed + change_at_reversal, 0.0, max_speed)
                return _clamp(at_reversal + (change - change_at_reversal), 0.0, max_speed)
            return _clamp(speed + change, 0.0, max_speed)

        half = dt * 0.5
        mid_steer = self._steering_at(steer, target_steer, half)
        end_steer = self._steering_at(steer, target_steer, dt)
        mid_speed, end_speed = speed_at(half), speed_at(dt)
        end_accel = accel + (target_accel - accel) * -expm1(-dt / accel_tau) if accel_tau else target_accel
        x, y, yaw = pose
        x1, y1, yaw1 = self._pose_rate(yaw, speed, steer)
        x2, y2, yaw2 = self._pose_rate(yaw + half * yaw1, mid_speed, mid_steer)
        x3, y3, yaw3 = self._pose_rate(yaw + half * yaw2, mid_speed, mid_steer)
        x4, y4, yaw4 = self._pose_rate(yaw + dt * yaw3, end_speed, end_steer)
        sixth = dt / 6
        return (
            (x + sixth * (x1 + 2 * (x2 + x3) + x4),
             y + sixth * (y1 + 2 * (y2 + y3) + y4),
             yaw + sixth * (yaw1 + 2 * (yaw2 + yaw3) + yaw4)),
            end_speed, end_steer, end_accel,
        )

    def step(self, state: SimVehicleState, command: SimControlCommand, dt_sec: float) -> SimVehicleState:
        dt_sec, end_sec, target_accel, target_steer = self._step_inputs(state, command, dt_sec)
        start = state.timestamp_sec
        if self._previous_step_start is not None and start < self._previous_step_start:
            raise ValueError("vehicle timestamps must advance chronologically; reset before a new run")
        p = self.params
        if self._actuators is None:
            self._steering_delay.target = _clamp(state.steering_angle_rad, -p.max_steer_rad, p.max_steer_rad)
            self._accel_delay.target = _clamp(state.accel_mps2, -p.max_decel_mps2, p.max_accel_mps2)
            self._actuators = (self._steering_delay.target, self._accel_delay.target)

        self._steering_delay.submit(start, target_steer)
        self._accel_delay.submit(start, target_accel)
        pose = (state.x_m, state.y_m, state.yaw_rad)
        speed = min(state.speed_mps, p.max_speed_mps)
        steer, accel = self._actuators
        time = start
        while time < end_sec:
            self._steering_delay.release(time)
            self._accel_delay.release(time)
            next_time = min(end_sec, self._steering_delay.next_release_sec, self._accel_delay.next_release_sec)
            duration = dt_sec if time == start and next_time == end_sec else next_time - time
            pose, speed, steer, accel = self._integrate_segment(pose, speed, steer, accel, duration)
            time = next_time

        result = self._result(state, pose, speed, accel, steer, end_sec, dt_sec)
        self._actuators = (steer, accel)
        self._previous_step_start = start
        return result


def _trajectory(
    model: KinematicVehicleModel, state: SimVehicleState, steps: int, dt_sec: float,
    accel: float = 0.0, steer: float = 0.0,
) -> Iterator[SimVehicleState]:
    command = SimControlCommand(accel, steer, state.timestamp_sec, None, "analytical_validation", "validation", "dynamics")
    for _ in range(steps):
        state = model.step(state, command, dt_sec)
        yield state


def _ramp(
    model: KinematicVehicleModel, state: SimVehicleState, duration: float, accel: float,
) -> tuple[SimVehicleState, ...]:
    steps = min(2000, ceil(duration / 0.02))
    return tuple(_trajectory(model, state, steps, duration / steps, accel=accel))


def _validate_model(model: KinematicVehicleModel) -> dict[str, Any]:
    p = model.params
    dt = 0.02
    stopped = SimVehicleState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    speed, steer = min(8.0, p.max_speed_mps / 2), min(0.25, p.max_steer_rad)
    moving = replace(stopped, speed_mps=speed)
    turning = replace(moving, steering_angle_rad=steer)

    model.reset()
    stationary = tuple(_trajectory(model, stopped, 100, dt))
    model.reset()
    straight = deque(_trajectory(model, moving, 250, dt), maxlen=1).pop()

    beta = atan(tan(steer) / 2)
    radius = p.wheelbase_m / (tan(steer) * cos(beta))
    center_x, center_y = -radius * sin(beta), radius * cos(beta)
    period = tau * radius / speed
    model.reset()
    circle = tuple(_trajectory(model, turning, 500, period / 500, steer=steer))
    radii = [hypot(sample.x_m - center_x, sample.y_m - center_y) for sample in circle]

    model.reset()
    accel_duration = p.max_speed_mps / p.max_accel_mps2 + p.accel_delay_sec + p.accel_tau_sec + dt
    ramp_up = _ramp(model, stopped, accel_duration, p.max_accel_mps2)
    reversal_sec = p.accel_tau_sec * log1p(p.max_accel_mps2 / p.max_decel_mps2)
    brake_duration = p.max_speed_mps / p.max_decel_mps2 + p.accel_delay_sec + reversal_sec + p.accel_tau_sec + dt
    ramp_down = (ramp_up[-1], *_ramp(model, ramp_up[-1], brake_duration, -p.max_decel_mps2))
    braking_speed_increases = (after.speed_mps - before.speed_mps for before, after in pairwise(ramp_down))

    model.reset()
    braking = tuple(_trajectory(model, stopped, 250, dt, accel=-p.max_decel_mps2, steer=-steer))

    reset_model = type(model)(replace(p, steering_delay_sec=0.06, accel_delay_sec=0.08))
    baseline = tuple(_trajectory(reset_model, stopped, 25, dt, accel=p.max_accel_mps2, steer=steer))
    next(_trajectory(reset_model, baseline[-1], 1, dt, accel=-p.max_decel_mps2, steer=-steer))
    reset_model.reset()
    replayed = _trajectory(reset_model, stopped, 25, dt, accel=p.max_accel_mps2, steer=steer)
    bit_exact = all(before.to_json() == after.to_json() for before, after in zip(baseline, replayed, strict=True))

    long_steps = 10_000
    max_radius_error = max_heading = max_speed_error = max_speed = 0.0
    model.reset()
    for sample in _trajectory(model, turning, long_steps, dt, steer=steer):
        sample_radius = hypot(sample.x_m - center_x, sample.y_m - center_y)
        max_radius_error = max(max_radius_error, abs(sample_radius - radius))
        max_heading = max(max_heading, abs(sample.yaw_rad))
        max_speed_error = max(max_speed_error, abs(sample.speed_mps - speed))
        max_speed = max(max_speed, sample.speed_mps)
    model.reset()
    for sample in _trajectory(model, moving, long_steps, dt):
        max_heading = max(max_heading, abs(sample.yaw_rad))
        max_speed_error = max(max_speed_error, abs(sample.speed_mps - speed))
        max_speed = max(max_speed, sample.speed_mps)
    straight_error = hypot(sample.x_m - speed * long_steps * dt, sample.y_m)

    return {
        "stationary": {
            "position_drift_m": max(hypot(s.x_m, s.y_m) for s in stationary),
            "yaw_drift_rad": max(abs(s.yaw_rad) for s in stationary),
            "final_speed_mps": stationary[-1].speed_mps,
        },
        "straight": {
            "expected_displacement_m": speed * 250 * dt,
            "measured_displacement_m": hypot(straight.x_m, straight.y_m),
            "displacement_error_m": hypot(straight.x_m - speed * 250 * dt, straight.y_m),
        },
        "constant_radius": {
            "analytical_radius_m": radius,
            "measured_radius_m": sum(radii) / len(radii),
            "max_radius_error_m": max(abs(r - radius) for r in radii),
            "closure_error_m": hypot(circle[-1].x_m, circle[-1].y_m),
            "heading_closure_error_rad": abs(circle[-1].yaw_rad),
        },
        "accel_decel_ramp": {
            "target_speed_mps": p.max_speed_mps,
            "reached_speed_mps": ramp_up[-1].speed_mps,
            "final_speed_mps": ramp_down[-1].speed_mps,
            "minimum_braking_speed_mps": min(s.speed_mps for s in ramp_down),
            "max_braking_speed_increase_mps": max(0.0, max(braking_speed_increases)),
        },
        "standstill_braking": {
            "position_drift_m": max(hypot(s.x_m, s.y_m) for s in braking),
            "yaw_drift_rad": max(abs(s.yaw_rad) for s in braking),
            "max_speed_mps": max(s.speed_mps for s in braking),
            "max_abs_yaw_rate_rad_s": max(abs(s.yaw_rate_rad_s) for s in braking),
        },
        "reset_determinism": {"bit_exact": bit_exact, "compared_steps": len(baseline)},
        "long_duration": {
            "steps_per_trajectory": long_steps,
            "duration_sec": long_steps * dt,
            "finite": all(map(isfinite, (max_radius_error, max_heading, max_speed_error, max_speed, straight_error))),
            "max_radius_error_m": max_radius_error,
            "straight_displacement_error_m": straight_error,
            "max_abs_heading_rad": max_heading,
            "max_speed_mps": max_speed,
            "max_speed_error_mps": max_speed_error,
        },
    }


def run_vehicle_model_validation(params: VehicleParameters | None = None) -> dict[str, Any]:
    """Run seven analytical comparisons per model using synthetic SI inputs."""
    return {
        "simple_reference": _validate_model(SimpleReferenceKinematicModel(params)),
        "kinematic_bicycle": _validate_model(KinematicBicycleModel(params)),
    }
