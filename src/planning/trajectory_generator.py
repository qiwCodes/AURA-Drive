"""Frenet-frame polynomial lattice trajectory candidate generator (Workstream F).

Generates smooth, kinematically continuous, deterministic simulated trajectory candidates
with explicit speed profiles and fallback stop/hold candidates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from src.contracts.planning import (
    BehaviorState,
    RouteIntent,
    SimEgoState,
    TrajectoryPoint,
    VehicleDimensions,
)
from src.planning.behavior import BehaviorDecision
from src.planning.reference_path import ReferencePath


@dataclass(frozen=True)
class LatticeConfig:
    horizon_sec: float = 4.0
    dt_sec: float = 0.20
    lateral_offsets_m: tuple[float, ...] = (-1.4, -0.7, 0.0, 0.7, 1.4)
    lateral_durations_sec: tuple[float, ...] = (2.5, 4.0)
    speed_scale_factors: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25, 0.0)
    max_accel_mps2: float = 2.5
    max_comfort_decel_mps2: float = 3.0
    max_emergency_decel_mps2: float = 5.5
    fallback_decel_mps2: float = 4.0
    max_jerk_mps3: float = 4.5
    fallback_max_jerk_mps3: float = 12.0


@dataclass(frozen=True)
class RawCandidate:
    candidate_id: str
    family: str
    target_lateral_offset_m: float
    target_speed_mps: float
    points: tuple[TrajectoryPoint, ...]
    speed_profile_mps: tuple[float, ...]
    is_fallback: bool
    assumptions: dict[str, object]
    # Packed in trajectory-point order, with continuous yaw for the sweep.
    _arrays: tuple[np.ndarray, ...] | None = None


def _quintic_lateral_coeffs(d0: float, d0_dot: float, d0_ddot: float, dT: float, T: float) -> np.ndarray:
    """Solve 5th-order polynomial d(t) with d(0)=d0, d'(0)=d0_dot, d''(0)=d0_ddot, d(T)=dT, d'(T)=0, d''(T)=0."""
    a0 = d0
    a1 = d0_dot
    a2 = 0.5 * d0_ddot
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    T5 = T4 * T
    b0 = dT - (a0 + a1 * T + a2 * T2)
    b1 = -(a1 + 2.0 * a2 * T)
    b2 = -2.0 * a2
    mat = np.array(
        [
            [T3, T4, T5],
            [3.0 * T2, 4.0 * T3, 5.0 * T4],
            [6.0 * T, 12.0 * T2, 20.0 * T3],
        ],
        dtype=np.float64,
    )
    a3, a4, a5 = np.linalg.solve(mat, np.array([b0, b1, b2], dtype=np.float64))
    return np.array([a0, a1, a2, a3, a4, a5], dtype=np.float64)


def _eval_quintic(coeffs: np.ndarray, t: np.ndarray, T: float) -> np.ndarray:
    tc = np.minimum(t, T)
    a0, a1, a2, a3, a4, a5 = coeffs
    return a0 + tc * (a1 + tc * (a2 + tc * (a3 + tc * (a4 + tc * a5))))


def _build_longitudinal_profile(
    v0: float,
    a0: float,
    v_target: float,
    ts: np.ndarray,
    dt: float,
    max_accel: float,
    max_decel: float,
    max_jerk: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate smooth continuous (s_rel, v, a, jerk) longitudinal speed profile."""
    n = len(ts)
    s_rel = np.zeros(n, dtype=np.float64)
    v = np.zeros(n, dtype=np.float64)
    a = np.zeros(n, dtype=np.float64)
    j = np.zeros(n, dtype=np.float64)

    v[0] = max(0.0, v0)
    a[0] = a0
    kp = 0.9 if v_target >= v[0] else 1.2
    max_da = max_jerk * dt

    for i in range(1, n):
        v_prev, a_prev = float(v[i - 1]), float(a[i - 1])
        if v_prev == 0.0 and a_prev == 0.0 and v_target == 0.0:
            s_rel[i:] = s_rel[i - 1]
            break
        a_cmd = -max_decel if v_target == 0.0 and v_prev > 0.0 else kp * (v_target - v_prev)
        a_cmd = min(max_accel, max(-max_decel, a_cmd))
        a_cur = min(a_prev + max_da, max(a_prev - max_da, a_cmd))

        # Reserve exactly the speed change needed to ramp the next acceleration to zero.
        # The trapezoidal integrator uses one last, possibly smaller, jerk step for the release.
        direction = -1.0 if a_cur < 0.0 else 1.0
        gap = direction * (v_target - v_prev)
        if a_cur < 0.0 and gap < 0.0:
            gap = v_prev  # Already below target, but still protect the standstill boundary.
        if gap >= 0.0 and abs(a_cur) > 1e-12:
            def speed_needed(magnitude: float) -> float:
                steps = int(magnitude / max_da)
                remainder = magnitude - steps * max_da
                release = 0.5 * dt * (steps * (magnitude + remainder) + remainder)
                return 0.5 * dt * (direction * a_prev + magnitude) + release

            upper = abs(a_cur)
            if speed_needed(upper) > gap + 1e-12:
                lower = max(0.0, direction * a_prev - max_da)
                for _ in range(36):
                    mid = 0.5 * (lower + upper)
                    if speed_needed(mid) > gap:
                        upper = mid
                    else:
                        lower = mid
                a_cur = direction * lower

        v_cur = max(0.0, v_prev + 0.5 * (a_prev + a_cur) * dt)
        if v_cur < 1e-8:
            v_cur = 0.0
        j[i] = (a_cur - a_prev) / dt
        s_rel[i] = s_rel[i - 1] + 0.5 * (v_prev + v_cur) * dt
        v[i] = v_cur
        a[i] = a_cur
    return s_rel, v, a, j


def _stopping_time_sec(ego: SimEgoState, decel: float, jerk: float) -> float:
    ramp_in = abs(ego.accel_mps2 + decel) / jerk
    ramp_out = decel / jerk
    speed_before_hold = ego.speed_mps + 0.5 * (ego.accel_mps2 - decel) * ramp_in
    hold = max(0.0, speed_before_hold - 0.5 * decel * ramp_out) / decel
    return ramp_in + hold + ramp_out


def _assemble_candidate(
    candidate_id: str,
    family: str,
    ref_path: ReferencePath,
    s0: float,
    d_arr: np.ndarray,
    s_rel: np.ndarray,
    v_arr: np.ndarray,
    a_arr: np.ndarray,
    j_arr: np.ndarray,
    ts: np.ndarray,
    target_d: float,
    target_v: float,
    is_fallback: bool,
    assumptions: dict[str, object],
    initial_yaw: float,
    pre_ref: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> RawCandidate:
    n = len(ts)
    stationary = (v_arr[1:] <= 0.05) & (v_arr[:-1] <= 0.05)
    if n > 1:
        knot_indices = np.arange(1, n, dtype=np.intp)
        indices = np.empty(n, dtype=np.intp)
        indices[0] = 0
        if stationary.any():
            indices[1:] = np.where(stationary, 0, knot_indices)
            np.maximum.accumulate(indices, out=indices)
            d_arr = d_arr[indices]
    if pre_ref is not None:
        s_arr, rx, ry, sin_ryaw, cos_ryaw = pre_ref
        xs = rx - d_arr * sin_ryaw
        ys = ry + d_arr * cos_ryaw
    else:
        s_arr = np.minimum(ref_path.total_length_m, s0 + s_rel)
        xs, ys, _, _ = ref_path.frenet_to_cartesian(s_arr, d_arr)

    if n > 1:
        dx = xs[1:] - xs[:-1]
        dy = ys[1:] - ys[:-1]
        steps = np.hypot(dx, dy)
        step_budget = s_rel[1:] - s_rel[:-1]
        if (steps > step_budget + 1e-9).any():
            # Outer arcs and lateral motion consume part of the Cartesian distance integrated from v(t).
            # Resample the geometric path at that distance budget to keep the speed and braking profiles consistent.
            distance = np.empty(n, dtype=np.float64)
            distance[0] = 0.0
            np.cumsum(steps, out=distance[1:])
            budget = s_rel
            if (stationary & (step_budget > 0.0)).any():
                budget = np.empty_like(distance)
                budget[0] = 0.0
                np.cumsum(np.where(stationary, 0.0, step_budget), out=budget[1:])
            xs, ys, s_arr, d_arr = (np.interp(budget, distance, values) for values in (xs, ys, s_arr, d_arr))
            dx = xs[1:] - xs[:-1]
            dy = ys[1:] - ys[:-1]
            steps = np.hypot(dx, dy)
        moving = (steps > 1e-4) & ~stationary
        incoming = np.arctan2(dy, dx)
        measured_yaws = np.empty(n, dtype=np.float64)
        measured_yaws[0] = initial_yaw
        measured_yaws[-1] = incoming[-1]
        # Center the derivative at each moving knot to avoid heading lag on a replanned curve.
        centered = np.arctan2(dy[:-1] + dy[1:], dx[:-1] + dx[1:])
        measured_yaws[1:-1] = np.where(moving[:-1] & moving[1:], centered, incoming[:-1])
        indices[1:] = np.where(moving, knot_indices, 0)
        np.maximum.accumulate(indices, out=indices)
        yaws = measured_yaws[indices]
        # Fast inline unwrap (avoids np.unwrap Python wrapper overhead)
        dy_raw = yaws[1:] - yaws[:-1]
        dy_wrap = (dy_raw + math.pi) % (2.0 * math.pi) - math.pi
        unwrapped = np.empty(n, dtype=np.float64)
        unwrapped[0] = yaws[0]
        unwrapped[1:] = yaws[0] + dy_wrap.cumsum()
        ds = np.empty(n, dtype=np.float64)
        dyaw = np.empty(n, dtype=np.float64)
        ds[0] = max(1e-3, float(steps[0]))
        dyaw[0] = unwrapped[1] - unwrapped[0]
        ds[-1] = max(1e-3, float(steps[-1]))
        dyaw[-1] = unwrapped[-1] - unwrapped[-2]
        if n > 2:
            ds[1:-1] = np.maximum(1e-3, np.hypot(xs[2:] - xs[:-2], ys[2:] - ys[:-2]))
            dyaw[1:-1] = unwrapped[2:] - unwrapped[:-2]
        kappas = np.where(v_arr > 0.15, dyaw / ds, 0.0)
    else:
        yaws = np.full(n, initial_yaw, dtype=np.float64)
        unwrapped = yaws
        kappas = np.zeros(n, dtype=np.float64)

    ts_l = ts.tolist()
    s_l = s_arr.tolist()
    d_l = d_arr.tolist()
    x_l = xs.tolist()
    y_l = ys.tolist()
    yaw_l = yaws.tolist()
    k_l = kappas.tolist()
    v_l = v_arr.tolist()
    a_l = a_arr.tolist()
    j_l = j_arr.tolist()
    pts = tuple(
        TrajectoryPoint(ts_l[i], s_l[i], d_l[i], x_l[i], y_l[i], yaw_l[i], k_l[i], v_l[i], a_l[i], j_l[i])
        for i in range(n)
    )
    return RawCandidate(
        candidate_id=candidate_id,
        family=family,
        target_lateral_offset_m=float(target_d),
        target_speed_mps=float(target_v),
        points=pts,
        speed_profile_mps=tuple(v_l),
        is_fallback=is_fallback,
        assumptions=assumptions,
        _arrays=(ts, s_arr, d_arr, xs, ys, unwrapped, kappas, v_arr, a_arr, j_arr),
    )


class LatticeTrajectoryGenerator:
    """Deterministic Frenet-frame quintic lattice trajectory candidate generator."""

    def __init__(self, config: LatticeConfig | None = None) -> None:
        self.config = config or LatticeConfig()

    _family = "lattice_frenet"
    _planner = "frenet_quintic_lattice"
    _id_prefix = "lat"

    def _lateral_targets(self, route: RouteIntent, vehicle: VehicleDimensions) -> list[tuple[float, float]]:
        max_d = max(0.0, route.corridor_half_width_m - 0.5 * vehicle.width_m - 0.10)
        offsets = sorted({round(min(max_d, max(-max_d, off)), 3) for off in self.config.lateral_offsets_m} | {0.0})
        return [(offset, duration) for offset in offsets for duration in self.config.lateral_durations_sec]

    def _stop_horizon(self, ego: SimEgoState, decel: float) -> float:
        cfg = self.config
        required = _stopping_time_sec(ego, decel, cfg.fallback_max_jerk_mps3) + 0.6
        return math.ceil(max(cfg.horizon_sec, required) / cfg.dt_sec - 1e-9) * cfg.dt_sec

    def fallback_horizon_sec(self, ego: SimEgoState, decel_mps2: float) -> float:
        return self._stop_horizon(ego, decel_mps2)

    def _time_grid(self, horizon: float) -> np.ndarray:
        dt = self.config.dt_sec
        return np.arange(int(round(horizon / dt)) + 1, dtype=np.float64) * dt

    def generate(
        self,
        ego: SimEgoState,
        route: RouteIntent,
        ref_path: ReferencePath,
        behavior: BehaviorDecision,
        vehicle: VehicleDimensions,
    ) -> list[RawCandidate]:
        cfg = self.config
        if behavior.state == BehaviorState.HOLD:
            hold = self.generate_fallback_stop(ego, ref_path)
            return [replace(hold, candidate_id="cand_hold_0", family="fallback_hold")]

        s0, d0, ryaw0, _ = ref_path.project_xy_to_frenet(ego.x_m, ego.y_m)
        d0_dot = ego.speed_mps * math.sin(ego.yaw_rad - ryaw0)
        stopping = behavior.state == BehaviorState.STOP_CANDIDATE
        decel_lim = cfg.max_emergency_decel_mps2 if stopping else cfg.max_comfort_decel_mps2
        jerk_lim = cfg.fallback_max_jerk_mps3 if stopping else cfg.max_jerk_mps3
        ts = self._time_grid(self._stop_horizon(ego, decel_lim) if stopping else cfg.horizon_sec)
        v_ref = max(0.0, behavior.target_speed_mps)
        speed_targets = [0.0] if stopping else sorted({v_ref * sf for sf in cfg.speed_scale_factors}, reverse=True)
        # Share the longitudinal profile and reference samples across every lateral branch.
        longitudinal_profiles = []
        for v_target in speed_targets:
            s_rel, v_arr, a_arr, j_arr = _build_longitudinal_profile(
                ego.speed_mps, ego.accel_mps2, v_target, ts, cfg.dt_sec, cfg.max_accel_mps2, decel_lim, jerk_lim,
            )
            s_arr = np.minimum(ref_path.total_length_m, s0 + s_rel)
            rx, ry, ryaw, _ = ref_path.sample_at_s(s_arr)
            pre_ref = (s_arr, rx, ry, np.sin(ryaw), np.cos(ryaw))
            longitudinal_profiles.append((v_target, s_rel, v_arr, a_arr, j_arr, pre_ref))

        candidates: list[RawCandidate] = []
        for d_target, duration in self._lateral_targets(route, vehicle):
            coeffs = _quintic_lateral_coeffs(d0, d0_dot, 0.0, d_target, duration)
            d_arr = _eval_quintic(coeffs, ts, duration)
            for v_target, s_rel, v_arr, a_arr, j_arr, pre_ref in longitudinal_profiles:
                index = len(candidates)
                candidates.append(_assemble_candidate(
                    f"{self._id_prefix}_{index:02d}_d{d_target:+.1f}_T{duration:.1f}_v{v_target:.1f}",
                    self._family, ref_path, s0, d_arr, s_rel, v_arr, a_arr, j_arr, ts, d_target, v_target,
                    is_fallback=stopping,
                    assumptions={"planner": self._planner, "T_lat_sec": duration,
                                 "behavior_state": behavior.state.value, "simulation_only": True},
                    initial_yaw=ego.yaw_rad, pre_ref=pre_ref,
                ))

        return candidates

    def generate_fallback_stop(
        self,
        ego: SimEgoState,
        ref_path: ReferencePath,
        *,
        decel_mps2: float | None = None,
    ) -> RawCandidate:
        """Generate an explicit deterministic in-lane deceleration-to-stop fallback candidate."""
        cfg = self.config
        d_lim = decel_mps2 if decel_mps2 is not None else cfg.fallback_decel_mps2
        ts = self._time_grid(self._stop_horizon(ego, d_lim))
        s0, d0, ryaw0, curvature = ref_path.project_xy_to_frenet(ego.x_m, ego.y_m)
        dyaw0 = math.atan2(math.sin(ego.yaw_rad - ryaw0), math.cos(ego.yaw_rad - ryaw0))
        s_rel, v_arr, a_arr, j_arr = _build_longitudinal_profile(
            ego.speed_mps, ego.accel_mps2, 0.0, ts, cfg.dt_sec, cfg.max_accel_mps2, d_lim, cfg.fallback_max_jerk_mps3,
        )
        # Tie lateral motion to distance so a braking ego can preserve its heading as it stops.
        alignment_distance = max(1.0, 3.0 * ego.speed_mps)
        slope = (1.0 - curvature * d0) * math.sin(dyaw0) / max(0.25, math.cos(dyaw0))
        coeffs = _quintic_lateral_coeffs(d0, slope, 0.0, d0, alignment_distance)
        d_arr = _eval_quintic(coeffs, s_rel, alignment_distance)
        return _assemble_candidate(
            "fallback_stop_in_lane",
            "fallback_stop",
            ref_path,
            s0,
            d_arr,
            s_rel,
            v_arr,
            a_arr,
            j_arr,
            ts,
            d0,
            0.0,
            is_fallback=True,
            assumptions={"planner": "deterministic_fallback_stop", "decel_mps2": d_lim, "simulation_only": True},
            initial_yaw=ego.yaw_rad,
        )
