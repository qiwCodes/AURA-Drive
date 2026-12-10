"""Hard feasibility checks, swept-footprint SAT collision evaluation, TTC, and explainable ranking (Workstream G).

Strict separation of hard constraints and soft cost ranking:
- Hard kinematic, corridor, occupancy, unknown-space, and swept-footprint collision checks execute FIRST.
- Cost weights can NEVER override a hard rejection.
- TTC is computed ONLY when valid metric relative geometry and non-UNKNOWN metric velocity exist.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from src.contracts.planning import (
    CandidateCostBreakdown,
    CollisionCheckResult,
    RouteIntent,
    SimEgoState,
    SpatialEvidenceState,
    TrajectoryCandidate,
    TrajectoryPoint,
    VehicleDimensions,
    VelocityProvenance,
)
from src.planning.behavior import BehaviorDecision
from src.planning.occupancy import NEW_UNKNOWN_BIT, STATIC_OCCUPIED_BIT, STATE_TO_CODE, OccupancyGrid2D
from src.planning.reference_path import ReferencePath
from src.planning.trajectory_generator import RawCandidate
from src.prediction.motion_models import (
    MotionHypothesisType,
    PredictedObjectTrajectory,
    _bounded_growth_rates,
    _prediction_pose_arrays,
)


@dataclass(frozen=True)
class FeasibilityConfig:
    max_speed_mps: float = 16.0
    max_accel_mps2: float = 2.6
    max_comfort_decel_mps2: float = 3.2
    max_emergency_decel_mps2: float = 5.8
    max_lateral_accel_mps2: float = 3.0
    max_jerk_mps3: float = 4.5
    fallback_max_jerk_mps3: float = 12.0
    collision_substep_m: float = 0.45
    footprint_safety_buffer_m: float = 0.20
    unknown_space_stopping_margin_m: float = 2.5
    allow_observed_semantic_road_cautious: bool = True

    @property
    def semantic_road_speed_cap_mps(self) -> float:
        return 5.0 if self.allow_observed_semantic_road_cautious else 0.8


@dataclass(frozen=True)
class CostWeights:
    reference_deviation: float = 1.1
    progress: float = 3.2
    smoothness: float = 1.0
    clearance: float = 1.4
    accel_jerk: float = 0.7
    behavior_consistency: float = 0.8
    unknown_space_proximity: float = 1.8


def _obb_sat_distance(
    c1: np.ndarray,
    yaw1: float,
    hl1: float,
    hw1: float,
    c2: np.ndarray,
    yaw2: float,
    hl2: float,
    hw2: float,
) -> float:
    """Fast 2D Oriented Bounding Box SAT signed clearance (<= 0 means overlap/collision)."""
    dx = float(c2[0] - c1[0])
    dy = float(c2[1] - c1[1])
    # Coarse bounding-circle reject
    r_sum = math.hypot(hl1, hw1) + math.hypot(hl2, hw2)
    center_dist = math.hypot(dx, dy)
    if center_dist > r_sum + 8.0:
        return center_dist - r_sum

    c1_cos, c1_sin = math.cos(yaw1), math.sin(yaw1)
    c2_cos, c2_sin = math.cos(yaw2), math.sin(yaw2)
    axes = (
        (c1_cos, c1_sin),
        (-c1_sin, c1_cos),
        (c2_cos, c2_sin),
        (-c2_sin, c2_cos),
    )
    u1x, u1y = c1_cos, c1_sin
    v1x, v1y = -c1_sin, c1_cos
    u2x, u2y = c2_cos, c2_sin
    v2x, v2y = -c2_sin, c2_cos

    max_sep = -1e9
    for ax, ay in axes:
        proj_d = abs(dx * ax + dy * ay)
        r1 = hl1 * abs(u1x * ax + u1y * ay) + hw1 * abs(v1x * ax + v1y * ay)
        r2 = hl2 * abs(u2x * ax + u2y * ay) + hw2 * abs(v2x * ax + v2y * ay)
        sep = proj_d - (r1 + r2)
        if sep > max_sep:
            max_sep = sep
    return max_sep


def _interpolate_swept_arrays(
    points: Sequence[TrajectoryPoint],
    max_step_m: float,
    prepacked: tuple[np.ndarray, ...] | None = None,
    *,
    ego_corner_r: float = 0.0,
    obstacle_corner_speed_mps: float = 0.0,
    max_time_step_sec: float | None = None,
    yaw_already_unwrapped: bool = False,
    time_grids: dict[tuple[str, bytes, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Subdivide by an upper bound on relative travel at the footprint corners."""
    ts, xs, ys, yaws, speeds = prepacked if prepacked is not None else tuple(
        np.fromiter((getattr(p, name) for p in points), dtype=float, count=len(points))
        for name in ("t_sec", "x_m", "y_m", "yaw_rad", "speed_mps")
    )
    if len(ts) < 2:
        return ts, xs, ys, yaws, speeds, 0.0

    yaw_steps = yaws[1:] - yaws[:-1]
    if not yaw_already_unwrapped or (np.abs(yaw_steps) > math.pi).any():
        yaws = np.unwrap(yaws)
        yaw_steps = yaws[1:] - yaws[:-1]
    dt = ts[1:] - ts[:-1]
    relative_motion = (np.hypot(xs[1:] - xs[:-1], ys[1:] - ys[:-1]) + ego_corner_r * np.abs(yaw_steps)
                       + obstacle_corner_speed_mps * dt)
    required = relative_motion / max_step_m
    if max_time_step_sec is not None:
        required = np.maximum(required, dt / max_time_step_sec)
    steps = np.maximum(1, np.ceil(required - 1e-12)).astype(np.intp)
    actual_step = float((relative_motion / steps).max())
    if (steps == 1).all():
        return ts, xs, ys, yaws, speeds, actual_step

    key = (ts.dtype.str, ts.tobytes(), steps.tobytes())
    time_grid = time_grids.get(key) if time_grids is not None else None
    if time_grid is None:
        ends = steps.cumsum()
        intervals = np.arange(steps.size).repeat(steps)
        fraction = (np.arange(ends[-1]) - (ends - steps)[intervals] + 1) / steps[intervals]
        u = np.empty(intervals.size + 1, dtype=np.float64)
        u[0] = 0.0
        np.add(intervals, fraction, out=u[1:])
        source = np.arange(ts.size)
        time_grid = u, source, np.interp(u, source, ts)
        if time_grids is not None:
            time_grids[key] = time_grid
    u, source, swept_time = time_grid
    return (swept_time, *(np.interp(u, source, values) for values in (xs, ys, yaws, speeds)), actual_step)


def _extrapolation_rates(pred: PredictedObjectTrajectory) -> tuple[float, float, float]:
    assumptions = pred.assumptions
    if pred.vx_used_mps is None or pred.vy_used_mps is None:
        speed = float(assumptions.get("unknown_velocity_bound_mps", 2.5))
        return speed, 0.0, speed
    return (0.0, float(assumptions.get("longitudinal_accel_bound_mps2", 2.0)),
            float(assumptions.get("lateral_speed_bound_mps", 0.6)))


def _prediction_corner_speed(pred: PredictedObjectTrajectory, arrays: tuple[np.ndarray, ...], horizon_sec: float) -> float:
    ts, xs, ys, yaws, rx, ry = arrays
    speed = 0.0
    if ts.size >= 2:
        radius = np.hypot(0.5 * pred.length_m + rx, 0.5 * pred.width_m + ry)
        corner_travel = (np.hypot(xs[1:] - xs[:-1], ys[1:] - ys[:-1])
                         + np.maximum(radius[:-1], radius[1:]) * np.abs(yaws[1:] - yaws[:-1])
                         + np.hypot(rx[1:] - rx[:-1], ry[1:] - ry[:-1]))
        speed = float(np.max(corner_travel / (ts[1:] - ts[:-1])))
    if horizon_sec > ts[-1]:
        lon_rate, accel, lat_rate = _extrapolation_rates(pred)
        age = horizon_sec + float(pred.assumptions.get("observation_age_sec", 0.0))
        center_speed = (math.hypot(pred.vx_used_mps, pred.vy_used_mps)
                        if pred.vx_used_mps is not None and pred.vy_used_mps is not None else 0.0)
        speed = max(speed, center_speed + math.hypot(lon_rate + accel * age, lat_rate))
    return speed


def compute_metric_ttc(
    ego: SimEgoState,
    vehicle: VehicleDimensions,
    predictions: Sequence[PredictedObjectTrajectory],
) -> tuple[float | None, str]:
    """Compute longitudinal TTC and preserve incomplete-motion status for in-corridor actors."""
    any_metric_vel = False
    incomplete = False
    min_ttc: float | None = None
    c, s = math.cos(ego.yaw_rad), math.sin(ego.yaw_rad)
    for pred in predictions:
        if not pred.poses:
            continue
        p0 = pred.poses[0]
        dx, dy = p0.x_m - ego.x_m, p0.y_m - ego.y_m
        rel_x, rel_y = dx * c + dy * s, -dx * s + dy * c
        half_l, half_w = 0.5 * pred.length_m + p0.radius_x_m, 0.5 * pred.width_m + p0.radius_y_m
        relative_yaw = p0.yaw_rad - ego.yaw_rad
        cr, sr = abs(math.cos(relative_yaw)), abs(math.sin(relative_yaw))
        obs_lon_half, obs_lat_half = half_l * cr + half_w * sr, half_l * sr + half_w * cr
        relevant = rel_x + obs_lon_half > 0.0 and abs(rel_y) <= 0.5 * vehicle.width_m + obs_lat_half + 0.6
        if pred.velocity_provenance == VelocityProvenance.UNKNOWN or pred.vx_used_mps is None or pred.vy_used_mps is None:
            incomplete |= relevant
            continue
        any_metric_vel = True
        if not relevant:
            continue
        gap = max(0.0, rel_x - 0.5 * (vehicle.length_m + pred.length_m))
        closing_speed = ego.speed_mps - (pred.vx_used_mps * c + pred.vy_used_mps * s)
        if closing_speed > 0.15:
            ttc = gap / closing_speed
            min_ttc = ttc if min_ttc is None else min(ttc, min_ttc)

    if min_ttc is not None:
        return round(min_ttc, 3), "computed_incomplete_corridor_metric_motion" if incomplete else "computed_valid_metric_sim"
    if incomplete:
        return None, "unavailable_missing_corridor_metric_motion"
    return None, "no_closing_threat" if any_metric_vel else "unavailable_missing_metric_motion"


def _candidate_arrays(raw: RawCandidate) -> tuple[np.ndarray, ...]:
    packed = raw._arrays
    if packed is not None:
        if len(packed) == 9:
            # Existing prepacked callers supply progress through their trajectory points.
            progress = np.fromiter((p.s_m for p in raw.points), dtype=float, count=len(raw.points))
            return (packed[0], progress, *packed[1:])
        return packed
    return tuple(np.fromiter((getattr(p, name) for p in raw.points), dtype=float, count=len(raw.points))
                 for name in ("t_sec", "s_m", "d_m", "x_m", "y_m", "yaw_rad", "curvature_rad_per_m",
                              "speed_mps", "accel_mps2", "jerk_mps3"))


def _uncapped_bound_model(pred: PredictedObjectTrajectory) -> dict | None:
    if pred.hypothesis_type == MotionHypothesisType.BOUNDED_ALTERNATIVE and pred.assumptions.get("horizon_envelope_capped"):
        return pred.assumptions
    return None


def _forecast_boxes(ts: np.ndarray, pred: PredictedObjectTrajectory, pose_arrays: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    p_t, px, py, pyaw, prx, pry = pose_arrays
    ox, oy, oyaw, rx, ry = (np.interp(ts, p_t, field) for field in (px, py, pyaw, prx, pry))
    model = _uncapped_bound_model(pred)
    if model is not None:
        beyond = ts > model["certified_horizon_sec"]
        if beyond.any():
            age = ts[beyond] + model["observation_age_sec"]
            lon_rate, accel_bound, lat_rate = _bounded_growth_rates(model)
            rx[beyond] = np.maximum(rx[beyond], model["base_rx_m"] + lon_rate * age + 0.5 * accel_bound * age**2)
            ry[beyond] = np.maximum(ry[beyond], model["base_ry_m"] + lat_rate * age)
    if (ts > p_t[-1]).any():
        # Include the tail's right-hand limit at its knot for continuous collision certification.
        tail = ts >= p_t[-1]
        extra = ts[tail] - p_t[-1]
        if pred.vx_used_mps is not None and pred.vy_used_mps is not None:
            ox[tail] += pred.vx_used_mps * extra
            oy[tail] += pred.vy_used_mps * extra
        assumptions = pred.assumptions
        age = ts[tail] + float(assumptions.get("observation_age_sec", 0.0))
        lon_rate, accel, lat_rate = _extrapolation_rates(pred)
        rx[tail] = np.maximum(rx[tail], float(assumptions.get("base_rx_m", prx[0])) + lon_rate * age + 0.5 * accel * age**2)
        ry[tail] = np.maximum(ry[tail], float(assumptions.get("base_ry_m", pry[0])) + lat_rate * age)
    return ox, oy, oyaw, 0.5 * pred.length_m + rx, 0.5 * pred.width_m + ry


def _prediction_separations(
    sweep: tuple[np.ndarray, ...], pred: PredictedObjectTrajectory, pose_arrays: tuple[np.ndarray, ...],
    ego_hl: float, ego_hw: float, ego_cos: np.ndarray, ego_sin: np.ndarray,
    *, boxes: tuple[np.ndarray, ...] | None = None, actor_trig: tuple[np.ndarray, np.ndarray] | None = None,
    skip_above_m: float = math.inf,
) -> np.ndarray:
    ts, xs, ys, _, _ = sweep
    ox, oy, oyaw, obs_hl, obs_hw = boxes if boxes is not None else _forecast_boxes(ts, pred, pose_arrays)
    dx, dy = ox - xs, oy - ys
    c2, s2 = actor_trig if actor_trig is not None else (np.cos(oyaw), np.sin(oyaw))
    c12 = np.abs(ego_cos * c2 + ego_sin * s2)
    s12 = np.abs(-ego_sin * c2 + ego_cos * s2)
    sep3 = np.abs(dx * c2 + dy * s2) - (obs_hl + ego_hl * c12 + ego_hw * s12)
    sep4 = np.abs(-dx * s2 + dy * c2) - (obs_hw + ego_hl * s12 + ego_hw * c12)
    actor_axes = np.maximum(sep3, sep4)
    # The other two axes can only increase SAT clearance. Skip only above both the
    # running clearance and the largest possible refinement threshold for the batch.
    if math.isfinite(skip_above_m) and actor_axes.min() > skip_above_m:
        return np.empty(0)
    sep1 = np.abs(dx * ego_cos + dy * ego_sin) - (ego_hl + obs_hl * c12 + obs_hw * s12)
    sep2 = np.abs(-dx * ego_sin + dy * ego_cos) - (ego_hw + obs_hl * s12 + obs_hw * c12)
    return np.maximum(np.maximum(sep1, sep2), actor_axes)


def _with_forecast_knots(
    sweep: tuple[np.ndarray, ...], knots: np.ndarray, merged_times: dict[tuple[str, bytes], np.ndarray] | None = None,
) -> tuple[np.ndarray, ...]:
    ts = sweep[0]
    if ts.size < 2 or not knots.size:
        return sweep
    key = (ts.dtype.str, ts.tobytes())
    merged = merged_times.get(key) if merged_times is not None else None
    if merged is None:
        lo, hi = knots.searchsorted(ts[0], side="right"), knots.searchsorted(ts[-1])
        merged = np.union1d(ts, knots[lo:hi])
        if merged_times is not None:
            merged_times[key] = merged
    if merged.size == ts.size:
        return sweep
    return merged, *(np.interp(merged, ts, field) for field in sweep[1:])


def _subdivide_intervals(
    fields: tuple[np.ndarray, ...], indices: np.ndarray, steps: np.ndarray,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    counts = steps + 1
    offsets = counts.cumsum() - counts
    groups = np.arange(indices.size).repeat(counts)
    parent = indices[groups]
    u = (np.arange(groups.size) - offsets[groups]) / steps[groups]
    return tuple(field[parent] + u * (field[parent + 1] - field[parent]) for field in fields), offsets, groups


def _actor_interval_motion(
    ts: np.ndarray, left: np.ndarray, right: np.ndarray, boxes: tuple[np.ndarray, ...],
    pred: PredictedObjectTrajectory, forecast_end: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute actor motion once per distinct pair of adjacent sweep times."""
    ox, oy, oyaw, hl, hw = boxes
    end_t = ts[right]
    dt = end_t - ts[left]
    radius = np.hypot(hl, hw)
    actor_turn = np.maximum(radius[right], radius[left]) * np.abs(oyaw[right] - oyaw[left])
    growth_x, growth_y = np.abs(hl[right] - hl[left]), np.abs(hw[right] - hw[left])
    model = _uncapped_bound_model(pred)
    if model is not None:
        # The end-of-interval rate bounds the quadratic growth even in the last half step.
        outside_horizon = end_t > model["certified_horizon_sec"]
        lon_rate, accel_bound, lat_rate = _bounded_growth_rates(model)
        end_age = end_t[outside_horizon] + model["observation_age_sec"]
        growth_x[outside_horizon] = np.maximum(growth_x[outside_horizon], (lon_rate + accel_bound * end_age) * dt[outside_horizon])
        growth_y[outside_horizon] = np.maximum(growth_y[outside_horizon], lat_rate * dt[outside_horizon])
    tail = end_t > forecast_end
    if tail.any():
        lon_rate, accel, lat_rate = _extrapolation_rates(pred)
        end_age = end_t[tail] + float(pred.assumptions.get("observation_age_sec", 0.0))
        growth_x[tail] = np.maximum(growth_x[tail], (lon_rate + accel * end_age) * dt[tail])
        growth_y[tail] = np.maximum(growth_y[tail], lat_rate * dt[tail])
    return ox[right] - ox[left], oy[right] - oy[left], actor_turn, np.hypot(growth_x, growth_y)


def _refine_close_intervals(
    sweep: tuple[np.ndarray, ...], seps: np.ndarray, indices: np.ndarray, motion: np.ndarray,
    pred: PredictedObjectTrajectory, pose_arrays: tuple[np.ndarray, ...],
    ego_hl: float, ego_hw: float, check_budget: Callable[[], None],
) -> np.ndarray:
    """Refine uncertain SAT intervals and return the time of the first hit in each sample slot."""
    ts = sweep[0]
    endpoint_sep = np.minimum(seps[indices], seps[indices + 1])
    close = (motion > 0.0) & (endpoint_sep > 0.0) & (endpoint_sep < 0.5 * motion + 0.05)
    if not close.any():
        return ts

    near, near_motion = indices[close], motion[close]
    hit_times = ts.copy()
    for start in range(0, near.size, 128):
        check_budget()
        indices = near[start:start + 128]
        travel = near_motion[start:start + 128]
        dt = ts[indices + 1] - ts[indices]
        steps = np.ceil(np.maximum(travel / 0.02, dt / 0.005)).astype(np.intp)
        refined, offsets, groups = _subdivide_intervals(sweep, indices, steps)
        local_yaws = refined[3]
        local_seps = _prediction_separations(refined, pred, pose_arrays, ego_hl, ego_hw, np.cos(local_yaws), np.sin(local_yaws))
        local_bound = 0.5 * (travel / steps)[groups]
        certified_sep = local_seps - local_bound
        seps[indices] = np.minimum(seps[indices], np.minimum.reduceat(certified_sep, offsets))
        first_hit = np.minimum.reduceat(np.where(certified_sep <= 0.0, refined[0], np.inf), offsets)
        hit = np.isfinite(first_hit)
        hit_times[indices[hit]] = first_hit[hit]
    return hit_times


def _evaluate_actor_sweeps(
    batch_sweep: tuple[np.ndarray, ...], ends: np.ndarray, interior: np.ndarray,
    forecasts: Sequence[tuple[PredictedObjectTrajectory, tuple[np.ndarray, ...]]],
    ego_hl: float, ego_hw: float, check_budget: Callable[[], None],
) -> tuple[np.ndarray, np.ndarray, list[list[str]]]:
    """Accumulate exact actor clearance, hit time, and object order for each sweep."""
    ts, xs, ys, yaws, _ = batch_sweep
    actor_clearance = np.full(ends.size - 1, 100.0)
    actor_first_hit = np.full(ends.size - 1, np.inf)
    actor_ids: list[list[str]] = [[] for _ in range(ends.size - 1)]
    if forecasts and ts.size:
        ego_cos, ego_sin = np.cos(yaws), np.sin(yaws)
        forecast_ts, time_index = np.unique(ts, return_inverse=True)
        intervals = np.flatnonzero(interior)
        time_count = forecast_ts.size
        pairs, pair_index = np.unique(time_index[intervals] * time_count + time_index[intervals + 1], return_inverse=True)
        left, right = np.divmod(pairs, time_count)
        ego_dx, ego_dy = xs[intervals + 1] - xs[intervals], ys[intervals + 1] - ys[intervals]
        ego_turn = math.hypot(ego_hl, ego_hw) * np.abs(yaws[intervals + 1] - yaws[intervals])
        ego_motion_bound = (np.abs(ego_dx) + np.abs(ego_dy) + ego_turn).max(initial=0.0)
        nonempty = np.flatnonzero(ends[1:] > ends[:-1])
        starts = ends[nonempty]
        for pred, arr in forecasts:
            check_budget()
            unique_boxes = _forecast_boxes(forecast_ts, pred, arr)
            ox_step, oy_step, turn, growth = _actor_interval_motion(forecast_ts, left, right, unique_boxes, pred, arr[0][-1])
            # L1 travel bounds the relative L2 travel. Keep the full motion bound
            # when screening, above the half-motion threshold used in refinement.
            actor_motion_bound = (np.abs(ox_step) + np.abs(oy_step) + turn + growth).max(initial=0.0)
            refine_ceiling = ego_motion_bound + actor_motion_bound + 0.05
            boxes = tuple(field[time_index] for field in unique_boxes)
            actor_yaw = unique_boxes[2]
            actor_trig = np.cos(actor_yaw)[time_index], np.sin(actor_yaw)[time_index]
            seps = _prediction_separations(
                batch_sweep, pred, arr, ego_hl, ego_hw, ego_cos, ego_sin, boxes=boxes, actor_trig=actor_trig,
                skip_above_m=max(refine_ceiling, actor_clearance[nonempty].max()),
            )
            check_budget()
            if not seps.size:
                continue
            endpoint_sep = np.minimum(seps[intervals], seps[intervals + 1])
            needs_motion = endpoint_sep > 0.0
            if math.isfinite(refine_ceiling):
                needs_motion &= endpoint_sep < refine_ceiling
            hit_times = ts
            if needs_motion.any():
                pair = pair_index[needs_motion]
                relative = np.hypot(ox_step[pair] - ego_dx[needs_motion], oy_step[pair] - ego_dy[needs_motion])
                motion = relative + ego_turn[needs_motion] + turn[pair] + growth[pair]
                hit_times = _refine_close_intervals(
                    batch_sweep, seps, intervals[needs_motion], motion, pred, arr, ego_hl, ego_hw, check_budget,
                )
            candidate_min = np.minimum.reduceat(seps, starts)
            closer = candidate_min < actor_clearance[nonempty]
            actor_clearance[nonempty[closer]] = candidate_min[closer]
            for i in nonempty[candidate_min <= 0.0]:
                first = ends[i] + np.flatnonzero(seps[ends[i]:ends[i + 1]] <= 0.0)[0]
                actor_first_hit[i] = min(actor_first_hit[i], hit_times[first])
                if pred.object_id not in actor_ids[i]:
                    actor_ids[i].append(pred.object_id)
    return actor_clearance, actor_first_hit, actor_ids


_MOVING_RASTER_END_SEC = 0.25


def _occupied_raster_hits(masks: np.ndarray, ts: np.ndarray) -> np.ndarray:
    occupied_bit = 1 << STATE_TO_CODE[SpatialEvidenceState.OCCUPIED]
    return ((masks & STATIC_OCCUPIED_BIT) != 0) | (
        ((masks & occupied_bit) != 0) & (ts <= _MOVING_RASTER_END_SEC + 1e-9)
    )


def _refine_raster_intervals(
    grid: OccupancyGrid2D, sweep: tuple[np.ndarray, ...], ends: np.ndarray, interior: np.ndarray,
    masks: np.ndarray, occupied_at: np.ndarray, vehicle: VehicleDimensions, check_budget: Callable[[], None],
) -> np.ndarray | None:
    ts, xs, ys, yaw = sweep
    length, width = vehicle.length_m, vehicle.width_m
    motion = np.hypot(xs[1:] - xs[:-1], ys[1:] - ys[:-1]) + 0.5 * math.hypot(length, width) * np.abs(yaw[1:] - yaw[:-1])
    motion[~interior] = 0.0
    moving = motion > 0.0
    if not moving.any():
        return None
    local_step_m = 0.04
    padding = np.zeros_like(ts)
    for lo, hi in zip(ends[:-1], ends[1:]):
        if hi - lo >= 2:
            max_sweep_step = float(motion[lo:hi - 1].max())
            # Round up to group candidates into a few batched footprint queries.
            padding[lo:hi] = math.ceil(max_sweep_step / local_step_m) * local_step_m

    # Only these endpoints can select an interval for fine raster refinement.
    clear = np.zeros(ts.size, dtype=bool)
    clear[:-1] = moving
    clear[1:] |= moving
    clear &= occupied_at & ~_occupied_raster_hits(masks, ts)
    padded_hits = np.zeros(ts.size, dtype=bool)
    for pad in np.unique(padding[clear]):
        check_budget()
        idx = np.flatnonzero(clear & (padding == pad))
        expanded = grid.query_swept_poses_bitmask(xs[idx], ys[idx], yaw[idx], length + pad, width + pad)
        padded_hits[idx] = _occupied_raster_hits(expanded, ts[idx])
    near = np.flatnonzero(moving & (padded_hits[:-1] | padded_hits[1:]))
    if not near.size:
        return None

    hit_times = np.full(ts.size, np.inf)
    for start in range(0, near.size, 128):
        check_budget()
        indices = near[start:start + 128]
        steps = np.ceil(motion[indices] / local_step_m).astype(np.intp)
        (t, x, y, a), offsets, _ = _subdivide_intervals(sweep, indices, steps)
        # Each intervening pose is within a half-step of a refined footprint.
        refined = grid.query_swept_poses_bitmask(x, y, a, length + local_step_m, width + local_step_m)
        hit_times[indices] = np.minimum.reduceat(np.where(_occupied_raster_hits(refined, t), t, np.inf), offsets)
    return hit_times


def _violates_speed_limit(speed: np.ndarray, over_limit: np.ndarray, cap_mps: float, ego_speed_mps: float) -> bool:
    """Allow overspeed only while recovering from the actual initial ego speed."""
    if not over_limit.size:
        return False
    end = min(speed.size, int(over_limit[-1]) + 2)
    return bool(
        ego_speed_mps <= cap_mps or abs(speed[0] - ego_speed_mps) > 1e-6
        or over_limit[-1] + 1 != over_limit.size or ((speed[1:end] - speed[:end - 1]) > 1e-8).any()
        or speed[-1] >= speed[0] - 1e-8
    )


def _check_candidate_constraints(
    raw_candidates: Sequence[RawCandidate], arrays: Sequence[tuple[np.ndarray, ...]], valid: Sequence[bool],
    ego: SimEgoState, vehicle: VehicleDimensions, route: RouteIntent, cfg: FeasibilityConfig,
    route_length: float, red_front_limit: float | None, check_budget: Callable[[], None],
) -> list[tuple[list[str], list[str]]]:
    """Apply the same hard checks in batches of equally shaped and typed candidate arrays."""
    results: list[tuple[list[str], list[str]]] = [([], []) for _ in raw_candidates]
    groups: dict[tuple[int, tuple[np.dtype, ...]], list[int]] = {}
    for index, raw in enumerate(raw_candidates):
        if len(raw.points) < 2:
            results[index][0].append("insufficient_trajectory_points")
        elif not valid[index]:
            results[index][0].append("invalid_trajectory_time_or_value")
        else:
            fields = arrays[index]
            layout = (fields[0].size, tuple(field.dtype for field in fields))
            groups.setdefault(layout, []).append(index)

    cap = cfg.max_speed_mps
    for indices in groups.values():
        check_budget()
        ts, progress, d, xs, ys, yaw, curvature, speed, accel, jerk = (
            np.stack(column) for column in zip(*(arrays[index] for index in indices))
        )
        initial_position_bad = np.fromiter(
            (math.hypot(x - ego.x_m, y - ego.y_m) > 0.35 for x, y in zip(xs[:, 0], ys[:, 0])),
            dtype=bool, count=len(indices),
        )
        dyaw = (yaw[:, 0] - ego.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
        geometric = [
            ("corridor_boundary_violation", np.abs(d).max(axis=1) + 0.5 * vehicle.width_m > route.corridor_half_width_m + 0.05),
            ("initial_position_mismatch", initial_position_bad),
            ("initial_heading_mismatch", np.where(speed[:, 0] > 0.5, np.abs(dyaw) > 0.45, np.abs(dyaw) > 0.35)),
            ("route_endpoint_inconsistent", ((progress >= route_length - 1e-7) & (speed > 0.25)).any(axis=1)),
        ]
        if red_front_limit is not None:
            geometric.append(("red_stop_line_violation", progress.max(axis=1) + 0.5 * vehicle.length_m > red_front_limit + 1e-9))

        dt = ts[:, 1:] - ts[:, :-1]
        implied_speed = np.hypot(xs[:, 1:] - xs[:, :-1], ys[:, 1:] - ys[:, :-1]) / dt
        speed_tol = np.maximum(0.75, 0.25 * np.maximum(speed[:, :-1], speed[:, 1:]))
        cartesian_bad = (np.abs(implied_speed - 0.5 * (speed[:, :-1] + speed[:, 1:])) > speed_tol + 1e-9).any(axis=1)
        speed_bad = np.zeros(len(indices), dtype=bool)
        over_limit = speed > cap + 1e-8
        for row in np.flatnonzero(over_limit.any(axis=1)):
            speed_bad[row] = _violates_speed_limit(speed[row], np.flatnonzero(over_limit[row]), cap, ego.speed_mps)
        for row in np.flatnonzero((implied_speed > cap + 1e-8).any(axis=1)):
            # The first segment is an average. Seed it with the actual starting speed.
            segment_profile = np.empty_like(speed[row])
            segment_profile[0], segment_profile[1:] = speed[row, 0], implied_speed[row]
            overspeed = np.flatnonzero(segment_profile > cap + 1e-8)
            speed_bad[row] |= _violates_speed_limit(segment_profile, overspeed, cap, ego.speed_mps)

        fallback = np.fromiter((raw_candidates[index].is_fallback for index in indices), dtype=bool, count=len(indices))
        accel_min = accel.min(axis=1)
        decel_bad = np.where(fallback, accel_min < -(cfg.max_emergency_decel_mps2 + 0.25),
                             accel_min < -(cfg.max_comfort_decel_mps2 + 0.25))
        jerk_peak = np.abs(jerk).max(axis=1)
        implied_jerk_peak = np.abs((accel[:, 1:] - accel[:, :-1]) / dt).max(axis=1)
        jerk_cap, fallback_jerk_cap = cfg.max_jerk_mps3 + 1e-8, cfg.fallback_max_jerk_mps3 + 1e-8
        jerk_bad = np.where(
            implied_jerk_peak > jerk_peak,
            np.where(fallback, implied_jerk_peak > fallback_jerk_cap, implied_jerk_peak > jerk_cap),
            np.where(fallback, jerk_peak > fallback_jerk_cap, jerk_peak > jerk_cap),
        )
        abs_k = np.abs(curvature)
        dynamic = (
            ("cartesian_motion_inconsistent", cartesian_bad),
            ("speed_limit_exceeded", speed_bad),
            ("negative_trajectory_speed", (speed < -1e-6).any(axis=1)),
            ("curvature_limit_exceeded", abs_k.max(axis=1) > vehicle.max_curvature_rad_per_m + 1e-4),
            ("accel_limit_exceeded", (accel.max(axis=1) > cfg.max_accel_mps2 + 0.15) | decel_bad),
            ("lateral_accel_limit_exceeded", (speed * speed * abs_k).max(axis=1) > cfg.max_lateral_accel_mps2 + 0.15),
            ("jerk_limit_exceeded", jerk_bad),
        )
        # Preserve the order of reasons independently of the batching order.
        for reason, flags in geometric:
            for row in np.flatnonzero(flags):
                results[indices[row]][0].append(reason)
        for reason, flags in dynamic:
            for row in np.flatnonzero(flags):
                results[indices[row]][1].append(reason)
    return results


class EvaluationDeadlineExceeded(TimeoutError):
    """The collision batch ran out of planning time before certification."""


DeadlineBudget = tuple[Callable[[], float], float, float]


class CandidateEvaluator:
    """Executes hard feasibility & swept-footprint collision checks followed by explainable cost ranking."""

    def __init__(
        self,
        feasibility_cfg: FeasibilityConfig | None = None,
        cost_weights: CostWeights | None = None,
    ) -> None:
        self.feas_cfg = feasibility_cfg or FeasibilityConfig()
        self.weights = cost_weights or CostWeights()

    def evaluate_batch(
        self,
        raw_candidates: Sequence[RawCandidate],
        *,
        ego: SimEgoState,
        route: RouteIntent,
        vehicle: VehicleDimensions,
        occupancy_grid: OccupancyGrid2D | None,
        predictions: Sequence[PredictedObjectTrajectory],
        behavior: BehaviorDecision,
        prev_selected_d: float | None = None,
        ttc_pair: tuple[float | None, str] | None = None,
        raster_clearance_margin_m: float = 0.0,
        deadline_budget: DeadlineBudget | None = None,
    ) -> list[TrajectoryCandidate]:
        """Evaluate raster evidence and time-indexed actor boxes over the same batched swept poses."""
        if not raw_candidates:
            return []

        def check_budget() -> None:
            if deadline_budget is not None:
                clock, t_start, deadline_ms = deadline_budget
                if (clock() - t_start) * 1000.0 > deadline_ms:
                    raise EvaluationDeadlineExceeded

        check_budget()
        cfg = self.feas_cfg
        ego_hl = 0.5 * vehicle.length_m + cfg.footprint_safety_buffer_m
        ego_hw = 0.5 * vehicle.width_m + cfg.footprint_safety_buffer_m
        forecasts = [(pred, _prediction_pose_arrays(pred)) for pred in predictions if pred.poses]
        knots = np.unique(np.concatenate([arrays[0] for _, arrays in forecasts])) if forecasts else np.empty(0)
        horizon = max((raw.points[-1].t_sec for raw in raw_candidates if raw.points), default=0.0)
        obs_corner_speed = max((_prediction_corner_speed(pred, arrays, horizon) for pred, arrays in forecasts), default=0.0)
        occupied_code = STATE_TO_CODE[SpatialEvidenceState.OCCUPIED]
        has_static = has_occupied = False
        if occupancy_grid is not None:
            occupied = occupancy_grid.grid == occupied_code
            has_static = bool(occupancy_grid._effective_static_occupancy(occupied).any())
            has_occupied = has_static or bool(occupied.any())
        if has_occupied:
            # Keep the t=0 raster for moving objects through its expiry boundary.
            knots = np.union1d(knots, [_MOVING_RASTER_END_SEC])
        step_m = cfg.collision_substep_m
        if occupancy_grid is not None:
            step_m = min(step_m, occupancy_grid.config.resolution_m)

        arrays_by_candidate = [_candidate_arrays(raw) for raw in raw_candidates]
        sweeps: list[tuple[np.ndarray, ...]] = []
        valid_arrays = []
        # Reuse the exact time schedule when source times and subdivision counts match.
        time_grids: dict[tuple[str, bytes, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        merged_times: dict[tuple[str, bytes], np.ndarray] = {}
        ego_corner_r = math.hypot(ego_hl, ego_hw)
        for raw, arrays in zip(raw_candidates, arrays_by_candidate):
            check_budget()
            ts, _, _, xs, ys, yaw, _, speeds, _, _ = arrays
            valid = np.isfinite(arrays).all() and ((ts[1:] - ts[:-1]) > 0.0).all()
            valid_arrays.append(valid)
            if valid:
                sweep = _interpolate_swept_arrays(
                    (), step_m, (ts, xs, ys, yaw, speeds), ego_corner_r=ego_corner_r,
                    obstacle_corner_speed_mps=obs_corner_speed, max_time_step_sec=0.04 if obs_corner_speed > 1.0 else None,
                    yaw_already_unwrapped=raw._arrays is not None and len(raw._arrays) == 10,
                    time_grids=time_grids,
                )
                sweeps.append(_with_forecast_knots(sweep[:5], knots, merged_times))
            else:
                sweeps.append((np.empty(0),) * 5)

        batch_sweep = tuple(np.concatenate(parts) for parts in zip(*sweeps))
        ts, xs, ys, yaws, _ = batch_sweep
        ends = np.empty(len(sweeps) + 1, dtype=np.intp)
        ends[0] = 0
        np.cumsum([len(sweep[0]) for sweep in sweeps], out=ends[1:])
        interior = ts[1:] > ts[:-1]
        boundaries = ends[1:-1]
        interior[boundaries[(boundaries > 0) & (boundaries < ts.size)] - 1] = False
        masks = None
        raster_clearance_hits = None
        raster_hit_times = None
        check_budget()
        if occupancy_grid is not None:
            c, s = math.cos(ego.yaw_rad), math.sin(ego.yaw_rad)
            dx, dy = xs - ego.x_m, ys - ego.y_m
            ego_local = (dx * c + dy * s, -dx * s + dy * c, yaws - ego.yaw_rad)
            masks = occupancy_grid.query_swept_poses_bitmask(*ego_local, vehicle.length_m, vehicle.width_m)
            if has_occupied:
                occupied_at = np.ones(ts.size, dtype=bool) if has_static else ts <= _MOVING_RASTER_END_SEC + 1e-9
                raster_hit_times = _refine_raster_intervals(
                    occupancy_grid, (ts, *ego_local), ends, interior, masks, occupied_at, vehicle, check_budget,
                )
                check_budget()
                if raster_clearance_margin_m > 0.0 and occupied_at.any():
                    padding = 2.0 * raster_clearance_margin_m
                    active = slice(None) if has_static else occupied_at
                    expanded = occupancy_grid.query_swept_poses_bitmask(
                        *(field[active] for field in ego_local), vehicle.length_m + padding, vehicle.width_m + padding,
                    )
                    raster_clearance_hits = np.zeros(ts.size, dtype=bool)
                    raster_clearance_hits[active] = _occupied_raster_hits(expanded, ts[active])
        actor_clearance, actor_first_hit, actor_ids = _evaluate_actor_sweeps(
            batch_sweep, ends, interior, forecasts, ego_hl, ego_hw, check_budget,
        )

        route_length = sum(math.dist(p, q) for p, q in zip(route.reference_path_xy, route.reference_path_xy[1:]))
        red_front_limit = None
        if route.synthetic_traffic_control == "red" and route.stop_line_s_m is not None:
            ego_s = ReferencePath(route.reference_path_xy).project_xy_to_frenet(ego.x_m, ego.y_m)[0]
            ego_front = ego_s + 0.5 * vehicle.length_m
            if ego_front <= route.stop_line_s_m + 0.5:
                red_front_limit = max(ego_front, route.stop_line_s_m + 0.35)

        ttc = compute_metric_ttc(ego, vehicle, predictions) if ttc_pair is None else ttc_pair
        constraints = _check_candidate_constraints(
            raw_candidates, arrays_by_candidate, valid_arrays, ego, vehicle, route, cfg,
            route_length, red_front_limit, check_budget,
        )
        results = []
        for i, raw in enumerate(raw_candidates):
            check_budget()
            results.append(self._evaluate(
                raw, arrays_by_candidate[i], valid_arrays[i], sweeps[i],
                None if masks is None else masks[ends[i]:ends[i + 1]],
                raster_clearance_hits is not None and bool(raster_clearance_hits[ends[i]:ends[i + 1]].any()),
                math.inf if raster_hit_times is None else float(raster_hit_times[ends[i]:ends[i + 1]].min(initial=np.inf)),
                actor_clearance[i], actor_first_hit[i], tuple(actor_ids[i]),
                ego, behavior, *constraints[i], prev_selected_d, ttc,
            ))
        check_budget()
        return results

    def evaluate_candidate(
        self,
        raw: RawCandidate,
        *,
        ego: SimEgoState,
        route: RouteIntent,
        vehicle: VehicleDimensions,
        occupancy_grid: OccupancyGrid2D | None,
        predictions: Sequence[PredictedObjectTrajectory],
        behavior: BehaviorDecision,
        prev_selected_d: float | None = None,
        ttc_pair: tuple[float | None, str] | None = None,
        raster_clearance_margin_m: float = 0.0,
        deadline_budget: DeadlineBudget | None = None,
    ) -> TrajectoryCandidate:
        return self.evaluate_batch(
            [raw], ego=ego, route=route, vehicle=vehicle, occupancy_grid=occupancy_grid,
            predictions=predictions, behavior=behavior, prev_selected_d=prev_selected_d, ttc_pair=ttc_pair,
            raster_clearance_margin_m=raster_clearance_margin_m, deadline_budget=deadline_budget,
        )[0]

    def _evaluate(
        self, raw: RawCandidate, arrays: tuple[np.ndarray, ...], valid_arrays: bool, sweep: tuple[np.ndarray, ...],
        masks: np.ndarray | None, insufficient_raster_clearance: bool, raster_hit_t: float,
        actor_clearance_m: float, actor_hit_t: float, colliding_ids: tuple[str, ...],
        ego: SimEgoState, behavior: BehaviorDecision, geometry: list[str], dynamics: list[str], prev_selected_d: float | None,
        ttc_pair: tuple[float | None, str],
    ) -> TrajectoryCandidate:
        cfg = self.feas_cfg
        pts = raw.points
        _, _, d, _, _, _, curvature, speed, accel, jerk = arrays

        ts_swept, _, _, _, swept_speed = sweep
        n_swept = ts_swept.size
        min_clearance = 0.0 if insufficient_raster_clearance else 100.0
        first_coll_t = raster_hit_t if math.isfinite(raster_hit_t) else None
        if first_coll_t is not None:
            min_clearance = -0.1
        unknown_violation = False
        outside_range_violation = False
        semantic_speed_violation = False
        unknown_touch_steps = 0
        semantic_road_only_steps = 0
        b_free = 1 << STATE_TO_CODE[SpatialEvidenceState.KNOWN_FREE_SIMULATION]
        if masks is not None and n_swept and (masks != b_free).any():
            b_out = 1 << STATE_TO_CODE[SpatialEvidenceState.OUTSIDE_VALID_RANGE]
            b_unk = 1 << STATE_TO_CODE[SpatialEvidenceState.UNKNOWN]
            b_ocl = 1 << STATE_TO_CODE[SpatialEvidenceState.OCCLUDED]
            b_sem = 1 << STATE_TO_CODE[SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD]
            occ_hits = np.flatnonzero(_occupied_raster_hits(masks, ts_swept))
            if occ_hits.size:
                min_clearance = -0.1
                hit_t = float(ts_swept[occ_hits[0]])
                first_coll_t = hit_t if first_coll_t is None else min(first_coll_t, hit_t)

            outside = (masks & b_out) != 0
            unknown = ((masks & (b_unk | b_ocl)) != 0) & ~outside
            semantic_only = ((masks & b_sem) != 0) & ((masks & b_free) == 0) & ~outside
            unknown_touch_steps = int(np.count_nonzero(outside | unknown))
            semantic_road_only_steps = int(np.count_nonzero(semantic_only))
            outside_range_violation = bool((outside & ((swept_speed > 0.25) | (ts_swept > 0.1))).any())
            new_unknown = ((masks & (NEW_UNKNOWN_BIT | b_ocl)) != 0) & ~outside
            unknown_violation = bool((new_unknown & (swept_speed > 0.4) & (ts_swept > 0.2 + 1e-9)).any())
            cap = cfg.semantic_road_speed_cap_mps
            over_semantic_limit = np.flatnonzero(semantic_only & (swept_speed > cap + 1e-8))
            if over_semantic_limit.size:
                semantic_speed_violation = (
                    _violates_speed_limit(swept_speed, over_semantic_limit, cap, ego.speed_mps)
                    or float(swept_speed[-1]) > cap + 1e-6
                )

        min_clearance = min(min_clearance, actor_clearance_m)
        if math.isfinite(actor_hit_t):
            first_coll_t = actor_hit_t if first_coll_t is None else min(first_coll_t, actor_hit_t)

        collision_free = first_coll_t is None
        violations = geometry + dynamics
        rejections: list[str] = []
        if not collision_free:
            rejections.append("swept_footprint_collision")
        if unknown_violation:
            rejections.append("unknown_or_occluded_space_violation")
        if outside_range_violation:
            rejections.append("outside_valid_range_violation")
        if semantic_speed_violation:
            rejections.append("semantic_road_speed_limit_exceeded")
        rejections.extend(violations)

        ttc_sec, ttc_status = ttc_pair if ttc_pair is not None else compute_metric_ttc(ego, vehicle, predictions)
        coll_eval = CollisionCheckResult(
            collision_free=collision_free,
            min_clearance_m=round(float(min_clearance), 4),
            first_collision_t_sec=round(float(first_coll_t), 3) if first_coll_t is not None else None,
            colliding_object_ids=colliding_ids,
            swept_samples_checked=n_swept,
            unknown_space_violation=unknown_violation,
            outside_valid_range_violation=outside_range_violation,
            ttc_sec=ttc_sec,
            ttc_status=ttc_status,
        )

        is_feasible = not rejections

        # 3. Explainable cost breakdown ONLY for feasible candidates (costs NEVER rescue infeasible candidates)
        cost_breakdown: CandidateCostBreakdown | None = None
        if is_feasible:
            w = self.weights
            inv_n = 1.0 / max(1, len(pts))
            mean_abs_d = float(np.abs(d).mean())
            end_abs_d = abs(pts[-1].d_m)
            c_ref = w.reference_deviation * (0.6 * mean_abs_d + 0.4 * end_abs_d)

            mean_v = float(speed.mean())
            v_des = max(0.0, behavior.target_speed_mps)
            c_prog = w.progress * (abs(v_des - mean_v) / max(1.5, v_des)) * 2.5

            mean_kappa_sq = float(np.dot(curvature, curvature)) * inv_n
            c_smooth = w.smoothness * min(10.0, mean_kappa_sq * 40.0)

            # Smooth penalty below 2.0 m lateral/longitudinal margin (urban lane-passing friendly)
            clr = max(0.05, min_clearance)
            c_clear = w.clearance * (max(0.0, 2.0 - clr) ** 2 / 4.0) if clr < 2.0 else 0.0

            mean_acc = float(np.abs(accel).mean())
            mean_jrk = float(np.abs(jerk).mean())
            c_aj = w.accel_jerk * (0.25 * mean_acc + 0.15 * mean_jrk)

            c_cons = 0.0
            if prev_selected_d is not None:
                c_cons = w.behavior_consistency * abs(raw.target_lateral_offset_m - prev_selected_d)

            unk_frac = (unknown_touch_steps + 0.35 * semantic_road_only_steps) / max(1, n_swept)
            c_unk = w.unknown_space_proximity * unk_frac

            total = c_ref + c_prog + c_smooth + c_clear + c_aj + c_cons + c_unk
            cost_breakdown = CandidateCostBreakdown(
                reference_deviation=round(c_ref, 4),
                progress=round(c_prog, 4),
                smoothness=round(c_smooth, 4),
                clearance=round(c_clear, 4),
                accel_jerk=round(c_aj, 4),
                behavior_consistency=round(c_cons, 4),
                unknown_space_proximity=round(c_unk, 4),
                total_cost=round(total, 4),
            )

        return TrajectoryCandidate(
            candidate_id=raw.candidate_id,
            family=raw.family,
            target_lateral_offset_m=raw.target_lateral_offset_m,
            target_speed_mps=raw.target_speed_mps,
            points=raw.points,
            speed_profile_mps=raw.speed_profile_mps,
            geometric_valid=not geometry,
            dynamic_feasible=not dynamics and valid_arrays and len(pts) >= 2,
            constraint_violations=tuple(violations),
            collision_eval=coll_eval,
            unknown_space_interaction={
                "unknown_or_occluded_samples": unknown_touch_steps,
                "semantic_road_only_samples": semantic_road_only_steps,
                "unknown_violation": unknown_violation,
                "outside_valid_range_violation": outside_range_violation,
                "semantic_road_speed_violation": semantic_speed_violation,
            },
            cost_breakdown=cost_breakdown,
            rejection_reasons=tuple(rejections),
            is_feasible=is_feasible,
            is_fallback=raw.is_fallback,
            assumptions=raw.assumptions,
        )

    @staticmethod
    def rank_feasible(candidates: Sequence[TrajectoryCandidate]) -> list[TrajectoryCandidate]:
        """Return strictly feasible candidates sorted deterministically by ascending total_cost."""
        feasible = [c for c in candidates if c.is_feasible and c.cost_breakdown is not None]
        return sorted(feasible, key=lambda c: (c.cost_breakdown.total_cost, c.candidate_id))
