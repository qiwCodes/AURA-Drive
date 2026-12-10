"""Semantic and latency regression coverage for the Phase 04 collision evaluator."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pytest

from src.contracts.planning import (
    CandidateCostBreakdown,
    CollisionCheckResult,
    STATE_TO_CODE,
    BehaviorState,
    RouteIntent,
    SimEgoState,
    SimObstacleObservation,
    SpatialEvidenceState,
    TrajectoryCandidate,
    TrajectoryPoint,
    VehicleDimensions,
    VelocityProvenance,
)
from src.planning.behavior import BehaviorDecision
from src.planning.engine import PlanningEngine, PlanningEngineConfig
from src.planning.feasibility_and_collision import (
    CandidateEvaluator,
    DeadlineBudget,
    EvaluationDeadlineExceeded,
    _candidate_arrays,
    _extrapolation_rates,
    _forecast_boxes,
    _occupied_raster_hits,
    _prediction_corner_speed,
    _subdivide_intervals,
    _uncapped_bound_model,
    _violates_speed_limit,
    compute_metric_ttc,
)
from src.planning.occupancy import NEW_UNKNOWN_BIT, STATIC_OCCUPIED_BIT, OccupancyConfig, OccupancyGrid2D
from src.planning.reference_path import ReferencePath
from src.planning.trajectory_generator import LatticeTrajectoryGenerator, RawCandidate
from src.prediction.motion_models import (
    MotionHypothesisType,
    MotionPredictor,
    PredictedObjectTrajectory,
    PredictedPose,
    _bounded_growth_rates,
    _prediction_pose_arrays,
)

_OCCUPIED = STATE_TO_CODE[SpatialEvidenceState.OCCUPIED]
_OUTSIDE = STATE_TO_CODE[SpatialEvidenceState.OUTSIDE_VALID_RANGE]
_UNKNOWN = STATE_TO_CODE[SpatialEvidenceState.UNKNOWN]


# Frozen evaluation and raster queries from Phase 04 (fc3077e).
class _ReferenceGrid(OccupancyGrid2D):
    def query_swept_poses_bitmask(
        self,
        ex: np.ndarray,
        ey: np.ndarray,
        eyaw: np.ndarray,
        length_m: float,
        width_m: float,
    ) -> np.ndarray:
        """Return evidence bits per pose, including exact contact with occupied or out-of-range cells."""
        res = self.config.resolution_m
        inv_res = 1.0 / res
        c = np.cos(eyaw)
        s = np.sin(eyaw)
        hl, hw = 0.5 * length_m, 0.5 * width_m
        extent_x = hl * np.abs(c) + hw * np.abs(s)
        extent_y = hl * np.abs(s) + hw * np.abs(c)
        xmin, xmax, ymin, ymax = ex - extent_x, ex + extent_x, ey - extent_y, ey + extent_y
        x_edge, y_edge = self.config.x_max_m, self.config.y_max_m
        # Cell-edge contacts count in the bounding patch, even when a sample lands in the adjacent cell.
        r0 = np.clip(np.floor((x_edge - xmax) * inv_res - 1e-9).astype(np.int32), 0, self.height)
        r1 = np.clip(np.floor((x_edge - xmin) * inv_res + 1e-9).astype(np.int32) + 1, 0, self.height)
        c0 = np.clip(np.floor((y_edge - ymax) * inv_res - 1e-9).astype(np.int32), 0, self.width)
        c1 = np.clip(np.floor((y_edge - ymin) * inv_res + 1e-9).astype(np.int32) + 1, 0, self.width)
        bounds_outside = ((xmin < x_edge - self.height * res) | (xmax > x_edge)
                          | (ymin < y_edge - self.width * res) | (ymax > y_edge))
        if self.reliable_range_x_m is not None:
            bounds_outside |= xmax > self.reliable_range_x_m + 1e-9
        masks = np.where(bounds_outside, 1 << _OUTSIDE, 0).astype(np.uint8)
        area = (r1 - r0) * (c1 - c0)

        def patch_counts(cells: np.ndarray) -> np.ndarray:
            integral = cv2.integral(cells.astype(np.uint8, copy=False))
            return integral[r1, c1] - integral[r0, c1] - integral[r1, c0] + integral[r0, c0]

        # A uniform bounding patch proves all in-grid samples have the same evidence.
        needs_samples = area > 0
        for state in (SpatialEvidenceState.KNOWN_FREE_SIMULATION, SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD):
            code = STATE_TO_CODE[state]
            uniform = needs_samples & (patch_counts(self.grid == code) == area)
            masks[uniform] |= 1 << code
            needs_samples &= ~uniform

        key = (length_m, width_m)
        cached = self._fp_cache.get(key)
        if cached is None:
            # Include corners, the full perimeter, and the interior of the footprint.
            pitch = 0.75 * res
            nx = max(3, int(math.ceil(length_m / pitch)) + 1)
            ny = max(2, int(math.ceil(width_m / pitch)) + 1)
            bx_1d = np.linspace(-0.5 * length_m, 0.5 * length_m, nx, dtype=np.float64)
            by_1d = np.linspace(-0.5 * width_m, 0.5 * width_m, ny, dtype=np.float64)
            bx, by = np.meshgrid(bx_1d, by_1d)
            cached = (bx.ravel()[None, :], by.ravel()[None, :])
            self._fp_cache[key] = cached
        bx_f, by_f = cached

        occupied = self.grid == _OCCUPIED
        static = self.static_occupied_mask | (occupied & ~self._moving_occupied_mask)
        encoded = self._bit_lut[self.grid] | (static.astype(np.uint8) * STATIC_OCCUPIED_BIT)
        # Cells already covered at t=0 remain unknown but create no new exposure.
        initial_x = np.abs(self._x_centers) <= hl + 0.5 * res
        initial_y = np.abs(self._y_centers) <= hw + 0.5 * res
        encoded[(self.grid == _UNKNOWN) & ~(initial_x[:, None] & initial_y)] |= NEW_UNKNOWN_BIT
        sample_indices = np.flatnonzero(needs_samples)
        # Bound intermediates for large batches and fine-resolution rasters.
        chunk_size = max(1, 131_072 // bx_f.size)
        for lo in range(0, sample_indices.size, chunk_size):
            i = sample_indices[lo:lo + chunk_size]
            cos_y, sin_y = c[i, None], s[i, None]
            wx = ex[i, None] + bx_f * cos_y - by_f * sin_y
            wy = ey[i, None] + bx_f * sin_y + by_f * cos_y
            rows = np.floor((x_edge - wx) * inv_res).astype(np.int32)
            cols = np.floor((y_edge - wy) * inv_res).astype(np.int32)
            inside = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
            rows = np.clip(rows, 0, self.height - 1)
            cols = np.clip(cols, 0, self.width - 1)
            bits = np.where(inside, encoded[rows, cols], 1 << _OUTSIDE)
            masks[i] |= np.bitwise_or.reduce(bits, axis=1)

        # Point samples cannot prove absence at an arbitrarily small corner/edge overlap.
        # Run box/cell SAT only for hard states near a pose that sampling did not already find.
        outside_cells = self.grid == _OUTSIDE
        if self.reliable_range_x_m is not None:
            # The analytic footprint bound already covers cells entirely beyond the reliable range.
            outside_cells &= self._x_centers[:, None] <= self.reliable_range_x_m + 0.5 * res
        for bit, cells in ((STATIC_OCCUPIED_BIT, static), (1 << _OCCUPIED, occupied),
                           (1 << _OUTSIDE, outside_cells)):
            if not np.any(cells):
                continue
            near = np.flatnonzero(((masks & bit) == 0) & (patch_counts(cells) > 0))
            if not near.size:
                continue
            cell_rows, cell_cols = np.nonzero(cells)
            cell_x, cell_y = self._x_centers[cell_rows], self._y_centers[cell_cols]
            cell_radius = 0.5 * res + 1e-9
            chunk_size = max(1, 131_072 // cell_x.size)
            for lo in range(0, near.size, chunk_size):
                i = near[lo:lo + chunk_size]
                dx, dy = cell_x - ex[i, None], cell_y - ey[i, None]
                cos_y, sin_y = c[i, None], s[i, None]
                radius_local = cell_radius * (np.abs(cos_y) + np.abs(sin_y))
                intersects = (
                    (np.abs(dx) <= extent_x[i, None] + cell_radius)
                    & (np.abs(dy) <= extent_y[i, None] + cell_radius)
                    & (np.abs(dx * cos_y + dy * sin_y) <= hl + radius_local)
                    & (np.abs(-dx * sin_y + dy * cos_y) <= hw + radius_local)
                )
                masks[i[intersects.any(axis=1)]] |= bit
        masks[(masks & STATIC_OCCUPIED_BIT) != 0] |= 1 << _OCCUPIED
        return masks


def _reference_refine_raster_intervals(
    grid: OccupancyGrid2D, sweep: tuple[np.ndarray, ...], ends: np.ndarray, interior: np.ndarray,
    masks: np.ndarray, vehicle: VehicleDimensions, check_budget: Callable[[], None],
) -> np.ndarray | None:
    ts, xs, ys, yaw = sweep
    length, width = vehicle.length_m, vehicle.width_m
    motion = np.hypot(xs[1:] - xs[:-1], ys[1:] - ys[:-1]) + 0.5 * math.hypot(length, width) * np.abs(yaw[1:] - yaw[:-1])
    motion[~interior] = 0.0
    local_step_m = 0.04
    padding = np.zeros_like(ts)
    for lo, hi in zip(ends[:-1], ends[1:]):
        if hi - lo >= 2:
            max_sweep_step = float(motion[lo:hi - 1].max())
            # Round up to group candidates into a few batched footprint queries.
            padding[lo:hi] = math.ceil(max_sweep_step / local_step_m) * local_step_m

    clear = (padding > 0) & ~_occupied_raster_hits(masks, ts)
    padded_hits = np.zeros(ts.size, dtype=bool)
    for pad in np.unique(padding[clear]):
        check_budget()
        idx = np.flatnonzero(clear & (padding == pad))
        expanded = grid.query_swept_poses_bitmask(xs[idx], ys[idx], yaw[idx], length + pad, width + pad)
        padded_hits[idx] = _occupied_raster_hits(expanded, ts[idx])
    near = np.flatnonzero((motion > 0.0) & (padded_hits[:-1] | padded_hits[1:]))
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


def _reference_prediction_separations(
    sweep: tuple[np.ndarray, ...], pred: PredictedObjectTrajectory, pose_arrays: tuple[np.ndarray, ...],
    ego_hl: float, ego_hw: float, ego_cos: np.ndarray, ego_sin: np.ndarray,
    *, boxes: tuple[np.ndarray, ...] | None = None,
) -> np.ndarray:
    ts, xs, ys, _, _ = sweep
    ox, oy, oyaw, obs_hl, obs_hw = boxes if boxes is not None else _forecast_boxes(ts, pred, pose_arrays)
    dx, dy = ox - xs, oy - ys
    c2, s2 = np.cos(oyaw), np.sin(oyaw)
    c12 = np.abs(ego_cos * c2 + ego_sin * s2)
    s12 = np.abs(-ego_sin * c2 + ego_cos * s2)
    sep1 = np.abs(dx * ego_cos + dy * ego_sin) - (ego_hl + obs_hl * c12 + obs_hw * s12)
    sep2 = np.abs(-dx * ego_sin + dy * ego_cos) - (ego_hw + obs_hl * s12 + obs_hw * c12)
    sep3 = np.abs(dx * c2 + dy * s2) - (obs_hl + ego_hl * c12 + ego_hw * s12)
    sep4 = np.abs(-dx * s2 + dy * c2) - (obs_hw + ego_hl * s12 + ego_hw * c12)
    return np.maximum(np.maximum(sep1, sep2), np.maximum(sep3, sep4))


def _reference_refine_close_intervals(
    sweep: tuple[np.ndarray, ...], seps: np.ndarray, interior: np.ndarray,
    pred: PredictedObjectTrajectory, pose_arrays: tuple[np.ndarray, ...], boxes: tuple[np.ndarray, ...],
    ego_hl: float, ego_hw: float, check_budget: Callable[[], None],
) -> np.ndarray:
    """Refine uncertain SAT intervals and return the time of the first hit in each sample slot."""
    ts, xs, ys, yaws, _ = sweep
    if ts.size < 2:
        return ts
    ox, oy, oyaw, hl, hw = boxes
    dt = ts[1:] - ts[:-1]
    relative_travel = np.hypot((ox[1:] - ox[:-1]) - (xs[1:] - xs[:-1]), (oy[1:] - oy[:-1]) - (ys[1:] - ys[:-1]))
    ego_turn = math.hypot(ego_hl, ego_hw) * np.abs(yaws[1:] - yaws[:-1])
    radius = np.hypot(hl, hw)
    actor_turn = np.maximum(radius[1:], radius[:-1]) * np.abs(oyaw[1:] - oyaw[:-1])
    growth_x, growth_y = np.abs(hl[1:] - hl[:-1]), np.abs(hw[1:] - hw[:-1])
    model = _uncapped_bound_model(pred)
    if model is not None:
        # The end-of-interval rate bounds the quadratic growth even in the last half step.
        outside_horizon = interior & (ts[1:] > model["certified_horizon_sec"])
        lon_rate, accel_bound, lat_rate = _bounded_growth_rates(model)
        end_age = ts[1:][outside_horizon] + model["observation_age_sec"]
        growth_x[outside_horizon] = np.maximum(growth_x[outside_horizon], (lon_rate + accel_bound * end_age) * dt[outside_horizon])
        growth_y[outside_horizon] = np.maximum(growth_y[outside_horizon], lat_rate * dt[outside_horizon])
    forecast_end = pose_arrays[0][-1]
    if (ts > forecast_end).any():
        tail = interior & (ts[1:] > forecast_end)
        lon_rate, accel, lat_rate = _extrapolation_rates(pred)
        end_age = ts[1:][tail] + float(pred.assumptions.get("observation_age_sec", 0.0))
        growth_x[tail] = np.maximum(growth_x[tail], (lon_rate + accel * end_age) * dt[tail])
        growth_y[tail] = np.maximum(growth_y[tail], lat_rate * dt[tail])
    motion = relative_travel + ego_turn + actor_turn + np.hypot(growth_x, growth_y)
    endpoint_sep = np.minimum(seps[:-1], seps[1:])
    near = np.flatnonzero(interior & (motion > 0.0) & (endpoint_sep > 0.0) & (endpoint_sep < 0.5 * motion + 0.05))
    if not near.size:
        return ts

    hit_times = ts.copy()
    for start in range(0, near.size, 128):
        check_budget()
        indices = near[start:start + 128]
        steps = np.ceil(np.maximum(motion[indices] / 0.02, dt[indices] / 0.005)).astype(np.intp)
        refined, offsets, groups = _subdivide_intervals(sweep, indices, steps)
        local_yaws = refined[3]
        local_seps = _reference_prediction_separations(refined, pred, pose_arrays, ego_hl, ego_hw, np.cos(local_yaws), np.sin(local_yaws))
        local_bound = 0.5 * (motion[indices] / steps)[groups]
        certified_sep = local_seps - local_bound
        seps[indices] = np.minimum(seps[indices], np.minimum.reduceat(certified_sep, offsets))
        first_hit = np.minimum.reduceat(np.where(certified_sep <= 0.0, refined[0], np.inf), offsets)
        hit = np.isfinite(first_hit)
        hit_times[indices[hit]] = first_hit[hit]
    return hit_times


def _reference_interpolate_swept_arrays(
    points: Sequence[TrajectoryPoint],
    max_step_m: float,
    prepacked: tuple[np.ndarray, ...] | None = None,
    *,
    ego_corner_r: float = 0.0,
    obstacle_corner_speed_mps: float = 0.0,
    max_time_step_sec: float | None = None,
    yaw_already_unwrapped: bool = False,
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

    ends = steps.cumsum()
    intervals = np.arange(steps.size).repeat(steps)
    fraction = (np.arange(ends[-1]) - (ends - steps)[intervals] + 1) / steps[intervals]
    u = np.empty(intervals.size + 1, dtype=np.float64)
    u[0] = 0.0
    np.add(intervals, fraction, out=u[1:])
    source = np.arange(ts.size)
    return (*(np.interp(u, source, values) for values in (ts, xs, ys, yaws, speeds)), actual_step)


def _reference_with_forecast_knots(sweep: tuple[np.ndarray, ...], knots: np.ndarray) -> tuple[np.ndarray, ...]:
    ts = sweep[0]
    if ts.size < 2 or not knots.size:
        return sweep
    lo, hi = knots.searchsorted(ts[0], side="right"), knots.searchsorted(ts[-1])
    merged = np.union1d(ts, knots[lo:hi])
    if merged.size == ts.size:
        return sweep
    return merged, *(np.interp(merged, ts, field) for field in sweep[1:])


class _ReferenceEvaluator(CandidateEvaluator):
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
        has_occupied = occupancy_grid is not None and (occupancy_grid.static_occupied_mask.any()
                        or (occupancy_grid.grid == occupied_code).any())
        if has_occupied:
            # Keep the t=0 raster for moving objects through its expiry boundary.
            knots = np.union1d(knots, [0.25])
        step_m = cfg.collision_substep_m
        if occupancy_grid is not None:
            step_m = min(step_m, occupancy_grid.config.resolution_m)

        arrays_by_candidate = [_candidate_arrays(raw) for raw in raw_candidates]
        sweeps: list[tuple[np.ndarray, ...]] = []
        valid_arrays = []
        for raw, arrays in zip(raw_candidates, arrays_by_candidate):
            check_budget()
            ts, _, _, xs, ys, yaw, _, speeds, _, _ = arrays
            valid = np.isfinite(arrays).all() and ((ts[1:] - ts[:-1]) > 0.0).all()
            valid_arrays.append(valid)
            if valid:
                sweep = _reference_interpolate_swept_arrays(
                    (), step_m, (ts, xs, ys, yaw, speeds), ego_corner_r=math.hypot(ego_hl, ego_hw),
                    obstacle_corner_speed_mps=obs_corner_speed, max_time_step_sec=0.04 if obs_corner_speed > 1.0 else None,
                    yaw_already_unwrapped=raw._arrays is not None and len(raw._arrays) == 10,
                )
                sweeps.append(_reference_with_forecast_knots(sweep[:5], knots))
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
                raster_hit_times = _reference_refine_raster_intervals(
                    occupancy_grid, (ts, *ego_local), ends, interior, masks, vehicle, check_budget,
                )
                check_budget()
            if raster_clearance_margin_m > 0.0:
                padding = 2.0 * raster_clearance_margin_m
                expanded = occupancy_grid.query_swept_poses_bitmask(*ego_local, vehicle.length_m + padding, vehicle.width_m + padding)
                raster_clearance_hits = _occupied_raster_hits(expanded, ts)
        ego_cos, ego_sin = np.cos(yaws), np.sin(yaws)
        separations: list[tuple[str, np.ndarray, np.ndarray]] = []
        if forecasts:
            for pred, arr in forecasts:
                check_budget()
                boxes = _forecast_boxes(ts, pred, arr)
                seps = _reference_prediction_separations(batch_sweep, pred, arr, ego_hl, ego_hw, ego_cos, ego_sin, boxes=boxes)
                check_budget()
                hit_times = _reference_refine_close_intervals(batch_sweep, seps, interior, pred, arr, boxes, ego_hl, ego_hw, check_budget)
                separations.append((pred.object_id, seps, hit_times))

        route_length = sum(math.dist(p, q) for p, q in zip(route.reference_path_xy, route.reference_path_xy[1:]))
        red_front_limit = None
        if route.synthetic_traffic_control == "red" and route.stop_line_s_m is not None:
            ego_s = ReferencePath(route.reference_path_xy).project_xy_to_frenet(ego.x_m, ego.y_m)[0]
            ego_front = ego_s + 0.5 * vehicle.length_m
            if ego_front <= route.stop_line_s_m + 0.5:
                red_front_limit = max(ego_front, route.stop_line_s_m + 0.35)

        ttc = compute_metric_ttc(ego, vehicle, predictions) if ttc_pair is None else ttc_pair
        results = []
        for i, raw in enumerate(raw_candidates):
            check_budget()
            results.append(self._evaluate(
                raw, arrays_by_candidate[i], valid_arrays[i], sweeps[i],
                None if masks is None else masks[ends[i]:ends[i + 1]],
                raster_clearance_hits is not None and bool(raster_clearance_hits[ends[i]:ends[i + 1]].any()),
                math.inf if raster_hit_times is None else float(raster_hit_times[ends[i]:ends[i + 1]].min(initial=np.inf)),
                [(object_id, seps[ends[i]:ends[i + 1]], times[ends[i]:ends[i + 1]]) for object_id, seps, times in separations],
                ego, route, vehicle, behavior, route_length, red_front_limit, prev_selected_d, ttc,
            ))
        check_budget()
        return results

    def _evaluate(
        self, raw: RawCandidate, arrays: tuple[np.ndarray, ...], valid_arrays: bool, sweep: tuple[np.ndarray, ...],
        masks: np.ndarray | None, insufficient_raster_clearance: bool, raster_hit_t: float,
        separations: list[tuple[str, np.ndarray, np.ndarray]],
        ego: SimEgoState, route: RouteIntent, vehicle: VehicleDimensions, behavior: BehaviorDecision,
        route_length: float, red_front_limit: float | None, prev_selected_d: float | None,
        ttc_pair: tuple[float | None, str],
    ) -> TrajectoryCandidate:
        cfg = self.feas_cfg
        pts = raw.points
        ts, progress, d, xs, ys, yaws, curvature, speed, accel, jerk = arrays
        geometry: list[str] = []
        dynamics: list[str] = []
        if len(pts) < 2:
            geometry.append("insufficient_trajectory_points")
        elif not valid_arrays:
            geometry.append("invalid_trajectory_time_or_value")
        else:
            if np.abs(d).max() + 0.5 * vehicle.width_m > route.corridor_half_width_m + 0.05:
                geometry.append("corridor_boundary_violation")
            if math.hypot(xs[0] - ego.x_m, ys[0] - ego.y_m) > 0.35:
                geometry.append("initial_position_mismatch")
            dyaw = (yaws[0] - ego.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
            if abs(dyaw) > (0.45 if speed[0] > 0.5 else 0.35):
                geometry.append("initial_heading_mismatch")

            dt = ts[1:] - ts[:-1]
            implied_speed = np.hypot(xs[1:] - xs[:-1], ys[1:] - ys[:-1]) / dt
            speed_tol = np.maximum(0.75, 0.25 * np.maximum(speed[:-1], speed[1:]))
            if (np.abs(implied_speed - 0.5 * (speed[:-1] + speed[1:])) > speed_tol + 1e-9).any():
                dynamics.append("cartesian_motion_inconsistent")

            if ((progress >= route_length - 1e-7) & (speed > 0.25)).any():
                geometry.append("route_endpoint_inconsistent")
            if red_front_limit is not None and progress.max() + 0.5 * vehicle.length_m > red_front_limit + 1e-9:
                geometry.append("red_stop_line_violation")

            cap = cfg.max_speed_mps
            over_limit = np.flatnonzero(speed > cap + 1e-8)
            speed_violation = _violates_speed_limit(speed, over_limit, cap, ego.speed_mps)
            if (implied_speed > cap + 1e-8).any():
                # The first segment is an average. Seed it with the actual starting speed.
                segment_profile = np.empty_like(speed)
                segment_profile[0], segment_profile[1:] = speed[0], implied_speed
                segment_overspeed = np.flatnonzero(segment_profile > cap + 1e-8)
                speed_violation |= _violates_speed_limit(segment_profile, segment_overspeed, cap, ego.speed_mps)
            if speed_violation:
                dynamics.append("speed_limit_exceeded")
            if (speed < -1e-6).any():
                dynamics.append("negative_trajectory_speed")
            abs_k = np.abs(curvature)
            if abs_k.max() > vehicle.max_curvature_rad_per_m + 1e-4:
                dynamics.append("curvature_limit_exceeded")
            decel_cap = cfg.max_emergency_decel_mps2 if raw.is_fallback else cfg.max_comfort_decel_mps2
            if accel.max() > cfg.max_accel_mps2 + 0.15 or accel.min() < -(decel_cap + 0.25):
                dynamics.append("accel_limit_exceeded")
            if (speed * speed * abs_k).max() > cfg.max_lateral_accel_mps2 + 0.15:
                dynamics.append("lateral_accel_limit_exceeded")
            jerk_cap = cfg.fallback_max_jerk_mps3 if raw.is_fallback else cfg.max_jerk_mps3
            if max(np.abs(jerk).max(), np.abs((accel[1:] - accel[:-1]) / dt).max()) > jerk_cap + 1e-8:
                dynamics.append("jerk_limit_exceeded")

        ts_swept, _, _, _, swept_speed = sweep
        n_swept = ts_swept.size
        min_clearance = 0.0 if insufficient_raster_clearance else 100.0
        first_coll_t = raster_hit_t if math.isfinite(raster_hit_t) else None
        if first_coll_t is not None:
            min_clearance = -0.1
        colliding_ids: list[str] = []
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

        for object_id, seps, hit_times in separations:
            if not seps.size:
                continue
            min_d = float(seps.min())
            min_clearance = min(min_clearance, min_d)
            if min_d <= 0.0:
                hit_t = float(hit_times[np.flatnonzero(seps <= 0.0)[0]])
                first_coll_t = hit_t if first_coll_t is None else min(first_coll_t, hit_t)
                if object_id not in colliding_ids:
                    colliding_ids.append(object_id)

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
            colliding_object_ids=tuple(colliding_ids),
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


@pytest.fixture(scope="module")
def phase04_config() -> PlanningEngineConfig:
    path = Path(__file__).resolve().parents[1] / "configs" / "phase04_planning.yaml"
    return PlanningEngineConfig.from_yaml(path, planner_mode="frenet_lattice")


def _reference_grid(grid: OccupancyGrid2D) -> _ReferenceGrid:
    reference = _ReferenceGrid(grid.config)
    reference.grid[:] = grid.grid
    reference.static_occupied_mask[:] = grid.static_occupied_mask
    reference._moving_occupied_mask[:] = grid._moving_occupied_mask
    reference.reliable_range_x_m = grid.reliable_range_x_m
    return reference


def _compare(
    evaluator: CandidateEvaluator, raw: Sequence[RawCandidate], *,
    occupancy_grid: OccupancyGrid2D | None = None, **inputs,
) -> list[TrajectoryCandidate]:
    reference = _ReferenceEvaluator(evaluator.feas_cfg, evaluator.weights)
    expected = reference.evaluate_batch(
        raw, occupancy_grid=None if occupancy_grid is None else _reference_grid(occupancy_grid), **inputs,
    )
    actual = evaluator.evaluate_batch(raw, occupancy_grid=occupancy_grid, **inputs)
    # This also compares TTC, the sweep sample count, semantic speed flags, and the soft cost breakdown.
    assert actual == expected
    return actual


def _benchmark_workload(config: PlanningEngineConfig, n: int):
    from tools.benchmark_phase04 import _synthetic_benchmark_context

    ctx = _synthetic_benchmark_context(n)
    cfg = replace(config, fallback=replace(config.fallback, enforce_wallclock_deadline=False))
    engine = PlanningEngine(cfg)
    result, artifacts = engine.plan_with_artifacts(ctx)
    assert "feasibility_collision_ms" in result.stage_timings_ms
    assert artifacts.behavior_decision is not None and artifacts.occupancy_grid is not None
    ego, route, vehicle = ctx.ego_state, ctx.route_intent, ctx.vehicle_dimensions
    assert ego is not None and route is not None
    behavior = artifacts.behavior_decision
    raw = engine.lattice_gen.generate(ego, route, ReferencePath(route.reference_path_xy), behavior, vehicle)
    assert len(raw) == 50 and len(artifacts.predictions) == n
    return engine.evaluator, raw, dict(
        ego=ego, route=route, vehicle=vehicle, occupancy_grid=artifacts.occupancy_grid,
        predictions=artifacts.predictions, behavior=behavior,
    )


@pytest.mark.parametrize("n", [0, 1, 5, 15, 30])
def test_phase04_workload_has_exact_candidate_parity(phase04_config, n):
    evaluator, raw, inputs = _benchmark_workload(phase04_config, n)
    _compare(evaluator, raw, prev_selected_d=0.4, **inputs)


@pytest.mark.parametrize("n", [1, 10])
def test_warm_feasibility_batch_p95_under_40_ms(phase04_config, n):
    evaluator, raw, inputs = _benchmark_workload(phase04_config, n)
    for _ in range(5):
        evaluator.evaluate_batch(raw, **inputs)
    timings = []
    for _ in range(20):
        start = perf_counter()
        results = evaluator.evaluate_batch(raw, **inputs)
        timings.append((perf_counter() - start) * 1_000)
        assert len(results) == len(raw)
    p95 = np.percentile(timings, 95)
    assert p95 < 40.0, f"warm n={n} batch P95: {p95:.2f} ms"


def _free_grid(config: OccupancyConfig | None = None) -> OccupancyGrid2D:
    grid = OccupancyGrid2D(config)
    grid.grid.fill(STATE_TO_CODE[SpatialEvidenceState.KNOWN_FREE_SIMULATION])
    return grid


def _inputs(
    ego: SimEgoState, *, route: RouteIntent | None = None, vehicle: VehicleDimensions | None = None,
    predictions: Sequence[PredictedObjectTrajectory] = (),
) -> dict:
    return dict(
        ego=ego, route=route or RouteIntent("straight", ((0.0, 0.0), (100.0, 0.0)), ego.speed_mps, 3.2),
        vehicle=vehicle or VehicleDimensions(), predictions=predictions,
        behavior=BehaviorDecision(
            BehaviorState.FOLLOW_REFERENCE, BehaviorState.FOLLOW_REFERENCE, ego.speed_mps,
            5.0, None, None, None, None, "parity",
        ),
    )


def _straight(
    times: Sequence[float], speed: float, name: str = "straight",
) -> RawCandidate:
    points = tuple(TrajectoryPoint(t, speed * t, 0.0, speed * t, 0.0, 0.0, 0.0, speed, 0.0, 0.0) for t in times)
    return RawCandidate(name, "test", 0.0, speed, points, (speed,) * len(points), False, {})


def _curved_route(s_curve: bool, speed: float) -> RouteIntent:
    radius = 28.0
    path = (
        tuple((s, 1.8 * math.sin(s / 7.0) ** 3) for s in np.linspace(0.0, 65.0, 131))
        if s_curve else
        tuple((radius * math.sin(s / radius), radius * (1 - math.cos(s / radius)))
              for s in np.linspace(0.0, 65.0, 131))
    )
    return RouteIntent("s_curve" if s_curve else "curve", path, speed, 3.2)


@pytest.mark.parametrize(("shape", "state", "speed", "violation"), [
    ("straight", SpatialEvidenceState.UNKNOWN, 6.55, "unknown_violation"),
    ("curve", SpatialEvidenceState.OCCLUDED, 6.55, "unknown_violation"),
    ("s_curve", SpatialEvidenceState.OUTSIDE_VALID_RANGE, 6.55, "outside_valid_range_violation"),
    ("s_curve", SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD, 6.55, "semantic_road_speed_violation"),
    ("straight", SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD, 4.0, None),
])
def test_raster_evidence_and_soft_cost_parity(phase04_config, shape, state, speed, violation):
    ego = SimEgoState(0.0, 0.0, 0.0, speed, 0.0, 0.0, 1.0)
    route = None if shape == "straight" else _curved_route(shape == "s_curve", speed)
    inputs = _inputs(ego, route=route)
    cfg = replace(phase04_config.lattice, lateral_offsets_m=(-0.5, 0.0, 0.5), lateral_durations_sec=(2.5,))
    route = inputs["route"]
    raw = LatticeTrajectoryGenerator(cfg).generate(ego, route, ReferencePath(route.reference_path_xy),
                                                    inputs["behavior"], inputs["vehicle"])
    grid = _free_grid(phase04_config.occupancy)
    grid.fill_polygon(((3.0, -13.0), (38.0, -13.0), (38.0, 13.0), (3.0, 13.0)), state)
    results = _compare(CandidateEvaluator(phase04_config.feasibility), raw, occupancy_grid=grid, **inputs)
    if violation:
        assert any(result.unknown_space_interaction[violation] for result in results)
    else:
        assert any(result.cost_breakdown and result.cost_breakdown.unknown_space_proximity > 0 for result in results)


def test_thin_curved_static_raster_requires_refinement(phase04_config):
    ego = SimEgoState(0.0, 0.1, 0.0, 6.55, 0.0, 0.0, 1.0)
    route = _curved_route(False, ego.speed_mps)
    inputs = _inputs(ego, route=route)
    vehicle = inputs["vehicle"]
    cfg = replace(phase04_config.lattice, lateral_offsets_m=(0.0,), lateral_durations_sec=(2.5,), speed_scale_factors=(1.0,))
    raw, = LatticeTrajectoryGenerator(cfg).generate(ego, route, ReferencePath(route.reference_path_xy),
                                                    inputs["behavior"], vehicle)
    grid = _free_grid(phase04_config.occupancy)
    grid.grid[grid.xy_to_rc(12.4, 1.4)] = _OCCUPIED
    buffer = phase04_config.feasibility.footprint_safety_buffer_m
    corner = math.hypot(vehicle.length_m / 2 + buffer, vehicle.width_m / 2 + buffer)
    sweep = _reference_interpolate_swept_arrays(raw.points, 0.40, ego_corner_r=corner)
    t, x, y, yaw, _ = _reference_with_forecast_knots(sweep[:5], np.array([0.25]))
    base = _reference_grid(grid).query_swept_poses_bitmask(x, y - ego.y_m, yaw, vehicle.length_m, vehicle.width_m)
    assert not _occupied_raster_hits(base, t).any()
    actual, = _compare(CandidateEvaluator(phase04_config.feasibility), [raw], occupancy_grid=grid, **inputs)
    assert not actual.collision_eval.collision_free
    assert actual.collision_eval.first_collision_t_sec == pytest.approx(1.53, abs=0.025)


@pytest.mark.parametrize(("speed", "collision"), [(2.4, True), (1.5, False)])
def test_moving_only_raster_quarter_second_cutoff(speed, collision):
    ego = SimEgoState(0, 0, 0, speed, 0, 0, 1)
    grid = _free_grid()
    cell = grid.xy_to_rc(1.2, 0.1)
    grid.grid[cell] = _OCCUPIED
    grid._moving_occupied_mask[cell] = True
    inputs = _inputs(ego, vehicle=VehicleDimensions(length_m=0.8, width_m=0.6, wheelbase_m=0.5))
    actual, = _compare(CandidateEvaluator(), [_straight([0.0, 1.0], speed)], occupancy_grid=grid,
                       raster_clearance_margin_m=0.02, **inputs)
    assert actual.collision_eval.collision_free is not collision
    if collision:
        assert 0.2 < actual.collision_eval.first_collision_t_sec <= 0.25
    else:
        assert actual.collision_eval.min_clearance_m == 100.0


def test_stationary_footprint_clearance_margin_and_duplicate_samples():
    ego = SimEgoState(0, 0, 0, 0, 0, 0, 1)
    grid = _free_grid()
    grid.grid[grid.xy_to_rc(0.0, 0.6)] = _OCCUPIED
    grid.grid[grid.xy_to_rc(0.0, 0.1)] = _UNKNOWN
    inputs = _inputs(ego, vehicle=VehicleDimensions(length_m=0.8, width_m=0.6, wheelbase_m=0.5))
    raw = [_straight((0.0, 0.2, 1.0), 0.0), _straight((0.0, 0.6, 2.0), 0.0, "longer_hold")]
    results = _compare(CandidateEvaluator(), raw, occupancy_grid=grid, raster_clearance_margin_m=0.15, **inputs)
    assert all(c.collision_eval.collision_free and c.collision_eval.min_clearance_m == 0.0 for c in results)
    assert all(c.cost_breakdown.unknown_space_proximity > 0.0 for c in results)


@pytest.mark.parametrize("case", ["oncoming", "unknown_expanding", "short_crosswise"])
def test_dynamic_actor_envelopes_and_forecast_end_parity(phase04_config, case):
    ego = SimEgoState(0, 0, 0, 8, 0, 0, 1)
    cfg = phase04_config.prediction
    provenance = VelocityProvenance.SIMULATOR_GROUND_TRUTH
    if case == "oncoming":
        obstacle = SimObstacleObservation(case, "car", 28, 0, 4.5, 1.8, math.pi, -14, 0, provenance)
    elif case == "unknown_expanding":
        obstacle = SimObstacleObservation(case, "car", 22, 2, 4.5, 1.8, 0)
    else:
        obstacle = SimObstacleObservation(case, "car", 24, 15, 4.5, 1.8, -math.pi / 2, 0, -8, provenance)
        cfg = replace(cfg, horizon_sec=1.0)
    predictions = MotionPredictor(cfg).predict_all([obstacle])
    actual, = _compare(CandidateEvaluator(phase04_config.feasibility), [_straight([0.0, 4.0], 8.0)],
                       **_inputs(ego, predictions=predictions))
    assert actual.collision_eval.colliding_object_ids == (case,)
    if case == "unknown_expanding":
        assert predictions[0].assumptions["horizon_envelope_capped"]
        assert actual.collision_eval.ttc_status == "unavailable_missing_corridor_metric_motion"
    elif case == "short_crosswise":
        assert 1.0 < actual.collision_eval.first_collision_t_sec <= 3.0


def _fixed_forecast(object_id: str, poses: tuple[PredictedPose, ...], *, size: float = 0.4) -> PredictedObjectTrajectory:
    return PredictedObjectTrajectory(object_id, "car", MotionHypothesisType.CONSTANT_VELOCITY,
                                     VelocityProvenance.SIMULATOR_GROUND_TRUTH, "observed", 4.0, 0.0, size, size, poses)


@pytest.mark.parametrize("gap_m", [0.02, 0.05, 0.0])
def test_near_miss_and_contact_clearances(phase04_config, gap_m):
    ego = SimEgoState(0, 0, 0, 4, 0, 0, 1)
    cfg = phase04_config.feasibility
    dy = 0.5 * VehicleDimensions().width_m + cfg.footprint_safety_buffer_m + 0.5 + gap_m
    actor = _fixed_forecast("co_moving", tuple(PredictedPose(t, 4.0 * t, dy, 0, 0, 0) for t in (0.0, 1.0)), size=1.0)
    far = replace(actor, object_id="far", poses=tuple(replace(p, y_m=400.0) for p in actor.poses))
    actual, = _compare(CandidateEvaluator(cfg), [_straight([0.0, 1.0], 4.0)],
                       **_inputs(ego, predictions=[far, actor]))
    assert actual.collision_eval.min_clearance_m == pytest.approx(gap_m, abs=1e-9)
    assert actual.collision_eval.colliding_object_ids == (() if gap_m else ("co_moving",))
    far_only, = _compare(CandidateEvaluator(cfg), [_straight([0.0, 1.0], 4.0)],
                         **_inputs(ego, predictions=[far]))
    assert far_only.collision_eval.min_clearance_m == 100.0


def test_subsample_sat_and_first_hit_across_rotated_actors(phase04_config):
    ego = SimEgoState(0, 0, 0, 0, 0, 0, 1)
    cfg = phase04_config.feasibility
    vehicle = VehicleDimensions()
    x = 0.5 * vehicle.length_m + cfg.footprint_safety_buffer_m + 0.2 - 0.003
    y = 0.5 * vehicle.width_m + cfg.footprint_safety_buffer_m + 0.2 - 0.003
    grazing = _fixed_forecast("diagonal_graze", (PredictedPose(0, x + 0.2, y - 0.2, 0, 0, 0),
                                                 PredictedPose(0.2, x - 0.2, y + 0.2, 0, 0, 0)))
    rotated = _fixed_forecast("crosswise_later", (PredictedPose(0, 4.0, 0, math.pi / 2, 0, 0),
                                                   PredictedPose(0.2, 2.60, 0, math.pi / 2, 0, 0)))
    actual, = _compare(CandidateEvaluator(cfg), [_straight([0.0, 0.2], 0.0)],
                       **_inputs(ego, predictions=[rotated, grazing, rotated]))
    assert actual.collision_eval.colliding_object_ids == ("crosswise_later", "diagonal_graze")
    assert actual.collision_eval.first_collision_t_sec == pytest.approx(0.1, abs=0.005 + 1e-9)


def test_angular_refinement_catches_rotating_envelope():
    ego = SimEgoState(0, 0, 0, 0, 0, 0, 1)
    vehicle = VehicleDimensions(length_m=0.6, width_m=0.6, wheelbase_m=0.4)
    actor = _fixed_forecast("rotating", (PredictedPose(0, 1.55, 1.55, 0, 0, 0),
                                         PredictedPose(0.2, 1.55, 1.55, math.pi / 2, 0, 0)))
    actor = replace(actor, length_m=4.5)
    cfg = replace(CandidateEvaluator().feas_cfg, footprint_safety_buffer_m=0.0)
    actual, = _compare(CandidateEvaluator(cfg), [_straight([0.0, 0.2], 0.0)],
                       **_inputs(ego, predictions=[actor], vehicle=vehicle))
    assert actual.collision_eval.colliding_object_ids == ("rotating",)
    assert 0.0 < actual.collision_eval.first_collision_t_sec < 0.2


@pytest.mark.parametrize(("speed", "violation"), [(0.8, False), (0.9, True)])
def test_restricted_semantic_road_speed_cap(speed, violation):
    ego = SimEgoState(0, 0, 0, speed, 0, 0, 1)
    grid = _free_grid()
    grid.grid.fill(STATE_TO_CODE[SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD])
    cfg = replace(CandidateEvaluator().feas_cfg, allow_observed_semantic_road_cautious=False)
    actual, = _compare(CandidateEvaluator(cfg), [_straight([0.0, 1.0], speed)], occupancy_grid=grid, **_inputs(ego))
    assert actual.unknown_space_interaction["semantic_road_speed_violation"] is violation


def test_empty_invalid_and_single_sample_candidates_between_sweeps():
    ego = SimEgoState(0, 0, 0, 0, 0, 0, 1)
    actor = _fixed_forecast("at_origin", (PredictedPose(0, 0, 0, 0, 0, 0), PredictedPose(0.2, 0, 0, 0, 0, 0)))
    inputs = _inputs(ego, predictions=[actor])
    raws = [_straight(times, 0.0, str(i)) for i, times in
            enumerate(((0.0, 0.2), (), (0.0, 0.0), (0.0,), (0.0, 0.1, 0.2), ()))]
    results = _compare(CandidateEvaluator(), raws, occupancy_grid=_free_grid(), **inputs)
    assert [c.collision_eval.colliding_object_ids for c in results] == [
        ("at_origin",), (), (), ("at_origin",), ("at_origin",), (),
    ]
    assert [c.geometric_valid for c in results] == [True, False, False, False, True, False]


def test_grouped_kinematics_preserve_mixed_layouts_and_violation_order():
    ego = SimEgoState(0, 0, 0, 8, 0, 0, 1)
    route = RouteIntent("red", ((0.0, 0.0), (25.0, 0.0)), 8.0, 3.2, stop_line_s_m=8.0, synthetic_traffic_control="red")
    bad = _straight((0.0, 1.0), 18.0)
    endpoint = replace(bad.points[-1], d_m=4.0, curvature_rad_per_m=0.25, accel_mps2=-5.0)
    bad = replace(bad, points=(bad.points[0], endpoint))
    legacy = tuple(field.astype(np.float32) for i, field in enumerate(_candidate_arrays(bad)) if i != 1)
    fallback = replace(bad, candidate_id="fallback", is_fallback=True, _arrays=legacy)
    results = _compare(CandidateEvaluator(), [bad, fallback, _straight((0.0, 0.4, 1.0), 2.0)], **_inputs(ego, route=route))
    assert results[0].constraint_violations == (
        "corridor_boundary_violation", "red_stop_line_violation", "speed_limit_exceeded",
        "curvature_limit_exceeded", "accel_limit_exceeded", "lateral_accel_limit_exceeded", "jerk_limit_exceeded",
    )
    assert results[1].constraint_violations == (
        "corridor_boundary_violation", "red_stop_line_violation", "speed_limit_exceeded",
        "curvature_limit_exceeded", "lateral_accel_limit_exceeded",
    )
    assert results[2].is_feasible


@pytest.mark.parametrize("resolution_m", [0.17, 0.40, 0.70])
def test_raster_bits_match_at_rotations_edges_and_duplicate_poses(resolution_m):
    rng = np.random.default_rng(508)
    grid = OccupancyGrid2D(OccupancyConfig(resolution_m=resolution_m))
    grid.grid[:] = rng.integers(0, 6, grid.grid.shape, dtype=np.uint8)
    grid._moving_occupied_mask[:] = rng.random(grid.grid.shape) < 0.2
    grid.static_occupied_mask[:] = rng.random(grid.grid.shape) < 0.1
    grid.mark_beyond_range(14.24)
    x, y, a = rng.uniform((-8.0, -17.0, -math.pi), (58.0, 17.0, math.pi), (600, 3)).T
    x = np.r_[x, 52.75, np.nextafter(52.75, np.inf), np.nextafter(52.75, -np.inf), 0.0, -0.0]
    y, a = np.r_[y, 0.0, 0.0, 0.0, 0.0, -0.0], np.r_[a, 0.0, 0.0, 0.0, 0.0, -0.0]
    idx = np.r_[rng.permutation(x.size), rng.integers(0, x.size, 350)]
    for dims in ((4.5, 1.85), (0.11, 0.09)):
        poses = (x[idx], y[idx], a[idx], *dims)
        expected = _reference_grid(grid).query_swept_poses_bitmask(*poses)
        np.testing.assert_array_equal(grid.query_swept_poses_bitmask(*poses), expected)
    grid.grid.fill(STATE_TO_CODE[SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD])
    grid.static_occupied_mask.fill(False)
    grid.reliable_range_x_m = None
    poses = (x[idx], y[idx], a[idx], 4.5, 1.85)
    np.testing.assert_array_equal(
        grid.query_swept_poses_bitmask(*poses), _reference_grid(grid).query_swept_poses_bitmask(*poses),
    )
