"""Phase 07 CPU collision batch for simulation-only planner experiments."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from src.contracts.planning import (
    OccupancyEvidence,
    OperatingMode,
    PlanningResult,
    PlanningSceneContext,
    RouteIntent,
    SimEgoState,
    SimObstacleObservation,
    VehicleDimensions,
    VelocityProvenance,
)
from src.contracts.spatial import SpatialMode
from src.planning import feasibility_and_collision as frozen
from src.planning.engine import PlanningArtifacts, PlanningEngine, PlanningEngineConfig
from src.planning.reference_path import ReferencePath
from src.prediction.motion_models import PredictedObjectTrajectory


def _pack_poses(pred: PredictedObjectTrajectory) -> tuple[np.ndarray, ...]:
    t, x, y, yaw, rx, ry = np.asarray([
        (p.t_sec, p.x_m, p.y_m, p.yaw_rad, p.radius_x_m, p.radius_y_m) for p in pred.poses
    ], dtype=np.float64).T
    if np.any(np.abs(np.diff(yaw)) > math.pi):
        yaw = np.unwrap(yaw)
    return t, x, y, yaw, rx, ry


def _actor_sweeps(
    sweep: tuple[np.ndarray, ...], ends: np.ndarray, interior: np.ndarray,
    forecasts: list[tuple[PredictedObjectTrajectory, tuple[np.ndarray, ...]]],
    ego_hl: float, ego_hw: float, check_budget: Callable[[], None],
) -> tuple[np.ndarray, np.ndarray, list[list[str]]]:
    ts, xs, ys, yaw, _ = sweep
    # Small actor sets and single-stop sweeps benefit from the frozen kernel's smaller working set.
    if len(forecasts) < 16 or ts.size < 512:
        return frozen._evaluate_actor_sweeps(sweep, ends, interior, forecasts, ego_hl, ego_hw, check_budget)
    clearance = np.full(ends.size - 1, 100.0)
    first_hit = np.full(ends.size - 1, np.inf)
    actor_ids: list[list[str]] = [[] for _ in clearance]

    order = np.lexsort((yaw, ys, xs, ts))
    sorted_times = ts[order]
    new_time = np.r_[True, sorted_times[1:] != sorted_times[:-1]]
    times = sorted_times[new_time]
    at = np.empty(ts.size, dtype=np.intp)
    at[order] = new_time.cumsum() - 1
    intervals = np.flatnonzero(interior)
    pair_keys, pair_at = np.unique(at[intervals] * times.size + at[intervals + 1], return_inverse=True)
    left, right = np.divmod(pair_keys, times.size)
    ex_step, ey_step = xs[intervals + 1] - xs[intervals], ys[intervals + 1] - ys[intervals]
    ego_radius = math.hypot(ego_hl, ego_hw)
    ego_turn = ego_radius * np.abs(yaw[intervals + 1] - yaw[intervals])
    ego_bound = (np.abs(ex_step) + np.abs(ey_step) + ego_turn).max(initial=0.0)
    nonempty = np.flatnonzero(ends[1:] > ends[:-1])
    starts = ends[nonempty]
    # SAT is identical for repeated poses at the same forecast time, regardless of speed.
    sx, sy, heading = xs[order], ys[order], yaw[order]
    distinct = new_time.copy()
    distinct[1:] |= (sx[1:] != sx[:-1]) | (sy[1:] != sy[:-1]) | (heading[1:] != heading[:-1])
    selected = order[distinct]
    restore = np.empty(ts.size, dtype=np.intp)
    restore[order] = distinct.cumsum() - 1
    unique_sweep = tuple(field[selected] for field in sweep)
    sample_times = at[selected]
    c1, s1 = np.cos(yaw[selected]), np.sin(yaw[selected])

    boxes = []
    motion = []
    for pred, poses in forecasts:
        check_budget()
        box = frozen._forecast_boxes(times, pred, poses)
        boxes.append(box)
        motion.append(frozen._actor_interval_motion(times, left, right, box, pred, poses[0][-1]))
    ox, oy, oyaw, hl, hw = np.moveaxis(np.asarray(boxes), 1, 0)
    c2, s2 = np.cos(oyaw), np.sin(oyaw)
    radius_sum = ego_radius + np.hypot(hl, hw)
    mx, my, turn, growth = np.moveaxis(np.asarray(motion), 1, 0)
    refine_ceiling = ego_bound + (np.abs(mx) + np.abs(my) + turn + growth).max(axis=1, initial=0.0) + 0.05

    bounds = []
    for coord in (xs, ys):
        lo, hi = np.full(times.size, np.inf), np.full(times.size, -np.inf)
        np.minimum.at(lo, at, coord)
        np.maximum.at(hi, at, coord)
        bounds.append((lo, hi))
    (xmin, xmax), (ymin, ymax) = bounds
    dx_lo, dx_hi, dy_lo, dy_hi = ox - xmax, ox - xmin, oy - ymax, oy - ymin
    dx = np.maximum(np.maximum(-dx_hi, dx_lo), 0.0)
    dy = np.maximum(np.maximum(-dy_hi, dy_lo), 0.0)
    # An ego SAT axis projects at least distance / sqrt(2), and both projections
    # of the box radii sum to at most radius_sum. Use slack for roundoff.
    lower = np.hypot(dx, dy) / 1.5 - radius_sum * (1.0 + 1e-14)
    # Project the ego center bounds on the actor axes for a tighter conservative screen.
    for ax, ay, half_extent in ((c2, s2, hl), (-s2, c2, hw)):
        x1, x2, y1, y2 = dx_lo * ax, dx_hi * ax, dy_lo * ay, dy_hi * ay
        proj_lo = np.minimum(x1, x2) + np.minimum(y1, y2)
        proj_hi = np.maximum(x1, x2) + np.maximum(y1, y2)
        lower = np.maximum(lower, np.maximum(proj_lo, -proj_hi) - (half_extent + ego_radius * (1.0 + 1e-14)))
    lower_bound = lower.min(axis=1)

    # Limit temporary SAT arrays without losing the original object ordering.
    for end in range(1, len(forecasts) + 4, 4):
        check_budget()
        indices = np.arange(max(0, end - 4), min(end, len(forecasts)))
        limit = np.maximum(refine_ceiling[indices], clearance[nonempty].max()) + 1e-9
        relevant = ~(lower_bound[indices] > limit)
        nearby = indices[relevant]
        if not nearby.size:
            continue
        pred, poses = forecasts[nearby[0]]
        keep = ~(lower[nearby[:, None], sample_times] > limit[relevant, None])
        if np.count_nonzero(keep) * 2 < keep.size:
            row, sample = np.nonzero(keep)
            actor_index, time_index = nearby[row], sample_times[sample]
            seps = np.full(keep.shape, np.inf)
            seps[row, sample] = frozen._prediction_separations(
                tuple(field[sample] for field in unique_sweep), pred, poses, ego_hl, ego_hw, c1[sample], s1[sample],
                boxes=tuple(field[actor_index, time_index] for field in (ox, oy, oyaw, hl, hw)),
                actor_trig=(c2[actor_index, time_index], s2[actor_index, time_index]),
            )
        else:
            actor_index = nearby[:, None]
            seps = frozen._prediction_separations(
                unique_sweep, pred, poses, ego_hl, ego_hw, c1, s1,
                boxes=tuple(field[actor_index, sample_times] for field in (ox, oy, oyaw, hl, hw)),
                actor_trig=(c2[actor_index, sample_times], s2[actor_index, sample_times]),
            )
        check_budget()
        for actor, unique_sep in zip(nearby, seps):
            sep = unique_sep[restore]
            pred, poses = forecasts[actor]
            endpoint = np.minimum(sep[intervals], sep[intervals + 1])
            if not np.isfinite(refine_ceiling[actor]):
                needs_motion = endpoint > 0.0
            else:
                needs_motion = (endpoint > 0.0) & (endpoint < refine_ceiling[actor])
            hit_times = ts
            if needs_motion.any():
                pair = pair_at[needs_motion]
                relative = np.hypot(mx[actor, pair] - ex_step[needs_motion], my[actor, pair] - ey_step[needs_motion])
                travel = relative + ego_turn[needs_motion] + turn[actor, pair] + growth[actor, pair]
                hit_times = frozen._refine_close_intervals(
                    sweep, sep, intervals[needs_motion], travel, pred, poses, ego_hl, ego_hw, check_budget,
                )
            minima = np.minimum.reduceat(sep, starts)
            closer = minima < clearance[nonempty]
            clearance[nonempty[closer]] = minima[closer]
            for i in nonempty[minima <= 0.0]:
                first = ends[i] + np.flatnonzero(sep[ends[i]:ends[i + 1]] <= 0.0)[0]
                first_hit[i] = min(first_hit[i], hit_times[first])
                if pred.object_id not in actor_ids[i]:
                    actor_ids[i].append(pred.object_id)
    return clearance, first_hit, actor_ids


class BatchFeasibilityEvaluatorV7(frozen.CandidateEvaluator):
    """Reuse frozen sweep construction, raster certification, hard checks and costs."""

    _prediction_source: Sequence[PredictedObjectTrajectory] | None = None
    _packed_forecasts: list[tuple[PredictedObjectTrajectory, tuple[np.ndarray, ...]]] | None = None

    def evaluate_batch(
        self,
        raw_candidates: Sequence[frozen.RawCandidate],
        *,
        ego: SimEgoState,
        route: RouteIntent,
        vehicle: VehicleDimensions,
        occupancy_grid: frozen.OccupancyGrid2D | None,
        predictions: Sequence[PredictedObjectTrajectory],
        behavior: frozen.BehaviorDecision,
        prev_selected_d: float | None = None,
        ttc_pair: tuple[float | None, str] | None = None,
        raster_clearance_margin_m: float = 0.0,
        deadline_budget: frozen.DeadlineBudget | None = None,
    ) -> list[frozen.TrajectoryCandidate]:
        # The frozen batch calls its actor sweep at module scope. Keep its orchestration here
        # so changing the SAT dispatch requires no mutation of the frozen evaluator.
        if not raw_candidates:
            return []

        def check_budget() -> None:
            if deadline_budget is not None:
                clock, t_start, deadline_ms = deadline_budget
                if (clock() - t_start) * 1000.0 > deadline_ms:
                    raise frozen.EvaluationDeadlineExceeded

        check_budget()
        cfg = self.feas_cfg
        ego_hl = 0.5 * vehicle.length_m + cfg.footprint_safety_buffer_m
        ego_hw = 0.5 * vehicle.width_m + cfg.footprint_safety_buffer_m
        # The primary and fallback batches may share the same predictions on one tick.
        forecasts = self._packed_forecasts if predictions is self._prediction_source else None
        if forecasts is None:
            forecasts = []
            for pred in predictions:
                check_budget()
                if pred.poses:
                    forecasts.append((pred, _pack_poses(pred)))
            if self._prediction_source is not None:
                self._prediction_source, self._packed_forecasts = predictions, forecasts
        knots = np.unique(np.concatenate([arrays[0] for _, arrays in forecasts])) if forecasts else np.empty(0)
        horizon = max((raw.points[-1].t_sec for raw in raw_candidates if raw.points), default=0.0)
        obs_corner_speed = max((frozen._prediction_corner_speed(pred, arrays, horizon) for pred, arrays in forecasts), default=0.0)
        occupied_code = frozen.STATE_TO_CODE[frozen.SpatialEvidenceState.OCCUPIED]
        has_static = has_occupied = False
        if occupancy_grid is not None:
            occupied = occupancy_grid.grid == occupied_code
            has_static = bool(occupancy_grid._effective_static_occupancy(occupied).any())
            has_occupied = has_static or bool(occupied.any())
        if has_occupied:
            knots = np.union1d(knots, [frozen._MOVING_RASTER_END_SEC])
        step_m = cfg.collision_substep_m
        if occupancy_grid is not None:
            step_m = min(step_m, occupancy_grid.config.resolution_m)

        arrays_by_candidate = [frozen._candidate_arrays(raw) for raw in raw_candidates]
        sweeps: list[tuple[np.ndarray, ...]] = []
        valid_arrays = []
        time_grids: dict = {}
        merged_times: dict = {}
        ego_corner_r = math.hypot(ego_hl, ego_hw)
        for raw, arrays in zip(raw_candidates, arrays_by_candidate):
            check_budget()
            ts, _, _, xs, ys, yaw, _, speeds, _, _ = arrays
            valid = np.isfinite(arrays).all() and ((ts[1:] - ts[:-1]) > 0.0).all()
            valid_arrays.append(valid)
            if valid:
                sweep = frozen._interpolate_swept_arrays(
                    (), step_m, (ts, xs, ys, yaw, speeds), ego_corner_r=ego_corner_r,
                    obstacle_corner_speed_mps=obs_corner_speed, max_time_step_sec=0.04 if obs_corner_speed > 1.0 else None,
                    yaw_already_unwrapped=raw._arrays is not None and len(raw._arrays) == 10, time_grids=time_grids,
                )
                sweeps.append(frozen._with_forecast_knots(sweep[:5], knots, merged_times))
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
        masks = raster_clearance_hits = raster_hit_times = None
        check_budget()
        if occupancy_grid is not None:
            c, s = math.cos(ego.yaw_rad), math.sin(ego.yaw_rad)
            dx, dy = xs - ego.x_m, ys - ego.y_m
            ego_local = (dx * c + dy * s, -dx * s + dy * c, yaws - ego.yaw_rad)
            masks = occupancy_grid.query_swept_poses_bitmask(*ego_local, vehicle.length_m, vehicle.width_m)
            if has_occupied:
                occupied_at = np.ones(ts.size, dtype=bool) if has_static else ts <= frozen._MOVING_RASTER_END_SEC + 1e-9
                raster_hit_times = frozen._refine_raster_intervals(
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
                    raster_clearance_hits[active] = frozen._occupied_raster_hits(expanded, ts[active])
        actor_clearance, actor_first_hit, actor_ids = _actor_sweeps(
            batch_sweep, ends, interior, forecasts, ego_hl, ego_hw, check_budget,
        )

        route_length = sum(math.dist(p, q) for p, q in zip(route.reference_path_xy, route.reference_path_xy[1:]))
        red_front_limit = None
        if route.synthetic_traffic_control == "red" and route.stop_line_s_m is not None:
            ego_s = ReferencePath(route.reference_path_xy).project_xy_to_frenet(ego.x_m, ego.y_m)[0]
            ego_front = ego_s + 0.5 * vehicle.length_m
            if ego_front <= route.stop_line_s_m + 0.5:
                red_front_limit = max(ego_front, route.stop_line_s_m + 0.35)

        ttc = frozen.compute_metric_ttc(ego, vehicle, predictions) if ttc_pair is None else ttc_pair
        constraints = frozen._check_candidate_constraints(
            raw_candidates, arrays_by_candidate, valid_arrays, ego, vehicle, route, cfg,
            route_length, red_front_limit, check_budget,
        )
        results = []
        for i, raw in enumerate(raw_candidates):
            check_budget()
            segment = slice(ends[i], ends[i + 1])
            results.append(self._evaluate(
                raw, arrays_by_candidate[i], valid_arrays[i], sweeps[i],
                None if masks is None else masks[segment],
                raster_clearance_hits is not None and bool(raster_clearance_hits[segment].any()),
                math.inf if raster_hit_times is None else float(raster_hit_times[segment].min(initial=np.inf)),
                actor_clearance[i], actor_first_hit[i], tuple(actor_ids[i]),
                ego, behavior, *constraints[i], prev_selected_d, ttc,
            ))
        check_budget()
        return results


class ExperimentalPlanningEngineV7(PlanningEngine):
    """Keep frozen planning and deadline policy with a versioned CPU evaluator."""

    def __init__(self, config: PlanningEngineConfig | None = None, clock_fn: Callable[[], float] = perf_counter) -> None:
        super().__init__(config, clock_fn)
        self.evaluator = BatchFeasibilityEvaluatorV7(self.config.feasibility, self.config.cost_weights)

    def plan_with_artifacts(self, context: PlanningSceneContext) -> tuple[PlanningResult, PlanningArtifacts]:
        evaluator = self.evaluator
        evaluator._prediction_source = ()
        try:
            return super().plan_with_artifacts(context)
        finally:
            evaluator._prediction_source = evaluator._packed_forecasts = None


def _high_density_context(count: int, seed: int, *, curved: bool = False) -> PlanningSceneContext:
    rng = np.random.default_rng(seed)

    def road_y(x: float) -> float:
        return 0.0015 * x**2 if curved else 0.0

    road = [(float(x), road_y(x)) for x in range(-5, 61, 5)]
    corridor = [[x, y - 5.0] for x, y in road] + [[x, y + 5.0] for x, y in reversed(road)]
    obstacles = []
    for i in range(count):
        x = 22.0 + 4.65 * (i // 7) + rng.uniform(-0.4, 0.4)
        lateral = (0.0, 6.0, -6.0, 3.8, -3.8, 9.0, -9.0)[i % 7]
        speed = (5.0, 0.0, None)[i % 3]
        obstacles.append(SimObstacleObservation(
            object_id=f"actor-{i}", canonical_class="car", x_m=x, y_m=road_y(x) + lateral,
            length_m=4.4, width_m=1.8, yaw_rad=float(rng.uniform(-0.25, 0.25)),
            vx_mps=speed, vy_mps=0.0 if speed is not None else None,
            velocity_provenance=VelocityProvenance.SIMULATOR_GROUND_TRUTH if speed is not None else VelocityProvenance.UNKNOWN,
            bound_x_m=float(rng.uniform(0.15, 0.45)), bound_y_m=0.2,
        ))
    return PlanningSceneContext(
        simulation_run_id=f"v7-bench-{seed}", scenario_id=f"density-{count}", frame_id=1, simulation_timestamp_sec=1.0,
        operating_mode=OperatingMode.SIM_ORACLE, spatial_mode=SpatialMode.METRIC_ESTIMATED, calibration_status="verified",
        provenance={"simulation_only": True, "is_real_world_footage": False},
        ego_state=SimEgoState(0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 1.0), vehicle_dimensions=VehicleDimensions(),
        route_intent=RouteIntent("bench", tuple((float(x), road_y(x)) for x in range(0, 151, 5)), 9.0, 3.2, "lane_follow"),
        obstacles=obstacles,
        occupancy_evidence=OccupancyEvidence(
            -5.0, 55.0, -14.0, 14.0, 0.4, known_free_polygons_xy=[corridor],
            unknown_regions_xy=[[[20., -4.8], [26., -4.8], [26., -2.6], [20., -2.6]]],
            occluded_regions_xy=[[[18., 3.3], [23., 3.3], [23., 4.8], [18., 4.8]]],
            outside_valid_range_x_m=50.0,
        ),
    )


def _latencies(samples: list[float]) -> dict[str, float]:
    p50, p95, p99 = np.percentile(samples, (50, 95, 99))
    return {"mean": float(np.mean(samples)), "p50": float(p50), "p95": float(p95), "p99": float(p99), "max": max(samples)}


def _planner_parity(
    reference: tuple[PlanningResult, PlanningArtifacts], experimental: tuple[PlanningResult, PlanningArtifacts],
) -> dict[str, bool | int | float]:
    a, a_artifacts = reference
    b, b_artifacts = experimental
    a_candidates = {c.candidate_id: c for c in a_artifacts.evaluated_candidates}
    b_candidates = {c.candidate_id: c for c in b_artifacts.evaluated_candidates}
    common = a_candidates.keys() & b_candidates.keys()
    return {
        "behavior_state_match": a.planner_state == b.planner_state,
        "selected_candidate_id_match": (a.selected_candidate.candidate_id if a.selected_candidate else None)
        == (b.selected_candidate.candidate_id if b.selected_candidate else None),
        "feasible_set_exact_match": {i for i, c in a_candidates.items() if c.is_feasible}
        == {i for i, c in b_candidates.items() if c.is_feasible},
        "max_clearance_diff_m": max((abs(a_candidates[i].collision_eval.min_clearance_m
                                         - b_candidates[i].collision_eval.min_clearance_m) for i in common), default=0.0),
        "collision_verdict_exact_match": a_candidates.keys() == b_candidates.keys() and all(
            a_candidates[i].collision_eval.collision_free == b_candidates[i].collision_eval.collision_free for i in common
        ),
        "candidate_coverage_exact_match": a_candidates.keys() == b_candidates.keys(),
        "matched_candidates_compared": len(common),
    }


def _deadline_flags(result: PlanningResult, caller_ms: float, deadline_ms: float) -> tuple[bool, bool]:
    late = result.fallback_reason == "deadline_overrun_fail_closed"
    return caller_ms > deadline_ms or late, late


def run_matched_high_density_benchmark(
    obstacle_counts: Sequence[int] = (0, 1, 3, 5, 6, 10, 12, 20, 30, 40),
    warmup: int = 5,
    iterations: int = 30,
    seed: int = 42,
    *,
    capture_publication: bool = False,
) -> dict[str, Any]:
    """Compare paired, independent planning ticks on the same immutable scene inputs."""
    from time import perf_counter_ns
    from src.simulation_adapters import PlanAcceptanceStatus, PlannerControlAdapter, SimulatorFaultPolicy

    counts = tuple(obstacle_counts)
    if (warmup < 0 or iterations < 1 or not counts or len(set(counts)) != len(counts)
            or any(count < 0 for count in counts)):
        raise ValueError("Benchmark requires distinct nonnegative obstacle counts, nonnegative warmup and positive iterations.")
    cfg = PlanningEngineConfig.from_yaml(Path(__file__).resolve().parents[2] / "configs" / "phase04_planning.yaml")
    deadline_ms = 40.0
    report: dict[str, Any] = {"seed": seed, "warmup": warmup, "iterations": iterations, "deadline_ms": deadline_ms}
    if capture_publication:
        report["publication_attempts"] = []
    scenes = {count: _high_density_context(count, seed) for count in counts}
    for policy, enforced in (("unconstrained", False), ("enforced", True)):
        config = replace(cfg, seed=seed, fallback=replace(cfg.fallback, deadline_ms=deadline_ms,
                                                        enforce_wallclock_deadline=enforced))
        engines = {"frozen": PlanningEngine(config), "v7": ExperimentalPlanningEngineV7(config)}
        adapter = PlannerControlAdapter(policy=SimulatorFaultPolicy(
            enforce_planner_deadline=enforced, planner_deadline_ms=deadline_ms,
        )) if capture_publication else None
        report[policy] = {}
        for count, scene in scenes.items():
            measurements = {name: [] for name in engines}
            parity = []
            for trial in range(warmup + iterations):
                outputs = {}
                order = tuple(engines) if trial % 2 == 0 else tuple(reversed(engines))
                for name in order:
                    engine = engines[name]
                    engine.reset()
                    if adapter is not None:
                        adapter.reset()
                    started_ns = perf_counter_ns()
                    start = perf_counter()
                    result, artifacts = engine.plan_with_artifacts(scene)
                    caller_ms = (perf_counter() - start) * 1000.0
                    if result.fallback_reason and result.fallback_reason.startswith("planner_exception:"):
                        raise RuntimeError(f"{name} benchmark failed for {count} obstacles: {result.fallback_reason}")
                    if trial >= warmup:
                        miss, late = _deadline_flags(result, caller_ms, deadline_ms)
                        if adapter is not None:
                            internal = late
                            status, reason = adapter.validate_and_ingest_plan(
                                result, sim_time_sec=scene.simulation_timestamp_sec, simulation_run_id=scene.simulation_run_id,
                                scenario_id=scene.scenario_id, compute_latency_ms=caller_ms, attempt_started_ns=started_ns,
                            )
                            checked = adapter.last_publication_check_ns
                            accepted = status in (PlanAcceptanceStatus.ACCEPTED_NEW_PLAN, PlanAcceptanceStatus.ACCEPTED_FALLBACK_STOP_PLAN)
                            handoff_ms = (checked - started_ns) / 1e6 if checked is not None else None
                            late = status is PlanAcceptanceStatus.REJECTED_LATE_PLAN
                            miss = miss or late or (handoff_ms is not None and handoff_ms > deadline_ms)
                            report["publication_attempts"].append({
                                "attempt_id": f"{policy}:{count}:{trial - warmup}:{name}", "engine": name,
                                "obstacles": count, "start_monotonic_ns": started_ns,
                                "internal_compute_ms": result.planning_latency_ms, "caller_duration_ms": caller_ms,
                                "handoff_checked_monotonic_ns": checked, "publication_monotonic_ns": checked if accepted else None,
                                "budget_ms": deadline_ms, "wallclock_enforced": enforced, "internal_rejected": internal,
                                "publication_rejected": late, "controller_acceptance": status.value, "accepted": accepted,
                                "fallback_plan_accepted": status is PlanAcceptanceStatus.ACCEPTED_FALLBACK_STOP_PLAN,
                                "rejection_reason": None if accepted else reason, "deadline_missed": miss,
                            })
                            if enforced and accepted and miss:
                                raise AssertionError("Late plan accepted at controller handoff")
                        else:
                            accepted = result.selected_candidate is not None
                        measurements[name].append((result.planning_latency_ms, caller_ms, miss, late, accepted))
                        outputs[name] = result, artifacts
                if trial >= warmup:
                    parity.append(_planner_parity(outputs["frozen"], outputs["v7"]))
            row = {}
            for name, samples in measurements.items():
                compute, caller, misses, late, valid = zip(*samples)
                row[name] = {
                    "compute_latency_ms": _latencies(list(compute)),
                    "caller_latency_ms": _latencies(list(caller)),
                    "compute_deadline_overruns": sum(ms > deadline_ms for ms in compute),
                    "caller_deadline_overruns": sum(ms > deadline_ms for ms in caller),
                    "deadline_misses": sum(misses),
                    "deadline_met": iterations - sum(misses),
                    "late_plan_rejections": sum(late),
                    "valid_plan_availability_pct": 100.0 * sum(valid) / iterations,
                }
            row["parity"] = {
                key: (max(p[key] for p in parity) if key == "max_clearance_diff_m" else
                      sum(p[key] for p in parity) if key == "matched_candidates_compared" else all(p[key] for p in parity))
                for key in parity[0]
            }
            report[policy][count] = row
    return report
