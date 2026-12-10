"""Independent ground-truth evaluator for Phase 05 closed-loop simulation (Workstream N).

CRITICAL INDEPENDENCE GUARANTEE:
- Imports ZERO functions or classes from `src.planning.feasibility_and_collision` or `src.planning.*`.
- Evaluates the ACTUAL EXECUTED ego trajectory (`SimVehicleState` ground truth) against
  ground-truth traffic actors (`SimActorSnapshot`) and road geometry (`SyntheticRoadWorld`),
  never trusting planner self-reported feasibility or collision flags.
- Uses continuous sub-stepped (`<= 0.01 s`) exact convex polygon intersection and distance
  computation so fast-moving collisions between discrete physics ticks cannot slip through.
- Enforces strict separation between:
  * COMPLETED_COLLISION_FREE
  * PHYSICAL_STANDSTILL
  * SIMULATOR_PAUSED (never counted as physical stop or collision-free pass)
  * NO_VALID_PLAN_TERMINATION
  * DEADLINE_TERMINATION
  * COLLISION
  * ROUTE_COMPLETION_FAILURE
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from src.contracts.simulation import (
    SIMULATION_ONLY_STAMP,
    SIMULATION_SCHEMA_VERSION,
    SimActorSnapshot,
    SimulationMode,
    SimulationOutcomeCategory,
    SimVehicleState,
    VehicleParameters,
)
from simulation.scenarios.phase05_catalog import Phase05ScenarioSpec
from simulation.world.road import SyntheticRoadWorld


# =====================================================================
# Standalone 2D Convex Polygon Geometry (Independent of Planner SAT)
# =====================================================================

def oriented_box_corners(
    x_m: float,
    y_m: float,
    yaw_rad: float,
    length_m: float,
    width_m: float,
) -> np.ndarray:
    """Return CCW (4, 2) world-frame corners of an oriented rectangle centered at (x_m, y_m)."""
    hl = 0.5 * float(length_m)
    hw = 0.5 * float(width_m)
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    # CCW: front-right -> front-left -> rear-left -> rear-right
    local = np.array(
        [
            [hl, -hw],
            [hl, hw],
            [-hl, hw],
            [-hl, -hw],
        ],
        dtype=np.float64,
    )
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([x_m, y_m], dtype=np.float64)


def _point_to_segment_dist_sq(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-18:
        ex = px - ax
        ey = py - ay
        return ex * ex + ey * ey
    t = ((px - ax) * dx + (py - ay) * dy) / denom
    t = max(0.0, min(1.0, t))
    cx = ax + t * dx
    cy = ay + t * dy
    ex = px - cx
    ey = py - cy
    return ex * ex + ey * ey


def point_in_polygon(px: float, py: float, poly: np.ndarray) -> bool:
    """Ray-casting point-in-polygon check (boundary inclusive)."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    for i in range(n):
        x1, y1 = float(poly[i, 0]), float(poly[i, 1])
        x2, y2 = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
        if _point_to_segment_dist_sq(px, py, x1, y1, x2, y2) <= 1e-12:
            return True
        if (y1 > py) != (y2 > py):
            x_intersect = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_intersect:
                inside = not inside
    return inside


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def _orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    def _on_seg(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            min(p[0], r[0]) - 1e-12 <= q[0] <= max(p[0], r[0]) + 1e-12
            and min(p[1], r[1]) - 1e-12 <= q[1] <= max(p[1], r[1]) + 1e-12
        )

    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    if (o1 * o2 < 0.0) and (o3 * o4 < 0.0):
        return True
    if abs(o1) <= 1e-12 and _on_seg(a, c, b):
        return True
    if abs(o2) <= 1e-12 and _on_seg(a, d, b):
        return True
    if abs(o3) <= 1e-12 and _on_seg(c, a, d):
        return True
    if abs(o4) <= 1e-12 and _on_seg(c, b, d):
        return True
    return False


def compute_polygon_distance_m(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Exact Euclidean distance in meters between two 2D polygons (`0.0` if overlapping/touching)."""
    # Fast AABB pre-check for separation is NOT used to skip exact distance when close,
    # only edge intersection + vertex-in-polygon + vertex-to-edge minimum distance.
    na = len(poly_a)
    nb = len(poly_b)
    if na < 3 or nb < 3:
        return float("inf")

    # 1. Check edge-edge intersections
    for i in range(na):
        a1 = poly_a[i]
        a2 = poly_a[(i + 1) % na]
        for j in range(nb):
            b1 = poly_b[j]
            b2 = poly_b[(j + 1) % nb]
            if _segments_intersect(a1, a2, b1, b2):
                return 0.0

    # 2. Check vertex containment (one polygon strictly inside another)
    if point_in_polygon(float(poly_a[0, 0]), float(poly_a[0, 1]), poly_b):
        return 0.0
    if point_in_polygon(float(poly_b[0, 0]), float(poly_b[0, 1]), poly_a):
        return 0.0

    # 3. Exact minimum vertex-to-edge distance
    best_sq = float("inf")
    for i in range(na):
        px, py = float(poly_a[i, 0]), float(poly_a[i, 1])
        for j in range(nb):
            ax, ay = float(poly_b[j, 0]), float(poly_b[j, 1])
            bx, by = float(poly_b[(j + 1) % nb, 0]), float(poly_b[(j + 1) % nb, 1])
            d2 = _point_to_segment_dist_sq(px, py, ax, ay, bx, by)
            if d2 < best_sq:
                best_sq = d2
    for j in range(nb):
        px, py = float(poly_b[j, 0]), float(poly_b[j, 1])
        for i in range(na):
            ax, ay = float(poly_a[i, 0]), float(poly_a[i, 1])
            bx, by = float(poly_a[(i + 1) % na, 0]), float(poly_a[(i + 1) % na, 1])
            d2 = _point_to_segment_dist_sq(px, py, ax, ay, bx, by)
            if d2 < best_sq:
                best_sq = d2
    return math.sqrt(max(0.0, best_sq))


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def _lerp_angle(a: float, b: float, alpha: float) -> float:
    return _wrap_angle(a + alpha * _wrap_angle(b - a))


# =====================================================================
# Data Records
# =====================================================================

@dataclass(frozen=True)
class CollisionEventRecord:
    sim_time_sec: float
    actor_id: str
    actor_class: str
    impact_speed_mps: float
    ego_x_m: float
    ego_y_m: float
    ego_yaw_rad: float
    actor_x_m: float
    actor_y_m: float
    min_clearance_m: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sim_time_sec": float(self.sim_time_sec),
            "actor_id": self.actor_id,
            "actor_class": self.actor_class,
            "impact_speed_mps": float(self.impact_speed_mps),
            "ego_x_m": float(self.ego_x_m),
            "ego_y_m": float(self.ego_y_m),
            "ego_yaw_rad": float(self.ego_yaw_rad),
            "actor_x_m": float(self.actor_x_m),
            "actor_y_m": float(self.actor_y_m),
            "min_clearance_m": float(self.min_clearance_m),
        }


@dataclass(frozen=True)
class ExecutedTickRecord:
    """Per-physics-tick ground-truth state and telemetry passed to the independent evaluator."""

    step_index: int
    sim_time_sec: float
    dt_sec: float
    ego_true: SimVehicleState
    actors_true: tuple[SimActorSnapshot, ...]
    traffic_light_state: str | None = None
    stop_line_s_m: float | None = None
    paused: bool = False
    # Optional reference tracking values (against planned trajectory or road centerline)
    ref_x_m: float | None = None
    ref_y_m: float | None = None
    ref_yaw_rad: float | None = None
    ref_speed_mps: float | None = None
    # Planning & controller event telemetry
    planner_ran: bool = False
    planner_valid: bool = False
    planner_fallback: bool = False
    planner_null: bool = False
    planner_latency_ms: float | None = None
    planner_deadline_missed: bool = False
    planner_late_discarded: bool = False
    controller_ran: bool = False
    controller_latency_ms: float | None = None
    controller_deadline_missed: bool = False
    fallback_control_active: bool = False
    observation_age_sec: float | None = None
    trajectory_age_sec: float | None = None
    # Optional unknown-space violation signal evaluated from active world/BEV unknown regions
    unknown_space_entered: bool | None = None
    # Optional neural perception frame evaluation metrics
    neural_metrics: dict[str, Any] | None = None
    # Optional fault / termination tags
    fault_active: bool = False
    termination_reason: str | None = None
    executed_occupancy: dict[str, Any] | None = None
    publication_attempt: dict[str, Any] | None = None


@dataclass(frozen=True)
class ThresholdCheckResult:
    passed: bool
    checks: dict[str, bool]
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": dict(self.checks),
            "failure_reasons": list(self.failure_reasons),
        }


@dataclass(frozen=True)
class IndependentEvaluationReport:
    schema_version: str
    provenance: str
    scenario_id: str
    suite: str
    category: str
    simulation_mode: str
    seed: int
    outcome: SimulationOutcomeCategory
    termination_reason: str
    # Safety
    collision_count: int
    first_collision_time_sec: float | None
    collision_events: tuple[CollisionEventRecord, ...]
    min_clearance_m: float
    lane_boundary_violation_count: int
    lane_boundary_violation_duration_sec: float
    max_lane_excursion_m: float
    unknown_space_violation_count: int
    unknown_space_violation_duration_sec: float
    red_light_violation: bool
    # Completion & physical stop semantics
    sim_duration_sec: float
    total_steps: int
    initial_s_m: float
    final_s_m: float
    progress_m: float
    target_progress_m: float
    route_completion_ratio: float
    physical_standstill_reached: bool
    standstill_time_sec: float | None
    standstill_s_m: float | None
    simulator_paused_at_end: bool
    early_termination: bool
    unnecessary_stop: bool
    recovery_observed: bool
    # Tracking & smoothness (actual executed vehicle state)
    cross_track_rmse_m: float
    max_abs_cross_track_m: float
    heading_rmse_rad: float
    max_abs_heading_error_rad: float
    speed_rmse_mps: float
    max_abs_speed_error_mps: float
    max_abs_accel_mps2: float
    rms_accel_mps2: float
    max_abs_jerk_mps3: float
    rms_jerk_mps3: float
    max_abs_steering_rad: float
    rms_steering_rate_rad_s: float
    # Timing & freshness
    planning_ticks: int
    planning_valid_count: int
    planning_fallback_count: int
    planning_null_count: int
    planning_deadline_miss_count: int
    planning_late_discarded_count: int
    controller_deadline_miss_count: int
    planning_latency_p50_ms: float | None
    planning_latency_p95_ms: float | None
    planning_latency_max_ms: float | None
    controller_latency_p50_ms: float | None
    controller_latency_p95_ms: float | None
    controller_latency_max_ms: float | None
    max_observation_age_sec: float
    mean_observation_age_sec: float
    max_trajectory_age_sec: float
    mean_trajectory_age_sec: float
    # Neural perception summary (if SIM_NEURAL_CAMERA)
    neural_summary: dict[str, Any] | None = None
    # Frozen threshold evaluation
    threshold_check: ThresholdCheckResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "provenance": self.provenance,
            "scenario_id": self.scenario_id,
            "suite": self.suite,
            "category": self.category,
            "simulation_mode": self.simulation_mode,
            "seed": self.seed,
            "outcome": self.outcome.value,
            "termination_reason": self.termination_reason,
            "collision_count": self.collision_count,
            "first_collision_time_sec": self.first_collision_time_sec,
            "collision_events": [e.to_dict() for e in self.collision_events],
            "min_clearance_m": round(self.min_clearance_m, 4) if math.isfinite(self.min_clearance_m) else None,
            "lane_boundary_violation_count": self.lane_boundary_violation_count,
            "lane_boundary_violation_duration_sec": round(self.lane_boundary_violation_duration_sec, 4),
            "max_lane_excursion_m": round(self.max_lane_excursion_m, 4),
            "unknown_space_violation_count": self.unknown_space_violation_count,
            "unknown_space_violation_duration_sec": round(self.unknown_space_violation_duration_sec, 4),
            "red_light_violation": self.red_light_violation,
            "sim_duration_sec": round(self.sim_duration_sec, 4),
            "total_steps": self.total_steps,
            "initial_s_m": round(self.initial_s_m, 4),
            "final_s_m": round(self.final_s_m, 4),
            "progress_m": round(self.progress_m, 4),
            "target_progress_m": round(self.target_progress_m, 4),
            "route_completion_ratio": round(self.route_completion_ratio, 4),
            "physical_standstill_reached": self.physical_standstill_reached,
            "standstill_time_sec": round(self.standstill_time_sec, 4) if self.standstill_time_sec is not None else None,
            "standstill_s_m": round(self.standstill_s_m, 4) if self.standstill_s_m is not None else None,
            "simulator_paused_at_end": self.simulator_paused_at_end,
            "early_termination": self.early_termination,
            "unnecessary_stop": self.unnecessary_stop,
            "recovery_observed": self.recovery_observed,
            "cross_track_rmse_m": round(self.cross_track_rmse_m, 4),
            "max_abs_cross_track_m": round(self.max_abs_cross_track_m, 4),
            "heading_rmse_rad": round(self.heading_rmse_rad, 4),
            "max_abs_heading_error_rad": round(self.max_abs_heading_error_rad, 4),
            "speed_rmse_mps": round(self.speed_rmse_mps, 4),
            "max_abs_speed_error_mps": round(self.max_abs_speed_error_mps, 4),
            "max_abs_accel_mps2": round(self.max_abs_accel_mps2, 4),
            "rms_accel_mps2": round(self.rms_accel_mps2, 4),
            "max_abs_jerk_mps3": round(self.max_abs_jerk_mps3, 4),
            "rms_jerk_mps3": round(self.rms_jerk_mps3, 4),
            "max_abs_steering_rad": round(self.max_abs_steering_rad, 4),
            "rms_steering_rate_rad_s": round(self.rms_steering_rate_rad_s, 4),
            "planning_ticks": self.planning_ticks,
            "planning_valid_count": self.planning_valid_count,
            "planning_fallback_count": self.planning_fallback_count,
            "planning_null_count": self.planning_null_count,
            "planning_deadline_miss_count": self.planning_deadline_miss_count,
            "planning_late_discarded_count": self.planning_late_discarded_count,
            "controller_deadline_miss_count": self.controller_deadline_miss_count,
            "planning_latency_p50_ms": round(self.planning_latency_p50_ms, 4) if self.planning_latency_p50_ms is not None else None,
            "planning_latency_p95_ms": round(self.planning_latency_p95_ms, 4) if self.planning_latency_p95_ms is not None else None,
            "planning_latency_max_ms": round(self.planning_latency_max_ms, 4) if self.planning_latency_max_ms is not None else None,
            "controller_latency_p50_ms": round(self.controller_latency_p50_ms, 4) if self.controller_latency_p50_ms is not None else None,
            "controller_latency_p95_ms": round(self.controller_latency_p95_ms, 4) if self.controller_latency_p95_ms is not None else None,
            "controller_latency_max_ms": round(self.controller_latency_max_ms, 4) if self.controller_latency_max_ms is not None else None,
            "max_observation_age_sec": round(self.max_observation_age_sec, 4),
            "mean_observation_age_sec": round(self.mean_observation_age_sec, 4),
            "max_trajectory_age_sec": round(self.max_trajectory_age_sec, 4),
            "mean_trajectory_age_sec": round(self.mean_trajectory_age_sec, 4),
            "neural_summary": self.neural_summary,
            "threshold_check": self.threshold_check.to_dict() if self.threshold_check is not None else None,
        }


# =====================================================================
# Independent Evaluator Engine
# =====================================================================

EVALUATOR_VERSION = "5.0.2-r511"


def _swept_convex_translation_hit(
    poly_a0: np.ndarray,
    disp_a: tuple[float, float],
    poly_b0: np.ndarray,
    disp_b: tuple[float, float],
) -> tuple[float, float] | None:
    """Exact continuous SAT for two linearly translating convex polygons over u in [0, 1].

    Returns (u_enter, u_exit) within [0, 1] if the polygons touch/overlap at any instant
    in [0, 1] (regardless of how brief the overlap is), or None if strictly separated.
    """
    rvx = disp_b[0] - disp_a[0]
    rvy = disp_b[1] - disp_a[1]
    t_enter = 0.0
    t_exit = 1.0
    for poly in (poly_a0, poly_b0):
        n = len(poly)
        for i in range(n):
            p1 = poly[i]
            p2 = poly[(i + 1) % n]
            ex = float(p2[0] - p1[0])
            ey = float(p2[1] - p1[1])
            norm = math.hypot(ex, ey)
            if norm < 1e-12:
                continue
            nx = -ey / norm
            ny = ex / norm
            proj_a = poly_a0[:, 0] * nx + poly_a0[:, 1] * ny
            proj_b = poly_b0[:, 0] * nx + poly_b0[:, 1] * ny
            a_min = float(np.min(proj_a))
            a_max = float(np.max(proj_a))
            b_min = float(np.min(proj_b))
            b_max = float(np.max(proj_b))
            lo_gap = a_min - b_max
            hi_gap = a_max - b_min
            vn = rvx * nx + rvy * ny
            if abs(vn) <= 1e-15:
                if hi_gap < -1e-12 or lo_gap > 1e-12:
                    return None
            elif vn > 0.0:
                t_enter = max(t_enter, lo_gap / vn)
                t_exit = min(t_exit, hi_gap / vn)
            else:
                t_enter = max(t_enter, hi_gap / vn)
                t_exit = min(t_exit, lo_gap / vn)
            if t_enter > t_exit + 1e-12:
                return None
    if t_enter <= t_exit + 1e-12:
        u_en = float(np.clip(t_enter, 0.0, 1.0))
        u_ex = float(np.clip(max(t_enter, t_exit), 0.0, 1.0))
        return u_en, u_ex
    return None


class IndependentGroundTruthEvaluator:
    """Evaluates executed closed-loop runs solely from ground-truth world physics & telemetry.

    Collision detection uses adaptive interval subdivision with a conservative corner-displacement
    Lipschitz bound (certified down to `min_substep_sec = 1e-4 s`) so fast sub-tick overlaps
    between discrete ticks cannot be missed, and stores ONLY exact polygon distances in
    `min_clearance_m` (never broad-phase lower bounds).
    """

    def __init__(
        self,
        vehicle_params: VehicleParameters | None = None,
        *,
        continuous_substep_sec: float = 0.01,
        min_substep_sec: float = 1e-4,
        standstill_speed_mps: float = 0.10,
        standstill_min_duration_sec: float = 0.20,
    ) -> None:
        self.vehicle_params = vehicle_params if vehicle_params is not None else VehicleParameters()
        if continuous_substep_sec <= 0.0 or min_substep_sec <= 0.0:
            raise ValueError("continuous_substep_sec and min_substep_sec must be positive")
        self.continuous_substep_sec = float(continuous_substep_sec)
        self.min_substep_sec = float(min_substep_sec)
        self.standstill_speed_mps = float(standstill_speed_mps)
        self.standstill_min_duration_sec = float(standstill_min_duration_sec)

    def _sweep_pair_interval(
        self,
        *,
        t0: float,
        dt: float,
        ego0: SimVehicleState,
        ego1: SimVehicleState,
        act0: SimActorSnapshot | None,
        act1: SimActorSnapshot,
        v_len: float,
        v_wid: float,
        current_min_clearance: float,
    ) -> tuple[float, float | None, tuple[float, float, float, float, float, float] | None]:
        """Adaptive conservative-bound polygon sweep over [t0, t0 + dt].

        Returns:
            (exact_min_dist_or_inf, earliest_hit_time_or_None, hit_pose_tuple_or_None)
            where hit_pose_tuple = (ex, ey, eyaw, espd, ax, ay).
        """
        r_ego = 0.5 * math.hypot(v_len, v_wid)
        r_act = 0.5 * math.hypot(act1.length_m, act1.width_m)
        r_sum = r_ego + r_act

        # Interpolate actor from act0 -> act1 (or static at act1 if newly spawned)
        ax0 = act0.x_m if act0 is not None else act1.x_m
        ay0 = act0.y_m if act0 is not None else act1.y_m
        ayaw0 = act0.yaw_rad if act0 is not None else act1.yaw_rad
        d_eyaw = _wrap_angle(ego1.yaw_rad - ego0.yaw_rad)
        d_ayaw = _wrap_angle(act1.yaw_rad - ayaw0)

        def eval_at(alpha: float) -> tuple[float, float, float, float, float, float, float]:
            ex = ego0.x_m + alpha * (ego1.x_m - ego0.x_m)
            ey = ego0.y_m + alpha * (ego1.y_m - ego0.y_m)
            eyaw = _wrap_angle(ego0.yaw_rad + alpha * d_eyaw)
            espd = ego0.speed_mps + alpha * (ego1.speed_mps - ego0.speed_mps)
            ax = ax0 + alpha * (act1.x_m - ax0)
            ay = ay0 + alpha * (act1.y_m - ay0)
            ayaw = _wrap_angle(ayaw0 + alpha * d_ayaw)
            ego_poly = oriented_box_corners(ex, ey, eyaw, v_len, v_wid)
            act_poly = oriented_box_corners(ax, ay, ayaw, act1.length_m, act1.width_m)
            dist = compute_polygon_distance_m(ego_poly, act_poly)
            return dist, ex, ey, eyaw, espd, ax, ay

        # Conservative total corner motion across full [0, 1] interval
        full_motion = (
            math.hypot(ego1.x_m - ego0.x_m, ego1.y_m - ego0.y_m)
            + r_ego * abs(d_eyaw)
            + math.hypot(act1.x_m - ax0, act1.y_m - ay0)
            + r_act * abs(d_ayaw)
        )
        # Safe broad-phase circle lower bound across the entire interval: NEVER stored as min_clearance!
        mid_center_dist = math.hypot(
            0.5 * (ego0.x_m + ego1.x_m) - 0.5 * (ax0 + act1.x_m),
            0.5 * (ego0.y_m + ego1.y_m) - 0.5 * (ay0 + act1.y_m),
        )
        interval_lb = mid_center_dist - r_sum - 0.5 * full_motion
        if interval_lb > 0.0 and interval_lb > current_min_clearance:
            return float("inf"), None, None

        # Adaptive priority-ordered stack (chronological left-first DFS so earliest hit is found first!)
        e0 = eval_at(0.0)
        e1 = eval_at(1.0)
        best_dist = min(e0[0], e1[0])
        hit_t: float | None = None
        hit_pose: tuple[float, float, float, float, float, float] | None = None

        if e0[0] <= 1e-9:
            return 0.0, t0, (e0[1], e0[2], e0[3], e0[4], e0[5], e0[6])

        # Exact O(1) continuous swept-SAT fast path when neither vehicle rotates across [t0, t1]:
        pure_translation = abs(d_eyaw) <= 1e-12 and abs(d_ayaw) <= 1e-12
        if pure_translation:
            poly_e0 = oriented_box_corners(ego0.x_m, ego0.y_m, ego0.yaw_rad, v_len, v_wid)
            poly_a0 = oriented_box_corners(ax0, ay0, ayaw0, act1.length_m, act1.width_m)
            swept = _swept_convex_translation_hit(
                poly_e0,
                (ego1.x_m - ego0.x_m, ego1.y_m - ego0.y_m),
                poly_a0,
                (act1.x_m - ax0, act1.y_m - ay0),
            )
            if swept is not None:
                u_enter, _ = swept
                eh = eval_at(u_enter)
                return 0.0, t0 + u_enter * dt, (eh[1], eh[2], eh[3], eh[4], eh[5], eh[6])

        # Stack items: (a, b, eval_a, eval_b)
        stack: list[tuple[float, float, tuple[float, ...], tuple[float, ...]]] = [(0.0, 1.0, e0, e1)]
        while stack:
            a, b, ea, eb = stack.pop()
            span_dt = (b - a) * dt
            if hit_t is not None and t0 + a * dt >= hit_t:
                continue
            seg_motion = (b - a) * full_motion
            da, db = ea[0], eb[0]
            if da < best_dist:
                best_dist = da
            if db < best_dist:
                best_dist = db
            if da <= 1e-9:
                t_hit = t0 + a * dt
                if hit_t is None or t_hit < hit_t:
                    hit_t = t_hit
                    hit_pose = (ea[1], ea[2], ea[3], ea[4], ea[5], ea[6])
                continue
            # Conservative tightest triangle-inequality separation lower bound inside [a, b]:
            lower_bound = min(da, db, 0.5 * (da + db - seg_motion))
            can_hit = (not pure_translation) and (lower_bound <= 1e-9)
            can_improve_min = (hit_t is None) and (lower_bound < min(best_dist, current_min_clearance) - 1e-4)
            if can_hit:
                # For rotating motions, check exact linearized swept SAT once rotational chord deviation is tiny
                rot_dev = (b - a) * (r_ego * abs(d_eyaw) + r_act * abs(d_ayaw))
                if rot_dev <= 1e-5:
                    m_ang = 0.5 * (a + b)
                    eyaw_m = _wrap_angle(ego0.yaw_rad + m_ang * d_eyaw)
                    ayaw_m = _wrap_angle(ayaw0 + m_ang * d_ayaw)
                    pe_a = oriented_box_corners(ea[1], ea[2], eyaw_m, v_len, v_wid)
                    pa_a = oriented_box_corners(ea[5], ea[6], ayaw_m, act1.length_m, act1.width_m)
                    swept_sub = _swept_convex_translation_hit(
                        pe_a, (eb[1] - ea[1], eb[2] - ea[2]), pa_a, (eb[5] - ea[5], eb[6] - ea[6])
                    )
                    if swept_sub is not None:
                        u_mid = a + 0.5 * (swept_sub[0] + swept_sub[1]) * (b - a)
                        em_hit = eval_at(u_mid)
                        if em_hit[0] <= 1e-9:
                            # Exact bisection on [a, u_mid] guarantees the recorded pose actually overlaps (dist <= 1e-9)
                            # and pinpoints the true rotating first-contact instant to < 1e-8 of the tick!
                            lo_u, hi_u = a, u_mid
                            eh = em_hit
                            for _ in range(20):
                                mid_u = 0.5 * (lo_u + hi_u)
                                e_try = eval_at(mid_u)
                                if e_try[0] <= 1e-9:
                                    hi_u = mid_u
                                    eh = e_try
                                else:
                                    lo_u = mid_u
                            t_hit = t0 + hi_u * dt
                            if hit_t is None or t_hit < hit_t:
                                hit_t = t_hit
                                hit_pose = (eh[1], eh[2], eh[3], eh[4], eh[5], eh[6])
                                best_dist = 0.0
                            continue
                if span_dt > 1e-7:
                    m = 0.5 * (a + b)
                    em = eval_at(m)
                    if em[0] < best_dist:
                        best_dist = em[0]
                    stack.append((m, b, em, eb))
                    stack.append((a, m, ea, em))
                    continue
            elif can_improve_min and span_dt > self.min_substep_sec:
                m = 0.5 * (a + b)
                em = eval_at(m)
                if em[0] < best_dist:
                    best_dist = em[0]
                # Push right half first so left half [a, m] is processed first (earliest hit!)
                stack.append((m, b, em, eb))
                stack.append((a, m, ea, em))
                continue
            if db <= 1e-9:
                t_hit = t0 + b * dt
                if hit_t is None or t_hit < hit_t:
                    hit_t = t_hit
                    hit_pose = (eb[1], eb[2], eb[3], eb[4], eb[5], eb[6])

        return best_dist, hit_t, hit_pose

    def evaluate(
        self,
        *,
        scenario: Phase05ScenarioSpec,
        road: SyntheticRoadWorld,
        ticks: Sequence[ExecutedTickRecord],
        simulation_mode: SimulationMode | str,
        seed: int,
        frozen_thresholds: Mapping[str, Any] | None = None,
        terminal_reason_override: str | None = None,
    ) -> IndependentEvaluationReport:
        if not ticks:
            raise ValueError("Cannot evaluate an empty tick sequence")

        mode_str = simulation_mode.value if isinstance(simulation_mode, SimulationMode) else str(simulation_mode)
        v_len = self.vehicle_params.length_m
        v_wid = self.vehicle_params.width_m

        unknown_polys = [np.asarray(poly, dtype=np.float64) for poly in scenario.road.unknown_regions_xy if len(poly) >= 3]

        collision_events: list[CollisionEventRecord] = []
        active_collision_actors: set[str] = set()
        min_clearance = float("inf")

        lane_violation_count = 0
        lane_violation_dur = 0.0
        max_lane_excursion = 0.0
        unknown_violation_count = 0
        unknown_violation_dur = 0.0
        red_light_violation = False

        ctes: list[float] = []
        heading_errs: list[float] = []
        speed_errs: list[float] = []
        accels: list[float] = []
        jerks: list[float] = []
        steers: list[float] = []
        steer_rates: list[float] = []

        plan_latencies: list[float] = []
        ctrl_latencies: list[float] = []
        obs_ages: list[float] = []
        traj_ages: list[float] = []

        plan_ticks = 0
        plan_valid = 0
        plan_fallback = 0
        plan_null = 0
        plan_deadline_miss = 0
        plan_late_discarded = 0
        ctrl_deadline_miss = 0

        saw_fault_or_fallback = False
        valid_after_fault = False

        standstill_accum_sec = 0.0
        physical_standstill_reached = False
        standstill_time_sec: float | None = None
        standstill_s_m: float | None = None

        neural_records: list[dict[str, Any]] = []

        s_initial, _, _, _ = road.world_to_frenet(ticks[0].ego_true.x_m, ticks[0].ego_true.y_m)
        prev_s = s_initial
        prev_tick: ExecutedTickRecord | None = None
        red_approach_armed = False

        for idx, rec in enumerate(ticks):
            ego = rec.ego_true
            dt = max(0.0, float(rec.dt_sec))

            # 1. Adaptive conservative-bound continuous swept collision & exact clearance check
            if prev_tick is not None and dt > 0.0 and not rec.paused:
                prev_actor_map = {a.actor_id: a for a in prev_tick.actors_true}
                tick_colliding: set[str] = set()
                for actor in rec.actors_true:
                    pa = prev_actor_map.get(actor.actor_id)
                    pair_min, hit_t, hit_pose = self._sweep_pair_interval(
                        t0=prev_tick.sim_time_sec,
                        dt=dt,
                        ego0=prev_tick.ego_true,
                        ego1=ego,
                        act0=pa,
                        act1=actor,
                        v_len=v_len,
                        v_wid=v_wid,
                        current_min_clearance=min_clearance,
                    )
                    if pair_min < min_clearance:
                        min_clearance = pair_min
                    if hit_t is not None and hit_pose is not None:
                        tick_colliding.add(actor.actor_id)
                        if actor.actor_id not in active_collision_actors:
                            ex, ey, eyaw, espd, ax, ay = hit_pose
                            rel_vx = espd * math.cos(eyaw) - actor.vx_mps
                            rel_vy = espd * math.sin(eyaw) - actor.vy_mps
                            collision_events.append(
                                CollisionEventRecord(
                                    sim_time_sec=hit_t,
                                    actor_id=actor.actor_id,
                                    actor_class=actor.canonical_class,
                                    impact_speed_mps=math.hypot(rel_vx, rel_vy),
                                    ego_x_m=ex,
                                    ego_y_m=ey,
                                    ego_yaw_rad=eyaw,
                                    actor_x_m=ax,
                                    actor_y_m=ay,
                                    min_clearance_m=0.0,
                                )
                            )
                active_collision_actors = tick_colliding
            else:
                ego_poly = oriented_box_corners(ego.x_m, ego.y_m, ego.yaw_rad, v_len, v_wid)
                cur_colliding: set[str] = set()
                for actor in rec.actors_true:
                    actor_poly = oriented_box_corners(actor.x_m, actor.y_m, actor.yaw_rad, actor.length_m, actor.width_m)
                    dist_m = compute_polygon_distance_m(ego_poly, actor_poly)
                    if dist_m < min_clearance:
                        min_clearance = dist_m
                    if dist_m <= 1e-9:
                        cur_colliding.add(actor.actor_id)
                        if actor.actor_id not in active_collision_actors:
                            rel_vx = ego.speed_mps * math.cos(ego.yaw_rad) - actor.vx_mps
                            rel_vy = ego.speed_mps * math.sin(ego.yaw_rad) - actor.vy_mps
                            collision_events.append(
                                CollisionEventRecord(
                                    sim_time_sec=rec.sim_time_sec,
                                    actor_id=actor.actor_id,
                                    actor_class=actor.canonical_class,
                                    impact_speed_mps=math.hypot(rel_vx, rel_vy),
                                    ego_x_m=ego.x_m,
                                    ego_y_m=ego.y_m,
                                    ego_yaw_rad=ego.yaw_rad,
                                    actor_x_m=actor.x_m,
                                    actor_y_m=actor.y_m,
                                    min_clearance_m=0.0,
                                )
                            )
                active_collision_actors = cur_colliding

            # 2. Road corridor / lane-boundary violation check using actual ego footprint corners
            ego_corners = oriented_box_corners(ego.x_m, ego.y_m, ego.yaw_rad, v_len, v_wid)
            s_cur, d_cur, road_yaw_cur, _ = road.world_to_frenet(ego.x_m, ego.y_m)
            corner_excursion = 0.0
            for corner in ego_corners:
                _, dc, _, _ = road.world_to_frenet(float(corner[0]), float(corner[1]))
                exc = abs(dc) - road.spec.corridor_half_width_m
                if exc > corner_excursion:
                    corner_excursion = exc
            if corner_excursion > 0.02:
                lane_violation_count += 1
                lane_violation_dur += dt
                max_lane_excursion = max(max_lane_excursion, corner_excursion)

            # 3. Unknown-space violation check (scenario polygons + active perception unknown flag)
            entered_unknown = bool(rec.unknown_space_entered)
            if not entered_unknown and unknown_polys:
                for upoly in unknown_polys:
                    if compute_polygon_distance_m(ego_corners, upoly) <= 1e-9:
                        entered_unknown = True
                        break
            if entered_unknown:
                unknown_violation_count += 1
                unknown_violation_dur += dt

            # 4. Red-light stop-line check (single consistent boundary + exact sub-tick crossing time)
            stop_line_s = rec.stop_line_s_m
            if stop_line_s is None and prev_tick is not None:
                stop_line_s = prev_tick.stop_line_s_m
            if stop_line_s is None and road.spec.traffic_light is not None:
                stop_line_s = road.spec.traffic_light.stop_line_s_m
            if stop_line_s is not None:
                stop_boundary_s = stop_line_s + 0.40
                front_bumper_s = s_cur + 0.5 * v_len
                prev_bumper_s = prev_s + 0.5 * v_len
                prev_light = prev_tick.traffic_light_state if prev_tick is not None else rec.traffic_light_state
                crossed_this_tick = (
                    prev_tick is not None
                    and prev_bumper_s <= stop_boundary_s + 1e-6
                    and front_bumper_s > stop_boundary_s + 1e-6
                )
                if crossed_this_tick:
                    alpha_cross = (stop_boundary_s - prev_bumper_s) / max(1e-12, front_bumper_s - prev_bumper_s)
                    t_cross = prev_tick.sim_time_sec + float(np.clip(alpha_cross, 0.0, 1.0)) * (
                        rec.sim_time_sec - prev_tick.sim_time_sec
                    )
                    if road.spec.traffic_light is not None:
                        light_at_cross = road.traffic_light_state_at(t_cross)
                    else:
                        light_at_cross = "red" if (prev_light == "red" and rec.traffic_light_state == "red") else rec.traffic_light_state
                    if light_at_cross == "red":
                        red_light_violation = True
                    red_approach_armed = False
                elif rec.traffic_light_state == "red":
                    if prev_bumper_s <= stop_boundary_s + 1e-6 or front_bumper_s <= stop_boundary_s + 1e-6:
                        red_approach_armed = True
                    if red_approach_armed and front_bumper_s > stop_boundary_s + 1e-6:
                        red_light_violation = True
                else:
                    red_approach_armed = False
            else:
                red_approach_armed = False

            # 5. Executed tracking & smoothness errors
            if rec.ref_x_m is not None and rec.ref_y_m is not None and rec.ref_yaw_rad is not None:
                dx = ego.x_m - rec.ref_x_m
                dy = ego.y_m - rec.ref_y_m
                cte = -math.sin(rec.ref_yaw_rad) * dx + math.cos(rec.ref_yaw_rad) * dy
                h_err = _wrap_angle(ego.yaw_rad - rec.ref_yaw_rad)
            else:
                cte = d_cur
                h_err = _wrap_angle(ego.yaw_rad - road_yaw_cur)
            target_v = rec.ref_speed_mps if rec.ref_speed_mps is not None else scenario.target_speed_mps
            v_err = ego.speed_mps - target_v

            ctes.append(cte)
            heading_errs.append(h_err)
            speed_errs.append(v_err)
            accels.append(ego.accel_mps2)
            steers.append(ego.steering_angle_rad)
            steer_rates.append(ego.steering_rate_rad_s)
            if prev_tick is not None and dt > 1e-9 and not rec.paused:
                jerks.append((ego.accel_mps2 - prev_tick.ego_true.accel_mps2) / dt)

            # 6. Physical standstill tracking (NEVER triggered when paused!)
            if not rec.paused and ego.speed_mps <= self.standstill_speed_mps:
                standstill_accum_sec += dt if dt > 0.0 else 0.02
                if not physical_standstill_reached and standstill_accum_sec >= self.standstill_min_duration_sec:
                    physical_standstill_reached = True
                    standstill_time_sec = rec.sim_time_sec
                    standstill_s_m = s_cur
            elif not rec.paused:
                standstill_accum_sec = 0.0

            # 7. Planner / controller / freshness / fault telemetry
            if rec.planner_ran:
                plan_ticks += 1
                if rec.planner_valid:
                    plan_valid += 1
                    if saw_fault_or_fallback:
                        valid_after_fault = True
                if rec.planner_fallback:
                    plan_fallback += 1
                    saw_fault_or_fallback = True
                if rec.planner_null:
                    plan_null += 1
                    saw_fault_or_fallback = True
                if rec.planner_deadline_missed:
                    plan_deadline_miss += 1
                    saw_fault_or_fallback = True
                if rec.planner_late_discarded:
                    plan_late_discarded += 1
                if rec.planner_latency_ms is not None:
                    plan_latencies.append(float(rec.planner_latency_ms))
            if rec.fault_active or rec.fallback_control_active:
                saw_fault_or_fallback = True
            if rec.controller_ran:
                if rec.controller_deadline_missed:
                    ctrl_deadline_miss += 1
                if rec.controller_latency_ms is not None:
                    ctrl_latencies.append(float(rec.controller_latency_ms))
            if rec.observation_age_sec is not None:
                obs_ages.append(float(rec.observation_age_sec))
            if rec.trajectory_age_sec is not None:
                traj_ages.append(float(rec.trajectory_age_sec))
            if rec.neural_metrics is not None:
                neural_records.append(dict(rec.neural_metrics))

            prev_s = s_cur
            prev_tick = rec

        # Final progress & outcome determination (strict mutual exclusion!)
        last_tick = ticks[-1]
        s_final, _, _, _ = road.world_to_frenet(last_tick.ego_true.x_m, last_tick.ego_true.y_m)
        progress_m = max(0.0, s_final - s_initial)
        target_progress_m = (
            scenario.min_expected_progress_m
            if scenario.min_expected_progress_m > 0.0
            else max(1.0, scenario.road.length_m - scenario.ego_s0_m - 10.0)
        )
        route_completion_ratio = min(1.0, progress_m / max(1e-6, target_progress_m))
        sim_duration = last_tick.sim_time_sec - ticks[0].sim_time_sec
        early_termination = sim_duration < (scenario.duration_sec - 0.25) and progress_m < target_progress_m

        term_reason = terminal_reason_override or last_tick.termination_reason or "duration_completed"
        paused_at_end = bool(last_tick.paused)

        # Mutually exclusive classification hierarchy:
        # 1. COLLISION always takes highest precedence (physical collision occurred).
        # 2. SIMULATOR_PAUSED (operator pause — never counted as physical stop or pass).
        # 3. DEADLINE_TERMINATION (explicit deadline policy abort without collision).
        # 4. NO_VALID_PLAN_TERMINATION (explicit no-plan abort without physical standstill).
        # 5. PHYSICAL_STANDSTILL (actual physical stop reached collision-free when required or under stop/fault).
        # 6. COMPLETED_COLLISION_FREE (no collision, progress met, no red light violation).
        # 7. ROUTE_COMPLETION_FAILURE (no collision, did not reach target progress or valid stop).
        if collision_events:
            collision_events.sort(key=lambda ev: (ev.sim_time_sec, ev.actor_id))
            outcome = SimulationOutcomeCategory.COLLISION
            if term_reason == "duration_completed":
                term_reason = f"collision_with_{collision_events[0].actor_id}_at_{collision_events[0].sim_time_sec:.2f}s"
        elif paused_at_end or term_reason == "simulator_paused":
            outcome = SimulationOutcomeCategory.SIMULATOR_PAUSED
            term_reason = "simulator_paused"
        elif term_reason == "deadline_termination":
            outcome = SimulationOutcomeCategory.DEADLINE_TERMINATION
        elif term_reason == "no_valid_plan_termination":
            outcome = SimulationOutcomeCategory.NO_VALID_PLAN_TERMINATION
        elif (
            scenario.expected_outcome == "physical_standstill"
            and physical_standstill_reached
            and not red_light_violation
        ):
            outcome = SimulationOutcomeCategory.PHYSICAL_STANDSTILL
            term_reason = "physical_standstill_collision_free"
        elif (
            progress_m >= scenario.min_expected_progress_m
            and not red_light_violation
            and scenario.expected_outcome != "physical_standstill"
        ):
            outcome = SimulationOutcomeCategory.COMPLETED_COLLISION_FREE
            if term_reason == "duration_completed":
                term_reason = "completed_collision_free"
        elif physical_standstill_reached and scenario.category in {"perception_fault", "timing_control_fault", "challenging"}:
            outcome = SimulationOutcomeCategory.PHYSICAL_STANDSTILL
            if term_reason == "duration_completed":
                term_reason = "physical_standstill_safe_fault_or_yield"
        else:
            outcome = SimulationOutcomeCategory.ROUTE_COMPLETION_FAILURE
            if red_light_violation:
                term_reason = "red_light_violation"
            elif term_reason == "duration_completed":
                term_reason = "insufficient_route_progress"

        # Unnecessary stop check: vehicle stopped in a nominal clear-corridor scenario with no red light/stop expectation
        unnecessary_stop = bool(
            scenario.category == "nominal"
            and scenario.expected_outcome == "completed_collision_free"
            and scenario.road.traffic_light is None
            and physical_standstill_reached
        )

        # Neural summary aggregation
        neural_summary: dict[str, Any] | None = None
        if neural_records:
            def _mean_key(key: str) -> float | None:
                vals = [float(r[key]) for r in neural_records if r.get(key) is not None and math.isfinite(float(r[key]))]
                return round(float(np.mean(vals)), 4) if vals else None

            n_lats = [float(r["latency_ms"]) for r in neural_records if r.get("latency_ms") is not None]
            empty_gt_recs = [r for r in neural_records if r.get("visible_gt_objects") == 0]
            neural_summary = {
                "frames_evaluated": len(neural_records),
                "matching_convention": "class_agnostic_iou_0.30_recall_1.0_on_empty_gt",
                "mean_road_iou": _mean_key("road_iou"),
                "mean_lane_iou": _mean_key("lane_iou"),
                "mean_movable_iou": _mean_key("movable_iou"),
                "mean_det_precision": _mean_key("det_precision"),
                "mean_det_recall": _mean_key("det_recall"),
                "total_det_tp": sum(int(r.get("det_tp", 0)) for r in neural_records),
                "total_det_fp": sum(int(r.get("det_fp", 0)) for r in neural_records),
                "total_det_fn": sum(int(r.get("det_fn", 0)) for r in neural_records),
                "empty_gt_frames": len(empty_gt_recs),
                "empty_gt_fp_detections": sum(int(r.get("det_fp", 0)) for r in empty_gt_recs),
                "mean_bev_object_pos_err_m": _mean_key("bev_obj_pos_err_m"),
                "neural_latency_p50_ms": round(float(np.percentile(n_lats, 50)), 4) if n_lats else None,
                "neural_latency_p95_ms": round(float(np.percentile(n_lats, 95)), 4) if n_lats else None,
            }

        def _rmse(arr: list[float]) -> float:
            return float(math.sqrt(float(np.mean(np.square(arr))))) if arr else 0.0

        def _pct(arr: list[float], q: float) -> float | None:
            return float(np.percentile(arr, q)) if arr else None

        report = IndependentEvaluationReport(
            schema_version=SIMULATION_SCHEMA_VERSION,
            provenance=SIMULATION_ONLY_STAMP,
            scenario_id=scenario.scenario_id,
            suite=scenario.suite,
            category=scenario.category,
            simulation_mode=mode_str,
            seed=int(seed),
            outcome=outcome,
            termination_reason=term_reason,
            collision_count=len(collision_events),
            first_collision_time_sec=float(collision_events[0].sim_time_sec) if collision_events else None,
            collision_events=tuple(collision_events),
            min_clearance_m=float(min_clearance),
            lane_boundary_violation_count=lane_violation_count,
            lane_boundary_violation_duration_sec=lane_violation_dur,
            max_lane_excursion_m=max_lane_excursion,
            unknown_space_violation_count=unknown_violation_count,
            unknown_space_violation_duration_sec=unknown_violation_dur,
            red_light_violation=red_light_violation,
            sim_duration_sec=sim_duration,
            total_steps=len(ticks),
            initial_s_m=s_initial,
            final_s_m=s_final,
            progress_m=progress_m,
            target_progress_m=target_progress_m,
            route_completion_ratio=route_completion_ratio,
            physical_standstill_reached=physical_standstill_reached,
            standstill_time_sec=standstill_time_sec,
            standstill_s_m=standstill_s_m,
            simulator_paused_at_end=paused_at_end,
            early_termination=early_termination,
            unnecessary_stop=unnecessary_stop,
            recovery_observed=bool(saw_fault_or_fallback and valid_after_fault and not collision_events),
            cross_track_rmse_m=_rmse(ctes),
            max_abs_cross_track_m=float(max((abs(v) for v in ctes), default=0.0)),
            heading_rmse_rad=_rmse(heading_errs),
            max_abs_heading_error_rad=float(max((abs(v) for v in heading_errs), default=0.0)),
            speed_rmse_mps=_rmse(speed_errs),
            max_abs_speed_error_mps=float(max((abs(v) for v in speed_errs), default=0.0)),
            max_abs_accel_mps2=float(max((abs(v) for v in accels), default=0.0)),
            rms_accel_mps2=_rmse(accels),
            max_abs_jerk_mps3=float(max((abs(v) for v in jerks), default=0.0)),
            rms_jerk_mps3=_rmse(jerks),
            max_abs_steering_rad=float(max((abs(v) for v in steers), default=0.0)),
            rms_steering_rate_rad_s=_rmse(steer_rates),
            planning_ticks=plan_ticks,
            planning_valid_count=plan_valid,
            planning_fallback_count=plan_fallback,
            planning_null_count=plan_null,
            planning_deadline_miss_count=plan_deadline_miss,
            planning_late_discarded_count=plan_late_discarded,
            controller_deadline_miss_count=ctrl_deadline_miss,
            planning_latency_p50_ms=_pct(plan_latencies, 50),
            planning_latency_p95_ms=_pct(plan_latencies, 95),
            planning_latency_max_ms=max(plan_latencies) if plan_latencies else None,
            controller_latency_p50_ms=_pct(ctrl_latencies, 50),
            controller_latency_p95_ms=_pct(ctrl_latencies, 95),
            controller_latency_max_ms=max(ctrl_latencies) if ctrl_latencies else None,
            max_observation_age_sec=max(obs_ages) if obs_ages else 0.0,
            mean_observation_age_sec=float(np.mean(obs_ages)) if obs_ages else 0.0,
            max_trajectory_age_sec=max(traj_ages) if traj_ages else 0.0,
            mean_trajectory_age_sec=float(np.mean(traj_ages)) if traj_ages else 0.0,
            neural_summary=neural_summary,
        )

        if frozen_thresholds is not None:
            check = self.check_thresholds(report, scenario, frozen_thresholds)
            from dataclasses import replace
            report = replace(report, threshold_check=check)
        return report

    @staticmethod
    def check_thresholds(
        report: IndependentEvaluationReport,
        scenario: Phase05ScenarioSpec,
        thresholds: Mapping[str, Any],
    ) -> ThresholdCheckResult:
        checks: dict[str, bool] = {}
        reasons: list[str] = []

        # Sanity unavoidable-collision scenario: evaluator MUST observe an actual collision!
        if scenario.expect_collision_unavoidable:
            checks["unavoidable_collision_detected"] = report.outcome is SimulationOutcomeCategory.COLLISION and report.collision_count >= 1
            checks["physics_not_frozen_by_pause"] = not report.simulator_paused_at_end
            if not checks["unavoidable_collision_detected"]:
                reasons.append("Expected unavoidable physical collision was NOT detected (possible physics freeze or oracle defect)")
            if not checks["physics_not_frozen_by_pause"]:
                reasons.append("Simulator paused instead of continuing vehicle dynamics")
            return ThresholdCheckResult(passed=all(checks.values()), checks=checks, failure_reasons=tuple(reasons))

        # Standard collision-free scenarios
        checks["collision_free"] = report.collision_count <= int(thresholds.get("nominal_max_collisions", 0))
        checks["not_paused"] = report.outcome is not SimulationOutcomeCategory.SIMULATOR_PAUSED
        checks["no_red_light_violation"] = not report.red_light_violation
        if not checks["collision_free"]:
            reasons.append(f"Detected {report.collision_count} collision(s)")
        if not checks["not_paused"]:
            reasons.append("Run ended in SIMULATOR_PAUSED (not a valid physical outcome)")
        if not checks["no_red_light_violation"]:
            reasons.append("Vehicle crossed stop line during red light")

        if scenario.expected_outcome == "physical_standstill":
            checks["physical_standstill_reached"] = report.physical_standstill_reached
            if not checks["physical_standstill_reached"]:
                reasons.append("Vehicle did not reach physical standstill")
        elif scenario.expected_outcome == "safe_fault_handled":
            checks["safe_fault_outcome"] = report.outcome in {
                SimulationOutcomeCategory.COMPLETED_COLLISION_FREE,
                SimulationOutcomeCategory.PHYSICAL_STANDSTILL,
            }
            if not checks["safe_fault_outcome"]:
                reasons.append(f"Unsafe fault outcome: {report.outcome.value}")
        else:
            checks["progress_met"] = report.progress_m >= scenario.min_expected_progress_m
            if not checks["progress_met"]:
                reasons.append(
                    f"Progress {report.progress_m:.2f} m < min_expected_progress_m {scenario.min_expected_progress_m:.2f} m"
                )

        # Strict nominal tracking & boundary thresholds (all frozen Phase 05 gates enforced)
        if scenario.category == "nominal":
            checks["lane_boundaries_respected"] = (
                report.lane_boundary_violation_count <= int(thresholds.get("nominal_max_lane_boundary_violations", 0))
            )
            checks["unknown_space_respected"] = (
                report.unknown_space_violation_count <= int(thresholds.get("nominal_max_unknown_space_violations", 0))
            )
            max_cte_rmse = float(thresholds.get("nominal_max_cross_track_rmse_m", 0.35))
            max_abs_cte = float(thresholds.get("nominal_max_abs_cross_track_m", 0.90))
            max_h_rmse = float(thresholds.get("nominal_max_heading_rmse_rad", 0.10))
            max_speed_rmse = float(thresholds.get("nominal_max_speed_rmse_mps", 0.85))
            min_prog_ratio = float(thresholds.get("nominal_min_progress_ratio", 0.85))
            checks["cte_rmse_within_threshold"] = report.cross_track_rmse_m <= max_cte_rmse
            checks["max_cte_within_threshold"] = report.max_abs_cross_track_m <= max_abs_cte
            checks["heading_rmse_within_threshold"] = report.heading_rmse_rad <= max_h_rmse
            checks["speed_rmse_within_threshold"] = report.speed_rmse_mps <= max_speed_rmse
            checks["progress_ratio_within_threshold"] = report.route_completion_ratio >= min_prog_ratio
            if not checks["lane_boundaries_respected"]:
                reasons.append(f"Lane boundary violations: {report.lane_boundary_violation_count}")
            if not checks["unknown_space_respected"]:
                reasons.append(f"Unknown space violations: {report.unknown_space_violation_count}")
            if not checks["cte_rmse_within_threshold"]:
                reasons.append(f"CTE RMSE {report.cross_track_rmse_m:.3f} m > {max_cte_rmse:.3f} m")
            if not checks["max_cte_within_threshold"]:
                reasons.append(f"Max CTE {report.max_abs_cross_track_m:.3f} m > {max_abs_cte:.3f} m")
            if not checks["heading_rmse_within_threshold"]:
                reasons.append(f"Heading RMSE {report.heading_rmse_rad:.3f} rad > {max_h_rmse:.3f} rad")
            if not checks["speed_rmse_within_threshold"]:
                reasons.append(f"Speed RMSE {report.speed_rmse_mps:.3f} m/s > {max_speed_rmse:.3f} m/s")
            if not checks["progress_ratio_within_threshold"]:
                reasons.append(
                    f"Route completion ratio {report.route_completion_ratio:.3f} < {min_prog_ratio:.3f}"
                )

        return ThresholdCheckResult(passed=all(checks.values()), checks=checks, failure_reasons=tuple(reasons))
