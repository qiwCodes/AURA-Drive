"""Completely independent geometric collision, corridor & contract acceptance oracle (Workstream I).

ZERO code shared with `src/planning/feasibility_and_collision.py`!
Uses exact 2D convex polygon edge-segment intersection + point-in-polygon + point-to-segment distance
evaluated against hidden ground-truth actor trajectories at fine 0.02 s substeps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from src.contracts.planning import (
    BehaviorState,
    OperatingMode,
    PlanningResult,
    SimEgoState,
    VehicleDimensions,
)
from simulation.scenarios.manifests import ScenarioManifest


def _rect_polygon(cx: float, cy: float, length_m: float, width_m: float, yaw_rad: float) -> list[tuple[float, float]]:
    hl, hw = 0.5 * length_m, 0.5 * width_m
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    corners = ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))
    return [(cx + lx * c - ly * s, cy + lx * s + ly * c) for lx, ly in corners]


def _cross2(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _on_segment(a: tuple[float, float], b: tuple[float, float], p: tuple[float, float]) -> bool:
    return (
        min(a[0], b[0]) - 1e-9 <= p[0] <= max(a[0], b[0]) + 1e-9
        and min(a[1], b[1]) - 1e-9 <= p[1] <= max(a[1], b[1]) + 1e-9
    )


def _segments_intersect(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]
) -> bool:
    d1 = _cross2(c, d, a)
    d2 = _cross2(c, d, b)
    d3 = _cross2(a, b, c)
    d4 = _cross2(a, b, d)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    if abs(d1) <= 1e-9 and _on_segment(c, d, a):
        return True
    if abs(d2) <= 1e-9 and _on_segment(c, d, b):
        return True
    if abs(d3) <= 1e-9 and _on_segment(a, b, c):
        return True
    if abs(d4) <= 1e-9 and _on_segment(a, b, d):
        return True
    return False


def _point_in_convex_poly(pt: tuple[float, float], poly: Sequence[tuple[float, float]]) -> bool:
    n = len(poly)
    pos = 0
    neg = 0
    for i in range(n):
        c = _cross2(poly[i], poly[(i + 1) % n], pt)
        if c > 1e-9:
            pos += 1
        elif c < -1e-9:
            neg += 1
        if pos > 0 and neg > 0:
            return False
    return True


def _point_to_segment_dist(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    wx, wy = p[0] - a[0], p[1] - a[1]
    c1 = vx * wx + vy * wy
    if c1 <= 0.0:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    c2 = vx * vx + vy * vy
    if c2 <= c1:
        return math.hypot(p[0] - b[0], p[1] - b[1])
    t = c1 / c2
    px, py = a[0] + t * vx, a[1] + t * vy
    return math.hypot(p[0] - px, p[1] - py)


def polygons_distance_independent(poly1: Sequence[tuple[float, float]], poly2: Sequence[tuple[float, float]]) -> float:
    """Exact independent Euclidean distance between two convex 2D polygons (0.0 if intersecting/overlapping)."""
    n1, n2 = len(poly1), len(poly2)
    for i in range(n1):
        a1, b1 = poly1[i], poly1[(i + 1) % n1]
        for j in range(n2):
            a2, b2 = poly2[j], poly2[(j + 1) % n2]
            if _segments_intersect(a1, b1, a2, b2):
                return 0.0
    if _point_in_convex_poly(poly1[0], poly2) or _point_in_convex_poly(poly2[0], poly1):
        return 0.0

    min_d = 1e9
    for p in poly1:
        for j in range(n2):
            d = _point_to_segment_dist(p, poly2[j], poly2[(j + 1) % n2])
            if d < min_d:
                min_d = d
    for p in poly2:
        for i in range(n1):
            d = _point_to_segment_dist(p, poly1[i], poly1[(i + 1) % n1])
            if d < min_d:
                min_d = d
    return min_d


def _project_point_to_polyline_independent(
    x: float, y: float, waypoints: Sequence[tuple[float, float]]
) -> tuple[float, float]:
    """Independent point-to-polyline projection returning (arc_length_s_m, abs_lateral_dist_m)."""
    best_dist = 1e18
    best_s = 0.0
    acc_s = 0.0
    for i in range(len(waypoints) - 1):
        ax, ay = waypoints[i]
        bx, by = waypoints[i + 1]
        vx, vy = bx - ax, by - ay
        seg_len_sq = vx * vx + vy * vy
        seg_len = math.sqrt(seg_len_sq)
        if seg_len <= 1e-12:
            continue
        t = ((x - ax) * vx + (y - ay) * vy) / seg_len_sq
        t_clamped = max(0.0, min(1.0, t))
        px = ax + t_clamped * vx
        py = ay + t_clamped * vy
        dist = math.hypot(x - px, y - py)
        if dist < best_dist:
            best_dist = dist
            best_s = acc_s + t_clamped * seg_len
        acc_s += seg_len
    return best_s, best_dist


@dataclass(frozen=True)
class OracleStepReport:
    step_idx: int
    t_sec: float
    collision: bool
    colliding_actor_id: str | None
    min_gt_clearance_m: float
    entered_unknown_region: bool
    invalid_plan_accepted: bool
    invalid_plan_reasons: tuple[str, ...]
    paused_without_valid_plan: bool = False
    red_stop_line_violated: bool = False
    corridor_violated: bool = False


@dataclass(frozen=True)
class OracleVerdict:
    collision_count: int
    first_collision_t_sec: float | None
    colliding_actor_ids: tuple[str, ...]
    min_gt_clearance_m: float
    unknown_space_violation_steps: int
    invalid_plan_accepted_count: int
    invalid_plan_reasons: tuple[str, ...]
    passed_safety_invariants: bool
    paused_without_valid_plan_steps: int = 0


class IndependentScenarioOracle:
    """Independent ground-truth evaluator verifying zero collisions, kinematics, corridor, stop-line & unknown-space respect."""

    def __init__(
        self,
        substep_sec: float = 0.02,
        *,
        max_speed_mps: float = 16.0,
        max_accel_mps2: float = 2.6,
        max_comfort_decel_mps2: float = 3.2,
        max_emergency_decel_mps2: float = 5.8,
        max_lateral_accel_mps2: float = 3.0,
        max_jerk_mps3: float = 4.5,
        fallback_max_jerk_mps3: float = 12.0,
    ) -> None:
        self.substep_sec = substep_sec
        self.max_speed_mps = max_speed_mps
        self.max_accel_mps2 = max_accel_mps2
        self.max_comfort_decel_mps2 = max_comfort_decel_mps2
        self.max_emergency_decel_mps2 = max_emergency_decel_mps2
        self.max_lateral_accel_mps2 = max_lateral_accel_mps2
        self.max_jerk_mps3 = max_jerk_mps3
        self.fallback_max_jerk_mps3 = fallback_max_jerk_mps3

    def evaluate_step(
        self,
        *,
        step_idx: int,
        manifest: ScenarioManifest,
        vehicle: VehicleDimensions,
        ego_prev: SimEgoState,
        ego_next: SimEgoState,
        t_prev: float,
        t_next: float,
        plan_result: PlanningResult,
        traffic_control_active: str | None = None,
        paused_without_valid_plan: bool = False,
    ) -> OracleStepReport:
        # 1. Independent contract, containment, corridor, stop-line & kinematics verification (never trusting planner flags!)
        invalid_reasons: list[str] = []
        red_violated = False
        corridor_violated = False
        sel = plan_result.selected_candidate
        if plan_result.operating_mode == OperatingMode.OFFLINE_REAL_REPLAY and sel is not None:
            invalid_reasons.append("oracle_trajectory_emitted_in_real_replay")
        if plan_result.planner_state in {BehaviorState.NO_VALID_PLAN, BehaviorState.NO_METRIC_PLANNING} and sel is not None:
            invalid_reasons.append("oracle_trajectory_emitted_in_no_plan_state")

        active_tc = traffic_control_active if traffic_control_active is not None else manifest.synthetic_traffic_control
        if active_tc is None:
            for fe in manifest.fault_events:
                if fe.start_frame <= step_idx <= fe.end_frame and fe.fault_type == "red_light":
                    active_tc = "red"
                    break

        s_prev, _ = _project_point_to_polyline_independent(ego_prev.x_m, ego_prev.y_m, manifest.reference_path_xy)
        s_next, d_next = _project_point_to_polyline_independent(ego_next.x_m, ego_next.y_m, manifest.reference_path_xy)

        if d_next + 0.5 * vehicle.width_m > manifest.corridor_half_width_m + 0.10:
            corridor_violated = True
            invalid_reasons.append("oracle_executed_corridor_boundary_violation")

        red_stop_enforced = (
            active_tc == "red"
            and manifest.stop_line_s_m is not None
            and (s_prev + 0.5 * vehicle.length_m <= manifest.stop_line_s_m + 0.5)
        )
        if red_stop_enforced and manifest.stop_line_s_m is not None:
            if s_next + 0.5 * vehicle.length_m > manifest.stop_line_s_m + 0.40:
                red_violated = True
                invalid_reasons.append("oracle_executed_red_stop_line_violation")

        if sel is not None:
            if not sel.is_feasible:
                invalid_reasons.append("oracle_infeasible_candidate_selected")
            if not sel.geometric_valid or not sel.dynamic_feasible:
                invalid_reasons.append("oracle_invalid_geometry_or_dynamics_selected")

            pts = sel.points
            if len(pts) < 2:
                invalid_reasons.append("oracle_insufficient_trajectory_points")
            else:
                decel_lim = self.max_emergency_decel_mps2 if sel.is_fallback else self.max_comfort_decel_mps2
                jerk_lim = self.fallback_max_jerk_mps3 if sel.is_fallback else self.max_jerk_mps3
                over_speed_indices: list[int] = []

                for i, p in enumerate(pts):
                    if not all(
                        math.isfinite(v)
                        for v in (p.t_sec, p.x_m, p.y_m, p.yaw_rad, p.curvature_rad_per_m, p.speed_mps, p.accel_mps2, p.jerk_mps3)
                    ):
                        invalid_reasons.append("oracle_non_finite_trajectory_point")
                        break
                    if p.speed_mps < -1e-4:
                        invalid_reasons.append("oracle_negative_speed_selected")
                        break
                    if p.speed_mps > self.max_speed_mps + 0.25:
                        over_speed_indices.append(i)
                    if abs(p.curvature_rad_per_m) > vehicle.max_curvature_rad_per_m + 0.01:
                        invalid_reasons.append("oracle_curvature_limit_exceeded")
                        break
                    if (p.speed_mps * p.speed_mps) * abs(p.curvature_rad_per_m) > self.max_lateral_accel_mps2 + 0.25:
                        invalid_reasons.append("oracle_lateral_accel_limit_exceeded")
                        break
                    if p.accel_mps2 > self.max_accel_mps2 + 0.25 or p.accel_mps2 < -(decel_lim + 0.35):
                        invalid_reasons.append("oracle_longitudinal_accel_limit_exceeded")
                        break
                    if abs(p.jerk_mps3) > jerk_lim + 0.5:
                        invalid_reasons.append("oracle_jerk_limit_exceeded")
                        break

                    s_pt, d_pt = _project_point_to_polyline_independent(p.x_m, p.y_m, manifest.reference_path_xy)
                    if d_pt + 0.5 * vehicle.width_m > manifest.corridor_half_width_m + 0.10:
                        corridor_violated = True
                        invalid_reasons.append("oracle_candidate_corridor_boundary_violation")
                        break
                    if red_stop_enforced and manifest.stop_line_s_m is not None:
                        if s_pt + 0.5 * vehicle.length_m > manifest.stop_line_s_m + 0.40:
                            red_violated = True
                            invalid_reasons.append("oracle_candidate_red_stop_line_violation")
                            break

                    if i > 0:
                        p_prev = pts[i - 1]
                        dt_seg = p.t_sec - p_prev.t_sec
                        if dt_seg <= 1e-6:
                            invalid_reasons.append("oracle_non_increasing_trajectory_time")
                            break
                        ds_cart = math.hypot(p.x_m - p_prev.x_m, p.y_m - p_prev.y_m)
                        v_implied = ds_cart / dt_seg
                        v_avg = 0.5 * (p_prev.speed_mps + p.speed_mps)
                        if abs(v_implied - v_avg) > max(0.85, 0.28 * max(p_prev.speed_mps, p.speed_mps)):
                            invalid_reasons.append("oracle_cartesian_motion_inconsistent")
                            break
                        actual_jerk = abs(p.accel_mps2 - p_prev.accel_mps2) / dt_seg
                        if actual_jerk > jerk_lim + 0.5:
                            invalid_reasons.append("oracle_actual_accel_derivative_jerk_exceeded")
                            break

                if over_speed_indices:
                    valid_recovery = (
                        ego_prev.speed_mps > self.max_speed_mps
                        and over_speed_indices[0] == 0
                        and over_speed_indices[-1] + 1 == len(over_speed_indices)
                        and all(
                            pts[j + 1].speed_mps <= pts[j].speed_mps + 1e-6
                            for j in range(min(len(pts) - 1, over_speed_indices[-1] + 1))
                        )
                        and pts[-1].speed_mps < pts[0].speed_mps - 1e-6
                    )
                    if not valid_recovery:
                        invalid_reasons.append("oracle_speed_limit_exceeded")

        # 2. Sub-stepped continuous ground-truth swept collision check between t_prev and t_next
        dt = max(1e-6, t_next - t_prev)
        n_sub = max(1, int(math.ceil(dt / self.substep_sec)))
        dyaw = math.atan2(math.sin(ego_next.yaw_rad - ego_prev.yaw_rad), math.cos(ego_next.yaw_rad - ego_prev.yaw_rad))

        collision = False
        coll_actor: str | None = None
        min_clr = 100.0
        entered_unknown = False

        for k in range(n_sub + 1):
            frac = k / n_sub
            tk = t_prev + frac * dt
            ex = ego_prev.x_m + frac * (ego_next.x_m - ego_prev.x_m)
            ey = ego_prev.y_m + frac * (ego_next.y_m - ego_prev.y_m)
            eyaw = ego_prev.yaw_rad + frac * dyaw
            espd = ego_prev.speed_mps + frac * (ego_next.speed_mps - ego_prev.speed_mps)
            ego_poly = _rect_polygon(ex, ey, vehicle.length_m, vehicle.width_m, eyaw)

            for actor in manifest.actors:
                ax, ay, ayaw, _, _ = actor.state_at(tk)
                act_poly = _rect_polygon(ax, ay, actor.length_m, actor.width_m, ayaw)
                dist = polygons_distance_independent(ego_poly, act_poly)
                if dist < min_clr:
                    min_clr = dist
                if dist <= 1e-6:
                    collision = True
                    if coll_actor is None:
                        coll_actor = actor.actor_id

            if espd > 0.35:
                for upoly in manifest.unknown_regions_xy:
                    if polygons_distance_independent(ego_poly, upoly) <= 1e-6:
                        entered_unknown = True

        return OracleStepReport(
            step_idx=step_idx,
            t_sec=round(t_next, 3),
            collision=collision,
            colliding_actor_id=coll_actor,
            min_gt_clearance_m=round(min_clr, 4),
            entered_unknown_region=entered_unknown,
            invalid_plan_accepted=len(invalid_reasons) > 0,
            invalid_plan_reasons=tuple(dict.fromkeys(invalid_reasons)),
            paused_without_valid_plan=paused_without_valid_plan,
            red_stop_line_violated=red_violated,
            corridor_violated=corridor_violated,
        )

    @staticmethod
    def summarize(steps: Sequence[OracleStepReport]) -> OracleVerdict:
        coll_steps = [s for s in steps if s.collision]
        first_t = coll_steps[0].t_sec if coll_steps else None
        coll_ids = tuple(sorted({s.colliding_actor_id for s in coll_steps if s.colliding_actor_id is not None}))
        min_clr = min((s.min_gt_clearance_m for s in steps), default=100.0)
        unk_steps = sum(1 for s in steps if s.entered_unknown_region)
        inv_steps = [s for s in steps if s.invalid_plan_accepted]
        inv_reasons = tuple(sorted({r for s in inv_steps for r in s.invalid_plan_reasons}))
        paused_steps = sum(1 for s in steps if s.paused_without_valid_plan)
        return OracleVerdict(
            collision_count=len(coll_steps),
            first_collision_t_sec=first_t,
            colliding_actor_ids=coll_ids,
            min_gt_clearance_m=round(min_clr, 4),
            unknown_space_violation_steps=unk_steps,
            invalid_plan_accepted_count=len(inv_steps),
            invalid_plan_reasons=inv_reasons,
            passed_safety_invariants=(len(coll_steps) == 0 and len(inv_steps) == 0 and unk_steps == 0),
            paused_without_valid_plan_steps=paused_steps,
        )
