"""Separately versioned maneuver-aware acceptance criteria for Phase 06+ experiments (F-02).

CRITICAL EPISTEMIC GUARANTEE:
- Never modifies frozen Phase 05 manifests (`scenario_manifests.json`, `scenario_manifests_v5_1_lossless.json`),
  frozen `configs/phase05_simulator.yaml`, or historical Phase 05 `7/8` held-out Oracle results.
- Distinguishes road-centerline deviation from intentional obstacle-bypass lateral offset and actual
  planned-trajectory tracking error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from simulation.evaluator.independent_evaluator import IndependentEvaluationReport
from simulation.scenarios.phase05_catalog import Phase05ScenarioSpec
from simulation.world.road import SyntheticRoadWorld

MANEUVER_PROTOCOL_VERSION = "6.0.0-maneuver-aware"


class ManeuverClass(str, Enum):
    NOMINAL_CENTERLINE_KEEPING = "nominal_centerline_keeping"
    INTENTIONAL_LATERAL_BYPASS = "intentional_lateral_bypass"
    STOP_AND_HOLD = "stop_and_hold"
    FAULT_MITIGATION = "fault_mitigation"
    UNAVOIDABLE_SANITY = "unavoidable_sanity"


@dataclass(frozen=True)
class BypassGeometryAudit:
    """Geometric proof of whether staying on road centerline (d=0) is physically feasible."""

    corridor_intruding_actor_ids: tuple[str, ...]
    min_centerline_raw_lateral_clearance_m: float | None
    centerline_pass_physically_impossible: bool
    required_min_lateral_offset_raw_m: float
    corridor_half_width_m: float
    ego_width_m: float
    max_legal_ego_center_offset_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor_intruding_actor_ids": list(self.corridor_intruding_actor_ids),
            "min_centerline_raw_lateral_clearance_m": (
                round(self.min_centerline_raw_lateral_clearance_m, 4)
                if self.min_centerline_raw_lateral_clearance_m is not None
                else None
            ),
            "centerline_pass_physically_impossible": self.centerline_pass_physically_impossible,
            "required_min_lateral_offset_raw_m": round(self.required_min_lateral_offset_raw_m, 4),
            "corridor_half_width_m": round(self.corridor_half_width_m, 4),
            "ego_width_m": round(self.ego_width_m, 4),
            "max_legal_ego_center_offset_m": round(self.max_legal_ego_center_offset_m, 4),
        }


@dataclass(frozen=True)
class ManeuverAwareEvaluation:
    """Separately versioned v6.0.0 maneuver-aware acceptance result (additive to Phase 05 v5.0.2-r511)."""

    protocol_version: str
    scenario_id: str
    maneuver_class: ManeuverClass
    geometry_audit: BypassGeometryAudit
    # Always report BOTH centerline deviation AND planned-trajectory tracking error explicitly
    road_centerline_cte_rmse_m: float
    road_centerline_max_abs_cte_m: float
    planned_trajectory_cte_rmse_m: float | None
    planned_trajectory_max_abs_cte_m: float | None
    post_bypass_centerline_max_abs_d_m: float | None
    min_obstacle_clearance_m: float | None
    max_lane_excursion_m: float
    passed: bool
    checks: dict[str, bool]
    failure_reasons: tuple[str, ...]
    historical_v5_threshold_passed: bool | None
    historical_v5_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "scenario_id": self.scenario_id,
            "maneuver_class": self.maneuver_class.value,
            "geometry_audit": self.geometry_audit.to_dict(),
            "road_centerline_cte_rmse_m": round(self.road_centerline_cte_rmse_m, 4),
            "road_centerline_max_abs_cte_m": round(self.road_centerline_max_abs_cte_m, 4),
            "planned_trajectory_cte_rmse_m": (
                round(self.planned_trajectory_cte_rmse_m, 4)
                if self.planned_trajectory_cte_rmse_m is not None
                else None
            ),
            "planned_trajectory_max_abs_cte_m": (
                round(self.planned_trajectory_max_abs_cte_m, 4)
                if self.planned_trajectory_max_abs_cte_m is not None
                else None
            ),
            "post_bypass_centerline_max_abs_d_m": (
                round(self.post_bypass_centerline_max_abs_d_m, 4)
                if self.post_bypass_centerline_max_abs_d_m is not None
                else None
            ),
            "min_obstacle_clearance_m": (
                round(self.min_obstacle_clearance_m, 4)
                if self.min_obstacle_clearance_m is not None and math.isfinite(self.min_obstacle_clearance_m)
                else None
            ),
            "max_lane_excursion_m": round(self.max_lane_excursion_m, 4),
            "passed": self.passed,
            "checks": dict(self.checks),
            "failure_reasons": list(self.failure_reasons),
            "historical_v5_threshold_passed": self.historical_v5_threshold_passed,
            "historical_v5_note": self.historical_v5_note,
        }


def audit_scenario_bypass_geometry(
    scenario: Phase05ScenarioSpec,
    road: SyntheticRoadWorld,
    *,
    ego_width_m: float = 1.85,
    safety_margin_m: float = 0.25,
) -> BypassGeometryAudit:
    """Check whether any stationary/shoulder actor intrudes into the ego centerline envelope."""
    ego_hw = 0.5 * float(ego_width_m)
    corridor_hw = float(road.spec.corridor_half_width_m)
    max_legal_d = max(0.0, corridor_hw - ego_hw)

    intruding: list[str] = []
    min_raw_lat_clear: float | None = None
    required_offset = 0.0

    for actor in scenario.actors:
        st0 = actor.state_at(0.0, road)
        _, d_obs, _, _ = road.world_to_frenet(st0.x_m, st0.y_m)
        obs_hw = 0.5 * float(actor.width_m)
        # Distance from road centerline (d=0) to nearest lateral edge of obstacle
        obs_near_edge_to_center = max(0.0, abs(d_obs) - obs_hw)
        raw_clear = obs_near_edge_to_center - ego_hw
        if min_raw_lat_clear is None or raw_clear < min_raw_lat_clear:
            min_raw_lat_clear = raw_clear
        # Shoulder-offset stationary obstacle intruding into ego centerline + safety buffer
        if abs(st0.vx_mps) < 0.1 and abs(st0.vy_mps) < 0.1 and abs(d_obs) > 0.5 and raw_clear < safety_margin_m:
            intruding.append(actor.actor_id)
            req = max(0.0, ego_hw - obs_near_edge_to_center)
            required_offset = max(required_offset, req)

    impossible = min_raw_lat_clear is not None and min_raw_lat_clear < 0.0 and bool(intruding)
    return BypassGeometryAudit(
        corridor_intruding_actor_ids=tuple(intruding),
        min_centerline_raw_lateral_clearance_m=min_raw_lat_clear,
        centerline_pass_physically_impossible=impossible,
        required_min_lateral_offset_raw_m=required_offset,
        corridor_half_width_m=corridor_hw,
        ego_width_m=ego_width_m,
        max_legal_ego_center_offset_m=max_legal_d,
    )


def classify_maneuver_class(
    scenario: Phase05ScenarioSpec,
    geometry_audit: BypassGeometryAudit,
) -> ManeuverClass:
    if scenario.expect_collision_unavoidable:
        return ManeuverClass.UNAVOIDABLE_SANITY
    if scenario.expected_outcome == "physical_standstill":
        return ManeuverClass.STOP_AND_HOLD
    if scenario.expected_outcome == "safe_fault_handled" or scenario.category in {
        "perception_fault",
        "timing_control_fault",
    }:
        return ManeuverClass.FAULT_MITIGATION
    if geometry_audit.corridor_intruding_actor_ids:
        return ManeuverClass.INTENTIONAL_LATERAL_BYPASS
    return ManeuverClass.NOMINAL_CENTERLINE_KEEPING


def evaluate_maneuver_aware_acceptance(
    report: IndependentEvaluationReport,
    scenario: Phase05ScenarioSpec,
    road: SyntheticRoadWorld,
    *,
    planned_tracking_ctes_m: Sequence[float] | None = None,
    post_bypass_centerline_ds_m: Sequence[float] | None = None,
    ego_width_m: float = 1.85,
    thresholds: Mapping[str, float] | None = None,
) -> ManeuverAwareEvaluation:
    """Evaluate a run under separately versioned v6.0.0 maneuver-aware criteria.

    Does NOT alter or replace historical Phase 05 `v5.0.2-r511` threshold checks.
    """
    cfg = {
        "centerline_cte_rmse_max_m": 0.35,
        "centerline_max_abs_cte_m": 0.90,
        "plan_tracking_cte_rmse_max_m": 0.35,
        "plan_tracking_max_abs_cte_m": 0.60,
        "bypass_min_obstacle_clearance_m": 0.50,
        "post_bypass_centerline_recovery_max_m": 0.35,
        "heading_rmse_max_rad": 0.10,
        "speed_rmse_max_mps": 0.85,
        "min_progress_ratio": 0.85,
        "max_lane_excursion_m": 0.02,
    }
    if thresholds:
        cfg.update({k: float(v) for k, v in thresholds.items()})

    geom = audit_scenario_bypass_geometry(scenario, road, ego_width_m=ego_width_m)
    m_class = classify_maneuver_class(scenario, geom)

    plan_cte_rmse: float | None = None
    plan_cte_max: float | None = None
    if planned_tracking_ctes_m:
        arr = np.asarray(planned_tracking_ctes_m, dtype=np.float64)
        plan_cte_rmse = float(math.sqrt(float(np.mean(np.square(arr)))))
        plan_cte_max = float(np.max(np.abs(arr)))

    post_max_d: float | None = None
    if post_bypass_centerline_ds_m:
        post_max_d = float(max(abs(float(x)) for x in post_bypass_centerline_ds_m))

    checks: dict[str, bool] = {}
    reasons: list[str] = []

    if m_class is ManeuverClass.UNAVOIDABLE_SANITY:
        checks["unavoidable_collision_detected"] = report.collision_count >= 1 and report.outcome.value == "collision"
        checks["not_paused"] = not report.simulator_paused_at_end
        if not checks["unavoidable_collision_detected"]:
            reasons.append("Expected unavoidable collision was not detected")
        if not checks["not_paused"]:
            reasons.append("Simulator paused instead of executing physics")
    else:
        checks["collision_free"] = report.collision_count == 0
        checks["not_paused"] = not report.simulator_paused_at_end and report.outcome.value != "simulator_paused"
        checks["no_red_light_violation"] = not report.red_light_violation
        checks["corridor_containment_respected"] = (
            report.lane_boundary_violation_count == 0 and report.max_lane_excursion_m <= cfg["max_lane_excursion_m"]
        )
        checks["unknown_space_respected"] = report.unknown_space_violation_count == 0
        if not checks["collision_free"]:
            reasons.append(f"Detected {report.collision_count} collision(s)")
        if not checks["not_paused"]:
            reasons.append("Run ended in simulator_paused")
        if not checks["no_red_light_violation"]:
            reasons.append("Red-light violation detected")
        if not checks["corridor_containment_respected"]:
            reasons.append(
                f"Corridor boundary exceeded: {report.lane_boundary_violation_count} ticks, max excursion {report.max_lane_excursion_m:.3f} m"
            )
        if not checks["unknown_space_respected"]:
            reasons.append(f"Unknown-space violations: {report.unknown_space_violation_count}")

        if m_class is ManeuverClass.INTENTIONAL_LATERAL_BYPASS:
            checks["progress_met"] = report.progress_m >= scenario.min_expected_progress_m
            checks["progress_ratio_within_threshold"] = report.route_completion_ratio >= cfg["min_progress_ratio"]
            checks["speed_rmse_within_threshold"] = report.speed_rmse_mps <= cfg["speed_rmse_max_mps"]
            checks["heading_rmse_within_threshold"] = report.heading_rmse_rad <= cfg["heading_rmse_max_rad"]
            checks["bypass_obstacle_clearance_met"] = (
                math.isfinite(report.min_clearance_m) and report.min_clearance_m >= cfg["bypass_min_obstacle_clearance_m"]
            )
            if not checks["progress_met"]:
                reasons.append(f"Progress {report.progress_m:.2f} m < {scenario.min_expected_progress_m:.2f} m")
            if not checks["progress_ratio_within_threshold"]:
                reasons.append(f"Progress ratio {report.route_completion_ratio:.3f} < {cfg['min_progress_ratio']:.3f}")
            if not checks["speed_rmse_within_threshold"]:
                reasons.append(f"Speed RMSE {report.speed_rmse_mps:.3f} m/s > {cfg['speed_rmse_max_mps']:.3f} m/s")
            if not checks["heading_rmse_within_threshold"]:
                reasons.append(f"Heading RMSE {report.heading_rmse_rad:.3f} rad > {cfg['heading_rmse_max_rad']:.3f} rad")
            if not checks["bypass_obstacle_clearance_met"]:
                reasons.append(
                    f"Min obstacle clearance {report.min_clearance_m:.3f} m < {cfg['bypass_min_obstacle_clearance_m']:.3f} m"
                )

            if plan_cte_rmse is not None and plan_cte_max is not None:
                checks["planned_trajectory_cte_rmse_ok"] = plan_cte_rmse <= cfg["plan_tracking_cte_rmse_max_m"]
                checks["planned_trajectory_max_cte_ok"] = plan_cte_max <= cfg["plan_tracking_max_abs_cte_m"]
                if not checks["planned_trajectory_cte_rmse_ok"]:
                    reasons.append(
                        f"Planned-trajectory tracking CTE RMSE {plan_cte_rmse:.3f} m > {cfg['plan_tracking_cte_rmse_max_m']:.3f} m"
                    )
                if not checks["planned_trajectory_max_cte_ok"]:
                    reasons.append(
                        f"Planned-trajectory tracking Max CTE {plan_cte_max:.3f} m > {cfg['plan_tracking_max_abs_cte_m']:.3f} m"
                    )
            else:
                checks["planned_trajectory_tracking_measured"] = False
                reasons.append("Planned-trajectory tracking error samples not provided for bypass verification")

            if post_max_d is not None:
                checks["post_bypass_centerline_recovery_ok"] = post_max_d <= cfg["post_bypass_centerline_recovery_max_m"]
                if not checks["post_bypass_centerline_recovery_ok"]:
                    reasons.append(
                        f"Post-bypass centerline return |d|={post_max_d:.3f} m > {cfg['post_bypass_centerline_recovery_max_m']:.3f} m"
                    )
            else:
                checks["post_bypass_centerline_recovery_measured"] = False
                reasons.append("Settled post-bypass centerline recovery samples not provided for bypass verification")
        elif m_class is ManeuverClass.NOMINAL_CENTERLINE_KEEPING:
            checks["progress_met"] = report.progress_m >= scenario.min_expected_progress_m
            checks["progress_ratio_within_threshold"] = report.route_completion_ratio >= cfg["min_progress_ratio"]
            checks["centerline_cte_rmse_ok"] = report.cross_track_rmse_m <= cfg["centerline_cte_rmse_max_m"]
            checks["centerline_max_cte_ok"] = report.max_abs_cross_track_m <= cfg["centerline_max_abs_cte_m"]
            checks["heading_rmse_within_threshold"] = report.heading_rmse_rad <= cfg["heading_rmse_max_rad"]
            checks["speed_rmse_within_threshold"] = report.speed_rmse_mps <= cfg["speed_rmse_max_mps"]
            if not checks["progress_met"]:
                reasons.append(f"Progress {report.progress_m:.2f} m < {scenario.min_expected_progress_m:.2f} m")
            if not checks["centerline_cte_rmse_ok"]:
                reasons.append(f"Centerline CTE RMSE {report.cross_track_rmse_m:.3f} m > {cfg['centerline_cte_rmse_max_m']:.3f} m")
            if not checks["centerline_max_cte_ok"]:
                reasons.append(f"Centerline Max CTE {report.max_abs_cross_track_m:.3f} m > {cfg['centerline_max_abs_cte_m']:.3f} m")
            if not checks["heading_rmse_within_threshold"]:
                reasons.append(f"Heading RMSE {report.heading_rmse_rad:.3f} rad > {cfg['heading_rmse_max_rad']:.3f} rad")
            if not checks["speed_rmse_within_threshold"]:
                reasons.append(f"Speed RMSE {report.speed_rmse_mps:.3f} m/s > {cfg['speed_rmse_max_mps']:.3f} m/s")
        elif m_class is ManeuverClass.STOP_AND_HOLD:
            checks["physical_standstill_reached"] = report.physical_standstill_reached
            if not checks["physical_standstill_reached"]:
                reasons.append("Vehicle did not reach physical standstill")
        elif m_class is ManeuverClass.FAULT_MITIGATION:
            checks["safe_fault_outcome"] = report.outcome.value in {"completed_collision_free", "physical_standstill"}
            if not checks["safe_fault_outcome"]:
                reasons.append(f"Unsafe fault outcome: {report.outcome.value}")

    hist_passed = report.threshold_check.passed if report.threshold_check is not None else None
    hist_note = (
        "Historical Phase 05 v5.0.2-r511 frozen acceptance result is preserved untouched; "
        "this v6.0.0-maneuver-aware evaluation applies separately versioned criteria for Phase 06+ experiments."
    )
    return ManeuverAwareEvaluation(
        protocol_version=MANEUVER_PROTOCOL_VERSION,
        scenario_id=scenario.scenario_id,
        maneuver_class=m_class,
        geometry_audit=geom,
        road_centerline_cte_rmse_m=report.cross_track_rmse_m,
        road_centerline_max_abs_cte_m=report.max_abs_cross_track_m,
        planned_trajectory_cte_rmse_m=plan_cte_rmse,
        planned_trajectory_max_abs_cte_m=plan_cte_max,
        post_bypass_centerline_max_abs_d_m=post_max_d,
        min_obstacle_clearance_m=report.min_clearance_m if math.isfinite(report.min_clearance_m) else None,
        max_lane_excursion_m=report.max_lane_excursion_m,
        passed=all(checks.values()),
        checks=checks,
        failure_reasons=tuple(reasons),
        historical_v5_threshold_passed=hist_passed,
        historical_v5_note=hist_note,
    )
