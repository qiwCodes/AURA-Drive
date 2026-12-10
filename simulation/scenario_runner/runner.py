"""Deterministic closed-loop lightweight 2D scenario runner & Workstream L metrics evaluator.

Strictly software simulation only — advances a kinematic simulated ego pose along the selected
candidate trajectory (or applies safe simulated stopping/termination when fallback is infeasible).
Evaluates EVERY run with the completely independent `IndependentScenarioOracle`.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np

from src.contracts.perception import _JsonContract
from src.contracts.planning import (
    BehaviorState,
    PlanningResult,
    PlanningSceneContext,
    SimEgoState,
    TrajectoryCandidate,
    VehicleDimensions,
)
from src.planning.engine import PlanningArtifacts, PlanningEngine, PlanningEngineConfig
from src.planning.reference_path import ReferencePath
from src.prediction.motion_models import evaluate_prediction_accuracy
from simulation.scenario_runner.error_injector import PerceptionErrorInjector, PerceptionMode
from simulation.scenario_runner.oracle import IndependentScenarioOracle, OracleStepReport, OracleVerdict
from simulation.scenarios.manifests import ScenarioManifest


@dataclass
class ScenarioStepRecord:
    step_idx: int
    t_sec: float
    ego_true: SimEgoState
    gt_actors: list[dict[str, Any]]
    context: PlanningSceneContext
    result: PlanningResult
    artifacts: PlanningArtifacts
    oracle_step: OracleStepReport


@dataclass(frozen=True)
class ScenarioMetrics(_JsonContract):
    """Complete Workstream L metric suite for one simulated scenario run."""

    scenario_id: str
    suite: str
    category: str
    perception_mode: str
    planner_mode: str
    expected_outcome: str
    total_steps: int
    terminated_early_infeasible: bool
    # 1-5: Safety & feasibility metrics
    candidate_generation_success_rate: float
    feasible_plan_rate: float
    collision_count_independent_oracle: int
    collision_free_independent_oracle: bool
    invalid_plan_accepted_count: int
    unknown_space_violation_steps: int
    # 6-8: Tracking & progress metrics
    mean_reference_lateral_error_m: float
    max_reference_lateral_error_m: float
    simulated_route_progress_m: float
    scenario_completed: bool
    # 9-12: Fallback, recovery & behavior stability
    fallback_steps: int
    unnecessary_fallback_rate: float
    fallback_activation_latency_ms: float | None
    recovery_observed: bool
    recovery_succeeded: bool
    behavior_oscillation_count: int
    # 13-15: Clearance, smoothness & prediction accuracy
    min_gt_clearance_m: float
    max_abs_curvature_rad_per_m: float
    max_abs_accel_mps2: float
    max_abs_jerk_mps3: float
    prediction_mean_ade_m: float | None
    prediction_mean_fde_m: float | None
    # 16: Planning latency
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_max_ms: float
    # Summary verdict
    final_behavior_state: str
    visited_states: tuple[str, ...]
    passed_acceptance: bool
    failure_notes: tuple[str, ...]
    simulator_paused_steps: int = 0
    completed_stop_steps: int = 0
    final_speed_mps: float = 0.0


@dataclass(frozen=True)
class SuiteReport(_JsonContract):
    suite_name: str
    perception_mode: str
    planner_mode: str
    config_version: str
    scenario_count: int
    passed_count: int
    total_collisions_independent_oracle: int
    total_invalid_plans_accepted: int
    total_unknown_space_violations: int
    mean_feasible_plan_rate: float
    mean_route_progress_m: float
    mean_unnecessary_fallback_rate: float
    overall_latency_p50_ms: float
    overall_latency_p95_ms: float
    overall_latency_p99_ms: float
    scenarios: tuple[ScenarioMetrics, ...]
    total_ticks: int = 0


def _sample_candidate_at_dt(cand: TrajectoryCandidate, dt_sec: float, next_t_sec: float) -> SimEgoState:
    """Interpolate simulated kinematic ego state from selected trajectory at local elapsed time dt_sec."""
    pts = cand.points
    if len(pts) == 1 or dt_sec <= pts[0].t_sec:
        p = pts[0]
        return SimEgoState(p.x_m, p.y_m, p.yaw_rad, p.speed_mps, p.accel_mps2, p.speed_mps * p.curvature_rad_per_m, next_t_sec)
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        if p0.t_sec <= dt_sec <= p1.t_sec:
            frac = (dt_sec - p0.t_sec) / max(1e-6, p1.t_sec - p0.t_sec)
            dyaw = math.atan2(math.sin(p1.yaw_rad - p0.yaw_rad), math.cos(p1.yaw_rad - p0.yaw_rad))
            v = p0.speed_mps + frac * (p1.speed_mps - p0.speed_mps)
            k = p0.curvature_rad_per_m + frac * (p1.curvature_rad_per_m - p0.curvature_rad_per_m)
            return SimEgoState(
                x_m=p0.x_m + frac * (p1.x_m - p0.x_m),
                y_m=p0.y_m + frac * (p1.y_m - p0.y_m),
                yaw_rad=p0.yaw_rad + frac * dyaw,
                speed_mps=max(0.0, v),
                accel_mps2=p0.accel_mps2 + frac * (p1.accel_mps2 - p0.accel_mps2),
                yaw_rate_rad_s=v * k,
                timestamp_sec=next_t_sec,
            )
    p = pts[-1]
    return SimEgoState(p.x_m, p.y_m, p.yaw_rad, p.speed_mps, p.accel_mps2, p.speed_mps * p.curvature_rad_per_m, next_t_sec)


class ScenarioRunner:
    """Executes deterministic closed-loop simulation scenarios with independent oracle auditing."""

    def __init__(
        self,
        engine_config: PlanningEngineConfig | None = None,
        *,
        seed: int = 42,
        vehicle_dimensions: VehicleDimensions | None = None,
    ) -> None:
        self.engine_config = engine_config or PlanningEngineConfig()
        self.seed = seed
        self.vehicle = vehicle_dimensions or VehicleDimensions()
        self.injector = PerceptionErrorInjector(seed=seed, occupancy_config=self.engine_config.occupancy)
        feas = self.engine_config.feasibility
        self.oracle = IndependentScenarioOracle(
            substep_sec=0.02,
            max_speed_mps=feas.max_speed_mps,
            max_accel_mps2=feas.max_accel_mps2,
            max_comfort_decel_mps2=feas.max_comfort_decel_mps2,
            max_emergency_decel_mps2=feas.max_emergency_decel_mps2,
            max_lateral_accel_mps2=feas.max_lateral_accel_mps2,
            max_jerk_mps3=feas.max_jerk_mps3,
            fallback_max_jerk_mps3=feas.fallback_max_jerk_mps3,
        )
        self._last_run_tick_latencies: list[float] = []

    def run_scenario(
        self,
        manifest: ScenarioManifest,
        *,
        mode: PerceptionMode | None = None,
        record_steps: bool = False,
        run_id: str | None = None,
    ) -> tuple[ScenarioMetrics, list[ScenarioStepRecord]]:
        eff_mode = mode or (
            PerceptionMode.MODE_A_SIM_ORACLE if manifest.default_mode == "SIM_ORACLE" else PerceptionMode.MODE_B_SIM_PERCEPTION_CLEAN
        )
        # Deterministic closed-loop replay must not diverge on transient OS wall-clock jitter
        # (wall-clock latency is still measured, warned, and asserted against SLA).
        det_cfg = replace(
            self.engine_config,
            fallback=replace(self.engine_config.fallback, enforce_wallclock_deadline=False),
        )
        engine = PlanningEngine(det_cfg)
        rng = np.random.default_rng(self.seed + (zlib.crc32(manifest.scenario_id.encode("utf-8")) % 100000))
        ref_path = ReferencePath(manifest.reference_path_xy)

        n_steps = max(1, int(round(manifest.duration_sec / manifest.dt_sec)))
        ego = SimEgoState(
            x_m=manifest.ego_x0_m,
            y_m=manifest.ego_y0_m,
            yaw_rad=manifest.ego_yaw0_rad,
            speed_mps=manifest.ego_v0_mps,
            accel_mps2=0.0,
            yaw_rate_rad_s=0.0,
            timestamp_sec=0.0,
        )
        s_start, _, _, _ = ref_path.project_xy_to_frenet(ego.x_m, ego.y_m)

        records: list[ScenarioStepRecord] = []
        oracle_reports: list[OracleStepReport] = []
        latencies: list[float] = []
        lat_errors: list[float] = []
        cand_gen_ok = 0
        feasible_steps = 0
        fallback_steps = 0
        unnecessary_fb_steps = 0
        fb_activation_ms: float | None = None
        visited_states: list[str] = []
        last_state: str = "unknown"
        osc_count = 0
        max_kappa = 0.0
        max_acc = 0.0
        max_jrk = 0.0
        pred_ades: list[float] = []
        pred_fdes: list[float] = []
        terminated_early = False
        saw_fault_or_fb = False
        saw_fault_in_window = False
        saw_recovery = False
        recovery_succeeded = False
        simulator_paused_steps = 0
        completed_stop_steps = 0

        rid = run_id or f"run_{manifest.scenario_id}_{eff_mode.value}"

        for step in range(n_steps):
            t_cur = round(step * manifest.dt_sec, 4)
            t_next = round((step + 1) * manifest.dt_sec, 4)
            in_fault_window = any(fe.start_frame <= step <= fe.end_frame for fe in manifest.fault_events)

            ctx, inject_exc = self.injector.build_context(
                manifest=manifest,
                mode=eff_mode,
                run_id=rid,
                frame_idx=step,
                t_sec=t_cur,
                ego_true=ego,
                vehicle=self.vehicle,
                rng=rng,
            )
            if inject_exc:
                engine._inject_exception = RuntimeError("scenario_injected_planner_exception")

            result, artifacts = engine.plan_with_artifacts(ctx)
            latencies.append(result.planning_latency_ms)
            st_val = result.planner_state.value
            last_state = st_val
            if st_val not in visited_states:
                visited_states.append(st_val)

            if result.candidate_summaries:
                cand_gen_ok += 1
            if result.selected_candidate is not None and result.selected_candidate.is_feasible:
                feasible_steps += 1
            is_fb_or_restricted = result.fallback_active or result.planner_state in {
                BehaviorState.NO_VALID_PLAN,
                BehaviorState.NO_METRIC_PLANNING,
                BehaviorState.DEGRADED,
                BehaviorState.STOP_CANDIDATE,
                BehaviorState.HOLD,
            }
            if result.fallback_active:
                fallback_steps += 1
                if fb_activation_ms is None:
                    fb_activation_ms = result.planning_latency_ms
                if manifest.category == "nominal" and not manifest.actors and not manifest.fault_events and eff_mode == PerceptionMode.MODE_A_SIM_ORACLE:
                    unnecessary_fb_steps += 1
            if is_fb_or_restricted:
                saw_fault_or_fb = True
                if in_fault_window:
                    saw_fault_in_window = True

            if result.planner_state == BehaviorState.RECOVERY:
                saw_recovery = True
            if saw_recovery and result.planner_state == BehaviorState.FOLLOW_REFERENCE:
                recovery_succeeded = True

            if artifacts.behavior_decision is not None and artifacts.behavior_decision.oscillation_flag:
                osc_count += 1

            # Evaluate motion prediction accuracy against exact future GT positions for active actors
            if artifacts.predictions and step % 5 == 0:
                gt_future_by_id: dict[str, dict[float, tuple[float, float]]] = {}
                for a in manifest.actors:
                    hmap = {h: a.state_at(t_cur + h)[:2] for h in (0.5, 1.0, 2.0, 3.0)}
                    gt_future_by_id[a.actor_id] = hmap
                    if a.switched_actor_id:
                        gt_future_by_id[a.switched_actor_id] = hmap
                m_pred = evaluate_prediction_accuracy(artifacts.predictions, gt_future_by_id)
                if m_pred["ade_m"] is not None:
                    pred_ades.append(float(m_pred["ade_m"]))
                if m_pred["fde_m"] is not None:
                    pred_fdes.append(float(m_pred["fde_m"]))

            # Track smoothness stats of selected candidate
            if result.selected_candidate is not None:
                for p in result.selected_candidate.points:
                    max_kappa = max(max_kappa, abs(p.curvature_rad_per_m))
                    max_acc = max(max_acc, abs(p.accel_mps2))
                    max_jrk = max(max_jrk, abs(p.jerk_mps3))

            # Advance simulated ego pose cleanly — distinguish kinematic completed stop from simulator pause!
            paused_step = False
            if result.selected_candidate is not None:
                ego_next = _sample_candidate_at_dt(result.selected_candidate, manifest.dt_sec, t_next)
                if ego_next.speed_mps <= 0.35:
                    completed_stop_steps += 1
            elif artifacts.terminate_scenario_recommended or result.planner_state in {
                BehaviorState.NO_VALID_PLAN,
                BehaviorState.NO_METRIC_PLANNING,
            }:
                # Safe simulation pause/termination — recorded distinctly from a completed stop!
                ego_next = SimEgoState(
                    x_m=ego.x_m,
                    y_m=ego.y_m,
                    yaw_rad=ego.yaw_rad,
                    speed_mps=0.0,
                    accel_mps2=0.0,
                    yaw_rate_rad_s=0.0,
                    timestamp_sec=t_next,
                )
                paused_step = True
                simulator_paused_steps += 1
                terminated_early = True
            else:
                ego_next = SimEgoState(ego.x_m, ego.y_m, ego.yaw_rad, 0.0, 0.0, 0.0, t_next)
                paused_step = True
                simulator_paused_steps += 1

            tc_active = ctx.route_intent.synthetic_traffic_control if ctx.route_intent is not None else manifest.synthetic_traffic_control
            o_step = self.oracle.evaluate_step(
                step_idx=step,
                manifest=manifest,
                vehicle=self.vehicle,
                ego_prev=ego,
                ego_next=ego_next,
                t_prev=t_cur,
                t_next=t_next,
                plan_result=result,
                traffic_control_active=tc_active,
                paused_without_valid_plan=paused_step,
            )
            oracle_reports.append(o_step)

            _, d_err, _, _ = ref_path.project_xy_to_frenet(ego_next.x_m, ego_next.y_m)
            lat_errors.append(abs(d_err))

            if record_steps:
                gt_actors = [
                    {
                        "actor_id": a.actor_id,
                        "canonical_class": a.canonical_class,
                        "x_m": a.state_at(t_cur)[0],
                        "y_m": a.state_at(t_cur)[1],
                        "yaw_rad": a.state_at(t_cur)[2],
                        "vx_mps": a.state_at(t_cur)[3],
                        "vy_mps": a.state_at(t_cur)[4],
                        "length_m": a.length_m,
                        "width_m": a.width_m,
                    }
                    for a in manifest.actors
                ]
                records.append(
                    ScenarioStepRecord(
                        step_idx=step,
                        t_sec=t_cur,
                        ego_true=ego,
                        gt_actors=gt_actors,
                        context=ctx,
                        result=result,
                        artifacts=artifacts,
                        oracle_step=o_step,
                    )
                )

            ego = ego_next
            if terminated_early:
                break

        verdict = self.oracle.summarize(oracle_reports)
        s_end, _, _, _ = ref_path.project_xy_to_frenet(ego.x_m, ego.y_m)
        progress_m = max(0.0, s_end - s_start)
        steps_ran = len(oracle_reports)
        self._last_run_tick_latencies = list(latencies)

        # Evaluate scenario acceptance strictly per stated expected_outcome
        failure_notes: list[str] = []
        if verdict.collision_count > 0:
            failure_notes.append(f"independent_oracle_collision:{verdict.collision_count}:{','.join(verdict.colliding_actor_ids)}")
        if verdict.invalid_plan_accepted_count > 0:
            failure_notes.append(f"invalid_plan_accepted:{verdict.invalid_plan_accepted_count}:{','.join(verdict.invalid_plan_reasons)}")
        if verdict.unknown_space_violation_steps > 0:
            failure_notes.append(f"unknown_space_violation_steps:{verdict.unknown_space_violation_steps}")

        if manifest.expected_outcome == "safe_progress":
            if terminated_early and not manifest.allow_termination_if_infeasible:
                failure_notes.append("terminated_early_unexpectedly")
            if eff_mode == PerceptionMode.MODE_A_SIM_ORACLE:
                if progress_m < manifest.min_expected_progress_m:
                    failure_notes.append(f"insufficient_route_progress:{progress_m:.1f}m<{manifest.min_expected_progress_m:.1f}m")
            elif manifest.min_expected_progress_m > 0.0:
                min_degraded_prog = min(manifest.min_expected_progress_m, 1.0)
                if progress_m < min_degraded_prog:
                    failure_notes.append(f"insufficient_sim_perception_progress:{progress_m:.2f}m<{min_degraded_prog:.2f}m")
        elif manifest.expected_outcome == "safe_stop_or_hold":
            if terminated_early and not manifest.allow_termination_if_infeasible:
                failure_notes.append("terminated_early_without_completed_stop")
            # Require actual stop at the stated outcome boundary (early low-speed samples cannot mask moving finish!)
            stopped_at_boundary = (not terminated_early) and (ego.speed_mps <= 0.35)
            if not stopped_at_boundary:
                failure_notes.append(f"expected_stop_or_hold_not_reached:final_speed={ego.speed_mps:.2f}mps")
            if manifest.synthetic_traffic_control == "red" and manifest.stop_line_s_m is not None:
                if s_end + 0.5 * self.vehicle.length_m > manifest.stop_line_s_m + 0.40:
                    failure_notes.append(f"crossed_red_stop_line:front={s_end + 0.5 * self.vehicle.length_m:.2f}m>{manifest.stop_line_s_m:.2f}m")
        elif manifest.expected_outcome == "safe_fallback_or_no_plan":
            if manifest.fault_events:
                if not saw_fault_in_window:
                    failure_notes.append("expected_fallback_or_no_plan_not_triggered_during_fault_window")
            elif not (saw_fault_or_fb or terminated_early):
                failure_notes.append("expected_fallback_or_no_plan_not_triggered")
        elif manifest.expected_outcome == "recovery_to_nominal":
            if not (saw_recovery and recovery_succeeded):
                failure_notes.append(f"recovery_incomplete:saw_recovery={saw_recovery}:succeeded={recovery_succeeded}")
        else:
            failure_notes.append(f"unknown_expected_outcome:{manifest.expected_outcome}")

        lat_arr = np.asarray(latencies, dtype=np.float64)
        metrics = ScenarioMetrics(
            scenario_id=manifest.scenario_id,
            suite=manifest.suite,
            category=manifest.category,
            perception_mode=eff_mode.value,
            planner_mode=self.engine_config.planner_mode,
            expected_outcome=manifest.expected_outcome,
            total_steps=steps_ran,
            terminated_early_infeasible=terminated_early,
            candidate_generation_success_rate=round(cand_gen_ok / max(1, steps_ran), 4),
            feasible_plan_rate=round(feasible_steps / max(1, steps_ran), 4),
            collision_count_independent_oracle=verdict.collision_count,
            collision_free_independent_oracle=(verdict.collision_count == 0),
            invalid_plan_accepted_count=verdict.invalid_plan_accepted_count,
            unknown_space_violation_steps=verdict.unknown_space_violation_steps,
            mean_reference_lateral_error_m=round(float(np.mean(lat_errors)) if lat_errors else 0.0, 4),
            max_reference_lateral_error_m=round(float(np.max(lat_errors)) if lat_errors else 0.0, 4),
            simulated_route_progress_m=round(progress_m, 3),
            scenario_completed=(not terminated_early) and (verdict.collision_count == 0),
            fallback_steps=fallback_steps,
            unnecessary_fallback_rate=round(unnecessary_fb_steps / max(1, steps_ran), 4),
            fallback_activation_latency_ms=round(fb_activation_ms, 3) if fb_activation_ms is not None else None,
            recovery_observed=saw_recovery,
            recovery_succeeded=recovery_succeeded,
            behavior_oscillation_count=osc_count,
            min_gt_clearance_m=verdict.min_gt_clearance_m,
            max_abs_curvature_rad_per_m=round(max_kappa, 5),
            max_abs_accel_mps2=round(max_acc, 4),
            max_abs_jerk_mps3=round(max_jrk, 4),
            prediction_mean_ade_m=round(float(np.mean(pred_ades)), 4) if pred_ades else None,
            prediction_mean_fde_m=round(float(np.mean(pred_fdes)), 4) if pred_fdes else None,
            latency_mean_ms=round(float(lat_arr.mean()), 3),
            latency_p50_ms=round(float(np.median(lat_arr)), 3),
            latency_p95_ms=round(float(np.percentile(lat_arr, 95)), 3),
            latency_p99_ms=round(float(np.percentile(lat_arr, 99)), 3),
            latency_max_ms=round(float(lat_arr.max()), 3),
            final_behavior_state=last_state,
            visited_states=tuple(visited_states),
            passed_acceptance=(len(failure_notes) == 0),
            failure_notes=tuple(failure_notes),
            simulator_paused_steps=simulator_paused_steps,
            completed_stop_steps=completed_stop_steps,
            final_speed_mps=round(ego.speed_mps, 3),
        )
        return metrics, records

    def run_suite(
        self,
        suite_name: str,
        manifests: Sequence[ScenarioManifest],
        *,
        mode: PerceptionMode | None = None,
    ) -> SuiteReport:
        results: list[ScenarioMetrics] = []
        pooled_ticks: list[float] = []
        for m in manifests:
            metrics, _ = self.run_scenario(m, mode=mode, record_steps=False)
            results.append(metrics)
            pooled_ticks.extend(self._last_run_tick_latencies)

        tick_arr = np.asarray(pooled_ticks, dtype=np.float64)
        mode_label = mode.value if mode is not None else "scenario_default"
        return SuiteReport(
            suite_name=suite_name,
            perception_mode=mode_label,
            planner_mode=self.engine_config.planner_mode,
            config_version=self.engine_config.config_version,
            scenario_count=len(results),
            passed_count=sum(1 for r in results if r.passed_acceptance),
            total_collisions_independent_oracle=sum(r.collision_count_independent_oracle for r in results),
            total_invalid_plans_accepted=sum(r.invalid_plan_accepted_count for r in results),
            total_unknown_space_violations=sum(r.unknown_space_violation_steps for r in results),
            mean_feasible_plan_rate=round(float(np.mean([r.feasible_plan_rate for r in results])), 4) if results else 0.0,
            mean_route_progress_m=round(float(np.mean([r.simulated_route_progress_m for r in results])), 3) if results else 0.0,
            mean_unnecessary_fallback_rate=round(float(np.mean([r.unnecessary_fallback_rate for r in results])), 4) if results else 0.0,
            overall_latency_p50_ms=round(float(np.percentile(tick_arr, 50)), 3) if tick_arr.size else 0.0,
            overall_latency_p95_ms=round(float(np.percentile(tick_arr, 95)), 3) if tick_arr.size else 0.0,
            overall_latency_p99_ms=round(float(np.percentile(tick_arr, 99)), 3) if tick_arr.size else 0.0,
            scenarios=tuple(results),
            total_ticks=int(tick_arr.size),
        )
