"""Unified deterministic uncertainty-aware Planning Engine (Workstreams A–H, K).

Pipeline:
  PlanningSceneContext (v4.0.0)
    -> SimulationContainmentGuard (hard API containment)
    -> PlanningEligibilityGate (metric, calibration, state, freshness, maneuver)
    -> OccupancyGrid2D (explicit 6-state spatial evidence)
    -> SimulatedMetricTrackEstimator + MotionPredictor (interpretable hypotheses)
    -> BehaviorPlanner (10-state FSM with hysteresis & multi-frame recovery)
    -> TrajectoryGenerator (Frenet Lattice OR Reference Baseline)
    -> CandidateEvaluator (hard feasibility + swept OBB SAT collision + TTC + cost ranking)
    -> FallbackManager (validated fallback stop/hold OR explicit NO_VALID_PLAN)
    -> PlanningResult (v4.0.0)
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

import yaml

from src.contracts.planning import (
    PLANNING_PROVENANCE_STAMP,
    REAL_REPLAY_PROVENANCE_STAMP,
    BehaviorState,
    CandidateSummary,
    OperatingMode,
    PlanningResult,
    PlanningSceneContext,
    SpatialEvidenceState,
    TrajectoryCandidate,
)
from src.planning.behavior import BehaviorConfig, BehaviorDecision, BehaviorPlanner
from src.planning.fallback import FallbackConfig, FallbackManager
from src.planning.feasibility_and_collision import (
    CandidateEvaluator,
    CostWeights,
    EvaluationDeadlineExceeded,
    FeasibilityConfig,
    compute_metric_ttc,
)
from src.planning.occupancy import OccupancyBuilder, OccupancyConfig, OccupancyGrid2D
from src.planning.reference_path import ReferencePath
from src.planning.reference_planner import ReferenceBaselineGenerator
from src.planning.trajectory_generator import LatticeConfig, LatticeTrajectoryGenerator
from src.prediction.motion_models import (
    MotionHypothesisType,
    MotionPredictionConfig,
    MotionPredictor,
    PredictedObjectTrajectory,
    SimulatedMetricTrackEstimator,
)
from src.safety.containment import SimulationContainmentGuard
from src.safety.eligibility import EligibilityConfig, EligibilityDecision, PlanningEligibilityGate


@dataclass(frozen=True)
class PlanningEngineConfig:
    config_version: str = "phase04-frozen-v1.0"
    planner_mode: str = "frenet_lattice"  # "frenet_lattice" or "reference_baseline"
    seed: int = 42
    eligibility: EligibilityConfig = field(default_factory=EligibilityConfig)
    occupancy: OccupancyConfig = field(default_factory=OccupancyConfig)
    prediction: MotionPredictionConfig = field(default_factory=MotionPredictionConfig)
    behavior: BehaviorConfig = field(default_factory=BehaviorConfig)
    lattice: LatticeConfig = field(default_factory=LatticeConfig)
    feasibility: FeasibilityConfig = field(default_factory=FeasibilityConfig)
    cost_weights: CostWeights = field(default_factory=CostWeights)
    fallback: FallbackConfig = field(default_factory=FallbackConfig)

    @classmethod
    def from_yaml(cls, path: Path, *, planner_mode: str = "frenet_lattice") -> PlanningEngineConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        el = raw.get("eligibility", {})
        oc = raw.get("occupancy", {})
        mp = raw.get("motion_prediction", {})
        bh = raw.get("behavior", {})
        lt = raw.get("trajectory_lattice", {})
        kl = raw.get("kinematic_limits", {})
        cw = raw.get("cost_weights", {})
        fb = raw.get("fallback", {})
        return cls(
            config_version=str(raw.get("config_version", "phase04-frozen-v1.0")),
            planner_mode=planner_mode,
            seed=int(raw.get("seed", 42)),
            eligibility=EligibilityConfig(
                required_coordinate_frame=str(el.get("required_coordinate_frame", "vehicle_x_forward_y_left_z_up")),
                max_component_age_sec=float(el.get("max_component_age_sec", 0.45)),
                max_component_frame_lag=int(el.get("max_component_frame_lag", 5)),
                max_object_age_sec=float(el.get("max_object_age_sec", 0.45)),
                min_corridor_half_width_m=float(el.get("min_corridor_half_width_m", 1.25)),
                supported_maneuvers=tuple(el.get("supported_maneuvers", ["lane_follow"])),
                allow_degraded_cautious_planning=bool(el.get("allow_degraded_cautious_planning", True)),
                degraded_speed_cap_mps=float(el.get("degraded_speed_cap_mps", 6.0)),
                unresolved_object_speed_cap_mps=float(el.get("unresolved_object_speed_cap_mps", 5.5)),
            ),
            occupancy=OccupancyConfig(
                x_min_m=float(oc.get("x_min_m", -5.0)),
                x_max_m=float(oc.get("x_max_m", 55.0)),
                y_min_m=float(oc.get("y_min_m", -14.0)),
                y_max_m=float(oc.get("y_max_m", 14.0)),
                resolution_m=float(oc.get("resolution_m", 0.40)),
                default_reliable_range_m=float(oc.get("default_reliable_range_m", 26.0)),
                uncertainty_envelope_scale=float(oc.get("uncertainty_envelope_scale", 1.0)),
                min_inflation_margin_m=float(oc.get("min_inflation_margin_m", 0.25)),
                max_inflation_margin_m=float(oc.get("max_inflation_margin_m", 3.50)),
                enable_occlusion_shadows=bool(oc.get("enable_occlusion_shadows", True)),
            ),
            prediction=MotionPredictionConfig(
                horizon_sec=float(mp.get("horizon_sec", 4.0)),
                dt_sec=float(mp.get("dt_sec", 0.20)),
                default_hypothesis=MotionHypothesisType(mp.get("default_hypothesis", "bounded_alternative")),
                unknown_velocity_max_speed_mps=float(mp.get("unknown_velocity_max_speed_mps", 2.5)),
                bounded_longitudinal_accel_mps2=float(mp.get("bounded_longitudinal_accel_mps2", 2.0)),
                bounded_lateral_speed_mps=float(mp.get("bounded_lateral_speed_mps", 0.6)),
                predicted_track_extra_margin_m=float(mp.get("predicted_track_extra_margin_m", 0.35)),
                max_prediction_uncertainty_m=float(mp.get("max_prediction_uncertainty_m", 4.0)),
            ),
            behavior=BehaviorConfig(
                min_state_dwell_steps=int(bh.get("min_state_dwell_steps", 2)),
                recovery_clean_frames_required=int(bh.get("recovery_clean_frames_required", 3)),
                lead_follow_range_m=float(bh.get("lead_follow_range_m", 34.0)),
                lead_lateral_band_m=float(bh.get("lead_lateral_band_m", 1.9)),
                desired_time_headway_sec=float(bh.get("desired_time_headway_sec", 1.8)),
                min_standstill_gap_m=float(bh.get("min_standstill_gap_m", 5.0)),
                slowdown_clearance_m=float(bh.get("slowdown_clearance_m", 14.0)),
                stop_trigger_gap_m=float(bh.get("stop_trigger_gap_m", 7.5)),
                hold_speed_threshold_mps=float(bh.get("hold_speed_threshold_mps", 0.35)),
                unknown_ahead_slowdown_margin_m=float(bh.get("unknown_ahead_slowdown_margin_m", 8.0)),
            ),
            lattice=LatticeConfig(
                horizon_sec=float(lt.get("horizon_sec", 4.0)),
                dt_sec=float(lt.get("dt_sec", 0.20)),
                lateral_offsets_m=tuple(float(v) for v in lt.get("lateral_offsets_m", [-1.4, -0.7, 0.0, 0.7, 1.4])),
                lateral_durations_sec=tuple(float(v) for v in lt.get("lateral_durations_sec", [2.5, 4.0])),
                speed_scale_factors=tuple(float(v) for v in lt.get("speed_scale_factors", [1.0, 0.75, 0.5, 0.25, 0.0])),
                max_accel_mps2=float(kl.get("max_accel_mps2", 2.5)),
                max_comfort_decel_mps2=float(kl.get("max_comfort_decel_mps2", 3.0)),
                max_emergency_decel_mps2=float(kl.get("max_emergency_decel_mps2", 5.5)),
                fallback_decel_mps2=float(fb.get("fallback_decel_mps2", 4.0)),
                max_jerk_mps3=float(kl.get("max_jerk_mps3", 4.5)),
                fallback_max_jerk_mps3=float(fb.get("fallback_max_jerk_mps3", 12.0)),
            ),
            feasibility=FeasibilityConfig(
                max_speed_mps=float(kl.get("max_speed_mps", 16.0)),
                max_accel_mps2=float(kl.get("max_accel_mps2", 2.5)) + 0.1,
                max_comfort_decel_mps2=float(kl.get("max_comfort_decel_mps2", 3.0)) + 0.2,
                max_emergency_decel_mps2=float(kl.get("max_emergency_decel_mps2", 5.5)) + 0.3,
                max_lateral_accel_mps2=float(kl.get("max_lateral_accel_mps2", 2.8)) + 0.2,
                max_jerk_mps3=float(kl.get("max_jerk_mps3", 4.5)),
                fallback_max_jerk_mps3=float(fb.get("fallback_max_jerk_mps3", 12.0)),
                collision_substep_m=float(lt.get("collision_substep_m", 0.45)),
                footprint_safety_buffer_m=float(lt.get("footprint_safety_buffer_m", 0.20)),
                unknown_space_stopping_margin_m=float(lt.get("unknown_space_stopping_margin_m", 2.5)),
                allow_observed_semantic_road_cautious=bool(oc.get("allow_observed_semantic_road_cautious", True)),
            ),
            cost_weights=CostWeights(
                reference_deviation=float(cw.get("reference_deviation", 2.2)),
                progress=float(cw.get("progress", 1.4)),
                smoothness=float(cw.get("smoothness", 1.2)),
                clearance=float(cw.get("clearance", 2.5)),
                accel_jerk=float(cw.get("accel_jerk", 0.8)),
                behavior_consistency=float(cw.get("behavior_consistency", 1.5)),
                unknown_space_proximity=float(cw.get("unknown_space_proximity", 1.8)),
            ),
            fallback=FallbackConfig(
                deadline_ms=float(fb.get("deadline_ms", 40.0)),
                fallback_decel_mps2=float(fb.get("fallback_decel_mps2", 4.0)),
                min_fallback_clearance_m=float(fb.get("min_fallback_clearance_m", 0.10)),
                terminate_if_fallback_infeasible=bool(fb.get("terminate_if_fallback_infeasible", True)),
            ),
        )


@dataclass
class PlanningArtifacts:
    """Rich per-step planner internals for visualization and scenario telemetry (read-only)."""

    behavior_decision: BehaviorDecision | None = None
    predictions: list[PredictedObjectTrajectory] = field(default_factory=list)
    evaluated_candidates: list[TrajectoryCandidate] = field(default_factory=list)
    occupancy_grid: OccupancyGrid2D | None = None
    terminate_scenario_recommended: bool = False


class PlanningEngine:
    """Deterministic, uncertainty-aware research Planning Engine (strictly simulation-only)."""

    def __init__(self, config: PlanningEngineConfig | None = None, clock_fn: Callable[[], float] = perf_counter) -> None:
        self.config = config or PlanningEngineConfig()
        self._clock = clock_fn
        self.eligibility_gate = PlanningEligibilityGate(self.config.eligibility)
        self.occ_builder = OccupancyBuilder(self.config.occupancy)
        self.track_estimator = SimulatedMetricTrackEstimator()
        self.predictor = MotionPredictor(self.config.prediction)
        self.behavior_planner = BehaviorPlanner(
            self.config.behavior, horizon_sec=self.config.lattice.horizon_sec,
            semantic_road_speed_cap_mps=self.config.feasibility.semantic_road_speed_cap_mps,
        )
        lattice_cfg = replace(
            self.config.lattice,
            max_jerk_mps3=min(self.config.lattice.max_jerk_mps3, self.config.feasibility.max_jerk_mps3),
            fallback_max_jerk_mps3=min(self.config.lattice.fallback_max_jerk_mps3,
                                      self.config.feasibility.fallback_max_jerk_mps3),
        )
        self.lattice_gen = LatticeTrajectoryGenerator(lattice_cfg)
        self.baseline_gen = ReferenceBaselineGenerator(lattice_cfg)
        self.evaluator = CandidateEvaluator(self.config.feasibility, self.config.cost_weights)
        self.fallback_mgr = FallbackManager(self.config.fallback)
        self._active_run_key: tuple[str, str, str, str] | None = None
        self._last_accepted_timestamp: float | None = None
        self._last_accepted_frame_id: int | None = None
        self._prev_selected_d: float | None = None
        self._cached_ref_path_key: tuple[tuple[float, float], ...] | None = None
        self._cached_ref_path: ReferencePath | None = None
        self._inject_exception: Exception | None = None  # strictly for fault-injection testing

    def reset(self) -> None:
        self.track_estimator.reset()
        self.behavior_planner.reset()
        self.fallback_mgr.reset()
        self._active_run_key = None
        self._last_accepted_timestamp = None
        self._last_accepted_frame_id = None
        self._prev_selected_d = None
        self._cached_ref_path_key = None
        self._cached_ref_path = None

    def _get_ref_path(self, waypoints: tuple[tuple[float, float], ...]) -> ReferencePath:
        if self._cached_ref_path is not None and self._cached_ref_path_key == waypoints:
            return self._cached_ref_path
        rp = ReferencePath(waypoints)
        self._cached_ref_path_key = waypoints
        self._cached_ref_path = rp
        return rp

    def _build_occupancy(self, context: PlanningSceneContext) -> OccupancyGrid2D:
        evidence, ego = context.occupancy_evidence, context.ego_state
        assert evidence is not None and ego is not None
        config = replace(
            self.config.occupancy,
            x_min_m=evidence.x_min_m, x_max_m=evidence.x_max_m,
            y_min_m=evidence.y_min_m, y_max_m=evidence.y_max_m, resolution_m=evidence.resolution_m,
        )
        local_polygons = bool(context.provenance.get("polygons_in_ego_frame", False))
        if evidence.state_grid is not None:
            grid = OccupancyGrid2D(config)
            grid.load_evidence(evidence)
            if evidence.outside_valid_range_x_m is not None:
                grid.mark_beyond_range(evidence.outside_valid_range_x_m)
            c, s = math.cos(ego.yaw_rad), math.sin(ego.yaw_rad)
            for state, polygons in ((SpatialEvidenceState.UNKNOWN, evidence.unknown_regions_xy),
                                    (SpatialEvidenceState.OCCLUDED, evidence.occluded_regions_xy)):
                for polygon in polygons:
                    if not local_polygons:
                        polygon = [[(x - ego.x_m) * c + (y - ego.y_m) * s,
                                    -(x - ego.x_m) * s + (y - ego.y_m) * c] for x, y in polygon]
                    grid.fill_polygon(polygon, state)
            return grid

        builder = self.occ_builder if config == self.occ_builder.config else OccupancyBuilder(config)
        grid, _ = builder.build(
            known_free_polygons_xy=evidence.known_free_polygons_xy,
            observed_semantic_road_polygons_xy=evidence.observed_semantic_road_polygons_xy,
            unknown_regions_xy=evidence.unknown_regions_xy,
            occluded_regions_xy=evidence.occluded_regions_xy,
            obstacles=context.obstacles,
            reliable_range_x_m=evidence.outside_valid_range_x_m,
            unresolved_image_plane_count=evidence.unresolved_image_plane_count,
            ego_pose=(ego.x_m, ego.y_m, ego.yaw_rad), polygons_in_ego_frame=local_polygons,
        )
        return grid

    def plan_with_artifacts(self, context: PlanningSceneContext) -> tuple[PlanningResult, PlanningArtifacts]:
        clock = self._clock
        t_start = clock()
        timings: dict[str, float] = {}
        artifacts = PlanningArtifacts()
        warnings = list(context.warnings)
        deadline = self.config.fallback.deadline_ms
        enforce_deadline = self.config.fallback.enforce_wallclock_deadline
        deadline_budget = (clock, t_start, deadline) if enforce_deadline else None
        replay = context.operating_mode == OperatingMode.OFFLINE_REAL_REPLAY or bool(context.provenance.get("is_real_world_footage", False))
        run_key = (context.simulation_run_id, context.scenario_id, context.operating_mode.value, context.source_bev_stream_id or "")
        if self._active_run_key is not None and self._active_run_key != run_key:
            self.reset()
            warnings.append("planner_state_reset_on_scenario_switch")
        self._active_run_key = run_key
        prior_behavior = self.behavior_planner._snapshot() if enforce_deadline else None
        prior_selection = self._prev_selected_d, self._last_accepted_timestamp, self._last_accepted_frame_id
        prior_history_len = len(self.fallback_mgr.history)

        def elapsed_ms(now: float) -> float:
            return (now - t_start) * 1000.0

        def stage_finished(name: str, start: float) -> bool:
            now = clock()
            timings[name] = round((now - start) * 1000.0, 3)
            return enforce_deadline and elapsed_ms(now) > deadline

        elig: EligibilityDecision | None = None

        def finish(
            state: BehaviorState, *, selected: TrajectoryCandidate | None = None, reason: str | None = None,
            transition: str = "", eligibility_reasons: tuple[str, ...] = (), fallback_active: bool = True,
            enforce_publication: bool = True,
        ) -> tuple[PlanningResult, PlanningArtifacts]:
            deadline_reason = "deadline_overrun_fail_closed"
            expired = reason == deadline_reason
            if enforce_publication and enforce_deadline:
                expired |= elapsed_ms(clock()) > deadline
            candidates = artifacts.evaluated_candidates
            summaries = [self._summarize(candidate) for candidate in candidates] if enforce_publication and not expired else []
            feasible_count = sum(candidate.is_feasible for candidate in candidates)

            def make_result(total_ms: float) -> PlanningResult:
                timings["total_ms"] = round(total_ms, 3)
                result_warnings = warnings
                if not enforce_deadline and total_ms > deadline:
                    result_warnings = [*warnings, f"wallclock_latency_over_budget_ms:{total_ms:.2f}"]
                return PlanningResult(
                    simulation_run_id=context.simulation_run_id, scenario_id=context.scenario_id,
                    source_frame_id=context.frame_id, source_timestamp_sec=context.simulation_timestamp_sec,
                    operating_mode=OperatingMode.OFFLINE_REAL_REPLAY if replay else context.operating_mode,
                    planner_state=BehaviorState.NO_VALID_PLAN if expired else state,
                    selected_candidate=None if expired else selected,
                    candidate_summaries=summaries,
                    rejected_candidates_count=len(candidates) - feasible_count,
                    feasible_candidates_count=feasible_count,
                    fallback_active=expired or fallback_active,
                    fallback_reason=deadline_reason if expired else reason,
                    missing_required_info=elig.missing_required_info if elig is not None else (),
                    eligibility_reasons=eligibility_reasons,
                    behavior_transition_reason=deadline_reason if expired else transition,
                    planning_latency_ms=timings["total_ms"], stage_timings_ms=timings,
                    config_version=self.config.config_version,
                    research_provenance=REAL_REPLAY_PROVENANCE_STAMP if replay else PLANNING_PROVENANCE_STAMP,
                    warnings=result_warnings,
                )

            if not expired:
                self.behavior_planner.sync_outcome_state(state)
                if selected is not None:
                    self._prev_selected_d = selected.target_lateral_offset_m
                    if elig is not None and elig.eligible_for_metric_planning:
                        self._last_accepted_timestamp = context.simulation_timestamp_sec
                        self._last_accepted_frame_id = context.frame_id
                publication_ms = elapsed_ms(clock())
                if not (enforce_publication and enforce_deadline):
                    return make_result(publication_ms), artifacts
                if publication_ms <= deadline:
                    result = make_result(publication_ms)
                    publication_ms = elapsed_ms(clock())
                    if publication_ms <= deadline:
                        return result, artifacts
            else:
                publication_ms = elapsed_ms(clock())

            expired = True
            self._prev_selected_d, self._last_accepted_timestamp, self._last_accepted_frame_id = prior_selection
            if prior_behavior is not None:
                self.behavior_planner._restore(prior_behavior)
            self.behavior_planner.sync_outcome_state(BehaviorState.NO_VALID_PLAN)
            artifacts.terminate_scenario_recommended = True
            del self.fallback_mgr.history[prior_history_len:]
            self.fallback_mgr.record(context.frame_id, context.simulation_timestamp_sec, deadline_reason,
                                     BehaviorState.NO_VALID_PLAN, False)
            return make_result(publication_ms), artifacts

        def deadline_failure() -> tuple[PlanningResult, PlanningArtifacts]:
            return finish(BehaviorState.NO_VALID_PLAN, reason="deadline_overrun_fail_closed")

        try:
            if self._inject_exception is not None:
                exc, self._inject_exception = self._inject_exception, None
                raise exc

            containment = SimulationContainmentGuard.check(context)
            if not containment.allowed_to_plan:
                replay |= containment.is_real_replay_blocked
                stage_finished("containment_eligibility_ms", t_start)
                state = BehaviorState.NO_METRIC_PLANNING if replay else BehaviorState.NO_VALID_PLAN
                artifacts.terminate_scenario_recommended = not replay
                return finish(state, reason=";".join(containment.reasons), transition="containment_guard_blocked",
                              eligibility_reasons=containment.reasons, enforce_publication=False)

            elig = self.eligibility_gate.evaluate(
                context, last_timestamp_sec=self._last_accepted_timestamp, last_frame_id=self._last_accepted_frame_id,
            )
            gate_over_budget = stage_finished("containment_eligibility_ms", t_start)
            stale_only = (not elig.eligible_for_metric_planning and bool(elig.failure_reasons)
                          and all(reason.startswith("stale_component_exceeded:") for reason in elig.failure_reasons))
            if not elig.eligible_for_metric_planning and not stale_only:
                beh = self.behavior_planner.decide(context, elig, None)
                artifacts.behavior_decision = beh
                artifacts.terminate_scenario_recommended = beh.state == BehaviorState.NO_VALID_PLAN
                return finish(beh.state, reason=";".join(elig.failure_reasons), transition=beh.transition_reason,
                              eligibility_reasons=elig.failure_reasons, enforce_publication=False)
            if gate_over_budget:
                return deadline_failure()

            ego, route, vehicle = context.ego_state, context.route_intent, context.vehicle_dimensions
            assert ego is not None and route is not None
            stage = clock()
            occ_grid = self._build_occupancy(context)
            artifacts.occupancy_grid = occ_grid
            if stage_finished("occupancy_ms", stage):
                return deadline_failure()

            stage = clock()
            motion_stale = stale_only or elig.motion_component_stale
            obstacles = [
                replace(obs, is_stale=True, age_sec=max(obs.age_sec, elig.motion_component_age_sec))
                if motion_stale or obs.age_sec > self.config.eligibility.max_object_age_sec else obs
                for obs in context.obstacles
            ]
            if elig.eligible_for_metric_planning:
                obstacles = self.track_estimator.update(
                    stream_key=run_key, timestamp_sec=context.simulation_timestamp_sec, observations=obstacles,
                )
            fallback_decel = self.config.fallback.fallback_decel_mps2
            lattice = self.lattice_gen.config
            horizon = max(
                self.config.prediction.horizon_sec,
                *(self.lattice_gen.fallback_horizon_sec(ego, decel)
                  for decel in {fallback_decel, lattice.fallback_decel_mps2, lattice.max_emergency_decel_mps2}),
            )
            predictions = self.predictor.predict_all(obstacles, horizon_sec=horizon)
            artifacts.predictions = predictions
            if stage_finished("prediction_ms", stage):
                return deadline_failure()

            stage = clock()
            ref_path = self._get_ref_path(route.reference_path_xy)
            beh = self.behavior_planner.decide(replace(context, obstacles=obstacles), elig, ref_path, occupancy_grid=occ_grid)
            artifacts.behavior_decision = beh
            if stage_finished("behavior_ms", stage):
                return deadline_failure()

            ttc = compute_metric_ttc(ego, vehicle, predictions)

            def fallback(reason: str, stage: float, *, budget_reserved: bool = False) -> tuple[PlanningResult, PlanningArtifacts]:
                if enforce_deadline and elapsed_ms(clock()) > deadline:
                    return deadline_failure()
                try:
                    outcome = self.fallback_mgr.resolve_fallback(
                        frame_id=context.frame_id, timestamp_sec=context.simulation_timestamp_sec, reason=reason,
                        ego=ego, route=route, ref_path=ref_path, vehicle=vehicle, occupancy_grid=occ_grid,
                        predictions=predictions, behavior=beh, generator=self.lattice_gen, evaluator=self.evaluator,
                        ttc_pair=ttc, deadline_budget=deadline_budget,
                    )
                except EvaluationDeadlineExceeded:
                    stage_finished("ranking_fallback_ms", stage)
                    return deadline_failure()
                if outcome.evaluated_fallback_candidate is not None:
                    artifacts.evaluated_candidates.append(outcome.evaluated_fallback_candidate)
                if stage_finished("ranking_fallback_ms", stage) or (budget_reserved and outcome.selected_candidate is None):
                    return deadline_failure()
                artifacts.terminate_scenario_recommended = outcome.terminate_scenario_recommended
                return finish(outcome.planner_state, selected=outcome.selected_candidate, reason=outcome.fallback_reason,
                              transition=beh.transition_reason, eligibility_reasons=elig.failure_reasons or elig.degraded_reasons)

            if stale_only:
                return fallback(";".join(elig.failure_reasons), clock())

            stage = clock()
            generator = self.baseline_gen if self.config.planner_mode == "reference_baseline" else self.lattice_gen
            raw = generator.generate(ego, route, ref_path, beh, vehicle)
            if stage_finished("candidate_generation_ms", stage):
                return deadline_failure()

            stage = clock()
            # Reserve a small part of the deadline for checking a single stop when time is short.
            if enforce_deadline and deadline - elapsed_ms(stage) <= min(5.0, 0.2 * deadline):
                return fallback("deadline_budget_reserved_for_fallback", stage, budget_reserved=True)
            try:
                evaluated = self.evaluator.evaluate_batch(
                    raw, ego=ego, route=route, vehicle=vehicle, occupancy_grid=occ_grid, predictions=predictions,
                    behavior=beh, prev_selected_d=self._prev_selected_d, ttc_pair=ttc, deadline_budget=deadline_budget,
                )
            except EvaluationDeadlineExceeded:
                stage_finished("feasibility_collision_ms", stage)
                return deadline_failure()
            artifacts.evaluated_candidates = evaluated
            if stage_finished("feasibility_collision_ms", stage):
                return deadline_failure()

            stage = clock()
            ranked = self.evaluator.rank_feasible(evaluated)
            if not ranked:
                return fallback("no_feasible_primary_candidate", stage)
            if stage_finished("ranking_fallback_ms", stage):
                return deadline_failure()
            selected = ranked[0]
            fb_active = selected.is_fallback or beh.state in {BehaviorState.STOP_CANDIDATE, BehaviorState.HOLD, BehaviorState.DEGRADED}
            return finish(beh.state, selected=selected, reason=beh.transition_reason if fb_active else None,
                          transition=beh.transition_reason, eligibility_reasons=elig.degraded_reasons, fallback_active=fb_active)

        except Exception as exc:
            reason = f"planner_exception:{type(exc).__name__}:{exc}"
            state = BehaviorState.NO_METRIC_PLANNING if replay else BehaviorState.NO_VALID_PLAN
            self.fallback_mgr.record(context.frame_id, context.simulation_timestamp_sec, reason, state, False)
            artifacts.terminate_scenario_recommended = not replay
            warnings.append(reason)
            return finish(state, reason=reason, transition=reason, enforce_publication=False)

    def plan(self, context: PlanningSceneContext) -> PlanningResult:
        res, _ = self.plan_with_artifacts(context)
        return res

    @staticmethod
    def _summarize(c: TrajectoryCandidate) -> CandidateSummary:
        return CandidateSummary(
            candidate_id=c.candidate_id,
            family=c.family,
            target_lateral_offset_m=c.target_lateral_offset_m,
            target_speed_mps=c.target_speed_mps,
            is_feasible=c.is_feasible,
            is_fallback=c.is_fallback,
            min_clearance_m=c.collision_eval.min_clearance_m,
            total_cost=c.cost_breakdown.total_cost if c.cost_breakdown is not None else None,
            rejection_reasons=c.rejection_reasons,
        )
