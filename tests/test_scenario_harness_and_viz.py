"""Automated verification for Workstreams I, J, L, N, O: Scenario Harness, Independent Oracle, GT Isolation, Fuzzing & Viz."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.contracts.planning import (
    BehaviorState,
    OperatingMode,
    PlanningResult,
    RealReplayEligibilityReport,
    SimEgoState,
    SimObstacleObservation,
    TrajectoryPoint,
    VehicleDimensions,
    VelocityProvenance,
)
from src.planning import PlanningEngine, PlanningEngineConfig
from src.planning.feasibility_and_collision import _obb_sat_distance
from src.safety import SimulationContainmentGuard
from simulation.scenario_runner import (
    IndependentScenarioOracle,
    PerceptionErrorInjector,
    PerceptionMode,
    ScenarioRunner,
)
from simulation.scenario_runner.oracle import _rect_polygon, polygons_distance_independent
from simulation.scenarios import (
    DEV_SCENARIOS,
    HELDOUT_FINAL_SCENARIOS,
    MANDATORY_ACCEPTANCE_SCENARIOS,
    generate_randomized_seeded_suite,
    get_scenario_by_id,
)
from visualization import (
    render_planning_2d,
    render_planning_2p5d,
    render_planning_combined,
    render_real_replay_diagnostic_panel,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "phase04_planning.yaml"


def test_scenario_suite_disjointness_and_deterministic_repeatability() -> None:
    """Dev, Mandatory Acceptance, Held-Out Final, and Stress suites MUST be strictly disjoint & deterministic."""
    dev_ids = {s.scenario_id for s in DEV_SCENARIOS}
    mand_ids = {s.scenario_id for s in MANDATORY_ACCEPTANCE_SCENARIOS}
    ho_ids = {s.scenario_id for s in HELDOUT_FINAL_SCENARIOS}
    stress_1 = generate_randomized_seeded_suite(seed=202604, count=10)
    stress_2 = generate_randomized_seeded_suite(seed=202604, count=10)
    stress_ids = {s.scenario_id for s in stress_1}

    assert dev_ids.isdisjoint(mand_ids)
    assert dev_ids.isdisjoint(ho_ids)
    assert mand_ids.isdisjoint(ho_ids)
    assert stress_ids.isdisjoint(dev_ids | mand_ids | ho_ids)
    assert [s.scenario_id for s in stress_1] == [s.scenario_id for s in stress_2]

    cfg = PlanningEngineConfig.from_yaml(CONFIG_PATH)
    r1 = ScenarioRunner(cfg, seed=42)
    r2 = ScenarioRunner(cfg, seed=42)
    scen = get_scenario_by_id("nom_04_slower_moving_lead")
    m1, recs1 = r1.run_scenario(scen, mode=PerceptionMode.MODE_C_SIM_PERCEPTION_NOISY, record_steps=True)
    m2, recs2 = r2.run_scenario(scen, mode=PerceptionMode.MODE_C_SIM_PERCEPTION_NOISY, record_steps=True)

    # Bit-for-bit identical progression, progress, clearances & visited states (excluding wall-clock latency)
    assert m1.simulated_route_progress_m == m2.simulated_route_progress_m
    assert m1.min_gt_clearance_m == m2.min_gt_clearance_m
    assert m1.visited_states == m2.visited_states
    assert [(r.ego_true.x_m, r.ego_true.y_m, r.ego_true.speed_mps) for r in recs1] == [
        (r.ego_true.x_m, r.ego_true.y_m, r.ego_true.speed_mps) for r in recs2
    ]


@pytest.mark.parametrize(
    "mode",
    [
        PerceptionMode.MODE_B_SIM_PERCEPTION_CLEAN,
        PerceptionMode.MODE_C_SIM_PERCEPTION_NOISY,
        PerceptionMode.MODE_D_SIM_PERCEPTION_STALE_INCOMPLETE,
        PerceptionMode.MODE_E_SIM_PERCEPTION_DEGRADED,
    ],
)
def test_sim_perception_modes_never_leak_ground_truth(mode: PerceptionMode) -> None:
    """Hidden simulator ground truth MUST NEVER enter SIM_PERCEPTION contexts across Modes B-E."""
    injector = PerceptionErrorInjector(seed=42)
    scen = get_scenario_by_id("nom_04_slower_moving_lead")
    ego = SimEgoState(0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0)
    rng = np.random.default_rng(7)
    ctx, _ = injector.build_context(
        manifest=scen,
        mode=mode,
        run_id="gt_iso_test",
        frame_idx=4,
        t_sec=0.8,
        ego_true=ego,
        vehicle=VehicleDimensions(),
        rng=rng,
    )
    assert ctx.operating_mode == OperatingMode.SIM_PERCEPTION
    assert ctx.provenance.get("contains_ground_truth") is False
    for obs in ctx.obstacles:
        assert obs.velocity_provenance != VelocityProvenance.SIMULATOR_GROUND_TRUTH
    verdict = SimulationContainmentGuard.check(ctx)
    assert verdict.allowed_to_plan is True and verdict.is_gt_leakage_detected is False


def test_independent_oracle_and_sat_randomized_fuzz_agreement() -> None:
    """Property/fuzz test: independent polygon oracle and OBB SAT MUST agree on overlap vs separation across 40 random pairs."""
    rng = np.random.default_rng(12345)
    for _ in range(40):
        c1 = rng.uniform(-10.0, 10.0, size=2)
        c2 = rng.uniform(-10.0, 10.0, size=2)
        y1 = float(rng.uniform(-math.pi, math.pi))
        y2 = float(rng.uniform(-math.pi, math.pi))
        l1, w1 = float(rng.uniform(1.0, 5.0)), float(rng.uniform(0.8, 2.5))
        l2, w2 = float(rng.uniform(1.0, 5.0)), float(rng.uniform(0.8, 2.5))

        sat_sep = _obb_sat_distance(c1, y1, 0.5 * l1, 0.5 * w1, c2, y2, 0.5 * l2, 0.5 * w2)
        p1 = _rect_polygon(float(c1[0]), float(c1[1]), l1, w1, y1)
        p2 = _rect_polygon(float(c2[0]), float(c2[1]), l2, w2, y2)
        ind_dist = polygons_distance_independent(p1, p2)

        # Overlap equivalence (accounting for numerical boundary epsilon)
        if sat_sep < -1e-4:
            assert ind_dist <= 1e-6, f"SAT reported overlap ({sat_sep}) but independent polygon oracle gave {ind_dist}"
        elif sat_sep > 1e-4:
            assert ind_dist > 0.0, f"SAT reported separation ({sat_sep}) but independent polygon oracle gave {ind_dist}"


def test_contract_fuzz_rejects_non_finite_and_zero_nan_serialization() -> None:
    """Fuzz invalid NaN/Inf inputs on contracts and verify PlanningResult JSON contains zero NaN/Infinity."""
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            SimEgoState(bad_val, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0)
        with pytest.raises(ValueError):
            TrajectoryPoint(0.0, 0.0, 0.0, bad_val, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0)
        with pytest.raises(ValueError):
            SimObstacleObservation("bad", "car", bad_val, 0.0, 4.5, 1.9, 0.0)

    cfg = PlanningEngineConfig.from_yaml(CONFIG_PATH)
    runner = ScenarioRunner(cfg, seed=42)
    scen = get_scenario_by_id("nom_03b_offset_hazard_bypass")
    metrics, recs = runner.run_scenario(scen, record_steps=True)
    assert metrics.passed_acceptance is True
    assert metrics.collision_count_independent_oracle == 0
    assert metrics.invalid_plan_accepted_count == 0
    s_metrics = json.dumps(metrics.to_dict(), allow_nan=False)
    s_result = json.dumps(recs[10].result.to_dict(), allow_nan=False)
    assert "NaN" not in s_metrics and "NaN" not in s_result


def test_visualizers_and_real_replay_zero_trajectory_enforcement() -> None:
    """Verify 2D, 2.5D, Combined renderers produce valid frames and real-replay renderer blocks any trajectory."""
    cfg = PlanningEngineConfig.from_yaml(CONFIG_PATH)
    runner = ScenarioRunner(cfg, seed=42)
    scen = get_scenario_by_id("nom_01_straight_lane_follow")
    _, recs = runner.run_scenario(scen, record_steps=True)
    rec = recs[5]

    img_2d = render_planning_2d(rec, scen)
    img_25d = render_planning_2p5d(rec, scen)
    img_comb = render_planning_combined(rec, scen)
    for img in (img_2d, img_25d, img_comb):
        assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
        assert img.shape[0] >= 580 and img.shape[1] >= 900

    # Real-replay renderer MUST reject any PlanningResult that somehow carried a selected_candidate!
    dummy_bgr = np.zeros((360, 640, 3), dtype=np.uint8)
    fake_report = RealReplayEligibilityReport(
        stream_id="real_test",
        frame_id=1,
        source_timestamp_sec=0.1,
        camera_profile_id="kitti_tracking_0002",
        spatial_mode="metric_estimated",
        calibration_status="verified",
        degraded_mode_status="nominal",
        lane_topology_status="structured",
        spatial_object_count=1,
        image_plane_only_object_count=0,
        non_metric_lane_count=0,
        metric_lane_count=1,
        stale_components=(),
        failed_or_missing_components=(),
        is_calibrated_probability_interval=False,
        planning_eligible_for_simulation_if_synthetic=True,
        planning_blocked_real_footage=True,
        eligibility_failure_reasons=("real_world_recorded_footage_planning_prohibited",),
        emitted_trajectory=None,
    )
    # Valid null-trajectory real replay renders cleanly
    null_res = PlanningResult(
        simulation_run_id="r",
        scenario_id="s",
        source_frame_id=1,
        source_timestamp_sec=0.1,
        operating_mode=OperatingMode.OFFLINE_REAL_REPLAY,
        planner_state=BehaviorState.NO_METRIC_PLANNING,
        selected_candidate=None,
        fallback_active=True,
        fallback_reason="real_footage_blocked",
    )
    diag_img = render_real_replay_diagnostic_panel(
        source_image_bgr=dummy_bgr,
        report=fake_report,
        engine_result=null_res,
        title="Test Passive Audit",
    )
    assert diag_img.dtype == np.uint8 and diag_img.shape[0] == 574

    # Attempting to pass a PlanningResult with a trajectory MUST fail loudly!
    with pytest.raises(AssertionError):
        render_real_replay_diagnostic_panel(
            source_image_bgr=dummy_bgr,
            report=fake_report,
            engine_result=rec.result,  # has selected_candidate != None!
            title="Illegal Trajectory Test",
        )


def test_key_mandatory_scenarios_pass_with_zero_collisions_and_under_deadline() -> None:
    """Regression guard across key mandatory nominal, challenging, fault, and recovery scenarios."""
    cfg = PlanningEngineConfig.from_yaml(CONFIG_PATH)
    runner = ScenarioRunner(cfg, seed=42)
    key_ids = (
        "nom_01_straight_lane_follow",
        "chal_06_unknown_occupancy_ahead",
        "chal_09_no_feasible_candidate",
        "fault_01_missing_calibration",
        "fault_12_recovery_after_valid_inputs_return",
        "fault_13_planner_exception_isolation",
    )
    # Warm up planner JIT/caches once so short fault runs don't suffer cold-start GC spikes
    runner.run_scenario(get_scenario_by_id("nom_01_straight_lane_follow"))
    for sid in key_ids:
        m, _ = runner.run_scenario(get_scenario_by_id(sid))
        assert m.passed_acceptance is True, f"{sid} failed: {m.failure_notes}"
        assert m.collision_count_independent_oracle == 0
        assert m.invalid_plan_accepted_count == 0
        assert m.unknown_space_violation_steps == 0
        if m.total_steps >= 20:
            assert m.latency_p95_ms < 40.0
        else:
            assert m.latency_p50_ms < 40.0


def test_production_swept_evaluator_agrees_with_oracle_on_moving_and_rotating_obstacles() -> None:
    """P1-2: Exercise production CandidateEvaluator swept path against IndependentScenarioOracle for moving & rotating actors."""
    from src.contracts.planning import RouteIntent
    from src.planning.behavior import BehaviorDecision
    from src.planning.feasibility_and_collision import CandidateEvaluator, FeasibilityConfig
    from src.planning.trajectory_generator import RawCandidate
    from src.prediction.motion_models import MotionHypothesisType, PredictedObjectTrajectory, PredictedPose

    evaluator = CandidateEvaluator(FeasibilityConfig(footprint_safety_buffer_m=0.0, collision_substep_m=0.45))
    vehicle = VehicleDimensions()
    ego = SimEgoState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    route = RouteIntent("r", ((0.0, 0.0), (40.0, 0.0)), 5.0, 3.5)
    beh = BehaviorDecision(BehaviorState.HOLD, BehaviorState.HOLD, 0.0, 5.0, None, None, None, None, "hold", False, {})

    # Stationary ego held across t=0..0.2s while fast 0.4 m obstacle crosses from y=-2 to y=+2
    hold_pts = (
        TrajectoryPoint(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        TrajectoryPoint(0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )
    raw_hold = RawCandidate("hold", "fallback_hold", 0.0, 0.0, hold_pts, (0.0, 0.0), True, {})
    fast_pred = PredictedObjectTrajectory(
        object_id="fast_cross",
        canonical_class="pedestrian",
        hypothesis_type=MotionHypothesisType.CONSTANT_VELOCITY,
        velocity_provenance=VelocityProvenance.SIMULATOR_GROUND_TRUTH,
        observation_status="observed",
        vx_used_mps=0.0,
        vy_used_mps=20.0,
        length_m=0.4,
        width_m=0.4,
        poses=(
            PredictedPose(0.0, 0.0, -2.0, math.pi / 2, 0.0, 0.0),
            PredictedPose(0.2, 0.0, 2.0, math.pi / 2, 0.0, 0.0),
        ),
    )
    ev_fast = evaluator.evaluate_candidate(
        raw_hold, ego=ego, route=route, vehicle=vehicle, occupancy_grid=None, predictions=[fast_pred], behavior=beh
    )
    assert ev_fast.collision_eval.collision_free is False
    assert "fast_cross" in ev_fast.collision_eval.colliding_object_ids

    # Independent oracle agrees on fast crossing collision at t=0.1s
    ego_poly = _rect_polygon(0.0, 0.0, vehicle.length_m, vehicle.width_m, 0.0)
    act_poly_mid = _rect_polygon(0.0, 0.0, 0.4, 0.4, math.pi / 2)
    assert polygons_distance_independent(ego_poly, act_poly_mid) == 0.0

    # Rotating obstacle sweeping corner into ego between knots (0 -> pi/2 in 0.2s)
    rot_pred = PredictedObjectTrajectory(
        object_id="rot_bar",
        canonical_class="car",
        hypothesis_type=MotionHypothesisType.CONSTANT_VELOCITY,
        velocity_provenance=VelocityProvenance.SIMULATOR_GROUND_TRUTH,
        observation_status="observed",
        vx_used_mps=0.0,
        vy_used_mps=0.0,
        length_m=6.0,
        width_m=0.4,
        poses=(
            PredictedPose(0.0, 0.0, 2.4, 0.0, 0.0, 0.0),
            PredictedPose(0.2, 0.0, 2.4, math.pi / 2, 0.0, 0.0),
        ),
    )
    ev_rot = evaluator.evaluate_candidate(
        raw_hold, ego=ego, route=route, vehicle=vehicle, occupancy_grid=None, predictions=[rot_pred], behavior=beh
    )
    assert ev_rot.collision_eval.collision_free is False
    act_rot_end = _rect_polygon(0.0, 2.4, 6.0, 0.4, math.pi / 2)
    assert polygons_distance_independent(ego_poly, act_rot_end) == 0.0


def test_harness_enforces_outcomes_stop_lines_faults_stale_history_and_pooled_latency() -> None:
    """P1-6, P1-11, P2-4: Verify strict outcome verdicts, red stop-line enforcement, historical stale state & pooled P95."""
    from dataclasses import replace as dc_replace

    cfg = PlanningEngineConfig.from_yaml(CONFIG_PATH)
    runner = ScenarioRunner(cfg, seed=42)

    # 1. Removing the fault from fault_03 MUST fail safe_stop_or_hold (or safe_fallback_or_no_plan)
    f03 = get_scenario_by_id("fault_03_stale_detections")
    f03_no_fault = dc_replace(f03, fault_events=())
    m_no_fault, _ = runner.run_scenario(f03_no_fault)
    assert m_no_fault.passed_acceptance is False
    assert any("not_reached" in note or "not_triggered" in note for note in m_no_fault.failure_notes)
    # Also test safe_fallback_or_no_plan specifically when its fault is removed
    f01 = get_scenario_by_id("fault_01_missing_calibration")
    m_f01_no_fault, _ = runner.run_scenario(dc_replace(f01, fault_events=()))
    assert m_f01_no_fault.passed_acceptance is False
    assert any("not_triggered" in note for note in m_f01_no_fault.failure_notes)

    # 2. safe_stop_or_hold MUST fail if ego cruises without stopping OR starts from rest and finishes moving!
    nom01 = get_scenario_by_id("nom_01_straight_lane_follow")
    fake_stop = dc_replace(nom01, scenario_id="test_fake_stop", duration_sec=3.0, expected_outcome="safe_stop_or_hold")
    m_fake_stop, _ = runner.run_scenario(fake_stop)
    assert m_fake_stop.passed_acceptance is False
    assert any("expected_stop_or_hold_not_reached" in note for note in m_fake_stop.failure_notes)

    start_rest_accelerate = dc_replace(
        nom01, scenario_id="test_rest_then_move", duration_sec=2.0, ego_v0_mps=0.0, target_speed_mps=6.0, expected_outcome="safe_stop_or_hold"
    )
    m_rest_move, _ = runner.run_scenario(start_rest_accelerate)
    assert m_rest_move.final_speed_mps > 0.35
    assert m_rest_move.passed_acceptance is False
    assert any("expected_stop_or_hold_not_reached" in note for note in m_rest_move.failure_notes)

    # 3. Red stop-line scenario MUST NOT cross red stop line (enforced by BOTH planner and oracle)
    red_line = dc_replace(
        nom01,
        scenario_id="test_red_stop_line",
        duration_sec=5.0,
        ego_v0_mps=4.0,
        target_speed_mps=8.0,
        synthetic_traffic_control="red",
        stop_line_s_m=15.0,
        expected_outcome="safe_stop_or_hold",
    )
    m_red, recs_red = runner.run_scenario(red_line, record_steps=True)
    assert m_red.invalid_plan_accepted_count == 0
    assert m_red.simulated_route_progress_m + 0.5 * runner.vehicle.length_m <= 15.40
    assert m_red.passed_acceptance is True

    # 4. Mode D stale observations MUST reflect historical actor state at t - age, NOT current t!
    injector = PerceptionErrorInjector(seed=42)
    lead_scen = get_scenario_by_id("nom_04_slower_moving_lead")
    ego = SimEgoState(12.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.6)
    ctx_stale, _ = injector.build_context(
        manifest=lead_scen,
        mode=PerceptionMode.MODE_D_SIM_PERCEPTION_STALE_INCOMPLETE,
        run_id="stale_hist_test",
        frame_idx=3,  # triggers Mode D staleness (age=0.72 s)
        t_sec=2.0,
        ego_true=ego,
        vehicle=VehicleDimensions(),
        rng=np.random.default_rng(11),
    )
    assert ctx_stale.component_freshness["detection"].is_stale is True
    assert len(ctx_stale.obstacles) == 1
    obs_stale = ctx_stale.obstacles[0]
    assert obs_stale.provenance["observation_timestamp_sec"] == pytest.approx(2.0 - 0.72, abs=1e-3)
    # Historical actor x at t=1.28s is 26 + 5.5*1.28 = 33.04m vs current t=2.0s = 37.0m!
    assert obs_stale.x_m is not None and obs_stale.x_m < 35.5

    # 5. SuiteReport overall latency percentiles MUST be pooled over individual ticks
    suite_rep = runner.run_suite("mini_pooled", (nom01, get_scenario_by_id("nom_03_stationary_obstacle_ahead")))
    assert suite_rep.total_ticks == sum(s.total_steps for s in suite_rep.scenarios)
    assert suite_rep.overall_latency_p50_ms <= suite_rep.overall_latency_p95_ms <= suite_rep.overall_latency_p99_ms
