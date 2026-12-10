"""Unit and integration tests for Workstreams G, H, K (Feasibility, Collision, Fallback, Adapter, Engine)."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from simulation.scenario_runner.oracle import _rect_polygon, polygons_distance_independent
from src.contracts.perception import ComponentFreshness, DegradedModeStatus, ValidityStatus
from src.contracts import SimulatedBEVSceneInput
from src.contracts.planning import (
    REAL_REPLAY_PROVENANCE_STAMP,
    BehaviorState,
    OccupancyEvidence,
    OperatingMode,
    PlanningSceneContext,
    RouteIntent,
    SimEgoState,
    SimObstacleObservation,
    SpatialEvidenceState,
    TrajectoryPoint,
    VehicleDimensions,
    VelocityProvenance,
)
from src.contracts.spatial import SpatialMode
from src.planning import (
    CandidateEvaluator,
    CostWeights,
    FallbackConfig,
    FeasibilityConfig,
    OccupancyBuilder,
    OccupancyConfig,
    OccupancyGrid2D,
    Phase03SceneAdapter,
    PlanningEngine,
    PlanningEngineConfig,
    ReferencePath,
    STATE_TO_CODE,
    bev_scene_frame_from_dict,
    compute_metric_ttc,
)
from src.planning.behavior import BehaviorDecision
from src.planning.fallback import FallbackManager
from src.planning.feasibility_and_collision import EvaluationDeadlineExceeded, _forecast_boxes, _interpolate_swept_arrays
from src.planning.scene_adapter import SyntheticBEVSimulatorSession
from src.planning.trajectory_generator import LatticeTrajectoryGenerator, RawCandidate
from src.prediction import MotionPredictionConfig, MotionPredictor
from src.prediction.motion_models import PredictedPose, _prediction_pose_arrays


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "phase04_planning.yaml"
PHASE03_ASSETS = REPO_ROOT / "reports" / "assets" / "phase03"
SYNTHETIC_ROAD_XY = ((-5.0, -4.0), (50.0, -4.0), (50.0, 4.0), (-5.0, 4.0))


def _straight_route(length_m: float = 100.0, speed_mps: float = 10.0, half_width_m: float = 3.2) -> RouteIntent:
    pts = tuple((float(x), 0.0) for x in range(0, int(length_m) + 1, 5))
    return RouteIntent(
        route_id="route_straight",
        supported_maneuver="lane_follow",
        reference_path_xy=pts,
        target_speed_mps=speed_mps,
        corridor_half_width_m=half_width_m,
    )


def _sim_context(
    *,
    ego_x: float = 0.0,
    ego_v: float = 8.0,
    obstacles: list[SimObstacleObservation] | None = None,
    unknown_polys: list[list[list[float]]] | None = None,
    reliable_range_m: float = 50.0,
    freshness: dict[str, ComponentFreshness] | None = None,
    spatial_mode: SpatialMode = SpatialMode.METRIC_ESTIMATED,
    calibration_status: str = "verified",
    operating_mode: OperatingMode = OperatingMode.SIM_ORACLE,
    ego_state: SimEgoState | None = None,
    route: RouteIntent | None = None,
    omit_ego: bool = False,
    omit_route: bool = False,
) -> PlanningSceneContext:
    ego = None if omit_ego else (ego_state or SimEgoState(x_m=ego_x, y_m=0.0, yaw_rad=0.0, speed_mps=ego_v, accel_mps2=0.0, yaw_rate_rad_s=0.0, timestamp_sec=1.0))
    rt = None if omit_route else (route or _straight_route())
    obs = list(obstacles or [])
    known_free = [[[ego_x - 5.0, -4.5], [ego_x + 55.0, -4.5], [ego_x + 55.0, 4.5], [ego_x - 5.0, 4.5]]]
    occ_builder = OccupancyBuilder(OccupancyConfig(x_min_m=-5.0, x_max_m=55.0, y_min_m=-14.0, y_max_m=14.0))
    _, occ_ev = occ_builder.build(
        known_free_polygons_xy=known_free if operating_mode == OperatingMode.SIM_ORACLE else [],
        observed_semantic_road_polygons_xy=known_free if operating_mode == OperatingMode.SIM_PERCEPTION else [],
        unknown_regions_xy=unknown_polys or [],
        obstacles=obs,
        reliable_range_x_m=reliable_range_m,
        ego_pose=(ego.x_m, ego.y_m, ego.yaw_rad) if ego is not None else None,
    )
    return PlanningSceneContext(
        simulation_run_id="test_run",
        scenario_id="test_scen",
        frame_id=1,
        simulation_timestamp_sec=1.0,
        operating_mode=operating_mode,
        spatial_mode=spatial_mode,
        calibration_status=calibration_status,
        provenance={"simulation_only": True, "is_real_world_footage": False},
        ego_state=ego,
        vehicle_dimensions=VehicleDimensions(),
        route_intent=rt,
        obstacles=obs,
        occupancy_evidence=occ_ev,
        component_freshness=freshness or {},
    )


def test_hard_feasibility_cannot_be_overridden_by_cost_weights() -> None:
    """An infeasible candidate (corridor violation or collision) MUST get cost_breakdown=None and never rank."""
    ego = SimEgoState(x_m=0.0, y_m=0.4, yaw_rad=0.0, speed_mps=7.0, accel_mps2=0.0, yaw_rate_rad_s=0.0, timestamp_sec=1.0)
    route = _straight_route(half_width_m=2.5)
    veh = VehicleDimensions()
    beh = BehaviorDecision(
        state=BehaviorState.FOLLOW_REFERENCE,
        previous_state=BehaviorState.FOLLOW_REFERENCE,
        target_speed_mps=10.0,
        desired_gap_m=20.0,
        lead_object_id=None,
        lead_distance_m=None,
        lead_speed_mps=None,
        stop_distance_s_m=None,
        transition_reason="nominal",
    )
    # Candidate 1: cleanly inside corridor, moderate speed
    pts_ok = tuple(
        TrajectoryPoint(t_sec=i * 0.2, x_m=i * 1.4, y_m=0.4, yaw_rad=0.0, curvature_rad_per_m=0.0, speed_mps=7.0, accel_mps2=0.0, jerk_mps3=0.0, s_m=i * 1.4, d_m=0.4)
        for i in range(11)
    )
    # Candidate 2: exact target speed (would have tiny cost!) but violates corridor width (d=2.4 + half_width 0.95 > 2.5)
    pts_bad = tuple(
        TrajectoryPoint(t_sec=i * 0.2, x_m=i * 2.0, y_m=2.4, yaw_rad=0.0, curvature_rad_per_m=0.0, speed_mps=10.0, accel_mps2=0.0, jerk_mps3=0.0, s_m=i * 2.0, d_m=2.4)
        for i in range(11)
    )
    raw_ok = RawCandidate("ok", "frenet_lattice", 0.4, 7.0, pts_ok, tuple(p.speed_mps for p in pts_ok), False, {})
    raw_bad = RawCandidate("bad", "frenet_lattice", 2.4, 10.0, pts_bad, tuple(p.speed_mps for p in pts_bad), False, {})

    # Even with extreme weights rewarding progress, bad candidate MUST remain rejected
    evaluator = CandidateEvaluator(FeasibilityConfig(), CostWeights(progress=1000.0, reference_deviation=0.001))
    c_ok = evaluator.evaluate_candidate(raw_ok, ego=ego, route=route, vehicle=veh, occupancy_grid=None, predictions=[], behavior=beh)
    c_bad = evaluator.evaluate_candidate(raw_bad, ego=ego, route=route, vehicle=veh, occupancy_grid=None, predictions=[], behavior=beh)

    assert c_ok.is_feasible is True and c_ok.cost_breakdown is not None
    assert c_bad.is_feasible is False and c_bad.cost_breakdown is None
    assert "corridor_boundary_violation" in c_bad.rejection_reasons
    ranked = evaluator.rank_feasible([c_bad, c_ok])
    assert [c.candidate_id for c in ranked] == ["ok"]


def test_swept_footprint_catches_obstacle_between_discrete_waypoints_and_ttc_rules() -> None:
    """Dense swept OBB SAT must catch a narrow obstacle sitting strictly between discrete waypoints."""
    ego = SimEgoState(x_m=0.0, y_m=0.0, yaw_rad=0.0, speed_mps=15.0, accel_mps2=0.0, yaw_rate_rad_s=0.0, timestamp_sec=1.0)
    route = _straight_route(speed_mps=15.0)
    veh = VehicleDimensions(length_m=1.2, width_m=1.2, wheelbase_m=0.8)
    # Discrete points spaced by 0.5 s => 7.5 m apart! Obstacle sits at x=3.75 m (exact midpoint between pt 0 and pt 1)
    pts = tuple(
        TrajectoryPoint(t_sec=i * 0.5, x_m=i * 7.5, y_m=0.0, yaw_rad=0.0, curvature_rad_per_m=0.0, speed_mps=15.0, accel_mps2=0.0, jerk_mps3=0.0, s_m=i * 7.5, d_m=0.0)
        for i in range(5)
    )
    raw = RawCandidate("fast_sparse", "test", 0.0, 15.0, pts, tuple(p.speed_mps for p in pts), False, {})
    obs_unknown_vel = SimObstacleObservation(
        object_id="ped_mid",
        canonical_class="pedestrian",
        x_m=3.75,
        y_m=0.0,
        length_m=0.6,
        width_m=0.6,
        yaw_rad=0.0,
        vx_mps=None,
        vy_mps=None,
        velocity_provenance=VelocityProvenance.UNKNOWN,
        bound_x_m=0.1,
        bound_y_m=0.1,
    )
    predictor = MotionPredictor(MotionPredictionConfig(horizon_sec=2.0, dt_sec=0.2))
    preds = predictor.predict_all([obs_unknown_vel])
    # TTC must refuse to fabricate a number when velocity is UNKNOWN
    ttc_val, ttc_status = compute_metric_ttc(ego, veh, preds)
    assert ttc_val is None and ttc_status == "unavailable_missing_corridor_metric_motion"

    # Now verify TTC computes cleanly when valid metric velocity IS supplied
    obs_metric_vel = replace(obs_unknown_vel, vx_mps=0.0, vy_mps=0.0, velocity_provenance=VelocityProvenance.SIMULATOR_GROUND_TRUTH)
    preds_m = predictor.predict_all([obs_metric_vel])
    ttc_val_m, ttc_status_m = compute_metric_ttc(ego, veh, preds_m)
    assert ttc_status_m == "computed_valid_metric_sim" and ttc_val_m is not None and ttc_val_m > 0.0

    beh = BehaviorDecision(
        state=BehaviorState.FOLLOW_REFERENCE,
        previous_state=BehaviorState.FOLLOW_REFERENCE,
        target_speed_mps=15.0,
        desired_gap_m=25.0,
        lead_object_id=None,
        lead_distance_m=None,
        lead_speed_mps=None,
        stop_distance_s_m=None,
        transition_reason="nominal",
    )
    evaluator = CandidateEvaluator(FeasibilityConfig(collision_substep_m=0.4), CostWeights())
    evaluated = evaluator.evaluate_candidate(raw, ego=ego, route=route, vehicle=veh, occupancy_grid=None, predictions=preds_m, behavior=beh)
    assert evaluated.collision_eval.collision_free is False
    assert "ped_mid" in evaluated.collision_eval.colliding_object_ids
    assert evaluated.is_feasible is False
    assert "swept_footprint_collision" in evaluated.rejection_reasons


def test_engine_fallback_modes_exception_isolation_deadline_and_infeasible_fallback() -> None:
    """Exercise all critical fallback failure modes, exception isolation, deadline overrun, and infeasible fallback."""
    cfg = PlanningEngineConfig.from_yaml(CONFIG_PATH, planner_mode="frenet_lattice")
    cfg = replace(cfg, fallback=replace(cfg.fallback, enforce_wallclock_deadline=False))
    engine = PlanningEngine(cfg)

    # 1. Nominal clean run succeeds & is bit-for-bit deterministic
    ctx_nom = _sim_context(ego_v=9.0)
    r1 = engine.plan(ctx_nom)
    engine.reset()
    r2 = engine.plan(ctx_nom)
    assert r1.planner_state == BehaviorState.FOLLOW_REFERENCE
    assert r1.selected_candidate is not None and r1.selected_candidate.is_feasible
    assert r1.selected_candidate.to_dict() == r2.selected_candidate.to_dict()

    # 2. Reference baseline mode also loads cleanly and produces centerline candidate
    engine_ref = PlanningEngine(replace(cfg, planner_mode="reference_baseline"))
    r_ref = engine_ref.plan(ctx_nom)
    assert r_ref.selected_candidate is not None and r_ref.selected_candidate.family == "reference_baseline"

    # 3. Missing ego -> NO_VALID_PLAN (null plan)
    engine.reset()
    r_no_ego = engine.plan(_sim_context(omit_ego=True))
    assert r_no_ego.planner_state == BehaviorState.NO_VALID_PLAN and r_no_ego.selected_candidate is None

    # 4. Missing route -> NO_VALID_PLAN (null plan)
    engine.reset()
    r_no_route = engine.plan(_sim_context(omit_route=True))
    assert r_no_route.planner_state == BehaviorState.NO_VALID_PLAN and r_no_route.selected_candidate is None

    # 5. NON_METRIC -> NO_METRIC_PLANNING (null plan)
    engine.reset()
    r_nm = engine.plan(_sim_context(spatial_mode=SpatialMode.NON_METRIC, calibration_status="estimated"))
    assert r_nm.planner_state == BehaviorState.NO_METRIC_PLANNING and r_nm.selected_candidate is None

    # 6. Stale perception exceeding threshold -> explicit fallback stop (never blindly cruise!)
    engine.reset()
    stale = {
        "detections": ComponentFreshness(
            component="detections",
            source_frame_id=1,
            source_timestamp=0.1,
            age_sec=1.5,
            frame_lag=12,
            is_stale=True,
            validity_status=ValidityStatus.STALE,
        )
    }
    r_stale = engine.plan(_sim_context(freshness=stale))
    assert r_stale.fallback_active is True
    assert r_stale.planner_state in {BehaviorState.STOP_CANDIDATE, BehaviorState.HOLD, BehaviorState.NO_VALID_PLAN}

    # 7. Unknown occupancy directly ahead blocks cruising -> slow/stop/fallback, never cruise through unknown!
    engine.reset()
    unk_wall = [[[8.0, -5.0], [28.0, -5.0], [28.0, 5.0], [8.0, 5.0]]]
    r_unk = engine.plan(_sim_context(ego_v=8.0, unknown_polys=unk_wall))
    if r_unk.selected_candidate is not None:
        assert r_unk.selected_candidate.collision_eval.unknown_space_violation is False
        assert r_unk.selected_candidate.points[-1].speed_mps <= 0.5
    else:
        assert r_unk.planner_state == BehaviorState.NO_VALID_PLAN

    # 8. Infeasible fallback (obstacle right in front of fast ego at x=3.5 m) -> NO_VALID_PLAN + terminate_scenario
    engine.reset()
    wall_obs = [
        SimObstacleObservation(
            object_id="imminent_wall",
            canonical_class="car",
            x_m=4.5,
            y_m=0.0,
            length_m=4.5,
            width_m=6.5,
            yaw_rad=0.0,
            vx_mps=0.0,
            vy_mps=0.0,
            velocity_provenance=VelocityProvenance.SIMULATOR_GROUND_TRUTH,
            bound_x_m=0.2,
            bound_y_m=0.2,
        )
    ]
    r_infeas, art_infeas = engine.plan_with_artifacts(_sim_context(ego_v=12.0, obstacles=wall_obs))
    assert r_infeas.planner_state == BehaviorState.NO_VALID_PLAN
    assert r_infeas.selected_candidate is None
    assert art_infeas.terminate_scenario_recommended is True
    assert "fallback_candidate_infeasible" in (r_infeas.fallback_reason or "")

    # 9. Planner internal exception isolation -> caught cleanly, returns NO_VALID_PLAN with no crash
    engine.reset()
    engine._inject_exception = RuntimeError("simulated_solver_crash")
    r_exc, art_exc = engine.plan_with_artifacts(ctx_nom)
    assert r_exc.planner_state == BehaviorState.NO_VALID_PLAN
    assert r_exc.selected_candidate is None
    assert art_exc.terminate_scenario_recommended is True
    assert "planner_exception:RuntimeError:simulated_solver_crash" in (r_exc.fallback_reason or "")

    # 10. Deadline overrun -> triggers fallback path cleanly
    cfg_tight = replace(cfg, fallback=FallbackConfig(deadline_ms=0.0))
    engine_tight = PlanningEngine(cfg_tight)
    r_dl = engine_tight.plan(ctx_nom)
    assert r_dl.fallback_active is True
    assert "deadline_overrun" in (r_dl.fallback_reason or "")


@pytest.mark.parametrize(
    "sample_file,expected_sim_spatial_ok",
    [
        ("sample_bev_scene_frame_comma2k19_non_metric.json", False),
        ("sample_bev_scene_frame_kitti0002.json", True),
        ("sample_bev_scene_frame_missing_calib.json", False),
    ],
)
def test_phase03_adapter_real_replay_audit_and_strict_zero_trajectory_containment(
    sample_file: str, expected_sim_spatial_ok: bool
) -> None:
    """Real recorded Phase 03 BEVSceneFrame artifacts MUST NEVER emit any driving trajectory."""
    raw = json.loads((PHASE03_ASSETS / sample_file).read_text(encoding="utf-8"))
    bev = bev_scene_frame_from_dict(raw)
    adapter = Phase03SceneAdapter()
    report = adapter.audit_real_replay(bev)

    assert report.planning_blocked_real_footage is True
    assert report.emitted_trajectory is None
    assert report.planning_eligible_for_simulation_if_synthetic is expected_sim_spatial_ok
    assert "real_world_recorded_footage_planning_prohibited" in report.eligibility_failure_reasons

    # Adapting as real footage and feeding into PlanningEngine MUST return NO_METRIC_PLANNING & None candidate
    ctx = adapter.adapt_bev_scene(
        bev,
        simulation_run_id="real_audit",
        scenario_id=sample_file,
        ego_state=None,
        route_intent=None,
        is_real_world_footage=True,
    )
    assert ctx.operating_mode == OperatingMode.OFFLINE_REAL_REPLAY
    engine = PlanningEngine(PlanningEngineConfig.from_yaml(CONFIG_PATH))
    res = engine.plan(ctx)
    assert res.planner_state == BehaviorState.NO_METRIC_PLANNING
    assert res.selected_candidate is None
    assert res.fallback_active is True


def test_synthetic_bev_preserves_semantic_road_and_can_plan() -> None:
    session = SyntheticBEVSimulatorSession("sim_bev_test", "synthetic_fixture", "sim-test-bev")
    sim_input = session.emit_synthetic_scene(frame_id=1, timestamp_sec=1.0, road_polygon_xy=SYNTHETIC_ROAD_XY)
    ctx = Phase03SceneAdapter().adapt_simulated_bev_scene(
        sim_input,
        ego_state=SimEgoState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        route_intent=_straight_route(speed_mps=4.0),
    )
    assert ctx.operating_mode == OperatingMode.SIM_PERCEPTION
    assert ctx.occupancy_evidence is not None
    assert ctx.occupancy_evidence.semantic_road_is_not_verified_free_space is True
    assert ctx.occupancy_evidence.state_counts.get(SpatialEvidenceState.KNOWN_FREE_SIMULATION.value, 0) == 0
    res = _untimed_engine().plan(ctx)
    assert res.selected_candidate is not None
    assert max(res.selected_candidate.speed_profile_mps) <= 5.0
    payload_str = json.dumps(res.to_dict(), allow_nan=False)
    assert "NaN" not in payload_str and "Infinity" not in payload_str


def _fresh_for(frame_id: int, ts: float) -> dict[str, ComponentFreshness]:
    return {name: ComponentFreshness(name, frame_id, ts, 0, 0.0, False, ValidityStatus.VALID)
            for name in ("detection", "tracking", "segmentation")}


def _tick(ctx: PlanningSceneContext, frame_id: int, ts: float) -> PlanningSceneContext:
    return replace(ctx, frame_id=frame_id, simulation_timestamp_sec=ts,
                   ego_state=replace(ctx.ego_state, timestamp_sec=ts), component_freshness=_fresh_for(frame_id, ts))


def _untimed_engine() -> PlanningEngine:
    cfg = PlanningEngineConfig.from_yaml(CONFIG_PATH)
    return PlanningEngine(replace(cfg, fallback=replace(cfg.fallback, enforce_wallclock_deadline=False)))


@pytest.mark.parametrize("relabeled", [False, True], ids=["original", "relabeled"])
def test_generic_kitti_bev_ingress_is_passive_even_with_ego_and_route(relabeled: bool) -> None:
    raw = json.loads((PHASE03_ASSETS / "sample_bev_scene_frame_kitti0002.json").read_text(encoding="utf-8"))
    bev = bev_scene_frame_from_dict(raw)
    assert bev.frame_id == 157
    if relabeled:
        bev = replace(bev, stream_id="sim_clean", camera_profile_id="sim_cam", ego_motion_source="unavailable")
    inputs = dict(simulation_run_id="audit", scenario_id="kitti", route_intent=_straight_route(),
                  ego_state=SimEgoState(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, bev.source_timestamp))
    sim_input = SyntheticBEVSimulatorSession("audit", "kitti", bev.stream_id).emit_synthetic_scene(
        frame_id=bev.frame_id, timestamp_sec=bev.source_timestamp, road_polygon_xy=SYNTHETIC_ROAD_XY,
    )
    for flags in ({}, {"is_real_world_footage": False, "simulator_authorization": sim_input}):
        context = Phase03SceneAdapter().adapt_bev_scene(bev, **inputs, **flags)
        assert context.operating_mode == OperatingMode.OFFLINE_REAL_REPLAY
        assert context.provenance["is_real_world_footage"] is True
        assert context.provenance["simulation_only"] is False
        assert context.provenance["simulator_authorized"] is False
        result = PlanningEngine(PlanningEngineConfig.from_yaml(CONFIG_PATH), clock_fn=lambda: 0.0).plan(context)
        assert result.planner_state == BehaviorState.NO_METRIC_PLANNING and result.selected_candidate is None


def test_external_bev_cannot_be_wrapped_or_adapted_as_synthetic_input() -> None:
    bev = bev_scene_frame_from_dict(json.loads((PHASE03_ASSETS / "sample_bev_scene_frame_kitti0002.json").read_text(encoding="utf-8")))
    with pytest.raises((TypeError, ValueError)):
        SimulatedBEVSceneInput(scene=bev)
    with pytest.raises((TypeError, ValueError)):
        SyntheticBEVSimulatorSession("run", "scenario", "sim_clean").emit_synthetic_scene(scene=bev)
    with pytest.raises(ValueError, match="SyntheticBEVSimulatorSession"):
        Phase03SceneAdapter().adapt_simulated_bev_scene(bev, ego_state=_sim_context().ego_state, route_intent=_straight_route())


@pytest.mark.parametrize("failure", ["non_metric", "calibration", "frame", "ego_frame", "ego", "route", "occupancy", "critical", "missing_critical"])
def test_hard_eligibility_failure_never_calls_fallback(failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _untimed_engine()
    ctx = _tick(_sim_context(operating_mode=OperatingMode.SIM_PERCEPTION), 10, 10.0)
    if failure == "non_metric":
        ctx.spatial_mode = SpatialMode.NON_METRIC
    elif failure == "calibration":
        ctx.calibration_status = "missing"
    elif failure == "frame":
        ctx.coordinate_frame = "incompatible"
    elif failure == "ego_frame":
        ctx.ego_state = replace(ctx.ego_state, coordinate_frame="incompatible")
    elif failure == "ego":
        ctx.ego_state = None
    elif failure == "route":
        ctx.route_intent = None
    elif failure == "occupancy":
        ctx.occupancy_evidence = None
    elif failure == "critical":
        ctx.component_freshness["detection"] = replace(ctx.component_freshness["detection"], validity_status=ValidityStatus.ERROR)
    else:
        del ctx.component_freshness["tracking"]
    monkeypatch.setattr(engine.fallback_mgr, "resolve_fallback", lambda **kwargs: pytest.fail("hard failure entered fallback"))
    result = engine.plan(ctx)
    assert result.planner_state in {BehaviorState.NO_METRIC_PLANNING, BehaviorState.NO_VALID_PLAN}
    assert result.selected_candidate is None


@pytest.mark.parametrize("obstructed", [False, True])
def test_only_stale_fallback_uses_real_occupancy_and_inflated_predictions(obstructed: bool) -> None:
    engine = _untimed_engine()
    obstacle = SimObstacleObservation("hazard", "car", 7.0 if obstructed else 35.0, 0.0, 4.0, 2.0, 0.0,
                                      0.0, 0.0, VelocityProvenance.ESTIMATED_METRIC_TRACK)
    ctx = _tick(_sim_context(ego_v=8.0, obstacles=[obstacle], operating_mode=OperatingMode.SIM_PERCEPTION), 10, 10.0)
    ctx.component_freshness["detection"] = replace(ctx.component_freshness["detection"], source_timestamp=9.1)
    result, artifacts = engine.plan_with_artifacts(ctx)
    assert result.fallback_active and artifacts.occupancy_grid is not None
    assert len(artifacts.predictions) == 1
    assert artifacts.predictions[0].assumptions["predicted_track_inflated"] is True
    assert artifacts.predictions[0].poses[0].radius_x_m > 0.15
    if obstructed:
        assert result.planner_state == BehaviorState.NO_VALID_PLAN and result.selected_candidate is None
        assert not artifacts.evaluated_candidates[-1].collision_eval.collision_free
    else:
        assert result.selected_candidate is not None and result.selected_candidate.points[-1].speed_mps <= 0.15
        clean = engine.plan(_tick(ctx, 11, 10.2))
        assert clean.planner_state == BehaviorState.RECOVERY


def _behavior(target_v: float = 10.0) -> BehaviorDecision:
    return BehaviorDecision(BehaviorState.FOLLOW_REFERENCE, BehaviorState.FOLLOW_REFERENCE,
                            target_v, 5.0, None, None, None, None, "test")


def _raw_candidate(samples: list[tuple[float, float, float, float, float]], *, name: str = "test",
                   start_s: float = 0.0, packed: bool = False) -> RawCandidate:
    points = tuple(TrajectoryPoint(t, start_s + x, y, x, y, yaw, 0.0, speed, 0.0, 0.0)
                   for t, x, y, yaw, speed in samples)
    arrays = None
    if packed:
        ts, xs, ys, yaws, speeds = np.asarray(samples, dtype=float).T
        zeros = np.zeros_like(ts)
        arrays = ts, ys, xs, ys, yaws, zeros, speeds, zeros, zeros
    return RawCandidate(name, "test", 0.0, points[-1].speed_mps, points,
                        tuple(p.speed_mps for p in points), False, {}, arrays)


def _evaluate(raw: RawCandidate, ego: SimEgoState, *, grid=None, predictions=(), vehicle=None, route=None, cfg=None):
    evaluator = CandidateEvaluator(cfg)
    args = dict(ego=ego, route=route or _straight_route(), vehicle=vehicle or VehicleDimensions(),
                occupancy_grid=grid, predictions=predictions, behavior=_behavior())
    single = evaluator.evaluate_candidate(raw, **args)
    batch, = evaluator.evaluate_batch([raw], **args)
    assert batch == single
    return batch


@pytest.fixture
def curved_raster_graze():
    radius = 28.0
    coordinates = tuple((radius * math.sin(s / radius), radius * (1 - math.cos(s / radius)))
                        for s in np.linspace(0.0, 65.0, 131))
    ego = SimEgoState(0.0, 0.1, 0.0, 6.55, 0.0, 0.0, 1.0)
    route = RouteIntent("curve", coordinates, 6.55, 3.2)
    vehicle = VehicleDimensions()
    cfg = PlanningEngineConfig.from_yaml(CONFIG_PATH)
    lattice = replace(cfg.lattice, lateral_offsets_m=(0.0,), lateral_durations_sec=(2.5,), speed_scale_factors=(1.0,))
    raw, = LatticeTrajectoryGenerator(lattice).generate(ego, route, ReferencePath(coordinates), _behavior(6.55), vehicle)
    grid = OccupancyGrid2D(cfg.occupancy)
    grid.grid.fill(STATE_TO_CODE[SpatialEvidenceState.KNOWN_FREE_SIMULATION])
    grid.grid[grid.xy_to_rc(12.4, 1.4)] = STATE_TO_CODE[SpatialEvidenceState.OCCUPIED]
    return raw, ego, route, vehicle, grid, cfg.feasibility


def test_swept_raster_rejects_inter_sample_cell_clip_on_28m_curve(curved_raster_graze) -> None:
    raw, ego, route, vehicle, grid, cfg = curved_raster_graze
    corner_r = math.hypot(vehicle.length_m / 2 + cfg.footprint_safety_buffer_m,
                          vehicle.width_m / 2 + cfg.footprint_safety_buffer_m)
    t, x, y, yaw, _, _ = _interpolate_swept_arrays(raw.points, grid.config.resolution_m, ego_corner_r=corner_r)
    cell = _rect_polygon(12.4, 1.5, 0.4, 0.4, 0.0)
    assert all(polygons_distance_independent(_rect_polygon(px, py, vehicle.length_m, vehicle.width_m, a), cell) > 0
               for px, py, a in zip(x, y, yaw))
    px, py, a = (np.interp(1.530, t, field) for field in (x, y, yaw))
    assert polygons_distance_independent(_rect_polygon(px, py, vehicle.length_m, vehicle.width_m, a), cell) == 0.0

    checked = _evaluate(raw, ego, grid=grid, vehicle=vehicle, route=route, cfg=cfg)
    assert not checked.collision_eval.collision_free
    assert checked.collision_eval.first_collision_t_sec == pytest.approx(1.530, abs=0.025)
    assert "swept_footprint_collision" in checked.rejection_reasons


def test_raster_refinement_honors_deadline_before_another_query(curved_raster_graze, monkeypatch: pytest.MonkeyPatch) -> None:
    raw, ego, route, vehicle, grid, cfg = curved_raster_graze
    elapsed = 0.0
    query = grid.query_swept_poses_bitmask

    def expiring_query(x, y, yaw, length, width):
        nonlocal elapsed
        assert elapsed == 0.0, "started another raster query after the deadline"
        masks = query(x, y, yaw, length, width)
        if length == pytest.approx(vehicle.length_m + 0.04):
            elapsed = 0.050
        return masks

    monkeypatch.setattr(grid, "query_swept_poses_bitmask", expiring_query)
    with pytest.raises(EvaluationDeadlineExceeded):
        CandidateEvaluator(cfg).evaluate_candidate(
            raw, ego=ego, route=route, vehicle=vehicle, occupancy_grid=grid, predictions=[], behavior=_behavior(6.55),
            deadline_budget=(lambda: elapsed, 0.0, 40.0),
        )


@pytest.mark.parametrize("case", ["translation", "ego_yaw", "obstacle_yaw"])
def test_sweep_catches_relative_crossing_and_both_angular_corners(case: str) -> None:
    lengths = (4.5, 0.45, 2.7) if case == "ego_yaw" else (0.6, 0.6, 0.4)
    vehicle = VehicleDimensions(length_m=lengths[0], width_m=lengths[1], wheelbase_m=lengths[2])
    ego = SimEgoState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    yaw = math.pi / 2 if case == "ego_yaw" else 0.0
    raw = _raw_candidate([(0.0, 0.0, 0.0, 0.0, 0.0), (0.2, 0.0, 0.0, yaw, 0.0)], packed=True)
    obs = SimObstacleObservation("actor", "car", 0.0, 0.0, 4.5 if case == "obstacle_yaw" else 0.4, 0.4, 0.0)
    pred = MotionPredictor().predict_object(obs)
    if case == "translation":
        poses = (PredictedPose(0.0, 0.0, -2.0, 0.0, 0.0, 0.0), PredictedPose(0.2, 0.0, 2.0, 0.0, 0.0, 0.0))
    elif case == "obstacle_yaw":
        poses = (PredictedPose(0.0, 1.55, 1.55, 0.0, 0.0, 0.0),
                 PredictedPose(0.2, 1.55, 1.55, math.pi / 2, 0.0, 0.0))
    else:
        poses = (PredictedPose(0.0, 1.5, 1.5, 0.0, 0.0, 0.0), PredictedPose(0.2, 1.5, 1.5, 0.0, 0.0, 0.0))

    def oracle_clearance(fraction: float) -> float:
        p0, p1 = poses
        ego_poly = _rect_polygon(0.0, 0.0, vehicle.length_m, vehicle.width_m, yaw * fraction)
        actor_poly = _rect_polygon(p0.x_m + fraction * (p1.x_m - p0.x_m), p0.y_m + fraction * (p1.y_m - p0.y_m),
                                   obs.length_m, obs.width_m, p0.yaw_rad + fraction * (p1.yaw_rad - p0.yaw_rad))
        return polygons_distance_independent(ego_poly, actor_poly)

    assert oracle_clearance(0.0) > 0.0 and oracle_clearance(1.0) > 0.0
    assert oracle_clearance(0.5) == 0.0
    result = _evaluate(raw, ego, vehicle=vehicle, predictions=[replace(pred, poses=poses)],
                       cfg=FeasibilityConfig(footprint_safety_buffer_m=0.0))
    assert not result.collision_eval.collision_free
    assert 0.0 < result.collision_eval.first_collision_t_sec < 0.2
    assert result.collision_eval.swept_samples_checked >= 6


@pytest.mark.parametrize("actor_speed,radius_growth,expected_samples", [
    (0.0, 0.02, 2), (1.0, 0.0, 2), (1.01, 0.0, 6), (0.0, 0.21, 6),
])
def test_sweep_time_cap_applies_only_above_one_mps_corner_speed(
    actor_speed: float, radius_growth: float, expected_samples: int,
) -> None:
    ego = SimEgoState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    raw = _raw_candidate([(0, 0, 0, 0, 0), (0.2, 0, 0, 0, 0)], packed=True)
    pred = MotionPredictor().predict_object(SimObstacleObservation("actor", "car", 0.0, 8.0, 2.0, 1.0, 0.0))
    poses = (PredictedPose(0.0, 0.0, 8.0, 0.0, 0.0, 0.0),
             PredictedPose(0.2, 0.2 * actor_speed, 8.0, 0.0, radius_growth, 0.0))
    result = _evaluate(raw, ego, predictions=[replace(pred, poses=poses)])
    assert result.is_feasible and result.collision_eval.swept_samples_checked == expected_samples


def test_static_raster_wall_is_checked_between_knots_with_unrelated_prediction() -> None:
    ctx = _sim_context(ego_v=10.0)
    evidence = ctx.occupancy_evidence
    cells = evidence.state_grid.copy()
    geometry = OccupancyGrid2D(OccupancyConfig())
    r, _ = geometry.xy_to_rc(7.6, 0.0)
    cells[r:r + 2, :] = STATE_TO_CODE[SpatialEvidenceState.OCCUPIED]
    ctx.occupancy_evidence = replace(evidence, state_grid=cells)
    _, artifacts = _untimed_engine().plan_with_artifacts(ctx)
    assert artifacts.occupancy_grid.static_occupied_mask[r, :].all()
    pred = MotionPredictor().predict_object(SimObstacleObservation("distant", "car", 28.0, 8.0, 2.0, 1.0, 0.0))
    raw = _raw_candidate([(0, 0, 0, 0, 10), (1.5, 15, 0, 0, 10)], packed=True)
    result = _evaluate(raw, ctx.ego_state, grid=artifacts.occupancy_grid, predictions=[pred])
    assert not result.collision_eval.collision_free and 0.25 < result.collision_eval.first_collision_t_sec < 1.5


@pytest.mark.parametrize("location", ["interior", "rotated_corner"])
def test_single_raster_cell_touched_by_footprint_is_detected(location: str) -> None:
    grid = OccupancyGrid2D()
    yaw = 0.0 if location == "interior" else math.pi / 5
    # At the rotated front/left corner the cell has only partial footprint coverage.
    xy = (0.83, -0.21) if location == "interior" else (1.27, 2.08)
    row, col = grid.xy_to_rc(*xy)
    grid.grid[row, col] = STATE_TO_CODE[SpatialEvidenceState.OCCUPIED]
    mask, = grid.query_swept_poses_bitmask(np.array([0.0]), np.array([0.0]), np.array([yaw]), 4.5, 1.85)
    assert mask & (1 << STATE_TO_CODE[SpatialEvidenceState.OCCUPIED])


def test_range_boundary_and_in_range_outside_raster_cells_are_both_checked() -> None:
    grid = OccupancyGrid2D()
    grid.mark_beyond_range(10.0)
    outside_code = STATE_TO_CODE[SpatialEvidenceState.OUTSIDE_VALID_RANGE]
    grid.grid[grid.xy_to_rc(1.27, 2.08)] = outside_code
    masks = grid.query_swept_poses_bitmask(np.array([0.0, 7.74, 7.76]), np.zeros(3),
                                           np.array([math.pi / 5, 0.0, 0.0]), 4.5, 1.85)
    assert ((masks & (1 << outside_code)) != 0).tolist() == [True, False, True]


def test_moving_raster_is_checked_at_t0_and_releases_after_quarter_second() -> None:
    builder = OccupancyBuilder(OccupancyConfig(enable_occlusion_shadows=False))
    obstacles = [SimObstacleObservation("moving", "car", 6.0, 0.0, 0.5, 0.5, 0.0,
                                        1.0, 0.0, VelocityProvenance.ESTIMATED_METRIC_TRACK)]
    free = [[[-5, -5], [50, -5], [50, 5], [-5, 5]]]
    grid, _ = builder.build(known_free_polygons_xy=free, obstacles=obstacles, ego_pose=(6.0, 0.0, 0.0))
    at_actor = SimEgoState(6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    start_occupied = _raw_candidate([(0, 6, 0, 0, 0), (0.2, 6, 0, 0, 0)])
    assert not _evaluate(start_occupied, at_actor, grid=grid).collision_eval.collision_free
    at_origin = replace(at_actor, x_m=0.0, speed_mps=5.0)
    grid, _ = builder.build(known_free_polygons_xy=free, obstacles=obstacles)
    later_occupied = _raw_candidate([(0, 0, 0, 0, 5), (1.4, 7, 0, 0, 5)], packed=True)
    assert _evaluate(later_occupied, at_origin, grid=grid).collision_eval.collision_free


@pytest.fixture
def semantic_road_grid() -> OccupancyGrid2D:
    grid, _ = OccupancyBuilder().build(observed_semantic_road_polygons_xy=[[[-5, -5], [50, -5], [50, 5], [-5, 5]]],
                                      reliable_range_x_m=50.0)
    return grid


@pytest.mark.parametrize("allow,ego_speed,profile,expected", [
    (True, 10.0, (10.0, 10.0), False),  # Cruise above cap.
    (True, 4.0, (4.0, 6.0), False),     # Accelerate past cap.
    (True, 8.0, (8.0, 6.5, 5.0), True),
    (True, 8.0, (8.0, 6.0), False),     # Finish above cap.
    (True, 8.0, (8.0, 8.5, 5.0), False),
    (True, 8.0, (8.0, 4.5, 6.0, 5.0), False),  # Re-enter overspeed after recovery.
    (True, 8.0, (7.0, 5.0), False),            # Start below actual ego speed.
    (True, 5.0, (5.0, 5.0), True),
    (False, 0.9, (0.9, 0.9), False),
    (False, 0.8, (0.8, 0.8), True),
    (False, 1.2, (1.2, 0.8), True),
])
def test_semantic_only_speed_cap_over_swept_footprint(
    allow: bool, ego_speed: float, profile: tuple[float, ...], expected: bool, semantic_road_grid: OccupancyGrid2D,
) -> None:
    ego = SimEgoState(0.0, 0.0, 0.0, ego_speed, 0.0, 0.0, 1.0)
    ts = np.linspace(0, 4, len(profile))
    speeds = np.asarray(profile)
    xs = np.r_[0, np.cumsum(0.5 * (speeds[:-1] + speeds[1:]) * np.diff(ts))]
    raw = _raw_candidate([(t, x, 0.0, 0.0, v) for t, x, v in zip(ts, xs, speeds)], packed=True)
    checked = _evaluate(raw, ego, grid=semantic_road_grid, cfg=FeasibilityConfig(allow_observed_semantic_road_cautious=allow))
    assert checked.is_feasible is expected
    assert ("semantic_road_speed_limit_exceeded" in checked.rejection_reasons) is (not expected)


def test_fallback_stop_can_brake_from_overspeed_on_semantic_road(semantic_road_grid: OccupancyGrid2D) -> None:
    ego = SimEgoState(0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 1.0)
    route = _straight_route()
    result = FallbackManager().resolve_fallback(
        frame_id=1, timestamp_sec=1.0, reason="test", ego=ego, route=route,
        ref_path=ReferencePath(route.reference_path_xy), vehicle=VehicleDimensions(),
        occupancy_grid=semantic_road_grid, predictions=[], behavior=_behavior(5.0),
        generator=LatticeTrajectoryGenerator(), evaluator=CandidateEvaluator(),
    )
    selected = result.selected_candidate
    assert selected is not None and selected.candidate_id == "fallback_stop_in_lane"
    assert selected.points[0].speed_mps == 8.0 and selected.points[-1].speed_mps == 0.0
    assert np.all(np.diff(selected.speed_profile_mps) <= 1e-8)


def test_outside_valid_range_is_hard_and_engine_adapts_target_to_short_sight() -> None:
    ego = _sim_context(ego_v=5.0).ego_state
    raw = _raw_candidate([(0, 0, 0, 0, 5), (4, 20, 0, 0, 5)], packed=True)
    for distance, expected in [(16.0, True), (22.0, True), (26.0, False), (52.0, False)]:
        ctx = _sim_context(ego_v=5.0, reliable_range_m=distance, route=_straight_route(speed_mps=5.0))
        engine = _untimed_engine()
        result, artifacts = engine.plan_with_artifacts(ctx)
        collision = _evaluate(raw, ego, grid=artifacts.occupancy_grid).collision_eval
        assert collision.outside_valid_range_violation is expected
        assert result.selected_candidate is not None
        assert result.selected_candidate.points[-1].x_m < distance - 2.0
        assert artifacts.behavior_decision.target_speed_mps <= (distance - 2.25) / 4.0
        assert result.selected_candidate.points[-1].x_m > 8.0


def test_polygon_only_occlusion_reaches_the_engine() -> None:
    ctx = _sim_context()
    ctx.occupancy_evidence = replace(ctx.occupancy_evidence, state_grid=None,
                                     occluded_regions_xy=[[[9, -4], [14, -4], [14, 4], [9, 4]]])
    _, artifacts = _untimed_engine().plan_with_artifacts(ctx)
    assert artifacts.occupancy_grid.query_state_at(10.0, 0.0) == SpatialEvidenceState.OCCLUDED


@pytest.mark.parametrize("ego_x", [0.0, 20.0])
def test_loaded_raster_preserves_explicit_unknowns_and_hard_cells(ego_x: float) -> None:
    ctx = _sim_context(ego_x=ego_x, ego_v=3.0, reliable_range_m=24.0)
    evidence = ctx.occupancy_evidence
    geometry = OccupancyGrid2D()
    raster = evidence.state_grid.copy()
    raster[geometry.xy_to_rc(11.0, 3.0)] = STATE_TO_CODE[SpatialEvidenceState.OCCUPIED]
    raster[geometry.xy_to_rc(11.0, -3.0)] = STATE_TO_CODE[SpatialEvidenceState.OUTSIDE_VALID_RANGE]
    ctx.occupancy_evidence = replace(evidence, state_grid=raster, unknown_regions_xy=[
        [[ego_x + 8, -4], [ego_x + 12, -4], [ego_x + 12, 4], [ego_x + 8, 4]],
    ])
    result, artifacts = _untimed_engine().plan_with_artifacts(ctx)
    grid = artifacts.occupancy_grid
    assert grid.query_state_at(10.0, 0.0) == SpatialEvidenceState.UNKNOWN
    assert grid.query_state_at(11.0, 3.0) == SpatialEvidenceState.OCCUPIED
    assert grid.query_state_at(11.0, -3.0) == SpatialEvidenceState.OUTSIDE_VALID_RANGE
    assert result.selected_candidate is not None
    assert max(p.x_m for p in result.selected_candidate.points) < ego_x + 8.0
    assert result.selected_candidate.points[-1].speed_mps <= 0.15


def test_sweep_can_leave_initially_covered_unknown_cells_but_cannot_enter_new_ones() -> None:
    route = _straight_route(speed_mps=8.0)
    ego = _sim_context(ego_v=8.0).ego_state
    raw = _raw_candidate([(0, 0, 0, 0, 8), (1.0, 8.0, 0, 0, 8)], packed=True)
    known_free = [[[0, -5], [50, -5], [50, 5], [0, 5]]]
    builder = OccupancyBuilder()
    grid, _ = builder.build(known_free_polygons_xy=known_free)
    assert grid.query_state_at(-1.0, 0.0) == SpatialEvidenceState.UNKNOWN
    assert _evaluate(raw, ego, route=route, grid=grid).is_feasible
    grid.fill_polygon([[4, -2], [5, -2], [5, 2], [4, 2]], SpatialEvidenceState.UNKNOWN)
    assert _evaluate(raw, ego, route=route, grid=grid).collision_eval.unknown_space_violation


def test_regressed_timestamps_and_frame_ids_leave_last_good_watermarks() -> None:
    engine = _untimed_engine()
    ctx = _sim_context(ego_v=1.0, route=_straight_route(speed_mps=4.0))
    assert engine.plan(_tick(ctx, 10, 10.0)).selected_candidate is not None
    for frame, ts, reason in [(5, 5.0, "non_monotonic_timestamp_regression"), (6, 6.0, "non_monotonic_timestamp_regression"),
                              (6, 6.0, "non_monotonic_timestamp_regression"), (6, 11.0, "non_monotonic_frame_id_regression")]:
        result = engine.plan(_tick(ctx, frame, ts))
        assert result.planner_state == BehaviorState.NO_VALID_PLAN and result.selected_candidate is None
        assert reason in result.eligibility_reasons
        assert (engine._last_accepted_timestamp, engine._last_accepted_frame_id) == (10.0, 10)
    for frame in (11, 11, 11, 12):
        result, artifacts = engine.plan_with_artifacts(_tick(ctx, frame, float(frame)))
        assert result.planner_state == BehaviorState.RECOVERY
        assert artifacts.behavior_decision.recovery_clean_streak == (1 if frame == 11 else 2)
    assert engine.plan(_tick(ctx, 13, 13.0)).planner_state == BehaviorState.FOLLOW_REFERENCE


@pytest.mark.parametrize("failure", ["collision", "non_metric", "exception"])
def test_actual_engine_failure_state_is_used_for_next_ticks_recovery(failure: str) -> None:
    engine = _untimed_engine()
    clear = _sim_context(ego_v=3.0, route=_straight_route(speed_mps=4.0))
    assert engine.plan(_tick(clear, 10, 10.0)).selected_candidate is not None
    bad = _tick(clear, 11, 10.2)
    if failure == "collision":
        bad.obstacles = [SimObstacleObservation("wall", "barrier", 3.5, 0.0, 4.0, 5.0, 0.0)]
    elif failure == "non_metric":
        bad.spatial_mode = SpatialMode.NON_METRIC
    else:
        engine._inject_exception = RuntimeError("test")
    assert engine.plan(bad).selected_candidate is None
    assert (engine._last_accepted_timestamp, engine._last_accepted_frame_id) == (10.0, 10)
    assert engine.plan(_tick(clear, 12, 10.4)).planner_state == BehaviorState.RECOVERY


def test_tracker_resets_on_mode_and_bev_source_switch() -> None:
    engine = _untimed_engine()
    obs = SimObstacleObservation("track", "car", 30.0, 7.0, 2.0, 1.0, 0.0)
    for frame_id, ts, x, mode, stream, expected_v in [
        (10, 1.0, 30.0, OperatingMode.SIM_ORACLE, "a", None),
        (11, 1.2, 31.0, OperatingMode.SIM_ORACLE, "a", 5.0),
        (12, 1.4, 32.0, OperatingMode.SIM_PERCEPTION, "a", None),
        (13, 1.6, 33.0, OperatingMode.SIM_PERCEPTION, "a", 5.0),
        (14, 1.8, 34.0, OperatingMode.SIM_PERCEPTION, "b", None),
    ]:
        tick = replace(_tick(_sim_context(ego_v=0.0, operating_mode=mode), frame_id, ts), source_bev_stream_id=stream,
                       obstacles=[replace(obs, x_m=x)])
        _, artifacts = engine.plan_with_artifacts(tick)
        pred, = artifacts.predictions
        assert pred.vx_used_mps == (None if expected_v is None else pytest.approx(expected_v))


def test_bev_stationary_object_tracks_in_world_frame_while_ego_moves_and_turns() -> None:
    engine = _untimed_engine()
    session = SyntheticBEVSimulatorSession("r", "s", "sim-test-bev")
    adapter = Phase03SceneAdapter()
    road = _straight_route()
    actor = SimObstacleObservation("stationary", "car", 12.0, 2.0, 4.5, 1.8, math.pi / 2)
    for frame_id, ts, ex, yaw in [(1, 1.0, 0.0, 0.0), (2, 1.2, 2.0, 0.4)]:
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = actor.x_m - ex, actor.y_m
        local_x, local_y, local_yaw = dx * c + dy * s, -dx * s + dy * c, actor.yaw_rad - yaw
        sim_input = session.emit_synthetic_scene(
            frame_id=frame_id, timestamp_sec=ts, road_polygon_xy=SYNTHETIC_ROAD_XY,
            obstacles_ego_local=[replace(actor, x_m=local_x, y_m=local_y, yaw_rad=local_yaw)],
        )
        assert sim_input.obstacles_ego_local[0].yaw_rad == pytest.approx(local_yaw, rel=0, abs=1e-9)
        ego = SimEgoState(ex, 0.0, yaw, 8.0, 0.0, 0.0, ts)
        context = adapter.adapt_simulated_bev_scene(sim_input, ego_state=ego, route_intent=road)
        obs, = context.obstacles
        assert (obs.x_m, obs.y_m, obs.yaw_rad) == pytest.approx((12.0, 2.0, math.pi / 2), rel=0, abs=1e-9)
        assert context.provenance["polygons_in_ego_frame"] is True
        _, artifacts = engine.plan_with_artifacts(context)
        grid = artifacts.occupancy_grid
        assert grid.query_state_at(local_x, local_y) == SpatialEvidenceState.OCCUPIED
        for end in (-actor.length_m / 2, actor.length_m / 2):
            tip = (local_x + end * math.cos(local_yaw), local_y + end * math.sin(local_yaw))
            assert grid.query_state_at(*tip) == SpatialEvidenceState.OCCUPIED
            assert grid.static_occupied_mask[grid.xy_to_rc(*tip)]
            assert grid.query_state_at(local_x + end, local_y) != SpatialEvidenceState.OCCUPIED
    prediction, = artifacts.predictions
    assert prediction.poses[0].yaw_rad == pytest.approx(math.pi / 2, rel=0, abs=1e-9)
    assert (prediction.vx_used_mps, prediction.vy_used_mps) == pytest.approx((0.0, 0.0), abs=1e-8)
    probe = _raw_candidate([(0, 2, 0, 0.4, 8), (1.5, 14, 0, 0.4, 8)], packed=True)
    checked = _evaluate(probe, ego, grid=artifacts.occupancy_grid, predictions=[prediction])
    assert "stationary" in checked.collision_eval.colliding_object_ids


def test_synthetic_bev_crosswise_initial_overlap_blocks_frenet_plan() -> None:
    config = PlanningEngineConfig.from_yaml(CONFIG_PATH)
    assert config.planner_mode == "frenet_lattice" and config.fallback.enforce_wallclock_deadline
    ego = SimEgoState(0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 1.0)
    actor = SimObstacleObservation("crosswise", "car", -3.0, 3.0, 4.5, 1.8, math.pi / 2)
    session = SyntheticBEVSimulatorSession("r", "crosswise", "sim-test-bev")
    sim_input = session.emit_synthetic_scene(
        frame_id=1, timestamp_sec=1.0, road_polygon_xy=SYNTHETIC_ROAD_XY, obstacles_ego_local=[actor],
    )
    context = Phase03SceneAdapter().adapt_simulated_bev_scene(sim_input, ego_state=ego, route_intent=_straight_route(speed_mps=5.0))
    vehicle = context.vehicle_dimensions
    ego_box = _rect_polygon(ego.x_m, ego.y_m, vehicle.length_m, vehicle.width_m, ego.yaw_rad)
    actor_extent = (actor.x_m, actor.y_m, actor.length_m, actor.width_m)
    assert polygons_distance_independent(ego_box, _rect_polygon(*actor_extent, 0.0)) > 0.0
    assert polygons_distance_independent(ego_box, _rect_polygon(*actor_extent, actor.yaw_rad)) == 0.0

    # Keep the frozen deadline enabled without letting host scheduling mask a collision regression.
    result, artifacts = PlanningEngine(config, clock_fn=lambda: 0.0).plan_with_artifacts(context)
    assert result.planner_state == BehaviorState.NO_VALID_PLAN
    assert result.selected_candidate is None
    assert artifacts.evaluated_candidates
    for candidate in artifacts.evaluated_candidates:
        assert not candidate.collision_eval.collision_free
        assert candidate.collision_eval.first_collision_t_sec == 0.0


@pytest.mark.parametrize("case,reason", [
    ("sideways", "cartesian_motion_inconsistent"), ("initial_position", "initial_position_mismatch"),
    ("standstill_yaw", "initial_heading_mismatch"), ("moving_yaw", "initial_heading_mismatch"),
    ("too_fast", "speed_limit_exceeded"), ("overspeed_increases", "speed_limit_exceeded"),
    ("overspeed_reaccelerates", "speed_limit_exceeded"), ("clamped_endpoint", "route_endpoint_inconsistent"),
])
def test_hard_kinematic_consistency_and_speed_rules(case: str, reason: str) -> None:
    route = _straight_route(speed_mps=25.0)
    samples = {
        "sideways": [(0, 0, 0, 0, 0), (0.2, 0, 1.2, 0, 0)],
        "initial_position": [(0, 0.4, 0, 0, 0), (0.2, 0.4, 0, 0, 0)],
        "standstill_yaw": [(0, 0, 0, 0.4, 0), (0.2, 0, 0, 0.4, 0)],
        "moving_yaw": [(0, 0, 0, 0.5, 5), (0.2, 1, 0, 0.5, 5)],
        "too_fast": [(0, 0, 0, 0, 16), (0.2, 3.22, 0, 0, 16.2)],
        "overspeed_increases": [(0, 0, 0, 0, 17), (0.2, 3.42, 0, 0, 17.2)],
        "overspeed_reaccelerates": [(0, 0, 0, 0, 17), (0.2, 3.28, 0, 0, 15.8), (0.4, 6.48, 0, 0, 16.2)],
        "clamped_endpoint": [(0, 99, 0, 0, 6), (0.2, 100, 0, 0, 6), (0.4, 100, 0, 0, 6)],
    }[case]
    x = 99.0 if case == "clamped_endpoint" else 0.0
    ego = SimEgoState(x, 0.0, 0.0, samples[0][-1], 0.0, 0.0, 1.0)
    result = _evaluate(_raw_candidate(samples), ego, route=route)
    assert not result.is_feasible and reason in result.rejection_reasons


def test_overspeed_can_only_recover_monotonically_from_ego_speed() -> None:
    ego = SimEgoState(0.0, 0.0, 0.0, 17.0, -2.0, 0.0, 1.0)
    raw = _raw_candidate([(0, 0, 0, 0, 17), (0.5, 8.25, 0, 0, 16), (1, 16.15, 0, 0, 15.6)])
    assert _evaluate(raw, ego).is_feasible


def test_lattice_cannot_publish_clamped_endpoint_at_speed() -> None:
    result, artifacts = _untimed_engine().plan_with_artifacts(_sim_context(ego_x=99.0, ego_v=6.0))
    assert result.selected_candidate is None
    assert any("route_endpoint_inconsistent" in c.rejection_reasons for c in artifacts.evaluated_candidates)


def test_hard_red_stop_line_rejects_crossing_and_allows_already_past() -> None:
    route = replace(_straight_route(), synthetic_traffic_control="red", stop_line_s_m=5.0)
    ego = SimEgoState(0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 1.0)
    raw = _raw_candidate([(0, 0, 0, 0, 4), (1, 4, 0, 0, 4)], packed=True)
    rejected = _evaluate(raw, ego, route=route)
    assert "red_stop_line_violation" in rejected.rejection_reasons
    past = _raw_candidate([(0, 5, 0, 0, 4), (1, 9, 0, 0, 4)], packed=True)
    assert _evaluate(past, replace(ego, x_m=5.0), route=route).is_feasible


def test_fallback_requires_occupancy_for_motion_and_verified_terminal_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = _sim_context(ego_v=8.0)
    manager = FallbackManager()
    generator = LatticeTrajectoryGenerator()
    ref = ReferencePath(ctx.route_intent.reference_path_xy)
    args = dict(frame_id=1, timestamp_sec=1.0, reason="test", ego=ctx.ego_state, route=ctx.route_intent, ref_path=ref,
                vehicle=ctx.vehicle_dimensions, predictions=[], behavior=_behavior(), generator=generator, evaluator=CandidateEvaluator())
    no_raster = manager.resolve_fallback(**args, occupancy_grid=None)
    assert no_raster.selected_candidate is None and no_raster.terminate_scenario_recommended
    _, artifacts = _untimed_engine().plan_with_artifacts(ctx)
    good = manager.resolve_fallback(**args, occupancy_grid=artifacts.occupancy_grid)
    assert good.selected_candidate is not None and good.selected_candidate.points[-1].speed_mps == 0.0
    nonstopping = _raw_candidate([(0, 0, 0, 0, 8), (1, 8, 0, 0, 8)])
    monkeypatch.setattr(generator, "generate_fallback_stop", lambda *a, **kw: replace(nonstopping, is_fallback=True))
    bad = manager.resolve_fallback(**args, occupancy_grid=artifacts.occupancy_grid)
    assert bad.evaluated_fallback_candidate.is_feasible
    assert bad.selected_candidate is None and bad.terminate_scenario_recommended


def test_fallback_requires_clearance_from_static_raster_cells() -> None:
    context = _sim_context(ego_v=0.0)
    builder = OccupancyBuilder(OccupancyConfig(y_min_m=-13.83, y_max_m=14.17))
    grid, _ = builder.build(known_free_polygons_xy=[[[-5, -5], [50, -5], [50, 5], [-5, 5]]])
    grid.grid[grid.xy_to_rc(0.0, 1.17)] = STATE_TO_CODE[SpatialEvidenceState.OCCUPIED]
    result = FallbackManager().resolve_fallback(
        frame_id=1, timestamp_sec=1.0, reason="test", ego=context.ego_state, route=context.route_intent,
        ref_path=ReferencePath(context.route_intent.reference_path_xy), vehicle=context.vehicle_dimensions,
        occupancy_grid=grid, predictions=[], behavior=_behavior(), generator=LatticeTrajectoryGenerator(),
        evaluator=CandidateEvaluator(),
    )
    assert result.evaluated_fallback_candidate.collision_eval.collision_free
    assert result.selected_candidate is None and result.terminate_scenario_recommended
    assert "insufficient_fallback_clearance" in result.fallback_reason


@pytest.mark.parametrize("stage", ["occupancy", "ranking", "publication", "fallback"])
def test_deadline_overrun_fails_closed_at_every_publication_path(stage: str, monkeypatch: pytest.MonkeyPatch) -> None:
    elapsed = 0.0
    engine = PlanningEngine(PlanningEngineConfig.from_yaml(CONFIG_PATH), clock_fn=lambda: elapsed)
    first = engine.plan(_sim_context(ego_v=2.0))
    assert first.selected_candidate is not None

    def advances_clock(fn):
        def delayed(*args, **kwargs):
            nonlocal elapsed
            result = fn(*args, **kwargs)
            elapsed = 0.041
            return result
        return delayed

    if stage == "occupancy":
        monkeypatch.setattr(engine, "_build_occupancy", advances_clock(engine._build_occupancy))
        monkeypatch.setattr(engine.predictor, "predict_all", lambda *a, **kw: pytest.fail("prediction started over deadline"))
    elif stage == "ranking":
        monkeypatch.setattr(engine.evaluator, "rank_feasible", advances_clock(engine.evaluator.rank_feasible))
    elif stage == "publication":
        monkeypatch.setattr(engine, "_summarize", advances_clock(engine._summarize))
    else:
        monkeypatch.setattr(engine.evaluator, "rank_feasible", lambda candidates: [])
        monkeypatch.setattr(engine.fallback_mgr, "resolve_fallback", advances_clock(engine.fallback_mgr.resolve_fallback))
    result = engine.plan(_tick(_sim_context(ego_v=2.0), 2, 1.2))
    assert result.planning_latency_ms == pytest.approx(41.0)
    assert result.planner_state == BehaviorState.NO_VALID_PLAN and result.selected_candidate is None
    assert result.fallback_active and result.fallback_reason == "deadline_overrun_fail_closed"


def test_deadline_reserve_can_publish_a_validated_stop_before_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    elapsed = 0.0
    engine = PlanningEngine(PlanningEngineConfig.from_yaml(CONFIG_PATH), clock_fn=lambda: elapsed)
    generate = engine.lattice_gen.generate

    def slow_generation(*args, **kwargs):
        nonlocal elapsed
        candidates = generate(*args, **kwargs)
        elapsed = 0.036
        return candidates

    monkeypatch.setattr(engine.lattice_gen, "generate", slow_generation)
    result = engine.plan(_sim_context(ego_v=5.0))
    assert result.planner_state == BehaviorState.STOP_CANDIDATE and result.fallback_active
    assert result.fallback_reason == "deadline_budget_reserved_for_fallback"
    assert result.selected_candidate.points[-1].speed_mps == 0.0


@pytest.mark.parametrize("real_flag_only", [False, True])
def test_replay_exception_remains_passive_and_stamped(real_flag_only: bool) -> None:
    mode = OperatingMode.SIM_ORACLE if real_flag_only else OperatingMode.OFFLINE_REAL_REPLAY
    context = _sim_context(operating_mode=mode)
    if real_flag_only:
        context.provenance["is_real_world_footage"] = True
    engine = _untimed_engine()
    engine._inject_exception = RuntimeError("before containment")
    result = engine.plan(context)
    assert result.operating_mode == OperatingMode.OFFLINE_REAL_REPLAY
    assert result.planner_state == BehaviorState.NO_METRIC_PLANNING and result.selected_candidate is None
    assert result.research_provenance == REAL_REPLAY_PROVENANCE_STAMP


def test_ttc_keeps_incomplete_corridor_status_with_unrelated_and_known_threats() -> None:
    ego = _sim_context(ego_v=8.0).ego_state
    unknown = SimObstacleObservation("lead", "car", 12.0, 0.0, 4.5, 1.8, 0.0)
    distant = replace(unknown, object_id="side", y_m=8.0, vx_mps=0.0, vy_mps=0.0,
                      velocity_provenance=VelocityProvenance.ESTIMATED_METRIC_TRACK)
    predictor = MotionPredictor()
    ttc = compute_metric_ttc(ego, VehicleDimensions(), predictor.predict_all([unknown, distant]))
    assert ttc == (None, "unavailable_missing_corridor_metric_motion")
    closing = replace(distant, y_m=0.0, x_m=15.0)
    value, status = compute_metric_ttc(ego, VehicleDimensions(), predictor.predict_all([unknown, closing]))
    assert value is not None and "incomplete" in status


@pytest.mark.parametrize("ego_yaw", [0.0, 0.4])
def test_ttc_checks_rotated_nominal_box_and_uncertainty_reaching_into_corridor(ego_yaw: float) -> None:
    c, s = math.cos(ego_yaw), math.sin(ego_yaw)
    ego = replace(_sim_context(ego_v=8.0).ego_state, yaw_rad=ego_yaw)
    unknown = SimObstacleObservation("uncertain", "car", 12*c - 3.6*s, 12*s + 3.6*c, 4.5, 1.8,
                                     ego_yaw + math.pi/2, bound_x_m=0.8)
    distant = replace(unknown, object_id="distant", x_m=20*c - 10*s, y_m=20*s + 10*c, vx_mps=0.0, vy_mps=0.0,
                      velocity_provenance=VelocityProvenance.ESTIMATED_METRIC_TRACK)
    assert compute_metric_ttc(ego, VehicleDimensions(), MotionPredictor().predict_all([unknown, distant])) == (
        None, "unavailable_missing_corridor_metric_motion",
    )


def test_ttc_checks_rotated_longitudinal_reach() -> None:
    ego = _sim_context(ego_v=0.0).ego_state
    unknown = SimObstacleObservation("crosswise", "car", -2.0, 0.0, 4.5, 1.8, math.pi / 2)
    known = SimObstacleObservation("distant", "car", 28.0, 8.0, 4.5, 1.8, 0.0, 0.0, 0.0,
                                    VelocityProvenance.ESTIMATED_METRIC_TRACK)
    pred = MotionPredictor().predict_all([unknown, known])
    assert compute_metric_ttc(ego, VehicleDimensions(), pred) == (None, "no_closing_threat")


@pytest.mark.parametrize("interior_forecast_knot", [True, False])
def test_sweep_catches_contact_at_forecast_knot_and_between_knots(interior_forecast_knot: bool) -> None:
    cfg = PlanningEngineConfig.from_yaml(CONFIG_PATH).feasibility
    ego = SimEgoState(0, 0, 0, 0, 0, 0, 1)
    vehicle = VehicleDimensions()
    raw = _raw_candidate([(0, 0, 0, 0, 0), (0.2, 0, 0, 0, 0)], packed=True)
    obs = SimObstacleObservation("crossing", "car", 0, 0, 0.4, 0.4, 0)
    pred = MotionPredictor().predict_object(obs)
    if interior_forecast_knot:
        # Former 0.08/0.12 s samples had +0.019 m clearance. The boxes overlap at 0.10 s.
        poses = tuple(PredictedPose(t, 0.0, y, 0.0, 0.0, 0.0) for t, y in ((0, 2.224), (0.1, 1.124), (0.2, 2.224)))
        at_crossing = (0.0, 1.124)
    else:
        # A diagonal pass clips one corner between samples on a single linear forecast segment.
        corner_x = 0.5 * (vehicle.length_m + obs.length_m) + cfg.footprint_safety_buffer_m
        corner_y = 0.5 * (vehicle.width_m + obs.width_m) + cfg.footprint_safety_buffer_m
        at_crossing = (corner_x - 0.003, corner_y - 0.003)
        x, y = at_crossing
        poses = (PredictedPose(0, x + 0.2, y - 0.2, 0, 0, 0), PredictedPose(0.2, x - 0.2, y + 0.2, 0, 0, 0))
    padded_vehicle = _rect_polygon(0, 0, vehicle.length_m + 2 * cfg.footprint_safety_buffer_m,
                                   vehicle.width_m + 2 * cfg.footprint_safety_buffer_m, 0)
    assert polygons_distance_independent(padded_vehicle, _rect_polygon(*at_crossing, 0.4, 0.4, 0)) == 0.0
    checked = _evaluate(raw, ego, vehicle=vehicle, predictions=[replace(pred, poses=poses)], cfg=cfg)
    assert not checked.collision_eval.collision_free
    assert checked.collision_eval.first_collision_t_sec == pytest.approx(0.10, abs=0.005 + 1e-9)


def test_capped_forecast_cannot_certify_collision_free_motion_past_its_horizon() -> None:
    cfg = PlanningEngineConfig.from_yaml(CONFIG_PATH)
    ego = _sim_context(ego_v=8.0).ego_state
    vehicle = VehicleDimensions()
    lead = SimObstacleObservation("lead", "car", 13.0, 0.0, 4.5, 1.8, 0.0, 8.0, 0.0,
                                  VelocityProvenance.SIMULATOR_GROUND_TRUTH)
    pred = MotionPredictor(cfg.prediction).predict_object(lead)
    assert pred.assumptions["certified_horizon_sec"] == pytest.approx(1.8)
    assert pred.poses[-1].radius_x_m == 4.0
    raw = _raw_candidate([(0, 0, 0, 0, 8), (4, 32, 0, 0, 8)], packed=True)
    # At t=3 the lead's 2 m/s² braking shifts its center back 9 m to x=28 m.
    assert polygons_distance_independent(_rect_polygon(24, 0, 4.5, 1.85, 0), _rect_polygon(28, 0, 4.5, 1.8, 0)) == 0.0
    evaluated = _evaluate(raw, ego, vehicle=vehicle, predictions=[pred], cfg=cfg.feasibility)
    assert not evaluated.is_feasible and not evaluated.collision_eval.collision_free
    assert evaluated.collision_eval.first_collision_t_sec <= 3.0


def test_uncapped_one_second_forecast_cannot_freeze_before_decelerating_lead_crossing() -> None:
    cfg = PlanningEngineConfig.from_yaml(CONFIG_PATH)
    ego = _sim_context(ego_v=8.0).ego_state
    vehicle = VehicleDimensions()
    lead = SimObstacleObservation("crossing_lead", "car", 24.0, 15.0, 4.5, 1.8, -math.pi / 2, 0.0, -8.0,
                                  VelocityProvenance.SIMULATOR_GROUND_TRUTH)
    pred = MotionPredictor(replace(cfg.prediction, horizon_sec=1.0)).predict_object(lead)
    assert pred.poses[-1].t_sec == 1.0 and not pred.assumptions["horizon_envelope_capped"]
    raw = _raw_candidate([(0, 0, 0, 0, 8), (4, 32, 0, 0, 8)], packed=True)
    # Braking at 2 m/s² leaves the lead 9 m behind its nominal extrapolated position at 3 s.
    assert polygons_distance_independent(_rect_polygon(24, 0, vehicle.length_m, vehicle.width_m, 0),
                                         _rect_polygon(24, 15 - 8 * 3 + 0.5 * 2 * 3**2, 4.5, 1.8, -math.pi / 2)) == 0.0
    ox, oy, _, half_l, half_w = _forecast_boxes(np.array([3.0]), pred, _prediction_pose_arrays(pred))
    assert (ox[0], oy[0], half_l[0], half_w[0]) == pytest.approx((24.0, -9.0, 2.25 + 0.15 + 9.0, 0.9 + 0.15 + 1.8))
    evaluated = _evaluate(raw, ego, vehicle=vehicle, predictions=[pred], cfg=cfg.feasibility)
    assert not evaluated.collision_eval.collision_free
    assert 1.0 < evaluated.collision_eval.first_collision_t_sec <= 3.0


def test_cartesian_speed_cap_rejects_outer_arc_and_generated_selection_stays_within_limit() -> None:
    radius = 100.0
    coordinates = tuple((radius * math.sin(s / radius), radius * (1 - math.cos(s / radius))) for s in range(121))
    route = RouteIntent("curve", coordinates, 16.0, 3.2)
    ego = SimEgoState(0, -1.4, 0, 16, 0, 0, 1)
    ts = np.linspace(0, 4, 21)
    points = tuple(TrajectoryPoint(t, 16*t, -1.4, (radius + 1.4) * math.sin(16*t/radius),
                                   radius - (radius + 1.4) * math.cos(16*t/radius), 16*t/radius,
                                   1/(radius + 1.4), 16, 0, 0) for t in ts)
    raw = RawCandidate("underreported", "test", -1.4, 16.0, points, (16.0,) * len(points), False, {})
    engine = _untimed_engine()
    checked = _evaluate(raw, ego, route=route, cfg=engine.config.feasibility)
    assert "speed_limit_exceeded" in checked.rejection_reasons

    ref_path = ReferencePath(coordinates)
    candidates = engine.lattice_gen.generate(ego, route, ref_path, _behavior(16.0), VehicleDimensions())
    evaluated = engine.evaluator.evaluate_batch(candidates, ego=ego, route=route, vehicle=VehicleDimensions(),
                                                occupancy_grid=None, predictions=[], behavior=_behavior(16.0))
    best = engine.evaluator.rank_feasible(evaluated)[0]
    for p, q in zip(best.points, best.points[1:]):
        cartesian_speed = math.hypot(q.x_m - p.x_m, q.y_m - p.y_m) / (q.t_sec - p.t_sec)
        assert cartesian_speed <= 16.0 + 1e-8
        assert cartesian_speed <= 0.5 * (p.speed_mps + q.speed_mps) + 1e-8


def test_near_standstill_fallback_can_finish_braking_with_a_small_heading_offset() -> None:
    ego = SimEgoState(24.71, 0.031, 0.007, 0.197, -1.972, 0.0, 1.0)
    route = _straight_route()
    engine = _untimed_engine()
    raw = engine.lattice_gen.generate_fallback_stop(ego, ReferencePath(route.reference_path_xy))
    checked = _evaluate(raw, ego, route=route, cfg=engine.config.feasibility)
    assert checked.is_feasible
    assert checked.points[0].yaw_rad == ego.yaw_rad and checked.points[-1].speed_mps == 0.0


@pytest.mark.parametrize("sync_ms", [35.0, 50.0])
def test_publication_records_post_sync_latency_and_honors_deadline(sync_ms: float, monkeypatch: pytest.MonkeyPatch) -> None:
    elapsed = 0.0
    engine = PlanningEngine(PlanningEngineConfig.from_yaml(CONFIG_PATH), clock_fn=lambda: elapsed)
    context = _sim_context(ego_v=3.0)
    assert engine.plan(context).selected_candidate is not None
    previous = (engine._last_accepted_frame_id, engine._last_accepted_timestamp, engine._prev_selected_d)
    sync = engine.behavior_planner.sync_outcome_state

    def delayed_sync(state):
        nonlocal elapsed
        sync(state)
        elapsed = sync_ms / 1000.0

    monkeypatch.setattr(engine.behavior_planner, "sync_outcome_state", delayed_sync)
    result = engine.plan(_tick(context, 2, 1.2))
    assert result.planning_latency_ms == result.stage_timings_ms["total_ms"] == pytest.approx(sync_ms, abs=0.5)
    assert result.planner_state == engine.behavior_planner.current_state
    if sync_ms > 40.0:
        assert result.planner_state == BehaviorState.NO_VALID_PLAN and result.selected_candidate is None
        assert result.fallback_reason == "deadline_overrun_fail_closed"
        assert (engine._last_accepted_frame_id, engine._last_accepted_timestamp, engine._prev_selected_d) == previous
    else:
        assert result.selected_candidate is not None and engine._last_accepted_frame_id == 2


@pytest.mark.parametrize("stale", [False, True], ids=["primary", "stale-fallback"])
def test_collision_budget_aborts_between_forecasts(stale: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.planning import feasibility_and_collision

    elapsed = 0.0
    engine = PlanningEngine(PlanningEngineConfig.from_yaml(CONFIG_PATH), clock_fn=lambda: elapsed)
    obs = SimObstacleObservation("a", "car", 30, 8, 2, 1, 0, 0, 0, VelocityProvenance.ESTIMATED_METRIC_TRACK)
    context = _sim_context(ego_v=2.0, obstacles=[obs, replace(obs, object_id="b", y_m=-8.0)],
                           operating_mode=OperatingMode.SIM_PERCEPTION, freshness=_fresh_for(1, 1.0))
    if stale:
        context.component_freshness["detection"] = replace(context.component_freshness["detection"], source_timestamp=0.0)
        monkeypatch.setattr(engine.lattice_gen, "generate", lambda *args: pytest.fail("stale input entered primary planning"))
    actual = feasibility_and_collision._prediction_separations
    started: list[str] = []

    def delayed_separation(*args, **kwargs):
        nonlocal elapsed
        started.append(args[1].object_id)
        result = actual(*args, **kwargs)
        elapsed = 0.050
        return result

    monkeypatch.setattr(feasibility_and_collision, "_prediction_separations", delayed_separation)
    result = engine.plan(context)
    assert started == ["a"]
    assert result.planner_state == BehaviorState.NO_VALID_PLAN and result.selected_candidate is None
    assert result.fallback_reason == "deadline_overrun_fail_closed" and result.planning_latency_ms >= 50.0
