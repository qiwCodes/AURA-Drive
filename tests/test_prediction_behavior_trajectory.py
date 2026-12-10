"""Unit tests for motion prediction, behavior planner hysteresis/recovery, and Frenet trajectory lattice."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from src.contracts import ComponentFreshness, DegradedModeStatus, SpatialMode, ValidityStatus
from src.contracts.planning import (
    BehaviorState,
    OperatingMode,
    PlanningSceneContext,
    RouteIntent,
    SimEgoState,
    SimObstacleObservation,
    VehicleDimensions,
    VelocityProvenance,
)
from src.planning.behavior import BehaviorConfig, BehaviorPlanner
from src.planning.occupancy import OccupancyBuilder
from src.planning.reference_path import ReferencePath
from src.planning.reference_planner import ReferenceBaselineGenerator
from src.planning.trajectory_generator import LatticeConfig, LatticeTrajectoryGenerator
from src.prediction import (
    MotionHypothesisType,
    MotionPredictionConfig,
    MotionPredictor,
    SimulatedMetricTrackEstimator,
    evaluate_prediction_accuracy,
)
from src.prediction.motion_models import PredictedPose
from src.safety import EligibilityConfig, PlanningEligibilityGate


def _make_ctx(
    *,
    ego_v: float = 10.0,
    obstacles: list[SimObstacleObservation] | None = None,
    reliable_range_x_m: float = 40.0,
    degraded: DegradedModeStatus = DegradedModeStatus.NOMINAL,
    tc: str | None = None,
    stop_line_s: float | None = None,
    curved: bool = False,
) -> PlanningSceneContext:
    if curved:
        xs = np.linspace(0.0, 60.0, 61)
        pts = tuple((float(x), float(3.0 * math.sin(x / 20.0))) for x in xs)
    else:
        pts = ((0.0, 0.0), (30.0, 0.0), (60.0, 0.0))
    _, occ = OccupancyBuilder().build(
        known_free_polygons_xy=[[[0.0, -3.5], [reliable_range_x_m, -3.5], [reliable_range_x_m, 3.5], [0.0, 3.5]]],
        obstacles=obstacles or [],
        reliable_range_x_m=reliable_range_x_m,
    )
    return PlanningSceneContext(
        simulation_run_id="r",
        scenario_id="s",
        frame_id=1,
        simulation_timestamp_sec=1.0,
        operating_mode=OperatingMode.SIM_ORACLE,
        spatial_mode=SpatialMode.METRIC_ESTIMATED,
        calibration_status="verified",
        provenance={"simulation_only": True, "is_real_world_footage": False, "contains_ground_truth": True},
        ego_state=SimEgoState(0.0, 0.0, 0.0, ego_v, 0.0, 0.0, 1.0),
        route_intent=RouteIntent("rt", pts, 12.0, 2.5, stop_line_s_m=stop_line_s, synthetic_traffic_control=tc),
        occupancy_evidence=occ,
        obstacles=obstacles or [],
        degraded_mode_status=degraded,
    )


def test_motion_prediction_unknown_velocity_and_track_estimator() -> None:
    est = SimulatedMetricTrackEstimator()
    o_t0 = SimObstacleObservation("trk_1", "car", 20.0, 0.0, 4.5, 1.8, 0.0, velocity_provenance=VelocityProvenance.UNKNOWN)
    out0 = est.update("s1", 0.0, [o_t0])
    # First frame MUST remain UNKNOWN (never fabricate 0.0 m/s)
    assert out0[0].velocity_provenance == VelocityProvenance.UNKNOWN and out0[0].vx_mps is None

    # Second frame 0.2s later moved +2.0m in x -> 10.0 m/s
    o_t1 = SimObstacleObservation("trk_1", "car", 22.0, 0.0, 4.5, 1.8, 0.0, velocity_provenance=VelocityProvenance.UNKNOWN)
    out1 = est.update("s1", 0.2, [o_t1])
    assert out1[0].velocity_provenance == VelocityProvenance.ESTIMATED_METRIC_TRACK
    assert out1[0].vx_mps == pytest.approx(10.0, abs=1e-6)

    # Compare STATIC vs CV vs BOUNDED_ALTERNATIVE on moving vehicle
    predictor = MotionPredictor(MotionPredictionConfig(horizon_sec=3.0, dt_sec=0.5))
    p_static = predictor.predict_object(out1[0], MotionHypothesisType.STATIC)
    p_cv = predictor.predict_object(out1[0], MotionHypothesisType.CONSTANT_VELOCITY)
    p_bnd = predictor.predict_object(out1[0], MotionHypothesisType.BOUNDED_ALTERNATIVE)
    assert p_static is not None and p_cv is not None and p_bnd is not None
    assert p_static.poses[-1].x_m == pytest.approx(22.0)
    assert p_cv.poses[-1].x_m == pytest.approx(52.0)
    assert p_bnd.poses[-1].radius_x_m > p_cv.poses[-1].radius_x_m
    assert p_bnd.is_calibrated_probability_interval is False

    # Unknown velocity expands envelope conservatively over horizon
    p_unk = predictor.predict_object(out0[0], MotionHypothesisType.BOUNDED_ALTERNATIVE)
    assert p_unk is not None and p_unk.poses[-1].radius_x_m > p_unk.poses[0].radius_x_m

    # Evaluate prediction accuracy against ground truth
    gt_future = {"trk_1": {0.5: (27.0, 0.0), 1.0: (32.0, 0.0), 2.0: (42.0, 0.0), 3.0: (52.0, 0.0)}}
    acc_cv = evaluate_prediction_accuracy([p_cv], gt_future)
    acc_st = evaluate_prediction_accuracy([p_static], gt_future)
    assert acc_cv["ade_m"] == 0.0
    assert acc_st["ade_m"] > 10.0


def test_behavior_planner_states_hysteresis_and_multi_frame_recovery() -> None:
    gate = PlanningEligibilityGate(EligibilityConfig())
    bp = BehaviorPlanner(BehaviorConfig(min_state_dwell_steps=2, recovery_clean_frames_required=3))

    # Nominal -> FOLLOW_REFERENCE
    ctx_clear = _make_ctx(ego_v=10.0)
    rp = ReferencePath(ctx_clear.route_intent.reference_path_xy)
    d1 = bp.decide(ctx_clear, gate.evaluate(ctx_clear), rp)
    assert d1.state == BehaviorState.FOLLOW_REFERENCE

    # Degraded -> immediate DEGRADED
    ctx_deg = _make_ctx(ego_v=10.0, degraded=DegradedModeStatus.DEGRADED)
    d2 = bp.decide(ctx_deg, gate.evaluate(ctx_deg), rp)
    assert d2.state == BehaviorState.DEGRADED

    def step(ts: float, frame_id: int):
        ctx = replace(ctx_clear, frame_id=frame_id, simulation_timestamp_sec=ts,
                      ego_state=replace(ctx_clear.ego_state, timestamp_sec=ts))
        return bp.decide(ctx, gate.evaluate(ctx), rp)

    first_clean = step(10.0, 10)
    assert first_clean.state == BehaviorState.RECOVERY and first_clean.recovery_clean_streak == 1
    for timestamp in (10.1, 10.2, 10.3):
        duplicate = step(timestamp, 10)
        assert duplicate.state == BehaviorState.RECOVERY and duplicate.recovery_clean_streak == 1
    assert step(10.4, 11).recovery_clean_streak == 2
    assert step(10.5, 12).state == BehaviorState.FOLLOW_REFERENCE

    # Red synthetic traffic control -> STOP_CANDIDATE
    ctx_red = _make_ctx(ego_v=8.0, tc="red", stop_line_s=14.0)
    d_red = bp.decide(ctx_red, gate.evaluate(ctx_red), rp)
    assert d_red.state == BehaviorState.STOP_CANDIDATE and d_red.target_speed_mps == 0.0


@pytest.mark.parametrize("use_frame_ids", [True, False], ids=["source-ids", "source-timestamps"])
def test_recovery_requires_advancing_detection_and_tracking_sources(use_frame_ids: bool) -> None:
    gate = PlanningEligibilityGate()
    planner = BehaviorPlanner()
    planner.sync_outcome_state(BehaviorState.NO_VALID_PLAN)
    base = _make_ctx()
    path = ReferencePath(base.route_intent.reference_path_xy)

    def step(frame: int, detection: int, tracking: int):
        t = 10.0 + (frame - 10) * 0.1
        sources = {name: ComponentFreshness(
            name, source if use_frame_ids else None, t if use_frame_ids else 10.0 + (source - 10) * 0.1,
            0, 0.0, False, ValidityStatus.VALID,
        ) for name, source in (("detection", detection), ("detections", detection), ("tracking", tracking), ("tracker", tracking))}
        ctx = replace(base, frame_id=frame, simulation_timestamp_sec=t,
                      ego_state=replace(base.ego_state, timestamp_sec=t), component_freshness=sources)
        eligibility = gate.evaluate(ctx)
        assert eligibility.eligible_for_metric_planning and not eligibility.degraded_cautious_only
        return planner.decide(ctx, eligibility, path)

    for frame in (10, 11, 12, 13):
        decision = step(frame, 10, 10)
        assert decision.state == BehaviorState.RECOVERY and decision.recovery_clean_streak == 1
    assert step(14, 14, 10).recovery_clean_streak == 1
    assert step(15, 14, 15).recovery_clean_streak == 2
    assert step(16, 16, 16).state == BehaviorState.FOLLOW_REFERENCE


def test_lattice_and_baseline_trajectory_continuity_and_determinism() -> None:
    ctx = _make_ctx(ego_v=10.0, curved=True)
    rp = ReferencePath(ctx.route_intent.reference_path_xy)
    gate = PlanningEligibilityGate()
    bp = BehaviorPlanner()
    beh = bp.decide(ctx, gate.evaluate(ctx), rp)

    lat_gen = LatticeTrajectoryGenerator(LatticeConfig())
    cands1 = lat_gen.generate(ctx.ego_state, ctx.route_intent, rp, beh, VehicleDimensions())
    cands2 = lat_gen.generate(ctx.ego_state, ctx.route_intent, rp, beh, VehicleDimensions())
    assert len(cands1) >= 15
    # Deterministic bit-exact reproduction
    assert [c.points for c in cands1] == [c.points for c in cands2]
    # Continuity at t=0 matches ego state
    for c in cands1:
        assert c.points[0].x_m == pytest.approx(ctx.ego_state.x_m, abs=1e-4)
        assert c.points[0].y_m == pytest.approx(ctx.ego_state.y_m, abs=1e-4)
        assert c.points[0].speed_mps == pytest.approx(ctx.ego_state.speed_mps, abs=1e-4)

    base_gen = ReferenceBaselineGenerator()
    base_cands = base_gen.generate(ctx.ego_state, ctx.route_intent, rp, beh, VehicleDimensions())
    assert len(base_cands) == 5 and all(c.target_lateral_offset_m == 0.0 for c in base_cands)


def test_stop_for_slow_lead_reserves_braking_distance() -> None:
    lead = SimObstacleObservation("slow", "car", 12.5, 0, 4.5, 1.8, 0, 0, 0, VelocityProvenance.SIMULATOR_GROUND_TRUTH)
    ctx = _make_ctx(ego_v=2.0, obstacles=[lead])
    cfg = BehaviorConfig()
    decision = BehaviorPlanner(cfg).decide(ctx, PlanningEligibilityGate().evaluate(ctx),
                                          ReferencePath(ctx.route_intent.reference_path_xy))
    assert decision.lead_distance_m > cfg.stop_trigger_gap_m
    assert decision.state == BehaviorState.STOP_CANDIDATE and decision.target_speed_mps == 0.0


@pytest.mark.parametrize("state", [BehaviorState.FOLLOW_REFERENCE, BehaviorState.STOP_CANDIDATE, BehaviorState.HOLD])
def test_baseline_and_lattice_share_longitudinal_policies(state: BehaviorState) -> None:
    ctx = _make_ctx(ego_v=8.0 if state != BehaviorState.HOLD else 0.1)
    route = ctx.route_intent
    ref = ReferencePath(route.reference_path_xy)
    gate = PlanningEligibilityGate().evaluate(ctx)
    behavior = replace(BehaviorPlanner().decide(ctx, gate, ref), state=state)
    config = LatticeConfig(speed_scale_factors=(1.0, 0.8, 0.35, 0.0))
    args = (ctx.ego_state, route, ref, behavior, ctx.vehicle_dimensions)
    lattice = LatticeTrajectoryGenerator(config).generate(*args)
    baseline = ReferenceBaselineGenerator(config).generate(*args)

    def longitudinal(candidate):
        return candidate.is_fallback, tuple((p.speed_mps, p.accel_mps2, p.jerk_mps3) for p in candidate.points)

    baseline_profiles = {c.target_speed_mps: longitudinal(c) for c in baseline}
    assert baseline_profiles == {c.target_speed_mps: longitudinal(c) for c in lattice}
    assert all(longitudinal(c) == baseline_profiles[c.target_speed_mps] for c in lattice)
    centerline = {c.target_speed_mps: c.points for c in lattice if c.target_lateral_offset_m == 0.0}
    assert all(tuple(p.s_m for p in c.points) == tuple(p.s_m for p in centerline[c.target_speed_mps]) for c in baseline)
    if state != BehaviorState.HOLD:
        assert all(c.target_lateral_offset_m == 0.0 and c.assumptions["T_lat_sec"] == 3.0 for c in baseline)


def test_stationary_lattice_preserves_pose_with_offset_targets_and_perpendicular_heading() -> None:
    ctx = _make_ctx(ego_v=0.0)
    ego = replace(ctx.ego_state, x_m=10.0, y_m=0.3, yaw_rad=math.pi / 2)
    ref = ReferencePath(ctx.route_intent.reference_path_xy)
    behavior = BehaviorPlanner().decide(ctx, PlanningEligibilityGate().evaluate(ctx), ref)
    behavior = replace(behavior, target_speed_mps=0.0)
    candidates = LatticeTrajectoryGenerator().generate(ego, ctx.route_intent, ref, behavior, ctx.vehicle_dimensions)
    assert any(abs(c.target_lateral_offset_m - 0.3) > 0.1 for c in candidates)
    for candidate in candidates:
        for p in candidate.points:
            assert (p.x_m, p.y_m, p.yaw_rad, p.d_m, p.speed_mps) == pytest.approx((10.0, 0.3, math.pi / 2, 0.3, 0.0))


@pytest.mark.parametrize("speed,accel", [(8.0, 0.0), (16.0, 2.5), (0.8, -3.0)])
def test_stop_profile_reaches_zero_and_reports_actual_jerk(speed: float, accel: float) -> None:
    ctx = _make_ctx(ego_v=speed)
    route = ctx.route_intent
    ego = replace(ctx.ego_state, accel_mps2=accel)
    cfg = LatticeConfig()
    fallback = LatticeTrajectoryGenerator(cfg).generate_fallback_stop(ego, ReferencePath(route.reference_path_xy))
    assert fallback.points[-1].speed_mps == 0.0
    assert fallback.points[-1].accel_mps2 == 0.0
    if speed == 16.0:
        assert fallback.points[-1].t_sec > cfg.horizon_sec
    for p0, p1 in zip(fallback.points, fallback.points[1:]):
        assert p1.jerk_mps3 == pytest.approx((p1.accel_mps2 - p0.accel_mps2) / (p1.t_sec - p0.t_sec))
        assert abs(p1.jerk_mps3) <= 12.0 + 1e-8
        assert p1.speed_mps >= 0.0


@pytest.mark.parametrize("hypothesis", list(MotionHypothesisType))
def test_predictions_preserve_input_bounds_above_envelope_cap(hypothesis: MotionHypothesisType) -> None:
    obs = SimObstacleObservation("large", "car", 10.0, 0.0, 4.5, 1.8, 0.0,
                                 4.0, 0.0, VelocityProvenance.ESTIMATED_METRIC_TRACK,
                                 bound_x_m=8.0, bound_y_m=5.0)
    forecast = MotionPredictor().predict_object(obs, hypothesis)
    assert all(p.radius_x_m >= 8.0 and p.radius_y_m >= 5.0 for p in forecast.poses)
    assert forecast.assumptions["horizon_envelope_capped"] is True
    assert forecast.assumptions["certified_horizon_sec"] == 0.0


def test_bounded_prediction_uses_half_acceleration_t_squared_and_reports_cap_time() -> None:
    obs = SimObstacleObservation("moving", "car", 10.0, 0.0, 4.5, 1.8, 0.0,
                                 4.0, 0.0, VelocityProvenance.ESTIMATED_METRIC_TRACK)
    forecast = MotionPredictor(MotionPredictionConfig(dt_sec=0.5)).predict_object(obs)
    assert forecast.poses[2].radius_x_m == pytest.approx(0.15 + 0.5 * 2.0 * 1.0**2)
    assert forecast.poses[-1].radius_x_m == 4.0
    assert forecast.assumptions["horizon_envelope_capped"] is True
    assert 1.5 <= forecast.assumptions["certified_horizon_sec"] < 2.0
    assert forecast.assumptions["base_rx_m"] == forecast.assumptions["base_ry_m"] == 0.15
    assert forecast.assumptions["longitudinal_accel_bound_mps2"] == 2.0
    assert forecast.assumptions["lateral_speed_bound_mps"] == 0.6
    assert forecast.assumptions["vru_factor"] == 1.0
    assert forecast.assumptions["is_barrier"] is forecast.assumptions["is_known_stationary_vehicle"] is False


def test_prediction_accuracy_samples_exact_horizon_and_rotates_covariance_axes() -> None:
    obs = SimObstacleObservation("rotated", "car", 0.0, 0.0, 4.5, 1.8, 0.0)
    forecast = replace(MotionPredictor().predict_object(obs), poses=(
        PredictedPose(0.0, 0.0, 0.0, math.radians(80), 1.0, 0.1),
        PredictedPose(0.8, 8.0, 0.0, math.radians(96), 2.0, 0.3),
    ))
    truth = {"rotated": {0.5: (5.0, 1.5), 0.9: (9.0, 0.0)}}
    result = evaluate_prediction_accuracy([forecast], truth, horizons_sec=(0.5, 0.9))
    assert result["horizons"]["0.5s"] == {
        "count": 1, "mean_error_m": 1.5, "p95_error_m": 1.5, "envelope_coverage_ratio": 1.0,
    }
    assert result["horizons"]["0.9s"]["count"] == 0
