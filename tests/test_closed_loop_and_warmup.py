from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from simulation.actors.traffic import TrafficActorSpec
from simulation.core.clock import SimulationClockConfig
from simulation.core.closed_loop import ClosedLoopSimulator, run_fault08_warmup_ablation_study
from simulation.replay.recorder import verify_replay_determinism
from simulation.scenarios.phase05_catalog import Phase05FaultInjection, get_phase05_scenario
from simulation.sensors.virtual_camera import CameraGroundTruthBundle, VirtualCameraFrame
from src.contracts.perception import ValidityStatus
from src.contracts.planning import (
    STATE_TO_CODE,
    BehaviorState,
    CollisionCheckResult,
    OperatingMode,
    PlanningResult,
    SpatialEvidenceState,
    TrajectoryCandidate,
    TrajectoryPoint,
    VelocityProvenance,
)
from src.contracts.simulation import SimulationMode, SimulationOutcomeCategory, SimVehicleState
from src.contracts.spatial import SpatialMode
from src.planning.engine import PlanningEngine
from src.planning.scene_adapter import Phase03SceneAdapter, SyntheticBEVSimulatorSession
from src.simulation_adapters import (
    PlanAcceptanceStatus,
    PlannerControlAdapter,
    PlanValidationError,
    RealWorldReplayContainmentError,
    SimulatorFaultPolicy,
)

_RUN_SCOPE = {"simulation_run_id": "t504", "scenario_id": "adapter"}
_STRAIGHT = "p5_nom_01_straight_follow"
_NOISE = "p5_pf_03_noisy_object_position"


def _result(source_sec: float = 0.0, state: BehaviorState = BehaviorState.FOLLOW_REFERENCE) -> PlanningResult:
    selected = None
    if state not in (BehaviorState.NO_VALID_PLAN, BehaviorState.NO_METRIC_PLANNING):
        is_stop = state is BehaviorState.STOP_CANDIDATE
        p0 = TrajectoryPoint(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0)
        p1 = replace(p0, t_sec=1.0, x_m=5.0, s_m=5.0, speed_mps=0.0 if is_stop else 6.0)
        selected = TrajectoryCandidate(
            "example", "test", 0.0, p1.speed_mps, (p0, p1), (p0.speed_mps, p1.speed_mps),
            True, True, (), CollisionCheckResult(True, 2.0, None, (), 2), {}, None, (), True, is_fallback=is_stop,
        )
    return PlanningResult(**_RUN_SCOPE, source_frame_id=0, source_timestamp_sec=source_sec,
                          operating_mode=OperatingMode.SIM_ORACLE, planner_state=state, selected_candidate=selected)


def _ego(speed_mps: float = 6.0, timestamp_sec: float = 0.0) -> SimVehicleState:
    return SimVehicleState(0, 0, 0, speed_mps, 0, 0, 0, 0, timestamp_sec)


def _control(adapter: PlannerControlAdapter, now: float, **kwargs):
    return adapter.compute_control(_ego(timestamp_sec=now), sim_time_sec=now, dt_sec=0.02, **_RUN_SCOPE, **kwargs)


@pytest.mark.parametrize("tamper", ["offline", "provenance", "schema", "recorded_footage"])
def test_adapter_rejects_replay_even_if_plan_is_otherwise_usable(tamper):
    adapter = PlannerControlAdapter()
    plan = _result()
    if tamper == "offline":
        plan = replace(_result(state=BehaviorState.NO_METRIC_PLANNING), operating_mode=OperatingMode.OFFLINE_REAL_REPLAY)
    elif tamper == "provenance":
        plan = replace(plan, research_provenance="recorded")
    elif tamper == "schema":
        object.__setattr__(plan, "schema_version", "5.0.0")
    else:
        object.__setattr__(plan, "is_real_world_footage", True)
    with pytest.raises(RealWorldReplayContainmentError):
        adapter.validate_and_ingest_plan(plan, sim_time_sec=0.0, **_RUN_SCOPE)
    assert adapter.active_plan is None


@pytest.mark.parametrize("field", ["simulation_run_id", "scenario_id", "coordinate_frame"])
def test_adapter_rejects_wrong_scope_or_frame(field):
    plan = _result()
    object.__setattr__(plan, field, "wrong")
    with pytest.raises(PlanValidationError, match="different simulation|coordinate frame"):
        PlannerControlAdapter().validate_and_ingest_plan(plan, sim_time_sec=0.0, **_RUN_SCOPE)


@pytest.mark.parametrize("malformed", ["nan", "inf", "non_increasing", "missing", "colliding", "future"])
def test_adapter_checks_publication_independently_of_contract_constructor(malformed):
    plan = _result(state=BehaviorState.STOP_CANDIDATE if malformed == "missing" else BehaviorState.FOLLOW_REFERENCE)
    candidate = plan.selected_candidate
    assert candidate is not None
    if malformed in ("nan", "inf"):
        object.__setattr__(candidate.points[1], "jerk_mps3", float(malformed))
    elif malformed == "non_increasing":
        object.__setattr__(candidate.points[1], "t_sec", 0.0)
    elif malformed == "missing":
        object.__setattr__(plan, "selected_candidate", None)
    elif malformed == "colliding":
        object.__setattr__(candidate.collision_eval, "collision_free", False)
    else:
        plan = replace(plan, source_timestamp_sec=0.1)
    with pytest.raises(PlanValidationError):
        PlannerControlAdapter().validate_and_ingest_plan(plan, sim_time_sec=0.0, **_RUN_SCOPE)


def test_retention_uses_source_timestamp_and_brakes_when_plan_expires():
    adapter = PlannerControlAdapter()
    plan = _result()
    assert adapter.validate_and_ingest_plan(plan, sim_time_sec=0.0, **_RUN_SCOPE)[0] is PlanAcceptanceStatus.ACCEPTED_NEW_PLAN
    status, _ = adapter.validate_and_ingest_plan(
        _result(0.2, BehaviorState.NO_VALID_PLAN), sim_time_sec=0.2, **_RUN_SCOPE,
    )
    assert status is PlanAcceptanceStatus.RETAINED_PREVIOUS_PLAN
    assert _control(adapter, 0.60).command.source_plan_timestamp_sec == 0.0
    expired = _control(adapter, 0.62, hold_previous_command=True)
    assert expired.status is PlanAcceptanceStatus.NO_VALID_PLAN_FALLBACK_BRAKE
    assert expired.plan_age_sec == 0.62
    assert expired.command.source_plan_timestamp_sec is None
    assert expired.command.target_accel_mps2 == -4.0
    assert expired.command.target_steering_rad == 0.0
    assert expired.command.simulation_only and expired.command.is_fallback_control
    assert adapter.validate_and_ingest_plan(plan, sim_time_sec=0.62, **_RUN_SCOPE)[0] is PlanAcceptanceStatus.REJECTED_EXPIRED_PLAN
    assert adapter.validate_and_ingest_plan(plan, sim_time_sec=0.6000000001, **_RUN_SCOPE)[0] is PlanAcceptanceStatus.REJECTED_EXPIRED_PLAN
    at_rest = adapter.compute_control(_ego(0.0, 0.64), sim_time_sec=0.64, dt_sec=0.02, **_RUN_SCOPE)
    assert at_rest.command.target_accel_mps2 == 0.0


@pytest.mark.parametrize("evidence", [
    {"compute_latency_ms": 40.01}, {"warnings": ("deadline_exceeded",)}, {"planning_latency_ms": 41.0},
])
def test_late_plans_are_discarded_without_replacing_the_active_plan(evidence):
    adapter = PlannerControlAdapter(policy=SimulatorFaultPolicy(enforce_planner_deadline=True))
    active = _result()
    adapter.validate_and_ingest_plan(active, sim_time_sec=0.0, **_RUN_SCOPE)
    fields = dict(evidence)
    reported_ms = fields.pop("compute_latency_ms", 1.0)
    late = replace(_result(0.2), **fields)
    status, _ = adapter.validate_and_ingest_plan(late, sim_time_sec=0.2, compute_latency_ms=reported_ms, **_RUN_SCOPE)
    assert status is PlanAcceptanceStatus.REJECTED_LATE_PLAN
    assert adapter.active_plan is active
    control = _control(adapter, 0.2)
    assert control.late_plan_discarded
    assert control.command.source_plan_timestamp_sec == 0.0


@pytest.mark.parametrize("late", [False, True])
def test_fallback_stop_is_accepted_and_nonmetric_state_revokes_it(late):
    adapter = PlannerControlAdapter(policy=SimulatorFaultPolicy(enforce_planner_deadline=True))
    status, _ = adapter.validate_and_ingest_plan(_result(state=BehaviorState.STOP_CANDIDATE), sim_time_sec=0.0, **_RUN_SCOPE)
    assert status is PlanAcceptanceStatus.ACCEPTED_FALLBACK_STOP_PLAN
    stop = _control(adapter, 0.0)
    assert stop.command.is_fallback_control and stop.command.source_plan_timestamp_sec == 0.0
    status, _ = adapter.validate_and_ingest_plan(
        _result(0.1, BehaviorState.NO_METRIC_PLANNING), sim_time_sec=0.1, compute_latency_ms=70.0 if late else 1.0, **_RUN_SCOPE,
    )
    assert status is (PlanAcceptanceStatus.REJECTED_LATE_PLAN if late else PlanAcceptanceStatus.NO_METRIC_PLANNING_FALLBACK_BRAKE)
    fallback = _control(adapter, 0.1, hold_previous_command=True)
    assert fallback.command.source_plan_timestamp_sec is None
    assert fallback.command.target_accel_mps2 == -4.0
    assert adapter.active_plan is None


@pytest.mark.parametrize("action, expected_accel", [("emergency_brake", -5.5), ("coast", 0.0)])
def test_controller_fault_and_delay_keep_commands_bounded(action, expected_accel, monkeypatch):
    adapter = PlannerControlAdapter(policy=SimulatorFaultPolicy(controller_exception_action=action))
    adapter.validate_and_ingest_plan(_result(), sim_time_sec=0.0, **_RUN_SCOPE)
    before = _control(adapter, 0.0)
    delayed = _control(adapter, 0.02, hold_previous_command=True)
    assert delayed.command == replace(before.command, timestamp_sec=0.02)
    monkeypatch.setattr(adapter.lateral_controller, "compute", Mock(side_effect=RuntimeError("controller fault")))
    control = _control(adapter, 0.04)
    assert control.status is PlanAcceptanceStatus.CONTROLLER_FAULT_FALLBACK
    assert control.command.is_fallback_control and control.command.simulation_only
    assert control.command.target_accel_mps2 == expected_accel
    assert control.command.target_steering_rad == 0.0


def _assert_fixed_ticks(run, duration_sec):
    assert run.ticks[-1].sim_time_sec == duration_sec
    assert run.ticks[0].dt_sec == run.ticks[0].sim_time_sec == 0.0
    assert all(t.step_index == i and t.sim_time_sec == round(i * 0.02, 9) and t.dt_sec == 0.02 and not t.paused
               for i, t in enumerate(run.ticks[1:], start=1))


@pytest.mark.parametrize("scenario_id", [_STRAIGHT, "p5_nom_02_curved_follow", "p5_chal_08_synthetic_traffic_light"])
def test_nominal_tracking_and_red_light_stop_go(scenario_id):
    scenario = get_phase05_scenario(scenario_id)
    sim = ClosedLoopSimulator(scenario)
    assert sim.adapter.active_plan is not None and sim.adapter.active_plan.source_timestamp_sec == 0.0
    assert sim.get_ui_state_payload()["timestamps"]["controller_t_sec"] == 0.0
    run = sim.run_until_complete()
    _assert_fixed_ticks(run, scenario.duration_sec)
    report = run.evaluation
    assert report.outcome is SimulationOutcomeCategory.COMPLETED_COLLISION_FREE
    assert report.collision_count == 0
    assert not report.red_light_violation
    assert report.cross_track_rmse_m < 0.35
    assert report.threshold_check.passed
    if scenario.road.traffic_light is not None:
        green = scenario.road.traffic_light.change_at_sec
        assert report.standstill_time_sec is not None and report.standstill_time_sec < green
        red_positions = [t.ego_true.x_m for t in run.ticks if t.traffic_light_state == "red"]
        assert max(red_positions) + sim.vehicle_parameters.length_m / 2 < scenario.road.traffic_light.stop_line_s_m
        assert run.ticks[-1].ego_true.x_m > scenario.road.traffic_light.stop_line_s_m


@pytest.mark.parametrize("scenario_id", ["p5_sanity_01_unavoidable_wall", "p5_sanity_02_unavoidable_sudden_cutin"])
def test_unavoidable_collisions_are_executed_and_independently_detected(scenario_id):
    scenario = get_phase05_scenario(scenario_id)
    sim = ClosedLoopSimulator(scenario)
    assert sim.adapter.active_plan is None
    run = sim.run_until_complete()
    _assert_fixed_ticks(run, scenario.duration_sec)
    assert run.ticks[0].planner_null and run.ticks[0].fallback_control_active
    assert run.ticks[1].ego_true.x_m > run.ticks[0].ego_true.x_m
    assert run.ticks[1].ego_true.speed_mps < run.ticks[0].ego_true.speed_mps
    assert run.evaluation.outcome is SimulationOutcomeCategory.COLLISION
    assert run.evaluation.collision_count >= 1
    assert run.evaluation.min_clearance_m == 0.0
    assert run.evaluation.threshold_check.passed
    assert sim.get_ui_state_payload()["collision_count"] == run.evaluation.collision_count


@pytest.mark.parametrize("scenario_id, expected_outcome", [
    ("p5_tc_01_planner_deadline_overrun", SimulationOutcomeCategory.COMPLETED_COLLISION_FREE),
    ("p5_tc_02_expired_trajectory", SimulationOutcomeCategory.PHYSICAL_STANDSTILL),
    ("p5_tc_05_actuator_delay", SimulationOutcomeCategory.COMPLETED_COLLISION_FREE),
    ("p5_tc_07_controller_exception", SimulationOutcomeCategory.PHYSICAL_STANDSTILL),
    ("p5_pf_08_missing_calibration", SimulationOutcomeCategory.PHYSICAL_STANDSTILL),
])
def test_catalog_timing_control_and_calibration_faults(scenario_id, expected_outcome):
    scenario = get_phase05_scenario(scenario_id)
    sim = ClosedLoopSimulator(scenario)
    initial = sim.get_ui_state_payload()
    run = sim.run_until_complete(record_replay=True)
    _assert_fixed_ticks(run, scenario.duration_sec)
    assert run.evaluation.outcome is expected_outcome
    assert run.evaluation.collision_count == 0
    assert run.evaluation.threshold_check.passed
    if scenario_id.startswith("p5_tc_05"):
        assert sim.vehicle_parameters.accel_delay_sec == sim.vehicle_parameters.steering_delay_sec == 0.12
        assert initial["control_summary"]["target_steering_rad"] != 0.0
        assert all(abs(t.ego_true.steering_angle_rad) < 1e-12 for t in run.ticks[1:7])
        assert any(t.ego_true.steering_angle_rad != 0.0 for t in run.ticks[7:])
        return
    frames = {f.sim_time_sec: f for f in run.replay.frames}
    if scenario_id.startswith("p5_tc_01"):
        assert run.evaluation.planning_late_discarded_count == 6
        assert frames[2.0].control_summary["source_plan_timestamp_sec"] == 1.8
        assert frames[2.4].control_summary["source_plan_timestamp_sec"] == 1.8
        assert frames[2.42].control_summary["source_plan_timestamp_sec"] is None
        assert frames[3.2].control_summary["source_plan_timestamp_sec"] == 3.2
        assert run.evaluation.recovery_observed and run.ticks[-1].ego_true.speed_mps > 1.0
        brake_frame = frames[2.42]
    elif scenario_id.startswith("p5_tc_02"):
        assert run.evaluation.planning_null_count >= 25
        assert frames[2.4].control_summary["source_plan_timestamp_sec"] == 1.8
        brake_frame = frames[2.42]
    elif scenario_id.startswith("p5_tc_07"):
        brake_frame = frames[2.0]
        assert brake_frame.control_summary["status"] == PlanAcceptanceStatus.CONTROLLER_FAULT_FALLBACK.value
        assert brake_frame.control_summary["target_accel_mps2"] == -5.5
    else:
        brake_frame = frames[1.0]
        assert brake_frame.planning_summary["planner_state"] == BehaviorState.NO_METRIC_PLANNING.value
        assert brake_frame.control_summary["status"] == PlanAcceptanceStatus.NO_METRIC_PLANNING_FALLBACK_BRAKE.value
        assert sim.perception.latest_observation.context.spatial_mode is SpatialMode.IMAGE_PLANE_ONLY
    assert brake_frame.control_summary["simulation_only"]
    assert brake_frame.control_summary["is_fallback_control"]
    assert brake_frame.control_summary["target_accel_mps2"] < 0.0
    assert frames[round(brake_frame.sim_time_sec + 0.1, 9)].ego_true["speed_mps"] < brake_frame.ego_true["speed_mps"]


def test_replay_determinism_with_different_render_rates_and_a_camera_request():
    scenario = replace(get_phase05_scenario(_NOISE), duration_sec=1.4)
    mode = SimulationMode.SIM_PERCEPTION_SYNTHETIC
    slow = ClosedLoopSimulator(scenario, simulation_mode=mode, seed=125, clock_config=SimulationClockConfig(render_hz=5))
    fast = ClosedLoopSimulator(scenario, simulation_mode=mode, seed=125, clock_config=SimulationClockConfig(render_hz=60))
    fast.step()
    fast.render_front_camera_rgb()
    a, b = slow.run_until_complete(record_replay=True), fast.run_until_complete(record_replay=True)
    assert a.replay.frames[1].timestamps["render_t_sec"] != b.replay.frames[1].timestamps["render_t_sec"]
    comparison = verify_replay_determinism(a.replay, b.replay, atol=0.0)
    assert comparison.exact_match
    assert a.replay.integrity_sha256 == a.replay.compute_integrity_sha256()


def test_synthetic_perception_separates_occlusion_uncertainty_and_velocity_evaluation():
    scenario = replace(get_phase05_scenario(_NOISE), actors=(
        TrafficActorSpec("foreground_truck", "truck", x0_m=14, width_m=2.5, height_m=3.5),
        TrafficActorSpec("hidden_car", "car", x0_m=24),
    ))
    sim = ClosedLoopSimulator(scenario, simulation_mode=SimulationMode.SIM_PERCEPTION_SYNTHETIC)
    sensor = sim.perception.latest_observation
    context = sensor.context
    assert context.operating_mode is OperatingMode.SIM_PERCEPTION
    assert context.provenance["contains_ground_truth"] is False
    assert not context.occupancy_evidence.known_free_polygons_xy
    assert np.any(context.occupancy_evidence.state_grid == STATE_TO_CODE[SpatialEvidenceState.OCCLUDED])
    assert {obs.object_id for obs in context.obstacles} == {"foreground_truck"}
    truck = context.obstacles[0]
    assert truck.sigma_x_m == pytest.approx(0.25 + 0.03 * 12)
    assert truck.bound_x_m == pytest.approx(1.96 * truck.sigma_x_m)
    assert abs(truck.x_m - 14.0) <= truck.bound_x_m
    assert truck.velocity_provenance is VelocityProvenance.UNKNOWN
    for _ in range(5):
        step = sim.step()
    assert step.observation.context.obstacles[0].velocity_provenance is VelocityProvenance.ESTIMATED_METRIC_TRACK
    assert set(step.observation.telemetry["velocity_errors_mps"]) == {"foreground_truck"}
    assert "velocity_errors_mps" not in step.observation.context.to_dict()


def test_stale_streams_freeze_their_sources_and_feed_eligibility():
    scenario = replace(get_phase05_scenario(_NOISE), faults=(
        Phase05FaultInjection("stale_segmentation", 0.2, 1.0),
        Phase05FaultInjection("stale_detection", 0.2, 1.0),
    ))
    sim = ClosedLoopSimulator(scenario, simulation_mode=SimulationMode.SIM_PERCEPTION_SYNTHETIC)
    for _ in range(30):
        step = sim.step()
        if step.snapshot.sim_time_sec == 0.1:
            detections_before_freeze = step.observation.context.obstacles
    assert step.snapshot.sim_time_sec == 0.6
    context = step.observation.context
    for name in ("segmentation", "detection", "tracking"):
        freshness = context.component_freshness[name]
        assert freshness.validity_status is ValidityStatus.STALE
        assert freshness.source_timestamp == 0.1
        assert freshness.age_sec == 0.5
    assert [replace(obs, is_stale=True, age_sec=0.5) for obs in detections_before_freeze] == context.obstacles
    decision = sim.planner.eligibility_gate.evaluate(context)
    assert not decision.eligible_for_metric_planning
    assert any(reason.startswith("stale_component_exceeded:segmentation") for reason in decision.failure_reasons)


def test_delayed_sensor_boots_with_braking_and_uses_original_timestamp():
    scenario = get_phase05_scenario("p5_tc_03_delayed_sensor_update")
    sim = ClosedLoopSimulator(scenario)
    assert sim.perception.latest_observation is None
    assert sim.get_ui_state_payload()["control_summary"]["is_fallback_control"]
    for _ in range(20):
        step = sim.step()
    assert step.snapshot.sim_time_sec == 0.4
    assert step.observation.source_timestamp_sec == 0.1
    assert step.executed_tick.observation_age_sec == 0.30
    assert step.snapshot.timestamps.perception_t_sec == 0.4
    assert step.control_step.command.source_plan_timestamp_sec == 0.1


def test_stream_reset_restarts_velocity_warmup_and_preserves_physics():
    scenario = replace(get_phase05_scenario(_NOISE), faults=(Phase05FaultInjection("stream_reset", 0.3, 0.4),))
    sim = ClosedLoopSimulator(scenario, simulation_mode=SimulationMode.SIM_PERCEPTION_SYNTHETIC)
    for _ in range(20):
        step = sim.step()
        if step.snapshot.sim_time_sec == 0.3:
            assert step.observation.context.obstacles[0].velocity_provenance is VelocityProvenance.UNKNOWN
            assert step.observation.stream_generation == 1
            assert "stream_reset" in step.observation.context.warnings
    assert step.observation.context.obstacles[0].velocity_provenance is VelocityProvenance.ESTIMATED_METRIC_TRACK
    assert step.observation.stream_generation == 1
    assert step.snapshot.ego_true.x_m > scenario.ego_s0_m


def test_live_phantom_occlusion_and_fault_clear_leave_world_actors_unchanged():
    scenario = get_phase05_scenario(_NOISE)
    sim = ClosedLoopSimulator(scenario, simulation_mode=SimulationMode.SIM_PERCEPTION_SYNTHETIC)
    sim.inject_live_fault("actor_occlusion", params={"distance_m": 15.0})
    sim.inject_live_fault("false_positive_obstacle", params={"dx_m": 10.0, "dy_m": 2.0})
    for _ in range(5):
        step = sim.step()
    assert [obs.object_id for obs in step.observation.context.obstacles] == ["phase05_phantom"]
    assert [actor.actor_id for actor in step.snapshot.actors] == ["noisy_lead"]
    sim.clear_live_faults()
    for _ in range(5):
        step = sim.step()
    assert [obs.object_id for obs in step.observation.context.obstacles] == ["noisy_lead"]
    assert all(event.get("event_type") != "collision" for event in sim.get_ui_state_payload()["recent_events"])


def test_controller_delay_holds_targets_for_five_ticks_between_updates():
    scenario = replace(get_phase05_scenario("p5_tc_04_delayed_controller_update"), duration_sec=1.62)
    sim = ClosedLoopSimulator(scenario)
    run = sim.run_until_complete(record_replay=True)
    _assert_fixed_ticks(run, scenario.duration_sec)
    frames = {frame.sim_time_sec: frame for frame in run.replay.frames}
    original = frames[1.48].control_summary
    for now in (1.50, 1.52, 1.54, 1.56, 1.58):
        delayed = frames[now].control_summary
        assert delayed["timestamp_sec"] == now
        assert delayed["target_steering_rad"] == original["target_steering_rad"]
        assert delayed["target_accel_mps2"] == original["target_accel_mps2"]
        assert delayed["reason"] == "controller_delay_held_previous_command"
    assert frames[1.6].control_summary["reason"] != "controller_delay_held_previous_command"


def test_neural_rgb_and_evaluation_ground_truth_stay_separate(monkeypatch):
    from simulation.sensors import neural_bridge

    bridge_contexts, contexts_to_planner, bundles = [], [], []

    class Bridge:
        def reset(self, *, simulation_run_id, scenario_id):
            self.session = SyntheticBEVSimulatorSession(
                simulation_run_id=simulation_run_id, scenario_id=scenario_id, source_stream_id="mock_neural_camera",
            )

        def process_frame(self, frame, *, ego_observed, route_intent, vehicle_dimensions, simulation_run_id, scenario_id):
            assert isinstance(frame, VirtualCameraFrame)
            assert frame.rgb_image.shape == (480, 640, 3)
            assert not hasattr(frame, "object_annotations")
            assert route_intent.synthetic_traffic_control is None
            sealed = self.session.emit_synthetic_scene(
                frame_id=frame.frame_id, timestamp_sec=frame.timestamp_sec, road_polygon_xy=(),
                obstacles_ego_local=(), reliable_range_x_m=10.0,
            )
            context = Phase03SceneAdapter().adapt_simulated_bev_scene(
                sealed, ego_state=ego_observed, route_intent=route_intent, vehicle_dimensions=vehicle_dimensions,
            )
            bridge_contexts.append(context)
            return SimpleNamespace(
                planning_context=context, perception_frame=SimpleNamespace(segmentation=None, detection=None),
                perception_latency_ms=2.0, fusion_latency_ms=1.0,
            )

    def score(output, gt):
        assert isinstance(gt, CameraGroundTruthBundle)
        assert gt.object_annotations
        assert output.planning_context is bridge_contexts[-1]
        bundles.append(gt)
        return {"seg_class_ious": {"road": 0.25}, "det_precision": 0.0, "det_recall": 0.0}

    plan = PlanningEngine.plan

    def spy(engine, ctx):
        assert ctx is bridge_contexts[-1]
        contexts_to_planner.append(ctx)
        return plan(engine, ctx)

    monkeypatch.setattr(neural_bridge, "evaluate_neural_frame_against_gt", score)
    monkeypatch.setattr(PlanningEngine, "plan", spy)
    scenario = replace(get_phase05_scenario("p5_chal_08_synthetic_traffic_light"), actors=(
        TrafficActorSpec("invisible_to_mock", "car", x0_m=18.0),
    ), duration_sec=0.2)
    sim = ClosedLoopSimulator(scenario, simulation_mode=SimulationMode.SIM_NEURAL_CAMERA, neural_bridge=Bridge())
    run = sim.run_until_complete()
    assert len(bundles) == 3
    assert len(contexts_to_planner) == 2
    assert all(ctx.obstacles == [] and ctx.provenance["contains_ground_truth"] is False for ctx in contexts_to_planner)
    assert not any("neural_metrics" in ctx.to_dict() for ctx in contexts_to_planner)
    assert run.evaluation.neural_summary["mean_road_iou"] == 0.25
    assert sim.get_ui_state_payload()["perception_summary"]["neural_metrics"]["latency_ms"] == 3.0
    assert sim.perception.latest_camera_frame.timestamp_sec == 0.2
    assert sim.render_front_camera_rgb()[1].dtype == np.uint8


def test_warmup_withholds_velocity_for_three_frames_while_ego_keeps_moving():
    sim = ClosedLoopSimulator(
        get_phase05_scenario(_NOISE), simulation_mode=SimulationMode.SIM_PERCEPTION_SYNTHETIC,
        fault_policy=SimulatorFaultPolicy(velocity_estimator_mode="startup_warmup", startup_warmup_frames=3),
    )
    prev_x = sim.backend.get_true_ego_state().x_m
    assert sim.perception.latest_observation.context.obstacles[0].velocity_provenance is VelocityProvenance.UNKNOWN
    for _ in range(15):
        step = sim.step()
        assert step.tick.run_physics
        assert step.snapshot.ego_true.x_m > prev_x
        prev_x = step.snapshot.ego_true.x_m
        expected = VelocityProvenance.UNKNOWN if step.snapshot.sim_time_sec < 0.3 else VelocityProvenance.ESTIMATED_METRIC_TRACK
        assert step.observation.context.obstacles[0].velocity_provenance is expected
    assert step.snapshot.sim_time_sec == 0.3


def test_fault08_four_variant_study_keeps_frozen_config_hashes_and_reports_finite_results():
    root = Path(__file__).resolve().parents[1] / "configs"
    frozen = (root / "phase04_planning.yaml", root / "phase05_simulator.yaml")
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in frozen]
    study = run_fault08_warmup_ablation_study(seed=42)
    assert list(study) == [
        "baseline_frozen_phase04", "startup_observation_warmup", "noise_aware_velocity_estimator",
        "shorter_horizon_2p5s_experimental",
    ]
    json.dumps(study, allow_nan=False)
    assert [result["horizon_sec"] for result in study.values()] == [4.0, 4.0, 4.0, 2.5]
    assert study["shorter_horizon_2p5s_experimental"]["nominal_trajectory_horizon_sec"] == 2.4
    assert len({result["config_version"] for result in study.values()}) == 4
    for variant in study.values():
        assert variant["evaluation"]["sim_duration_sec"] == 9.0
        assert variant["evaluation"]["total_steps"] == 451
        assert variant["progress_m"] > 0.0
        assert variant["collision_count"] == 0
        assert variant["velocity_estimate_count"] > 0
        assert not variant["unnecessary_termination"]
    assert before == [hashlib.sha256(path.read_bytes()).hexdigest() for path in frozen]


def test_ui_payload_preview_pause_single_step_and_replay_export():
    sim = ClosedLoopSimulator(get_phase05_scenario(_STRAIGHT))
    sim.pause()
    assert not sim.step().tick.run_physics
    sim.set_speed_multiplier(2.0)
    step = sim.single_step()
    assert step.snapshot.paused and step.snapshot.sim_time_sec == 0.02
    data = sim.get_ui_state_payload()
    assert {
        "stream_kind", "simulation_run_id", "scenario_id", "simulation_mode", "execution_policy", "seed", "step_index",
        "sim_time_sec", "wall_time_sec", "real_time_factor", "outcome", "lighting_preset", "paused", "ego_true",
        "ego_observed", "actors", "timestamps", "vehicle_parameters", "road_preview", "ego_trail_xy", "perception_summary",
        "planning_summary", "control_summary", "min_clearance_m", "deadline_misses", "collision_count", "recent_events",
        "total_recorded_frames",
    } <= data.keys()
    json.dumps(data, allow_nan=False)
    assert data["total_recorded_frames"] == 2
    assert data["control_summary"]["simulation_only"]
    assert data["planning_summary"]["selected_trajectory_xy"]
    rgb, overlay = sim.render_front_camera_rgb()
    assert rgb.shape == overlay.shape == (480, 640, 3)
    assert rgb.dtype == overlay.dtype == np.uint8
    assert not np.array_equal(rgb, overlay)
    record = sim.export_replay_record(config_sha256="a" * 64, phase04_config_sha256="b" * 64, model_revisions={"mock": "1"})
    assert record.metadata.config_sha256 == "a" * 64
    assert record.metadata.model_revisions["mock"] == "1"
    assert record.integrity_sha256 == record.compute_integrity_sha256()
    assert [f.step_index for f in record.frames] == [0, 1]
    assert sim.reset(seed=11).step_index == 0
    assert sim.get_ui_state_payload()["seed"] == 11
