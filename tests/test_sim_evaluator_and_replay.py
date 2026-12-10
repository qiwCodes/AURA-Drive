"""Unit tests for Phase 05 Independent Ground-Truth Evaluator & Deterministic Replay System."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from simulation.evaluator import (
    ExecutedTickRecord,
    IndependentGroundTruthEvaluator,
    compute_polygon_distance_m,
    oriented_box_corners,
)
from simulation.replay import (
    ReplayPlaybackSession,
    ReplayStreamKind,
    SimulationReplayMetadata,
    SimulationReplayRecorder,
    load_replay,
    save_replay,
    verify_replay_determinism,
)
from simulation.scenarios.phase05_catalog import (
    PHASE05_DEV_SCENARIOS,
    PHASE05_MANDATORY_SCENARIOS,
    Phase05ScenarioSpec,
)
from simulation.world.road import RoadSpec, SyntheticRoadWorld, TrafficLightSpec
from src.contracts.simulation import (
    ComponentTimestampRecord,
    ExecutionPolicy,
    ObservedEgoState,
    SimActorSnapshot,
    SimulationMode,
    SimulationOutcomeCategory,
    SimVehicleState,
    VehicleParameters,
    WorldSnapshot,
)


def _ego(x: float, y: float = 0.0, yaw: float = 0.0, v: float = 8.0, t: float = 0.0, a: float = 0.0) -> SimVehicleState:
    return SimVehicleState(
        x_m=x, y_m=y, yaw_rad=yaw, speed_mps=v, accel_mps2=a,
        steering_angle_rad=0.0, steering_rate_rad_s=0.0, yaw_rate_rad_s=0.0, timestamp_sec=t,
    )


def test_independent_polygon_distance_exactness_and_overlap() -> None:
    box_a = oriented_box_corners(0.0, 0.0, 0.0, 4.0, 2.0)
    box_b = oriented_box_corners(5.0, 0.0, 0.0, 4.0, 2.0)
    assert compute_polygon_distance_m(box_a, box_b) == pytest.approx(1.0, abs=1e-9)

    box_overlap = oriented_box_corners(3.9, 0.0, 0.0, 4.0, 2.0)
    assert compute_polygon_distance_m(box_a, box_overlap) == 0.0

    # Rotated 90 degrees crosswise overlap
    box_rot = oriented_box_corners(1.5, 0.0, math.pi / 2.0, 4.0, 2.0)
    assert compute_polygon_distance_m(box_a, box_rot) == 0.0


def test_evaluator_detects_continuous_substep_collision_and_never_counts_pause_as_stop() -> None:
    scenario = Phase05ScenarioSpec(
        scenario_id="unit_unavoidable_test",
        suite="mandatory",
        category="unavoidable_collision",
        description="Unit unavoidable collision sanity test.",
        road=RoadSpec("unit_road", geometry_type="straight", length_m=100.0),
        duration_sec=1.0,
        target_speed_mps=10.0,
        expect_collision_unavoidable=True,
        expected_outcome="collision_expected_unavoidable",
    )
    road = SyntheticRoadWorld(scenario.road)
    evaluator = IndependentGroundTruthEvaluator(VehicleParameters())

    # Ego leaps across a thin barrier in a single 0.1 s step — continuous 0.01 s sub-stepping MUST catch it!
    barrier = SimActorSnapshot("bar_1", "barrier", 10.0, 0.0, 0.0, 0.0, 0.0, 0.5, 2.0, 1.0, 0.0, is_static=True)
    ticks = [
        ExecutedTickRecord(0, 0.0, 0.0, _ego(4.0, v=15.0, t=0.0), (barrier,)),
        ExecutedTickRecord(1, 0.1, 0.1, _ego(16.0, v=15.0, t=0.1), (barrier,)),
    ]
    report = evaluator.evaluate(
        scenario=scenario,
        road=road,
        ticks=ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={"nominal_max_collisions": 0},
    )
    assert report.outcome is SimulationOutcomeCategory.COLLISION
    assert report.collision_count == 1
    assert report.first_collision_time_sec is not None
    assert 0.0 < report.first_collision_time_sec < 0.1
    assert report.threshold_check is not None
    assert report.threshold_check.passed is True  # sanity check expects collision detection!

    # Now verify simulator pause is NEVER classified as PHYSICAL_STANDSTILL
    stop_scenario = replace(
        scenario,
        scenario_id="unit_pause_vs_stop",
        category="nominal",
        expect_collision_unavoidable=False,
        expected_outcome="physical_standstill",
    )
    paused_ticks = [
        ExecutedTickRecord(0, 0.0, 0.0, _ego(4.0, v=0.0, t=0.0), (), paused=True, termination_reason="simulator_paused"),
        ExecutedTickRecord(0, 0.0, 0.0, _ego(4.0, v=0.0, t=0.0), (), paused=True, termination_reason="simulator_paused"),
    ]
    paused_report = evaluator.evaluate(
        scenario=stop_scenario,
        road=road,
        ticks=paused_ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={"nominal_max_collisions": 0},
    )
    assert paused_report.outcome is SimulationOutcomeCategory.SIMULATOR_PAUSED
    assert paused_report.physical_standstill_reached is False
    assert paused_report.threshold_check is not None
    assert paused_report.threshold_check.passed is False


def test_evaluator_detects_red_light_lane_and_unknown_violations() -> None:
    road_spec = RoadSpec(
        "unit_rl",
        geometry_type="straight",
        length_m=120.0,
        corridor_half_width_m=2.5,
        traffic_light=TrafficLightSpec(stop_line_s_m=20.0, initial_state="red"),
        unknown_regions_xy=(((30.0, -2.0), (35.0, -2.0), (35.0, 2.0), (30.0, 2.0)),),
    )
    scenario = Phase05ScenarioSpec(
        scenario_id="unit_violations",
        suite="mandatory",
        category="nominal",
        description="Violation checks.",
        road=road_spec,
        duration_sec=2.0,
        target_speed_mps=10.0,
        min_expected_progress_m=10.0,
    )
    road = SyntheticRoadWorld(road_spec)
    evaluator = IndependentGroundTruthEvaluator(VehicleParameters())
    ticks = [
        ExecutedTickRecord(0, 0.0, 0.0, _ego(15.0, y=0.0, v=10.0, t=0.0), (), "red", 20.0),
        ExecutedTickRecord(1, 0.5, 0.5, _ego(22.0, y=2.1, v=10.0, t=0.5), (), "red", 20.0),
        ExecutedTickRecord(2, 1.0, 0.5, _ego(32.0, y=0.0, v=10.0, t=1.0), (), "red", 20.0),
    ]
    rep = evaluator.evaluate(
        scenario=scenario,
        road=road,
        ticks=ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={"nominal_max_collisions": 0, "nominal_max_lane_boundary_violations": 0, "nominal_max_unknown_space_violations": 0},
    )
    assert rep.red_light_violation is True
    assert rep.lane_boundary_violation_count >= 1
    assert rep.unknown_space_violation_count >= 1
    assert rep.threshold_check is not None
    assert rep.threshold_check.passed is False


def test_replay_save_load_integrity_determinism_and_passive_isolation(tmp_path: Path) -> None:
    sc = PHASE05_DEV_SCENARIOS[0]
    meta = SimulationReplayMetadata(
        simulation_run_id="run_test_01",
        scenario_id=sc.scenario_id,
        scenario_suite=sc.suite,
        scenario_category=sc.category,
        scenario_manifest=sc.to_manifest_dict(),
        seed=42,
        execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME.value,
        simulation_mode=SimulationMode.SIM_ORACLE.value,
        config_version="phase05-sim-v1.0",
        config_sha256="abc123",
        phase04_config_sha256="d83eefd04403529db0361cf14c6fa5a61048b1421da3498bbf17426ef5a9d2d4",
        model_revisions={"phase01_unet": "b3f3aa45"},
        vehicle_parameters=VehicleParameters().to_dict(),
        primary_lateral_controller="stanley",
        primary_longitudinal_controller="pid",
        created_utc=ReplayPlaybackSession.utc_now_iso(),
    )

    def _build_record(wall_offset: float) -> object:
        rec = SimulationReplayRecorder(meta)
        for i in range(5):
            t = round(i * 0.02, 4)
            ego = _ego(2.0 + 8.0 * t, t=t)
            obs = ObservedEgoState(ego.x_m, ego.y_m, ego.yaw_rad, ego.speed_mps, 0.0, 0.0, t, t, True)
            snap = WorldSnapshot(
                simulation_run_id="run_test_01",
                scenario_id=sc.scenario_id,
                step_index=i,
                sim_time_sec=t,
                wall_time_sec=t + wall_offset,
                seed=42,
                execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
                simulation_mode=SimulationMode.SIM_ORACLE,
                ego_true=ego,
                ego_observed=obs,
                actors=(),
                traffic_light_state=None,
                stop_line_s_m=None,
                timestamps=ComponentTimestampRecord(physics_t_sec=t, wall_clock_elapsed_sec=t + wall_offset),
                paused=False,
                outcome=SimulationOutcomeCategory.RUNNING,
            )
            rec.record_frame(
                snap,
                dt_sec=0.02,
                planning_summary={"selected_candidate_id": "cand_0"},
                control_summary={"target_accel_mps2": 0.0, "target_steering_rad": 0.01},
            )
        return rec.finalize(
            outcome=SimulationOutcomeCategory.COMPLETED_COLLISION_FREE.value,
            termination_reason="completed_collision_free",
            evaluation_summary={"collision_count": 0},
            performance_summary={"mean_tick_ms": 0.5 + wall_offset},
        )

    rec_a = _build_record(0.001)
    rec_b = _build_record(0.050)
    det = verify_replay_determinism(rec_a, rec_b)
    assert det.exact_match is True
    assert det.frames_compared == 5

    # Save JSON + GZ and reload with integrity verification
    p_json = save_replay(tmp_path / "run_a.json", rec_a)
    p_gz = save_replay(tmp_path / "run_a.json.gz", rec_a)
    loaded_json = load_replay(p_json)
    loaded_gz = load_replay(p_gz)
    assert verify_replay_determinism(rec_a, loaded_json).exact_match is True
    assert verify_replay_determinism(rec_a, loaded_gz).exact_match is True

    # Tampered replay must fail integrity verification
    tampered_data = json.loads(p_json.read_text(encoding="utf-8"))
    tampered_data["frames"][0]["ego_true"]["x_m"] = 999.0
    p_bad = tmp_path / "tampered.json"
    p_bad.write_text(json.dumps(tampered_data), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_replay(p_bad)

    # Playback cursor & strict control isolation
    session = ReplayPlaybackSession(loaded_json, stream_kind=ReplayStreamKind.RECORDED_SIMULATION_REPLAY)
    assert session.is_closed_loop_control_allowed() is False
    with pytest.raises(RuntimeError, match="CANNOT drive closed-loop"):
        session.assert_not_for_closed_loop_control()
    assert session.seek_time(0.06).step_index == 3
    assert session.step_backward(1).step_index == 2
    assert session.step_forward(2).step_index == 4


def test_r510_subtick_adaptive_collision_and_exact_clearance() -> None:
    """R-510 P1-1 & P2-2: Catch 0.003 s sub-tick contact between 0.01 s samples & exact clearance."""
    vp = VehicleParameters()  # length=4.5, width=1.9
    evaluator = IndependentGroundTruthEvaluator(vp)
    road_spec = RoadSpec("subtick_road", geometry_type="straight", length_m=120.0)
    road = SyntheticRoadWorld(road_spec)
    scenario = Phase05ScenarioSpec(
        scenario_id="r510_subtick_contact",
        suite="mandatory",
        category="nominal",
        description="Sub-tick 0.003 s grazing overlap between two 5 m/s vehicles.",
        road=road_spec,
        duration_sec=0.02,
        target_speed_mps=5.0,
        min_expected_progress_m=0.0,
    )
    # Ego (L=vp.length_m, W=vp.width_m, yaw=0) moves +x at 5 m/s from x=0:
    # front-left corner is (half_L + 5t, half_W).
    # Actor (L=4.5, W=1.9, yaw=0) moves +y at 5 m/s so its rear-right corner is (half_L + 0.01, half_W - 0.025 + 5t).
    # At t=0.000: ego x_max = half_L < half_L + 0.01 (clear by 0.010 m).
    # At t=0.003: ego x_max = half_L + 0.015 > half_L + 0.010 AND actor y_min = half_W - 0.010 < half_W (OVERLAP!).
    # At t=0.010: actor y_min = half_W + 0.025 > half_W (clear by 0.025 m).
    # At t=0.020: actor y_min = half_W + 0.075 > half_W (clear by 0.075 m).
    act_len, act_wid = 4.5, 1.9
    ax = 0.5 * vp.length_m + 0.01 + 0.5 * act_len
    ay0 = 0.5 * vp.width_m - 0.025 + 0.5 * act_wid
    actor_t0 = SimActorSnapshot("cross_car", "car", ax, ay0, 0.0, 0.0, 5.0, act_len, act_wid, 1.5, 0.0)
    actor_t1 = SimActorSnapshot("cross_car", "car", ax, ay0 + 5.0 * 0.02, 0.0, 0.0, 5.0, act_len, act_wid, 1.5, 0.02)
    ticks = [
        ExecutedTickRecord(0, 0.0, 0.0, _ego(0.0, 0.0, 0.0, v=5.0, t=0.0), (actor_t0,)),
        ExecutedTickRecord(1, 0.02, 0.02, _ego(0.10, 0.0, 0.0, v=5.0, t=0.02), (actor_t1,)),
    ]
    rep = evaluator.evaluate(
        scenario=scenario,
        road=road,
        ticks=ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={"nominal_max_collisions": 0},
    )
    assert rep.collision_count == 1
    assert rep.outcome is SimulationOutcomeCategory.COLLISION
    assert rep.first_collision_time_sec is not None
    assert 0.0019 <= rep.first_collision_time_sec <= 0.0051
    assert rep.threshold_check is not None and rep.threshold_check.passed is False

    # Exact polygon clearance must never store the broad-phase bounding-circle lower bound (P2-2).
    far_actor = SimActorSnapshot("far_car", "car", 39.85, 0.0, 0.0, 0.0, 0.0, 4.4, 1.8, 1.5, 0.0, is_static=True)
    far_ticks = [
        ExecutedTickRecord(0, 0.0, 0.0, _ego(0.0, 0.0, 0.0, v=0.0, t=0.0), (far_actor,)),
        ExecutedTickRecord(1, 0.02, 0.02, _ego(0.0, 0.0, 0.0, v=0.0, t=0.02), (far_actor,)),
    ]
    far_rep = evaluator.evaluate(
        scenario=scenario,
        road=road,
        ticks=far_ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={"nominal_max_collisions": 0},
    )
    assert far_rep.min_clearance_m == pytest.approx(35.400, abs=1e-9)

    # R-511 P1-1: Catch ultra-brief 40 us overlap (2.970 -> 3.010 ms) at 5 m/s where endpoints & 100 us grid are clear!
    # At t=0: ego x_max = half_L; actor x_min = half_L + 5*0.00297 = half_L + 0.01485.
    # Actor moves +y at 5 m/s: y_min(t) = half_W - 5*0.00301 + 5*t = half_W - 0.01505 + 5*t.
    # Overlap occurs STRICTLY for t in [0.002970, 0.003010] (40 microseconds)!
    ax_u = 0.5 * vp.length_m + 0.01485 + 0.5 * act_len
    ay0_u = 0.5 * vp.width_m - 0.01505 + 0.5 * act_wid
    act_u0 = SimActorSnapshot("micro_car", "car", ax_u, ay0_u, 0.0, 0.0, 5.0, act_len, act_wid, 1.5, 0.0)
    act_u1 = SimActorSnapshot("micro_car", "car", ax_u, ay0_u + 5.0 * 0.02, 0.0, 0.0, 5.0, act_len, act_wid, 1.5, 0.02)
    micro_ticks = [
        ExecutedTickRecord(0, 0.0, 0.0, _ego(0.0, 0.0, 0.0, v=5.0, t=0.0), (act_u0,)),
        ExecutedTickRecord(1, 0.02, 0.02, _ego(0.10, 0.0, 0.0, v=5.0, t=0.02), (act_u1,)),
    ]
    micro_rep = evaluator.evaluate(
        scenario=scenario,
        road=road,
        ticks=micro_ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={"nominal_max_collisions": 0},
    )
    assert micro_rep.collision_count == 1
    assert micro_rep.first_collision_time_sec is not None
    assert 0.0029 <= micro_rep.first_collision_time_sec <= 0.0031
    assert micro_rep.threshold_check is not None and micro_rep.threshold_check.passed is False

    # R-512 P1-1: Rotating vehicle contacting at ~8 ms (separated at t=0!) must pinpoint ~8 ms with actual overlap at recorded pose!
    # Ego translates +x at 5 m/s while yawing slightly (0.0 -> 0.0004 rad over 0.02 s); actor placed so contact occurs around t=0.008 s.
    rot_actor_x = 0.5 * vp.length_m + 0.04 + 0.5 * act_len
    rot_act0 = SimActorSnapshot("rot_target", "car", rot_actor_x, 0.0, 0.0, 0.0, 0.0, act_len, act_wid, 1.5, 0.0, is_static=True)
    rot_ticks = [
        ExecutedTickRecord(0, 0.0, 0.0, _ego(0.0, 0.0, 0.0, v=5.0, t=0.0), (rot_act0,)),
        ExecutedTickRecord(1, 0.02, 0.02, _ego(0.10, 0.0, 0.0004, v=5.0, t=0.02), (rot_act0,)),
    ]
    rot_rep = evaluator.evaluate(
        scenario=scenario,
        road=road,
        ticks=rot_ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={"nominal_max_collisions": 0},
    )
    assert rot_rep.collision_count == 1
    assert rot_rep.first_collision_time_sec is not None
    assert 0.0075 <= rot_rep.first_collision_time_sec <= 0.0085
    ev0 = rot_rep.collision_events[0]
    ep_rec = oriented_box_corners(ev0.ego_x_m, ev0.ego_y_m, ev0.ego_yaw_rad, vp.length_m, vp.width_m)
    ap_rec = oriented_box_corners(ev0.actor_x_m, ev0.actor_y_m, 0.0, act_len, act_wid)
    assert compute_polygon_distance_m(ep_rec, ap_rec) <= 1e-9

    # R-513 P1-1: Two contacts in one tick (later actor listed first) -> chronological earliest first + exact unrounded serialized pose!
    late_act = SimActorSnapshot("actor_late_12ms", "car", 0.5 * vp.length_m + 0.06 + 0.5 * act_len, 0.0, 0.0, 0.0, 0.0, act_len, act_wid, 1.5, 0.0, is_static=True)
    early_act = SimActorSnapshot("actor_early_8ms", "car", rot_actor_x, 0.0, 0.0, 0.0, 0.0, act_len, act_wid, 1.5, 0.0, is_static=True)
    two_ticks = [
        ExecutedTickRecord(0, 0.0, 0.0, _ego(0.0, 0.0, 0.0, v=5.0, t=0.0), (late_act, early_act)),
        ExecutedTickRecord(1, 0.02, 0.02, _ego(0.10, 0.0, 0.0004, v=5.0, t=0.02), (late_act, early_act)),
    ]
    two_rep = evaluator.evaluate(
        scenario=scenario, road=road, ticks=two_ticks, simulation_mode=SimulationMode.SIM_ORACLE, seed=42
    )
    assert two_rep.collision_count == 2
    assert two_rep.collision_events[0].actor_id == "actor_early_8ms"
    assert two_rep.first_collision_time_sec is not None and two_rep.first_collision_time_sec < 0.009
    ser0 = two_rep.to_dict()["collision_events"][0]
    ep_ser = oriented_box_corners(ser0["ego_x_m"], ser0["ego_y_m"], ser0["ego_yaw_rad"], vp.length_m, vp.width_m)
    ap_ser = oriented_box_corners(ser0["actor_x_m"], ser0["actor_y_m"], 0.0, act_len, act_wid)
    assert compute_polygon_distance_m(ep_ser, ap_ser) <= 1e-9


def test_r510_red_light_crossing_at_20ms_cadence() -> None:
    """R-510 P1-2: Catch red-light bumper crossing from 9.90 m to 10.70 m in 0.10 m steps at 20 ms."""
    vp = VehicleParameters()  # half_length = 2.25 m
    evaluator = IndependentGroundTruthEvaluator(vp)
    road_spec = RoadSpec(
        "rl_20ms",
        geometry_type="straight",
        length_m=100.0,
        traffic_light=TrafficLightSpec(stop_line_s_m=10.0, initial_state="red"),
    )
    road = SyntheticRoadWorld(road_spec)
    scenario = Phase05ScenarioSpec(
        scenario_id="r510_red_light_20ms",
        suite="mandatory",
        category="nominal",
        description="Red light crossing at 0.02 s physics cadence.",
        road=road_spec,
        duration_sec=0.16,
        target_speed_mps=5.0,
        min_expected_progress_m=0.0,
    )
    half_len = 0.5 * vp.length_m
    ticks = []
    for idx in range(9):
        bumper_s = 9.90 + 0.10 * idx
        t = round(idx * 0.02, 4)
        ticks.append(
            ExecutedTickRecord(
                idx,
                t,
                t,
                _ego(bumper_s - half_len, 0.0, 0.0, v=5.0, t=t),
                (),
                traffic_light_state="red",
                stop_line_s_m=10.0,
            )
        )
    rep = evaluator.evaluate(
        scenario=scenario,
        road=road,
        ticks=ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={"nominal_max_collisions": 0},
    )
    assert rep.red_light_violation is True
    assert rep.threshold_check is not None and rep.threshold_check.passed is False

    # Stopping cleanly before stop_line_s_m + 0.40 m must NOT trigger a violation.
    safe_ticks = [
        ExecutedTickRecord(0, 0.0, 0.0, _ego(8.0 - half_len, 0.0, 0.0, v=2.0, t=0.0), (), "red", 10.0),
        ExecutedTickRecord(1, 0.02, 0.02, _ego(9.95 - half_len, 0.0, 0.0, v=0.0, t=0.02), (), "red", 10.0),
    ]
    safe_rep = evaluator.evaluate(
        scenario=scenario,
        road=road,
        ticks=safe_ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={"nominal_max_collisions": 0},
    )
    assert safe_rep.red_light_violation is False

    # R-511 P1-2: Bumper crosses stop_boundary (10.40 m) at t=10 ms while light is RED, then light turns GREEN at t=15 ms!
    road_mid_red = SyntheticRoadWorld(
        RoadSpec(
            "rl_mid_red",
            geometry_type="straight",
            length_m=100.0,
            traffic_light=TrafficLightSpec(stop_line_s_m=10.0, initial_state="red", change_at_sec=0.015, state_after_change="green"),
        )
    )
    mid_ticks = [
        ExecutedTickRecord(0, 0.0, 0.0, _ego(10.30 - half_len, 0.0, 0.0, v=10.0, t=0.0), (), "red", 10.0),
        ExecutedTickRecord(1, 0.02, 0.02, _ego(10.50 - half_len, 0.0, 0.0, v=10.0, t=0.02), (), "green", 10.0),
    ]
    mid_rep = evaluator.evaluate(
        scenario=replace(scenario, road=road_mid_red.spec),
        road=road_mid_red,
        ticks=mid_ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={"nominal_max_collisions": 0},
    )
    assert mid_rep.red_light_violation is True
    assert mid_rep.threshold_check is not None and mid_rep.threshold_check.passed is False

    # Control: if light turned GREEN at t=5 ms BEFORE crossing at t=10 ms, NOT a violation!
    road_early_green = SyntheticRoadWorld(
        RoadSpec(
            "rl_early_green",
            geometry_type="straight",
            length_m=100.0,
            traffic_light=TrafficLightSpec(stop_line_s_m=10.0, initial_state="red", change_at_sec=0.005, state_after_change="green"),
        )
    )
    ok_green_rep = evaluator.evaluate(
        scenario=replace(scenario, road=road_early_green.spec),
        road=road_early_green,
        ticks=mid_ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={"nominal_max_collisions": 0},
    )
    assert ok_green_rep.red_light_violation is False


def test_r510_nominal_speed_rmse_and_progress_ratio_thresholds() -> None:
    """R-510 P1-3: Frozen nominal speed_rmse <= 0.85 m/s and progress_ratio >= 0.85 must be enforced."""
    evaluator = IndependentGroundTruthEvaluator(VehicleParameters())
    road_spec = RoadSpec("nom_thresh_road", geometry_type="straight", length_m=120.0)
    road = SyntheticRoadWorld(road_spec)
    scenario = Phase05ScenarioSpec(
        scenario_id="r510_nom_speed_gate",
        suite="mandatory",
        category="nominal",
        description="Nominal speed RMSE and progress ratio gate verification.",
        road=road_spec,
        duration_sec=4.0,
        target_speed_mps=10.0,
        min_expected_progress_m=0.0,
    )
    ticks = [
        ExecutedTickRecord(i, round(i * 0.5, 3), round(i * 0.5, 3), _ego(2.5 * i, 0.0, 0.0, v=5.0, t=round(i * 0.5, 3)), ())
        for i in range(9)  # 4.0 s at 5.0 m/s -> 20.0 m progress (18.2% of 110 m target), speed RMSE = 5.0 m/s
    ]
    rep = evaluator.evaluate(
        scenario=scenario,
        road=road,
        ticks=ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={
            "nominal_max_collisions": 0,
            "nominal_max_cross_track_rmse_m": 0.35,
            "nominal_max_speed_rmse_mps": 0.85,
            "nominal_min_progress_ratio": 0.85,
        },
    )
    assert rep.speed_rmse_mps == pytest.approx(5.0, abs=1e-6)
    assert rep.threshold_check is not None
    assert rep.threshold_check.passed is False
    assert rep.threshold_check.checks["progress_met"] is True
    assert rep.threshold_check.checks["speed_rmse_within_threshold"] is False
    assert rep.threshold_check.checks["progress_ratio_within_threshold"] is False
    joined = " | ".join(rep.threshold_check.failure_reasons).lower()
    assert "speed" in joined
    assert "completion ratio" in joined

    # R-511 P1-3: Nominal standstill scenario (min_expected_progress_m=14.0) stopping short at 7.225 m (ratio=0.5161 < 0.85) MUST FAIL!
    standstill_nom = Phase05ScenarioSpec(
        scenario_id="r511_nom_standstill_short",
        suite="mandatory",
        category="nominal",
        description="Nominal standstill stopping far short of target progress.",
        road=road_spec,
        duration_sec=10.0,
        target_speed_mps=9.0,
        min_expected_progress_m=14.0,
        expected_outcome="physical_standstill",
    )
    short_ticks = [
        ExecutedTickRecord(0, 0.0, 0.0, _ego(0.0, 0.0, 0.0, v=9.0, t=0.0), ()),
        ExecutedTickRecord(1, 1.0, 1.0, _ego(7.225, 0.0, 0.0, v=0.0, t=1.0), ()),
        ExecutedTickRecord(2, 2.0, 1.0, _ego(7.225, 0.0, 0.0, v=0.0, t=2.0), ()),
    ]
    short_rep = evaluator.evaluate(
        scenario=standstill_nom,
        road=road,
        ticks=short_ticks,
        simulation_mode=SimulationMode.SIM_ORACLE,
        seed=42,
        frozen_thresholds={
            "nominal_max_collisions": 0,
            "nominal_max_cross_track_rmse_m": 0.35,
            "nominal_max_speed_rmse_mps": 99.0,
            "nominal_min_progress_ratio": 0.85,
        },
    )
    assert short_rep.route_completion_ratio == pytest.approx(7.225 / 14.0, abs=1e-4)
    assert short_rep.threshold_check is not None
    assert short_rep.threshold_check.checks["progress_ratio_within_threshold"] is False
    assert short_rep.threshold_check.passed is False


def test_r510_replay_pre_coercion_type_tampering_rejected(tmp_path: Path) -> None:
    """R-510 P2-1: Changing numeric JSON fields to string equivalents must fail SHA-256 & schema check."""
    sc = PHASE05_DEV_SCENARIOS[0]
    meta = SimulationReplayMetadata(
        simulation_run_id="run_type_check",
        scenario_id=sc.scenario_id,
        scenario_suite=sc.suite,
        scenario_category=sc.category,
        scenario_manifest=sc.to_manifest_dict(),
        seed=42,
        execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME.value,
        simulation_mode=SimulationMode.SIM_ORACLE.value,
        config_version="phase05-sim-v1.0",
        config_sha256="abc123",
        phase04_config_sha256="d83eefd04403529db0361cf14c6fa5a61048b1421da3498bbf17426ef5a9d2d4",
        model_revisions={"phase01_unet": "b3f3aa45"},
        vehicle_parameters=VehicleParameters().to_dict(),
        primary_lateral_controller="stanley",
        primary_longitudinal_controller="pid",
        created_utc=ReplayPlaybackSession.utc_now_iso(),
    )
    rec = SimulationReplayRecorder(meta)
    ego = _ego(2.0, t=0.0)
    snap = WorldSnapshot(
        simulation_run_id="run_type_check",
        scenario_id=sc.scenario_id,
        step_index=0,
        sim_time_sec=0.0,
        wall_time_sec=0.0,
        seed=42,
        execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
        simulation_mode=SimulationMode.SIM_ORACLE,
        ego_true=ego,
        ego_observed=ObservedEgoState(2.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, True),
        actors=(),
        traffic_light_state=None,
        stop_line_s_m=None,
        timestamps=ComponentTimestampRecord(physics_t_sec=0.0, wall_clock_elapsed_sec=0.0),
        paused=False,
        outcome=SimulationOutcomeCategory.RUNNING,
    )
    rec.record_frame(snap, dt_sec=0.02, planning_summary={}, control_summary={})
    sealed = rec.finalize(
        outcome=SimulationOutcomeCategory.COMPLETED_COLLISION_FREE.value,
        termination_reason="completed_collision_free",
        evaluation_summary={},
        performance_summary={},
    )
    p = save_replay(tmp_path / "valid.json", sealed)
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw["metadata"]["seed"] = "42"
    p_str_seed = tmp_path / "str_seed.json"
    p_str_seed.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_replay(p_str_seed)

    # R-511 P2-1: Even a RE-CHECKSUMMED replay with a JSON string inside nested ego_true.x_m MUST fail!
    import hashlib
    raw_nested = json.loads(p.read_text(encoding="utf-8"))
    raw_nested["frames"][0]["ego_true"]["x_m"] = "2.0"
    payload_for_hash = {k: v for k, v in raw_nested.items() if k != "integrity_sha256"}
    canonical = json.dumps(payload_for_hash, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    raw_nested["integrity_sha256"] = hashlib.sha256(canonical).hexdigest()
    p_nested_str = tmp_path / "nested_str_pose.json"
    p_nested_str.write_text(json.dumps(raw_nested), encoding="utf-8")
    with pytest.raises(ValueError, match="ego_true"):
        load_replay(p_nested_str)

    # R-512/R-513 P2-1: Every field type mutation AND missing keys ({} or dropped planner_t_sec) must fail!
    for label, mutator in (
        ("max_steer_rad", lambda d: d["metadata"]["vehicle_parameters"].__setitem__("max_steer_rad", "0.55")),
        ("yaw_rate_rad_s", lambda d: d["frames"][0]["ego_true"].__setitem__("yaw_rate_rad_s", "0.0")),
        ("source_timestamp_sec", lambda d: d["frames"][0]["ego_observed"].__setitem__("source_timestamp_sec", "0.0")),
        ("empty_vehicle_parameters", lambda d: d["metadata"].__setitem__("vehicle_parameters", {})),
        ("missing_planner_t_sec", lambda d: d["frames"][0]["timestamps"].pop("planner_t_sec", None)),
    ):
        raw_m = json.loads(p.read_text(encoding="utf-8"))
        mutator(raw_m)
        pay = {k: v for k, v in raw_m.items() if k != "integrity_sha256"}
        raw_m["integrity_sha256"] = hashlib.sha256(
            json.dumps(pay, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        pm = tmp_path / f"bad_{label}.json"
        pm.write_text(json.dumps(raw_m), encoding="utf-8")
        with pytest.raises(ValueError):
            load_replay(pm)
