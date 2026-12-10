"""Phase 05 software-simulation timing, state, and vehicle dynamics."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError, fields, replace
from fractions import Fraction

import numpy as np
import pytest

import simulation.core.clock as clock_module
from simulation.core import EgoLocalizationConfig, LightweightKinematicBackend, SimulationClock, SimulationClockConfig, SimulatorBackend
from simulation.dynamics import KinematicBicycleModel, KinematicVehicleModel, SimpleReferenceKinematicModel, run_vehicle_model_validation
from src.contracts import (
    PLANNING_SCHEMA_VERSION,
    SCHEMA_VERSION,
    SIMULATION_ONLY_STAMP,
    SIMULATION_SCHEMA_VERSION,
    SPATIAL_SCHEMA_VERSION,
    ComponentTimestampRecord,
    ExecutionPolicy,
    ObservedEgoState,
    SimActorSnapshot,
    SimControlCommand,
    SimEgoState,
    SimulationMode,
    SimulationOutcomeCategory,
    SimVehicleState,
    VehicleDimensions,
    VehicleParameters,
    WorldSnapshot,
)

_STOPPED = SimVehicleState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
_ACTOR = SimActorSnapshot("lead", "car", 10.0, -1.0, 0.0, 2.0, 0.0, 4.5, 1.85, 1.5, 0.0)


def _command(accel: float = 0.0, steering: float = 0.0, stamp: float = 0.0) -> SimControlCommand:
    return SimControlCommand(accel, steering, stamp, None, "test_controller", "simulation", "default")


def test_world_snapshot_serializes_strict_json_and_freezes_nested_state() -> None:
    backend = LightweightKinematicBackend()
    actors = [_ACTOR]
    initial = backend.reset(actors=actors, traffic_light_state="red", stop_line_s_m=12.0, seed=np.int64(7))
    assert isinstance(initial, WorldSnapshot)
    actors.clear()
    backend.step_physics()
    backend.world.update_scene([], traffic_light_state="green")
    backend.world.record_component_timestamp("planner")
    assert initial.step_index == 0
    assert initial.actors == (_ACTOR,)
    assert initial.timestamps.planner_t_sec is None
    assert initial.traffic_light_state == "red"
    assert backend.get_world_snapshot().actors == ()
    with pytest.raises(FrozenInstanceError):
        initial.paused = True
    with pytest.raises(FrozenInstanceError):
        initial.ego_true.x_m = 10.0

    encoded = initial.to_json()
    assert encoded == json.dumps(initial.to_dict(), allow_nan=False)
    data = json.loads(encoded)
    assert data["schema_version"] == SIMULATION_SCHEMA_VERSION == "5.0.0"
    assert data["provenance"] == SIMULATION_ONLY_STAMP == "SIMULATION_ONLY_EXPERIMENTAL_RESEARCH"
    assert (SCHEMA_VERSION, SPATIAL_SCHEMA_VERSION, PLANNING_SCHEMA_VERSION) == ("2.0.0", "3.0.0", "4.0.0")
    assert data["execution_policy"] == "deterministic_sim_time"
    assert data["simulation_mode"] == "sim_oracle"
    assert data["outcome"] == "running"
    assert data["seed"] == 7
    assert data["stop_line_s_m"] == 12.0
    assert data["actors"][0]["actor_id"] == "lead"
    assert data["ego_true"]["timestamp_sec"] == data["ego_observed"]["source_timestamp_sec"] == 0.0
    assert data["ego_observed"]["is_ground_truth"] is True
    assert data["timestamps"]["perception_t_sec"] is None


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "negative-inf"])
def test_simulation_contracts_reject_nonfinite_numeric_fields(value: float) -> None:
    world = LightweightKinematicBackend().get_world_snapshot()
    examples = (
        VehicleParameters(), world.ego_true, world.ego_observed,
        replace(_command(1.0, 0.1), source_plan_timestamp_sec=0.0), _ACTOR,
        ComponentTimestampRecord(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), replace(world, stop_line_s_m=10.0),
    )
    for example in examples:
        for field in fields(example):
            if type(getattr(example, field.name)) in (float, int):
                with pytest.raises(ValueError, match=field.name):
                    replace(example, **{field.name: value})


@pytest.mark.parametrize("unsafe_value", [False, 0, 1, "true", None])
def test_simulation_only_command_requires_the_literal_true(unsafe_value: object) -> None:
    with pytest.raises(ValueError, match="simulation_only must be True"):
        replace(_command(), simulation_only=unsafe_value)


def test_contracts_validate_si_ranges_causality_and_planning_adapters() -> None:
    snapshot = LightweightKinematicBackend().get_world_snapshot()
    params = VehicleParameters()
    true = replace(_STOPPED, x_m=3.0, speed_mps=4.0, accel_mps2=1.5, yaw_rate_rad_s=0.2, timestamp_sec=0.3)
    observed = replace(snapshot.ego_observed, x_m=2.0, speed_mps=4.0, timestamp_sec=0.3, source_timestamp_sec=0.2,
                       position_noise_std_m=0.1, is_ground_truth=False)
    assert true.to_sim_ego_state() == SimEgoState(3.0, 0.0, 0.0, 4.0, 1.5, 0.2, 0.3)
    assert observed.to_sim_ego_state() == SimEgoState(2.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.3)
    dims = params.to_vehicle_dimensions()
    assert isinstance(dims, VehicleDimensions)
    assert (dims.length_m, dims.width_m, dims.wheelbase_m) == (params.length_m, params.width_m, params.wheelbase_m)
    tangent = math.tan(params.max_steer_rad)
    assert dims.max_curvature_rad_per_m == pytest.approx(tangent / math.hypot(1, tangent / 2) / params.wheelbase_m)

    invalid_fields = (
        (params, "length_m", 0.0), (params, "wheelbase_m", 5.0), (params, "max_steer_rad", math.pi / 2),
        (params, "max_steer_rate_rad_s", 0.0), (params, "max_speed_mps", -1.0),
        (params, "steering_tau_sec", -0.1), (params, "accel_delay_sec", -0.1),
        (params, "is_synthetic_simulator_parameter", 1),
        (true, "speed_mps", -0.01), (true, "timestamp_sec", -0.01), (true, "x_m", 10**1000),
        (true, "coordinate_frame", "other"), (observed, "source_timestamp_sec", 0.4),
        (observed, "position_noise_std_m", -0.1), (observed, "coordinate_frame", "other"),
        (_command(), "source_plan_timestamp_sec", 0.1), (_command(), "controller_name", " "),
        (_ACTOR, "height_m", 0.0), (_ACTOR, "actor_id", ""), (snapshot.timestamps, "render_t_sec", -1.0),
        (snapshot, "actors", ({},)), (snapshot, "ego_true", observed), (snapshot, "ego_observed", true),
        (snapshot, "timestamps", {}), (snapshot, "schema_version", "4.0.0"), (snapshot, "provenance", "other"),
        (snapshot, "paused", 0), (snapshot, "step_index", -1),
    )
    for example, name, value in invalid_fields:
        with pytest.raises(ValueError):
            replace(example, **{name: value})


@pytest.mark.parametrize("changes", [
    {"physics_dt_sec": 0.0}, {"sensor_hz": math.nan}, {"planner_hz": math.inf}, {"controller_hz": -50.0},
    {"render_hz": 0.0}, {"modeled_sensor_delay_sec": -0.01}, {"modeled_planner_delay_sec": math.inf},
    {"modeled_controller_delay_sec": math.nan}, {"speed_multiplier": 0.0}, {"seed": -42},
    {"execution_policy": "other"},
])
def test_clock_configuration_rejects_invalid_inputs(changes: dict) -> None:
    with pytest.raises(ValueError):
        SimulationClockConfig(**changes)


@pytest.mark.parametrize("delayed", [False, True])
def test_clock_exact_independent_release_schedule_for_10000_ticks(delayed: bool) -> None:
    config = SimulationClockConfig(sensor_hz=7.5, planner_hz=4.0, render_hz=60.0, modeled_sensor_delay_sec=0.035,
                                   modeled_planner_delay_sec=0.013, modeled_controller_delay_sec=0.025) if delayed else SimulationClockConfig()
    clock = SimulationClock(config)
    dt = Fraction(1, 50)
    schedules = (
        (config.sensor_hz, config.modeled_sensor_delay_sec), (config.planner_hz, config.modeled_planner_delay_sec),
        (config.controller_hz, config.modeled_controller_delay_sec), (config.render_hz, 0.0),
    )
    expected = []
    for hz, delay in schedules:
        rate, offset = Fraction(str(hz)), Fraction(str(delay))
        release_count = math.floor((200 - offset) * rate)
        expected.append({math.ceil((i / rate + offset) / dt) for i in range(1, release_count + 1)})
    for i in range(1, 10_001):
        tick = clock.step()
        assert tick.step_index == i
        assert tick.sim_time_sec == float(dt * i)
        assert tick.run_physics and tick.dt_sec == 0.02
        assert (tick.run_sensor, tick.run_planner, tick.run_controller, tick.run_render) == tuple(i in s for s in expected)
    assert clock.sim_time_sec == 200.0


def test_clock_pause_single_step_and_all_seeded_streams_reset() -> None:
    clock = SimulationClock(SimulationClockConfig(seed=19))

    def streams() -> tuple[bytes, ...]:
        return tuple(rng.random(10).tobytes() for rng in (clock.physics_rng, clock.sensor_rng, clock.world_rng, clock.render_rng))

    seeded = streams()
    assert len(set(seeded)) == 4
    clock.pause()
    paused = clock.step()
    assert clock.is_paused and paused.step_index == 0
    assert paused.sim_time_sec == paused.dt_sec == paused.real_time_factor == 0.0
    assert not any((paused.run_physics, paused.run_sensor, paused.run_planner, paused.run_controller, paused.run_render))
    assert clock.step_once().step_index == 1
    assert clock.step().step_index == 1
    clock.resume()
    assert not clock.is_paused and clock.step().step_index == 2
    clock.reset(seed=20)
    assert clock.seed == 20 and streams() != seeded
    clock.pause()
    clock.reset()
    assert clock.seed == 19 and clock.sim_time_sec == 0.0 and not clock.is_paused
    assert streams() == seeded


def test_wall_clock_pacing_speed_multiplier_lateness_and_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 10.0
    slept = []

    def perf_counter() -> float:
        return now

    def sleep(seconds: float) -> None:
        nonlocal now
        slept.append(seconds)
        now += seconds

    monkeypatch.setattr(clock_module, "perf_counter", perf_counter)
    monkeypatch.setattr(clock_module, "sleep", sleep)
    clock = SimulationClock(SimulationClockConfig(execution_policy=ExecutionPolicy.WALL_CLOCK_PACED, speed_multiplier=2.0))
    tick = clock.step()
    assert slept == pytest.approx([0.01])
    assert tick.sim_time_sec == 0.02
    assert tick.wall_elapsed_sec == pytest.approx(0.01)
    assert tick.real_time_factor == pytest.approx(2.0)

    now += 0.03
    late = clock.step()
    assert len(slept) == 1
    assert late.sim_time_sec == 0.04
    assert late.wall_elapsed_sec == pytest.approx(0.04)
    clock.pause()
    now += 2.0
    paused = clock.step()
    assert paused.sim_time_sec == late.sim_time_sec
    assert clock.step_once().sim_time_sec == 0.06 and len(slept) == 1
    clock.resume()
    resumed = clock.step()
    assert slept == pytest.approx([0.01, 0.01])
    assert resumed.sim_time_sec == 0.08
    assert resumed.real_time_factor == pytest.approx(0.08 / 2.05)

    deterministic = SimulationClock(SimulationClockConfig(speed_multiplier=0.5))
    now += 0.5
    tick = deterministic.step()
    assert len(slept) == 2
    assert tick.sim_time_sec == 0.02 and tick.wall_elapsed_sec == pytest.approx(0.5)
    assert tick.real_time_factor == pytest.approx(0.04)


def test_render_frequency_and_rng_use_leave_physics_and_ego_bit_identical() -> None:
    def rollout(render_hz: float) -> tuple[list[tuple[str, str]], list[float], int]:
        backend = LightweightKinematicBackend(
            SimulationClockConfig(render_hz=render_hz),
            localization_config=EgoLocalizationConfig(False, 0.2, 0.02, 0.1, 0.055),
        )
        backend.reset(seed=27, initial_ego_state=replace(_STOPPED, speed_mps=3.0))
        trajectory, sensor_samples = [], []
        renders = 0
        for _ in range(250):
            accel, steer = backend.clock.physics_rng.normal(0.0, 0.2, size=2)
            backend.set_control_command(_command(accel, steer, backend.clock.sim_time_sec))
            events = backend.step_physics()
            if events.run_render:
                backend.clock.render_rng.random(41)
                renders += 1
            if events.run_sensor:
                sensor_samples.append(backend.clock.sensor_rng.random())
            trajectory.append((backend.get_true_ego_state().to_json(), backend.get_observed_ego_state().to_json()))
        return trajectory, sensor_samples, renders

    slow_path, slow_sensor, slow_renders = rollout(5)
    fast_path, fast_sensor, fast_renders = rollout(60)
    assert (slow_renders, fast_renders) == (25, 250)
    assert slow_path == fast_path
    assert slow_sensor == fast_sensor


def test_backend_pause_single_step_and_reset_clear_all_scenario_state() -> None:
    config = SimulationClockConfig(seed=3)
    params = VehicleParameters(steering_delay_sec=0.1, accel_delay_sec=0.07)
    noise = EgoLocalizationConfig(is_ground_truth=False, position_noise_std_m=0.3, delay_sec=0.05)
    backend = LightweightKinematicBackend(config, params, localization_config=noise)
    assert isinstance(backend, SimulatorBackend) and backend.is_simulation_only() is True
    backend.reset(seed=5, actors=[_ACTOR], traffic_light_state="red", stop_line_s_m=12.0)
    backend.set_control_command(_command(2.0, 0.2))
    for _ in range(16):
        backend.step_physics()
    completed = backend.get_world_snapshot()
    assert completed.ego_true.speed_mps > 0.0 and completed.ego_true.steering_angle_rad > 0.0
    assert completed.timestamps.sensor_t_sec is None  # Scheduling alone doesn't imply completion.
    for component in ("sensor", "perception", "planner", "controller", "render"):
        backend.world.record_component_timestamp(component)
        assert getattr(backend.get_world_snapshot().timestamps, f"{component}_t_sec") == completed.sim_time_sec
    with pytest.raises(ValueError, match="chronologically"):
        backend.world.record_component_timestamp("sensor", 0.0)

    backend.set_control_command(_command(-3.0, -0.1, backend.clock.sim_time_sec))
    backend.pause()
    assert backend.get_world_snapshot().outcome is SimulationOutcomeCategory.SIMULATOR_PAUSED
    assert not backend.step_physics().run_physics
    assert backend.get_true_ego_state() == completed.ego_true
    assert backend.get_observed_ego_state() == completed.ego_observed
    assert backend.single_step().step_index == completed.step_index + 1
    assert backend.get_world_snapshot().paused
    assert backend.get_true_ego_state().timestamp_sec == 0.34
    backend.resume()
    assert backend.get_world_snapshot().outcome is SimulationOutcomeCategory.RUNNING
    assert backend.step_physics().step_index == completed.step_index + 2
    backend.world.set_outcome(SimulationOutcomeCategory.COLLISION)
    backend.pause()
    assert backend.get_world_snapshot().outcome is SimulationOutcomeCategory.COLLISION

    clean = LightweightKinematicBackend(config, params, localization_config=noise)
    new = backend.reset(simulation_run_id="new-run", scenario_id="other-road")
    assert new == clean.reset(simulation_run_id="new-run", scenario_id="other-road")
    assert new.seed == 3 and not new.paused and new.outcome is SimulationOutcomeCategory.RUNNING
    assert new.actors == () and new.traffic_light_state is None and new.stop_line_s_m is None
    assert new.ego_true == _STOPPED and new.timestamps == ComponentTimestampRecord(0.0)
    with pytest.raises(ValueError, match="active simulation run and scenario"):
        backend.set_control_command(_command(2.0))
    for _ in range(20):
        backend.step_physics()
        clean.step_physics()
        assert backend.get_true_ego_state().to_json() == clean.get_true_ego_state().to_json()
        assert backend.get_observed_ego_state().to_json() == clean.get_observed_ego_state().to_json()


def test_backend_rejects_invalid_reset_and_out_of_order_control() -> None:
    backend = LightweightKinematicBackend(vehicle_model=SimpleReferenceKinematicModel())
    backend.step_physics()
    snapshot = backend.get_world_snapshot()
    with pytest.raises(ValueError, match="time zero"):
        backend.reset(initial_ego_state=snapshot.ego_true)
    assert backend.get_world_snapshot() == snapshot
    with pytest.raises(ValueError, match="simulation-only SimControlCommand"):
        backend.set_control_command({"simulation_only": False})
    with pytest.raises(ValueError, match="current simulation time"):
        backend.set_control_command(_command(stamp=0.03))
    backend.set_control_command(_command(2.0, stamp=0.02))
    with pytest.raises(ValueError, match="chronological"):
        backend.set_control_command(_command(stamp=0.0))
    backend.step_physics()
    assert backend.get_true_ego_state().speed_mps == pytest.approx(0.04)


@pytest.mark.parametrize(("delay_sec", "expected_sources"), [
    (0.04, (0.0, 0.0, 0.02, 0.04, 0.06)),
    (0.0400000001, (0.0, 0.0, 0.0, 0.02, 0.04)),
])
def test_delayed_observed_ego_uses_separate_source_and_publication_times(
    delay_sec: float, expected_sources: tuple[float, ...],
) -> None:
    backend = LightweightKinematicBackend(localization_config=EgoLocalizationConfig(is_ground_truth=False, delay_sec=delay_sec))
    initial = replace(_STOPPED, x_m=2.0, speed_mps=5.0)
    snapshot = backend.reset(initial_ego_state=initial, simulation_mode=SimulationMode.SIM_PERCEPTION_SYNTHETIC)
    assert snapshot.ego_observed.is_ground_truth is False
    truth_by_time = {0.0: initial}
    for source_time in expected_sources:
        tick = backend.step_physics()
        truth = backend.get_true_ego_state()
        truth_by_time[tick.sim_time_sec] = truth
        obs = backend.get_observed_ego_state()
        assert isinstance(obs, ObservedEgoState) and obs is not truth
        assert obs.timestamp_sec == truth.timestamp_sec == tick.sim_time_sec
        assert obs.source_timestamp_sec == source_time
        assert obs.x_m == truth_by_time[source_time].x_m < truth.x_m
        assert obs.to_sim_ego_state().timestamp_sec == tick.sim_time_sec

    oracle = LightweightKinematicBackend()
    exact = oracle.reset(initial_ego_state=initial)
    assert exact.ego_observed.is_ground_truth is True
    assert exact.ego_observed.to_sim_ego_state() == exact.ego_true.to_sim_ego_state()
    assert not oracle.reset(simulation_mode=SimulationMode.SIM_NEURAL_CAMERA).ego_observed.is_ground_truth
    with pytest.raises(ValueError, match="is_ground_truth=False"):
        EgoLocalizationConfig(position_noise_std_m=0.2)


def test_localization_noise_changes_observation_without_changing_truth() -> None:
    config = EgoLocalizationConfig(False, 0.3, 0.02, 0.4)
    backend = LightweightKinematicBackend(localization_config=config)
    first = backend.reset(seed=51)
    replay = backend.reset(seed=51)
    different_seed = backend.reset(seed=52)
    assert first.ego_true == replay.ego_true == different_seed.ego_true == _STOPPED
    assert first.ego_observed.to_json() == replay.ego_observed.to_json()
    assert first.ego_observed.x_m != different_seed.ego_observed.x_m
    observed = first.ego_observed
    assert not observed.is_ground_truth and observed.x_m != first.ego_true.x_m
    assert (observed.position_noise_std_m, observed.heading_noise_std_rad, observed.speed_noise_std_mps) == (0.3, 0.02, 0.4)
    assert observed.speed_mps >= 0.0


@pytest.mark.parametrize("params", [VehicleParameters(), VehicleParameters(
    wheelbase_m=3.1, max_speed_mps=12.0, max_accel_mps2=2.0, max_decel_mps2=4.0,
    steering_tau_sec=0.2, accel_tau_sec=0.16, steering_delay_sec=0.055, accel_delay_sec=0.093,
)], ids=["defaults", "custom-delays-and-geometry"])
def test_all_seven_analytical_validations_for_both_models(params: VehicleParameters) -> None:
    metrics_by_model = run_vehicle_model_validation(params)
    assert set(metrics_by_model) == {"simple_reference", "kinematic_bicycle"}
    for metrics in metrics_by_model.values():
        assert len(metrics) == 7
        assert all(value == 0.0 for value in metrics["stationary"].values())
        assert metrics["straight"]["measured_displacement_m"] == pytest.approx(metrics["straight"]["expected_displacement_m"], abs=1e-10)
        circle = metrics["constant_radius"]
        assert circle["measured_radius_m"] == pytest.approx(circle["analytical_radius_m"], abs=1e-7)
        assert circle["max_radius_error_m"] < 1e-7 and circle["closure_error_m"] < 1e-7
        assert circle["heading_closure_error_rad"] < 1e-9
        ramp = metrics["accel_decel_ramp"]
        assert ramp["reached_speed_mps"] == pytest.approx(params.max_speed_mps, abs=1e-10)
        assert ramp["final_speed_mps"] == ramp["minimum_braking_speed_mps"] == ramp["max_braking_speed_increase_mps"] == 0.0
        assert all(value == 0.0 for value in metrics["standstill_braking"].values())
        assert metrics["reset_determinism"] == {"bit_exact": True, "compared_steps": 25}
        long = metrics["long_duration"]
        assert long["finite"] is True and long["steps_per_trajectory"] == 10_000 and long["duration_sec"] == 200.0
        assert long["max_speed_error_mps"] == 0.0 and 0.0 < long["max_speed_mps"] <= params.max_speed_mps
        assert 0.0 < long["max_abs_heading_rad"] <= math.pi
        assert long["max_radius_error_m"] < 1e-7 and long["straight_displacement_error_m"] < 1e-7


def test_exact_first_order_actuator_lag_before_rate_limit() -> None:
    params = VehicleParameters(steering_tau_sec=0.1, max_steer_rate_rad_s=4.0, accel_tau_sec=0.12)
    model = KinematicBicycleModel(params)
    command = _command(2.0, 0.2)
    first = model.step(_STOPPED, command, 0.02)
    second = model.step(first, command, 0.02)
    for elapsed, state in ((0.02, first), (0.04, second)):
        accel_fraction = -math.expm1(-elapsed / params.accel_tau_sec)
        steer_fraction = -math.expm1(-elapsed / params.steering_tau_sec)
        assert state.accel_mps2 == pytest.approx(2.0 * accel_fraction, abs=1e-13)
        assert state.steering_angle_rad == pytest.approx(0.2 * steer_fraction, abs=1e-13)
        assert state.speed_mps == pytest.approx(2.0 * (elapsed - params.accel_tau_sec * accel_fraction), abs=1e-13)


def test_transport_delay_releases_fractional_step_changes_and_preserves_a_pulse() -> None:
    params = VehicleParameters(steering_delay_sec=0.035, accel_delay_sec=0.055, steering_tau_sec=0.0,
                               accel_tau_sec=0.0, max_steer_rate_rad_s=2.0)
    model = KinematicBicycleModel(params)
    moving = replace(_STOPPED, speed_mps=4.0)
    first = model.step(moving, _command(3.0, 0.2), 0.02)
    assert first.speed_mps == 4.0 and first.steering_angle_rad == 0.0
    assert first.x_m == pytest.approx(0.08) and first.y_m == 0.0
    neutral = _command(stamp=0.02)
    second = model.step(first, neutral, 0.02)
    assert second.speed_mps == 4.0 and second.accel_mps2 == 0.0
    assert second.steering_angle_rad == pytest.approx(2.0 * 0.005)
    third = model.step(second, neutral, 0.02)
    assert third.steering_angle_rad == pytest.approx(2.0 * 0.015)
    assert third.speed_mps == pytest.approx(4.0 + 3.0 * 0.005)
    assert third.accel_mps2 == 3.0
    fourth = model.step(third, neutral, 0.02)
    assert fourth.speed_mps == pytest.approx(4.0 + 3.0 * 0.02)
    assert fourth.steering_angle_rad == 0.0 and fourth.accel_mps2 == 0.0


def test_steering_rate_limited_then_exponential_through_reversal() -> None:
    params = VehicleParameters(steering_tau_sec=0.1, max_steer_rate_rad_s=0.5)
    model = KinematicBicycleModel(params)
    result = model.step(_STOPPED, _command(steering=0.25), 0.5)
    assert result.steering_angle_rad == pytest.approx(0.25 - 0.05 * math.exp(-1))
    assert 0 < result.steering_rate_rad_s <= params.max_steer_rate_rad_s
    command = _command(steering=-4.0, stamp=result.timestamp_sec)
    for _ in range(150):
        next_state = model.step(result, command, 0.02)
        assert abs(next_state.steering_rate_rad_s) <= params.max_steer_rate_rad_s + 1e-12
        assert -params.max_steer_rad <= next_state.steering_angle_rad <= result.steering_angle_rad
        result = next_state
    assert result.steering_angle_rad == pytest.approx(-params.max_steer_rad, abs=1e-7)


@pytest.mark.parametrize("model_cls", [SimpleReferenceKinematicModel, KinematicBicycleModel])
def test_kinematic_geometry_footprint_hard_limits_and_no_reverse(model_cls: type[KinematicVehicleModel]) -> None:
    params = VehicleParameters(max_speed_mps=4.0, steering_tau_sec=0.0, accel_tau_sec=0.0)
    model = model_cls(params)
    pose = replace(_STOPPED, x_m=3.0, y_m=-2.0, yaw_rad=math.pi / 2)
    half_width, half_length = params.width_m / 2, params.length_m / 2
    np.testing.assert_allclose(model.footprint_corners(pose), [
        [3 - half_width, -2 + half_length], [3 + half_width, -2 + half_length],
        [3 + half_width, -2 - half_length], [3 - half_width, -2 - half_length],
    ], atol=1e-14)
    saturated = _command(1e100, -1e100)
    state = model.step(_STOPPED, saturated, 0.02)
    assert state.accel_mps2 == params.max_accel_mps2
    for _ in range(99):
        state = model.step(state, saturated, 0.02)
    assert state.speed_mps == params.max_speed_mps == 4.0
    assert state.steering_angle_rad == -params.max_steer_rad and state.yaw_rate_rad_s < 0.0
    hard_brake = _command(-1e100, -1e100, state.timestamp_sec)
    state = model.step(state, hard_brake, 0.02)
    assert state.accel_mps2 == -params.max_decel_mps2
    for _ in range(60):
        state = model.step(state, hard_brake, 0.02)
    assert state.speed_mps == state.yaw_rate_rad_s == 0.0
    after = model.step(state, hard_brake, 0.02)
    assert (after.x_m, after.y_m, after.yaw_rad) == (state.x_m, state.y_m, state.yaw_rad)
    model.reset()
    near_zero = replace(_STOPPED, speed_mps=1e-6, steering_angle_rad=0.1)
    stalled = model.step(near_zero, _command(-1.0, 0.1), 0.02)
    assert (stalled.x_m, stalled.y_m, stalled.yaw_rad, stalled.speed_mps, stalled.yaw_rate_rad_s) == (0.0,) * 5
    with pytest.raises(ValueError, match="dt_sec"):
        model.step(stalled, hard_brake, math.nan)


def test_reference_has_instant_actuation_even_with_nonzero_delay_parameters() -> None:
    model = SimpleReferenceKinematicModel(VehicleParameters(steering_delay_sec=0.2, accel_delay_sec=0.2))
    result = model.step(_STOPPED, _command(2.0, 0.25), 0.02)
    assert result.steering_angle_rad == 0.25 and result.accel_mps2 == 2.0
    assert result.speed_mps == 0.04


def test_rk4_bicycle_leaves_speed_clamps_when_actuator_lag_reverses_sign() -> None:
    params = VehicleParameters(accel_tau_sec=0.1)
    model = KinematicBicycleModel(params)
    dt = 0.2
    after_reversal = dt - params.accel_tau_sec * math.log(2.0)
    speed_change = 3.0 * (after_reversal + params.accel_tau_sec * math.expm1(-after_reversal / params.accel_tau_sec))
    from_rest = model.step(replace(_STOPPED, accel_mps2=-3.0), _command(3.0), dt)
    assert from_rest.speed_mps == pytest.approx(speed_change)
    model.reset()
    from_cap = model.step(replace(_STOPPED, speed_mps=params.max_speed_mps, accel_mps2=3.0), _command(-3.0), dt)
    assert from_cap.speed_mps == pytest.approx(params.max_speed_mps - speed_change)
