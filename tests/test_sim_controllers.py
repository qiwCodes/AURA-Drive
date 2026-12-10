"""Phase 05 controller checks using synthetic references and dynamics only."""

from dataclasses import FrozenInstanceError, replace
from json import dumps, loads
from math import atan, cos, inf, isfinite, nan, pi, sin, tan

import pytest

from simulation.controllers import (
    PIDSpeedConfig,
    PIDSpeedController,
    ProportionalSpeedController,
    PurePursuitConfig,
    PurePursuitController,
    ReferenceWaypoint,
    SimpleReferenceLateralController,
    StanleyConfig,
    StanleyController,
    extract_reference_waypoints,
    extract_target_speed_and_stop,
    run_controller_comparison_suite,
)
from simulation.dynamics import KinematicBicycleModel
from src.contracts.planning import (
    BehaviorState,
    CollisionCheckResult,
    OperatingMode,
    PlanningResult,
    TrajectoryCandidate,
    TrajectoryPoint,
)
from src.contracts.simulation import ObservedEgoState, SimControlCommand, SimVehicleState, VehicleParameters

_DT = 0.02
_LATERAL = (PurePursuitController, StanleyController, SimpleReferenceLateralController)
_LONGITUDINAL = (ProportionalSpeedController, PIDSpeedController)
_STRAIGHT = tuple(ReferenceWaypoint(float(x), 0.0, 0.0) for x in range(-4, 25, 4))
_DEV_CASES = {
    "straight_cruise", "constant_radius_left", "constant_radius_right", "s_curve_medium", "speed_range_high",
    "initial_lateral_offset", "heading_perturbation", "delayed_plan_updates", "temporary_perception_noise",
    "stop_and_go_stop_line",
}


def _ego(x: float = 2.0, y: float = 0.0, yaw: float = 0.0, speed: float = 8.0, yaw_rate: float = 0.0) -> SimVehicleState:
    return SimVehicleState(x, y, yaw, speed, 0.0, 0.0, 0.0, yaw_rate, 0.0)


def _step(model: KinematicBicycleModel, state: SimVehicleState, accel: float, steer: float = 0.0) -> SimVehicleState:
    command = SimControlCommand(accel, steer, state.timestamp_sec, None, "test", "test_sim_controllers", "synthetic")
    return model.step(state, command, _DT)


@pytest.mark.parametrize("controller_type", _LATERAL)
def test_lateral_straight_sign_standstill_and_repeated_points(controller_type):
    controller = controller_type()
    assert controller.compute(_ego(), _STRAIGHT, _DT).steering_rad == pytest.approx(0.0, abs=1e-12)
    for speed in (0.0, 1e-10, 8.0):
        right = controller.compute(_ego(y=-0.35, speed=speed), _STRAIGHT, _DT)
        left = controller.compute(_ego(y=0.35, speed=speed), _STRAIGHT, _DT)
        assert right.cross_track_error_m == pytest.approx(0.35)
        assert 0.0 < right.steering_rad <= VehicleParameters().max_steer_rad
        assert left.steering_rad == pytest.approx(-right.steering_rad)
        assert isfinite(right.compute_latency_ms) and right.compute_latency_ms >= 0.0

    stationary_plan = (ReferenceWaypoint(2.0, 0.0, 0.0),) * 3
    assert controller.compute(_ego(speed=0.0), stationary_plan, 0.0).steering_rad == 0.0
    assert controller.compute(_ego(), stationary_plan[:1], _DT).target_index == 0


@pytest.mark.parametrize("controller_type", _LATERAL)
def test_lateral_rotation_equivariance_and_heading_wrap(controller_type):
    controller = controller_type()
    baseline = controller.compute(_ego(y=-0.4, yaw=0.03), _STRAIGHT, _DT)
    for angle in (pi / 2.0, pi - 0.01, -pi + 0.01):
        reference = tuple(ReferenceWaypoint(p.x_m * cos(angle), p.x_m * sin(angle), angle) for p in _STRAIGHT)
        yaw = (angle + 0.03 + pi) % (2.0 * pi) - pi
        ego = _ego(2.0 * cos(angle) + 0.4 * sin(angle), 2.0 * sin(angle) - 0.4 * cos(angle), yaw)
        output = controller.compute(ego, reference, _DT)
        assert output.steering_rad == pytest.approx(baseline.steering_rad, abs=1e-12)
        assert output.cross_track_error_m == pytest.approx(baseline.cross_track_error_m, abs=1e-12)
        assert output.heading_error_rad == pytest.approx(-0.03)

    wrap_segment = (ReferenceWaypoint(5.0, 0.0, pi - 0.02), ReferenceWaypoint(-5.0, 0.0, -pi + 0.02))
    assert abs(controller.compute(_ego(x=0.0, yaw=-pi), wrap_segment, _DT).heading_error_rad) < 0.01


def test_pure_pursuit_interpolates_sparse_lookahead_and_inverts_center_curvature():
    points = (
        ReferenceWaypoint(0.0, 0.0, 0.0), ReferenceWaypoint(20.0, 0.0, 0.0),
        ReferenceWaypoint(20.0, 20.0, pi / 2.0),
    )
    params = replace(VehicleParameters(), wheelbase_m=2.5)
    controller = PurePursuitController(PurePursuitConfig(12, 0, 12), params)
    output = controller.compute(_ego(x=14.0, y=-1.0), points, _DT)
    # Projection (14, 0) advances 6 m to the corner, then 6 m up its next segment.
    tangent = tan(output.steering_rad)
    achieved_curvature = tangent * cos(atan(0.5 * tangent)) / params.wheelbase_m
    assert achieved_curvature == pytest.approx(2.0 * 7.0 / (6.0**2 + 7.0**2), abs=1e-14)
    assert (output.nearest_index, output.target_index) == (1, 2)
    assert isinstance(output.lookahead_m, float) and output.lookahead_m == 12.0
    assert not output.saturated
    default = PurePursuitController()
    assert default.compute(_ego(speed=10.0), _STRAIGHT, _DT).lookahead_m == pytest.approx(9.5)
    assert default.compute(_ego(speed=100.0), _STRAIGHT, _DT).lookahead_m == pytest.approx(18.0)


@pytest.mark.parametrize("steer", [-0.2, 0.2])
def test_stanley_center_path_feedforward_matches_nominal_turn(steer):
    params = VehicleParameters()
    beta = atan(0.5 * tan(steer))
    curvature = tan(steer) * cos(beta) / params.wheelbase_m
    path = tuple(
        ReferenceWaypoint(sin(k) / curvature, (1.0 - cos(k)) / curvature, k, 8.0, curvature)
        for k in (curvature * i / 20.0 for i in range(-60, 200))
    )
    output = StanleyController().compute(_ego(x=0.0, yaw=-beta, yaw_rate=8.0 * curvature), path, _DT)
    assert output.cross_track_error_m * steer > 0.0
    assert output.steering_rad == pytest.approx(steer, abs=5e-5)


@pytest.mark.parametrize("controller_type", _LATERAL)
def test_lateral_saturates_to_vehicle_limits(controller_type):
    params = replace(VehicleParameters(), max_steer_rad=0.18)
    controller = controller_type(vehicle_params=params)
    for direction in (-1, 1):
        output = controller.compute(_ego(y=-10.0 * direction, speed=0.0), _STRAIGHT, _DT)
        assert output.steering_rad == pytest.approx(direction * params.max_steer_rad)
        assert output.saturated


def test_stanley_soft_saturation_has_a_continuous_transition():
    params = VehicleParameters()
    controller = StanleyController(StanleyConfig(k_cte=0.0, k_yaw_damp=0.0), params)
    knee = 0.9 * params.max_steer_rad
    demands = (knee - 1e-4, knee, knee + 1e-4, params.max_steer_rad, 2.0 * params.max_steer_rad)
    outputs = [controller.compute(_ego(yaw=-raw), _STRAIGHT, _DT).steering_rad for raw in demands]
    assert outputs == sorted(outputs)
    assert outputs[1] == pytest.approx(knee)
    assert outputs[2] - outputs[1] == pytest.approx(outputs[1] - outputs[0], rel=0.002)
    assert outputs[-2] < outputs[-1] == params.max_steer_rad


@pytest.mark.parametrize("controller_type", _LATERAL)
def test_lateral_rejects_invalid_inputs_and_resets_deterministically(controller_type):
    controller = controller_type()
    for invalid in (nan, inf, -inf, -0.001):
        with pytest.raises(ValueError, match="dt_sec"):
            controller.compute(_ego(), _STRAIGHT, invalid)
    with pytest.raises(ValueError, match="waypoint"):
        controller.compute(_ego(), (), _DT)
    with pytest.raises(ValueError, match="ego_state"):
        controller.compute(object(), _STRAIGHT, _DT)
    with pytest.raises(ValueError, match="reference segment length"):
        controller.compute(_ego(), (ReferenceWaypoint(-1e308, 0, 0), ReferenceWaypoint(1e308, 0, 0)), _DT)

    first = controller.compute(_ego(y=0.2, yaw=0.1), _STRAIGHT, _DT)
    controller.compute(_ego(y=-1.0), _STRAIGHT, _DT)
    controller.reset()
    assert replace(first, compute_latency_ms=0.0) == replace(
        controller.compute(_ego(y=0.2, yaw=0.1), _STRAIGHT, _DT), compute_latency_ms=0.0,
    )
    with pytest.raises(FrozenInstanceError):
        first.steering_rad = 0.0


@pytest.mark.parametrize("field", ["x_m", "y_m", "yaw_rad", "speed_mps", "curvature_rad_per_m", "t_sec"])
def test_waypoint_rejects_nonfinite_fields(field):
    for invalid in (nan, inf, -inf):
        with pytest.raises(ValueError, match=field):
            replace(_STRAIGHT[0], **{field: invalid})


@pytest.mark.parametrize("controller_type", _LONGITUDINAL)
def test_longitudinal_cruise_feedforward_and_acceleration_limits(controller_type):
    params = replace(VehicleParameters(), max_accel_mps2=1.2, max_decel_mps2=2.5)
    controller = controller_type(vehicle_params=params)
    state = _ego()
    assert controller.compute(state, state.speed_mps, _DT).accel_mps2 == 0.0
    assert controller.compute(state, state.speed_mps, _DT, reference_accel_mps2=0.65).accel_mps2 == pytest.approx(0.65)
    fast = controller.compute(state, 20.0, _DT)
    slow = controller.compute(state, 2.0, _DT)
    assert fast.accel_mps2 == params.max_accel_mps2 and fast.saturated
    assert slow.accel_mps2 == -params.max_decel_mps2 and slow.saturated


@pytest.mark.parametrize("controller_type", _LONGITUDINAL)
def test_longitudinal_closed_loop_steps(controller_type):
    model, controller = KinematicBicycleModel(), controller_type()
    state = _ego(speed=6.0)
    for target in (10.0, 4.0):
        initial = state.speed_mps
        for step in range(600):
            output = controller.compute(state, target, _DT)
            if step == 0:
                assert (target - initial) * output.accel_mps2 > 0.0
            state = _step(model, state, output.accel_mps2)
            if step == 99:
                assert abs(state.speed_mps - target) < 0.3 * abs(initial - target)
        assert state.speed_mps == pytest.approx(target, abs=0.15)


def test_pid_anti_windup_freezes_releases_and_clamps():
    config = PIDSpeedConfig(integrator_min=-0.2, integrator_max=0.2)
    controller = PIDSpeedController(config)
    blocked = _ego(speed=4.0)
    for _ in range(300):
        output = controller.compute(blocked, 20.0, _DT)
        assert output.anti_windup_active and output.saturated and output.integrator_state == 0.0
    recover = controller.compute(blocked, 3.0, _DT)
    assert recover.accel_mps2 < 0.0 and not recover.anti_windup_active
    assert recover.integrator_state < 0.0
    for _ in range(200):
        output = controller.compute(blocked, 4.1, _DT)
    assert output.integrator_state == config.integrator_max
    assert output.anti_windup_active and not output.saturated
    for _ in range(300):
        output = controller.compute(blocked, 3.9, _DT)
    assert output.integrator_state == config.integrator_min
    assert output.anti_windup_active and not output.saturated


def test_pid_filtered_measurement_derivative_has_no_speed_setpoint_kick():
    controller = PIDSpeedController(PIDSpeedConfig(kp=0.0, ki=0.0, kd=1.0, derivative_filter_tau_sec=0.10))
    assert controller.compute(_ego(speed=5.0), 5.0, _DT).accel_mps2 == 0.0
    assert controller.compute(_ego(speed=5.0), 8.0, _DT).accel_mps2 == 0.0
    changed = controller.compute(_ego(speed=5.12), 8.0, _DT)
    assert changed.accel_mps2 == pytest.approx(-1.0)
    assert controller.compute(_ego(speed=5.12), 8.0, _DT).accel_mps2 == pytest.approx(-5.0 / 6.0)


def test_pid_jerk_limit_yields_to_urgent_stop():
    controller = PIDSpeedController(PIDSpeedConfig(max_jerk_mps3=1.0))
    assert controller.compute(_ego(), 15.0, _DT).accel_mps2 == pytest.approx(0.02)
    assert controller.compute(_ego(), 15.0, _DT).accel_mps2 == pytest.approx(0.04)
    emergency = controller.compute(_ego(), 0.0, _DT, stop_distance_m=0.0)
    assert emergency.accel_mps2 == -VehicleParameters().max_decel_mps2


@pytest.mark.parametrize("controller_type", _LONGITUDINAL)
def test_stop_line_precision_then_no_creep(controller_type):
    model, controller = KinematicBicycleModel(), controller_type()
    state = _ego(x=0.0, speed=10.0)
    for _ in range(650):
        response = controller.compute(state, 10.0, _DT, stop_distance_m=50.0 - state.x_m)
        state = _step(model, state, response.accel_mps2)
        if state.speed_mps == 0.0:
            break
    assert state.speed_mps == 0.0
    assert abs(state.x_m - 50.0) < 0.50
    if controller_type is PIDSpeedController:
        assert state.x_m <= 50.0
    stopped_at = state.x_m
    for _ in range(50):
        response = controller.compute(state, 0.0, _DT, reference_accel_mps2=2.0)
        assert response.standstill_hold_active and response.accel_mps2 == controller.config.stop_hold_decel_mps2
        assert response.integrator_state == 0.0
        state = _step(model, state, response.accel_mps2)
    assert state.x_m == stopped_at and state.speed_mps == 0.0


@pytest.mark.parametrize("controller_type", _LONGITUDINAL)
def test_longitudinal_rejects_nonfinite_inputs_and_reset_replays(controller_type):
    controller = controller_type()
    for field in ("target_speed_mps", "dt_sec", "stop_distance_m", "reference_accel_mps2"):
        for invalid in (nan, inf, -inf):
            kwargs = {"target_speed_mps": 8.0, "dt_sec": _DT, field: invalid}
            with pytest.raises(ValueError, match=field):
                controller.compute(_ego(), **kwargs)
    with pytest.raises(ValueError, match="dt_sec"):
        controller.compute(_ego(), 8.0, -_DT)
    with pytest.raises(ValueError, match="target_speed_mps"):
        controller.compute(_ego(), -1.0, _DT)

    def outputs():
        results = [controller.compute(_ego(speed=v), 8.0, _DT) for v in (5.0, 6.0, 7.0, 7.8, 8.0, 8.1)]
        assert all(isfinite(out.compute_latency_ms) and out.compute_latency_ms >= 0.0 for out in results)
        return [replace(out, compute_latency_ms=0.0) for out in results]

    first = outputs()
    controller.compute(_ego(speed=100.0), 0.0, 0.0, stop_distance_m=-0.1)
    controller.reset()
    assert outputs() == first
    with pytest.raises(FrozenInstanceError):
        first[0].accel_mps2 = 0.0


def _point(time: float, x: float, speed: float, accel: float = 0.0) -> TrajectoryPoint:
    return TrajectoryPoint(time, x, 0.0, x, 0.0, 0.0, 0.0, speed, accel, 0.0)


def test_planning_result_trajectory_and_observed_ego_integration():
    points = (
        _point(0.0, 0.0, 8.0, -1.0), _point(1.0, 4.0, 4.0, -3.0), _point(2.0, 7.0, 0.0),
        _point(3.0, 7.0, 0.0), _point(4.0, 9.0, 2.0, 2.0),
    )
    candidate = TrajectoryCandidate(
        candidate_id="stop", family="reference", target_lateral_offset_m=0.0, target_speed_mps=8.0,
        points=points, speed_profile_mps=tuple(p.speed_mps for p in points), geometric_valid=True,
        dynamic_feasible=True, constraint_violations=(),
        collision_eval=CollisionCheckResult(True, 10.0, None, (), len(points)),
        unknown_space_interaction={}, cost_breakdown=None, rejection_reasons=(), is_feasible=True,
    )
    plan = PlanningResult(
        simulation_run_id="test", scenario_id="synthetic", source_frame_id=1, source_timestamp_sec=0.0,
        operating_mode=OperatingMode.SIM_ORACLE, planner_state=BehaviorState.STOP_CANDIDATE, selected_candidate=candidate,
    )
    assert plan.selected_candidate is not None
    trajectory = plan.selected_candidate.points
    ego = ObservedEgoState(2.0, -0.2, 0.0, 7.0, 0.0, 0.0, 0.5, 0.5, False)
    target, feedforward, distance = extract_target_speed_and_stop(ego, trajectory, 0.5)
    assert (target, feedforward, distance) == pytest.approx((6.0, -2.0, 5.0))
    assert extract_reference_waypoints(trajectory)[1] == ReferenceWaypoint(4.0, 0.0, 0.0, 4.0, 0.0, 1.0)
    assert extract_target_speed_and_stop(replace(ego, x_m=8.0), trajectory, 2.5) == (0.0, 0.0, 0.0)
    assert extract_target_speed_and_stop(ego, trajectory, 3.5) == (1.0, 1.0, None)
    assert extract_target_speed_and_stop(ego, trajectory, 5.0) == (2.0, 2.0, None)
    for controller_type in _LATERAL:
        assert controller_type().compute(ego, trajectory, _DT).steering_rad > 0.0
    for controller_type in _LONGITUDINAL:
        output = controller_type().compute(ego, target, _DT, stop_distance_m=distance, reference_accel_mps2=feedforward)
        assert output.accel_mps2 < 0.0


def test_planning_helper_handles_launch_horizon_and_invalid_inputs():
    launch = (_point(1.0, 0.0, 0.0, 1.0), _point(2.0, 4.0, 4.0))
    assert extract_target_speed_and_stop(_ego(x=0.0), launch, 0.0) == (0.0, 1.0, None)
    assert extract_target_speed_and_stop(_ego(x=2.0), (_point(0.0, 8.0, 0.0),)) == (0.0, 0.0, 6.0)
    with pytest.raises(ValueError, match="nonempty"):
        extract_target_speed_and_stop(_ego(), ())
    for unordered in (launch[::-1], (launch[0], replace(launch[1], t_sec=1.0))):
        with pytest.raises(ValueError, match="strictly increasing"):
            extract_target_speed_and_stop(_ego(), unordered)
    for invalid in (nan, inf, -inf, -0.1):
        with pytest.raises(ValueError, match="current_plan_age_sec"):
            extract_target_speed_and_stop(_ego(), launch, invalid)


@pytest.fixture(scope="module")
def comparison_report():
    return run_controller_comparison_suite()


@pytest.mark.parametrize("controller_type", _LATERAL)
def test_lateral_closed_loop_dev_paths_and_perturbation_convergence(comparison_report, controller_type):
    cases = comparison_report["matrix"][controller_type.name]["pid"]["cases"]
    assert cases["straight_cruise"]["cross_track_rmse_m"] == 0.0
    for case in ("constant_radius_left", "constant_radius_right", "s_curve_medium", "speed_range_high"):
        assert cases[case]["cross_track_rmse_m"] < 0.50
        assert cases[case]["max_abs_heading_error_rad"] < 0.14
    assert cases["constant_radius_left"]["cross_track_rmse_m"] == pytest.approx(cases["constant_radius_right"]["cross_track_rmse_m"])
    for case in ("initial_lateral_offset", "heading_perturbation"):
        assert cases[case]["settling_time_sec"] < 3.0
        assert cases[case]["overshoot_m"] < 0.15
        assert cases[case]["max_abs_cross_track_m"] > 0.10


def test_full_controller_comparison_matrix_json_deadlines_and_primary_selection(comparison_report):
    report = comparison_report
    assert loads(dumps(report, allow_nan=False)) == report
    assert report["suite"] == "synthetic_development"
    assert report["seed"] == 42
    assert set(report["case_names"]) == _DEV_CASES and len(report["case_names"]) == 10
    assert set(report["matrix"]) == {controller.name for controller in _LATERAL}
    for pairs in report["matrix"].values():
        assert set(pairs) == {controller.name for controller in _LONGITUDINAL}
        for trial in pairs.values():
            assert set(trial["cases"]) == _DEV_CASES
            for metrics in [trial["aggregate"], *trial["cases"].values()]:
                assert 0.0 <= metrics["latency_p50_ms"] <= metrics["latency_p95_ms"] < 5.0
                assert metrics["latency_max_ms"] >= metrics["latency_p95_ms"]
                for key in ("oscillation_index", "tracking_lag_m", "rms_jerk_mps3", "rms_steer_rate_rad_s"):
                    assert isfinite(metrics[key]) and metrics[key] >= 0.0
                for rms, peak in (("cross_track_rmse_m", "max_abs_cross_track_m"),
                                  ("heading_rmse_rad", "max_abs_heading_error_rad"),
                                  ("speed_rmse_mps", "max_abs_speed_error_mps")):
                    assert 0.0 <= metrics[rms] <= metrics[peak]
            stop = trial["cases"]["stop_and_go_stop_line"]
            assert abs(stop["stop_position_error_m"]) == stop["abs_stop_position_error_m"] < 0.50
            assert stop["stop_hold_duration_sec"] == 1.0 and stop["stop_hold_drift_m"] == 0.0
            assert stop["final_speed_mps"] == pytest.approx(8.0, abs=0.20)

    reference = report["reference_model_check"]
    assert reference["model"] == "SimpleReferenceKinematicModel"
    assert reference["cases"]["constant_radius_left"]["cross_track_rmse_m"] < 0.10
    assert reference["cases"]["stop_and_go_stop_line"]["abs_stop_position_error_m"] < 0.50
    assert report["selected_primary_lateral"] == "stanley"
    assert report["selected_primary_longitudinal"] == "pid"
    ranks = report["selection_rationale"]
    assert ranks["lateral"]["ranked"][0]["name"] == report["selected_primary_lateral"]
    assert ranks["longitudinal"]["ranked"][0]["name"] == report["selected_primary_longitudinal"]
    lateral = report["lateral_summary"]
    assert lateral["stanley"]["cross_track_rmse_m"] < lateral["simple_reference"]["cross_track_rmse_m"]
    assert lateral["stanley"]["heading_rmse_rad"] < lateral["simple_reference"]["heading_rmse_rad"]
    longitudinal = report["longitudinal_summary"]
    assert longitudinal["pid"]["speed_rmse_mps"] < longitudinal["proportional"]["speed_rmse_mps"]
    assert longitudinal["pid"]["max_abs_speed_error_mps"] < longitudinal["proportional"]["max_abs_speed_error_mps"]
