"""CPU-only parity, deadline accounting and inspection-profile regressions."""

from dataclasses import replace
import gc
from math import isfinite, pi
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from weakref import ref

from fastapi.testclient import TestClient
import numpy as np
import pytest

import backend.main as main
from backend.adapters.neural_singleton import NeuralSingleton
from backend.adapters.simulator_adapter import ResearchSimulatorAdapter
from backend.config import Settings
from simulation.core.closed_loop import ClosedLoopSimulator
from simulation.scenarios.phase05_catalog import get_phase05_scenario
from src.contracts.planning import BehaviorState, SimObstacleObservation, TrajectoryPoint, VelocityProvenance
from src.planning import feasibility_and_collision as frozen
from src.planning.behavior import BehaviorDecision
from src.planning.engine import PlanningEngine, PlanningEngineConfig
from src.planning.experimental_v7 import (
    BatchFeasibilityEvaluatorV7,
    ExperimentalPlanningEngineV7,
    _actor_sweeps,
    _deadline_flags,
    _high_density_context,
    _pack_poses,
    _planner_parity,
    run_matched_high_density_benchmark,
)
from src.planning.occupancy import OccupancyBuilder
from src.planning.trajectory_generator import RawCandidate

SCENARIO = "p5_dev_01_straight_offset_recovery"
COUNTS = (0, 1, 3, 5, 6, 10, 12, 20, 30, 40, 50)


@pytest.fixture(scope="module")
def planner_config():
    root = Path(__file__).resolve().parents[1]
    cfg = PlanningEngineConfig.from_yaml(root / "configs" / "phase04_planning.yaml")
    return replace(cfg, fallback=replace(cfg.fallback, enforce_wallclock_deadline=False))


def _assert_planner_parity(reference, experimental):
    checks = _planner_parity(reference, experimental)
    assert checks.pop("matched_candidates_compared") > 0
    assert checks.pop("max_clearance_diff_m") <= 1e-7
    assert all(checks.values()), checks
    assert reference[0].fallback_reason == experimental[0].fallback_reason
    assert reference[1].terminate_scenario_recommended == experimental[1].terminate_scenario_recommended
    for a, b in zip(reference[1].evaluated_candidates, experimental[1].evaluated_candidates, strict=True):
        assert a.candidate_id == b.candidate_id
        assert a.rejection_reasons == b.rejection_reasons
        assert a.constraint_violations == b.constraint_violations
        assert a.collision_eval == b.collision_eval
        assert a.unknown_space_interaction == b.unknown_space_interaction
        assert a.cost_breakdown == b.cost_breakdown


@pytest.mark.parametrize("count", COUNTS)
@pytest.mark.parametrize("curved", [False, True])
def test_planner_v7_constraint_parity(count, curved, planner_config):
    scene = _high_density_context(count, 42, curved=curved)
    baseline, experimental = PlanningEngine(planner_config), ExperimentalPlanningEngineV7(planner_config)
    for frame in (1, 2):
        timestamp = 1.0 + 0.1 * (frame - 1)
        tick = replace(scene, frame_id=frame, simulation_timestamp_sec=timestamp,
                       ego_state=replace(scene.ego_state, timestamp_sec=timestamp))
        _assert_planner_parity(baseline.plan_with_artifacts(tick), experimental.plan_with_artifacts(tick))


@pytest.mark.parametrize("x,yaw,speed,expected_hit", [(12.0, pi, -16.0, None), (0.0, pi / 2, 0.0, 0.0)])
def test_planner_v7_hard_collision_parity(x, yaw, speed, expected_hit, planner_config):
    actor = SimObstacleObservation("hazard", "car", x, 0.0, 4.5, 2.0, yaw, speed, 0.0,
                                   VelocityProvenance.SIMULATOR_GROUND_TRUTH)
    scene = replace(_high_density_context(0, 42), obstacles=[actor])
    baseline = PlanningEngine(planner_config).plan_with_artifacts(scene)
    result, artifacts = ExperimentalPlanningEngineV7(planner_config).plan_with_artifacts(scene)
    _assert_planner_parity(baseline, (result, artifacts))
    hits = [c.collision_eval for c in artifacts.evaluated_candidates if "hazard" in c.collision_eval.colliding_object_ids]
    assert hits and result.selected_candidate is None
    assert all(not hit.collision_free for hit in hits)
    if expected_hit is None:
        assert any(hit.first_collision_t_sec > 0.0 for hit in hits)
    else:
        assert all(hit.first_collision_t_sec == expected_hit for hit in hits)


def test_actor_sweep_unrounded_clearance_and_hit_time(planner_config):
    rng = np.random.default_rng(83)
    scene = _high_density_context(50, 83)
    # Place some actors inside the sweep and include forecast tails and near-contact refinement.
    actors = [replace(obs, x_m=float(rng.uniform(5, 38)), y_m=float(rng.uniform(-6, 6)))
              for obs in scene.obstacles[:12]] + list(scene.obstacles[12:])
    predictions = PlanningEngine(planner_config).predictor.predict_all(actors, horizon_sec=2.0)
    forecasts = [(pred, _pack_poses(pred)) for pred in predictions]
    t = np.tile(np.linspace(0, 4.2, 57), 17)
    sweep = (t, 6.0 * t, np.repeat(np.linspace(-3, 3, 17), 57) + t / 4,
             0.08 * np.sin(t), np.full(t.size, 6.0))
    ends = np.arange(18) * 57
    interior = t[1:] > t[:-1]
    args = sweep, ends, interior, forecasts, 2.55, 1.18, lambda: None
    clearance, times, ids = _actor_sweeps(*args)
    expected_clearance, expected_times, expected_ids = frozen._evaluate_actor_sweeps(*args)
    np.testing.assert_allclose(clearance, expected_clearance, rtol=0, atol=1e-9)
    np.testing.assert_allclose(times, expected_times, rtol=0, atol=1e-9)
    assert ids == expected_ids
    assert any(ids)


def test_semantic_road_hard_speed_cap():
    scene = _high_density_context(0, 42)
    grid, _ = OccupancyBuilder().build(
        observed_semantic_road_polygons_xy=scene.occupancy_evidence.known_free_polygons_xy,
    )
    state = BehaviorState.FOLLOW_REFERENCE
    kwargs = {
        "ego": replace(scene.ego_state, speed_mps=5.0), "route": scene.route_intent,
        "vehicle": scene.vehicle_dimensions, "occupancy_grid": grid, "predictions": (),
        "behavior": BehaviorDecision(state, state, 5.0, 0.0, None, None, None, None, "test"),
    }
    raws = []
    for speed in (5.0, 6.0):
        points = (TrajectoryPoint(0., 0., 0., 0., 0., 0., 0., 5., 0., 0.),
                  TrajectoryPoint(1., speed, 0., speed, 0., 0., 0., speed, 0., 0.))
        raws.append(RawCandidate(str(speed), "test", 0., speed, points, (5.0, speed), False, {}))
    expected = frozen.CandidateEvaluator().evaluate_batch(raws, **kwargs)
    computed = BatchFeasibilityEvaluatorV7().evaluate_batch(raws, **kwargs)
    assert computed == expected
    assert computed[0].is_feasible
    assert "semantic_road_speed_limit_exceeded" in computed[1].rejection_reasons


@pytest.mark.parametrize("enforced", [False, True])
def test_planner_v7_40ms_publication_deadline(planner_config, enforced):
    config = replace(planner_config, fallback=replace(planner_config.fallback, deadline_ms=40.0,
                                                      enforce_wallclock_deadline=enforced))
    scene = _high_density_context(0, 42)

    class Clock:
        now = 0.0

        def __call__(self):
            return self.now

    for engine_class in (PlanningEngine, ExperimentalPlanningEngineV7):
        clock = Clock()
        engine = engine_class(config, clock_fn=clock)
        build_occupancy = engine._build_occupancy

        def slow_occupancy(context):
            grid = build_occupancy(context)
            clock.now += 0.041
            return grid

        engine._build_occupancy = slow_occupancy
        result = engine.plan(scene)
        missed, late = _deadline_flags(result, 41.0, 40.0)
        assert missed and late == enforced and result.planning_latency_ms == 41.0
        assert (result.selected_candidate is None) == enforced
        if enforced:
            assert result.planner_state is BehaviorState.NO_VALID_PLAN
            assert _deadline_flags(result, 40.0, 40.0) == (True, True)


def test_matched_benchmark_report():
    report = run_matched_high_density_benchmark((0, 20), warmup=1, iterations=2, seed=61)
    assert report["deadline_ms"] == 40 and report["seed"] == 61
    for policy in ("unconstrained", "enforced"):
        for row in report[policy].values():
            for name in ("frozen", "v7"):
                metrics = row[name]
                for scope in ("compute_latency_ms", "caller_latency_ms"):
                    assert set(metrics[scope]) == {"mean", "p50", "p95", "p99", "max"}
                    assert all(isfinite(x) and x > 0 for x in metrics[scope].values())
                assert metrics["deadline_met"] + metrics["deadline_misses"] == 2
                assert metrics["deadline_misses"] >= metrics["late_plan_rejections"]
                assert 0 <= metrics["valid_plan_availability_pct"] <= 100
            assert isfinite(row["parity"]["max_clearance_diff_m"])
            assert {"behavior_state_match", "selected_candidate_id_match", "feasible_set_exact_match",
                    "collision_verdict_exact_match"} <= row["parity"].keys()
            if policy == "unconstrained":
                assert row["parity"]["matched_candidates_compared"] > 0
                assert row["parity"]["max_clearance_diff_m"] == 0.0
                assert all(value for key, value in row["parity"].items() if key.endswith("match"))


def _trace(record_ego, planning):
    return (record_ego["x_m"], record_ego["y_m"], record_ego["speed_mps"],
            planning["planner_state"], planning["selected_candidate_id"])


def _step_trace(step):
    frame = step.replay_frame
    return _trace(frame.ego_true, frame.planning_summary)


def _message_trace(message):
    payload = message["payload"]
    return _trace(payload["ground_truth"]["ego_true"], payload["planning"])


@pytest.fixture
def studio(monkeypatch):
    with TemporaryDirectory(prefix="aura_v7_") as temp:
        root = Path(temp)
        settings = replace(Settings.from_env(), replay_dirs=(("phase06", root / "replays"),))
        monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
        monkeypatch.setattr(main, "neural_singleton", NeuralSingleton())
        app = main.create_app(root / "registry.sqlite3")
        with TestClient(app, client=("127.0.0.1", 50000)) as client:
            yield client, app


def _json(response):
    assert response.is_success, response.text
    return response.json()


def _create(client, **options):
    return _json(client.post("/api/v1/sessions", json={"scenario_id": SCENARIO, "seed": 42, **options}))


def _control(client, session_id, action, **options):
    return _json(client.post(f"/api/v1/sessions/{session_id}/control", json={"action": action, **options}))["telemetry"]


def test_inspection_profiles_live_toggle_and_websocket_fanout(studio):
    client, app = studio
    spec = get_phase05_scenario(SCENARIO)
    direct = ClosedLoopSimulator(spec, seed=42)
    light = ResearchSimulatorAdapter(spec, seed=42, inspection_mode="lightweight")
    full = ResearchSimulatorAdapter(spec, seed=42)
    single = _create(client, inspection_mode="lightweight")["session_id"]
    toggled = _create(client, inspection_mode="lightweight")["session_id"]
    state = app.state.sessions.get(toggled)
    adapter, sim, clock = state.adapter, state.sim, state.sim.backend.clock
    route = f"/api/v1/sessions/{toggled}"
    path = f"/ws/v1/sessions/{toggled}/telemetry"
    assert client.post(f"{route}/control", json={"action": "set_inspection_mode"}).status_code == 422
    assert client.post(f"{route}/control", json={"action": "set_inspection_mode", "inspection_mode": "invalid"}).status_code == 422

    def inspect(step):
        return _json(client.get(f"{route}/planning", params={"step": step}))

    def wait_for_subscribers(count):
        deadline = perf_counter() + 3
        while len(state.subscribers) != count and perf_counter() < deadline:
            sleep(0.01)
        assert len(state.subscribers) == count

    initial = inspect(0)
    assert initial["candidates_available"] and initial["candidates"] and initial["occupancy_summary"]
    try:
        with client.websocket_connect(f"/ws/v1/sessions/{single}/telemetry") as one, client.websocket_connect(path) as first:
            assert _message_trace(one.receive_json()) == _message_trace(first.receive_json())
            for offset in range(0, 25, 5):
                with client.websocket_connect(path) as fast, client.websocket_connect(f"{path}?max_hz=1") as slow:
                    assert fast.receive_json()["frame_id"] == slow.receive_json()["frame_id"] == offset
                    assert len(state.subscribers) == 3
                    if offset in (5, 15):
                        mode = "full_research" if offset == 5 else "lightweight"
                        next_step = state._next_step
                        message = _control(client, toggled, "set_inspection_mode", inspection_mode=mode)
                        assert message["payload"]["inspection_mode"] == mode
                        assert message["reset_generation"] == 0 and message["frame_id"] == offset
                        assert state.adapter is adapter and state.sim is sim and state.sim.backend.clock is clock
                        assert state._next_step == next_step
                        assert first.receive_json()["payload"]["inspection_mode"] == mode
                        assert fast.receive_json()["payload"]["inspection_mode"] == mode
                    for step in range(offset + 1, offset + 6):
                        expected = _step_trace(direct.step())
                        assert _step_trace(light.step()) == _step_trace(full.step()) == expected
                        assert _message_trace(_control(client, single, "single_step")) == expected
                        assert _message_trace(_control(client, toggled, "single_step")) == expected
                        for ws in (one, first, fast):
                            message = ws.receive_json()
                            assert message["frame_id"] == step and _message_trace(message) == expected
                    # Wait for ASGI disconnect handling before TestClient cancels its portal task.
                    slow.close()
                    fast.close()
                    wait_for_subscribers(1)
            first.close()
            wait_for_subscribers(0)
        assert not state.subscribers
        historical = inspect(0)
        assert not historical["candidates_available"] and not historical["candidates"]
        assert historical["occupancy_summary"] is None and "summary counts only" in historical["unavailable_reason"]
        assert historical["candidate_count"] == initial["candidate_count"]
        assert inspect(10)["candidates_available"] and inspect(10)["occupancy_summary"]
        assert inspect(20)["candidates_available"] and inspect(25)["candidates_available"]
        summary = next(item for item in _json(client.get("/api/v1/sessions"))["sessions"] if item["session_id"] == toggled)
        assert summary["inspection_mode"] == "lightweight"
        timings = app.state.sessions.session_timings()
        assert timings.session_id == toggled and timings.inspection_mode == "lightweight" and timings.physics_steps_per_sec > 0
    finally:
        light.close()
        full.close()


def test_lightweight_storage_eviction_and_close_without_gc(monkeypatch):
    original_gc = gc.isenabled()
    gc.disable()
    adapter = ResearchSimulatorAdapter(get_phase05_scenario(SCENARIO), inspection_mode="lightweight")

    def unexpected_serialization(*args, **kwargs):
        pytest.fail("Lightweight stepping attempted full inspection serialization")

    monkeypatch.setattr(adapter, "_serialize_plan", unexpected_serialization)
    try:
        first = adapter.frame(0).planning
        assert first.is_lightweight_summary and first.result == first.artifacts == b"" and first.occupancy_grid is None
        original_artifacts = ref(adapter._latest_plan[1])
        for _ in range(10):
            adapter.step()
        assert original_artifacts() is None
        result_ref, artifacts_ref = ref(adapter._latest_plan[0]), ref(adapter._latest_plan[1])
        sim_ref = ref(adapter.sim)
        adapter.close()
        adapter.close()
        assert result_ref() is artifacts_ref() is sim_ref() is None
        assert adapter._latest_plan is None and not adapter.history
    finally:
        adapter.close()
        if original_gc:
            gc.enable()


def test_live_deadline_counters_use_attempts_and_reset(studio):
    client, app = studio
    session_id = _create(client, inspection_mode="lightweight")["session_id"]
    route = f"/api/v1/sessions/{session_id}"
    _json(client.post(f"{route}/fault", json={"fault_type": "planner_deadline_overrun", "params": {"latency_ms": 90}}))
    for _ in range(10):
        message = _control(client, session_id, "single_step")
    adapter = app.state.sessions.get(session_id).adapter
    ticks = adapter.sim._ticks
    safety = message["payload"]["safety"]
    assert safety["late_plan_rejections"] == sum(t.planner_late_discarded for t in ticks) == 1
    assert safety["planner_deadline_misses"] == sum(t.planner_deadline_missed for t in ticks) >= 1
    assert safety["controller_deadline_misses"] == sum(t.controller_deadline_missed for t in ticks)
    assert safety["valid_plan_availability_pct"] == 50.0
    assert message["payload"]["planning"]["deadline_missed"]
    assert message["payload"]["planning"]["late_plan_discarded"]
    reset = _control(client, session_id, "reset")["payload"]
    assert reset["inspection_mode"] == "lightweight" and reset["safety"]["late_plan_rejections"] == 0
    assert reset["safety"]["valid_plan_availability_pct"] == 100.0


def test_lightweight_headless_parity_over_benchmark_window():
    spec = get_phase05_scenario(SCENARIO)
    direct = ClosedLoopSimulator(spec, seed=42)
    adapter = ResearchSimulatorAdapter(spec, seed=42, inspection_mode="lightweight")
    try:
        for index in range(1, 271):
            direct_step = direct.step()
            observed_step = adapter.step()
            assert direct_step.replay_frame.step_index == observed_step.replay_frame.step_index == index
            assert _step_trace(direct_step) == _step_trace(observed_step)
    finally:
        adapter.close()
