import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import enumerate as enumerate_threads
from time import perf_counter
from types import SimpleNamespace
from weakref import ref

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

import backend.main as main
from backend.adapters.neural_singleton import NeuralSingleton
from backend.adapters.simulator_adapter import HEAVY_NEURAL_FRAME_CAPACITY, HISTORY_CAPACITY, ResearchSimulatorAdapter
from backend.config import PROVENANCE, Settings
from backend.contracts import CreateSessionRequest, SessionControlRequest, TelemetryMessageV6
from backend.presentation import FRAME_KINDS
from backend.security import ApiError, safe_path
from backend.services import telemetry
from backend.services.replay_service import ReplayTimeline
from backend.services.session_manager import ReplaySession
from backend.services.telemetry import Subscriber, TelemetryHub
from simulation.replay.recorder import ReplayStreamKind, save_replay
from simulation.scenarios.phase05_catalog import get_phase05_scenario

API = "/api/v1"
WS = "/ws/v1/sessions/{}/telemetry"


@pytest.fixture(scope="module")
def studio():
    with TemporaryDirectory(prefix="aura_ws_") as temp, pytest.MonkeyPatch.context() as patch:
        root = Path(temp)
        settings = replace(Settings.from_env(), replay_dirs=(("phase06", root / "replays"),))
        patch.setattr(main, "neural_singleton", NeuralSingleton())
        with pytest.MonkeyPatch.context() as settings_patch:
            settings_patch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
            app = main.create_app(root / "registry.sqlite3")
        with TestClient(app, client=("127.0.0.1", 50000)) as client:
            yield client, app, root


def create(client, **options):
    response = client.post(f"{API}/sessions", json=options)
    assert response.status_code == 201, response.text
    return response.json()["session_id"]


def control(client, sid, action):
    response = client.post(f"{API}/sessions/{sid}/control", json={"action": action})
    assert response.status_code == 200, response.text
    return response.json()["telemetry"]


def assert_error(response, status, code):
    assert response.status_code == status, response.text
    error = response.json()["error"]
    assert error["schema_version"] == "6.0.0" and error["provenance"] == PROVENANCE
    assert error["code"] == code and error["message"] and "details" in error


@pytest.fixture
def cyclic_gc_disabled():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("close", [False, True])
def test_adapter_releases_simulator_objects_before_cyclic_gc(cyclic_gc_disabled, close):
    adapter = ResearchSimulatorAdapter(get_phase05_scenario("p5_nom_01_straight_follow"))
    old_plan = ref(adapter.frame().planning)
    adapter.reset()
    assert old_plan() is None and adapter.frame().planning.step_index == 0
    assert adapter.render_png("camera")[1].startswith(b"\x89PNG")
    sim = adapter.sim
    refs = tuple(map(ref, (adapter, sim, sim.virtual_camera, adapter.frame())))
    if close:
        adapter.close()
        adapter.close()
        assert adapter.sim is None
        assert not (adapter.history or adapter._by_step or adapter._pngs or adapter._neural_outputs or adapter._heavy_frames)
        assert adapter._pending_plan is None and adapter._last_planning is None
        assert sim._observe_plan is None
        assert sim.planner.plan_with_artifacts.__self__ is sim.planner
    del sim, adapter
    assert all(reference() is None for reference in refs)


@pytest.mark.parametrize(("action", "field", "valid_value", "error_code"), [
    ("set_mode", "simulation_mode", "sim_perception_synthetic", "INVALID_SIMULATION_MODE"),
    ("set_controllers", "lateral_controller", "pure_pursuit", "INVALID_CONTROLLER"),
    ("set_policy", "execution_policy", "wall_clock_paced", "INVALID_EXECUTION_POLICY"),
])
def test_rebuild_releases_old_adapter_after_valid_settings(studio, cyclic_gc_disabled, action, field, valid_value, error_code):
    client, app, _ = studio
    sid = create(client)
    session = app.state.sessions.get(sid)
    previous = session.adapter
    refs = tuple(map(ref, (previous, previous.sim, previous.sim.virtual_camera)))
    path = f"{API}/sessions/{sid}/control"
    assert control(client, sid, "single_step")["frame_id"] == 1
    assert client.get(f"{API}/sessions/{sid}/frames/camera.png").status_code == 200

    assert_error(client.post(path, json={"action": action, field: "invalid"}), 422, error_code)
    assert session.adapter is previous and previous.frame().record.step_index == 1 and previous._pngs
    assert session.reset_generation == 0
    assert control(client, sid, "single_step")["frame_id"] == 2

    response = client.post(path, json={"action": action, field: valid_value})
    assert response.status_code == 200, response.text
    state = response.json()["telemetry"]
    assert (state["reset_generation"], state["frame_id"]) == (1, 0)
    assert previous.sim is None and not (previous.history or previous._pngs)
    del previous
    assert all(reference() is None for reference in refs)
    assert control(client, sid, "single_step")["frame_id"] == 1
    app.state.sessions.delete(sid)


def test_session_cycles_leave_no_sessions_workers_or_simulator_objects(studio, cyclic_gc_disabled):
    _, app, _ = studio
    manager = app.state.sessions
    existing = set(manager._sessions)
    workers = {thread for thread in enumerate_threads() if thread.name.startswith("aura-session-")}
    for _ in range(6):
        sid = manager.create(CreateSessionRequest(auto_start=True)).session_id
        session = manager.get(sid)
        assert session._worker.is_alive()
        manager.control(sid, SessionControlRequest(action="single_step"))
        reset = manager.control(sid, SessionControlRequest(action="reset"))
        assert (reset.telemetry.reset_generation, reset.telemetry.frame_id) == (1, 0)
        refs = tuple(map(ref, (session, session.adapter, session.sim, session.sim.virtual_camera, session._worker)))
        manager.delete(sid)
        assert not session._worker.is_alive()
        del session
        assert set(manager._sessions) == existing
        assert {thread for thread in enumerate_threads() if thread.name.startswith("aura-session-")} == workers
        assert all(reference() is None for reference in refs)


def test_replay_close_releases_camera_and_cached_pngs(studio, cyclic_gc_disabled):
    _, app, _ = studio
    manager = app.state.sessions
    live = manager.get("default")
    with live.lock:
        record = live.adapter.export_replay()
    timeline = ReplayTimeline("test-replay", record)
    session = ReplaySession("test-replay", manager.hub, timeline)
    assert timeline.render_png("camera", None)[1].startswith(b"\x89PNG")
    camera = ref(timeline._camera)
    assert timeline._pngs
    session.close()
    session.close()
    assert not timeline._pngs and timeline._camera is None and camera() is None


def test_websocket_exact_contract_reset_and_ground_truth_opt_out(studio):
    client, app, _ = studio
    sid = create(client)
    session = app.state.sessions.get(sid)
    path = WS.format(sid)
    with client.websocket_connect(f"{path}?max_hz=400&include_ground_truth=false", headers={"Origin": "http://localhost:3000"}) as ws:
        raw = ws.receive_json()
        assert set(raw) == {
            "schema_version", "session_id", "seq", "reset_generation", "sim_timestamp_sec", "source_timestamp_sec",
            "wall_timestamp_sec", "operating_mode", "stream_kind", "frame_id", "provenance", "data_age_sec",
            "validity_state", "stale", "backpressure", "payload",
        }
        first = TelemetryMessageV6.model_validate(raw)
        assert first.seq == 1 and first.frame_id == 0 and first.reset_generation == 0
        assert first.stream_kind == "live_simulation" and first.payload.ground_truth is None
        assert first.backpressure.delivered_messages == 1 and first.backpressure.queue_capacity == 16
        assert "road_preview" not in raw["payload"] and len(json.dumps(raw)) < 100_000
        assert next(iter(session.subscribers)).max_hz == 30
        control(client, sid, "single_step")
        second = TelemetryMessageV6.model_validate(ws.receive_json())
        assert (second.seq, second.frame_id, second.reset_generation) == (2, 1, 0)
        control(client, sid, "reset")
        third = TelemetryMessageV6.model_validate(ws.receive_json())
        assert (third.seq, third.frame_id, third.reset_generation) == (3, 0, 1)
        assert third.backpressure.delivered_messages == 3 and third.backpressure.send_hz <= 30.1


def test_subscriber_waits_for_deadline_after_early_wakeup(studio, monkeypatch):
    client, _, _ = studio
    message = TelemetryMessageV6.model_validate(client.get(f"{API}/sessions/default/state").json()["telemetry"])

    async def exercise():
        subscriber = Subscriber(TelemetryHub(16), asyncio.get_running_loop(), 30, True)
        now = 1.0
        deadline = now + 1 / subscriber.max_hz

        async def sleep(delay):
            nonlocal now
            assert delay > 0
            now = now + delay - 0.001 if now == 1.0 else now + delay

        subscriber.confirm_delivery(now, 0)
        subscriber.queue.put_nowait(message)
        monkeypatch.setattr(telemetry, "perf_counter", lambda: now)
        monkeypatch.setattr(telemetry, "asyncio", SimpleNamespace(sleep=sleep))

        assert await subscriber.next_message() is message
        assert now >= deadline

    asyncio.run(exercise())


def test_two_read_only_clients_do_not_advance_or_change_physics(studio):
    client, app, _ = studio
    options = {"scenario_id": "p5_dev_04_moving_lead_follow", "seed": 108, "simulation_mode": "sim_perception_synthetic"}
    unobserved, observed = create(client, **options), create(client, **options)
    before = app.state.neural.status()["load_count"]
    path = f"{WS.format(observed)}?max_hz=30"
    with client.websocket_connect(path) as first, client.websocket_connect(path) as second:
        assert first.receive_json()["frame_id"] == second.receive_json()["frame_id"] == 0
        for step in range(1, 13):
            headless = control(client, unobserved, "single_step")
            attached = control(client, observed, "single_step")
            assert attached["frame_id"] == headless["frame_id"] == step
            assert json.dumps(attached["payload"]["ground_truth"]["ego_true"], sort_keys=True) == json.dumps(
                headless["payload"]["ground_truth"]["ego_true"], sort_keys=True,
            )
            assert first.receive_json()["frame_id"] == second.receive_json()["frame_id"] == step
        assert app.state.neural.status()["load_count"] == before


def test_bounded_queue_preserves_latest_updates_and_counts_every_overflow(studio):
    client, _, _ = studio
    base = TelemetryMessageV6.model_validate(client.get(f"{API}/sessions/default/state").json()["telemetry"])

    async def exercise():
        hub = TelemetryHub(16)
        subscriber = Subscriber(hub, asyncio.get_running_loop(), 30, True)
        for i in range(43):
            subscriber.offer(base.model_copy(update={"frame_id": i}), perf_counter())
        await asyncio.sleep(0)
        assert subscriber.queue.maxsize == subscriber.queue.qsize() == 16
        assert hub.diagnostics().total_dropped_messages == subscriber.dropped_messages == 27
        for i in range(43, 48):
            subscriber.offer(base.model_copy(update={"frame_id": i}), perf_counter())
        await asyncio.sleep(0)
        assert subscriber.queue.qsize() == 16 and subscriber.dropped_messages == 32
        received = await subscriber.next_message()
        assert received.frame_id == 32
        prepared = subscriber.prepare(received, perf_counter())
        assert prepared.seq == prepared.backpressure.delivered_messages == 1
        assert prepared.backpressure.dropped_messages == 32 and prepared.backpressure.queue_depth == 15
        sent_at = perf_counter()
        subscriber.confirm_delivery(sent_at, (perf_counter() - sent_at) * 1000)
        subscriber.offer(base.model_copy(update={"frame_id": 0, "reset_generation": 1}), perf_counter())
        await asyncio.sleep(0)
        assert subscriber.queue.qsize() == 1 and subscriber.dropped_messages == 32
        reset = await subscriber.next_message()
        assert (reset.reset_generation, reset.frame_id) == (1, 0)
        stats = hub.diagnostics()
        assert stats.total_delivered_messages == 1 and stats.max_queue_depth == 16 and stats.send_latency_ms.p95 >= 0
        subscriber.close()
        await asyncio.sleep(0)
        assert await subscriber.next_message() is None

    asyncio.run(exercise())


def test_disconnect_and_session_deletion_reap_subscribers_and_tasks(studio):
    client, app, _ = studio
    sid = create(client)
    session = app.state.sessions.get(sid)

    async def socket_tasks():
        return {task.get_name() for task in asyncio.all_tasks() if task.get_name().startswith("aura-ws-")}

    with client.websocket_connect(WS.format(sid)) as ws:
        ws.receive_json()
        assert len(session.subscribers) == 1
        assert client.portal.call(socket_tasks) == {"aura-ws-send", "aura-ws-disconnect"}
    assert len(session.subscribers) == 0 and not client.portal.call(socket_tasks)


    with client.websocket_connect(WS.format(sid)) as ws:
        ws.receive_json()
        assert client.delete(f"{API}/sessions/{sid}").json()["deleted"]
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 1001
    stats = app.state.sessions.hub.diagnostics()
    assert stats.active_connections == 0 and stats.total_delivered_messages > 0
    assert len(session.subscribers) == 0 and not client.portal.call(socket_tasks)


def test_websocket_cannot_issue_session_controls(studio):
    client, app, _ = studio
    sid = create(client)
    with client.websocket_connect(WS.format(sid)) as ws:
        ws.receive_json()
        ws.send_json({"action": "start"})
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 1008
    session = app.state.sessions.get(sid)
    assert session.sim.step_index == 0 and not session.running and not session.subscribers


def test_neural_weights_are_lazy_shared_and_real_layers_are_available(studio, cyclic_gc_disabled):
    client, app, _ = studio
    neural = app.state.neural
    assert neural.status()["load_count"] == 0
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(create, client, scenario_id="p5_nom_01_straight_follow", simulation_mode="sim_neural_camera") for _ in range(2)]
        a, b = [future.result(timeout=90) for future in futures]
    major = neural.snapshot_stats()
    assert major["loaded"] and major["load_count"] == 1 and major["cold_start_ms"] > 0
    assert major["sample_count"] >= 1 and major["warm_inference_p95_ms"] > 0 and major["neural_fps"] > 0
    if major["device"] == "cuda":
        assert major["peak_cuda_mb"] > 0
    sa, sb = app.state.sessions.get(a), app.state.sessions.get(b)
    bridge_a, bridge_b = sa.sim.perception.neural_bridge, sb.sim.perception.neural_bridge
    assert bridge_a.bridge is bridge_b.bridge and bridge_a.orchestrator is not bridge_b.orchestrator
    assert bridge_a.orchestrator._tracker is not bridge_b.orchestrator._tracker
    assert bridge_a.orchestrator._tracker._tracks is not bridge_b.orchestrator._tracker._tracks
    assert bridge_a.orchestrator._tracker._tracks is not bridge_a.bridge.orchestrator._tracker._tracks
    assert bridge_a.orchestrator._segmentation is bridge_b.orchestrator._segmentation

    with client.websocket_connect(f"{WS.format(a)}?max_hz=30") as one, client.websocket_connect(WS.format(a)) as two:
        for ws in (one, two):
            initial = TelemetryMessageV6.model_validate(ws.receive_json())
            assert initial.payload.perception.available_frame_kinds == ["camera", "overlay", "detection", "segmentation", "depth"]
            assert initial.payload.perception.neural_metrics is not None
            assert not initial.payload.perception.contains_ground_truth
        for sid in (a, b):
            for _ in range(5):
                control(client, sid, "single_step")
        assert one.receive_json()["frame_id"] >= 1 and two.receive_json()["frame_id"] >= 1
    assert bridge_a._active_stream_id != bridge_b._active_stream_id
    assert bridge_a.orchestrator.get_telemetry_snapshot()["processed_frames"] == 2
    assert bridge_b.orchestrator.get_telemetry_snapshot()["processed_frames"] == 2
    for layer in ("segmentation", "depth"):
        response = client.get(f"{API}/sessions/{a}/frames/{layer}.png?step=5")
        assert response.status_code == 200 and response.content.startswith(b"\x89PNG")
        assert response.headers["x-aura-non-metric"] == ("true" if layer == "depth" else "false")
    assert client.get(f"{API}/readiness").json()["neural_bridge"]["load_count"] == 1
    # Collect cold-import tracebacks while both sessions are still open.
    gc.collect()
    with sa.lock:
        frame = sa.adapter.frame()
        camera = ref(sa.sim.virtual_camera)
        refs = tuple(map(ref, (sa, sa.adapter, sa.sim, frame, frame.neural)))
    del frame
    app.state.sessions.delete(a)
    assert bridge_a.on_frame is None and not sa.adapter._neural_outputs
    assert camera() is None
    del sa, bridge_a
    assert all(reference() is None for reference in refs)
    app.state.sessions.delete(b)


def test_neural_history_evicts_pixel_arrays_but_keeps_physics_inspection(studio, cyclic_gc_disabled):
    from simulation.sensors.neural_bridge import NeuralCameraStepOutput
    from simulation.sensors.virtual_camera import VirtualCameraFrame
    from src.contracts.perception import ValidityStatus
    from src.contracts.simulation import SimulationMode

    client, app, _ = studio
    sid = create(client, simulation_mode="sim_perception_synthetic")
    route = f"{API}/sessions/{sid}"
    session = app.state.sessions.get(sid)
    adapter = session.adapter
    initial = adapter.frame()
    adapter.sim.simulation_mode = SimulationMode.SIM_NEURAL_CAMERA
    records = {0: initial.record}

    def publish(camera_step):
        timestamp = camera_step * 0.02
        pixels = np.zeros((64, 64, 3), dtype=np.uint8)
        camera = VirtualCameraFrame(camera_step, timestamp, "fixture", pixels, "day")
        context = replace(initial.observation.context,
                          component_freshness={"depth": SimpleNamespace(is_stale=camera_step % 2 == 0)})
        obs = replace(initial.observation, context=context, physics_step_index=camera_step,
                      camera_frame=camera, overlay_rgb=pixels.copy())
        perception = SimpleNamespace(
            segmentation=SimpleNamespace(class_mask=pixels[:, :, 0]),
            depth=SimpleNamespace(relative_depth_map=np.ones((64, 64), dtype=np.float32)),
            detection=SimpleNamespace(validity_status=ValidityStatus.VALID, detections=[]),
            tracking=None, warnings=["test perception warning"],
        )
        output = NeuralCameraStepOutput(camera_step, timestamp, perception, None, None, context,
                                        0.0, 0.0, 0, 0, 1, True, ())
        with session.lock:
            adapter.sim._observation = obs
            adapter._capture_neural(output)
            for step in range(camera_step, camera_step + 5):
                records[step] = replace(initial.record, step_index=step, sim_time_sec=step * 0.02)
                adapter._record(records[step], planner_due=False)
        return tuple(map(ref, (obs, output, pixels, obs.overlay_rgb, perception.depth.relative_depth_map)))

    publish(1)
    refs = publish(6)
    old_frame = adapter.frame(10)
    plan_before = session.planning(10)
    for kind in FRAME_KINDS:
        assert client.get(f"{route}/frames/{kind}.png?step=10").status_code == 200

    last_camera_step = HISTORY_CAPACITY + 1
    for camera_step in range(11, last_camera_step, 5):
        publish(camera_step)
    first_heavy_step = last_camera_step - (HEAVY_NEURAL_FRAME_CAPACITY - 1) * 5
    perception_before = session.perception(first_heavy_step, [])
    assert perception_before.available_frame_kinds == list(FRAME_KINDS)
    assert perception_before.neural_lane_count == 1 and perception_before.neural_road_available
    latest_refs = publish(last_camera_step)

    assert all(reference() is None for reference in refs)
    assert all(reference() is not None for reference in latest_refs)
    assert len(adapter.history) == len(adapter._by_step) == HISTORY_CAPACITY
    assert adapter.frame(10) is old_frame
    assert session.planning(10) == plan_before
    assert session.perception(first_heavy_step, []) == perception_before
    for step, frame in enumerate(adapter.history, start=6):
        camera_step = step - (step - 1) % 5
        assert adapter.frame(step) is frame and frame.record is records[step]
        assert frame.planning is initial.planning and frame.neural_mode
        assert frame.camera_step == camera_step and frame.stale_observation == (camera_step % 2 == 0)
        if camera_step < first_heavy_step:
            assert frame.observation is None and frame.neural is None
            assert frame.available_layers == ["camera", "overlay"]
        else:
            assert frame.observation is not None and frame.neural is not None
            assert frame.available_layers == list(FRAME_KINDS)

    old_perception = session.perception(10, [])
    assert old_perception.available_frame_kinds == ["camera", "overlay"]
    assert old_perception.unavailable_frame_reasons.keys() == {"detection", "segmentation", "depth"}
    assert not old_perception.detections_2d
    assert not any(step == 10 for step, _ in adapter._pngs)
    for kind in FRAME_KINDS:
        recent = client.get(f"{route}/frames/{kind}.png?step={first_heavy_step}")
        assert recent.status_code == 200 and recent.content.startswith(b"\x89PNG")
        expired = client.get(f"{route}/frames/{kind}.png?step=10")
        if kind in ("camera", "overlay"):
            assert expired.status_code == 200 and expired.content.startswith(b"\x89PNG")
        else:
            assert_error(expired, 409, "FRAME_LAYER_UNAVAILABLE")
            assert f"most recent {HEAVY_NEURAL_FRAME_CAPACITY} neural frames" in expired.json()["error"]["message"]
    app.state.sessions.delete(sid)
    assert not adapter._heavy_frames


def test_pending_neural_outputs_are_bounded_before_observation_delivery():
    adapter = ResearchSimulatorAdapter(get_phase05_scenario("p5_nom_01_straight_follow"))
    for frame_id in range(HEAVY_NEURAL_FRAME_CAPACITY + 1):
        adapter._capture_neural(SimpleNamespace(frame_id=frame_id, timestamp_sec=float(frame_id)))
    assert list(adapter._neural_outputs) == [(i, float(i)) for i in range(1, HEAVY_NEURAL_FRAME_CAPACITY + 1)]


def test_data_age_is_stale_for_delayed_observations(studio):
    client, _, _ = studio
    sid = create(client)
    response = client.post(f"{API}/sessions/{sid}/fault", json={"fault_type": "sensor_delay", "params": {"delay_sec": 1.0}})
    assert response.status_code == 200
    for _ in range(25):
        msg = control(client, sid, "single_step")
    assert msg["sim_timestamp_sec"] == 0.5 and msg["data_age_sec"] > 0.45 and msg["stale"]


@pytest.mark.parametrize("origin", [
    "https://evil.example.com", "http://localhost.evil.example.com:3000", "http://127.0.0.1@evil.example.com",
    "http://localhost:3000/extra", "http://localhost:99999", "null", "file://localhost", "",
])
def test_untrusted_websocket_origin_is_rejected_before_accept(studio, origin):
    client, app, _ = studio
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(WS.format("default"), headers={"Origin": origin}):
            pytest.fail("Untrusted origin reached an accepted WebSocket")
    assert exc.value.code == 1008
    assert app.state.sessions.hub.diagnostics().active_connections == 0


def test_local_origin_and_cors_are_allowed(studio):
    client, app, _ = studio
    with client.websocket_connect(f"{WS.format('default')}?max_hz=0", headers={"Origin": "https://127.0.0.1:4242"}) as ws:
        assert ws.receive_json()["seq"] == 1
        assert next(iter(app.state.sessions.get("default").subscribers)).max_hz == 1
    preflight = client.options(f"{API}/sessions", headers={"origin": "http://localhost:3001", "access-control-request-method": "POST"})
    assert preflight.headers["access-control-allow-origin"] == "http://localhost:3001"
    assert_error(client.post(f"{API}/sessions", json={}, headers={"Origin": "https://evil.example.com"}), 403, "ORIGIN_FORBIDDEN")


def test_external_host_and_peer_are_rejected_with_loopback_settings(studio):
    client, app, _ = studio
    assert_error(client.get(f"{API}/health", headers={"Host": "evil.example.com"}), 403, "LOOPBACK_REQUIRED")

    async def non_loopback_peer():
        transport = httpx.ASGITransport(app=app, client=("192.0.2.3", 51321))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as http:
            assert_error(await http.get(f"{API}/health"), 403, "LOOPBACK_REQUIRED")

    asyncio.run(non_loopback_peer())


@pytest.mark.parametrize("path", [
    "../../configs/phase04_planning.yaml", "phase06/../../escape.json", "/tmp/evil.json", "C:/Windows/escape.json",
    r"C:\Windows\escape.json", r"phase06\..\escape.json", "phase06/NUL.json", "phase06/stream.json:stream",
])
def test_load_replay_rejects_unsafe_paths(studio, path):
    client, _, _ = studio
    assert_error(client.post(f"{API}/replays/load", json={"replay_id": path}), 422, "INVALID_PATH")


@pytest.mark.parametrize("filename", ["../escape.json", "C:escape.json", "phase06/escape.json", r"\\server\file.json"])
def test_save_replay_rejects_unsafe_filenames(studio, filename):
    client, _, _ = studio
    assert_error(client.post(f"{API}/replays/save", json={"session_id": "default", "filename": filename}), 422, "INVALID_PATH")


def test_symlink_cannot_escape_replay_root(studio):
    client, _, root = studio
    directory = root / "replays"
    directory.mkdir(exist_ok=True)
    external = root / "outside"
    external.mkdir()
    (external / "replay.json").write_text("{}", encoding="utf8")
    if os.name == "nt":
        from _winapi import CreateJunction

        CreateJunction(str(external), str(directory / "link"))
    else:
        (directory / "link").symlink_to(external, target_is_directory=True)
    assert_error(client.post(f"{API}/replays/load", json={"replay_id": "phase06/link/replay.json"}), 422, "INVALID_PATH")
    with pytest.raises(ApiError, match="leaves its allowed directory"):
        safe_path(directory, "link/replay.json")


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999", '"NaN"'])
def test_json_rejects_non_finite_values(studio, value):
    client, _, _ = studio
    body = '{"action":"set_speed","speed_multiplier":' + value + "}"
    response = client.post(f"{API}/sessions/default/control", content=body, headers={"Content-Type": "application/json"})
    assert_error(response, 422, "VALIDATION_ERROR")


def test_extra_fields_and_nested_nonfinite_values_are_rejected(studio):
    client, _, _ = studio
    assert_error(client.post(f"{API}/sessions", json={"worker_threads": 99}), 422, "VALIDATION_ERROR")
    response = client.post(f"{API}/sessions/default/fault", content='{"fault_type":"sensor_delay","params":{"delay_sec":-1e999}}',
                           headers={"Content-Type": "application/json"})
    assert_error(response, 422, "VALIDATION_ERROR")


def test_oversized_fixed_and_chunked_request_bodies(studio):
    client, app, _ = studio
    response = client.post(f"{API}/sessions", content=b" " * (2 * 1024 * 1024 + 1), headers={"Content-Type": "application/json"})
    assert_error(response, 413, "REQUEST_BODY_TOO_LARGE")

    async def oversized_chunks():
        async def body():
            for _ in range(33):
                yield b" " * 65536

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as http:
            result = await http.post(f"{API}/sessions", content=body(), headers={"Content-Type": "application/json"})
            assert "content-length" not in result.request.headers
            assert_error(result, 413, "REQUEST_BODY_TOO_LARGE")

    asyncio.run(oversized_chunks())


def test_passive_replay_has_no_access_to_live_control(studio):
    client, app, root = studio
    session = app.state.sessions.get("default")
    with session.lock:
        source = session.adapter.export_replay()
    passive = replace(source, metadata=replace(source.metadata, stream_kind=ReplayStreamKind.PASSIVE_REAL_WORLD_REPLAY.value), integrity_sha256="")
    save_replay(root / "replays" / "passive.json.gz", passive)
    response = client.post(f"{API}/replays/load", json={"replay_id": "phase06/passive.json.gz"})
    assert response.status_code == 200, response.text
    state = response.json()
    assert state["read_only"] and state["stream_kind"] == "passive_real_world_replay"
    assert state["telemetry"]["payload"]["ground_truth"] is None
    path = f"{API}/sessions/{state['session_id']}"
    assert_error(client.post(f"{path}/control", json={"action": "start"}), 409, "REPLAY_READ_ONLY")
    assert_error(client.post(f"{path}/fault", json={"fault_type": "sensor_freeze"}), 409, "REPLAY_READ_ONLY")
    assert_error(client.get(f"{path}/frames/camera.png"), 404, "FRAME_LAYER_UNAVAILABLE")
    assert_error(client.post(f"{API}/sessions", json={"simulation_mode": "PASSIVE_REAL_WORLD_REPLAY"}), 409, "REPLAY_READ_ONLY")
    live = replace(source, metadata=replace(source.metadata, stream_kind=ReplayStreamKind.LIVE_SIMULATION.value), integrity_sha256="")
    save_replay(root / "replays" / "forbidden_live.json.gz", live)
    assert_error(client.post(f"{API}/replays/load", json={"replay_id": "phase06/forbidden_live.json.gz"}), 422, "REPLAY_INTEGRITY_FAILED")


def test_settings_refuse_non_loopback_bind_without_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("AURA_BACKEND_HOST", "0.0.0.0")
    monkeypatch.delenv("AURA_ALLOW_NON_LOCALHOST", raising=False)
    with pytest.raises(ValueError, match="AURA_ALLOW_NON_LOCALHOST=1"):
        Settings.from_env()
    assert Settings(host="::1").port == 8000
    monkeypatch.setenv("AURA_ALLOW_NON_LOCALHOST", "true")
    with pytest.raises(ValueError, match="AURA_ALLOW_NON_LOCALHOST=1"):
        Settings.from_env()
    monkeypatch.setenv("AURA_ALLOW_NON_LOCALHOST", "1")
    assert Settings.from_env().host == "0.0.0.0"
