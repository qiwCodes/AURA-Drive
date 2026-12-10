import csv
from dataclasses import replace
import gzip
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from fastapi.testclient import TestClient
from PIL import Image
import pytest

import backend.main as main
from backend.adapters.neural_singleton import NeuralSingleton
from backend.adapters.simulator_adapter import ResearchSimulatorAdapter
from backend.config import DEFAULT_SCENARIO, FROZEN_SHA256, PHASE06_ASSETS, PROVENANCE, Settings
from backend.contracts import DiagnosticsResponse, ErrorEnvelope, HardwareResponse, SessionStateResponse
from backend.scenarios import DEFAULT_SCENARIO_BASE
from simulation.core.closed_loop import ClosedLoopSimulator
from simulation.scenarios.phase05_catalog import ALL_PHASE05_SCENARIOS, get_phase05_scenario
from src.evaluation.detection_metrics import DETECTION_METRIC_DEFINITIONS
from src.simulation_adapters import SimulatorFaultPolicy

API = "/api/v1"
LEAD_SCENARIO = "p5_dev_04_moving_lead_follow"


@pytest.fixture(scope="module")
def studio():
    with TemporaryDirectory(prefix="aura_api_") as temp, pytest.MonkeyPatch.context() as patch:
        tmp = Path(temp)
        settings = Settings.from_env()
        settings = replace(settings, replay_dirs=(("phase06", tmp / "replays"), *settings.replay_dirs[1:]))
        patch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
        patch.setattr(main, "neural_singleton", NeuralSingleton())
        app = main.create_app(tmp / "experiments.sqlite3")
        with TestClient(app) as client:
            yield client, app, tmp


def require(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


def error(response, status, code):
    body = ErrorEnvelope.model_validate(require(response, status)).error
    assert (body.schema_version, body.provenance, body.code) == ("6.0.0", PROVENANCE, code)
    return body


def create(client, **kwargs):
    response = require(client.post(f"{API}/sessions", json=kwargs), 201)
    SessionStateResponse.model_validate(response)
    return response


def control(client, session_id, action, **values):
    return require(client.post(f"{API}/sessions/{session_id}/control", json={"action": action, **values}))


def advance(client, session_id, count):
    for _ in range(count):
        state = control(client, session_id, "single_step")
    return state


def until(get, predicate):
    deadline = monotonic() + 4
    while monotonic() < deadline:
        result = get()
        if predicate(result):
            return result
        sleep(0.015)
    pytest.fail("The requested state was not reached within 4 seconds")


def assert_png(response, *, step, stream="live_simulation", non_metric=False):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-aura-frame-step"] == str(step)
    assert response.headers["x-aura-stream-kind"] == stream
    assert response.headers["x-aura-non-metric"] == str(non_metric).lower()
    with Image.open(BytesIO(response.content)) as image:
        assert (image.format, image.size) == ("PNG", (640, 480))
        image.verify()


def test_health_readiness_and_hardware(studio, monkeypatch):
    client, app, _ = studio
    health = require(client.get(f"{API}/health"))
    assert health | {"uptime_sec": 0, "server_pid": 0} == {
        "status": "ok", "schema_version": "6.0.0", "provenance": PROVENANCE, "uptime_sec": 0, "server_pid": 0,
    }
    assert health["uptime_sec"] >= 0 and health["server_pid"] > 0
    from backend.config import FROZEN_SEGMENTATION_CHECKPOINT

    full = client.get(f"{API}/readiness")
    ready = require(client.get(f"{API}/readiness", params={"profile": "synthetic"}))
    checkpoint = ready["frozen_hashes"][FROZEN_SEGMENTATION_CHECKPOINT]
    assert full.status_code == (200 if checkpoint["match"] else 503)
    assert full.json()["ready"] == checkpoint["match"]
    assert ready["ready"] and ready["checks"] == {"frozen_hashes_ok": checkpoint["match"], "scenarios_loaded": 47,
                                                 "experiment_db_ok": True, "hardware_probe_ok": True}
    for path, digest in FROZEN_SHA256.items():
        verified = ready["frozen_hashes"][path]
        assert verified["expected"] == digest
        if path != FROZEN_SEGMENTATION_CHECKPOINT:
            assert verified == {"expected": digest, "actual": digest, "match": True}
    assert ready["neural_bridge"] == {"loaded": False, "load_count": 0, "device": "unloaded"}
    hardware = HardwareResponse.model_validate(require(client.get(f"{API}/hardware")))
    json.dumps(hardware.model_dump(), allow_nan=False)
    assert 0 < hardware.host.ram_used_gb <= hardware.host.ram_total_gb
    assert hardware.host.process_rss_mb > 0 and hardware.host.cpu_count_logical > 0
    assert hardware.gpu.neural_vram_budget_mb == 3584
    assert client.get(f"{API}/readiness", params={"profile": "unknown"}).status_code == 422
    for path in (FROZEN_SEGMENTATION_CHECKPOINT, "configs/phase04_planning.yaml"):
        hashes = app.state.frozen_hashes[path]
        with monkeypatch.context() as changes:
            changes.setitem(hashes, "actual", "0" * 64)
            changes.setitem(hashes, "match", False)
            response = client.get(f"{API}/readiness", params={"profile": "synthetic"})
            assert response.status_code == 503 and not response.json()["ready"]


def test_model_registry_reads_reconciliation_sources(studio):
    client, _, _ = studio
    body = require(client.get(f"{API}/models"))
    assert body["detection_metric_definitions"] == DETECTION_METRIC_DEFINITIONS
    limitations_path = PHASE06_ASSETS / "known_limitations_ledger.json"
    assert len(body["known_limitations"]) == 8
    if limitations_path.is_file():
        assert body["known_limitations"] == json.loads(limitations_path.read_bytes())["limitations"]
    else:
        assert all(row["evidence"]["status"] == "unavailable" for row in body["known_limitations"])
    assert len(body["reconciliation_summary"]["f01_provenance"]["phase05_artifact_provenance"]) == 2
    assert all(config["verified"] for config in body["frozen_configs"])
    weights = [model for model in body["models"] if model["sha256"]]
    assert len(weights) == 3
    assert all(model["status"] in {"missing", "verified"} for model in weights)
    assert all(model["verified"] == (model["status"] == "verified") for model in weights)
    assert any("NON-METRIC" in (model["non_metric_warning"] or "") for model in weights)


def test_catalog_and_paused_default_use_real_simulator(studio):
    client, _, _ = studio
    body = require(client.get(f"{API}/scenarios"))
    assert body["total"] == sum(body["suites"].values()) == 47
    assert {row["scenario_id"] for row in body["scenarios"]} == {spec.scenario_id for spec in ALL_PHASE05_SCENARIOS}
    spec = get_phase05_scenario(LEAD_SCENARIO)
    detail = require(client.get(f"{API}/scenarios/{spec.scenario_id}"))
    assert detail["manifest"] == json.loads(json.dumps(spec.to_manifest_dict()))
    error(client.get(f"{API}/scenarios/missing"), 404, "SCENARIO_NOT_FOUND")

    state = require(client.get(f"{API}/sessions/default/state"))
    p = state["telemetry"]["payload"]
    assert not state["read_only"] and p["paused"] and not p["running"]
    assert (p["scenario_id"], p["step_index"]) == (DEFAULT_SCENARIO, 0)
    assert p["ego_observed"]["v_mps"] == get_phase05_scenario(DEFAULT_SCENARIO_BASE).ego_v0_mps
    assert state["road_preview"]["centerline_xy"]
    assert "road_preview" not in p


def test_experimental_overrides_are_canonical_and_leave_frozen_scenario_intact(studio):
    client, _, _ = studio
    baseline = require(client.get(f"{API}/scenarios/{LEAD_SCENARIO}"))
    params = {"duration_sec": 1, "target_speed_mps": 3.5, "ego_v0_mps": 1, "lighting_preset": "dusk",
              "enforce_planner_deadline": False, "planner_deadline_ms": 200}
    first = create(client, scenario_id=LEAD_SCENARIO, parameter_overrides=params)
    second = create(client, scenario_id=LEAD_SCENARIO, parameter_overrides=dict(reversed(list(params.items()))))
    p = first["telemetry"]["payload"]
    assert p["is_experimental_manifest"] and p["experimental_manifest_id"].startswith(f"exp_{LEAD_SCENARIO}_")
    assert p["experimental_manifest_id"] == second["telemetry"]["payload"]["experimental_manifest_id"]
    assert p["duration_sec"] == 1 and p["lighting_preset"] == "dusk" and p["planning"]["deadline_ms"] == 200
    assert p["ego_observed"]["v_mps"] == 1
    assert require(client.get(f"{API}/scenarios/{LEAD_SCENARIO}")) == baseline
    assert not create(client, scenario_id=LEAD_SCENARIO)["telemetry"]["payload"]["is_experimental_manifest"]


def custom_manifest(**values):
    return {"scenario_id": "custom_road", "description": "Synthetic test scenario", "duration_sec": 1.2, "target_speed_mps": 5.0,
            "road": {"road_id": "custom_curve", "geometry_type": "curve", "length_m": 90, "curve_radius_m": 80},
            "actors": [{"actor_id": "lead", "canonical_class": "car", "follow_road_frenet": True, "s0_m": 24}],
            "faults": [{"fault_type": "controller_delay", "start_sec": 0.4, "end_sec": 0.8, "params": {"hold_steps": 2}}],
            **values}


def test_custom_manifest_constructs_simulation_components(studio):
    client, app, _ = studio
    body = create(client, custom_manifest=custom_manifest())
    p = body["telemetry"]["payload"]
    assert p["is_experimental_manifest"] and p["experimental_manifest_id"].startswith("exp_custom_road_")
    sim = app.state.sessions.get(body["session_id"]).sim
    assert sim.road.spec.geometry_type == "curve" and sim.scenario.actors[0].actor_id == "lead"
    assert sim.scenario.faults[0].params == {"hold_steps": 2}


@pytest.mark.parametrize("invalid", [
    {"duration_sec": 0},
    {"road": {"road_id": "bad", "geometry_type": "polyline", "custom_waypoints_xy": [[0, 0], [0, 0]]}},
    {"road": {"road_id": "bad", "length_m": 2500, "sample_step_m": 0.0001}},
    {"actors": [{"actor_id": "lead", "canonical_class": "car", "follow_road_frenet": True}]},
    {"faults": [{"fault_type": "unknown_fault"}]},
    {"unrecognized_field": 3},
])
def test_invalid_custom_manifest_is_rejected(studio, invalid):
    client, _, _ = studio
    error(client.post(f"{API}/sessions", json={"custom_manifest": custom_manifest(**invalid)}), 422, "INVALID_MANIFEST")


def test_live_controls_and_worker_lifecycle(studio):
    client, app, _ = studio
    sid = create(client, scenario_id=LEAD_SCENARIO)["session_id"]
    route = f"{API}/sessions/{sid}"
    state = lambda: require(client.get(f"{route}/state"))["telemetry"]
    step_one = control(client, sid, "single_step")["telemetry"]
    assert step_one["frame_id"] == 1 and step_one["payload"]["paused"]
    assert control(client, sid, "set_speed", speed_multiplier=4.0)["telemetry"]["payload"]["speed_multiplier"] == 4.0
    assert control(client, sid, "start")["telemetry"]["payload"]["running"]
    until(state, lambda current: current["frame_id"] >= 3)
    worker = app.state.sessions.get(sid)._worker
    paused = control(client, sid, "pause")["telemetry"]
    assert paused["payload"]["outcome"] == "simulator_paused"
    sleep(0.04)
    assert state()["frame_id"] == paused["frame_id"]
    control(client, sid, "resume")
    until(state, lambda current: current["frame_id"] > paused["frame_id"])
    assert app.state.sessions.get(sid)._worker is worker

    reset = control(client, sid, "reset", seed=123)["telemetry"]
    assert (reset["reset_generation"], reset["frame_id"], reset["payload"]["seed"]) == (1, 0, 123)
    mode = control(client, sid, "set_mode", simulation_mode="sim_perception_synthetic")["telemetry"]
    assert mode["reset_generation"] == 2 and mode["operating_mode"] == "sim_perception_synthetic"
    assert not mode["payload"]["perception"]["contains_ground_truth"]
    policy = control(client, sid, "set_policy", execution_policy="wall_clock_paced")["telemetry"]
    assert policy["payload"]["execution_policy"] == "wall_clock_paced"
    new = control(client, sid, "set_controllers", lateral_controller="pure_pursuit", longitudinal_controller="proportional")["telemetry"]
    assert new["payload"]["control"]["lateral_controller"] == "pure_pursuit"
    assert new["payload"]["control"]["longitudinal_controller"] == "proportional"
    assert require(client.delete(route))["deleted"] and not worker.is_alive()
    error(client.get(f"{route}/state"), 404, "SESSION_NOT_FOUND")


def test_physical_standstill_is_separate_from_pause(studio):
    client, _, _ = studio
    state = create(client, parameter_overrides={"ego_v0_mps": 0, "target_speed_mps": 0})
    sid = state["session_id"]
    assert not state["telemetry"]["payload"]["is_standstill"]
    running = control(client, sid, "start")["telemetry"]["payload"]
    assert running["running"] and running["is_standstill"] and running["outcome"] == "running"
    paused = control(client, sid, "pause")["telemetry"]["payload"]
    assert paused["paused"] and not paused["is_standstill"] and paused["outcome"] == "simulator_paused"


def test_collision_survives_pausing_the_session(studio):
    client, _, _ = studio
    sid = create(client, scenario_id="p5_sanity_01_unavoidable_wall", auto_start=True)["session_id"]
    url = f"{API}/sessions/{sid}/state"
    body = until(lambda: require(client.get(url)), lambda s: s["telemetry"]["validity_state"] == "COLLISION")
    assert body["telemetry"]["payload"]["safety"]["collision_count"] >= 1
    paused = control(client, sid, "pause")["telemetry"]
    assert paused["validity_state"] == "COLLISION" and paused["payload"]["outcome"] == "collision"


@pytest.mark.parametrize(("fault_type", "outcome"), [
    ("planner_deadline_overrun", "deadline_termination"), ("planner_no_valid_plan", "no_valid_plan_termination"),
])
def test_adapter_preserves_distinct_frozen_termination_outcomes(fault_type, outcome):
    spec = replace(get_phase05_scenario(DEFAULT_SCENARIO_BASE), duration_sec=0.8, ego_v0_mps=0.0, target_speed_mps=0.0)
    adapter = ResearchSimulatorAdapter(spec, fault_policy=SimulatorFaultPolicy(terminate_on_deadline=True, terminate_on_no_plan=True))
    adapter.sim.inject_live_fault(fault_type)
    while not adapter.sim.is_finished:
        adapter.step()
    assert adapter.frame().record.outcome == adapter.sim._evaluation.termination_reason == outcome


def test_planning_captures_rejected_candidates_and_fault_publications(studio):
    client, _, _ = studio
    sid = create(client, scenario_id=LEAD_SCENARIO)["session_id"]
    route = f"{API}/sessions/{sid}"
    initial = require(client.get(f"{route}/planning?step=0"))
    assert initial["candidates_available"] and initial["candidate_count"] == len(initial["candidates"])
    assert 0 < initial["feasible_candidate_count"] < initial["candidate_count"]
    assert len([c for c in initial["candidates"] if c["is_selected"]]) == 1
    assert all(c["rejection_reasons"] or c["constraint_violations"] for c in initial["candidates"] if not c["is_feasible"])
    assert initial["occupancy_summary"]["state_counts"] and initial["predictions"]

    fault = require(client.post(f"{route}/fault", json={"fault_type": "planner_no_valid_plan"}))
    assert fault["active_faults"][0]["fault_type"] == "planner_no_valid_plan"
    assert advance(client, sid, 10)["telemetry"]["validity_state"] == "NO_VALID_PLAN"
    no_plan = require(client.get(f"{route}/planning"))
    assert no_plan["is_no_valid_plan"] and not no_plan["candidates_available"] and not no_plan["candidates"]
    assert require(client.delete(f"{route}/faults"))["cleared"]
    assert require(client.get(f"{route}/state"))["telemetry"]["payload"]["safety"]["active_faults"] == []
    require(client.post(f"{route}/fault", json={"fault_type": "planner_deadline_overrun", "params": {"latency_ms": 90}}))
    advance(client, sid, 10)
    late = require(client.get(f"{route}/planning?step=20"))
    assert late["late_plan_discarded"] and late["deadline_missed"] and late["acceptance_status"] == "rejected_late_plan"
    assert late["measured_latency_ms"] > 0 and late["compute_latency_ms"] >= 90
    assert not any(c["is_selected"] for c in late["candidates"])
    assert require(client.get(f"{route}/planning?step=0")) == initial


def test_perception_modes_and_real_frame_layers(studio):
    client, _, _ = studio
    sid = create(client, scenario_id=LEAD_SCENARIO, simulation_mode="sim_perception_synthetic")["session_id"]
    route = f"{API}/sessions/{sid}"
    body = require(client.get(f"{route}/perception?step=0"))
    assert not body["contains_ground_truth"] and body["ground_truth_comparison"] is None
    assert body["available_frame_kinds"] == ["camera", "overlay", "detection"]
    assert body["detections_2d"] and body["detections_2d"][0]["source"] == "OBSERVED ACTORS (NON-NEURAL)"
    assert body["detections_2d"][0]["confidence"] is None
    frames = {kind: client.get(f"{route}/frames/{kind}.png?step=0") for kind in body["available_frame_kinds"]}
    for response in frames.values():
        assert_png(response, step=0)
    assert len({response.content for response in frames.values()}) == 3
    advance(client, sid, 6)
    assert client.get(f"{route}/frames/detection.png?step=0").content == frames["detection"].content
    assert body["unavailable_frame_reasons"].keys() == {"segmentation", "depth"}
    for kind in ("segmentation", "depth"):
        error(client.get(f"{route}/frames/{kind}.png?step=0"), 404, "FRAME_LAYER_UNAVAILABLE")
    error(client.get(f"{route}/frames/camera.png?step=900"), 404, "FRAME_NOT_FOUND")


def test_replay_roundtrip_playback_read_only_and_tamper_detection(studio):
    client, _, temp = studio
    sid = create(client, scenario_id=LEAD_SCENARIO)["session_id"]
    advance(client, sid, 10)
    saved = require(client.post(f"{API}/replays/save", json={"session_id": sid, "filename": "verified_roundtrip.json"}))
    assert saved["saved"] and len(saved["integrity_sha256"]) == 64 and saved["frame_count"] == 11
    catalog = require(client.get(f"{API}/replays"))["replays"]
    assert any(row["replay_id"] == saved["replay_id"] and row["sha256_verified"] for row in catalog)
    body = require(client.post(f"{API}/replays/load", json={"replay_id": saved["replay_id"]}))
    rid = body["session_id"]
    live_path, replay_path = f"{API}/sessions/{rid}", f"{API}/replays/{rid}/control"
    assert body["read_only"] and body["stream_kind"] == "recorded_simulation_replay"
    assert body["replay_info"]["unavailable_layers"] == ["segmentation", "depth"]
    assert body["replay_info"]["integrity_sha256"] == saved["integrity_sha256"]

    def playback(action, **kwargs):
        return require(client.post(replay_path, json={"action": action, **kwargs}))["telemetry"]

    assert playback("step_forward")["frame_id"] == 1
    assert playback("step_backward")["frame_id"] == 0
    assert playback("seek", time_sec=0.08)["frame_id"] == 4
    assert playback("seek", step_index=2)["frame_id"] == 2
    assert playback("set_speed", speed_multiplier=0.25)["payload"]["speed_multiplier"] == 0.25
    assert playback("play")["payload"]["running"]
    assert playback("pause")["payload"]["paused"]
    plan = require(client.get(f"{live_path}/planning?step=2"))
    assert not plan["candidates_available"] and plan["unavailable_reason"] and not plan["candidates"]
    assert_png(client.get(f"{live_path}/frames/camera.png?step=2"), step=2, stream="recorded_simulation_replay")
    error(client.get(f"{live_path}/frames/overlay.png?step=2"), 404, "FRAME_LAYER_UNAVAILABLE")
    for response in (client.post(f"{live_path}/control", json={"action": "reset"}),
                     client.post(f"{live_path}/fault", json={"fault_type": "sensor_freeze"}),
                     client.delete(f"{live_path}/faults"), client.post(f"{API}/replays/save", json={"session_id": rid})):
        error(response, 409, "REPLAY_READ_ONLY")
    error(client.post(f"{API}/replays/save", json={"session_id": sid, "filename": "verified_roundtrip.json"}), 409, "REPLAY_ALREADY_EXISTS")

    path = temp / "replays" / "verified_roundtrip.json.gz"
    payload = json.loads(gzip.decompress(path.read_bytes()))
    payload["frames"][0]["ego_true"]["x_m"] += 0.5
    path.write_bytes(gzip.compress(json.dumps(payload).encode()))
    error(client.post(f"{API}/replays/load", json={"replay_id": saved["replay_id"]}), 422, "REPLAY_INTEGRITY_FAILED")


def test_phase07_replay_metadata_is_optional_and_integrity_protected(studio):
    client, _, temp = studio
    sid = create(client, inspection_mode="lightweight")["session_id"]
    advance(client, sid, 1)
    for versioned in (False, True):
        filename = f"phase07_extension_{versioned}"
        saved = require(client.post(f"{API}/replays/save", json={
            "session_id": sid, "filename": filename, "include_phase07_metadata": versioned,
        }))
        loaded = require(client.post(f"{API}/replays/load", json={"replay_id": saved["replay_id"]}))
        assert loaded["read_only"] and loaded["replay_info"]["integrity_sha256"] == saved["integrity_sha256"]
        if not versioned:
            assert "phase07" not in loaded["replay_info"]
            continue
        assert loaded["replay_info"]["phase07"] == {
            "schema_version": "7.0.0", "inspection_profile_at_export": "lightweight",
        }
        path = temp / "replays" / f"{filename}.json.gz"
        document = json.loads(gzip.decompress(path.read_bytes()))
        document["performance_summary"]["phase07"]["inspection_profile_at_export"] = "full_research"
        path.write_bytes(gzip.compress(json.dumps(document).encode()))
        error(client.post(f"{API}/replays/load", json={"replay_id": saved["replay_id"]}), 422, "REPLAY_INTEGRITY_FAILED")


def test_phase07r_diagnostic_telemetry_and_replay_preserve_measured_state(studio):
    client, _, temp = studio
    old = create(client)
    assert old["telemetry"]["payload"]["phase07r"] is None
    live = create(client, phase07r_evaluation=True)
    evidence = live["telemetry"]["payload"]["phase07r"]
    assert evidence["executed_occupancy"]["interval_status"] == "initial"
    assert evidence["executed_occupancy"]["entered_unknown"] is None
    assert evidence["route_metrics"] is None
    assert evidence["publication_attempt"]["budget_ms"] == 40
    saved = require(client.post(f"{API}/replays/save", json={"session_id": live["session_id"], "filename": "phase07r_roundtrip"}))
    loaded = require(client.post(f"{API}/replays/load", json={"replay_id": saved["replay_id"]}))
    assert loaded["read_only"]
    assert loaded["telemetry"]["payload"]["phase07r"]["executed_occupancy"] == evidence["executed_occupancy"]
    route = loaded["replay_info"]["evaluation_summary"]["phase07r"]["route_metrics"]
    assert route["schema_version"] == "7.1.0-route-metrics"
    assert route["phase07_progress_criterion_met"] is False and route["absolute_progress_criterion_met"] is False
    path = temp / "replays" / "phase07r_roundtrip.json.gz"
    document = json.loads(gzip.decompress(path.read_bytes()))
    document["frames"][0]["perception_summary"]["executed_occupancy"]["entered_unknown"] = False
    path.write_bytes(gzip.compress(json.dumps(document).encode()))
    error(client.post(f"{API}/replays/load", json={"replay_id": saved["replay_id"]}), 422, "REPLAY_INTEGRITY_FAILED")


def test_verified_archive_records_and_comparison_exports(studio):
    client, app, _ = studio
    archive_url = f"{API}/experiments?source=phase05_archived_eval&limit=200"
    archive = require(client.get(archive_url))
    assert archive["total"] == 103
    assert {row["artifact_path"].split("/")[-1] for row in archive["experiments"]} == {
        "phase05_eval_results.json", "neural_camera_eval_results.json",
    }
    app.state.registry.initialize(app.state.settings.artifact_dir, require(client.get(f"{API}/models"))["reconciliation_summary"])
    assert require(client.get(archive_url))["total"] == archive["total"]

    rows = []
    notes = 'Time-series notes, "verified"\nsecond line'
    for mode in ("sim_oracle", "sim_oracle", "sim_perception_synthetic"):
        sid = create(client, scenario_id=LEAD_SCENARIO, simulation_mode=mode)["session_id"]
        advance(client, sid, 1)
        rows.append(require(client.post(f"{API}/experiments/record", json={"session_id": sid, "notes": notes}), 201))
    ids = [row["experiment_id"] for row in rows]
    assert require(client.get(f"{API}/experiments/{ids[0]}")) == rows[0]
    filtered = require(client.get(f"{API}/experiments", params={"source": "phase06_live", "mode": "sim_oracle",
                                                               "scenario_id": LEAD_SCENARIO, "suite": "dev", "limit": 1}))
    assert filtered["total"] >= 2 and len(filtered["experiments"]) == 1
    good = require(client.post(f"{API}/experiments/compare", json={"experiment_ids": ids[:2]}))["compatibility"]
    assert good == {"is_directly_comparable": True, "differences": [], "warning_count": 0}
    bad = require(client.post(f"{API}/experiments/compare", json={"experiment_ids": [ids[0], ids[2], archive["experiments"][0]["experiment_id"]]}))["compatibility"]
    assert not bad["is_directly_comparable"] and {"simulation_mode", "source", "protocol"} <= {d["field"] for d in bad["differences"]}
    assert bad["warning_count"] == len(bad["differences"])
    exported = client.get(f"{API}/experiments/export?format=json")
    assert "attachment" in exported.headers["content-disposition"]
    assert rows[0] in require(exported)
    exported = client.get(f"{API}/experiments/export?format=csv")
    assert "attachment" in exported.headers["content-disposition"] and "\r\n" in exported.text
    csv_row = next(row for row in csv.DictReader(StringIO(exported.text)) if row["experiment_id"] == ids[0])
    assert csv_row["notes"] == notes and json.loads(csv_row["metrics_json"])["evaluation"]["scenario_id"] == LEAD_SCENARIO


def test_completed_run_is_recorded_only_once(studio):
    client, _, _ = studio
    sid = create(client, parameter_overrides={"duration_sec": 0.06}, auto_start=True)["session_id"]
    until(lambda: require(client.get(f"{API}/sessions/{sid}/state")), lambda s: s["telemetry"]["payload"]["is_finished"])
    url = f"{API}/experiments/record"
    one = require(client.post(url, json={"session_id": sid}), 201)
    two = require(client.post(url, json={"session_id": sid, "notes": "completion verified"}), 201)
    assert one["experiment_id"] == two["experiment_id"] and one["maneuver_acceptance_v6_passed"] is not None
    assert two["notes"] == "completion verified"


def test_phase07_ablation_archive_compares_profiles_in_the_same_run(tmp_path):
    from backend.services.experiment_registry import ExperimentRegistry

    phase07 = tmp_path / "phase07"
    phase07.mkdir()
    row = {"scenario_tag": "moving_lead__dusk", "seed": 42, "evaluator_outcome": "physical_standstill",
           "collision_count": 0, "min_clearance_m": None, "total_progress_m": 3.0, "cte_rmse_m": 0.1,
           "speed_rmse_mps": 0.4, "rtf": 0.5}
    doc = {"schema_version": "7.0.0-workstream-d-temporal-memory", "generated_utc": "2026-12-10T00:00:00+00:00",
           "evaluator_version": "test", "execution_policy": "deterministic_sim_time", "gpu_name": "test GPU",
           "config_sha256": {"simulation": "sim-hash", "planner": "planner-hash"},
           "per_profile_scenarios": {"without_memory": [row], "with_memory": [row]}}
    archive = phase07 / "workstream_d_temporal_road_memory.json"
    archive.write_text(json.dumps(doc), encoding="utf-8")
    registry = ExperimentRegistry(tmp_path / "runs.sqlite3")
    registry.initialize(tmp_path / "phase05", {})
    total, experiments = registry.list(source="phase07_archived_eval")
    assert total == 2
    assert {record.metrics_json["profile"] for record in experiments} == {"without_memory", "with_memory"}
    ids = [e.experiment_id for e in experiments]
    assert registry.compare(ids).compatibility.is_directly_comparable

    doc["generated_utc"] = "2026-12-10T01:00:00+00:00"
    archive.write_text(json.dumps(doc), encoding="utf-8")
    registry.initialize(tmp_path / "phase05", {})
    _, all_records = registry.list(source="phase07_archived_eval")
    comparison = registry.compare([all_records[0].experiment_id, ids[0]])
    assert [diff.field for diff in comparison.compatibility.differences] == ["artifact_sha256"]


def test_diagnostics_are_real_and_memory_is_versioned(studio):
    client, _, _ = studio
    body = until(lambda: require(client.get(f"{API}/diagnostics")), lambda d: d["memory_stability_v6"]["sample_count"] >= 2)
    result = DiagnosticsResponse.model_validate(body)
    assert result.active_session_timings.planner_ms.p50 > 0 and result.active_session_timings.sensor_ms.p95 > 0
    assert result.websocket.queue_capacity == 16 and result.websocket.active_connections == 0
    assert result.memory_stability_v6["schema_version"] == "6.0.0-memory-semantics"
    assert {"status", "proven_stable", "net_drift_mb", "peak_above_start_mb", "post_trough_rebound_mb"} <= result.memory_stability_v6.keys()
    json.dumps(result.model_dump(), allow_nan=False)


@pytest.mark.parametrize("mode", ["sim_oracle", "sim_perception_synthetic"])
def test_adapter_observers_preserve_bit_identical_ego_physics(mode):
    scenario = get_phase05_scenario(LEAD_SCENARIO)
    reference = ClosedLoopSimulator(scenario, simulation_mode=mode, seed=278)
    adapter = ResearchSimulatorAdapter(scenario, simulation_mode=mode, seed=278)
    for step in range(43):
        expected = reference.step().snapshot.ego_true
        actual = adapter.step().snapshot.ego_true
        assert json.dumps(actual.to_dict(), sort_keys=True) == json.dumps(expected.to_dict(), sort_keys=True)
        if step % 11 == 0:
            assert adapter.render_png("overlay", step)[1].startswith(b"\x89PNG")
