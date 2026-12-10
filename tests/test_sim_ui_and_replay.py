"""End-to-end automated verification tests for the Phase 05 Interactive Research UI & HTTP API."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from simulation.app.server import create_simulator_server


def _http_get(url: str) -> tuple[int, bytes, str]:
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        return resp.status, resp.read(), resp.headers.get("Content-Type", "")


def _http_post_json(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_interactive_simulator_ui_api_state_consistency_camera_and_replay(tmp_path: Path) -> None:
    srv = create_simulator_server(
        host="127.0.0.1",
        port=0,
        initial_scenario_id="p5_nom_01_straight_follow",
        initial_mode="sim_oracle",
        seed=42,
        replay_dir=tmp_path,
    )
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        # 1. Serve HTML with persistent safety banner & 6 synchronized panels
        code, html_bytes, ctype = _http_get(f"{base}/")
        assert code == 200
        assert "text/html" in ctype
        html = html_bytes.decode("utf-8")
        assert "SIMULATION ONLY — EXPERIMENTAL RESEARCH" in html
        for panel_title in (
            "1. SYNTHETIC FRONT CAMERA",
            "2. NEURAL PERCEPTION",
            "3. SCIENTIFIC BEV",
            "4. 2.5D SIMULATION ENVIRONMENT",
            "5. PLANNING &amp; CONTROLLER TELEMETRY",
            "6. SCENARIO TIMELINE",
        ):
            assert panel_title in html

        # 2. Catalog has all 47 Phase 05 scenarios
        code, raw, _ = _http_get(f"{base}/api/catalog")
        assert code == 200
        catalog = json.loads(raw.decode("utf-8"))
        assert len(catalog["scenarios"]) == 47
        assert catalog["active_scenario_id"] == "p5_nom_01_straight_follow"

        # 3. Initial state & deterministic single-step progression
        _, raw_s0, _ = _http_get(f"{base}/api/state")
        s0 = json.loads(raw_s0.decode("utf-8"))
        assert s0["stream_kind"] == "live_simulation"
        assert s0["step_index"] == 0
        x0 = float(s0["ego_true"]["x_m"])

        for _ in range(10):
            code, res = _http_post_json(f"{base}/api/control", {"action": "single_step"})
            assert code == 200 and res["ok"] is True

        _, raw_s10, _ = _http_get(f"{base}/api/state")
        s10 = json.loads(raw_s10.decode("utf-8"))
        assert s10["step_index"] == 10
        assert s10["sim_time_sec"] == pytest.approx(0.20, abs=1e-6)
        assert float(s10["ego_true"]["x_m"]) > x0 + 0.5

        # 4. Synthetic front camera & neural overlay PNG endpoints return valid 640x480 RGB
        for endpoint in ("/api/camera.png", "/api/neural_overlay.png"):
            code, png_bytes, ctype = _http_get(f"{base}{endpoint}")
            assert code == 200 and ctype == "image/png"
            arr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert arr is not None and arr.shape == (480, 640, 3)

        # 5. Live fault injection
        code, fres = _http_post_json(f"{base}/api/fault", {"fault_type": "planner_deadline_overrun", "duration_sec": 1.0})
        assert code == 200 and fres["ok"] is True
        for _ in range(12):
            _http_post_json(f"{base}/api/control", {"action": "single_step"})

        # 6. Save & reload versioned replay; verify read-only playback isolation
        code, saved = _http_post_json(f"{base}/api/replay/save", {})
        assert code == 200 and saved["ok"] is True and saved["frames"] >= 20
        assert (tmp_path / saved["filename"]).exists()

        code, loaded = _http_post_json(f"{base}/api/replay/load", {"filename": saved["filename"]})
        assert code == 200 and loaded["ok"] is True

        _, raw_rep, _ = _http_get(f"{base}/api/state")
        rep_state = json.loads(raw_rep.decode("utf-8"))
        assert rep_state["stream_kind"] == "recorded_simulation_replay"
        assert rep_state["replay_cursor"] == 0

        # Fault injection MUST be blocked in read-only replay mode!
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _http_post_json(f"{base}/api/fault", {"fault_type": "perception_dropout", "duration_sec": 1.0})
        assert exc_info.value.code == 400

        # Scrub replay & verify recorded camera render
        code, seek_res = _http_post_json(f"{base}/api/replay/seek", {"step_index": 5})
        assert code == 200 and seek_res["state"]["replay_cursor"] == 5
        code, rep_png, _ = _http_get(f"{base}/api/camera.png")
        assert code == 200
        rep_img = cv2.imdecode(np.frombuffer(rep_png, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert rep_img is not None and rep_img.shape == (480, 640, 3)

        # 7. Scenario editor override & custom JSON loader
        code, ov = _http_post_json(
            f"{base}/api/control",
            {
                "action": "override_scenario",
                "target_speed_mps": 7.5,
                "duration_sec": 5.0,
                "ego_d0_m": 0.25,
                "ego_v0_mps": 6.0,
                "lighting_preset": "dusk",
                "seed": 77,
            },
        )
        assert code == 200 and ov["state"]["stream_kind"] == "live_simulation"
        assert ov["state"]["seed"] == 77
        assert ov["state"]["lighting_preset"] == "dusk"

        custom_manifest = {
            "scenario_id": "custom_ui_test_01",
            "suite": "dev",
            "category": "nominal",
            "description": "Custom JSON scenario loaded via UI API.",
            "road": {"road_id": "custom_r1", "geometry_type": "straight", "length_m": 120.0},
            "duration_sec": 4.0,
            "target_speed_mps": 8.0,
            "ego_v0_mps": 6.0,
        }
        code, cust = _http_post_json(
            f"{base}/api/control",
            {"action": "load_custom_json", "manifest_json": custom_manifest, "seed": 99},
        )
        assert code == 200 and cust["state"]["scenario_id"] == "custom_ui_test_01"
    finally:
        srv.manager.shutdown()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)


def test_r510_replay_cursor_sync_frame_keyed_images_save_guard_and_sanitization(tmp_path: Path) -> None:
    """R-510 P1-6 & P2-1: Cursor-scoped replay telemetry, ?step= images, blocked save, safe filenames & DOM."""
    srv = create_simulator_server(
        host="127.0.0.1",
        port=0,
        initial_scenario_id="p5_sanity_01_unavoidable_wall",
        initial_mode="sim_oracle",
        seed=42,
        replay_dir=tmp_path,
    )
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        # Verify HTML uses safe textContent (no innerHTML XSS sink for event entries)
        _, html_bytes, _ = _http_get(f"{base}/")
        html = html_bytes.decode("utf-8")
        assert "evDiv.innerHTML" not in html

        # Step past unavoidable collision (~0.37 s = ~19 ticks; run 24 ticks)
        for _ in range(24):
            code, _ = _http_post_json(f"{base}/api/control", {"action": "single_step"})
            assert code == 200

        _, raw_live_end, _ = _http_get(f"{base}/api/state")
        live_end = json.loads(raw_live_end.decode("utf-8"))
        assert live_end["collision_count"] >= 1

        # Save replay and load it back
        code, saved = _http_post_json(f"{base}/api/replay/save", {})
        assert code == 200 and saved["ok"] is True
        code, loaded = _http_post_json(f"{base}/api/replay/load", {"filename": saved["filename"]})
        assert code == 200 and loaded["ok"] is True

        # At frame 0, cursor-scoped collision_count MUST be 0, outcome == 'running', and RTF == None
        _, raw_f0, _ = _http_get(f"{base}/api/state")
        rep_f0 = json.loads(raw_f0.decode("utf-8"))
        assert rep_f0["stream_kind"] == "recorded_simulation_replay"
        assert rep_f0["replay_cursor"] == 0
        assert rep_f0["outcome"] == "running"
        assert rep_f0["collision_count"] == 0
        assert rep_f0["real_time_factor"] is None

        # Saving during replay playback MUST be blocked (HTTP 400)
        with pytest.raises(urllib.error.HTTPError) as exc_save:
            _http_post_json(f"{base}/api/replay/save", {})
        assert exc_save.value.code == 400

        # Seek to final frame: cursor-scoped collision_count reflects the recorded collision
        last_step = int(rep_f0["total_recorded_frames"]) - 1
        code, seek_end = _http_post_json(f"{base}/api/replay/seek", {"step_index": last_step})
        assert code == 200
        assert seek_end["state"]["collision_count"] >= 1
        assert seek_end["state"]["outcome"] == "collision"

        # Frame-keyed ?step= image endpoints must render distinct poses & distinct explicit replay overlay banner
        _, cam_s0, _ = _http_get(f"{base}/api/camera.png?step=0")
        _, cam_end, _ = _http_get(f"{base}/api/camera.png?step={last_step}")
        _, ov_s0, _ = _http_get(f"{base}/api/neural_overlay.png?step=0")
        assert cam_s0 != cam_end
        assert cam_s0 != ov_s0

        # Hostile scenario_id with path traversal must save safely inside replay_dir
        hostile_manifest = {
            "scenario_id": "../../outside/../bad_id",
            "suite": "dev",
            "category": "nominal",
            "description": "Path traversal filename sanitization check.",
            "road": {"road_id": "safe_r", "geometry_type": "straight", "length_m": 100.0},
            "duration_sec": 2.0,
            "target_speed_mps": 6.0,
            "ego_v0_mps": 5.0,
        }
        code, cust = _http_post_json(
            f"{base}/api/control",
            {"action": "load_custom_json", "manifest_json": hostile_manifest, "seed": 11},
        )
        assert code == 200
        _http_post_json(f"{base}/api/control", {"action": "single_step"})
        code, saved_safe = _http_post_json(f"{base}/api/replay/save", {})
        assert code == 200 and saved_safe["ok"] is True
        saved_path = (tmp_path / saved_safe["filename"]).resolve()
        assert saved_path.exists()
        assert saved_path.parent == tmp_path.resolve()
        assert ".." not in saved_safe["filename"]
        assert "/" not in saved_safe["filename"] and "\\" not in saved_safe["filename"]

        # R-511 P1-6: Replay deadline_misses counts unique 5 Hz late attempts (NOT 10x cached 50 Hz physics ticks!)
        code, sw = _http_post_json(
            f"{base}/api/control",
            {"action": "load_scenario", "scenario_id": "p5_nom_01_straight_follow", "seed": 42},
        )
        assert code == 200
        # Inject 0.45 s deadline overrun (covers planner ticks at t=0.0, 0.2, 0.4 -> 3 unique attempts over 25 physics ticks)
        code, _ = _http_post_json(f"{base}/api/fault", {"fault_type": "planner_deadline_overrun", "duration_sec": 0.45})
        assert code == 200
        for _ in range(25):
            _http_post_json(f"{base}/api/control", {"action": "single_step"})
        _, raw_dl_live, _ = _http_get(f"{base}/api/state")
        live_dl_misses = int(json.loads(raw_dl_live.decode("utf-8"))["deadline_misses"])
        assert 1 <= live_dl_misses <= 4

        code, saved_dl = _http_post_json(f"{base}/api/replay/save", {})
        assert code == 200 and saved_dl["ok"] is True
        code, _ = _http_post_json(f"{base}/api/replay/load", {"filename": saved_dl["filename"]})
        assert code == 200
        _, raw_dl_f0, _ = _http_get(f"{base}/api/state")
        rep_dl_f0 = json.loads(raw_dl_f0.decode("utf-8"))
        last_dl_step = int(rep_dl_f0["total_recorded_frames"]) - 1
        code, seek_dl = _http_post_json(f"{base}/api/replay/seek", {"step_index": last_dl_step})
        assert code == 200
        # Cursor-scoped replay deadline_misses MUST match live unique attempt count (NOT ~10x!)
        assert int(seek_dl["state"]["deadline_misses"]) == live_dl_misses
    finally:
        srv.manager.shutdown()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)
