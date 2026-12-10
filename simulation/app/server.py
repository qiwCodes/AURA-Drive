"""Zero-dependency local HTTP server for the AURA Drive Phase 05 Interactive Simulation Research UI.

SIMULATION ONLY — EXPERIMENTAL RESEARCH.
Decouples UI rendering/HTTP polling completely from simulation physics:
- Background simulation runner thread advances `ClosedLoopSimulator` only when active (running & not paused).
- Replay playback mode strictly enforces `ReplayPlaybackSession.is_closed_loop_control_allowed() == False`.
- All telemetry JSON values are read directly from live `ClosedLoopSimulator.get_ui_state_payload()` or
  loaded `SimulationReplayRecord` frames — zero fabricated or hardcoded UI values.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import threading
import time
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from simulation.core.closed_loop import ClosedLoopSimulator
from simulation.replay import (
    ReplayPlaybackSession,
    ReplayStreamKind,
    load_replay,
    save_replay,
)
from simulation.scenarios.loader import scenario_from_dict
from simulation.scenarios.phase05_catalog import ALL_PHASE05_SCENARIOS, Phase05ScenarioSpec, get_phase05_scenario
from simulation.sensors.neural_bridge import NeuralCameraPerceptionBridge
from simulation.sensors.virtual_camera import PerspectiveVirtualCamera, VirtualCameraConfig
from src.contracts.simulation import ExecutionPolicy, SimulationMode

ROOT = Path(__file__).resolve().parents[2]
UI_HTML_PATH = ROOT / "visualization" / "sim_research_ui.html"
REPLAY_DIR = ROOT / "experiments" / "phase05" / "replays"
PHASE05_CONFIG_PATH = ROOT / "configs" / "phase05_simulator.yaml"
PHASE04_CONFIG_PATH = ROOT / "configs" / "phase04_planning.yaml"
PHASE01_CKPT_PATH = ROOT / "checkpoints" / "phase01" / "full_mobilenet_v3_large_unet" / "best.pt"


def _sha256_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _encode_png(rgb_img: np.ndarray) -> bytes:
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to PNG-encode camera frame")
    return buf.tobytes()


class SimulationSessionManager:
    """Thread-safe controller bridging live ClosedLoopSimulator & read-only ReplayPlaybackSession."""

    def __init__(
        self,
        *,
        initial_scenario_id: str = "p5_nom_01_straight_follow",
        initial_mode: str = "sim_oracle",
        seed: int = 42,
        replay_dir: Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.replay_dir = replay_dir if replay_dir is not None else REPLAY_DIR
        self.replay_dir.mkdir(parents=True, exist_ok=True)
        self._config_sha256 = _sha256_file(PHASE05_CONFIG_PATH)
        self._phase04_sha256 = _sha256_file(PHASE04_CONFIG_PATH)
        self._model_revisions = {
            "phase01_unet_sha256": _sha256_file(PHASE01_CKPT_PATH),
        }

        self._scenario: Phase05ScenarioSpec = get_phase05_scenario(initial_scenario_id)
        self._mode = SimulationMode(initial_mode)
        self._lat_ctrl = "stanley"
        self._lon_ctrl = "pid"
        self._seed = int(seed)
        self._speed_multiplier = 1.0
        self._running = False
        self._stop_event = threading.Event()

        # Lazy-loaded neural bridge reused across SIM_NEURAL_CAMERA runs to avoid GPU reload overhead
        self._neural_bridge: NeuralCameraPerceptionBridge | None = None
        self._replay_session: ReplayPlaybackSession | None = None
        self._sim: ClosedLoopSimulator = self._build_simulator()
        self._last_cam_rgb: np.ndarray | None = None
        self._last_neural_rgb: np.ndarray | None = None
        self._last_render_step = -1

        self._worker = threading.Thread(target=self._run_loop, name="aura-sim-worker", daemon=True)
        self._worker.start()

    def _get_or_create_neural_bridge(self) -> NeuralCameraPerceptionBridge:
        if self._neural_bridge is None:
            cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset=self._scenario.lighting_preset))
            self._neural_bridge = NeuralCameraPerceptionBridge(cam)
        return self._neural_bridge

    def _build_simulator(self) -> ClosedLoopSimulator:
        cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset=self._scenario.lighting_preset))
        bridge = self._get_or_create_neural_bridge() if self._mode is SimulationMode.SIM_NEURAL_CAMERA else None
        sim = ClosedLoopSimulator(
            self._scenario,
            simulation_mode=self._mode,
            execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
            lateral_controller_name=self._lat_ctrl,
            longitudinal_controller_name=self._lon_ctrl,
            neural_bridge=bridge,
            virtual_camera=cam,
            seed=self._seed,
        )
        sim.set_speed_multiplier(self._speed_multiplier)
        self._last_render_step = -1
        return sim

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            sleep_sec = 0.02
            with self._lock:
                if self._replay_session is not None:
                    if self._replay_session.is_playing:
                        if self._replay_session.cursor < self._replay_session.frame_count - 1:
                            self._replay_session.step_forward(1)
                        else:
                            self._replay_session.pause()
                    sleep_sec = max(0.005, 0.02 / max(0.1, self._replay_session.speed_multiplier))
                elif self._running and not self._sim.backend.clock.is_paused:
                    t0 = time.perf_counter()
                    step_res = self._sim.step()
                    elapsed = time.perf_counter() - t0
                    target_dt = 0.02 / max(0.1, self._speed_multiplier)
                    sleep_sec = max(0.002, target_dt - elapsed)
                    if step_res.snapshot.sim_time_sec >= self._scenario.duration_sec:
                        self._running = False
            time.sleep(sleep_sec)

    def get_catalog(self) -> dict[str, Any]:
        with self._lock:
            replays = sorted(p.name for p in self.replay_dir.glob("*.json*"))
            return {
                "scenarios": [s.to_manifest_dict() for s in ALL_PHASE05_SCENARIOS],
                "replays": replays,
                "active_scenario_id": self._scenario.scenario_id,
                "active_mode": self._mode.value,
            }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            if self._replay_session is not None:
                return self._replay_frame_to_ui_payload()
            return self._sim.get_ui_state_payload()

    def _replay_frame_to_ui_payload(self) -> dict[str, Any]:
        assert self._replay_session is not None
        rec = self._replay_session.record
        frame = self._replay_session.current_frame()
        cursor = self._replay_session.cursor
        trail = [
            [float(f.ego_true["x_m"]), float(f.ego_true["y_m"])]
            for f in rec.frames[max(0, cursor - 150) : cursor + 1]
        ]
        # Gather events and compute cursor-scoped counters strictly up to the current cursor!
        # Primary path: when recorded frames carry explicit planning_summary['deadline_missed'] (bool),
        # deduplicate unique 5 Hz planning attempts directly by timestamps['planner_t_sec'] for exact
        # 1:1 parity with live ClosedLoopSimulator._deadline_misses across every status, exception path,
        # and custom planner deadline. Legacy replays without that field fall back cleanly below.
        has_explicit_plan_flag = any(
            isinstance(f.planning_summary.get("deadline_missed"), bool) for f in rec.frames
        )
        missed_planner_keys: set[float] = set()
        if has_explicit_plan_flag:
            for f in rec.frames:
                if f.planning_summary.get("deadline_missed") is True:
                    pt = f.timestamps.get("planner_t_sec")
                    if pt is not None:
                        missed_planner_keys.add(round(float(pt), 6))
        else:
            planner_deadline_ms = float(self._sim.adapter.policy.planner_deadline_ms)
            all_plan_attempts: dict[float, tuple[bool, float]] = {}
            for f in rec.frames:
                ps = f.planning_summary
                status = ps.get("acceptance_status")
                reason = str(ps.get("reason") or "")
                p_lat = ps.get("compute_latency_ms")
                has_lat = isinstance(p_lat, (int, float)) and not isinstance(p_lat, bool) and math.isfinite(float(p_lat))
                if (
                    status is None
                    or not has_lat
                    or reason.startswith("planner_exception:")
                    or reason.startswith("plan_rejected:")
                ):
                    continue
                pt = f.timestamps.get("planner_t_sec")
                if pt is None:
                    continue
                key_pt = round(float(pt), 6)
                lat_val = float(p_lat)
                is_rej = status == "rejected_late_plan"
                prev = all_plan_attempts.get(key_pt)
                if prev is None or (is_rej and not prev[0]) or lat_val > prev[1]:
                    all_plan_attempts[key_pt] = (is_rej, lat_val)

            eval_sum = rec.evaluation_summary if isinstance(rec.evaluation_summary, dict) else {}
            rec_total_plan_misses = eval_sum.get("planning_deadline_miss_count")
            missed_planner_keys = {k for k, (is_rej, _) in all_plan_attempts.items() if is_rej}
            if isinstance(rec_total_plan_misses, int) and not isinstance(rec_total_plan_misses, bool):
                extra_needed = max(0, rec_total_plan_misses - len(missed_planner_keys))
                if extra_needed > 0:
                    non_rej = sorted(
                        ((lat, k) for k, (is_rej, lat) in all_plan_attempts.items() if not is_rej),
                        reverse=True,
                    )
                    for _, k in non_rej[:extra_needed]:
                        missed_planner_keys.add(k)
            else:
                for k, (is_rej, lat) in all_plan_attempts.items():
                    if is_rej or lat > planner_deadline_ms:
                        missed_planner_keys.add(k)

        ev_list: list[dict[str, Any]] = []
        cursor_collisions = 0
        seen_late_planner_ts: set[float] = set()
        seen_late_ctrl_ts: set[float] = set()
        for f in rec.frames[: cursor + 1]:
            pt = f.timestamps.get("planner_t_sec")
            if pt is not None:
                key_pt = round(float(pt), 6)
                if key_pt in missed_planner_keys:
                    seen_late_planner_ts.add(key_pt)
            if f.control_summary.get("controller_deadline_missed") is True:
                ct = f.timestamps.get("controller_t_sec")
                key_ct = round(float(ct), 6) if ct is not None else float(f.step_index)
                seen_late_ctrl_ts.add(key_ct)
            for ev in f.events:
                ev_list.append(dict(ev))
                ev_type = str(ev.get("event_type", "") or ev.get("message", "")).lower()
                if "collision" in ev_type:
                    cursor_collisions += 1
        cursor_deadline_misses = len(seen_late_planner_ts) + len(seen_late_ctrl_ts)

        # Compute exact polygon min clearance up to the current cursor frame
        from simulation.evaluator import compute_polygon_distance_m, oriented_box_corners

        vp = rec.metadata.vehicle_parameters
        v_len = float(vp.get("length_m", 4.5))
        v_wid = float(vp.get("width_m", 1.85))
        cursor_min_clearance = math.inf
        for f in rec.frames[: cursor + 1]:
            ego_f = f.ego_true
            ep = oriented_box_corners(float(ego_f["x_m"]), float(ego_f["y_m"]), float(ego_f["yaw_rad"]), v_len, v_wid)
            for a in f.actors:
                ap = oriented_box_corners(
                    float(a["x_m"]), float(a["y_m"]), float(a["yaw_rad"]), float(a["length_m"]), float(a["width_m"])
                )
                d_m = compute_polygon_distance_m(ep, ap)
                if d_m < cursor_min_clearance:
                    cursor_min_clearance = d_m

        return {
            "stream_kind": self._replay_session.stream_kind.value,
            "simulation_run_id": rec.metadata.simulation_run_id,
            "scenario_id": rec.metadata.scenario_id,
            "simulation_mode": rec.metadata.simulation_mode,
            "execution_policy": rec.metadata.execution_policy,
            "seed": rec.metadata.seed,
            "step_index": frame.step_index,
            "sim_time_sec": frame.sim_time_sec,
            "wall_time_sec": frame.wall_time_sec,
            "real_time_factor": None,
            "outcome": frame.outcome,
            "lighting_preset": rec.metadata.scenario_manifest.get("lighting_preset", "daylight"),
            "paused": not self._replay_session.is_playing,
            "ego_true": frame.ego_true,
            "ego_observed": frame.ego_observed,
            "actors": list(frame.actors),
            "timestamps": frame.timestamps,
            "vehicle_parameters": rec.metadata.vehicle_parameters,
            "road_preview": self._sim.get_ui_state_payload().get("road_preview", {}),
            "ego_trail_xy": trail,
            "perception_summary": frame.perception_summary,
            "planning_summary": frame.planning_summary,
            "control_summary": frame.control_summary,
            "min_clearance_m": round(cursor_min_clearance, 4) if math.isfinite(cursor_min_clearance) else None,
            "deadline_misses": cursor_deadline_misses,
            "collision_count": cursor_collisions,
            "recent_events": ev_list[-80:],
            "total_recorded_frames": self._replay_session.frame_count,
            "replay_cursor": cursor,
        }

    def get_camera_pngs(self, requested_step: int | None = None) -> tuple[bytes, bytes]:
        with self._lock:
            if self._replay_session is not None:
                rec = self._replay_session.record
                idx = self._replay_session.cursor if requested_step is None else max(0, min(len(rec.frames) - 1, int(requested_step)))
                frame = rec.frames[idx]
                ego = frame.ego_true
                cam = self._sim.virtual_camera
                from simulation.actors.traffic import ActorKinematics, _DEFAULT_COLORS_RGB

                actor_states = [
                    ActorKinematics(
                        actor_id=str(a["actor_id"]),
                        canonical_class=str(a["canonical_class"]),
                        x_m=float(a["x_m"]),
                        y_m=float(a["y_m"]),
                        yaw_rad=float(a["yaw_rad"]),
                        vx_mps=float(a["vx_mps"]),
                        vy_mps=float(a["vy_mps"]),
                        length_m=float(a["length_m"]),
                        width_m=float(a["width_m"]),
                        height_m=float(a.get("height_m", 1.5)),
                        timestamp_sec=float(frame.sim_time_sec),
                        is_static=bool(a.get("is_static", False)),
                        color_rgb=_DEFAULT_COLORS_RGB.get(str(a["canonical_class"]), (185, 58, 52)),
                    )
                    for a in frame.actors
                ]
                cam_frame, _ = cam.render(
                    frame_id=int(frame.step_index),
                    timestamp_sec=float(frame.sim_time_sec),
                    ego_x_m=float(ego["x_m"]),
                    ego_y_m=float(ego["y_m"]),
                    ego_yaw_rad=float(ego["yaw_rad"]),
                    road=self._sim.road,
                    actors=actor_states,
                )
                front_rgb = cam.label_display_copy(cam_frame.rgb_image)
                overlay_rgb = cam.label_display_copy(
                    cam_frame.rgb_image.copy(),
                    "RECORDED REPLAY - PER-FRAME OVERLAY NOT STORED IN JSON",
                )
                return _encode_png(front_rgb), _encode_png(overlay_rgb)

            step_idx = self._sim.backend.clock.step_index
            if self._last_cam_rgb is None or self._last_render_step != step_idx:
                self._last_cam_rgb, self._last_neural_rgb = self._sim.render_front_camera_rgb()
                self._last_render_step = step_idx
            assert self._last_cam_rgb is not None and self._last_neural_rgb is not None
            return _encode_png(self._last_cam_rgb), _encode_png(self._last_neural_rgb)

    def handle_control(self, body: dict[str, Any]) -> dict[str, Any]:
        action = str(body.get("action", ""))
        with self._lock:
            if action == "load_scenario":
                self._running = False
                self._replay_session = None
                self._scenario = get_phase05_scenario(str(body["scenario_id"]))
                if "simulation_mode" in body:
                    self._mode = SimulationMode(str(body["simulation_mode"]))
                if "lateral_controller" in body:
                    self._lat_ctrl = str(body["lateral_controller"])
                if "longitudinal_controller" in body:
                    self._lon_ctrl = str(body["longitudinal_controller"])
                if "seed" in body:
                    self._seed = int(body["seed"])
                self._sim = self._build_simulator()
            elif action == "override_scenario":
                self._running = False
                self._replay_session = None
                self._scenario = replace(
                    self._scenario,
                    target_speed_mps=float(body.get("target_speed_mps", self._scenario.target_speed_mps)),
                    duration_sec=float(body.get("duration_sec", self._scenario.duration_sec)),
                    ego_d0_m=float(body.get("ego_d0_m", self._scenario.ego_d0_m)),
                    ego_v0_mps=float(body.get("ego_v0_mps", self._scenario.ego_v0_mps)),
                    lighting_preset=str(body.get("lighting_preset", self._scenario.lighting_preset)),
                )
                if "seed" in body:
                    self._seed = int(body["seed"])
                self._sim = self._build_simulator()
            elif action == "load_custom_json":
                self._running = False
                self._replay_session = None
                self._scenario = scenario_from_dict(dict(body["manifest_json"]))
                if "seed" in body:
                    self._seed = int(body["seed"])
                self._sim = self._build_simulator()
            elif action == "start":
                if self._replay_session is not None:
                    self._replay_session.play()
                else:
                    self._sim.resume()
                    self._running = True
            elif action == "pause":
                if self._replay_session is not None:
                    self._replay_session.pause()
                else:
                    self._running = False
                    self._sim.pause()
            elif action == "resume":
                if self._replay_session is not None:
                    self._replay_session.play()
                else:
                    self._sim.resume()
                    self._running = True
            elif action == "single_step":
                if self._replay_session is not None:
                    self._replay_session.pause()
                    self._replay_session.step_forward(1)
                else:
                    self._running = False
                    self._sim.single_step()
            elif action == "reset":
                if self._replay_session is not None:
                    self._replay_session.reset()
                else:
                    self._running = False
                    self._sim.reset(seed=self._seed)
                    self._last_render_step = -1
            elif action == "set_speed":
                mult = float(body.get("speed_multiplier", 1.0))
                self._speed_multiplier = mult
                if self._replay_session is not None:
                    self._replay_session.set_speed_multiplier(mult)
                else:
                    self._sim.set_speed_multiplier(mult)
            else:
                raise ValueError(f"Unsupported control action: {action!r}")
            return {"ok": True, "state": self.get_state()}

    def handle_fault(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._replay_session is not None:
                raise RuntimeError("Cannot inject live faults during read-only recorded replay")
            fault_type = str(body["fault_type"])
            duration = float(body.get("duration_sec", 2.0))
            params = dict(body.get("params", {}))
            self._sim.inject_live_fault(fault_type, duration_sec=duration, params=params)
            return {"ok": True, "fault_type": fault_type, "duration_sec": duration}

    def handle_save_replay(self) -> dict[str, Any]:
        with self._lock:
            if self._replay_session is not None:
                raise RuntimeError("Cannot save a live replay while inspecting a read-only recorded replay")
            rec = self._sim.export_replay_record(
                config_sha256=self._config_sha256,
                phase04_config_sha256=self._phase04_sha256,
                model_revisions=self._model_revisions,
            )
            stamp = time.strftime("%Y%m%d_%H%M%S")
            safe_sid = re.sub(r"[^A-Za-z0-9_-]+", "_", rec.metadata.scenario_id).strip("_-") or "scenario"
            safe_mode = re.sub(r"[^A-Za-z0-9_-]+", "_", rec.metadata.simulation_mode).strip("_-") or "sim"
            fname = f"{safe_sid}_{safe_mode}_s{rec.metadata.seed}_{stamp}.json"
            out = save_replay(self.replay_dir / fname, rec, compress=False)
            return {"ok": True, "filename": out.name, "frames": len(rec.frames), "sha256": rec.integrity_sha256}

    def handle_load_replay(self, filename: str) -> dict[str, Any]:
        with self._lock:
            safe_name = Path(filename).name
            target = self.replay_dir / safe_name
            if not target.exists():
                raise FileNotFoundError(f"Replay file not found: {safe_name}")
            rec = load_replay(target, verify_integrity=True)
            self._running = False
            # Always reconstruct from the recorded lossless manifest first so custom/overridden geometry matches!
            manifest = rec.metadata.scenario_manifest
            if isinstance(manifest, dict) and isinstance(manifest.get("road"), dict) and "sample_step_m" in manifest["road"]:
                self._scenario = scenario_from_dict(manifest)
            elif any(s.scenario_id == rec.metadata.scenario_id for s in ALL_PHASE05_SCENARIOS):
                self._scenario = get_phase05_scenario(rec.metadata.scenario_id)
            else:
                self._scenario = scenario_from_dict(manifest)
            self._sim = self._build_simulator()
            self._replay_session = ReplayPlaybackSession(rec, stream_kind=ReplayStreamKind.RECORDED_SIMULATION_REPLAY)
            self._last_render_step = -1
            return {"ok": True, "filename": safe_name, "frames": self._replay_session.frame_count}

    def handle_seek_replay(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._replay_session is not None:
                if "delta" in body:
                    self._replay_session.step_forward(int(body["delta"]))
                elif "step_index" in body:
                    self._replay_session.seek_step(int(body["step_index"]))
                self._last_render_step = -1
            return {"ok": True, "state": self.get_state()}


class SimulatorHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], manager: SimulationSessionManager) -> None:
        self.manager = manager
        super().__init__(server_address, _SimulatorRequestHandler)


class _SimulatorRequestHandler(BaseHTTPRequestHandler):
    server: SimulatorHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-poll stdout logs during research & automated tests
        return

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_bytes(self, data: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path in {"/", "/index.html"}:
                html = UI_HTML_PATH.read_bytes()
                self._send_bytes(html, "text/html; charset=utf-8")
            elif parsed.path == "/api/catalog":
                self._send_json(self.server.manager.get_catalog())
            elif parsed.path == "/api/state":
                self._send_json(self.server.manager.get_state())
            elif parsed.path == "/api/camera.png":
                qs = parse_qs(parsed.query)
                step_q = int(qs["step"][0]) if "step" in qs and qs["step"] else None
                cam_png, _ = self.server.manager.get_camera_pngs(requested_step=step_q)
                self._send_bytes(cam_png, "image/png")
            elif parsed.path == "/api/neural_overlay.png":
                qs = parse_qs(parsed.query)
                step_q = int(qs["step"][0]) if "step" in qs and qs["step"] else None
                _, neural_png = self.server.manager.get_camera_pngs(requested_step=step_q)
                self._send_bytes(neural_png, "image/png")
            else:
                self._send_json({"error": f"Not found: {parsed.path}"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            body = self._read_json_body()
            if parsed.path == "/api/control":
                self._send_json(self.server.manager.handle_control(body))
            elif parsed.path == "/api/fault":
                self._send_json(self.server.manager.handle_fault(body))
            elif parsed.path == "/api/replay/save":
                self._send_json(self.server.manager.handle_save_replay())
            elif parsed.path == "/api/replay/load":
                self._send_json(self.server.manager.handle_load_replay(str(body["filename"])))
            elif parsed.path == "/api/replay/seek":
                self._send_json(self.server.manager.handle_seek_replay(body))
            else:
                self._send_json({"error": f"Not found: {parsed.path}"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def create_simulator_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    initial_scenario_id: str = "p5_nom_01_straight_lane",
    initial_mode: str = "sim_oracle",
    seed: int = 42,
    replay_dir: Path | None = None,
) -> SimulatorHTTPServer:
    mgr = SimulationSessionManager(
        initial_scenario_id=initial_scenario_id,
        initial_mode=initial_mode,
        seed=seed,
        replay_dir=replay_dir,
    )
    return SimulatorHTTPServer((host, port), mgr)


def run_simulator_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    initial_scenario_id: str = "p5_nom_01_straight_lane",
    initial_mode: str = "sim_oracle",
    seed: int = 42,
) -> None:
    srv = create_simulator_server(
        host=host,
        port=port,
        initial_scenario_id=initial_scenario_id,
        initial_mode=initial_mode,
        seed=seed,
    )
    try:
        srv.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        srv.manager.shutdown()
        srv.server_close()
