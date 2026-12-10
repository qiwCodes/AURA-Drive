"""Isolated-process memory stability worker for Phase 07 T-701 (F-602).

Runs ONE workload in a clean, isolated Python process with its own in-process
FastAPI/Uvicorn server on an ephemeral loopback port, measuring:
- OS RSS (`memory_info().rss`, binary MiB)
- Process-private memory (`memory_full_info().uss` and `.private`, binary MiB)
- Python allocation tracking (`tracemalloc` current/peak MiB + top post-warmup diffs)
- CUDA allocated / reserved / peak allocated memory (binary MiB)
- WebSocket queue depths, delivered/dropped counts, active subscriber counts
- Retained backend/simulator history counts (`adapter.history`, `_by_step`, `_pngs`,
  `_neural_outputs`, `sim._ticks`, `sim._recorder._frames`, `sim._timings`,
  `diagnostics._samples`, `replay_service._cache`, `sessions`)
- Active threads and owned child processes
- Exact evaluation under `v6.0.0-memory-semantics` (`interpret_sustained_memory`),
  reporting BOTH full cold-to-end and post-load steady-state windows without
  excluding retained-memory growth or treating negative drift as proven stability.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import socket
import sys
import tempfile
import threading
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import psutil
import torch
import uvicorn
import websockets

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.memory_stability import (
    MEMORY_INTERPRETATION_VERSION,
    interpret_sustained_memory,
)

_MIB = 1024.0 * 1024.0

ALL_WORKLOADS = (
    "phase06_repro_12s",
    "idle_backend",
    "oracle_sim",
    "synthetic_sim",
    "neural_sim",
    "active_camera_png",
    "full_planning_lab",
    "replay_load_seek",
    "multi_ws_subscribers",
    "ws_connect_disconnect",
    "session_lifecycle_reset",
    "combined_stress",
)


def _pick_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _process_memory_snapshot(proc: psutil.Process) -> dict[str, Any]:
    mi = proc.memory_info()
    rss_mb = mi.rss / _MIB
    uss_mb: float | None = None
    private_mb: float | None = None
    vms_mb = mi.vms / _MIB
    try:
        mfi = proc.memory_full_info()
        uss_mb = getattr(mfi, "uss", None)
        if uss_mb is not None:
            uss_mb = uss_mb / _MIB
        priv = getattr(mfi, "private", None)
        if priv is not None:
            private_mb = priv / _MIB
    except (psutil.Error, AttributeError, OSError):
        pass

    tm_current_mb: float | None = None
    tm_peak_mb: float | None = None
    if tracemalloc.is_tracing():
        cur, peak = tracemalloc.get_traced_memory()
        tm_current_mb = cur / _MIB
        tm_peak_mb = peak / _MIB

    cuda_alloc_mb: float | None = None
    cuda_resv_mb: float | None = None
    cuda_peak_alloc_mb: float | None = None
    cuda_peak_resv_mb: float | None = None
    if torch.cuda.is_available():
        try:
            idx = torch.cuda.current_device()
            cuda_alloc_mb = torch.cuda.memory_allocated(idx) / _MIB
            cuda_resv_mb = torch.cuda.memory_reserved(idx) / _MIB
            cuda_peak_alloc_mb = torch.cuda.max_memory_allocated(idx) / _MIB
            cuda_peak_resv_mb = torch.cuda.max_memory_reserved(idx) / _MIB
        except RuntimeError:
            pass

    children = []
    try:
        for ch in proc.children(recursive=True):
            try:
                children.append({"pid": ch.pid, "name": ch.name()})
            except psutil.Error:
                pass
    except psutil.Error:
        pass

    return {
        "rss_mb": round(rss_mb, 3),
        "uss_mb": round(uss_mb, 3) if uss_mb is not None else None,
        "private_mb": round(private_mb, 3) if private_mb is not None else None,
        "vms_mb": round(vms_mb, 3),
        "tracemalloc_current_mb": round(tm_current_mb, 3) if tm_current_mb is not None else None,
        "tracemalloc_peak_mb": round(tm_peak_mb, 3) if tm_peak_mb is not None else None,
        "cuda_allocated_mb": round(cuda_alloc_mb, 3) if cuda_alloc_mb is not None else None,
        "cuda_reserved_mb": round(cuda_resv_mb, 3) if cuda_resv_mb is not None else None,
        "cuda_peak_allocated_mb": round(cuda_peak_alloc_mb, 3) if cuda_peak_alloc_mb is not None else None,
        "cuda_peak_reserved_mb": round(cuda_peak_resv_mb, 3) if cuda_peak_resv_mb is not None else None,
        "active_threads": threading.active_count(),
        "owned_child_process_count": len(children),
        "owned_child_processes": children,
    }


def _backend_internals_snapshot(app: Any) -> dict[str, Any]:
    """Read-only inspection of bounded caches, queues, and retained histories."""
    state = app.state
    sm = state.sessions
    diag = state.diagnostics
    replays = state.replays
    neural = state.neural

    with sm._lock:
        sessions = list(sm._sessions.values())

    live_count = 0
    replay_count = 0
    total_adapter_history = 0
    total_adapter_by_step = 0
    total_adapter_pngs = 0
    total_adapter_neural_outputs = 0
    total_sim_ticks = 0
    total_sim_recorder_frames = 0
    total_sim_timings = 0
    total_replay_pngs = 0
    total_subscribers = 0
    max_sub_queue_depth = 0
    max_sub_pending_depth = 0

    for sess in sessions:
        with sess.lock:
            subs = list(sess.subscribers)
            total_subscribers += len(subs)
            for sub in subs:
                try:
                    max_sub_queue_depth = max(max_sub_queue_depth, sub.queue.qsize())
                except Exception:
                    pass
                with sub._lock:
                    max_sub_pending_depth = max(max_sub_pending_depth, len(sub._pending))
            if hasattr(sess, "adapter"):
                live_count += 1
                ad = sess.adapter
                total_adapter_history += len(ad.history)
                total_adapter_by_step += len(ad._by_step)
                total_adapter_pngs += len(ad._pngs)
                total_adapter_neural_outputs += len(ad._neural_outputs)
                sim = ad.sim
                total_sim_ticks += len(sim._ticks)
                total_sim_recorder_frames += len(sim._recorder._frames)
                total_sim_timings += sum(len(v) for v in sim._timings.values())
            elif hasattr(sess, "timeline"):
                replay_count += 1
                total_replay_pngs += len(sess.timeline._pngs)

    ws_diag = sm.hub.diagnostics()
    with diag._lock:
        diag_samples_len = len(diag._samples)
    with replays._lock:
        replay_cache_len = len(replays._cache)
    with neural._stats_lock:
        neural_warm_len = len(neural._warm_inference_ms)
        neural_loaded = neural._bridge is not None
        neural_load_count = neural._load_count

    return {
        "session_count_total": len(sessions),
        "live_session_count": live_count,
        "replay_session_count": replay_count,
        "subscriber_count_sessions": total_subscribers,
        "hub_active_connections": ws_diag.active_connections,
        "hub_delivered_messages": ws_diag.total_delivered_messages,
        "hub_dropped_messages": ws_diag.total_dropped_messages,
        "hub_max_queue_depth": ws_diag.max_queue_depth,
        "current_max_sub_queue_depth": max_sub_queue_depth,
        "current_max_sub_pending_depth": max_sub_pending_depth,
        "adapter_history_total": total_adapter_history,
        "adapter_by_step_total": total_adapter_by_step,
        "adapter_png_cache_total": total_adapter_pngs,
        "adapter_neural_outputs_total": total_adapter_neural_outputs,
        "sim_ticks_total": total_sim_ticks,
        "sim_recorder_frames_total": total_sim_recorder_frames,
        "sim_timings_total": total_sim_timings,
        "replay_png_cache_total": total_replay_pngs,
        "diagnostics_samples_len": diag_samples_len,
        "replay_catalog_cache_len": replay_cache_len,
        "neural_loaded": neural_loaded,
        "neural_load_count": neural_load_count,
        "neural_warm_samples_len": neural_warm_len,
    }


def _format_tracemalloc_diff(snap_start: tracemalloc.Snapshot, snap_end: tracemalloc.Snapshot, limit: int = 12) -> list[dict[str, Any]]:
    stats = snap_end.compare_to(snap_start, "lineno")
    rows: list[dict[str, Any]] = []
    for stat in stats[:limit]:
        frame = stat.traceback[0]
        rows.append(
            {
                "file": str(frame.filename),
                "line": int(frame.lineno),
                "size_diff_kb": round(stat.size_diff / 1024.0, 2),
                "size_kb": round(stat.size / 1024.0, 2),
                "count_diff": int(stat.count_diff),
                "count": int(stat.count),
            }
        )
    return rows


async def _wait_server_ready(client: httpx.AsyncClient, my_pid: int, server: uvicorn.Server, thread: threading.Thread) -> None:
    for _ in range(150):
        if not thread.is_alive():
            raise RuntimeError("Uvicorn server thread exited prematurely.")
        try:
            r = await client.get("/api/v1/health")
            if r.status_code == 200 and r.json().get("server_pid") == my_pid and server.started:
                return
        except Exception:
            pass
        await asyncio.sleep(0.1)
    raise RuntimeError("Server did not become ready within timeout.")


async def _ws_drain_task(
    url: str,
    stop_event: asyncio.Event,
    stats: dict[str, int],
) -> None:
    while not stop_event.is_set():
        try:
            async with websockets.connect(url) as ws:
                stats["connects"] += 1
                while not stop_event.is_set():
                    try:
                        await asyncio.wait_for(ws.recv(), timeout=0.25)
                        stats["messages"] += 1
                    except asyncio.TimeoutError:
                        continue
        except Exception:
            stats["reconnect_errors"] += 1
            if not stop_event.is_set():
                await asyncio.sleep(0.25)


async def _run_workload(
    workload: str,
    duration_sec: float,
    sample_interval_sec: float,
    enable_tracemalloc: bool,
    warmup_fraction: float,
) -> dict[str, Any]:
    from backend.main import create_app

    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    if enable_tracemalloc:
        tracemalloc.start(1)

    port = _pick_ephemeral_port()
    my_pid = os.getpid()
    proc = psutil.Process(my_pid)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        db_path = tmp_path / "soak_registry.sqlite3"
        replay_dir = (tmp_path / "replays").resolve()
        replay_dir.mkdir(parents=True, exist_ok=True)

        app = create_app(db_path=db_path, auto_bootstrap_default=True)

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, name="soak-uvicorn", daemon=True)
        thread.start()

        base_http = f"http://127.0.0.1:{port}"
        base_ws = f"ws://127.0.0.1:{port}"

        samples: list[dict[str, Any]] = []
        counters: dict[str, int] = {
            "resets": 0,
            "api_calls": 0,
            "api_errors": 0,
            "png_fetches": 0,
            "planning_fetches": 0,
            "perception_fetches": 0,
            "replay_loads": 0,
            "replay_seeks": 0,
            "sessions_created": 0,
            "sessions_deleted": 0,
            "ws_cycles": 0,
            "ws_messages": 0,
        }
        error_breakdown: dict[str, int] = {}

        def _record_error(key: str) -> None:
            counters["api_errors"] += 1
            error_breakdown[key] = error_breakdown.get(key, 0) + 1

        stop_ev = asyncio.Event()
        bg_tasks: list[asyncio.Task[Any]] = []
        ws_stats: dict[str, int] = {"connects": 0, "messages": 0, "reconnect_errors": 0}
        snap_post_init: tracemalloc.Snapshot | None = None
        snap_post_warmup: tracemalloc.Snapshot | None = None
        snap_end: tracemalloc.Snapshot | None = None
        post_init_idx = 0
        warmup_captured = False

        try:
            async with httpx.AsyncClient(base_url=base_http, timeout=180.0) as client:
                await _wait_server_ready(client, my_pid, server, thread)
                # Redirect phase06 replay saves into isolated temp directory so repo stays clean
                app.state.replays.directories["phase06"] = replay_dir

                t0 = time.perf_counter()

                def _record_sample(phase_tag: str) -> dict[str, Any]:
                    elapsed = time.perf_counter() - t0
                    mem = _process_memory_snapshot(proc)
                    internals = _backend_internals_snapshot(app)
                    row = {
                        "t_sec": round(elapsed, 3),
                        "phase": phase_tag,
                        "memory": mem,
                        "internals": internals,
                    }
                    samples.append(row)
                    return row

                # Sample 0: Clean server cold baseline (before workload setup/model loading)
                _record_sample("cold_baseline")

                # Workload-specific setup
                active_sids: list[str] = []
                saved_replay_id: str | None = None

                async def _create_sim_session(
                    scenario_id: str,
                    mode: str,
                    *,
                    auto_start: bool = True,
                    seed: int = 42,
                ) -> str:
                    r = await client.post(
                        "/api/v1/sessions",
                        json={
                            "scenario_id": scenario_id,
                            "simulation_mode": mode,
                            "seed": seed,
                            "auto_start": auto_start,
                        },
                    )
                    r.raise_for_status()
                    counters["sessions_created"] += 1
                    counters["api_calls"] += 1
                    return str(r.json()["session_id"])

                if workload == "phase06_repro_12s":
                    # Exact reproduction of Phase 06 benchmark_phase06.py section 6
                    sid = await _create_sim_session("p5_dev_01_straight_offset_recovery", "sim_perception_synthetic", auto_start=True)
                    active_sids.append(sid)
                    bg_tasks.append(asyncio.create_task(_ws_drain_task(f"{base_ws}/ws/v1/sessions/{sid}/telemetry?max_hz=15", stop_ev, ws_stats)))
                elif workload == "idle_backend":
                    pass
                elif workload == "oracle_sim":
                    sid = await _create_sim_session("p5_dev_01_straight_offset_recovery", "sim_oracle", auto_start=True)
                    active_sids.append(sid)
                    bg_tasks.append(asyncio.create_task(_ws_drain_task(f"{base_ws}/ws/v1/sessions/{sid}/telemetry?max_hz=15", stop_ev, ws_stats)))
                elif workload == "synthetic_sim":
                    sid = await _create_sim_session("p5_dev_01_straight_offset_recovery", "sim_perception_synthetic", auto_start=True)
                    active_sids.append(sid)
                    bg_tasks.append(asyncio.create_task(_ws_drain_task(f"{base_ws}/ws/v1/sessions/{sid}/telemetry?max_hz=15", stop_ev, ws_stats)))
                elif workload == "neural_sim":
                    sid = await _create_sim_session("p5_nom_06_moving_lead_follow", "sim_neural_camera", auto_start=False)
                    active_sids.append(sid)
                    # Trigger one initial step so cold CUDA model loading completes before post_init measurement
                    r = await client.post(f"/api/v1/sessions/{sid}/control", json={"action": "single_step"})
                    r.raise_for_status()
                    counters["api_calls"] += 1
                    r = await client.post(f"/api/v1/sessions/{sid}/control", json={"action": "resume"})
                    r.raise_for_status()
                    counters["api_calls"] += 1
                    bg_tasks.append(asyncio.create_task(_ws_drain_task(f"{base_ws}/ws/v1/sessions/{sid}/telemetry?max_hz=15", stop_ev, ws_stats)))
                elif workload == "active_camera_png":
                    sid = await _create_sim_session("p5_dev_01_straight_offset_recovery", "sim_perception_synthetic", auto_start=True)
                    active_sids.append(sid)
                    bg_tasks.append(asyncio.create_task(_ws_drain_task(f"{base_ws}/ws/v1/sessions/{sid}/telemetry?max_hz=15", stop_ev, ws_stats)))
                elif workload == "full_planning_lab":
                    sid = await _create_sim_session("p5_dev_01_straight_offset_recovery", "sim_perception_synthetic", auto_start=True)
                    active_sids.append(sid)
                    bg_tasks.append(asyncio.create_task(_ws_drain_task(f"{base_ws}/ws/v1/sessions/{sid}/telemetry?max_hz=15", stop_ev, ws_stats)))
                elif workload == "replay_load_seek":
                    # Advance default session 30 steps and save a real SHA-256 replay
                    for _ in range(30):
                        r = await client.post("/api/v1/sessions/default/control", json={"action": "single_step"})
                        r.raise_for_status()
                    r_save = await client.post("/api/v1/replays/save", json={"session_id": "default", "filename": "soak_replay"})
                    r_save.raise_for_status()
                    saved_replay_id = str(r_save.json()["replay_id"])
                    counters["api_calls"] += 31
                elif workload == "multi_ws_subscribers":
                    sid = await _create_sim_session("p5_dev_01_straight_offset_recovery", "sim_perception_synthetic", auto_start=True)
                    active_sids.append(sid)
                    for i in range(3):
                        gt_flag = "true" if i == 0 else "false"
                        bg_tasks.append(
                            asyncio.create_task(
                                _ws_drain_task(
                                    f"{base_ws}/ws/v1/sessions/{sid}/telemetry?max_hz=15&include_ground_truth={gt_flag}",
                                    stop_ev,
                                    ws_stats,
                                )
                            )
                        )
                elif workload == "ws_connect_disconnect":
                    sid = await _create_sim_session("p5_dev_01_straight_offset_recovery", "sim_perception_synthetic", auto_start=True)
                    active_sids.append(sid)
                elif workload == "session_lifecycle_reset":
                    pass
                elif workload == "combined_stress":
                    # Save a replay for repeated load+seek
                    for _ in range(30):
                        r = await client.post("/api/v1/sessions/default/control", json={"action": "single_step"})
                        counters["api_calls"] += 1
                        r.raise_for_status()
                    r_save = await client.post("/api/v1/replays/save", json={"session_id": "default", "filename": "stress_replay"})
                    counters["api_calls"] += 1
                    r_save.raise_for_status()
                    saved_replay_id = str(r_save.json()["replay_id"])

                    sid_oracle = await _create_sim_session("p5_dev_01_straight_offset_recovery", "sim_oracle", auto_start=True, seed=42)
                    sid_synth = await _create_sim_session("p5_dev_01_straight_offset_recovery", "sim_perception_synthetic", auto_start=True, seed=43)
                    sid_neural = await _create_sim_session("p5_nom_06_moving_lead_follow", "sim_neural_camera", auto_start=False, seed=42)
                    # Warm neural weights once before post_init
                    r = await client.post(f"/api/v1/sessions/{sid_neural}/control", json={"action": "single_step"})
                    counters["api_calls"] += 1
                    r.raise_for_status()
                    r = await client.post(f"/api/v1/sessions/{sid_neural}/control", json={"action": "resume"})
                    counters["api_calls"] += 1
                    r.raise_for_status()
                    active_sids.extend([sid_oracle, sid_synth, sid_neural])
                    # 3 concurrent WS subscribers across active sessions
                    bg_tasks.append(asyncio.create_task(_ws_drain_task(f"{base_ws}/ws/v1/sessions/{sid_oracle}/telemetry?max_hz=15&include_ground_truth=true", stop_ev, ws_stats)))
                    bg_tasks.append(asyncio.create_task(_ws_drain_task(f"{base_ws}/ws/v1/sessions/{sid_synth}/telemetry?max_hz=15", stop_ev, ws_stats)))
                    bg_tasks.append(asyncio.create_task(_ws_drain_task(f"{base_ws}/ws/v1/sessions/{sid_neural}/telemetry?max_hz=10", stop_ev, ws_stats)))
                else:
                    raise ValueError(f"Unknown workload: {workload}")

                # Capture post-init baseline right after setup/model initialization
                await asyncio.sleep(0.2)
                post_init_idx = len(samples)
                _record_sample("post_init")
                if enable_tracemalloc:
                    snap_post_init = tracemalloc.take_snapshot()

                t_loop_start = time.perf_counter()
                next_sample_at = t_loop_start + sample_interval_sec
                warmup_target_sec = duration_sec * warmup_fraction
                iteration = 0

                async def _ensure_running_or_reset(sid: str) -> None:
                    r_st = await client.get(f"/api/v1/sessions/{sid}/state")
                    counters["api_calls"] += 1
                    if r_st.status_code != 200:
                        _record_error(f"http:state:{r_st.status_code}")
                        return
                    payload = r_st.json()["telemetry"]["payload"]
                    if payload.get("is_finished"):
                        r_rst = await client.post(f"/api/v1/sessions/{sid}/control", json={"action": "reset"})
                        counters["api_calls"] += 1
                        if r_rst.status_code == 200:
                            counters["resets"] += 1
                            r_go = await client.post(f"/api/v1/sessions/{sid}/control", json={"action": "resume"})
                            counters["api_calls"] += 1
                            if r_go.status_code != 200:
                                _record_error(f"http:resume:{r_go.status_code}")
                        else:
                            _record_error(f"http:reset:{r_rst.status_code}")

                while True:
                    now = time.perf_counter()
                    elapsed_loop = now - t_loop_start
                    if elapsed_loop >= duration_sec:
                        break

                    if not warmup_captured and elapsed_loop >= warmup_target_sec:
                        warmup_captured = True
                        if enable_tracemalloc:
                            snap_post_warmup = tracemalloc.take_snapshot()

                    iteration += 1
                    try:
                        if workload == "phase06_repro_12s":
                            # Do NOT reset — exact Phase 06 12s single-run behavior
                            await asyncio.sleep(0.2)
                        elif workload == "idle_backend":
                            r = await client.get("/api/v1/diagnostics")
                            counters["api_calls"] += 1
                            if r.status_code != 200:
                                _record_error(f"http:diagnostics:{r.status_code}")
                            await asyncio.sleep(0.5)
                        elif workload in ("oracle_sim", "synthetic_sim", "neural_sim", "multi_ws_subscribers"):
                            await _ensure_running_or_reset(active_sids[0])
                            if iteration % 4 == 0:
                                r = await client.get("/api/v1/diagnostics")
                                counters["api_calls"] += 1
                                if r.status_code != 200:
                                    _record_error(f"http:diagnostics:{r.status_code}")
                            await asyncio.sleep(0.4)
                        elif workload == "active_camera_png":
                            sid = active_sids[0]
                            await _ensure_running_or_reset(sid)
                            kind = "overlay" if iteration % 2 == 0 else "camera"
                            r = await client.get(f"/api/v1/sessions/{sid}/frames/{kind}.png")
                            counters["api_calls"] += 1
                            if r.status_code == 200:
                                counters["png_fetches"] += 1
                            else:
                                _record_error(f"http:png:{r.status_code}")
                            await asyncio.sleep(0.2)
                        elif workload == "full_planning_lab":
                            sid = active_sids[0]
                            await _ensure_running_or_reset(sid)
                            r1 = await client.get(f"/api/v1/sessions/{sid}/planning")
                            counters["api_calls"] += 1
                            if r1.status_code == 200:
                                counters["planning_fetches"] += 1
                            else:
                                _record_error(f"http:planning:{r1.status_code}")
                            r2 = await client.get(f"/api/v1/sessions/{sid}/perception")
                            counters["api_calls"] += 1
                            if r2.status_code == 200:
                                counters["perception_fetches"] += 1
                            else:
                                _record_error(f"http:perception:{r2.status_code}")
                            await asyncio.sleep(0.2)
                        elif workload == "replay_load_seek":
                            assert saved_replay_id is not None
                            r_load = await client.post("/api/v1/replays/load", json={"replay_id": saved_replay_id})
                            counters["api_calls"] += 1
                            r_load.raise_for_status()
                            counters["replay_loads"] += 1
                            rsid = r_load.json()["session_id"]
                            fc = int(r_load.json()["replay_info"]["frame_count"])
                            for step_idx in (0, fc // 3, (2 * fc) // 3, fc - 1, fc // 2):
                                r_sk = await client.post(
                                    f"/api/v1/replays/{rsid}/control",
                                    json={"action": "seek", "step_index": step_idx},
                                )
                                counters["api_calls"] += 1
                                if r_sk.status_code == 200:
                                    counters["replay_seeks"] += 1
                                else:
                                    _record_error(f"http:replay_seek:{r_sk.status_code}")
                            r_png = await client.get(f"/api/v1/sessions/{rsid}/frames/camera.png")
                            counters["api_calls"] += 1
                            if r_png.status_code == 200:
                                counters["png_fetches"] += 1
                            else:
                                _record_error(f"http:replay_png:{r_png.status_code}")
                            r_del = await client.delete(f"/api/v1/sessions/{rsid}")
                            counters["api_calls"] += 1
                            if r_del.status_code == 200:
                                counters["sessions_deleted"] += 1
                            else:
                                _record_error(f"http:replay_delete:{r_del.status_code}")
                            await asyncio.sleep(0.15)
                        elif workload == "ws_connect_disconnect":
                            sid = active_sids[0]
                            await _ensure_running_or_reset(sid)
                            async with websockets.connect(f"{base_ws}/ws/v1/sessions/{sid}/telemetry?max_hz=15") as ws:
                                for _ in range(2):
                                    await asyncio.wait_for(ws.recv(), timeout=3.0)
                                    counters["ws_messages"] += 1
                            counters["ws_cycles"] += 1
                            await asyncio.sleep(0.15)
                        elif workload == "session_lifecycle_reset":
                            mode = "sim_oracle" if iteration % 2 == 0 else "sim_perception_synthetic"
                            sid = await _create_sim_session("p5_dev_01_straight_offset_recovery", mode, auto_start=False, seed=42 + (iteration % 5))
                            for _ in range(10):
                                r = await client.post(f"/api/v1/sessions/{sid}/control", json={"action": "single_step"})
                                counters["api_calls"] += 1
                                if r.status_code != 200:
                                    _record_error(f"http:step:{r.status_code}")
                            r_rst = await client.post(f"/api/v1/sessions/{sid}/control", json={"action": "reset"})
                            counters["api_calls"] += 1
                            if r_rst.status_code == 200:
                                counters["resets"] += 1
                            else:
                                _record_error(f"http:reset:{r_rst.status_code}")
                            for _ in range(5):
                                r = await client.post(f"/api/v1/sessions/{sid}/control", json={"action": "single_step"})
                                counters["api_calls"] += 1
                                if r.status_code != 200:
                                    _record_error(f"http:step_post_reset:{r.status_code}")
                            r_del = await client.delete(f"/api/v1/sessions/{sid}")
                            counters["api_calls"] += 1
                            if r_del.status_code == 200:
                                counters["sessions_deleted"] += 1
                            else:
                                _record_error(f"http:delete:{r_del.status_code}")
                            await asyncio.sleep(0.1)
                        elif workload == "combined_stress":
                            sid_oracle, sid_synth, sid_neural = active_sids
                            # Maintain all 3 active simulation modes
                            await _ensure_running_or_reset(sid_oracle)
                            await _ensure_running_or_reset(sid_synth)
                            await _ensure_running_or_reset(sid_neural)

                            # Camera PNG retrieval (rotate across synthetic and neural)
                            if iteration % 2 == 0:
                                target_sid = sid_neural if iteration % 4 == 0 else sid_synth
                                kind = "overlay" if iteration % 4 == 0 else "camera"
                                r_png = await client.get(f"/api/v1/sessions/{target_sid}/frames/{kind}.png")
                                counters["api_calls"] += 1
                                if r_png.status_code == 200:
                                    counters["png_fetches"] += 1
                                else:
                                    _record_error(f"http:png:{r_png.status_code}")

                            # Full Planning & Perception Lab inspection (record each status immediately)
                            if iteration % 3 == 0:
                                r_pl = await client.get(f"/api/v1/sessions/{sid_synth}/planning")
                                counters["api_calls"] += 1
                                if r_pl.status_code == 200:
                                    counters["planning_fetches"] += 1
                                else:
                                    _record_error(f"http:planning:{r_pl.status_code}")
                                r_pe = await client.get(f"/api/v1/sessions/{sid_neural}/perception")
                                counters["api_calls"] += 1
                                if r_pe.status_code == 200:
                                    counters["perception_fetches"] += 1
                                else:
                                    _record_error(f"http:perception:{r_pe.status_code}")

                            # WS connect/disconnect churn
                            if iteration % 5 == 0:
                                async with websockets.connect(f"{base_ws}/ws/v1/sessions/{sid_synth}/telemetry?max_hz=15") as ws:
                                    await asyncio.wait_for(ws.recv(), timeout=3.0)
                                    counters["ws_messages"] += 1
                                counters["ws_cycles"] += 1

                            # Replay load + seek + delete
                            if iteration % 8 == 0 and saved_replay_id is not None:
                                r_ld = await client.post("/api/v1/replays/load", json={"replay_id": saved_replay_id})
                                counters["api_calls"] += 1
                                if r_ld.status_code == 200:
                                    counters["replay_loads"] += 1
                                    rsid = r_ld.json()["session_id"]
                                    for sk in (0, 10, 20, 29):
                                        r_sk = await client.post(
                                            f"/api/v1/replays/{rsid}/control",
                                            json={"action": "seek", "step_index": sk},
                                        )
                                        counters["api_calls"] += 1
                                        if r_sk.status_code == 200:
                                            counters["replay_seeks"] += 1
                                        else:
                                            _record_error(f"http:replay_seek:{r_sk.status_code}")
                                    r_dl = await client.delete(f"/api/v1/sessions/{rsid}")
                                    counters["api_calls"] += 1
                                    if r_dl.status_code == 200:
                                        counters["sessions_deleted"] += 1
                                    else:
                                        _record_error(f"http:replay_delete:{r_dl.status_code}")
                                else:
                                    _record_error(f"http:replay_load:{r_ld.status_code}")

                            # Ephemeral session create + step + reset + delete
                            if iteration % 10 == 0:
                                tmp_sid = await _create_sim_session("p5_dev_01_straight_offset_recovery", "sim_oracle", auto_start=False, seed=99)
                                for _ in range(5):
                                    r_st = await client.post(f"/api/v1/sessions/{tmp_sid}/control", json={"action": "single_step"})
                                    counters["api_calls"] += 1
                                    if r_st.status_code != 200:
                                        _record_error(f"http:ephemeral_step:{r_st.status_code}")
                                r_er = await client.post(f"/api/v1/sessions/{tmp_sid}/control", json={"action": "reset"})
                                counters["api_calls"] += 1
                                if r_er.status_code == 200:
                                    counters["resets"] += 1
                                else:
                                    _record_error(f"http:ephemeral_reset:{r_er.status_code}")
                                r_ed = await client.delete(f"/api/v1/sessions/{tmp_sid}")
                                counters["api_calls"] += 1
                                if r_ed.status_code == 200:
                                    counters["sessions_deleted"] += 1
                                else:
                                    _record_error(f"http:ephemeral_delete:{r_ed.status_code}")

                            # Diagnostics polling
                            if iteration % 4 == 0:
                                r_dg = await client.get("/api/v1/diagnostics")
                                counters["api_calls"] += 1
                                if r_dg.status_code != 200:
                                    _record_error(f"http:diagnostics:{r_dg.status_code}")

                            await asyncio.sleep(0.35)
                    except Exception as exc:
                        _record_error(f"exc:{type(exc).__name__}")
                        await asyncio.sleep(0.25)

                    now = time.perf_counter()
                    if now >= next_sample_at:
                        tag = "steady" if warmup_captured else "warmup"
                        _record_sample(tag)
                        while next_sample_at <= now:
                            next_sample_at += sample_interval_sec

                # Capture final active sample before teardown
                _record_sample("final_active")
                if enable_tracemalloc:
                    snap_end = tracemalloc.take_snapshot()

                # Stop background WS tasks & delete active sessions to verify clean teardown
                stop_ev.set()
                if bg_tasks:
                    await asyncio.gather(*bg_tasks, return_exceptions=True)
                for sid in active_sids:
                    try:
                        r_d = await client.delete(f"/api/v1/sessions/{sid}")
                        counters["api_calls"] += 1
                        if r_d.status_code == 200:
                            counters["sessions_deleted"] += 1
                        else:
                            _record_error(f"http:cleanup_delete:{r_d.status_code}")
                    except Exception as exc:
                        _record_error(f"exc:cleanup_delete:{type(exc).__name__}")
                await asyncio.sleep(0.25)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _record_sample("post_workload_cleanup")

        finally:
            server.should_exit = True
            thread.join(timeout=10.0)
            uvicorn_thread_exited = not thread.is_alive()
            post_shutdown_mem = _process_memory_snapshot(proc)
            post_shutdown_internals = _backend_internals_snapshot(app)
            if enable_tracemalloc and tracemalloc.is_tracing():
                tracemalloc.stop()

    counters["ws_messages"] += ws_stats["messages"]

    # Evaluate memory stability strictly under v6.0.0-memory-semantics:
    # 1. Active post-init window (from post_init through final_active)
    active_samples = [s for s in samples[post_init_idx:] if s["phase"] not in ("post_teardown", "post_workload_cleanup")]
    active_t = [float(s["t_sec"]) for s in active_samples]
    active_rss = [float(s["memory"]["rss_mb"]) for s in active_samples]
    active_uss = [float(s["memory"]["uss_mb"]) for s in active_samples if s["memory"]["uss_mb"] is not None]
    active_priv = [float(s["memory"]["private_mb"]) for s in active_samples if s["memory"]["private_mb"] is not None]
    active_tm = [float(s["memory"]["tracemalloc_current_mb"]) for s in active_samples if s["memory"]["tracemalloc_current_mb"] is not None]

    # Ensure strictly increasing timestamps for v6.0.0 assessment
    def _eval_series(ts: list[float], vals: list[float]) -> dict[str, Any] | None:
        if len(vals) < 4 or len(ts) != len(vals):
            return None
        dedup_t: list[float] = []
        dedup_v: list[float] = []
        for t, v in zip(ts, vals):
            if not dedup_t or t > dedup_t[-1]:
                dedup_t.append(t)
                dedup_v.append(v)
        if len(dedup_v) < 4:
            return None
        dur = dedup_t[-1] - dedup_t[0]
        return interpret_sustained_memory(
            ram_start_mb=dedup_v[0],
            ram_end_mb=dedup_v[-1],
            ram_peak_mb=max(dedup_v),
            duration_sec=dur,
            samples_mb=dedup_v,
            sample_times_sec=dedup_t,
            warmup_fraction=warmup_fraction,
        ).to_dict()

    post_init_rss_eval = _eval_series(active_t, active_rss)
    post_init_uss_eval = _eval_series(active_t[: len(active_uss)], active_uss) if len(active_uss) == len(active_t) else None
    post_init_priv_eval = _eval_series(active_t[: len(active_priv)], active_priv) if len(active_priv) == len(active_t) else None

    # 2. Full cold-baseline-to-final-active window (includes startup/model-load allocations transparently)
    full_samples = [s for s in samples if s["phase"] not in ("post_teardown", "post_workload_cleanup")]
    full_t = [float(s["t_sec"]) for s in full_samples]
    full_rss = [float(s["memory"]["rss_mb"]) for s in full_samples]
    cold_to_end_rss_eval = _eval_series(full_t, full_rss)

    # Compute exact post-warmup observation duration
    w_idx = max(1, min(len(active_t) - 3, int(round(len(active_t) * max(0.05, min(0.4, warmup_fraction)))))) if len(active_t) >= 4 else 0
    post_warmup_duration_sec = round(active_t[-1] - active_t[w_idx], 3) if len(active_t) >= 4 else 0.0

    # 3. Post-warmup steady-state segment evaluated directly under v6.0.0-memory-semantics
    #    (Reported ALONGSIDE cold_to_end and post_init — never replacing or hiding startup/warmup allocations!)
    post_warmup_steady_rss_eval = _eval_series(active_t[w_idx:], active_rss[w_idx:]) if len(active_t) - w_idx >= 4 else None
    post_warmup_steady_uss_eval = (
        _eval_series(active_t[w_idx : len(active_uss)], active_uss[w_idx:])
        if len(active_uss) == len(active_t) and len(active_uss) - w_idx >= 4
        else None
    )

    # Summary statistics for internals & teardown verification
    peak_threads = max(s["memory"]["active_threads"] for s in samples)
    peak_children = max(s["memory"]["owned_child_process_count"] for s in samples)
    peak_cuda_alloc = max((s["memory"]["cuda_allocated_mb"] or 0.0) for s in samples)
    peak_cuda_resv = max((s["memory"]["cuda_reserved_mb"] or 0.0) for s in samples)
    peak_adapter_history = max(s["internals"]["adapter_history_total"] for s in samples)
    peak_sim_ticks = max(s["internals"]["sim_ticks_total"] for s in samples)
    peak_sim_frames = max(s["internals"]["sim_recorder_frames_total"] for s in samples)
    peak_sub_queue = max(s["internals"]["hub_max_queue_depth"] for s in samples)
    teardown_sample = samples[-1]

    tm_post_warmup_diff: list[dict[str, Any]] = []
    if snap_post_warmup is not None and snap_end is not None:
        tm_post_warmup_diff = _format_tracemalloc_diff(snap_post_warmup, snap_end, limit=12)
    elif snap_post_init is not None and snap_end is not None:
        tm_post_warmup_diff = _format_tracemalloc_diff(snap_post_init, snap_end, limit=12)

    return {
        "schema_version": "7.0.0-memory-soak-worker",
        "worker_completed": bool(uvicorn_thread_exited),
        "interpretation_version": MEMORY_INTERPRETATION_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "workload": workload,
        "pid": my_pid,
        "configured_duration_sec": duration_sec,
        "sample_interval_sec": sample_interval_sec,
        "warmup_fraction": warmup_fraction,
        "actual_post_init_duration_sec": round(active_t[-1] - active_t[0], 3) if len(active_t) >= 2 else 0.0,
        "actual_post_warmup_duration_sec": post_warmup_duration_sec,
        "unit_conventions": {
            "memory_mb_fields": "binary MiB (bytes / 1024^2)",
            "tracemalloc_kb_fields": "binary KiB (bytes / 1024)",
        },
        "counters": counters,
        "error_breakdown": error_breakdown,
        "ws_background_stats": ws_stats,
        "cold_baseline_rss_mb": samples[0]["memory"]["rss_mb"],
        "post_init_rss_mb": samples[post_init_idx]["memory"]["rss_mb"],
        "startup_allocation_delta_mb": round(samples[post_init_idx]["memory"]["rss_mb"] - samples[0]["memory"]["rss_mb"], 3),
        "post_init_rss_v6": post_init_rss_eval,
        "post_init_uss_v6": post_init_uss_eval,
        "post_init_private_v6": post_init_priv_eval,
        "post_warmup_steady_rss_v6": post_warmup_steady_rss_eval,
        "post_warmup_steady_uss_v6": post_warmup_steady_uss_eval,
        "cold_to_end_rss_v6": cold_to_end_rss_eval,
        "tracemalloc_summary": {
            "enabled": enable_tracemalloc,
            "start_mb": active_tm[0] if active_tm else None,
            "post_warmup_start_mb": active_tm[w_idx] if len(active_tm) > w_idx else None,
            "end_mb": active_tm[-1] if active_tm else None,
            "peak_mb": max((s["memory"]["tracemalloc_peak_mb"] or 0.0) for s in active_samples) if active_tm else None,
            "post_warmup_delta_mb": round(active_tm[-1] - active_tm[w_idx], 3) if len(active_tm) > w_idx else None,
            "top_post_warmup_diffs": tm_post_warmup_diff,
        },
        "resource_peaks": {
            "peak_threads": peak_threads,
            "teardown_threads": teardown_sample["memory"]["active_threads"],
            "peak_owned_child_processes": peak_children,
            "teardown_owned_child_processes": teardown_sample["memory"]["owned_child_process_count"],
            "peak_cuda_allocated_mb": round(peak_cuda_alloc, 3),
            "peak_cuda_reserved_mb": round(peak_cuda_resv, 3),
            "peak_adapter_history_total": peak_adapter_history,
            "peak_sim_ticks_total": peak_sim_ticks,
            "peak_sim_recorder_frames_total": peak_sim_frames,
            "peak_hub_queue_depth": peak_sub_queue,
        },
        "teardown_verification": {
            "scope": "post_workload_cleanup_before_server_shutdown (default bootstrap session still active)",
            "rss_mb": teardown_sample["memory"]["rss_mb"],
            "uss_mb": teardown_sample["memory"]["uss_mb"],
            "private_mb": teardown_sample["memory"]["private_mb"],
            "active_connections": teardown_sample["internals"]["hub_active_connections"],
            "subscriber_count_sessions": teardown_sample["internals"]["subscriber_count_sessions"],
            "live_sessions_remaining": teardown_sample["internals"]["live_session_count"],
            "replay_sessions_remaining": teardown_sample["internals"]["replay_session_count"],
            "adapter_history_remaining": teardown_sample["internals"]["adapter_history_total"],
            "owned_child_processes_remaining": teardown_sample["memory"]["owned_child_process_count"],
        },
        "server_shutdown_verification": {
            "scope": (
                "post_server_shutdown (uvicorn thread exited cleanly and lifespan teardown closed all sessions and diagnostics)"
                if uvicorn_thread_exited
                else "shutdown_timeout_uvicorn_thread_still_alive"
            ),
            "uvicorn_thread_exited": uvicorn_thread_exited,
            "rss_mb": post_shutdown_mem["rss_mb"],
            "uss_mb": post_shutdown_mem["uss_mb"],
            "private_mb": post_shutdown_mem["private_mb"],
            "active_threads": post_shutdown_mem["active_threads"],
            "active_connections": post_shutdown_internals["hub_active_connections"],
            "subscriber_count_sessions": post_shutdown_internals["subscriber_count_sessions"],
            "live_sessions_remaining": post_shutdown_internals["live_session_count"],
            "replay_sessions_remaining": post_shutdown_internals["replay_session_count"],
            "adapter_history_remaining": post_shutdown_internals["adapter_history_total"],
            "owned_child_processes_remaining": post_shutdown_mem["owned_child_process_count"],
        },
        "samples": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated-process memory stability worker (Phase 07 F-602)")
    parser.add_argument("--workload", required=True, choices=ALL_WORKLOADS)
    parser.add_argument("--duration-sec", type=float, required=True)
    parser.add_argument("--sample-interval-sec", type=float, default=2.0)
    parser.add_argument("--warmup-fraction", type=float, default=0.15)
    parser.add_argument("--no-tracemalloc", action="store_true")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    result = asyncio.run(
        _run_workload(
            workload=args.workload,
            duration_sec=args.duration_sec,
            sample_interval_sec=args.sample_interval_sec,
            enable_tracemalloc=not args.no_tracemalloc,
            warmup_fraction=args.warmup_fraction,
        )
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    ev = result["post_init_rss_v6"] or {}
    tm = result["tracemalloc_summary"]
    print(
        f"[soak:{args.workload}] dur={result['actual_post_init_duration_sec']:.1f}s "
        f"(post_warmup={result['actual_post_warmup_duration_sec']:.1f}s) "
        f"rss_status={ev.get('status')} proven={ev.get('proven_stable')} "
        f"rss_net={ev.get('net_drift_mb')}MiB post_growth={ev.get('post_warmup_net_growth_mb')}MiB "
        f"slope={ev.get('sustained_trend_mb_per_min')}MiB/min "
        f"tm_delta={tm.get('post_warmup_delta_mb')}MiB "
        f"cuda_resv={result['resource_peaks']['peak_cuda_reserved_mb']}MiB "
        f"errs={result['counters']['api_errors']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
