"""Phase 06 Full-Stack Performance, Determinism & Resource Benchmark Suite (Workstream L).

Compares:
1. Phase 05 headless baseline (`ClosedLoopSimulator` directly) vs
2. Phase 06 `ResearchSimulatorAdapter` headless (20 warmup + 250 steps, bit-exact full-trace check) vs
3. Phase 06 live FastAPI backend on an ephemeral free loopback port (verifying own server PID!):
   - Connected idle WebSocket client
   - Active telemetry WebSocket streaming (1 client vs 3 read-only clients, full 40-step `ego_true`
     position & speed trace parity, zero discarded exceptions, strict HTTP 200 verification)
   - Camera PNG frame streaming (strict HTTP 200)
   - Read-only SHA-256 replay save, load & seek (strict HTTP 200)
   - Real `SIM_NEURAL_CAMERA` inference on RTX 2060 CUDA (cold-start vs warm sustained, VRAM <= 3.5 GiB)
   - 12-second post-load warm streaming soak evaluated under `v6.0.0-memory-semantics`

Outputs strict-finite machine-readable JSON under `reports/assets/phase06/phase06_performance_benchmark.json`.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import socket
import statistics
import sys
import tempfile
import threading
import time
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

from simulation.core.closed_loop import ClosedLoopSimulator
from simulation.scenarios.phase05_catalog import get_phase05_scenario
from src.contracts.simulation import ExecutionPolicy, SimulationMode
from src.evaluation.memory_stability import interpret_sustained_memory


def _pick_ephemeral_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    ordered = sorted(values)
    n = len(ordered)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, math.ceil((p / 100.0) * n) - 1))
        return round(float(ordered[idx]), 4)

    return {
        "count": n,
        "mean": round(float(statistics.fmean(ordered)), 4),
        "p50": _pct(50.0),
        "p95": _pct(95.0),
        "p99": _pct(99.0),
        "max": round(float(ordered[-1]), 4),
    }


def _benchmark_headless_direct(scenario_id: str, steps: int = 250, warmup: int = 20) -> dict[str, Any]:
    scenario = get_phase05_scenario(scenario_id)
    sim = ClosedLoopSimulator(
        scenario,
        simulation_mode=SimulationMode.SIM_ORACLE,
        execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
        seed=42,
    )
    sim.resume()
    step_ms: list[float] = []
    ego_xy: list[tuple[float, float, float]] = []
    for _ in range(warmup):
        if sim.is_finished:
            break
        sim.step()
    t0 = time.perf_counter()
    for _ in range(steps):
        if sim.is_finished:
            break
        s0 = time.perf_counter()
        res = sim.step()
        step_ms.append((time.perf_counter() - s0) * 1000.0)
        ego = res.snapshot.ego_true
        ego_xy.append((ego.x_m, ego.y_m, ego.speed_mps))
    elapsed = time.perf_counter() - t0
    return {
        "warmup_steps": warmup,
        "steps": len(step_ms),
        "elapsed_sec": round(elapsed, 4),
        "steps_per_sec": round(len(step_ms) / elapsed, 2) if elapsed > 0 else 0.0,
        "step_latency_ms": _percentiles(step_ms),
        "ego_trace": ego_xy,
    }


def _benchmark_adapter_headless(scenario_id: str, steps: int = 250, warmup: int = 20) -> dict[str, Any]:
    from backend.adapters.simulator_adapter import ResearchSimulatorAdapter

    scenario = get_phase05_scenario(scenario_id)
    adapter = ResearchSimulatorAdapter(
        scenario,
        simulation_mode=SimulationMode.SIM_ORACLE,
        execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
        seed=42,
    )
    adapter.sim.resume()
    step_ms: list[float] = []
    ego_xy: list[tuple[float, float, float]] = []
    for _ in range(warmup):
        if adapter.sim.is_finished:
            break
        adapter.step()
    t0 = time.perf_counter()
    for _ in range(steps):
        if adapter.sim.is_finished:
            break
        s0 = time.perf_counter()
        res = adapter.step()
        step_ms.append((time.perf_counter() - s0) * 1000.0)
        ego = res.snapshot.ego_true
        ego_xy.append((ego.x_m, ego.y_m, ego.speed_mps))
    elapsed = time.perf_counter() - t0
    return {
        "warmup_steps": warmup,
        "steps": len(step_ms),
        "elapsed_sec": round(elapsed, 4),
        "steps_per_sec": round(len(step_ms) / elapsed, 2) if elapsed > 0 else 0.0,
        "step_latency_ms": _percentiles(step_ms),
        "ego_trace": ego_xy,
    }


async def _run_live_server_benchmarks(*, include_neural: bool) -> dict[str, Any]:
    from backend.main import create_app

    port = _pick_ephemeral_loopback_port()
    my_pid = os.getpid()

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "bench_registry.sqlite3"
        app = create_app(db_path=db_path, auto_bootstrap_default=True)
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        base_http = f"http://127.0.0.1:{port}"
        base_ws = f"ws://127.0.0.1:{port}"
        proc = psutil.Process(my_pid)
        rss_samples: list[tuple[float, float]] = []
        t_start = time.perf_counter()

        def _sample_rss() -> None:
            rss_samples.append((round(time.perf_counter() - t_start, 3), round(proc.memory_info().rss / (1024 * 1024), 3)))

        try:
            async with httpx.AsyncClient(base_url=base_http, timeout=30.0) as client:
                # Require our OWN in-process Uvicorn server to come online with matching PID
                started_ok = False
                for _ in range(100):
                    if not thread.is_alive():
                        raise RuntimeError("Benchmark Uvicorn server thread exited prematurely.")
                    try:
                        r = await client.get("/api/v1/health")
                        if r.status_code == 200:
                            body = r.json()
                            if body.get("server_pid") == my_pid and server.started:
                                started_ok = True
                                break
                    except Exception:
                        pass
                    await asyncio.sleep(0.1)
                if not started_ok:
                    raise RuntimeError(f"Benchmark server on 127.0.0.1:{port} did not verify PID {my_pid}.")
                _sample_rss()

                # 1. Connected idle WS client latency
                idle_lat: list[float] = []
                async with websockets.connect(f"{base_ws}/ws/v1/sessions/default/telemetry?max_hz=15") as ws:
                    t0 = time.perf_counter()
                    first_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                    idle_lat.append((time.perf_counter() - t0) * 1000.0)
                if first_msg.get("schema_version") != "6.0.0":
                    raise RuntimeError(f"Unexpected WS schema_version: {first_msg.get('schema_version')!r}")
                _sample_rss()

                # 2. Active telemetry streaming (1 client vs 3 read-only clients) + FULL 40-step ego_true trace parity
                multi_results: dict[str, Any] = {}
                multi_traces: dict[str, list[tuple[float, float, float]]] = {}
                for client_count in (1, 3):
                    resp_create = await client.post(
                        "/api/v1/sessions",
                        json={
                            "scenario_id": "p5_dev_01_straight_offset_recovery",
                            "simulation_mode": "sim_oracle",
                            "seed": 42,
                            "auto_start": False,
                        },
                    )
                    resp_create.raise_for_status()
                    sid = resp_create.json()["session_id"]

                    received_counts = [0] * client_count
                    last_drop_counts = [0] * client_count
                    ready_events = [asyncio.Event() for _ in range(client_count)]
                    stop_ev = asyncio.Event()

                    async def _reader(idx: int) -> None:
                        async with websockets.connect(
                            f"{base_ws}/ws/v1/sessions/{sid}/telemetry?max_hz=15"
                        ) as ws_conn:
                            # Confirm initial handshake message before stepping begins
                            first = json.loads(await asyncio.wait_for(ws_conn.recv(), timeout=5.0))
                            received_counts[idx] += 1
                            last_drop_counts[idx] = int(first["backpressure"]["dropped_messages"])
                            ready_events[idx].set()
                            while not stop_ev.is_set():
                                try:
                                    raw = await asyncio.wait_for(ws_conn.recv(), timeout=0.15)
                                    data = json.loads(raw)
                                    received_counts[idx] += 1
                                    last_drop_counts[idx] = int(data["backpressure"]["dropped_messages"])
                                except asyncio.TimeoutError:
                                    continue

                    tasks = [asyncio.create_task(_reader(i)) for i in range(client_count)]
                    reader_joined = False
                    try:
                        # Race readiness against reader tasks so a reader crash surfaces immediately
                        async def _wait_all_ready() -> None:
                            for ev in ready_events:
                                await ev.wait()

                        ready_task = asyncio.create_task(_wait_all_ready())
                        try:
                            await asyncio.wait(
                                {ready_task, *tasks},
                                timeout=10.0,
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            for t in tasks:
                                if t.done():
                                    t.result()  # re-raise exact reader failure immediately
                                    raise RuntimeError("WebSocket reader exited unexpectedly before readiness")
                            if not ready_task.done():
                                raise TimeoutError("WebSocket subscribers did not reach ready state within 10s")
                            ready_task.result()
                        finally:
                            if not ready_task.done():
                                ready_task.cancel()
                                await asyncio.gather(ready_task, return_exceptions=True)

                        t_run0 = time.perf_counter()
                        step_lat: list[float] = []
                        trace: list[tuple[float, float, float]] = []
                        for _ in range(40):
                            for t in tasks:
                                if t.done():
                                    t.result()
                                    raise RuntimeError("WebSocket reader exited unexpectedly during stepping")
                            s0 = time.perf_counter()
                            step_resp = await client.post(
                                f"/api/v1/sessions/{sid}/control", json={"action": "single_step"}
                            )
                            step_resp.raise_for_status()
                            step_lat.append((time.perf_counter() - s0) * 1000.0)
                            gt_ego = step_resp.json()["telemetry"]["payload"]["ground_truth"]["ego_true"]
                            trace.append((float(gt_ego["x_m"]), float(gt_ego["y_m"]), float(gt_ego["v_mps"])))
                        run_elapsed = time.perf_counter() - t_run0
                        await asyncio.sleep(0.25)
                        stop_ev.set()
                        await asyncio.gather(*tasks)
                        reader_joined = True
                    finally:
                        stop_ev.set()
                        if not reader_joined:
                            for t in tasks:
                                if not t.done():
                                    t.cancel()
                            await asyncio.gather(*tasks, return_exceptions=True)
                    if not all(c >= 2 for c in received_counts):
                        raise RuntimeError(f"Subscribers did not confirm live streaming: {received_counts}")

                    del_resp = await client.delete(f"/api/v1/sessions/{sid}")
                    del_resp.raise_for_status()
                    multi_traces[f"clients_{client_count}"] = trace
                    multi_results[f"clients_{client_count}"] = {
                        "steps": len(trace),
                        "elapsed_sec": round(run_elapsed, 4),
                        "api_single_step_ms": _percentiles(step_lat),
                        "messages_received_per_client": received_counts,
                        "dropped_messages_per_client": last_drop_counts,
                        "final_ego_true_x_m": round(trace[-1][0], 6),
                        "final_ego_true_y_m": round(trace[-1][1], 6),
                        "final_ego_true_speed_mps": round(trace[-1][2], 6),
                    }
                    _sample_rss()

                # Full 40-step ego_true trace parity across 1 vs 3 read-only clients
                mc_pos_diff = 0.0
                mc_spd_diff = 0.0
                for (x1, y1, v1), (x3, y3, v3) in zip(
                    multi_traces["clients_1"], multi_traces["clients_3"], strict=True
                ):
                    mc_pos_diff = max(mc_pos_diff, math.hypot(x1 - x3, y1 - y3))
                    mc_spd_diff = max(mc_spd_diff, abs(v1 - v3))

                # 3. Camera PNG streaming latency (strict HTTP 200)
                cam_lat: list[float] = []
                cam_bytes: list[int] = []
                for _ in range(15):
                    r_step = await client.post("/api/v1/sessions/default/control", json={"action": "single_step"})
                    r_step.raise_for_status()
                    step_num = r_step.json()["telemetry"]["payload"]["step_index"]
                    c0 = time.perf_counter()
                    resp = await client.get(f"/api/v1/sessions/default/frames/overlay.png?step={step_num}")
                    resp.raise_for_status()
                    if resp.headers.get("content-type") != "image/png" or len(resp.content) < 1000:
                        raise RuntimeError(f"Invalid PNG response at step {step_num}")
                    cam_lat.append((time.perf_counter() - c0) * 1000.0)
                    cam_bytes.append(len(resp.content))
                _sample_rss()

                # 4. Replay save + load + seek latency (strict HTTP 200)
                r_save = await client.post("/api/v1/replays/save", json={"session_id": "default"})
                r_save.raise_for_status()
                saved = r_save.json()
                r0 = time.perf_counter()
                r_load = await client.post("/api/v1/replays/load", json={"replay_id": saved["replay_id"]})
                r_load.raise_for_status()
                replay_load_ms = (time.perf_counter() - r0) * 1000.0
                loaded = r_load.json()
                rsid = loaded["session_id"]
                seek_lat: list[float] = []
                for idx in range(min(10, loaded["replay_info"]["frame_count"])):
                    k0 = time.perf_counter()
                    r_seek = await client.post(f"/api/v1/replays/{rsid}/control", json={"action": "seek", "step_index": idx})
                    r_seek.raise_for_status()
                    seek_lat.append((time.perf_counter() - k0) * 1000.0)
                (await client.delete(f"/api/v1/sessions/{rsid}")).raise_for_status()
                _sample_rss()

                # 5. Neural Camera RTX 2060 CUDA benchmark (cold-start vs warm)
                neural_bench: dict[str, Any] = {"skipped": not include_neural}
                if include_neural:
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    r_nsess = await client.post(
                        "/api/v1/sessions",
                        json={
                            "scenario_id": "p5_nom_06_moving_lead_follow",
                            "simulation_mode": "sim_neural_camera",
                            "seed": 42,
                            "auto_start": False,
                        },
                    )
                    r_nsess.raise_for_status()
                    nsid = r_nsess.json()["session_id"]
                    n_step_lat: list[float] = []
                    for _ in range(18):
                        n0 = time.perf_counter()
                        r_nstep = await client.post(f"/api/v1/sessions/{nsid}/control", json={"action": "single_step"})
                        r_nstep.raise_for_status()
                        n_step_lat.append((time.perf_counter() - n0) * 1000.0)
                    r_diag = await client.get("/api/v1/diagnostics")
                    r_diag.raise_for_status()
                    diag_after = r_diag.json()
                    (await client.delete(f"/api/v1/sessions/{nsid}")).raise_for_status()
                    neural_bench = {
                        "skipped": False,
                        "steps": 18,
                        "api_step_ms": _percentiles(n_step_lat),
                        "neural_bridge": diag_after["neural_bridge"],
                        "gpu_after": diag_after["hardware"]["gpu"],
                        "within_3_5_gib_cap": (
                            (diag_after["hardware"]["gpu"].get("torch_reserved_mb") or 0.0) <= 3584.0
                        ),
                    }
                    _sample_rss()

                # 6. Warm post-load streaming soak (12s, 12 samples @ 1 Hz)
                warm_samples: list[tuple[float, float]] = []
                r_wsess = await client.post(
                    "/api/v1/sessions",
                    json={
                        "scenario_id": "p5_dev_01_straight_offset_recovery",
                        "simulation_mode": "sim_perception_synthetic",
                        "seed": 42,
                        "auto_start": True,
                    },
                )
                r_wsess.raise_for_status()
                wsid = r_wsess.json()["session_id"]
                t_warm0 = time.perf_counter()
                async with websockets.connect(f"{base_ws}/ws/v1/sessions/{wsid}/telemetry?max_hz=15") as ws_soak:
                    for i in range(12):
                        try:
                            await asyncio.wait_for(ws_soak.recv(), timeout=0.15)
                        except asyncio.TimeoutError:
                            pass
                        warm_samples.append(
                            (round(time.perf_counter() - t_warm0, 3), round(proc.memory_info().rss / (1024 * 1024), 3))
                        )
                        if i < 11:
                            await asyncio.sleep(0.95)
                (await client.delete(f"/api/v1/sessions/{wsid}")).raise_for_status()
                w_times = [t for t, _ in warm_samples]
                w_rss = [m for _, m in warm_samples]
                warm_mem_eval = interpret_sustained_memory(
                    ram_start_mb=w_rss[0],
                    ram_end_mb=w_rss[-1],
                    ram_peak_mb=max(w_rss),
                    duration_sec=max(1e-3, w_times[-1] - w_times[0]),
                    samples_mb=w_rss,
                    sample_times_sec=w_times,
                )

                r_final = await client.get("/api/v1/diagnostics")
                r_final.raise_for_status()
                final_diag = r_final.json()
                times = [t for t, _ in rss_samples]
                rss_vals = [m for _, m in rss_samples]
                mem_eval = interpret_sustained_memory(
                    ram_start_mb=rss_vals[0],
                    ram_end_mb=rss_vals[-1],
                    ram_peak_mb=max(rss_vals),
                    duration_sec=max(1e-3, times[-1] - times[0]),
                    samples_mb=rss_vals,
                    sample_times_sec=times,
                )

                return {
                    "server_port": port,
                    "server_pid_verified": my_pid,
                    "idle_ws_initial_frame_ms": _percentiles(idle_lat),
                    "idle_ws_schema_version": first_msg.get("schema_version"),
                    "multi_client_streaming": multi_results,
                    "multi_client_trace_max_pos_diff_m": mc_pos_diff,
                    "multi_client_trace_max_speed_diff_mps": mc_spd_diff,
                    "multi_client_physics_invariant": mc_pos_diff == 0.0 and mc_spd_diff == 0.0,
                    "camera_png_streaming": {
                        "latency_ms": _percentiles(cam_lat),
                        "avg_png_kb": round(statistics.fmean(cam_bytes) / 1024.0, 2) if cam_bytes else None,
                    },
                    "replay_playback": {
                        "load_sha256_ms": round(replay_load_ms, 3),
                        "seek_latency_ms": _percentiles(seek_lat),
                    },
                    "neural_camera_cuda": neural_bench,
                    "final_diagnostics_snapshot": final_diag,
                    "benchmark_cold_to_neural_memory_v6": mem_eval.to_dict(),
                    "benchmark_warm_steady_state_memory_v6": warm_mem_eval.to_dict(),
                }
        finally:
            server.should_exit = True
            thread.join(timeout=5.0)


def main() -> int:
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    scenario_id = "p5_dev_01_straight_offset_recovery"
    steps = 250

    print("[bench] Running Phase 05 direct headless baseline...")
    p5_direct = _benchmark_headless_direct(scenario_id, steps=steps)

    print("[bench] Running Phase 06 ResearchSimulatorAdapter headless...")
    p6_adapter = _benchmark_adapter_headless(scenario_id, steps=steps)

    max_pos_diff = 0.0
    max_vel_diff = 0.0
    for (x1, y1, v1), (x2, y2, v2) in zip(p5_direct["ego_trace"], p6_adapter["ego_trace"], strict=True):
        max_pos_diff = max(max_pos_diff, math.hypot(x1 - x2, y1 - y2))
        max_vel_diff = max(max_vel_diff, abs(v1 - v2))

    p5_sps = p5_direct["steps_per_sec"]
    p6_sps = p6_adapter["steps_per_sec"]
    throughput_delta_pct = round(((p6_sps - p5_sps) / p5_sps) * 100.0, 2) if p5_sps > 0 else 0.0

    print("[bench] Running live FastAPI + WebSocket + Replay + RTX 2060 Neural Camera benchmarks...")
    live_results = asyncio.run(_run_live_server_benchmarks(include_neural=True))

    report = {
        "schema_version": "6.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scenario_id": scenario_id,
        "unit_conventions": {
            "memory_mb_fields": "binary MiB (bytes / 1024^2)",
            "png_kb_field": "binary KiB (bytes / 1024)",
            "ram_gb_fields": "binary GiB (bytes / 1024^3)",
        },
        "hardware": {
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "headless_comparison": {
            "phase05_direct": {k: v for k, v in p5_direct.items() if k != "ego_trace"},
            "phase06_adapter": {k: v for k, v in p6_adapter.items() if k != "ego_trace"},
            "throughput_delta_pct": throughput_delta_pct,
            "within_10pct_degradation_target": throughput_delta_pct >= -10.0,
            "determinism_max_position_diff_m": max_pos_diff,
            "determinism_max_speed_diff_mps": max_vel_diff,
            "determinism_bit_exact": max_pos_diff == 0.0 and max_vel_diff == 0.0,
        },
        "live_server_benchmarks": live_results,
    }

    out_path = REPO_ROOT / "reports" / "assets" / "phase06" / "phase06_performance_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[bench] Saved -> {out_path}")
    print(
        f"[bench] Headless P5={p5_sps} steps/s vs P6={p6_sps} steps/s ({throughput_delta_pct:+.2f}%), "
        f"determinism_diff={max_pos_diff}, multi_client_diff={live_results['multi_client_trace_max_pos_diff_m']}, "
        f"neural_within_3.5GiB={live_results['neural_camera_cuda'].get('within_3_5_gib_cap')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
