"""Phase 05 Performance Profiling, Complexity Scaling & 10-Minute Sustained Workloads (Workstream O).

Measures:
1. Per-component latency profile across all 9 simulator stages:
   - physics_step, traffic_update, virtual_camera_render, neural_perception,
     spatial_fusion, planning_engine, controller_step, ui_state_render, replay_serialize.
2. Post-optimization complexity scaling benchmark (`n = 0, 1, 5, 10, 20, 30` obstacles, 51 candidates)
   directly comparable to the pre-optimization `fc3077e` baseline in Report 35!
3. Sustained Closed-Loop Simulator Workload (`>= 605 s`, repeated scenario rotation clearly disclosed):
   - Runs `ClosedLoopSimulator` continuously across nominal, curved, lead, challenging & fault scenarios.
   - Tracks throughput, tick/plan/controller P50/P95/P99/max latencies, real-time factor, RSS RAM drift,
     exceptions, and collision count -> `reports/assets/phase05/sustained_sim_10min.json`.
4. Sustained Neural-Camera Closed-Loop Workload (`>= 605 s`, RTX 2060 CUDA, repeated scenario rotation):
   - Runs frozen Phase 01-03 `NeuralCameraPerceptionBridge` inside `ClosedLoopSimulator` continuously.
   - Monitors peak CUDA allocated/reserved VRAM (`<= 3.5 GiB` cap!), FPS, latency percentiles, RAM drift,
     and stability -> `reports/assets/phase05/sustained_neural_sim_10min.json`.

Saves `reports/assets/phase05/phase05_performance_profile.json` + the two 10-minute sustained JSONs.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.core.closed_loop import ClosedLoopSimulator
from simulation.scenarios.phase05_catalog import get_phase05_scenario
from simulation.sensors.neural_bridge import NeuralCameraPerceptionBridge
from simulation.sensors.virtual_camera import PerspectiveVirtualCamera, VirtualCameraConfig
from src.contracts.planning import (
    OperatingMode,
    PlanningSceneContext,
    RouteIntent,
    SimEgoState,
    SimObstacleObservation,
    VehicleDimensions,
    VelocityProvenance,
)
from src.contracts.simulation import ExecutionPolicy, SimulationMode
from src.contracts.spatial import SpatialMode
from src.planning.engine import PlanningEngine, PlanningEngineConfig
from src.planning.occupancy import OccupancyBuilder

ASSETS_DIR = ROOT / "reports" / "assets" / "phase05"
PHASE04_CFG_PATH = ROOT / "configs" / "phase04_planning.yaml"


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _stats(vals: list[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def _benchmark_complexity_scaling(counts: tuple[int, ...] = (0, 1, 5, 10, 20, 30), iters: int = 20) -> list[dict[str, Any]]:
    cfg = PlanningEngineConfig.from_yaml(PHASE04_CFG_PATH)
    eng = PlanningEngine(replace(cfg, fallback=replace(cfg.fallback, enforce_wallclock_deadline=False)))
    eng_enforced = PlanningEngine(replace(cfg, fallback=replace(cfg.fallback, enforce_wallclock_deadline=True)))
    occ_builder = OccupancyBuilder(cfg.occupancy)
    route = RouteIntent("bench_r", tuple((float(i * 4.0), 0.0) for i in range(45)), target_speed_mps=10.0, corridor_half_width_m=3.2)
    ego = SimEgoState(10.0, 0.0, 0.0, 9.0, 0.0, 0.0, 1.0)
    corridor = [[[-4.0, -3.2], [55.0, -3.2], [55.0, 3.2], [-4.0, 3.2]]]

    rows: list[dict[str, Any]] = []
    for n in counts:
        obs = [
            SimObstacleObservation(
                object_id=f"obs_{k}",
                canonical_class="car",
                x_m=28.0 + (k % 6) * 8.0,
                y_m=(-2.6 if k % 2 == 0 else 2.6) + (k // 6) * 1.4,
                length_m=4.5,
                width_m=1.9,
                yaw_rad=0.0,
                vx_mps=5.0,
                vy_mps=0.0,
                velocity_provenance=VelocityProvenance.SIMULATOR_GROUND_TRUTH,
                is_metric=True,
            )
            for k in range(n)
        ]
        _, occ = occ_builder.build(known_free_polygons_xy=corridor, obstacles=obs)
        ctx = PlanningSceneContext(
            simulation_run_id="bench_scale",
            scenario_id=f"scale_n{n}",
            frame_id=1,
            simulation_timestamp_sec=1.0,
            operating_mode=OperatingMode.SIM_ORACLE,
            spatial_mode=SpatialMode.METRIC_ESTIMATED,
            calibration_status="verified",
            ego_state=ego,
            vehicle_dimensions=VehicleDimensions(),
            route_intent=route,
            obstacles=obs,
            occupancy_evidence=occ,
            provenance={"source_kind": "synthetic_sim", "simulation_only": True, "is_real_world_footage": False, "contains_ground_truth": True},
        )
        # Warmup
        eng.plan(ctx)
        eng_enforced.plan(ctx)

        uncon_ms: list[float] = []
        feas_ms: list[float] = []
        enf_ms: list[float] = []
        enf_misses = 0
        for _ in range(iters):
            t0 = time.perf_counter()
            res = eng.plan(ctx)
            uncon_ms.append((time.perf_counter() - t0) * 1000.0)
            feas_ms.append(float(res.stage_timings_ms.get("feasibility_collision_ms", 0.0)))

            t1 = time.perf_counter()
            res_e = eng_enforced.plan(ctx)
            el = (time.perf_counter() - t1) * 1000.0
            enf_ms.append(el)
            if el > cfg.fallback.deadline_ms or res_e.fallback_reason == "deadline_overrun_fail_closed":
                enf_misses += 1

        rows.append(
            {
                "obstacle_count": n,
                "iterations": iters,
                "unconstrained_total_ms": _stats(uncon_ms),
                "unconstrained_feasibility_collision_ms": _stats(feas_ms),
                "enforced_40ms_total_ms": _stats(enf_ms),
                "enforced_40ms_deadline_misses": enf_misses,
                "enforced_40ms_miss_rate": round(enf_misses / iters, 4),
            }
        )
        print(
            f"  [SCALE n={n:2d}] uncon P50/P95={rows[-1]['unconstrained_total_ms']['p50_ms']:.2f}/{rows[-1]['unconstrained_total_ms']['p95_ms']:.2f} ms "
            f"(feas P95={rows[-1]['unconstrained_feasibility_collision_ms']['p95_ms']:.2f} ms) | enforced misses={enf_misses}/{iters}",
            flush=True,
        )
    return rows


def _profile_nine_components(seed: int = 42) -> dict[str, Any]:
    """Profile all 9 simulator components individually on a representative closed-loop run."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sc = replace(get_phase05_scenario("p5_nom_06_moving_lead_follow"), duration_sec=3.0)
    cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset="daylight"))
    bridge = NeuralCameraPerceptionBridge(cam, device=device, fps=10.0)
    sim = ClosedLoopSimulator(
        sc,
        simulation_mode=SimulationMode.SIM_NEURAL_CAMERA,
        execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
        neural_bridge=bridge,
        virtual_camera=cam,
        seed=seed,
    )
    ui_render_ms: list[float] = []
    cam_render_ms: list[float] = []
    replay_ser_ms: list[float] = []

    run_res = sim.run_until_complete(record_replay=True)
    # Separately time physics step, traffic update, virtual camera render, UI payload & replay JSON serialization
    phys_ms: list[float] = []
    traffic_ms: list[float] = []
    from simulation.dynamics import KinematicBicycleModel
    from src.contracts.simulation import SimControlCommand, SimVehicleState
    vmod = KinematicBicycleModel()
    vst = SimVehicleState(0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for k in range(200):
        cmd = SimControlCommand(0.1, 0.02, vst.timestamp_sec, None, "profile", "prof", sc.scenario_id)
        tp0 = time.perf_counter()
        vst = vmod.step(vst, cmd, 0.02)
        phys_ms.append((time.perf_counter() - tp0) * 1000.0)
        tt0 = time.perf_counter()
        _ = tuple(a.state_at(vst.timestamp_sec, sim.road) for a in sc.actors)
        traffic_ms.append((time.perf_counter() - tt0) * 1000.0)

    ego_sample = sim.backend.get_true_ego_state()
    actors_sample = tuple(a.state_at(ego_sample.timestamp_sec, sim.road) for a in sc.actors)
    for k in range(30):
        t0 = time.perf_counter()
        _ = json.dumps(sim.get_ui_state_payload(), allow_nan=False)
        ui_render_ms.append((time.perf_counter() - t0) * 1000.0)
        # Time a FRESH uncached 640x480 3D perspective camera render directly!
        t1 = time.perf_counter()
        _ = cam.render(
            frame_id=k,
            timestamp_sec=ego_sample.timestamp_sec,
            ego_x_m=ego_sample.x_m,
            ego_y_m=ego_sample.y_m,
            ego_yaw_rad=ego_sample.yaw_rad,
            road=sim.road,
            actors=actors_sample,
        )
        cam_render_ms.append((time.perf_counter() - t1) * 1000.0)

    if run_res.replay is not None:
        unsealed = replace(run_res.replay, integrity_sha256="")
        for _ in range(10):
            # Time full SHA-256 sealing + strict JSON serialization (not cached digest!)
            t2 = time.perf_counter()
            digest = unsealed.compute_integrity_sha256()
            sealed = replace(unsealed, integrity_sha256=digest)
            _ = json.dumps(sealed.to_dict(), allow_nan=False)
            replay_ser_ms.append((time.perf_counter() - t2) * 1000.0)

    timings = {f"{k}_ms": _stats(v) for k, v in run_res.component_timings_ms.items()}
    timings["physics_step_ms"] = _stats(phys_ms)
    timings["traffic_update_ms"] = _stats(traffic_ms)
    timings["virtual_camera_fresh_render_ms"] = _stats(cam_render_ms)
    timings["ui_payload_serialize_ms"] = _stats(ui_render_ms)
    timings["replay_seal_and_serialize_ms"] = _stats(replay_ser_ms)

    del bridge
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return timings


def _run_sustained_simulator_workload(duration_sec: float, seed: int = 42) -> dict[str, Any]:
    """Run continuous closed-loop simulator workload (repeated rotation across 6 diverse scenarios)."""
    proc = psutil.Process(os.getpid())
    gc.collect()
    ram_start_mb = proc.memory_info().rss / (1024**2)

    rotation_ids = (
        "p5_nom_01_straight_follow",
        "p5_nom_02_curved_follow",
        "p5_nom_06_moving_lead_follow",
        "p5_chal_01_cut_in_vehicle",
        "p5_chal_08_synthetic_traffic_light",
        "p5_tc_01_planner_deadline_overrun",
    )
    modes = (SimulationMode.SIM_ORACLE, SimulationMode.SIM_PERCEPTION_SYNTHETIC)

    t_start = time.perf_counter()
    scenarios_completed = 0
    total_physics_ticks = 0
    total_sim_time_sec = 0.0
    total_collisions = 0
    exceptions = 0
    plan_lats: list[float] = []
    ctrl_lats: list[float] = []
    ram_samples_mb: list[float] = [ram_start_mb]

    idx = 0
    while (time.perf_counter() - t_start) < duration_sec:
        sid = rotation_ids[idx % len(rotation_ids)]
        mode = modes[(idx // len(rotation_ids)) % len(modes)]
        sc = replace(get_phase05_scenario(sid), duration_sec=min(get_phase05_scenario(sid).duration_sec, 6.0))
        try:
            sim = ClosedLoopSimulator(
                sc,
                simulation_mode=mode,
                execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
                seed=seed + (idx % 17),
            )
            res = sim.run_until_complete(record_replay=False)
            scenarios_completed += 1
            total_physics_ticks += len(res.ticks)
            total_sim_time_sec += res.evaluation.sim_duration_sec
            total_collisions += res.evaluation.collision_count
            plan_lats.extend(res.component_timings_ms.get("planner", []))
            ctrl_lats.extend(res.component_timings_ms.get("controller", []))
        except Exception:
            exceptions += 1
        idx += 1
        if idx % 5 == 0:
            ram_samples_mb.append(proc.memory_info().rss / (1024**2))

    wall_elapsed = time.perf_counter() - t_start
    gc.collect()
    ram_end_mb = proc.memory_info().rss / (1024**2)
    ram_drift = ram_end_mb - ram_start_mb

    return {
        "schema_version": "5.0.0",
        "workload_type": "closed_loop_simulator_repeated_rotation",
        "scenario_rotation_ids": list(rotation_ids),
        "unique_scenarios_in_rotation": len(rotation_ids),
        "git_head": _git_head(),
        "wall_duration_sec": round(wall_elapsed, 2),
        "scenarios_completed": scenarios_completed,
        "total_physics_ticks": total_physics_ticks,
        "total_simulated_time_sec": round(total_sim_time_sec, 2),
        "mean_real_time_factor": round(total_sim_time_sec / max(1e-6, wall_elapsed), 3),
        "physics_ticks_per_sec": round(total_physics_ticks / max(1e-6, wall_elapsed), 2),
        "total_collisions": total_collisions,
        "exception_count": exceptions,
        "planner_latency_ms": _stats(plan_lats),
        "planner_over_40ms_count": int(sum(1 for x in plan_lats if x > 40.0)),
        "planner_over_40ms_rate": round(sum(1 for x in plan_lats if x > 40.0) / max(1, len(plan_lats)), 5),
        "controller_latency_ms": _stats(ctrl_lats),
        "ram_start_mb": round(ram_start_mb, 2),
        "ram_end_mb": round(ram_end_mb, 2),
        "ram_peak_mb": round(max(ram_samples_mb), 2),
        "ram_drift_mb": round(ram_drift, 2),
        "memory_stable": abs(ram_drift) < 150.0,
    }


def _run_sustained_neural_workload(duration_sec: float, seed: int = 42) -> dict[str, Any]:
    """Run continuous integrated RTX 2060 CUDA SIM_NEURAL_CAMERA workload (repeated rotation)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = psutil.Process(os.getpid())
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    ram_start_mb = proc.memory_info().rss / (1024**2)

    rotation_specs = (
        ("p5_nom_01_straight_follow", "daylight", 4.0),
        ("p5_nom_02_curved_follow", "daylight", 4.0),
        ("p5_nom_06_moving_lead_follow", "daylight", 4.0),
        ("p5_nom_05_stationary_lead_stop", "dusk", 4.0),
    )
    base_cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset="daylight"))
    bridge = NeuralCameraPerceptionBridge(base_cam, device=device, fps=10.0)

    t_start = time.perf_counter()
    scenarios_completed = 0
    total_physics_ticks = 0
    total_neural_frames = 0
    total_sim_time_sec = 0.0
    total_collisions = 0
    exceptions = 0
    neural_lats: list[float] = []
    plan_lats: list[float] = []
    ram_samples_mb: list[float] = [ram_start_mb]
    vram_samples_mib: list[float] = []

    idx = 0
    while (time.perf_counter() - t_start) < duration_sec:
        sid, lighting, dur = rotation_specs[idx % len(rotation_specs)]
        sc = replace(get_phase05_scenario(sid), lighting_preset=lighting, duration_sec=dur)
        cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset=lighting))
        bridge.virtual_camera = cam
        try:
            sim = ClosedLoopSimulator(
                sc,
                simulation_mode=SimulationMode.SIM_NEURAL_CAMERA,
                execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
                neural_bridge=bridge,
                virtual_camera=cam,
                seed=seed + (idx % 11),
            )
            res = sim.run_until_complete(record_replay=False)
            scenarios_completed += 1
            total_physics_ticks += len(res.ticks)
            total_sim_time_sec += res.evaluation.sim_duration_sec
            total_collisions += res.evaluation.collision_count
            if res.evaluation.neural_summary:
                total_neural_frames += int(res.evaluation.neural_summary.get("frames_evaluated", 0))
            neural_lats.extend(res.component_timings_ms.get("perception", []))
            plan_lats.extend(res.component_timings_ms.get("planner", []))
        except Exception:
            exceptions += 1
        idx += 1
        ram_samples_mb.append(proc.memory_info().rss / (1024**2))
        if device == "cuda":
            vram_samples_mib.append(torch.cuda.memory_reserved() / (1024**2))

    wall_elapsed = time.perf_counter() - t_start
    peak_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if device == "cuda" else 0.0
    peak_resv_mib = round(torch.cuda.max_memory_reserved() / (1024**2), 2) if device == "cuda" else 0.0
    del bridge
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    ram_end_mb = proc.memory_info().rss / (1024**2)
    ram_drift = ram_end_mb - ram_start_mb

    return {
        "schema_version": "5.0.0",
        "workload_type": "integrated_neural_camera_simulation_repeated_rotation",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "scenario_rotation": [f"{s}:{l}" for s, l, _ in rotation_specs],
        "unique_scenarios_in_rotation": len(rotation_specs),
        "git_head": _git_head(),
        "wall_duration_sec": round(wall_elapsed, 2),
        "scenarios_completed": scenarios_completed,
        "total_physics_ticks": total_physics_ticks,
        "total_neural_frames": total_neural_frames,
        "effective_neural_fps": round(total_neural_frames / max(1e-6, wall_elapsed), 3),
        "total_simulated_time_sec": round(total_sim_time_sec, 2),
        "mean_real_time_factor": round(total_sim_time_sec / max(1e-6, wall_elapsed), 3),
        "total_collisions": total_collisions,
        "exception_count": exceptions,
        "neural_perception_latency_ms": _stats(neural_lats),
        "planner_latency_ms": _stats(plan_lats),
        "peak_vram_allocated_mib": peak_alloc_mib,
        "peak_vram_reserved_mib": peak_resv_mib,
        "mean_vram_reserved_mib": round(float(np.mean(vram_samples_mib)), 2) if vram_samples_mib else 0.0,
        "vram_within_3p5_gib_cap": peak_resv_mib <= 3584.0,
        "ram_start_mb": round(ram_start_mb, 2),
        "ram_end_mb": round(ram_end_mb, 2),
        "ram_peak_mb": round(max(ram_samples_mb), 2),
        "ram_drift_mb": round(ram_drift, 2),
        "memory_stable": abs(ram_drift) < 250.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 05 Workstream O benchmarks and 10-minute sustained workloads.")
    parser.add_argument("--sim-sustained-sec", type=float, default=605.0, help="Closed-loop sim sustained duration (>=600s)")
    parser.add_argument("--neural-sustained-sec", type=float, default=605.0, help="Neural-camera sustained duration (>=600s)")
    parser.add_argument("--skip-sustained", action="store_true", help="Only run component profile & complexity scaling")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/4] Benchmarking post-optimization complexity scaling (n=0..30 obstacles)...", flush=True)
    scaling = _benchmark_complexity_scaling()

    print("[2/4] Profiling all 9 simulator components independently...", flush=True)
    comp_profile = _profile_nine_components(seed=args.seed)

    profile_payload = {
        "schema_version": "5.0.0",
        "git_head": _git_head(),
        "complexity_scaling_post_optimization": scaling,
        "component_profile_ms": comp_profile,
    }
    (ASSETS_DIR / "phase05_performance_profile.json").write_text(
        json.dumps(profile_payload, indent=2, allow_nan=False), encoding="utf-8"
    )

    if not args.skip_sustained:
        print(f"[3/4] Running {args.sim_sustained_sec:.0f}s sustained closed-loop simulator workload...", flush=True)
        sim_sust = _run_sustained_simulator_workload(args.sim_sustained_sec, seed=args.seed)
        (ASSETS_DIR / "sustained_sim_10min.json").write_text(json.dumps(sim_sust, indent=2, allow_nan=False), encoding="utf-8")
        print(
            f"  [SIM 10-MIN] {sim_sust['wall_duration_sec']}s | {sim_sust['scenarios_completed']} runs | "
            f"{sim_sust['total_physics_ticks']} ticks | RTF={sim_sust['mean_real_time_factor']}x | "
            f"plan P50/P95={sim_sust['planner_latency_ms']['p50_ms']}/{sim_sust['planner_latency_ms']['p95_ms']} ms | "
            f"RAM drift={sim_sust['ram_drift_mb']:+.2f} MB | coll={sim_sust['total_collisions']} | exc={sim_sust['exception_count']}",
            flush=True,
        )

        print(f"[4/4] Running {args.neural_sustained_sec:.0f}s sustained RTX 2060 CUDA neural-camera simulation workload...", flush=True)
        neural_sust = _run_sustained_neural_workload(args.neural_sustained_sec, seed=args.seed)
        (ASSETS_DIR / "sustained_neural_sim_10min.json").write_text(
            json.dumps(neural_sust, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(
            f"  [NEURAL 10-MIN] {neural_sust['wall_duration_sec']}s | {neural_sust['scenarios_completed']} runs | "
            f"{neural_sust['total_neural_frames']} neural frames ({neural_sust['effective_neural_fps']} FPS) | "
            f"VRAM resv={neural_sust['peak_vram_reserved_mib']} MiB | RAM drift={neural_sust['ram_drift_mb']:+.2f} MB | exc={neural_sust['exception_count']}",
            flush=True,
        )
    else:
        print("[3-4/4] Skipped sustained runs (--skip-sustained).", flush=True)

    print("WORKSTREAM O BENCHMARKS COMPLETED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
