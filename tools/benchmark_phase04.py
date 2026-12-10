"""Phase 04 Performance Benchmark, Complexity Scaling, CUDA Budget Check & Mandatory >=10-Min Sustained Workload (Workstream P)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.contracts.planning import (
    OperatingMode,
    PlanningSceneContext,
    RouteIntent,
    SimEgoState,
    SimObstacleObservation,
    VehicleDimensions,
    VelocityProvenance,
)
from src.contracts.spatial import SpatialMode
from src.fusion import (
    LaneReconstructionConfig,
    SpatialFusionConfig,
    SpatialSceneFuser,
    TemporalBEVConfig,
    UnavailableEgoMotionProvider,
)
from src.geometry import BEVGridSpec, load_camera_registry
from src.perception.orchestrator import SchedulePolicy
from src.planning import (
    OccupancyBuilder,
    OccupancyConfig,
    Phase03SceneAdapter,
    PlanningEngine,
    PlanningEngineConfig,
)
from simulation.scenario_runner import PerceptionMode, ScenarioRunner
from simulation.scenarios import MANDATORY_ACCEPTANCE_SCENARIOS, get_scenario_by_id
from tools.demo_phase03 import CAMERAS_YAML, _build_orchestrator, _load_spatial_cfg, open_validated_video


def _synthetic_benchmark_context(n_obstacles: int) -> PlanningSceneContext:
    pts = tuple((float(x), 0.0) for x in range(0, 151, 5))
    ego = SimEgoState(x_m=0.0, y_m=0.0, yaw_rad=0.0, speed_mps=9.5, accel_mps2=0.0, yaw_rate_rad_s=0.0, timestamp_sec=1.0)
    route = RouteIntent("bench_route", pts, 10.0, 3.2, "lane_follow")
    obs = []
    for i in range(n_obstacles):
        lane_y = 0.0 if i == 0 else (3.4 if i % 2 == 1 else -3.4)
        obs.append(
            SimObstacleObservation(
                object_id=f"bench_obs_{i}",
                canonical_class="car",
                x_m=18.0 + (i // 2) * 8.0,
                y_m=lane_y,
                length_m=4.5,
                width_m=1.9,
                yaw_rad=0.0,
                vx_mps=6.5,
                vy_mps=0.0,
                velocity_provenance=VelocityProvenance.SIMULATOR_GROUND_TRUTH,
                bound_x_m=0.25,
                bound_y_m=0.15,
            )
        )
    known_free = [[[-5.0, -4.5], [55.0, -4.5], [55.0, 4.5], [-5.0, 4.5]]]
    _, occ_ev = OccupancyBuilder(OccupancyConfig()).build(
        known_free_polygons_xy=known_free,
        obstacles=obs,
        reliable_range_x_m=50.0,
        ego_pose=(0.0, 0.0, 0.0),
    )
    return PlanningSceneContext(
        simulation_run_id="bench_run",
        scenario_id=f"bench_n{n_obstacles}",
        frame_id=1,
        simulation_timestamp_sec=1.0,
        operating_mode=OperatingMode.SIM_ORACLE,
        spatial_mode=SpatialMode.METRIC_ESTIMATED,
        calibration_status="verified",
        provenance={"simulation_only": True, "is_real_world_footage": False},
        ego_state=ego,
        vehicle_dimensions=VehicleDimensions(),
        route_intent=route,
        obstacles=obs,
        occupancy_evidence=occ_ev,
    )


def _benchmark_planning_scaling(cfg_path: Path, ticks_per_level: int = 80) -> dict[str, Any]:
    counts = [0, 1, 3, 6, 12, 20, 30]
    out: dict[str, Any] = {"obstacle_counts": counts, "frenet_lattice": {}, "reference_baseline": {}}

    for mode_name in ("frenet_lattice", "reference_baseline"):
        cfg = PlanningEngineConfig.from_yaml(cfg_path, planner_mode=mode_name)
        engine = PlanningEngine(cfg)
        for n_obs in counts:
            ctx = _synthetic_benchmark_context(n_obs)
            # Warmup
            for _ in range(5):
                engine.plan(ctx)
            totals = []
            stages: dict[str, list[float]] = {}
            for _ in range(ticks_per_level):
                res = engine.plan(ctx)
                totals.append(res.planning_latency_ms)
                for sk, sv in res.stage_timings_ms.items():
                    stages.setdefault(sk, []).append(float(sv))
            arr = np.asarray(totals, dtype=np.float64)
            out[mode_name][str(n_obs)] = {
                "ticks": ticks_per_level,
                "mean_ms": round(float(arr.mean()), 3),
                "p50_ms": round(float(np.median(arr)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "p99_ms": round(float(np.percentile(arr, 99)), 3),
                "max_ms": round(float(arr.max()), 3),
                "stretch_goal_p95_under_10ms": bool(float(np.percentile(arr, 95)) < 10.0),
                "deadline_p99_under_40ms": bool(float(np.percentile(arr, 99)) < 40.0),
                "stage_means_ms": {k: round(float(np.mean(v)), 3) for k, v in stages.items()},
            }
    return out


def _benchmark_integrated_cuda_budget(cfg_path: Path, device: str = "cuda", n_frames: int = 40) -> dict[str, Any]:
    """Measure Phase 03 Perception + Spatial Fusion + Phase 04 Passive Audit VRAM & throughput on RTX 2060."""
    proc = psutil.Process(os.getpid())
    ram_before_mb = proc.memory_info().rss / (1024**2)

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    spatial_cfg = _load_spatial_cfg()
    registry = load_camera_registry(CAMERAS_YAML)
    bg, lc, tc = spatial_cfg["bev_grid"], spatial_cfg["lane_reconstruction"], spatial_cfg["temporal_bev"]
    grid = BEVGridSpec(float(bg["x_min_m"]), float(bg["x_max_m"]), float(bg["y_min_m"]), float(bg["y_max_m"]), float(bg["resolution_m_per_cell"]))
    orch = _build_orchestrator(device, SchedulePolicy.SCHEDULED, fps=20.0, strides=(2, 3, 6))
    fuser = SpatialSceneFuser(
        SpatialFusionConfig(
            allow_non_metric_fitting=True,
            allow_non_metric_stabilization=True,
            lane_reconstruction=LaneReconstructionConfig(
                min_component_area_px=int(lc["min_component_area_px"]),
                min_bev_points=int(lc["min_bev_points"]),
                min_x_span_m=float(lc["min_x_span_m"]),
            ),
            temporal_bev=TemporalBEVConfig(
                filter_mode=str(tc.get("filter_mode", "adaptive_kalman_ema")),
                base_ema_alpha=float(tc["base_ema_alpha"]),
                min_ema_alpha=float(tc["min_ema_alpha"]),
                max_ema_alpha=float(tc["max_ema_alpha"]),
                max_missing_frames=int(tc["max_missing_frames"]),
                max_stale_seconds=float(tc["max_stale_seconds"]),
            ),
        ),
        grid_spec=grid,
    )
    adapter = Phase03SceneAdapter()
    engine = PlanningEngine(PlanningEngineConfig.from_yaml(cfg_path))
    prof = registry["comma2k19_eon_nominal"]

    vid_path = REPO_ROOT / "data/raw/phase02/videos/comma2k19_day_highway/video.mp4"
    cap = open_validated_video(vid_path)
    frames_rgb = []
    for _ in range(n_frames):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    orch.reset_stream("bench_p03_p04")
    fuser.reset_stream("bench_p03_p04")
    t0 = time.perf_counter()
    p04_audit_ms = []
    for idx, rgb in enumerate(frames_rgb):
        pf = orch.process_rgb(rgb, stream_id="bench_p03_p04", frame_id=idx, timestamp=idx / 20.0)
        scene, payload = fuser.fuse(pf, prof, UnavailableEgoMotionProvider().get_delta())
        ta = time.perf_counter()
        audit = adapter.audit_real_replay(scene)
        ctx = adapter.adapt_bev_scene(scene, payload, simulation_run_id="bench_int", scenario_id="bench_real", ego_state=None, route_intent=None, is_real_world_footage=True)
        res = engine.plan(ctx)
        assert audit.emitted_trajectory is None and res.selected_candidate is None
        p04_audit_ms.append((time.perf_counter() - ta) * 1000.0)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    peak_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if (device == "cuda" and torch.cuda.is_available()) else 0.0
    peak_res_mib = round(torch.cuda.max_memory_reserved() / (1024**2), 2) if (device == "cuda" and torch.cuda.is_available()) else 0.0
    ram_after_mb = proc.memory_info().rss / (1024**2)

    orch.close()
    del orch
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "device": device,
        "frames_processed": len(frames_rgb),
        "total_elapsed_sec": round(elapsed_s, 3),
        "combined_fps": round(len(frames_rgb) / max(1e-6, elapsed_s), 2),
        "phase04_passive_audit_mean_ms": round(float(np.mean(p04_audit_ms)), 3),
        "peak_cuda_allocated_mib": peak_alloc_mib,
        "peak_cuda_reserved_mib": peak_res_mib,
        "within_3p5_gib_vram_budget": bool(peak_res_mib <= 3584.0),
        "host_ram_before_mb": round(ram_before_mb, 2),
        "host_ram_after_mb": round(ram_after_mb, 2),
    }


def _run_sustained_workload(cfg_path: Path, target_seconds: float) -> dict[str, Any]:
    """Execute mandatory >=10-minute (600 s) sustained scenario workload monitoring latency, memory drift, and stability."""
    cfg = PlanningEngineConfig.from_yaml(cfg_path, planner_mode="frenet_lattice")
    runner = ScenarioRunner(cfg, seed=42)
    proc = psutil.Process(os.getpid())
    psutil.cpu_percent(interval=None)

    # Rotate across diverse nominal, challenging, fault, and noisy perception scenarios!
    rotation: list[tuple[str, PerceptionMode]] = [
        ("nom_01_straight_lane_follow", PerceptionMode.MODE_A_SIM_ORACLE),
        ("nom_02_curved_reference_path", PerceptionMode.MODE_A_SIM_ORACLE),
        ("nom_03b_offset_hazard_bypass", PerceptionMode.MODE_A_SIM_ORACLE),
        ("nom_04_slower_moving_lead", PerceptionMode.MODE_C_SIM_PERCEPTION_NOISY),
        ("chal_01_simulated_cut_in", PerceptionMode.MODE_A_SIM_ORACLE),
        ("chal_02_abrupt_lead_decel", PerceptionMode.MODE_A_SIM_ORACLE),
        ("chal_03_crossing_pedestrian", PerceptionMode.MODE_A_SIM_ORACLE),
        ("chal_06_unknown_occupancy_ahead", PerceptionMode.MODE_A_SIM_ORACLE),
        ("chal_07_ambiguous_lane_geometry", PerceptionMode.MODE_E_SIM_PERCEPTION_DEGRADED),
        ("fault_03_stale_detections", PerceptionMode.MODE_A_SIM_ORACLE),
        ("fault_12_recovery_after_valid_inputs_return", PerceptionMode.MODE_A_SIM_ORACLE),
    ]
    manifests = [(get_scenario_by_id(sid), pm) for sid, pm in rotation]

    # Flush prior CUDA/PyTorch caches and run a short warmup before baseline RSS measurement
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for scen, pmode in manifests[:3]:
        runner.run_scenario(scen, mode=pmode, record_steps=False, run_id="sustained_warmup")
    gc.collect()

    t_start = time.perf_counter()
    ram_start_mb = proc.memory_info().rss / (1024**2)
    ram_peak_mb = ram_start_mb
    total_scenarios = 0
    total_steps = 0
    total_collisions = 0
    total_invalid_plans = 0
    total_unknown_violations = 0
    total_exceptions = 0
    pooled_ticks: list[float] = []
    all_p50: list[float] = []
    all_p95: list[float] = []
    all_max: list[float] = []
    minute_buckets: list[dict[str, Any]] = []
    cur_bucket_idx = 0
    bucket_ticks: list[float] = []
    bucket_steps = 0

    rot_idx = 0
    while True:
        elapsed = time.perf_counter() - t_start
        if elapsed >= target_seconds:
            break
        scen, pmode = manifests[rot_idx % len(manifests)]
        rot_idx += 1
        try:
            m, _ = runner.run_scenario(scen, mode=pmode, record_steps=False, run_id=f"sustained_{total_scenarios}")
            total_scenarios += 1
            total_steps += m.total_steps
            total_collisions += m.collision_count_independent_oracle
            total_invalid_plans += m.invalid_plan_accepted_count
            total_unknown_violations += m.unknown_space_violation_steps
            all_p50.append(m.latency_p50_ms)
            all_p95.append(m.latency_p95_ms)
            all_max.append(m.latency_max_ms)
            ticks = runner._last_run_tick_latencies
            pooled_ticks.extend(ticks)
            bucket_ticks.extend(ticks)
            bucket_steps += m.total_steps
        except Exception:
            total_exceptions += 1

        rss_mb = proc.memory_info().rss / (1024**2)
        if rss_mb > ram_peak_mb:
            ram_peak_mb = rss_mb

        new_elapsed = time.perf_counter() - t_start
        if int(new_elapsed // 60) > cur_bucket_idx:
            bt_arr = np.asarray(bucket_ticks, dtype=np.float64)
            minute_buckets.append(
                {
                    "minute": cur_bucket_idx + 1,
                    "elapsed_sec": round(new_elapsed, 1),
                    "steps_in_minute": bucket_steps,
                    "pooled_p50_ms": round(float(np.percentile(bt_arr, 50)), 3) if bt_arr.size else 0.0,
                    "pooled_p95_ms": round(float(np.percentile(bt_arr, 95)), 3) if bt_arr.size else 0.0,
                    "rss_mb": round(rss_mb, 2),
                    "cpu_percent": round(float(psutil.cpu_percent(interval=None)), 1),
                }
            )
            cur_bucket_idx = int(new_elapsed // 60)
            bucket_ticks.clear()
            bucket_steps = 0

    total_elapsed = time.perf_counter() - t_start
    ram_end_mb = proc.memory_info().rss / (1024**2)
    ram_drift_mb = ram_end_mb - ram_start_mb
    ram_peak_growth_mb = ram_peak_mb - ram_start_mb

    # Measure steady-state RSS slope over post-warmup minute buckets (minutes 2..N if >= 3 buckets, else all)
    if len(minute_buckets) >= 3:
        ss_buckets = minute_buckets[1:]
        xs_min = np.asarray([float(b["minute"]) for b in ss_buckets], dtype=np.float64)
        ys_rss = np.asarray([float(b["rss_mb"]) for b in ss_buckets], dtype=np.float64)
        rss_slope = float(np.polyfit(xs_min, ys_rss, 1)[0])
        ss_growth = float(ys_rss[-1] - ys_rss[0])
    else:
        rss_slope = 0.0
        ss_growth = ram_drift_mb

    tick_arr = np.asarray(pooled_ticks, dtype=np.float64)
    # Explicit positive-growth RSS stability criterion (OS releasing unused pre-run pages is NOT a memory leak)
    rss_stable = bool(ram_peak_growth_mb <= 50.0 and ram_drift_mb <= 50.0 and rss_slope <= 2.0)

    return {
        "schema_version": "4.0.0",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_duration_sec": target_seconds,
        "actual_runtime_sec": round(total_elapsed, 2),
        "meets_10min_requirement": bool(total_elapsed >= 600.0),
        "total_scenarios_executed": total_scenarios,
        "total_planning_steps_executed": total_steps,
        "effective_planning_ticks_per_sec": round(total_steps / max(1e-6, total_elapsed), 2),
        "total_collisions_independent_oracle": total_collisions,
        "total_invalid_plans_accepted": total_invalid_plans,
        "total_unknown_space_violations": total_unknown_violations,
        "unhandled_exceptions": total_exceptions,
        "pooled_tick_p50_ms": round(float(np.percentile(tick_arr, 50)), 3) if tick_arr.size else 0.0,
        "pooled_tick_p95_ms": round(float(np.percentile(tick_arr, 95)), 3) if tick_arr.size else 0.0,
        "pooled_tick_p99_ms": round(float(np.percentile(tick_arr, 99)), 3) if tick_arr.size else 0.0,
        "scenario_p50_median_ms": round(float(np.median(all_p50)), 3) if all_p50 else 0.0,
        "scenario_p95_median_ms": round(float(np.median(all_p95)), 3) if all_p95 else 0.0,
        "scenario_p95_max_ms": round(float(np.max(all_p95)), 3) if all_p95 else 0.0,
        "single_tick_max_ms": round(float(np.max(all_max)), 3) if all_max else 0.0,
        "host_ram_start_mb": round(ram_start_mb, 2),
        "host_ram_end_mb": round(ram_end_mb, 2),
        "host_ram_peak_mb": round(ram_peak_mb, 2),
        "host_ram_drift_mb": round(ram_drift_mb, 2),
        "host_ram_peak_growth_above_start_mb": round(ram_peak_growth_mb, 2),
        "steady_state_rss_growth_mb": round(ss_growth, 2),
        "steady_state_rss_slope_mb_per_min": round(rss_slope, 4),
        "rss_stability_criterion": "peak_growth_above_start <= 50.0 MB and end_growth <= 50.0 MB and steady_state_slope <= 2.0 MB/min",
        "memory_stable": rss_stable,
        "minute_buckets": minute_buckets,
    }


def _plot_benchmark_chart(scaling: dict[str, Any], sustained: dict[str, Any] | None, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=140)
    counts = scaling["obstacle_counts"]
    lat_p50 = [scaling["frenet_lattice"][str(c)]["p50_ms"] for c in counts]
    lat_p95 = [scaling["frenet_lattice"][str(c)]["p95_ms"] for c in counts]
    ref_p95 = [scaling["reference_baseline"][str(c)]["p95_ms"] for c in counts]

    axes[0].plot(counts, lat_p50, marker="o", color="#22d3ee", linewidth=2, label="Frenet Lattice P50")
    axes[0].plot(counts, lat_p95, marker="s", color="#38bdf8", linestyle="--", linewidth=2, label="Frenet Lattice P95")
    axes[0].plot(counts, ref_p95, marker="^", color="#94a3b8", linewidth=2, label="Reference Baseline P95")
    axes[0].axhline(10.0, color="#22c55e", linestyle=":", linewidth=1.2, label="10 ms stretch goal")
    axes[0].axhline(40.0, color="#ef4444", linestyle="--", linewidth=1.2, label="40 ms deadline")
    axes[0].set_xlabel("Dynamic Obstacles in Scene")
    axes[0].set_ylabel("Planning-Only Latency (ms)")
    axes[0].set_title("Planning Latency Scaling vs Obstacle Count")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    if sustained and sustained.get("minute_buckets"):
        mb = sustained["minute_buckets"]
        mins = [b["minute"] for b in mb]
        mp50 = [b.get("pooled_p50_ms", b.get("median_p50_ms", 0.0)) for b in mb]
        mp95 = [b.get("pooled_p95_ms", b.get("median_p95_ms", 0.0)) for b in mb]
        rss = [b["rss_mb"] for b in mb]
        ax2 = axes[1].twinx()
        axes[1].plot(mins, mp50, marker="o", color="#22d3ee", label="Pooled P50 (ms)")
        axes[1].plot(mins, mp95, marker="s", color="#f59e0b", label="Pooled P95 (ms)")
        ax2.plot(mins, rss, marker="^", color="#a78bfa", linestyle="--", label="Host RAM RSS (MB)")
        axes[1].set_xlabel("Elapsed Minute")
        axes[1].set_ylabel("Latency (ms)")
        ax2.set_ylabel("Host RAM RSS (MB)", color="#a78bfa")
        axes[1].set_title(
            f"Sustained {sustained['actual_runtime_sec']:.0f}s (Slope={sustained['steady_state_rss_slope_mb_per_min']:+.2f} MB/min)"
        )
        axes[1].legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
        axes[1].grid(alpha=0.25)
    else:
        axes[1].text(0.5, 0.5, "Sustained workload skipped", ha="center", va="center")

    fig.suptitle("Phase 04 Planning Performance & Sustained Stability Benchmark (Intel i5-10400F + RTX 2060)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 04 performance scaling, CUDA check, and >=10-min sustained workload.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase04_planning.yaml")
    parser.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "reports" / "assets" / "phase04")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--ticks-per-level", type=int, default=80)
    parser.add_argument("--sustained-seconds", type=float, default=605.0)
    parser.add_argument("--skip-sustained", action="store_true")
    args = parser.parse_args()

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    print("[Bench 1/3] Running planning-only complexity scaling benchmark (0..30 obstacles)...")
    scaling = _benchmark_planning_scaling(args.config, ticks_per_level=args.ticks_per_level)
    for k in ("0", "6", "12", "30"):
        s = scaling["frenet_lattice"][k]
        print(f"  Lattice n={k:>2s}: p50={s['p50_ms']:.2f}ms p95={s['p95_ms']:.2f}ms p99={s['p99_ms']:.2f}ms")

    print("[Bench 2/3] Running integrated Phase 03+04 CUDA VRAM & throughput check...")
    cuda_info = _benchmark_integrated_cuda_budget(args.config, device=args.device, n_frames=40)
    print(
        f"  Integrated CUDA: {cuda_info['combined_fps']} FPS | "
        f"peak alloc={cuda_info['peak_cuda_allocated_mib']} MiB, reserved={cuda_info['peak_cuda_reserved_mib']} MiB "
        f"(<= 3.5 GiB: {cuda_info['within_3p5_gib_vram_budget']})"
    )

    sustained: dict[str, Any] | None = None
    if not args.skip_sustained:
        print(f"[Bench 3/3] Running mandatory sustained workload ({args.sustained_seconds:.0f} s)...")
        sustained = _run_sustained_workload(args.config, target_seconds=args.sustained_seconds)
        sust_path = args.assets_dir / "phase04_sustained_10min_results.json"
        sust_path.write_text(json.dumps(sustained, indent=2, allow_nan=False), encoding="utf-8")
        print(
            f"  Sustained done: {sustained['actual_runtime_sec']}s | "
            f"{sustained['total_scenarios_executed']} scenarios / {sustained['total_planning_steps_executed']} ticks | "
            f"coll={sustained['total_collisions_independent_oracle']} invalid={sustained['total_invalid_plans_accepted']} | "
            f"RAM drift={sustained['host_ram_drift_mb']:+.2f} MB"
        )

    bench_payload = {
        "schema_version": "4.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "planning_scaling": scaling,
        "integrated_cuda_budget": cuda_info,
        "sustained_summary": {
            "actual_runtime_sec": sustained["actual_runtime_sec"],
            "total_scenarios_executed": sustained["total_scenarios_executed"],
            "total_planning_steps_executed": sustained["total_planning_steps_executed"],
            "total_collisions_independent_oracle": sustained["total_collisions_independent_oracle"],
            "total_invalid_plans_accepted": sustained["total_invalid_plans_accepted"],
            "host_ram_drift_mb": sustained["host_ram_drift_mb"],
            "meets_10min_requirement": sustained["meets_10min_requirement"],
        }
        if sustained
        else None,
    }
    out_json = args.assets_dir / "phase04_benchmark_results.json"
    out_json.write_text(json.dumps(bench_payload, indent=2, allow_nan=False), encoding="utf-8")
    _plot_benchmark_chart(scaling, sustained, args.assets_dir / "phase04_benchmark_chart.png")
    print(f"[Bench] Saved {out_json} and chart.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
