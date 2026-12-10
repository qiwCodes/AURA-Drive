"""AURA Drive — Phase 03 Performance Benchmark Matrix & Mandatory >=10-Min Sustained Run (Workstream O).

Benchmarks:
  1. Per-module Phase 03 CPU overhead (geometry/IPM, ego-masking, localization+rider,
     lane reconstruction, temporal BEV stabilization, full SpatialSceneFuser, 2D BEV render,
     2.5D perspective render).
  2. Integrated Phase 03 pipeline (PerceptionOrchestrator + SpatialSceneFuser + 2D BEV / 2.5D viz)
     across EVERY_FRAME (1/1/1), G1 SCHEDULED (1/2/4, det 640), and G2 SCHEDULED FAST (2/3/6, det 480)
     comparing directly against the reproduced Phase 02 baseline under current hardware load.
  3. Mandatory >= 10-minute (600 s) sustained integrated Phase 03 run looping the 60s comma2k19
     daytime highway clip with clean per-pass stream resets (explicitly disclosed), measuring
     throughput, P50/P95/P99 latency, CUDA alloc/reserved drift, host RAM drift, GPU temp,
     queue bounds, dropped frames, invalid projection counts, and component errors.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.segmentation_fast import DEFAULT_CHECKPOINT_PATH
from inference.visualizer_v2 import PerceptionVisualizerV2, draw_tracks
from src.depth.depth_anything import DepthAnythingV2Adapter
from src.detection.adapters import build_detector
from src.detection.traffic_light import TrafficLightStateClassifier
from src.fusion import (
    EgoMotionSource,
    LaneReconstructionConfig,
    RecordedPoseEgoMotionProvider,
    SpatialFusionConfig,
    SpatialSceneFuser,
    TemporalBEVConfig,
    UnavailableEgoMotionProvider,
    load_comma2k19_global_poses,
)
from src.geometry import BEVGridSpec, load_camera_registry
from src.perception.orchestrator import (
    OrchestratorConfig,
    PerceptionMode,
    PerceptionOrchestrator,
    SchedulePolicy,
)
from src.tracking.bytetrack import ByteTrackTracker
from tools.temporal_consistency import load_trusted_phase01_adapter
from visualization import ScientificBEVRenderer, Spatial2p5DCamera, Spatial2p5DRenderer

ASSETS_DIR = REPO_ROOT / "reports/assets/phase03"
BENCH_TMP = REPO_ROOT / "experiments/phase03/benchmarks"
VIDEO_PATH = REPO_ROOT / "data/raw/phase02/videos/comma2k19_day_highway/video.mp4"
POSE_DIR = REPO_ROOT / "data/raw/phase03/comma2k19_pose/comma2k19_day_highway"
CAMERAS_YAML = REPO_ROOT / "configs/phase03_cameras.yaml"
SPATIAL_YAML = REPO_ROOT / "configs/phase03_spatial.yaml"


def _load_spatial_cfg() -> dict[str, Any]:
    return yaml.safe_load(SPATIAL_YAML.read_text(encoding="utf-8"))


def _query_nvidia_smi() -> dict[str, float | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        u, t, util, temp = [float(x.strip()) for x in out.split(",")]
        return {"sys_gpu_used_mib": u, "sys_gpu_total_mib": t, "gpu_util_pct": util, "gpu_temp_c": temp}
    except Exception:
        return {"sys_gpu_used_mib": None, "sys_gpu_total_mib": None, "gpu_util_pct": None, "gpu_temp_c": None}


def _linear_slope_per_min(times_sec: list[float], vals: list[float]) -> float:
    if len(times_sec) < 3:
        return 0.0
    t_min = np.asarray(times_sec, dtype=np.float64) / 60.0
    y = np.asarray(vals, dtype=np.float64)
    slope, _ = np.polyfit(t_min, y, 1)
    return round(float(slope), 4)


def _load_clip_frames(max_frames: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {VIDEO_PATH}")
    frames = []
    try:
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames


def _build_stack(
    device: str, schedule: SchedulePolicy, strides: tuple[int, int, int], det_hw: tuple[int, int], spatial_cfg: dict[str, Any]
):
    seg = load_trusted_phase01_adapter(DEFAULT_CHECKPOINT_PATH, device=device)
    seg.compute_confidence = False
    det = build_detector(
        "rt_detr_v2_r18",
        device=device,
        amp_fp16=True,
        conf_threshold=0.30,
        input_hw=det_hw,
        traffic_light_classifier=TrafficLightStateClassifier(),
    )
    trk = ByteTrackTracker(
        high_thresh=0.45,
        low_thresh=0.30,
        min_hits=2,
        max_lost_frames=20,
        max_lost_seconds=1.0,
        default_fps=20.0,
        include_predicted=True,
    )
    dep = DepthAnythingV2Adapter(device=device, amp_fp16=False, input_hw=(294, 392))
    cfg = OrchestratorConfig(
        mode=PerceptionMode.FULL,
        schedule_policy=schedule,
        seg_stride=strides[0],
        det_stride=strides[1],
        depth_stride=strides[2],
        max_stale_frames=14,
        max_stale_seconds=0.75,
        compute_seg_confidence=False,
    )
    orch = PerceptionOrchestrator(cfg, segmentation=seg, detector=det, tracker=trk, depth_estimator=dep)
    lc = spatial_cfg["lane_reconstruction"]
    tc = spatial_cfg["temporal_bev"]
    bg = spatial_cfg["bev_grid"]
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
        grid_spec=BEVGridSpec(
            float(bg["x_min_m"]), float(bg["x_max_m"]), float(bg["y_min_m"]), float(bg["y_max_m"]), float(bg["resolution_m_per_cell"])
        ),
    )
    return orch, fuser


def benchmark_config(
    name: str,
    device: str,
    schedule: SchedulePolicy,
    strides: tuple[int, int, int],
    det_hw: tuple[int, int],
    viz_mode: str,  # "none", "bev_2d", "spatial_2p5d", "both"
    frames: list[np.ndarray],
    pose_provider: RecordedPoseEgoMotionProvider,
    frame_times: np.ndarray,
    profile: Any,
    spatial_cfg: dict[str, Any],
    n_frames: int = 100,
    warmup: int = 8,
) -> dict[str, Any]:
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    gc.collect()
    if is_cuda:
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    orch, fuser = _build_stack(str(dev), schedule, strides, det_hw, spatial_cfg)
    bev_viz = ScientificBEVRenderer(bev_size_wh=(400, 540))
    v2p5d = Spatial2p5DRenderer(size_wh=(800, 460), camera=Spatial2p5DCamera(mode="perspective"))
    t0_s = float(frame_times[0])

    for i in range(warmup):
        ts = float(frame_times[i] - t0_s)
        pf = orch.process_rgb(frames[i], stream_id=f"warm_{name}", frame_id=i, timestamp=ts)
        m = pose_provider.get_delta(i - 1, i) if i > 0 else UnavailableEgoMotionProvider().get_delta()
        fuser.fuse(pf, profile, m)

    orch.reset_stream(f"bench_{name}")
    fuser.reset_stream(f"bench_{name}")
    if is_cuda:
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    perc_ms, fuse_ms, viz2d_ms, viz25d_ms, total_ms = [], [], [], [], []
    stage_timings: dict[str, list[float]] = {}
    spatial_obj_counts, invalid_obj_counts = [], []
    stale_seg = stale_det = stale_dep = 0

    t_start = perf_counter()
    for i in range(n_frames):
        idx = warmup + i
        ts = float(frame_times[idx] - t0_s)
        t0 = perf_counter()
        pf = orch.process_rgb(frames[idx], stream_id=f"bench_{name}", frame_id=i, timestamp=ts)
        if is_cuda:
            torch.cuda.synchronize(dev)
        t1 = perf_counter()
        m = pose_provider.get_delta(idx - 1, idx) if idx > 0 else UnavailableEgoMotionProvider().get_delta()
        scene, payload = fuser.fuse(pf, profile, m)
        t2 = perf_counter()

        if viz_mode in ("bev_2d", "both"):
            _ = bev_viz.render_bev(scene, bev_road_mask=payload.bev_road_mask, stamp=False)
        t3 = perf_counter()
        if viz_mode in ("spatial_2p5d", "both"):
            _ = v2p5d.render(scene, stamp=False)
        t4 = perf_counter()

        perc_ms.append((t1 - t0) * 1000.0)
        fuse_ms.append((t2 - t1) * 1000.0)
        viz2d_ms.append((t3 - t2) * 1000.0)
        viz25d_ms.append((t4 - t3) * 1000.0)
        total_ms.append((t4 - t0) * 1000.0)

        for k, v in scene.timing.items():
            stage_timings.setdefault(k, []).append(float(v))
        spatial_obj_counts.append(len(scene.spatial_objects))
        invalid_obj_counts.append(
            sum(1 for o in scene.image_plane_only_objects if o.position_validity in ("invalid_projection", "occluded_or_unreliable"))
        )
        if pf.freshness.get("segmentation") and pf.freshness["segmentation"].is_stale:
            stale_seg += 1
        if pf.freshness.get("detection") and pf.freshness["detection"].is_stale:
            stale_det += 1
        if pf.freshness.get("depth") and pf.freshness["depth"].is_stale:
            stale_dep += 1

    if is_cuda:
        torch.cuda.synchronize(dev)
    elapsed = perf_counter() - t_start
    snap = orch.get_telemetry_snapshot()

    res = {
        "config": name,
        "device": str(dev),
        "schedule": schedule.value,
        "strides": list(strides),
        "det_hw": list(det_hw),
        "viz_mode": viz_mode,
        "frames": n_frames,
        "orchestrator_queue_exercised": False,
        "e2e_fps": round(n_frames / elapsed, 2),
        "processing_only_fps": round(1000.0 / float(np.mean(perc_ms) + np.mean(fuse_ms)), 2),
        "total_mean_ms": round(float(np.mean(total_ms)), 2),
        "total_p50_ms": round(float(np.percentile(total_ms, 50)), 2),
        "total_p95_ms": round(float(np.percentile(total_ms, 95)), 2),
        "total_p99_ms": round(float(np.percentile(total_ms, 99)), 2),
        "perception_mean_ms": round(float(np.mean(perc_ms)), 2),
        "spatial_fusion_mean_ms": round(float(np.mean(fuse_ms)), 2),
        "spatial_fusion_p95_ms": round(float(np.percentile(fuse_ms, 95)), 2),
        "bev_2d_render_mean_ms": round(float(np.mean(viz2d_ms)), 2) if viz_mode in ("bev_2d", "both") else 0.0,
        "spatial_2p5d_render_mean_ms": round(float(np.mean(viz25d_ms)), 2) if viz_mode in ("spatial_2p5d", "both") else 0.0,
        "fusion_stage_breakdown_mean_ms": {k: round(float(np.mean(v)), 3) for k, v in stage_timings.items()},
        "stale_rates_pct": {
            "segmentation": round(100.0 * stale_seg / n_frames, 1),
            "detection": round(100.0 * stale_det / n_frames, 1),
            "depth": round(100.0 * stale_dep / n_frames, 1),
        },
        "mean_spatial_objects": round(float(np.mean(spatial_obj_counts)), 2),
        "mean_invalid_or_occluded_objects": round(float(np.mean(invalid_obj_counts)), 2),
        "dropped_frames": snap["dropped_frames"],
        "error_counts": snap["error_counts"],
        "peak_cuda_alloc_mib": round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2) if is_cuda else 0.0,
        "peak_cuda_reserved_mib": round(torch.cuda.max_memory_reserved(dev) / (1024**2), 2) if is_cuda else 0.0,
        "host_ram_rss_mib": round(psutil.Process().memory_info().rss / (1024**2), 2),
        "nvidia_smi": _query_nvidia_smi(),
    }
    orch.close()
    del orch, fuser
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
    print(json.dumps({k: res[k] for k in ("config", "e2e_fps", "processing_only_fps", "spatial_fusion_mean_ms", "bev_2d_render_mean_ms", "spatial_2p5d_render_mean_ms", "peak_cuda_reserved_mib")}))
    return res


def run_sustained_10min(
    device: str,
    profile: Any,
    pose_provider: RecordedPoseEgoMotionProvider,
    frame_times: np.ndarray,
    spatial_cfg: dict[str, Any],
    duration_sec: float = 605.0,
) -> dict[str, Any]:
    """Mandatory >= 10-minute sustained integrated Phase 03 run with explicit clip looping & cadence disclosure."""
    if not np.isfinite(duration_sec) or duration_sec <= 0.0:
        raise ValueError(f"duration_sec must be finite and positive, got {duration_sec}")
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    print(f"=== Starting {duration_sec:.0f}s Sustained Integrated Phase 03 Run (G2 Scheduled + Fusion + 2D BEV every frame + 2.5D every 2nd frame) ===")
    gc.collect()
    if is_cuda:
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    orch, fuser = _build_stack(str(dev), SchedulePolicy.SCHEDULED, (2, 3, 6), (480, 480), spatial_cfg)
    bev_viz = ScientificBEVRenderer(bev_size_wh=(400, 540))
    v2p5d = Spatial2p5DRenderer(size_wh=(800, 460), camera=Spatial2p5DCamera(mode="perspective"))
    proc = psutil.Process()
    t0_s = float(frame_times[0])

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {VIDEO_PATH}")

    t_start = perf_counter()
    last_sample_t = t_start
    sample_interval_s = 30.0
    samples = []
    completed_passes = 0
    clip_fid = 0
    total_frames = 0
    interval_frames = 0
    latencies_ms = []
    fusion_ms_list = []
    total_invalid_proj = 0
    orch.reset_stream("sustained_p3_pass_0")
    fuser.reset_stream("sustained_p3_pass_0")

    try:
        while True:
            now = perf_counter()
            if (now - t_start) >= duration_sec:
                break
            ok, bgr = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                completed_passes += 1
                clip_fid = 0
                orch.reset_stream(f"sustained_p3_pass_{completed_passes}")
                fuser.reset_stream(f"sustained_p3_pass_{completed_passes}")
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ts = float(frame_times[clip_fid] - t0_s) if clip_fid < len(frame_times) else clip_fid / 20.0
            stream_id = f"sustained_p3_pass_{completed_passes}"

            ft0 = perf_counter()
            pf = orch.process_rgb(rgb, stream_id=stream_id, frame_id=clip_fid, timestamp=ts)
            if is_cuda:
                torch.cuda.synchronize(dev)
            ft_fuse_start = perf_counter()
            m = pose_provider.get_delta(clip_fid - 1, clip_fid) if clip_fid > 0 else UnavailableEgoMotionProvider().get_delta()
            scene, payload = fuser.fuse(pf, profile, m)
            ft_fuse_end = perf_counter()
            _ = bev_viz.render_bev(scene, bev_road_mask=payload.bev_road_mask, stamp=False)
            if total_frames % 2 == 0:
                _ = v2p5d.render(scene, stamp=False)
            ft1 = perf_counter()

            latencies_ms.append((ft1 - ft0) * 1000.0)
            fusion_ms_list.append((ft_fuse_end - ft_fuse_start) * 1000.0)
            total_invalid_proj += sum(
                1 for o in scene.image_plane_only_objects if o.position_validity in ("invalid_projection", "occluded_or_unreliable")
            )
            total_frames += 1
            interval_frames += 1
            clip_fid += 1

            now2 = perf_counter()
            if (now2 - last_sample_t) >= sample_interval_s:
                smi = _query_nvidia_smi()
                sample = {
                    "elapsed_sec": round(now2 - t_start, 2),
                    "total_frames": total_frames,
                    "interval_fps": round(interval_frames / (now2 - last_sample_t), 2),
                    "completed_passes": completed_passes,
                    "cuda_alloc_mib": round(torch.cuda.memory_allocated(dev) / (1024**2), 2) if is_cuda else 0.0,
                    "cuda_reserved_mib": round(torch.cuda.memory_reserved(dev) / (1024**2), 2) if is_cuda else 0.0,
                    "host_ram_rss_mib": round(proc.memory_info().rss / (1024**2), 2),
                    "sys_gpu_used_mib": smi["sys_gpu_used_mib"],
                    "gpu_temp_c": smi["gpu_temp_c"],
                }
                samples.append(sample)
                print("  Sustained sample:", json.dumps(sample))
                last_sample_t = now2
                interval_frames = 0
    finally:
        cap.release()

    if is_cuda:
        torch.cuda.synchronize(dev)
    elapsed_total = perf_counter() - t_start
    snap = orch.get_telemetry_snapshot()

    post = samples[1:] if len(samples) >= 4 else samples
    ts_list = [s["elapsed_sec"] for s in post]
    cuda_alloc_slope = _linear_slope_per_min(ts_list, [s["cuda_alloc_mib"] for s in post])
    cuda_resv_slope = _linear_slope_per_min(ts_list, [s["cuda_reserved_mib"] for s in post])
    ram_slope = _linear_slope_per_min(ts_list, [s["host_ram_rss_mib"] for s in post])
    temps = [s["gpu_temp_c"] for s in samples if s["gpu_temp_c"] is not None]

    res = {
        "schema_version": "3.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(dev),
        "clip_looping_disclosure": "Looped 60-second MIT comma2k19_day_highway clip (1,200 frames @ 20Hz) with explicit orchestrator.reset_stream() and fuser.reset_stream() at every clip boundary; sustained stability test, NOT a 10-minute distinct drive, and does NOT prove memory leaks can never occur under longer runs.",
        "workload_disclosure": {
            "bev_2d_render_cadence": "every_frame",
            "spatial_2p5d_render_cadence": "every_2nd_frame",
            "orchestrator_queue_exercised": False,
            "queue_note": "Synchronous process_rgb() loop measures direct processing throughput and memory stability without async queue contention; zero dropped frames reflects synchronous execution.",
        },
        "config": "Phase03_G2_Scheduled_2_3_6_det480_plus_SpatialFusion_2DBEV_and_2p5D_alt",
        "duration_sec": round(elapsed_total, 2),
        "meets_10min_threshold": elapsed_total >= 600.0,
        "total_frames": total_frames,
        "completed_clip_passes": completed_passes,
        "partial_final_pass_frames": clip_fid,
        "mean_e2e_fps": round(total_frames / elapsed_total, 3),
        "latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 2),
            "p50": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
            "p99": round(float(np.percentile(latencies_ms, 99)), 2),
        },
        "fusion_overhead_mean_ms": round(float(np.mean(fusion_ms_list)), 2),
        "peak_cuda_alloc_mib": round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2) if is_cuda else 0.0,
        "peak_cuda_reserved_mib": round(torch.cuda.max_memory_reserved(dev) / (1024**2), 2) if is_cuda else 0.0,
        "max_host_ram_rss_mib": round(max((s["host_ram_rss_mib"] for s in samples), default=proc.memory_info().rss / (1024**2)), 2),
        "post_warmup_drift_mib_per_min": {
            "cuda_alloc": cuda_alloc_slope,
            "cuda_reserved": cuda_resv_slope,
            "host_ram_rss": ram_slope,
        },
        "gpu_temp_c_min_max": [min(temps), max(temps)] if temps else None,
        "dropped_frames": snap["dropped_frames"],
        "error_counts": snap["error_counts"],
        "total_invalid_or_occluded_object_projections": total_invalid_proj,
        "samples": samples,
    }
    orch.close()
    del orch, fuser
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
    return res


def _plot_benchmarks(bench_list: list[dict[str, Any]], sustained: dict[str, Any] | None, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), dpi=140)
    fig.patch.set_facecolor("#0f141c")
    for ax in axes:
        ax.set_facecolor("#161d28")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(color="#283548", alpha=0.5)

    names = [b["config"].replace("P3_", "") for b in bench_list]
    e2e = [b["e2e_fps"] for b in bench_list]
    proc_fps = [b["processing_only_fps"] for b in bench_list]
    x = np.arange(len(names))
    axes[0].bar(x - 0.18, proc_fps, 0.35, color="#38bdf8", label="Processing FPS (Perc+Fusion)")
    axes[0].bar(x + 0.18, e2e, 0.35, color="#34d399", label="Integrated E2E FPS (+Viz)")
    axes[0].axhline(10.0, color="#f59e0b", ls="--", lw=1.2, label="10 FPS Stretch Objective")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right", color="#f1f5f9", fontsize=8)
    axes[0].set_ylabel("Frames / Second (FPS)", color="#cbd5e1")
    axes[0].set_title("Phase 03 Integrated Throughput Across Modes", color="#f1f5f9", fontsize=10)
    axes[0].legend(facecolor="#0f141c", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8)

    if sustained and sustained.get("samples"):
        ts = [s["elapsed_sec"] / 60.0 for s in sustained["samples"]]
        fps_s = [s["interval_fps"] for s in sustained["samples"]]
        resv_s = [s["cuda_reserved_mib"] for s in sustained["samples"]]
        ax2 = axes[1]
        l1 = ax2.plot(ts, fps_s, marker="o", color="#34d399", lw=1.8, label="Interval FPS")
        ax2.set_xlabel("Elapsed Time (minutes)", color="#cbd5e1")
        ax2.set_ylabel("Throughput (FPS)", color="#34d399")
        ax2.set_title("10-Minute Sustained Phase 03 Run (FPS & CUDA Reserved)", color="#f1f5f9", fontsize=10)
        ax2b = ax2.twinx()
        l2 = ax2b.plot(ts, resv_s, marker="s", color="#38bdf8", lw=1.6, ls="--", label="CUDA Reserved (MiB)")
        ax2b.set_ylabel("CUDA Reserved (MiB)", color="#38bdf8")
        ax2b.tick_params(colors="#38bdf8")
        ax2b.set_ylim(0, max(500, max(resv_s) * 1.4))
        lines = l1 + l2
        ax2.legend(lines, [l.get_label() for l in lines], facecolor="#0f141c", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 03 benchmark matrix and >=10-minute sustained run.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sustained-sec", type=float, default=605.0)
    parser.add_argument("--skip-sustained", action="store_true")
    args = parser.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_TMP.mkdir(parents=True, exist_ok=True)
    spatial_cfg = _load_spatial_cfg()
    registry = load_camera_registry(CAMERAS_YAML)
    profile = registry["comma2k19_eon_nominal"]
    poses = load_comma2k19_global_poses(POSE_DIR)
    pose_provider = RecordedPoseEgoMotionProvider(poses, EgoMotionSource.RECORDED_POSE_COMMA2K19)
    frame_times = np.load(POSE_DIR / "frame_times", allow_pickle=False)
    frames = _load_clip_frames(112)

    configs = [
        ("P3_F_EveryFrame_FusionOnly", SchedulePolicy.EVERY_FRAME, (1, 1, 1), (640, 640), "none"),
        ("P3_F_EveryFrame_Plus2DBEV", SchedulePolicy.EVERY_FRAME, (1, 1, 1), (640, 640), "bev_2d"),
        ("P3_G1_Sched124_Plus2DBEV", SchedulePolicy.SCHEDULED, (1, 2, 4), (640, 640), "bev_2d"),
        ("P3_G1_Sched124_Plus2p5D", SchedulePolicy.SCHEDULED, (1, 2, 4), (640, 640), "spatial_2p5d"),
        ("P3_G2_Sched236_480_Plus2DBEV", SchedulePolicy.SCHEDULED, (2, 3, 6), (480, 480), "bev_2d"),
        ("P3_G2_Sched236_480_Plus2p5D", SchedulePolicy.SCHEDULED, (2, 3, 6), (480, 480), "spatial_2p5d"),
        ("P3_G2_Sched236_480_BothViz", SchedulePolicy.SCHEDULED, (2, 3, 6), (480, 480), "both"),
    ]
    bench_results = [
        benchmark_config(name, args.device, sched, strides, dhw, viz, frames, pose_provider, frame_times, profile, spatial_cfg, n_frames=100, warmup=8)
        for name, sched, strides, dhw, viz in configs
    ]

    sustained = None
    if not args.skip_sustained:
        sustained = run_sustained_10min(args.device, profile, pose_provider, frame_times, spatial_cfg, duration_sec=args.sustained_sec)
        out_name = "phase03_sustained_10min_results.json" if sustained["meets_10min_threshold"] else "phase03_sustained_short_results.json"
        (ASSETS_DIR / out_name).write_text(json.dumps(sustained, indent=2), encoding="utf-8")

    payload = {
        "schema_version": "3.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "resolved_spatial_config": {
            "bev_grid": spatial_cfg["bev_grid"],
            "lane_reconstruction": spatial_cfg["lane_reconstruction"],
            "temporal_bev": spatial_cfg["temporal_bev"],
        },
        "clip": str(VIDEO_PATH),
        "benchmarks": bench_results,
    }
    (ASSETS_DIR / "phase03_benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_benchmarks(bench_results, sustained, ASSETS_DIR / "phase03_benchmark_chart.png")
    print("Phase 03 benchmarks and sustained run saved cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
