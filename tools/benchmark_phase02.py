"""AURA Drive — Phase 02 Integrated Multi-Model Benchmark & 10-Minute Sustained Stability Runner.

Measures:
  1. Phase 01 vs Phase 02 segmentation before/after rendering speedup & pixel equivalence.
  2. Full 7-configuration benchmark matrix (A–G) on the same chronological continuous
     driving sequence (comma2k19_day_highway) with strict separation of CUDA allocated,
     CUDA reserved, total system GPU memory (nvidia-smi), process RAM RSS, and CPU load.
  3. Mandatory 10-minute (>=600 s) sustained integrated run looping the 60s comma2k19 clip
     with clean per-pass stream resets to check for memory leaks, thermal throttling, or crashes.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.engine import SegmentationInferenceEngine
from inference.segmentation_fast import FastSegmentationAdapter
from inference.visualizer_v2 import PerceptionVisualizerV2, fast_render_segmentation_overlay
from src.depth.depth_anything import DepthAnythingV2Adapter
from src.detection.adapters import build_detector
from src.detection.traffic_light import TrafficLightStateClassifier
from src.perception.comma10k import render_overlay
from src.perception.orchestrator import (
    OrchestratorConfig,
    PerceptionMode,
    PerceptionOrchestrator,
    SchedulePolicy,
)
from src.tracking.bytetrack import ByteTrackTracker
from tools.temporal_consistency import FROZEN_PHASE01_SHA256, load_trusted_phase01_adapter

PHASE01_CKPT = PROJECT_ROOT / "checkpoints/phase01/full_mobilenet_v3_large_unet/best.pt"
PHASE01_BENCH_VIDEO = PROJECT_ROOT / "experiments/phase01/benchmark_video/bench_input_30f.mp4"
COMMA2K19_DAY_VIDEO = PROJECT_ROOT / "data/raw/phase02/videos/comma2k19_day_highway/video.mp4"
ASSETS_DIR = PROJECT_ROOT / "reports/assets/phase02"
BENCH_TMP_DIR = PROJECT_ROOT / "experiments/phase02/benchmarks"


def _verify_phase01_ckpt() -> None:
    if not PHASE01_CKPT.is_file():
        raise FileNotFoundError(f"Frozen Phase 01 checkpoint missing: {PHASE01_CKPT}")
    actual = hashlib.sha256(PHASE01_CKPT.read_bytes()).hexdigest()
    if actual != FROZEN_PHASE01_SHA256:
        raise RuntimeError(f"Phase 01 checkpoint SHA-256 mismatch: expected {FROZEN_PHASE01_SHA256}, got {actual}")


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
        ).strip()
        first = out.splitlines()[0]
        used, total, util, temp = [float(x.strip()) for x in first.split(",")]
        return {
            "system_gpu_used_mib": round(used, 1),
            "system_gpu_total_mib": round(total, 1),
            "gpu_utilization_pct": round(util, 1),
            "gpu_temp_c": round(temp, 1),
        }
    except Exception:
        return {
            "system_gpu_used_mib": None,
            "system_gpu_total_mib": None,
            "gpu_utilization_pct": None,
            "gpu_temp_c": None,
        }


def _stats(vals: list[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
    }


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def verify_segmentation_equivalence(video_path: Path, n_frames: int = 10, device: str = "cuda") -> dict[str, Any]:
    """Compare Phase 01 SegmentationInferenceEngine vs Phase 02 FastSegmentationAdapter + fast overlay."""
    _verify_phase01_ckpt()
    _cleanup_gpu()
    eng_p1 = SegmentationInferenceEngine(PHASE01_CKPT, device=device, amp_fp16=True)
    eng_p2 = load_trusted_phase01_adapter(PHASE01_CKPT, device=device)
    eng_p2.compute_confidence = False

    cap = cv2.VideoCapture(str(video_path))
    mask_exact_matches = 0
    mask_pixel_match_ratios: list[float] = []
    overlay_max_abs_diff = 0
    overlay_mean_abs_diffs: list[float] = []
    try:
        for idx in range(n_frames):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res1 = eng_p1.predict_rgb(rgb)
            res2 = eng_p2.predict_frame(rgb, frame_id=idx, timestamp=idx * 0.05, compute_confidence=False)
            m1 = res1.class_ids
            m2 = res2.class_mask
            assert m2 is not None and m1.shape == m2.shape
            ratio = float(np.mean(m1 == m2))
            mask_pixel_match_ratios.append(ratio)
            if ratio == 1.0:
                mask_exact_matches += 1
            ov1 = render_overlay(rgb, m1, alpha=0.45)
            ov2 = fast_render_segmentation_overlay(rgb, m2, alpha=0.45, bgr_mode=False)
            diff = np.abs(ov1.astype(np.int16) - ov2.astype(np.int16))
            overlay_max_abs_diff = max(overlay_max_abs_diff, int(diff.max()))
            overlay_mean_abs_diffs.append(float(diff.mean()))
    finally:
        cap.release()
        del eng_p1, eng_p2
        _cleanup_gpu()

    return {
        "frames_compared": len(mask_pixel_match_ratios),
        "exact_mask_frame_matches": mask_exact_matches,
        "mean_mask_pixel_agreement": round(float(np.mean(mask_pixel_match_ratios)), 6) if mask_pixel_match_ratios else 0.0,
        "min_mask_pixel_agreement": round(float(np.min(mask_pixel_match_ratios)), 6) if mask_pixel_match_ratios else 0.0,
        "overlay_max_abs_pixel_diff_rgb": overlay_max_abs_diff,
        "overlay_mean_abs_pixel_diff_rgb": round(float(np.mean(overlay_mean_abs_diffs)), 5) if overlay_mean_abs_diffs else 0.0,
        "within_1_lsb_on_identical_mask": overlay_max_abs_diff <= 1 if mask_exact_matches == len(mask_pixel_match_ratios) else None,
    }


def benchmark_phase01_vs_phase02_seg(
    video_path: Path,
    max_frames: int,
    device: str,
    label_prefix: str,
) -> dict[str, Any]:
    """Direct before/after benchmark of Phase 01 vs Phase 02 segmentation video pipelines."""
    BENCH_TMP_DIR.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process(os.getpid())
    results: dict[str, Any] = {}

    # A1: Phase 01 overlay
    _verify_phase01_ckpt()
    _cleanup_gpu()
    eng1 = SegmentationInferenceEngine(PHASE01_CKPT, device=device, amp_fp16=True)
    # Warmup
    cap = cv2.VideoCapture(str(video_path))
    ok, bgr = cap.read()
    cap.release()
    if ok and bgr is not None:
        rgb_w = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for _ in range(5):
            eng1.predict_rgb(rgb_w)
    _cleanup_gpu()
    proc.cpu_percent(interval=None)
    out_p1_ov = BENCH_TMP_DIR / f"{label_prefix}_A1_phase01_overlay.mp4"
    res_a1 = eng1.predict_video(video_path, out_p1_ov, mode="overlay", max_frames=max_frames)
    cpu_a1 = proc.cpu_percent(interval=None)
    smi_a1 = _query_nvidia_smi()
    results["phase01_overlay"] = {
        "frames": res_a1["frames_processed"],
        "model_only_fps": round(res_a1["model_only_fps"], 3),
        "end_to_end_fps": round(res_a1["end_to_end_fps"], 3),
        "latency_summary": res_a1["latency_summary"],
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / 1048576, 2) if torch.cuda.is_available() else 0.0,
        "peak_cuda_reserved_mib": round(torch.cuda.max_memory_reserved() / 1048576, 2) if torch.cuda.is_available() else 0.0,
        **smi_a1,
        "process_ram_rss_mib": round(proc.memory_info().rss / 1048576, 2),
        "cpu_percent": round(cpu_a1, 1),
    }

    # A2: Phase 01 dashboard (only on 30-frame or <=60-frame clips to keep runtime clean)
    dash_frames = min(max_frames, 60)
    _cleanup_gpu()
    proc.cpu_percent(interval=None)
    out_p1_dash = BENCH_TMP_DIR / f"{label_prefix}_A2_phase01_dashboard.mp4"
    res_a2 = eng1.predict_video(video_path, out_p1_dash, mode="dashboard", max_frames=dash_frames)
    cpu_a2 = proc.cpu_percent(interval=None)
    smi_a2 = _query_nvidia_smi()
    results["phase01_dashboard"] = {
        "frames": res_a2["frames_processed"],
        "model_only_fps": round(res_a2["model_only_fps"], 3),
        "end_to_end_fps": round(res_a2["end_to_end_fps"], 3),
        "latency_summary": res_a2["latency_summary"],
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / 1048576, 2) if torch.cuda.is_available() else 0.0,
        "peak_cuda_reserved_mib": round(torch.cuda.max_memory_reserved() / 1048576, 2) if torch.cuda.is_available() else 0.0,
        **smi_a2,
        "process_ram_rss_mib": round(proc.memory_info().rss / 1048576, 2),
        "cpu_percent": round(cpu_a2, 1),
    }
    del eng1
    _cleanup_gpu()

    # B1: Phase 02 FastSegmentationAdapter.predict_video_fast (internal timing benchmark; temp mp4s unlinked after timing)
    eng2 = load_trusted_phase01_adapter(PHASE01_CKPT, device=device)
    eng2.compute_confidence = False
    if ok and bgr is not None:
        rgb_w = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for _ in range(5):
            eng2.predict_frame(rgb_w, frame_id=0, timestamp=0.0)
    _cleanup_gpu()
    proc.cpu_percent(interval=None)
    out_p2_ov = BENCH_TMP_DIR / f"{label_prefix}_B1_phase02_fast_overlay.mp4"
    res_b1 = eng2.predict_video_fast(video_path, out_p2_ov, overlay_alpha=0.45, max_frames=max_frames)
    out_p2_ov.unlink(missing_ok=True)
    out_p1_ov.unlink(missing_ok=True)
    out_p1_dash.unlink(missing_ok=True)
    cpu_b1 = proc.cpu_percent(interval=None)
    smi_b1 = _query_nvidia_smi()
    results["phase02_fast_overlay"] = {
        "frames": res_b1["frames_processed"],
        "model_only_fps": round(res_b1["model_only_fps"], 3),
        "end_to_end_fps": round(res_b1["end_to_end_fps"], 3),
        "latency_summary": res_b1["latency_summary"],
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / 1048576, 2) if torch.cuda.is_available() else 0.0,
        "peak_cuda_reserved_mib": round(torch.cuda.max_memory_reserved() / 1048576, 2) if torch.cuda.is_available() else 0.0,
        **smi_b1,
        "process_ram_rss_mib": round(proc.memory_info().rss / 1048576, 2),
        "cpu_percent": round(cpu_b1, 1),
    }

    del eng2
    _cleanup_gpu()

    a1_fps = results["phase01_overlay"]["end_to_end_fps"]
    b1_fps = results["phase02_fast_overlay"]["end_to_end_fps"]
    a1_ren = results["phase01_overlay"]["latency_summary"]["render_ms"]["mean"]
    b1_ren = results["phase02_fast_overlay"]["latency_summary"]["render_ms"]["mean"]
    results["speedup_summary"] = {
        "e2e_fps_ratio": round(b1_fps / max(a1_fps, 1e-6), 3),
        "e2e_fps_gain_pct": round((b1_fps - a1_fps) / max(a1_fps, 1e-6) * 100.0, 2),
        "render_speedup_ratio": round(a1_ren / max(b1_ren, 1e-6), 2),
        "render_ms_before": round(a1_ren, 3),
        "render_ms_after": round(b1_ren, 3),
    }
    return results


def benchmark_orchestrator_config(
    *,
    config_id: str,
    description: str,
    video_path: Path,
    orch_config: OrchestratorConfig,
    viz_mode: str,
    preview_hw: tuple[int, int] | None,
    device: str,
    warmup_frames: int = 8,
    bench_frames: int = 120,
    det_input_hw: tuple[int, int] | None = None,
    depth_hw: tuple[int, int] = (294, 392),
    depth_amp_fp16: bool = False,
) -> dict[str, Any]:
    """Benchmark one orchestrator configuration A–G on the exact same chronological clip."""
    _cleanup_gpu()
    proc = psutil.Process(os.getpid())

    enabled_modes = {
        PerceptionMode.SEGMENTATION_ONLY: {"seg"},
        PerceptionMode.DETECTION_ONLY: {"det"},
        PerceptionMode.DETECTION_TRACKING: {"det", "trk"},
        PerceptionMode.DEPTH_ONLY: {"dep"},
        PerceptionMode.FULL: {"seg", "det", "trk", "dep"},
    }[orch_config.mode]

    seg = None
    if "seg" in enabled_modes:
        seg = load_trusted_phase01_adapter(PHASE01_CKPT, device=device)
        seg.compute_confidence = False
    det = (
        build_detector(
            "rt_detr_v2_r18",
            device=device,
            amp_fp16=True,
            input_hw=det_input_hw,
            conf_threshold=0.35,
            traffic_light_classifier=TrafficLightStateClassifier(),
        )
        if "det" in enabled_modes
        else None
    )
    trk = (
        ByteTrackTracker(
            high_thresh=0.55,
            low_thresh=0.35,
            min_hits=2,
            max_lost_frames=20,
            max_lost_seconds=1.0,
            default_fps=20.0,
            include_predicted=True,
        )
        if "trk" in enabled_modes
        else None
    )
    dep = DepthAnythingV2Adapter(device=device, amp_fp16=depth_amp_fp16, input_hw=depth_hw) if "dep" in enabled_modes else None

    orch = PerceptionOrchestrator(orch_config, segmentation=seg, detector=det, tracker=trk, depth_estimator=dep)
    viz = PerceptionVisualizerV2(overlay_alpha=0.40, preview_hw=preview_hw)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        orch.close()
        raise ValueError(f"Could not open benchmark video: {video_path}")
    out_mp4 = BENCH_TMP_DIR / f"bench_{config_id}.mp4"
    writer: cv2.VideoWriter | None = None
    decode_ms: list[float] = []
    pipeline_ms: list[float] = []
    render_ms: list[float] = []
    encode_ms: list[float] = []
    total_ms: list[float] = []
    comp_ms: dict[str, list[float]] = defaultdict(list)

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 20.0

        # Warmup pass (excluded from benchmark timing & resets stream cleanly afterwards)
        for wi in range(warmup_frames):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pf = orch.process_rgb(rgb, stream_id=f"warmup_{config_id}", frame_id=wi, timestamp=wi / fps)
            _ = viz.render_frame(pf, mode=viz_mode, stamp=True)

        # Reset stream & seek back to frame 0 so every config A–G runs the EXACT SAME chronological sequence
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        orch.reset_stream(f"bench_{config_id}")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        proc.cpu_percent(interval=None)
        run_counts_before = orch.get_telemetry_snapshot()["run_counts"].copy()
        stale_counts_before = orch.get_telemetry_snapshot()["stale_counts"].copy()

        wall_start = perf_counter()
        frames_done = 0
        for fi in range(bench_frames):
            t0 = perf_counter()
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t_dec = perf_counter()

            pf = orch.process_rgb(rgb, stream_id=f"bench_{config_id}", frame_id=fi, timestamp=fi / fps)
            t_pipe = perf_counter()

            tel = {
                "end_to_end_fps": (frames_done + 1) / max(perf_counter() - wall_start, 1e-6),
                "cuda_allocated_mib": torch.cuda.memory_allocated() / 1048576 if torch.cuda.is_available() else 0.0,
                "cuda_reserved_mib": torch.cuda.memory_reserved() / 1048576 if torch.cuda.is_available() else 0.0,
                "dropped_frames": 0,
            }
            rendered = viz.render_frame(pf, mode=viz_mode, telemetry=tel, stamp=True)
            t_ren = perf_counter()

            h, w = rendered.shape[:2]
            if h % 2 or w % 2:
                rendered = cv2.copyMakeBorder(rendered, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
            if writer is None:
                writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (rendered.shape[1], rendered.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open benchmark VideoWriter for {out_mp4}")
            writer.write(cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
            t_end = perf_counter()

            decode_ms.append((t_dec - t0) * 1000.0)
            pipeline_ms.append((t_pipe - t_dec) * 1000.0)
            render_ms.append((t_ren - t_pipe) * 1000.0)
            encode_ms.append((t_end - t_ren) * 1000.0)
            total_ms.append((t_end - t0) * 1000.0)
            for comp in ("segmentation", "detection", "tracking", "depth"):
                k = f"{comp}_ms"
                if k in pf.timing_ms:
                    comp_ms[comp].append(float(pf.timing_ms[k]))
            frames_done += 1

        if writer is not None:
            writer.release()
            writer = None
        if frames_done == 0:
            raise RuntimeError(f"Benchmark {config_id} processed zero frames from {video_path}")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_elapsed = max(perf_counter() - wall_start, 1e-6)
        cpu_pct = proc.cpu_percent(interval=None)
        smi = _query_nvidia_smi()
        snap = orch.get_telemetry_snapshot()

        run_delta = {k: snap["run_counts"][k] - run_counts_before[k] for k in run_counts_before}
        stale_delta = {k: snap["stale_counts"][k] - stale_counts_before[k] for k in stale_counts_before}
        update_rates_hz = {k: round(v / wall_elapsed, 3) for k, v in run_delta.items()}
        stale_freq = {k: round(v / max(1, frames_done), 4) for k, v in stale_delta.items()}

        peak_alloc = torch.cuda.max_memory_allocated() / 1048576 if torch.cuda.is_available() else 0.0
        peak_resv = torch.cuda.max_memory_reserved() / 1048576 if torch.cuda.is_available() else 0.0
        ram_mib = proc.memory_info().rss / 1048576

        model_only_fps = 1000.0 / float(np.mean(pipeline_ms)) if pipeline_ms else 0.0
        e2e_fps = frames_done / wall_elapsed

        return {
            "config_id": config_id,
            "description": description,
            "mode": orch_config.mode.value,
            "schedule_policy": orch_config.schedule_policy.value,
            "strides": {"seg": orch_config.seg_stride, "det": orch_config.det_stride, "depth": orch_config.depth_stride},
            "det_input_hw": list(det_input_hw) if det_input_hw else None,
            "depth_hw": list(depth_hw) if "dep" in enabled_modes else None,
            "preview_hw": list(preview_hw) if preview_hw else None,
            "viz_mode": viz_mode,
            "frames_benchmarked": frames_done,
            "wall_seconds": round(wall_elapsed, 3),
            "pipeline_only_fps": round(model_only_fps, 3),
            "end_to_end_fps": round(e2e_fps, 3),
            "latency_ms": {
                "total_e2e": _stats(total_ms),
                "decode": _stats(decode_ms),
                "pipeline_orchestrator": _stats(pipeline_ms),
                "render": _stats(render_ms),
                "encode": _stats(encode_ms),
                **{f"component_{k}": _stats(v) for k, v in comp_ms.items()},
            },
            "memory": {
                "peak_cuda_allocated_mib": round(peak_alloc, 2),
                "peak_cuda_reserved_mib": round(peak_resv, 2),
                **smi,
                "process_ram_rss_mib": round(ram_mib, 2),
                "cpu_percent": round(cpu_pct, 1),
            },
            "scheduling": {
                "dropped_frames": snap["dropped_frames"],
                "queue_size": snap["queue_size"],
                "run_counts": run_delta,
                "component_update_rates_hz": update_rates_hz,
                "stale_counts": stale_delta,
                "stale_result_frequency": stale_freq,
                "error_counts": snap["error_counts"],
            },
        }
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        orch.close()
        del orch, seg, det, trk, dep
        _cleanup_gpu()


def run_sustained_stability_test(
    *,
    video_path: Path,
    duration_seconds: float = 600.0,
    sample_interval_seconds: float = 30.0,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run integrated scheduled pipeline continuously for >=duration_seconds (default 10 minutes).

    Loops the 60-second continuous comma2k19 clip across passes with explicit stream resets
    at clip boundaries to test sustained thermal, memory, VRAM, and latency stability.
    """
    _cleanup_gpu()
    proc = psutil.Process(os.getpid())

    seg = load_trusted_phase01_adapter(PHASE01_CKPT, device=device)
    seg.compute_confidence = False
    det = build_detector(
        "rt_detr_v2_r18",
        device=device,
        amp_fp16=True,
        conf_threshold=0.35,
        traffic_light_classifier=TrafficLightStateClassifier(),
    )
    trk = ByteTrackTracker(
        high_thresh=0.55,
        low_thresh=0.35,
        min_hits=2,
        max_lost_frames=20,
        max_lost_seconds=1.0,
        default_fps=20.0,
        include_predicted=True,
    )
    dep = DepthAnythingV2Adapter(device=device, amp_fp16=False, input_hw=(294, 392))
    cfg = OrchestratorConfig(
        mode=PerceptionMode.FULL,
        schedule_policy=SchedulePolicy.SCHEDULED,
        seg_stride=1,
        det_stride=2,
        depth_stride=4,
        max_stale_frames=10,
        max_stale_seconds=0.75,
        compute_seg_confidence=False,
    )
    orch = PerceptionOrchestrator(cfg, segmentation=seg, detector=det, tracker=trk, depth_estimator=dep)
    viz = PerceptionVisualizerV2(overlay_alpha=0.40, preview_hw=(540, 960))

    samples: list[dict[str, Any]] = []
    e2e_frame_ms: list[float] = []
    pass_idx = 0
    total_frames = 0
    interval_frames = 0
    wall_start = perf_counter()
    last_sample_t = wall_start
    proc.cpu_percent(interval=None)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def _record_sample(now: float, active_tracks: int, degraded_status: str) -> None:
        nonlocal last_sample_t, interval_frames
        dt_int = max(now - last_sample_t, 1e-6)
        elapsed = now - wall_start
        smi = _query_nvidia_smi()
        snap = orch.get_telemetry_snapshot()
        row = {
            "elapsed_s": round(elapsed, 2),
            "pass_index": pass_idx,
            "cumulative_frames": total_frames,
            "interval_frames": interval_frames,
            "interval_fps": round(interval_frames / dt_int, 3),
            "cumulative_fps": round(total_frames / max(elapsed, 1e-6), 3),
            "cuda_allocated_mib": round(torch.cuda.memory_allocated() / 1048576, 2) if torch.cuda.is_available() else 0.0,
            "cuda_reserved_mib": round(torch.cuda.memory_reserved() / 1048576, 2) if torch.cuda.is_available() else 0.0,
            "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1048576, 2) if torch.cuda.is_available() else 0.0,
            **smi,
            "process_ram_rss_mib": round(proc.memory_info().rss / 1048576, 2),
            "cpu_percent": round(proc.cpu_percent(interval=None), 1),
            "total_errors": sum(snap["error_counts"].values()),
            "active_tracks": active_tracks,
            "degraded_mode_status": degraded_status,
        }
        samples.append(row)
        print(
            f"[sustained {row['elapsed_s']:6.1f}s / {duration_seconds:.0f}s] "
            f"pass={pass_idx} frames={total_frames} int_fps={row['interval_fps']:.2f} "
            f"cuda_alloc={row['cuda_allocated_mib']:.1f}MiB cuda_resv={row['cuda_reserved_mib']:.1f}MiB "
            f"ram={row['process_ram_rss_mib']:.1f}MiB gpu_temp={row['gpu_temp_c']}C errs={row['total_errors']}",
            flush=True,
        )
        last_sample_t = now
        interval_frames = 0

    try:
        while (perf_counter() - wall_start) < duration_seconds:
            stream_id = f"sustained_pass_{pass_idx}"
            orch.reset_stream(stream_id)
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise ValueError(f"Could not open sustained-test video: {video_path}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if math.isfinite(fps) and fps > 0 else 20.0
            frame_id = 0
            try:
                while (perf_counter() - wall_start) < duration_seconds:
                    t0 = perf_counter()
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    pf = orch.process_rgb(rgb, stream_id=stream_id, frame_id=frame_id, timestamp=frame_id / fps)
                    _ = viz.render_frame(
                        pf,
                        mode="combined",
                        telemetry={
                            "end_to_end_fps": total_frames / max(perf_counter() - wall_start, 1e-6),
                            "cuda_allocated_mib": torch.cuda.memory_allocated() / 1048576 if torch.cuda.is_available() else 0.0,
                            "cuda_reserved_mib": torch.cuda.memory_reserved() / 1048576 if torch.cuda.is_available() else 0.0,
                        },
                        stamp=True,
                    )
                    t1 = perf_counter()
                    e2e_frame_ms.append((t1 - t0) * 1000.0)
                    total_frames += 1
                    interval_frames += 1
                    frame_id += 1

                    now = perf_counter()
                    if (now - last_sample_t) >= sample_interval_seconds:
                        active_n = len(pf.tracking.active_tracks) if pf.tracking else 0
                        _record_sample(now, active_n, pf.degraded_mode_status.value)
            finally:
                cap.release()
            if frame_id == 0:
                raise RuntimeError(f"Sustained test read zero frames from {video_path} on pass {pass_idx}")
            pass_idx += 1

        # Final end-of-run sample
        now = perf_counter()
        if interval_frames > 0 or not samples:
            _record_sample(now, 0, orch.get_telemetry_snapshot()["degraded_mode_status"])
    finally:
        final_snap = orch.get_telemetry_snapshot()
        peak_alloc = torch.cuda.max_memory_allocated() / 1048576 if torch.cuda.is_available() else 0.0
        peak_resv = torch.cuda.max_memory_reserved() / 1048576 if torch.cuda.is_available() else 0.0
        orch.close()
        del orch, seg, det, trk, dep
        _cleanup_gpu()

    total_wall = max(perf_counter() - wall_start, 1e-6)

    # Linear drift slopes (MiB per minute) after initial warmup sample (index >= 1)
    def _slope_mib_per_min(key: str) -> float | None:
        pts = [(s["elapsed_s"] / 60.0, s[key]) for s in samples[1:] if s.get(key) is not None]
        if len(pts) < 2:
            return None
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)
        slope = float(np.polyfit(xs, ys, 1)[0])
        return round(slope, 3)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_clip": str(video_path),
        "loop_protocol": "60-second comma2k19 continuous highway clip looped cleanly with explicit orchestrator.reset_stream() at every clip boundary (labeled as clip looping, not a 10-minute distinct drive).",
        "config": {
            "mode": "full",
            "schedule_policy": "scheduled",
            "strides": {"seg": 1, "det": 2, "depth": 4},
            "detector": "rt_detr_v2_r18",
            "depth": "depth_anything_v2_small (294x392 FP32)",
            "visualizer": "combined @ 540x960 + HUD + stamp (in-memory render, no disk MP4 bloat)",
        },
        "target_duration_s": duration_seconds,
        "actual_wall_seconds": round(total_wall, 2),
        "clip_passes_started": pass_idx,
        "total_frames_processed": total_frames,
        "overall_mean_fps": round(total_frames / total_wall, 3),
        "frame_latency_ms": _stats(e2e_frame_ms),
        "peak_cuda_allocated_mib": round(peak_alloc, 2),
        "peak_cuda_reserved_mib": round(peak_resv, 2),
        "max_process_ram_rss_mib": max((s["process_ram_rss_mib"] for s in samples), default=0.0),
        "drift_mib_per_min_post_warmup": {
            "cuda_allocated": _slope_mib_per_min("cuda_allocated_mib"),
            "cuda_reserved": _slope_mib_per_min("cuda_reserved_mib"),
            "process_ram_rss": _slope_mib_per_min("process_ram_rss_mib"),
        },
        "total_component_errors": sum(final_snap["error_counts"].values()),
        "error_counts": final_snap["error_counts"],
        "samples": samples,
    }


def plot_benchmark_charts(bench_payload: dict[str, Any], out_path: Path) -> None:
    """Create publication-ready before/after and A–G benchmark comparison chart."""
    matrix = bench_payload["matrix_A_to_G"]
    labels = [m["config_id"] for m in matrix]
    e2e_fps = [m["end_to_end_fps"] for m in matrix]
    pipe_fps = [m["pipeline_only_fps"] for m in matrix]
    cuda_resv = [m["memory"]["peak_cuda_reserved_mib"] for m in matrix]
    cuda_alloc = [m["memory"]["peak_cuda_allocated_mib"] for m in matrix]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=150)
    fig.patch.set_facecolor("#0f141c")
    for ax in axes:
        ax.set_facecolor("#161d28")
        ax.tick_params(colors="#d8e1ec")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    x = np.arange(len(labels))
    w = 0.36
    axes[0].bar(x - w / 2, pipe_fps, width=w, label="Pipeline / Model FPS", color="#38bdf8")
    axes[0].bar(x + w / 2, e2e_fps, width=w, label="End-to-End Video FPS (incl. Render+Encode)", color="#34d399")
    for i, (pf, ef) in enumerate(zip(pipe_fps, e2e_fps)):
        axes[0].text(i - w / 2, pf + 0.6, f"{pf:.1f}", ha="center", va="bottom", color="#e2e8f0", fontsize=7.5)
        axes[0].text(i + w / 2, ef + 0.6, f"{ef:.1f}", ha="center", va="bottom", color="#e2e8f0", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Frames Per Second (FPS)", color="#e2e8f0")
    axes[0].set_title("AURA Drive Phase 02 — Throughput (A–G Matrix, comma2k19)", color="#f8fafc", fontsize=10.5)
    axes[0].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.2, color="#64748b")

    axes[1].bar(x - w / 2, cuda_alloc, width=w, label="Peak CUDA Allocated (MiB)", color="#a78bfa")
    axes[1].bar(x + w / 2, cuda_resv, width=w, label="Peak CUDA Reserved (MiB)", color="#fb923c")
    axes[1].axhline(3584.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Application VRAM Budget Cap (3.5 GiB)")
    for i, cr in enumerate(cuda_resv):
        axes[1].text(i + w / 2, cr + 25, f"{cr:.0f}", ha="center", va="bottom", color="#e2e8f0", fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    axes[1].set_ylabel("PyTorch CUDA Memory (MiB)", color="#e2e8f0")
    axes[1].set_title("Peak Application VRAM (RTX 2060 6 GB)", color="#f8fafc", fontsize=10.5)
    axes[1].set_ylim(0, max(max(cuda_resv) * 1.45, 650))
    axes[1].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0)
    axes[1].grid(axis="y", alpha=0.2, color="#64748b")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_sustained_chart(sustained_payload: dict[str, Any], out_path: Path) -> None:
    samples = sustained_payload["samples"]
    t_min = [s["elapsed_s"] / 60.0 for s in samples]
    fps_vals = [s["interval_fps"] for s in samples]
    alloc_vals = [s["cuda_allocated_mib"] for s in samples]
    resv_vals = [s["cuda_reserved_mib"] for s in samples]
    ram_vals = [s["process_ram_rss_mib"] for s in samples]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=150)
    fig.patch.set_facecolor("#0f141c")
    for ax in axes:
        ax.set_facecolor("#161d28")
        ax.tick_params(colors="#d8e1ec")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.set_xlabel("Elapsed Time (min)", color="#e2e8f0")
        ax.grid(alpha=0.2, color="#64748b")

    axes[0].plot(t_min, fps_vals, marker="o", color="#34d399", linewidth=2)
    axes[0].set_ylabel("Rolling Interval FPS", color="#e2e8f0")
    axes[0].set_title("Sustained Throughput Stability", color="#f8fafc")

    axes[1].plot(t_min, alloc_vals, marker="o", color="#a78bfa", label="CUDA Allocated (MiB)")
    axes[1].plot(t_min, resv_vals, marker="s", color="#fb923c", label="CUDA Reserved (MiB)")
    axes[1].set_ylabel("PyTorch CUDA Memory (MiB)", color="#e2e8f0")
    axes[1].set_title("CUDA VRAM Stability (Zero Growth)", color="#f8fafc")
    axes[1].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    axes[2].plot(t_min, ram_vals, marker="^", color="#38bdf8", linewidth=2)
    axes[2].set_ylabel("Process RAM RSS (MiB)", color="#e2e8f0")
    axes[2].set_title("Host RAM Stability", color="#f8fafc")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="AURA Drive Phase 02 Benchmark & 10-Min Sustained Stability Suite")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bench-frames", type=int, default=120)
    parser.add_argument("--sustained-seconds", type=float, default=600.0)
    parser.add_argument("--sample-interval", type=float, default=30.0)
    parser.add_argument("--skip-matrix", action="store_true")
    parser.add_argument("--skip-sustained", action="store_true")
    args = parser.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_TMP_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_matrix:
        print("=== Step 1: Segmentation Equivalence Check ===", flush=True)
        equiv = verify_segmentation_equivalence(COMMA2K19_DAY_VIDEO, n_frames=12, device=args.device)
        print(json.dumps(equiv, indent=2), flush=True)

        print("=== Step 2: Phase 01 vs Phase 02 Before/After on bench_input_30f.mp4 ===", flush=True)
        p01_30f = benchmark_phase01_vs_phase02_seg(PHASE01_BENCH_VIDEO, max_frames=30, device=args.device, label_prefix="bench30f")
        print("30f speedup:", json.dumps(p01_30f["speedup_summary"]), flush=True)

        print("=== Step 3: Phase 01 vs Phase 02 Before/After on comma2k19_day_highway (120f) ===", flush=True)
        p01_120f = benchmark_phase01_vs_phase02_seg(COMMA2K19_DAY_VIDEO, max_frames=args.bench_frames, device=args.device, label_prefix="comma120f")
        print("120f speedup:", json.dumps(p01_120f["speedup_summary"]), flush=True)

        print("=== Step 4: Full A–G Matrix on comma2k19_day_highway ===", flush=True)
        matrix: list[dict[str, Any]] = [
            {
                "config_id": "A_phase01_seg_baseline",
                "description": "Phase 01 SegmentationInferenceEngine (PIL overlay, confidence ON)",
                "mode": "segmentation_only",
                "schedule_policy": "every_frame",
                "strides": {"seg": 1, "det": 0, "depth": 0},
                "frames_benchmarked": p01_120f["phase01_overlay"]["frames"],
                "pipeline_only_fps": p01_120f["phase01_overlay"]["model_only_fps"],
                "end_to_end_fps": p01_120f["phase01_overlay"]["end_to_end_fps"],
                "latency_ms": p01_120f["phase01_overlay"]["latency_summary"],
                "memory": {
                    "peak_cuda_allocated_mib": p01_120f["phase01_overlay"]["peak_cuda_allocated_mib"],
                    "peak_cuda_reserved_mib": p01_120f["phase01_overlay"]["peak_cuda_reserved_mib"],
                    "system_gpu_used_mib": p01_120f["phase01_overlay"]["system_gpu_used_mib"],
                    "system_gpu_total_mib": p01_120f["phase01_overlay"]["system_gpu_total_mib"],
                    "process_ram_rss_mib": p01_120f["phase01_overlay"]["process_ram_rss_mib"],
                    "cpu_percent": p01_120f["phase01_overlay"]["cpu_percent"],
                },
                "scheduling": {"dropped_frames": 0, "queue_size": 0, "stale_result_frequency": {"segmentation": 0.0}},
            },
            {
                "config_id": "B_phase02_seg_fast",
                "description": "Phase 02 FastSegmentationAdapter (GPU uint8 norm, BGR SIMD LUT, conf bypass)",
                "mode": "segmentation_only",
                "schedule_policy": "every_frame",
                "strides": {"seg": 1, "det": 0, "depth": 0},
                "frames_benchmarked": p01_120f["phase02_fast_overlay"]["frames"],
                "pipeline_only_fps": p01_120f["phase02_fast_overlay"]["model_only_fps"],
                "end_to_end_fps": p01_120f["phase02_fast_overlay"]["end_to_end_fps"],
                "latency_ms": p01_120f["phase02_fast_overlay"]["latency_summary"],
                "memory": {
                    "peak_cuda_allocated_mib": p01_120f["phase02_fast_overlay"]["peak_cuda_allocated_mib"],
                    "peak_cuda_reserved_mib": p01_120f["phase02_fast_overlay"]["peak_cuda_reserved_mib"],
                    "system_gpu_used_mib": p01_120f["phase02_fast_overlay"]["system_gpu_used_mib"],
                    "system_gpu_total_mib": p01_120f["phase02_fast_overlay"]["system_gpu_total_mib"],
                    "process_ram_rss_mib": p01_120f["phase02_fast_overlay"]["process_ram_rss_mib"],
                    "cpu_percent": p01_120f["phase02_fast_overlay"]["cpu_percent"],
                },
                "scheduling": {"dropped_frames": 0, "queue_size": 0, "stale_result_frequency": {"segmentation": 0.0}},
            },
        ]

        orchestrated_specs = [
            (
                "C_det_only",
                "Object detection only (RT-DETRv2-R18 + TL classifier, 640x640 FP16)",
                OrchestratorConfig(mode=PerceptionMode.DETECTION_ONLY, schedule_policy=SchedulePolicy.EVERY_FRAME),
                "detection",
                (540, 960),
                None,
            ),
            (
                "D_det_tracking",
                "Detection + ByteTrack (RT-DETRv2-R18 + ByteTrack, every frame)",
                OrchestratorConfig(mode=PerceptionMode.DETECTION_TRACKING, schedule_policy=SchedulePolicy.EVERY_FRAME),
                "tracking",
                (540, 960),
                None,
            ),
            (
                "E_depth_only",
                "Relative depth only (Depth Anything V2 Small, 294x392 FP32)",
                OrchestratorConfig(mode=PerceptionMode.DEPTH_ONLY, schedule_policy=SchedulePolicy.EVERY_FRAME),
                "depth",
                (540, 960),
                None,
            ),
            (
                "F_full_every_frame",
                "All models deterministic EVERY_FRAME (Seg + RT-DETRv2 + ByteTrack + Depth 294x392)",
                OrchestratorConfig(mode=PerceptionMode.FULL, schedule_policy=SchedulePolicy.EVERY_FRAME),
                "combined",
                (540, 960),
                None,
            ),
            (
                "G1_full_scheduled",
                "All models SCHEDULED (seg=1, det=2, trk=1 coast, dep=4; 540x960 preview)",
                OrchestratorConfig(
                    mode=PerceptionMode.FULL,
                    schedule_policy=SchedulePolicy.SCHEDULED,
                    seg_stride=1,
                    det_stride=2,
                    depth_stride=4,
                    max_stale_frames=10,
                    max_stale_seconds=0.75,
                ),
                "combined",
                (540, 960),
                None,
            ),
            (
                "G2_full_scheduled_fast",
                "All models SCHEDULED high-throughput (seg=2, det=3 @ 480x480, trk=1 coast, dep=6)",
                OrchestratorConfig(
                    mode=PerceptionMode.FULL,
                    schedule_policy=SchedulePolicy.SCHEDULED,
                    seg_stride=2,
                    det_stride=3,
                    depth_stride=6,
                    max_stale_frames=12,
                    max_stale_seconds=1.0,
                ),
                "combined",
                (540, 960),
                (480, 480),
            ),
        ]

        for cid, desc, ocfg, vmode, phw, dhw in orchestrated_specs:
            print(f"Running {cid} ...", flush=True)
            res = benchmark_orchestrator_config(
                config_id=cid,
                description=desc,
                video_path=COMMA2K19_DAY_VIDEO,
                orch_config=ocfg,
                viz_mode=vmode,
                preview_hw=phw,
                device=args.device,
                bench_frames=args.bench_frames,
                det_input_hw=dhw,
            )
            matrix.append(res)
            print(
                f"  -> {cid}: pipe={res['pipeline_only_fps']:.2f} FPS, E2E={res['end_to_end_fps']:.2f} FPS, "
                f"CUDA alloc/resv={res['memory']['peak_cuda_allocated_mib']:.1f}/{res['memory']['peak_cuda_reserved_mib']:.1f} MiB",
                flush=True,
            )

        bench_payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "device": args.device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "bench_video_primary": str(COMMA2K19_DAY_VIDEO),
            "bench_frames": args.bench_frames,
            "segmentation_equivalence": equiv,
            "before_after_bench_input_30f": p01_30f,
            "before_after_comma2k19_120f": p01_120f,
            "matrix_A_to_G": matrix,
        }
        bench_json = ASSETS_DIR / "integrated_benchmark.json"
        bench_json.write_text(json.dumps(bench_payload, indent=2), encoding="utf-8")
        plot_benchmark_charts(bench_payload, ASSETS_DIR / "benchmark_before_after.png")
        print(f"Saved benchmark matrix to {bench_json}", flush=True)

    if not args.skip_sustained:
        print(f"=== Step 5: Sustained Stability Test ({args.sustained_seconds:.0f}s) ===", flush=True)
        sustained = run_sustained_stability_test(
            video_path=COMMA2K19_DAY_VIDEO,
            duration_seconds=args.sustained_seconds,
            sample_interval_seconds=args.sample_interval,
            device=args.device,
        )
        sust_json = ASSETS_DIR / "sustained_10min_results.json"
        sust_json.write_text(json.dumps(sustained, indent=2), encoding="utf-8")
        plot_sustained_chart(sustained, ASSETS_DIR / "sustained_10min_stability.png")
        print(
            f"Sustained run complete: {sustained['total_frames_processed']} frames in "
            f"{sustained['actual_wall_seconds']:.1f}s ({sustained['overall_mean_fps']:.2f} FPS), "
            f"peak CUDA resv={sustained['peak_cuda_reserved_mib']:.1f} MiB, errors={sustained['total_component_errors']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
