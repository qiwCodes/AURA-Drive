"""AURA Drive — Phase 01 Reproducible Inference & Video Pipeline Benchmark (Workstream J).

Measures under controlled, CUDA-synchronized conditions:
- Cold-start latency vs. warmed-up median / mean / P95 latency
- Model-only FPS vs. full image preprocess+infer+postprocess FPS vs. end-to-end video pipeline FPS
  (separating decode, preprocess, inference, postprocess, rendering, and video encoding)
- Multiple practical resolutions on CUDA (e.g., 256x448, 320x448, 384x512) and CPU baseline (256x448)
- CUDA allocated memory, CUDA reserved memory, nvidia-smi total GPU usage, process RAM, and CPU utilization.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import psutil
import torch

from inference.engine import SegmentationInferenceEngine
from src.perception.comma10k import load_rgb_image
from tools.download_comma10k import safe_manifest_path


def _query_total_gpu_used_mib() -> int | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return int(proc.stdout.strip().splitlines()[0].strip())
    except Exception:
        return None
    return None


def benchmark_resolution(
    checkpoint: Path,
    sample_images: list[np.ndarray],
    input_hw: tuple[int, int],
    device: str,
    amp_fp16: bool,
    warmup_iters: int = 10,
    bench_iters: int = 50,
) -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    engine = SegmentationInferenceEngine(
        checkpoint_path=checkpoint,
        device=device,
        input_hw=input_hw,
        amp_fp16=amp_fp16,
    )
    model_load_ms = (time.perf_counter() - t_load0) * 1000.0

    # Cold-start first inference
    cold_res = engine.predict_rgb(sample_images[0], input_hw=input_hw)
    cold_infer_ms = cold_res.timings_ms["inference_ms"]
    cold_total_ms = cold_res.timings_ms["total_ms"]

    # Warmup iterations
    for i in range(warmup_iters):
        _ = engine.predict_rgb(sample_images[i % len(sample_images)], input_hw=input_hw)

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    proc.cpu_percent(interval=None)
    pre_ms: list[float] = []
    inf_ms: list[float] = []
    post_ms: list[float] = []
    tot_ms: list[float] = []

    t_wall0 = time.perf_counter()
    for i in range(bench_iters):
        res = engine.predict_rgb(sample_images[i % len(sample_images)], input_hw=input_hw)
        pre_ms.append(res.timings_ms["preprocess_ms"])
        inf_ms.append(res.timings_ms["inference_ms"])
        post_ms.append(res.timings_ms["postprocess_ms"])
        tot_ms.append(res.timings_ms["total_ms"])
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t_wall0
    cpu_pct = proc.cpu_percent(interval=None)
    rss_mib = proc.memory_info().rss / (1024**2)

    cuda_alloc = cuda_resv = total_gpu = None
    if device == "cuda" and torch.cuda.is_available():
        cuda_alloc = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        cuda_resv = round(torch.cuda.max_memory_reserved() / (1024**2), 2)
        total_gpu = _query_total_gpu_used_mib()

    def _stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean_ms": round(float(arr.mean()), 3),
            "median_ms": round(float(np.median(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "min_ms": round(float(arr.min()), 3),
            "max_ms": round(float(arr.max()), 3),
        }

    inf_stats = _stats(inf_ms)
    tot_stats = _stats(tot_ms)
    return {
        "device": device,
        "amp_fp16": amp_fp16 if device == "cuda" else False,
        "input_hw": list(input_hw),
        "bench_iters": bench_iters,
        "model_load_ms": round(model_load_ms, 2),
        "cold_start_infer_ms": round(cold_infer_ms, 3),
        "cold_start_total_ms": round(cold_total_ms, 3),
        "preprocess": _stats(pre_ms),
        "inference": inf_stats,
        "postprocess": _stats(post_ms),
        "image_pipeline_total": tot_stats,
        "model_only_fps_median": round(1000.0 / max(inf_stats["median_ms"], 1e-6), 2),
        "image_pipeline_fps_wall": round(bench_iters / max(wall_sec, 1e-6), 2),
        "cuda_peak_allocated_mib": cuda_alloc,
        "cuda_peak_reserved_mib": cuda_resv,
        "total_gpu_used_mib": total_gpu,
        "process_ram_rss_mib": round(rss_mib, 2),
        "process_cpu_percent": round(cpu_pct, 1),
    }


def run_benchmarks(
    checkpoint: Path,
    split_json: Path,
    data_root: Path,
    out_json: Path,
    video_out_dir: Path,
) -> dict[str, Any]:
    if split_json.stem.lower() in {"train", "val"}:
        raise ValueError(f"Benchmark should use held-out test.json, got {split_json.name!r}")
    entries = json.loads(split_json.read_text(encoding="utf-8"))
    if isinstance(entries, dict) and "entries" in entries:
        entries = entries["entries"]
    sample_entries = entries[:30]
    if not sample_entries:
        raise ValueError(f"No entries found in {split_json}")
    sample_images = [load_rgb_image(safe_manifest_path(data_root, e["image_relpath"])) for e in sample_entries]

    runs: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for hw in ((256, 448), (320, 448), (384, 512)):
            r = benchmark_resolution(
                checkpoint=checkpoint,
                sample_images=sample_images,
                input_hw=hw,
                device="cuda",
                amp_fp16=True,
                warmup_iters=10,
                bench_iters=50,
            )
            runs.append(r)
            print(
                f"[GPU FP16 {hw[0]}x{hw[1]}] median_inf={r['inference']['median_ms']}ms "
                f"p95={r['inference']['p95_ms']}ms | model_fps={r['model_only_fps_median']} | "
                f"alloc={r['cuda_peak_allocated_mib']} MiB | resv={r['cuda_peak_reserved_mib']} MiB"
            )

    # CPU baselines at 256x448 and trained 384x512 (smaller iteration count for reasonable runtime)
    for cpu_hw in ((256, 448), (384, 512)):
        cpu_r = benchmark_resolution(
            checkpoint=checkpoint,
            sample_images=sample_images,
            input_hw=cpu_hw,
            device="cpu",
            amp_fp16=False,
            warmup_iters=3,
            bench_iters=15,
        )
        runs.append(cpu_r)
        print(
            f"[CPU FP32 {cpu_hw[0]}x{cpu_hw[1]}] median_inf={cpu_r['inference']['median_ms']}ms "
            f"p95={cpu_r['inference']['p95_ms']}ms | model_fps={cpu_r['model_only_fps_median']} | "
            f"ram={cpu_r['process_ram_rss_mib']} MiB"
        )

    # End-to-end video pipeline benchmark on 30 unique held-out test frames (synthetic sequence)
    video_out_dir.mkdir(parents=True, exist_ok=True)
    in_mp4 = video_out_dir / "bench_input_30f.mp4"
    out_mp4 = video_out_dir / "bench_output_30f.mp4"
    num_video_frames = 30
    h, w = sample_images[0].shape[:2]
    vw = cv2.VideoWriter(str(in_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"Failed to open benchmark VideoWriter: {in_mp4}")
    try:
        for i in range(num_video_frames):
            vw.write(cv2.cvtColor(sample_images[i % len(sample_images)], cv2.COLOR_RGB2BGR))
    finally:
        vw.release()

    video_engine = SegmentationInferenceEngine(
        checkpoint_path=checkpoint,
        device="cuda" if torch.cuda.is_available() else "cpu",
        input_hw=None,  # Use checkpoint's trained resolution
        amp_fp16=True,
    )
    _ = video_engine.predict_rgb(sample_images[0])  # warmup
    video_bench = video_engine.predict_video(
        video_path=in_mp4,
        output_video_path=out_mp4,
        mode="overlay",
        overlay_alpha=0.45,
    )
    if video_bench["frames_processed"] != num_video_frames:
        raise RuntimeError(
            f"Video benchmark frame mismatch: expected {num_video_frames}, got {video_bench['frames_processed']}"
        )
    video_bench["input_hw"] = list(video_engine.input_hw)
    video_bench["input_kind"] = "synthetic_heldout_test_frame_montage"
    video_bench["unique_source_images"] = min(len(sample_images), num_video_frames)
    video_bench["total_frames_written"] = num_video_frames
    video_bench["cycled_repeats"] = max(0, num_video_frames - len(sample_images))
    print(
        f"[Video E2E 30f overlay] model_fps={video_bench.get('model_only_fps')} | "
        f"e2e_fps={video_bench.get('end_to_end_fps')}"
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint),
        "checkpoint_size_mb": round(checkpoint.stat().st_size / (1024**2), 2),
        "system": {
            "cpu_logical_cores": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "ram_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "resolution_benchmarks": runs,
        "video_pipeline_benchmark": video_bench,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="AURA Drive Phase 01 Inference & Video Pipeline Benchmark")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, default=_REPO_ROOT / "data/processed/splits/test.json")
    parser.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data/raw/comma10k")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=_REPO_ROOT / "reports/assets/phase01/inference_benchmark.json",
    )
    parser.add_argument(
        "--video-out-dir",
        type=Path,
        default=_REPO_ROOT / "experiments/phase01/benchmark_video",
    )
    args = parser.parse_args()
    run_benchmarks(args.checkpoint, args.split_json, args.data_root, args.out_json, args.video_out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
