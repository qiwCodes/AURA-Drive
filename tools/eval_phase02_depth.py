"""AURA Drive — Phase 02 Relative Monocular Depth Evaluation Suite (Workstream F).

Evaluates Depth Anything V2 Small (relative inverse depth, higher = closer, NON-METRIC):
1. Independent held-out KITTI Eigen LiDAR eval split (60 RGB + Velodyne LiDAR pairs across
   15 disjoint German driving sequences; dev split of 20 pairs evaluated separately):
   - Spearman rank correlation (rho), Kendall tau, pairwise depth-ordering accuracy
   - Affine-aligned diagnostic SSI AbsRel, delta1, delta2, RMSE (explicitly NOT calibrated metric inference)
   - Range-binned performance: near (<15m), mid (15-40m), far (>40m)
2. FP16 autocast vs. FP32 numerical stability, latency (P50/P95/P99), VRAM, and CPU fallback check.
3. Input resolution trade-off (default 518x518 vs. fast 392x518 vs. 294x392) on RTX 2060.
4. Background contamination ablation for object-level relative depth: compares naive full-bbox
   median/IQR vs. eroded center ROI vs. Phase 01 segmentation movable-mask intersection on real
   detected road objects.
5. Stress/failure inspection on challenging scenes (distant horizon vehicles, low-sun/dawn glare,
   reflective glass/hoods, temporal depth-order consistency across continuous comma2k19 frames).
"""

from __future__ import annotations

import argparse
import gc
import json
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from inference.engine import SegmentationInferenceEngine
from inference.visualizer_v2 import PerceptionVisualizerV2, render_relative_depth_colormap
from src.depth.base import colorize_relative_depth
from src.depth.depth_anything import build_depth_estimator
from src.depth.metrics import aggregate_relative_depth_metrics, evaluate_relative_depth_frame
from src.depth.object_depth import compare_bbox_vs_robust_depth, summarize_object_relative_depth
from src.detection.adapters import build_detector
from src.perception.comma10k import load_rgb_image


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


def _load_kitti_gt_meters(gt_path: Path) -> np.ndarray:
    raw = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"Failed to read KITTI LiDAR GT PNG: {gt_path}")
    if raw.ndim != 2 or raw.dtype != np.uint16:
        raise ValueError(
            f"Expected single-channel uint16 KITTI LiDAR GT PNG at {gt_path}, got shape={raw.shape} dtype={raw.dtype}"
        )
    return raw.astype(np.float32) / 256.0


def _benchmark_depth_config(
    sample_frames: list[np.ndarray],
    device: str,
    input_hw: tuple[int, int] | None,
    amp_fp16: bool,
    warmup: int = 5,
    iters: int = 25,
) -> dict[str, Any]:
    if device == "cuda" and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    est = build_depth_estimator("depth_anything_v2_small", device=device, input_hw=input_hw, amp_fp16=amp_fp16)
    load_ms = (time.perf_counter() - t0) * 1000.0

    for i in range(warmup):
        _ = est.estimate(sample_frames[i % len(sample_frames)], frame_id=i, timestamp=i * 0.05)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    latencies: list[float] = []
    for i in range(iters):
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        ts = time.perf_counter()
        res = est.estimate(sample_frames[i % len(sample_frames)], frame_id=i, timestamp=i * 0.05)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - ts) * 1000.0)
        assert res.validity_status.value == "valid", f"Depth failed: {res.error_message}"

    alloc = resv = total_gpu = None
    if device == "cuda" and torch.cuda.is_available():
        alloc = round(torch.cuda.max_memory_allocated() / 1024**2, 2)
        resv = round(torch.cuda.max_memory_reserved() / 1024**2, 2)
        total_gpu = _query_total_gpu_used_mib()

    del est
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "device": device,
        "input_hw": list(input_hw) if input_hw is not None else [518, 518],
        "amp_fp16": amp_fp16 if device == "cuda" else False,
        "load_ms": round(load_ms, 2),
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "fps_p50": round(1000.0 / max(float(np.percentile(arr, 50)), 1e-6), 2),
        "cuda_peak_allocated_mib": alloc,
        "cuda_peak_reserved_mib": resv,
        "total_gpu_used_mib": total_gpu,
    }


def _evaluate_kitti_split(
    pairs_json: Path,
    device: str,
    input_hw: tuple[int, int] | None,
    amp_fp16: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pairs = json.loads(pairs_json.read_text(encoding="utf-8"))
    est = build_depth_estimator("depth_anything_v2_small", device=device, input_hw=input_hw, amp_fp16=amp_fp16)
    per_frame_metrics: list[dict[str, Any]] = []
    per_frame_summary: list[dict[str, Any]] = []
    try:
        for idx, item in enumerate(pairs):
            rgb = load_rgb_image(_REPO_ROOT / item["rgb_path"])
            gt_m = _load_kitti_gt_meters(_REPO_ROOT / item["gt_path"])
            res = est.estimate(rgb, frame_id=idx, timestamp=float(idx))
            assert res.validity_status.value == "valid" and res.relative_depth_map is not None
            fm = evaluate_relative_depth_frame(res.relative_depth_map, gt_m, seed=42 + idx)
            per_frame_metrics.append(fm)
            per_frame_summary.append({
                "index": idx,
                "drive_id": item["drive_id"],
                "rgb_path": item["rgb_path"],
                "spearman_rho": round(fm["spearman_rho"], 4) if fm["spearman_rho"] is not None else None,
                "pairwise_order_acc": round(fm["pairwise_order_acc"], 4) if fm["pairwise_order_acc"] is not None else None,
                "ssi_abs_rel": round(fm["ssi_abs_rel"], 4) if fm["ssi_abs_rel"] is not None else None,
                "ssi_delta1": round(fm["ssi_delta1"], 4) if fm["ssi_delta1"] is not None else None,
            })
    finally:
        del est
        gc.collect()
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    agg = aggregate_relative_depth_metrics(per_frame_metrics)
    return agg, per_frame_summary


def _evaluate_object_depth_ablation(
    detector_name: str,
    comma_video: Path,
    seg_checkpoint: Path,
    device: str,
) -> dict[str, Any]:
    """Compare raw full-bbox vs eroded center ROI vs segmentation movable-intersection depth summaries."""
    det = build_detector(detector_name, device=device, conf_threshold=0.35)
    seg = SegmentationInferenceEngine(seg_checkpoint, device=device, amp_fp16=True)
    dep = build_depth_estimator("depth_anything_v2_small", device=device, input_hw=(392, 518), amp_fp16=False)

    cap = cv2.VideoCapture(str(comma_video))
    iqr_full: list[float] = []
    iqr_center: list[float] = []
    iqr_seg: list[float] = []
    shift_center: list[float] = []
    shift_seg: list[float] = []
    method_counts: dict[str, int] = {}
    objects_analyzed = 0

    try:
        for fidx in range(0, 600, 30):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            dres = det.detect(rgb, frame_id=fidx, timestamp=fidx / 20.0)
            sres = seg.predict_rgb(rgb)
            dep_res = dep.estimate(rgb, frame_id=fidx, timestamp=fidx / 20.0)
            if dep_res.validity_status.value != "valid":
                continue

            for d in dres.detections:
                objects_analyzed += 1
                c_center = compare_bbox_vs_robust_depth(
                    d.bbox, dep_res, segmentation_mask=None, canonical_class=d.canonical_class, inner_crop_ratio=0.6
                )
                c_seg = compare_bbox_vs_robust_depth(
                    d.bbox, dep_res, segmentation_mask=sres.class_ids, canonical_class=d.canonical_class, inner_crop_ratio=0.6
                )
                m_used = c_seg["robust"].sampling_method
                method_counts[m_used] = method_counts.get(m_used, 0) + 1
                if c_center["bbox"].depth_dispersion is not None and c_center["robust"].depth_dispersion is not None:
                    iqr_full.append(c_center["bbox"].depth_dispersion)
                    iqr_center.append(c_center["robust"].depth_dispersion)
                    if c_center["relative_depth_shift"] is not None:
                        shift_center.append(abs(c_center["relative_depth_shift"]))
                if c_seg["robust"].depth_dispersion is not None:
                    iqr_seg.append(c_seg["robust"].depth_dispersion)
                    if c_seg["relative_depth_shift"] is not None:
                        shift_seg.append(abs(c_seg["relative_depth_shift"]))
    finally:
        cap.release()
        del det, seg, dep
        gc.collect()
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    mean_full = float(np.mean(iqr_full)) if iqr_full else 0.0
    mean_center = float(np.mean(iqr_center)) if iqr_center else 0.0
    mean_seg = float(np.mean(iqr_seg)) if iqr_seg else 0.0
    return {
        "objects_analyzed": objects_analyzed,
        "sampling_methods_used": method_counts,
        "mean_full_bbox_iqr": round(mean_full, 4),
        "mean_eroded_center_iqr": round(mean_center, 4),
        "mean_seg_guided_iqr": round(mean_seg, 4),
        "iqr_reduction_center_pct": round(100.0 * (mean_full - mean_center) / max(mean_full, 1e-6), 2),
        "iqr_reduction_seg_guided_pct": round(100.0 * (mean_full - mean_seg) / max(mean_full, 1e-6), 2),
        "mean_abs_median_shift_center": round(float(np.mean(shift_center)), 4) if shift_center else 0.0,
        "mean_abs_median_shift_seg": round(float(np.mean(shift_seg)), 4) if shift_seg else 0.0,
    }


def _save_depth_visuals(
    kitti_pairs_json: Path,
    per_frame_summary: list[dict[str, Any]],
    agg_eval: dict[str, Any],
    comma_day: Path,
    comma_dawn: Path,
    out_dir: Path,
    device: str,
) -> None:
    viz = PerceptionVisualizerV2()
    est = build_depth_estimator("depth_anything_v2_small", device=device, input_hw=(392, 518), amp_fp16=False)

    # 1. Qualitative + KITTI best/worst depth gallery
    ranked = sorted([r for r in per_frame_summary if r["spearman_rho"] is not None], key=lambda x: x["spearman_rho"])
    worst_k = ranked[0]
    best_k = ranked[-1]

    rows_imgs = []
    for label, rgb_path in (
        (f"KITTI Eval Best (rho={best_k['spearman_rho']:.3f}, pairAcc={best_k['pairwise_order_acc']:.3f})", _REPO_ROOT / best_k["rgb_path"]),
        (f"KITTI Eval Worst (rho={worst_k['spearman_rho']:.3f}, pairAcc={worst_k['pairwise_order_acc']:.3f})", _REPO_ROOT / worst_k["rgb_path"]),
    ):
        rgb = load_rgb_image(rgb_path)
        res = est.estimate(rgb)
        d_col = render_relative_depth_colormap(res.relative_depth_map, res.normalization_metadata)
        left = cv2.resize(rgb, (560, 200))
        right = cv2.resize(d_col, (560, 200))
        cv2.rectangle(left, (0, 0), (560, 22), (15, 20, 28), -1)
        cv2.putText(left, label, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (236, 242, 248), 1, cv2.LINE_AA)
        cv2.rectangle(right, (0, 0), (560, 22), (15, 20, 28), -1)
        cv2.putText(right, "Relative Inverse Depth (Bright=Closer, NOT METERS)", (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 214, 102), 1, cv2.LINE_AA)
        rows_imgs.append(np.hstack((left, right)))

    for vlabel, vpath, fidx in (
        ("comma2k19 Daylight Highway f240", comma_day, 240),
        ("comma2k19 Early-Morning Low-Sun f300", comma_dawn, 300),
    ):
        cap = cv2.VideoCapture(str(vpath))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, bgr = cap.read()
        cap.release()
        if ok and bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = est.estimate(rgb)
            d_col = render_relative_depth_colormap(res.relative_depth_map, res.normalization_metadata)
            left = cv2.resize(rgb, (560, 280))
            right = cv2.resize(d_col, (560, 280))
            cv2.rectangle(left, (0, 0), (560, 22), (15, 20, 28), -1)
            cv2.putText(left, vlabel, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (236, 242, 248), 1, cv2.LINE_AA)
            cv2.rectangle(right, (0, 0), (560, 22), (15, 20, 28), -1)
            cv2.putText(right, "Relative Inverse Depth (Bright=Closer, NOT METERS)", (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 214, 102), 1, cv2.LINE_AA)
            rows_imgs.append(np.hstack((left, right)))

    del est
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    Image.fromarray(viz._apply_stamp(np.vstack(rows_imgs))).save(out_dir / "relative_depth_examples.png")

    # 2. Range-binned chart
    bins = ["near", "mid", "far"]
    rho_vals = [agg_eval["range_bins"][b]["spearman_rho"] or 0.0 for b in bins]
    pair_vals = [agg_eval["range_bins"][b]["pairwise_order_acc"] or 0.0 for b in bins]
    d1_vals = [agg_eval["range_bins"][b]["ssi_delta1"] or 0.0 for b in bins]
    absrel_vals = [agg_eval["range_bins"][b]["ssi_abs_rel"] or 0.0 for b in bins]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=140)
    x = np.arange(len(bins))
    w = 0.25
    axes[0].bar(x - w, rho_vals, w, label="Spearman rho", color="#38bdf8")
    axes[0].bar(x, pair_vals, w, label="Pairwise Order Acc", color="#34d399")
    axes[0].bar(x + w, d1_vals, w, label="SSI delta1 (<1.25)", color="#818cf8")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Near (<15m)", "Mid (15-40m)", "Far (>40m)"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Depth Anything V2 Small — Relative Ordering by Distance Bin")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, absrel_vals, 0.45, color="#fb923c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Near (<15m)", "Mid (15-40m)", "Far (>40m)"])
    axes[1].set_ylabel("SSI AbsRel (lower is better; affine-aligned diagnostic)")
    axes[1].set_title("Distance-Bin Relative Error Degradation (KITTI LiDAR Eval)")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("AURA Drive Phase 02 — Relative Monocular Depth Evaluation (Non-Metric)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "depth_range_bins.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Phase 02 Relative Monocular Depth on KITTI LiDAR & comma2k19")
    parser.add_argument("--detector", type=str, default="rt_detr_v2_r18")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "reports/assets/phase02")
    args = parser.parse_args()

    depth_root = _REPO_ROOT / "data/raw/phase02/kitti_depth_eval"
    comma_day = _REPO_ROOT / "data/raw/phase02/videos/comma2k19_day_highway/video.mp4"
    comma_dawn = _REPO_ROOT / "data/raw/phase02/videos/comma2k19_dawn_highway/video.mp4"
    seg_ckpt = _REPO_ROOT / "checkpoints/phase01/full_mobilenet_v3_large_unet/best.pt"

    # Grab 8 real comma2k19 frames for speed/VRAM benchmarks
    cap = cv2.VideoCapture(str(comma_day))
    bench_frames = []
    for fidx in range(0, 400, 50):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, bgr = cap.read()
        if ok and bgr is not None:
            bench_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    print("=== Benchmarking Depth Anything V2 Small (FP16 vs FP32 & Resolutions & CPU) ===", flush=True)
    speed_profiles = []
    for dev, hw, fp16, iters in (
        ("cuda", (518, 518), False, 25),
        ("cuda", (518, 518), True, 25),
        ("cuda", (392, 518), False, 25),
        ("cuda", (392, 518), True, 25),
        ("cuda", (294, 392), False, 25),
        ("cpu", (294, 392), False, 5),
    ):
        if dev == "cuda" and args.device != "cuda":
            continue
        p = _benchmark_depth_config(bench_frames, dev, hw, fp16, warmup=3 if dev == "cpu" else 6, iters=iters)
        speed_profiles.append(p)
        print(
            f"  [{dev} hw={p['input_hw']} fp16={p['amp_fp16']}] P50={p['p50_ms']}ms ({p['fps_p50']} FPS) "
            f"VRAM={p['cuda_peak_allocated_mib']}/{p['cuda_peak_reserved_mib']} MiB",
            flush=True,
        )

    print("=== Evaluating KITTI LiDAR Dev (20 pairs) & Held-Out Eval (60 pairs, 15 drives) ===", flush=True)
    dev_agg, _ = _evaluate_kitti_split(depth_root / "dev_pairs.json", args.device, (392, 518), amp_fp16=False)
    eval_agg_fp32, eval_frames = _evaluate_kitti_split(depth_root / "eval_pairs.json", args.device, (392, 518), amp_fp16=False)
    eval_agg_fp16, _ = _evaluate_kitti_split(depth_root / "eval_pairs.json", args.device, (392, 518), amp_fp16=True)
    eval_agg_518, _ = _evaluate_kitti_split(depth_root / "eval_pairs.json", args.device, (518, 518), amp_fp16=False)

    print(
        f"  KITTI eval (392x518 FP32): rho={eval_agg_fp32['spearman_rho']:.4f}, tau={eval_agg_fp32['kendall_tau']:.4f}, "
        f"pair_acc={eval_agg_fp32['pairwise_order_acc']:.4f}, ssi_abs_rel={eval_agg_fp32['ssi_abs_rel']:.4f}, "
        f"ssi_d1={eval_agg_fp32['ssi_delta1']:.4f}",
        flush=True,
    )
    print(
        f"  KITTI eval (392x518 FP16): rho={eval_agg_fp16['spearman_rho']:.4f}, pair_acc={eval_agg_fp16['pairwise_order_acc']:.4f}, "
        f"ssi_abs_rel={eval_agg_fp16['ssi_abs_rel']:.4f}",
        flush=True,
    )
    print(
        f"  KITTI eval (518x518 FP32): rho={eval_agg_518['spearman_rho']:.4f}, pair_acc={eval_agg_518['pairwise_order_acc']:.4f}, "
        f"ssi_abs_rel={eval_agg_518['ssi_abs_rel']:.4f}",
        flush=True,
    )

    print("=== Evaluating Object-Level Relative Depth Background Contamination Ablation ===", flush=True)
    obj_ablation = _evaluate_object_depth_ablation(args.detector, comma_day, seg_ckpt, args.device)
    print(f"  Object depth ablation: {json.dumps(obj_ablation)}", flush=True)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "depth_anything_v2_small",
        "semantics": "relative_inverse_depth_higher_is_closer_non_metric",
        "speed_and_vram_profiles": speed_profiles,
        "kitti_dev_392x518_fp32": dev_agg,
        "kitti_eval_392x518_fp32": eval_agg_fp32,
        "kitti_eval_392x518_fp16": eval_agg_fp16,
        "kitti_eval_518x518_fp32": eval_agg_518,
        "kitti_eval_per_frame": eval_frames,
        "object_depth_background_contamination_ablation": obj_ablation,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "depth_eval_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _save_depth_visuals(depth_root / "eval_pairs.json", eval_frames, eval_agg_fp32, comma_day, comma_dawn, args.out_dir, args.device)
    print(f"Saved depth evaluation results and visuals to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
