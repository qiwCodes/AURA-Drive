"""AURA Drive — Phase 02 Object Detection & Traffic Light Evaluation Suite (Workstreams C & D).

Benchmarks all four candidate detectors (rf_detr_nano, rt_detr_v2_r18, rt_detr_r18,
ssdlite320_mobilenet_v3) on:
1. Held-out COCO val2017 road-relevant eval subset (180 imgs, 1,532 boxes, 8 classes)
   with brightness-stratified lighting conditions and small/medium/large object recall.
2. Independent Karlsruhe driving eval (KITTI Tracking seq 0000, 154 frames) so COCO
   scores are never conflated with driving-domain performance.
3. Independent LISA Traffic Lights eval (70 imgs, 124 boxes) measuring traffic-light
   localization AND honest experimental traffic-light state classification (with
   explicit UNKNOWN abstention reporting).
4. Synchronized RTX 2060 latency (P50/P95/P99) and CUDA peak allocated/reserved VRAM.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from math import ceil, floor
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

from inference.visualizer_v2 import PHASE02_STAMP, PerceptionVisualizerV2, draw_detections
from src.contracts import BoundingBoxXYXY, Detection, FramePacket, PerceptionFrame, TrafficLightState
from src.detection.adapters import build_detector
from src.detection.metrics import compute_detection_metrics
from src.detection.taxonomy import CANONICAL_ROAD_CLASSES, map_to_canonical
from src.detection.traffic_light import TrafficLightStateClassifier
from src.perception.comma10k import load_rgb_image

CANDIDATE_DETECTORS = ("rf_detr_nano", "rt_detr_v2_r18", "rt_detr_r18", "ssdlite320_mobilenet_v3")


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


def _load_coco_eval(split_json: Path, images_dir: Path) -> tuple[dict[int, Path], dict[int, list[dict[str, Any]]], dict[int, str]]:
    raw = json.loads(split_json.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in raw["categories"]}
    img_paths: dict[int, Path] = {}
    gt_by_img: dict[int, list[dict[str, Any]]] = {}
    conditions: dict[int, str] = {}
    for im in raw["images"]:
        iid = int(im["id"])
        p = images_dir / im["file_name"]
        img_paths[iid] = p
        gt_by_img[iid] = []
        rgb = load_rgb_image(p)
        luma = float(np.mean(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]))
        conditions[iid] = "low_light_dim" if luma < 90.0 else "daylight_bright"

    for ann in raw["annotations"]:
        iid = int(ann["image_id"])
        cname = map_to_canonical(cats[ann["category_id"]])
        if cname is None or iid not in gt_by_img:
            continue
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            continue
        gt_by_img[iid].append({
            "canonical_class": cname,
            "bbox": (float(x), float(y), float(x + w), float(y + h)),
            "iscrowd": bool(ann.get("iscrowd", 0)),
        })
    return img_paths, gt_by_img, conditions


def _load_kitti_driving_eval(ann_json: Path, frames_dir: Path) -> tuple[dict[int, Path], dict[int, list[dict[str, Any]]]]:
    raw = json.loads(ann_json.read_text(encoding="utf-8"))
    pngs = sorted(frames_dir.rglob("*.png"), key=lambda p: int(p.stem))
    img_paths = {int(p.stem): p for p in pngs}
    if not img_paths:
        raise FileNotFoundError(f"No KITTI frame PNGs found under {frames_dir}")
    expected_ids = list(range(min(img_paths), max(img_paths) + 1))
    if sorted(img_paths) != expected_ids:
        raise RuntimeError(f"Non-contiguous KITTI frame coverage under {frames_dir}: {len(img_paths)} vs {len(expected_ids)}")
    gt_by_frame: dict[int, list[dict[str, Any]]] = {idx: [] for idx in img_paths}
    kitti_eval_classes = ("car", "person", "bicycle")
    for row in raw["rows"]:
        fidx = int(row["frame"])
        if fidx not in gt_by_frame:
            continue
        x, y, w, h = float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])
        if w <= 0 or h <= 0:
            continue
        ignore = bool(row.get("ignore", False))
        raw_cls = str(row.get("class_name", row.get("category", "")))
        cname = map_to_canonical(raw_cls)
        if ignore:
            # Apply class-agnostic KITTI ignore / DontCare regions across evaluated classes
            target_classes = (cname,) if cname in kitti_eval_classes else kitti_eval_classes
            for tc in target_classes:
                gt_by_frame[fidx].append({
                    "canonical_class": tc,
                    "bbox": (x, y, x + w, y + h),
                    "iscrowd": True,
                })
            continue
        if cname is not None:
            gt_by_frame[fidx].append({
                "canonical_class": cname,
                "bbox": (x, y, x + w, y + h),
                "iscrowd": False,
            })
    return img_paths, gt_by_frame


def _benchmark_detector_speed_vram(
    detector_name: str,
    sample_frames: list[np.ndarray],
    device: str = "cuda",
    warmup: int = 8,
    iters: int = 40,
) -> dict[str, Any]:
    if device == "cuda" and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    det = build_detector(detector_name, device=device, conf_threshold=0.05)
    load_ms = (time.perf_counter() - t0) * 1000.0
    n_params = sum(p.numel() for p in det.model.parameters())

    # Warmup
    for i in range(warmup):
        _ = det.detect(sample_frames[i % len(sample_frames)], frame_id=i, timestamp=i * 0.05)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    latencies: list[float] = []
    t_wall0 = time.perf_counter()
    for i in range(iters):
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        ts = time.perf_counter()
        res = det.detect(sample_frames[i % len(sample_frames)], frame_id=i, timestamp=i * 0.05)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - ts) * 1000.0)
        assert res.validity_status.value == "valid", f"{detector_name} failed: {res.error_message}"
    wall_s = time.perf_counter() - t_wall0

    alloc = resv = total_gpu = None
    if device == "cuda" and torch.cuda.is_available():
        alloc = round(torch.cuda.max_memory_allocated() / 1024**2, 2)
        resv = round(torch.cuda.max_memory_reserved() / 1024**2, 2)
        total_gpu = _query_total_gpu_used_mib()

    arr = np.asarray(latencies, dtype=np.float64)
    del det
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "detector": detector_name,
        "parameters": int(n_params),
        "load_ms": round(load_ms, 2),
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "fps_p50": round(1000.0 / max(float(np.percentile(arr, 50)), 1e-6), 2),
        "fps_wall": round(iters / max(wall_s, 1e-6), 2),
        "cuda_peak_allocated_mib": alloc,
        "cuda_peak_reserved_mib": resv,
        "total_gpu_used_mib": total_gpu,
    }


def _evaluate_lisa_traffic_lights(
    detector_name: str,
    lisa_manifest: Path,
    device: str = "cuda",
    conf_threshold: float = 0.25,
) -> dict[str, Any]:
    samples = json.loads(lisa_manifest.read_text(encoding="utf-8"))
    tl_clf = TrafficLightStateClassifier()
    det = build_detector(detector_name, device=device, conf_threshold=0.05, traffic_light_classifier=tl_clf)

    preds_by_img: dict[int, list[Detection]] = {}
    gt_by_img: dict[int, list[dict[str, Any]]] = {}

    gt_crop_total = 0
    gt_crop_known = 0
    gt_crop_correct = 0
    gt_crop_reasons: Counter[str] = Counter()
    gt_crop_confusion: Counter[str] = Counter()

    e2e_matched_tp = 0
    e2e_known = 0
    e2e_correct = 0
    e2e_reasons: Counter[str] = Counter()

    for idx, row in enumerate(samples):
        img_rgb = load_rgb_image(_REPO_ROOT / row["image_path"])
        h, w = img_rgb.shape[:2]
        res = det.detect(img_rgb, frame_id=idx, timestamp=float(idx))
        tl_preds = [d for d in res.detections if d.canonical_class == "traffic_light"]
        preds_by_img[idx] = tl_preds

        gt_rows = []
        for b in row["boxes"]:
            x1 = max(0.0, (b["xc"] - b["w"] / 2.0) * w)
            y1 = max(0.0, (b["yc"] - b["h"] / 2.0) * h)
            x2 = min(float(w), (b["xc"] + b["w"] / 2.0) * w)
            y2 = min(float(h), (b["yc"] + b["h"] / 2.0) * h)
            if x2 <= x1 or y2 <= y1:
                continue
            gt_state = b["canonical_state"].lower()
            gt_rows.append({"canonical_class": "traffic_light", "bbox": (x1, y1, x2, y2), "state": gt_state})

            # Evaluate classifier directly on GT crops
            crop = img_rgb[floor(y1):ceil(y2), floor(x1):ceil(x2)]
            assess = tl_clf.classify(crop)
            gt_crop_total += 1
            gt_crop_reasons[assess.reason] += 1
            gt_crop_confusion[f"{gt_state}->{assess.state.value}"] += 1
            if assess.state != TrafficLightState.UNKNOWN:
                gt_crop_known += 1
                if assess.state.value == gt_state:
                    gt_crop_correct += 1

        gt_by_img[idx] = gt_rows

        # End-to-end matched TP state evaluation at conf >= conf_threshold, IoU >= 0.30
        op_preds = [d for d in tl_preds if d.confidence >= conf_threshold]
        used = set()
        for d in op_preds:
            best_iou, best_j = 0.0, -1
            for j, g in enumerate(gt_rows):
                if j in used:
                    continue
                iou = d.bbox.iou(BoundingBoxXYXY(*g["bbox"]))
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j >= 0 and best_iou >= 0.30:
                used.add(best_j)
                e2e_matched_tp += 1
                assess = d.traffic_light
                if assess is not None:
                    e2e_reasons[assess.reason] += 1
                    if assess.state != TrafficLightState.UNKNOWN:
                        e2e_known += 1
                        if assess.state.value == gt_rows[best_j]["state"]:
                            e2e_correct += 1

    loc_metrics = compute_detection_metrics(
        preds_by_img,
        gt_by_img,
        classes=("traffic_light",),
        conf_threshold=conf_threshold,
        iou_threshold=0.50,
    )
    loc_metrics_iou30 = compute_detection_metrics(
        preds_by_img,
        gt_by_img,
        classes=("traffic_light",),
        conf_threshold=conf_threshold,
        iou_threshold=0.30,
    )
    del det
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "detector": detector_name,
        "images": len(samples),
        "gt_traffic_lights": gt_crop_total,
        "localization_iou50": loc_metrics["per_class"]["traffic_light"],
        "localization_iou30": {
            "precision": loc_metrics_iou30["precision"],
            "recall": loc_metrics_iou30["recall"],
            "f1": loc_metrics_iou30["f1"],
            "tp": loc_metrics_iou30["tp"],
            "fp": loc_metrics_iou30["fp"],
            "fn": loc_metrics_iou30["fn"],
        },
        "state_on_gt_crops": {
            "total": gt_crop_total,
            "answered_non_unknown": gt_crop_known,
            "correct_among_answered": gt_crop_correct,
            "precision_when_answered": round(gt_crop_correct / gt_crop_known, 4) if gt_crop_known else 0.0,
            "overall_recall": round(gt_crop_correct / gt_crop_total, 4) if gt_crop_total else 0.0,
            "unknown_abstention_rate": round((gt_crop_total - gt_crop_known) / gt_crop_total, 4) if gt_crop_total else 0.0,
            "reasons": dict(gt_crop_reasons),
            "confusion": dict(gt_crop_confusion),
        },
        "state_end_to_end_tp_crops": {
            "matched_tp": e2e_matched_tp,
            "answered_non_unknown": e2e_known,
            "correct_among_answered": e2e_correct,
            "precision_when_answered": round(e2e_correct / e2e_known, 4) if e2e_known else 0.0,
            "overall_end_to_end_state_recall": round(e2e_correct / gt_crop_total, 4) if gt_crop_total else 0.0,
            "unknown_abstention_rate_on_tp": round((e2e_matched_tp - e2e_known) / e2e_matched_tp, 4) if e2e_matched_tp else 0.0,
            "reasons": dict(e2e_reasons),
        },
    }


def _save_comparison_chart(results: dict[str, Any], out_path: Path) -> None:
    names = list(results["candidates"].keys())
    coco_map50 = [results["candidates"][n]["coco_eval"]["map50"] for n in names]
    coco_map = [results["candidates"][n]["coco_eval"]["map50_95"] for n in names]
    small_rec = [results["candidates"][n]["coco_eval"]["by_size"]["small"]["recall"] for n in names]
    kitti_map50 = [results["candidates"][n]["kitti_driving_eval"]["map50"] for n in names]
    fps = [results["candidates"][n]["speed_vram"]["fps_p50"] for n in names]
    vram = [results["candidates"][n]["speed_vram"]["cuda_peak_reserved_mib"] or 0.0 for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)
    x = np.arange(len(names))
    w = 0.25
    axes[0].bar(x - w, coco_map50, w, label="COCO AP50", color="#38bdf8")
    axes[0].bar(x, coco_map, w, label="COCO AP50:95", color="#818cf8")
    axes[0].bar(x + w, kitti_map50, w, label="KITTI Driving AP50", color="#34d399")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=18, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Detection Quality (COCO vs KITTI Driving)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, small_rec, 0.5, color="#fb923c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=18, ha="right", fontsize=8)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Small-Object Recall (<32x32 px, COCO)")
    axes[1].grid(axis="y", alpha=0.3)

    ax2 = axes[2]
    b1 = ax2.bar(x - 0.18, fps, 0.35, label="FPS (P50)", color="#22c55e")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=18, ha="right", fontsize=8)
    ax2.set_ylabel("FPS (RTX 2060 FP16)")
    ax2.set_title("Speed & Peak Reserved VRAM")
    ax2.grid(axis="y", alpha=0.3)
    ax2b = ax2.twinx()
    b2 = ax2b.bar(x + 0.18, vram, 0.35, label="VRAM Resv (MiB)", color="#f43f5e", alpha=0.8)
    ax2b.set_ylabel("CUDA Reserved (MiB)")
    lines = [b1, b2]
    ax2.legend(lines, ["FPS (P50)", "VRAM Resv (MiB)"], fontsize=8, loc="upper left")

    fig.suptitle("AURA Drive Phase 02 — Candidate Object Detector Head-to-Head Comparison", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _save_detection_gallery(
    primary_detector: str,
    coco_img_paths: dict[int, Path],
    kitti_img_paths: dict[int, Path],
    comma_video_path: Path,
    out_path: Path,
    device: str = "cuda",
) -> None:
    tl_clf = TrafficLightStateClassifier()
    det = build_detector(primary_detector, device=device, conf_threshold=0.30, traffic_light_classifier=tl_clf)
    viz = PerceptionVisualizerV2()

    panels: list[np.ndarray] = []
    # 2 COCO frames, 2 KITTI frames, 2 comma2k19 continuous frames
    coco_keys = sorted(coco_img_paths.keys())
    kitti_keys = sorted(kitti_img_paths.keys())
    sources: list[tuple[str, np.ndarray]] = [
        ("COCO Road Eval #1", load_rgb_image(coco_img_paths[coco_keys[10]])),
        ("COCO Road Eval #2", load_rgb_image(coco_img_paths[coco_keys[45]])),
        ("KITTI Driving seq0000 f020", load_rgb_image(kitti_img_paths[kitti_keys[20]])),
        ("KITTI Driving seq0000 f090", load_rgb_image(kitti_img_paths[kitti_keys[90]])),
    ]
    cap = cv2.VideoCapture(str(comma_video_path))
    try:
        for f_idx, lbl in ((120, "comma2k19 Day f120"), (650, "comma2k19 Day f650")):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                sources.append((lbl, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()

    tile_w, tile_h = 480, 320
    for title, img in sources[:6]:
        res = det.detect(img, frame_id=0, timestamp=0.0)
        canvas = draw_detections(img.copy(), res.detections)
        resized = cv2.resize(canvas, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(resized, (0, 0), (tile_w, 24), (15, 20, 28), -1)
        cv2.putText(resized, f"{title} | {primary_detector} ({len(res.detections)} dets)", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (236, 242, 248), 1, cv2.LINE_AA)
        panels.append(resized)

    del det
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    row1 = np.hstack(panels[:3])
    row2 = np.hstack(panels[3:6])
    grid = viz._apply_stamp(np.vstack((row1, row2)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Phase 02 candidate object detectors & traffic light recognition")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--conf-threshold", type=float, default=0.30)
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "reports/assets/phase02")
    args = parser.parse_args()

    coco_root = _REPO_ROOT / "data/raw/phase02/coco_road_eval"
    kitti_root = _REPO_ROOT / "data/raw/phase02/kitti_tracking"
    lisa_root = _REPO_ROOT / "data/raw/phase02/lisa_tl_eval"
    comma_vid = _REPO_ROOT / "data/raw/phase02/videos/comma2k19_day_highway/video.mp4"

    coco_dev_paths, coco_dev_gt, coco_dev_conds = _load_coco_eval(coco_root / "dev_annotations.json", coco_root / "images")
    kitti_dev_paths, kitti_dev_gt = _load_kitti_driving_eval(kitti_root / "dev_0014_annotations.json", kitti_root / "seq_0014_frames")
    coco_paths, coco_gt, coco_conds = _load_coco_eval(coco_root / "eval_annotations.json", coco_root / "images")
    kitti_paths, kitti_gt = _load_kitti_driving_eval(kitti_root / "eval_0000_annotations.json", kitti_root / "seq_0000_frames")

    # Grab 10 real comma2k19 frames for realistic 874x1164 speed/VRAM benchmarking
    cap = cv2.VideoCapture(str(comma_vid))
    bench_frames: list[np.ndarray] = []
    try:
        for f_idx in range(0, 500, 50):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                bench_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    candidates_out: dict[str, Any] = {}
    for name in CANDIDATE_DETECTORS:
        print(f"=== Benchmarking & Evaluating Detector: {name} ===", flush=True)
        speed_vram = _benchmark_detector_speed_vram(name, bench_frames, device=args.device)
        print(f"  Speed/VRAM: P50={speed_vram['p50_ms']}ms ({speed_vram['fps_p50']} FPS), VRAM={speed_vram['cuda_peak_allocated_mib']}/{speed_vram['cuda_peak_reserved_mib']} MiB", flush=True)

        det = build_detector(name, device=args.device, conf_threshold=0.05)

        # 0. Model-selection DEV splits (strictly separated from final holdout eval!)
        coco_dev_preds = {iid: det.detect(load_rgb_image(p), frame_id=iid, timestamp=0.0).detections for iid, p in coco_dev_paths.items()}
        coco_dev_metrics = compute_detection_metrics(
            coco_dev_preds,
            coco_dev_gt,
            classes=CANONICAL_ROAD_CLASSES,
            conf_threshold=args.conf_threshold,
            iou_threshold=0.50,
            image_conditions=coco_dev_conds,
        )
        kitti_dev_preds = {fidx: det.detect(load_rgb_image(p), frame_id=fidx, timestamp=fidx * 0.1).detections for fidx, p in kitti_dev_paths.items()}
        kitti_dev_metrics = compute_detection_metrics(
            kitti_dev_preds,
            kitti_dev_gt,
            classes=("car", "person", "bicycle"),
            conf_threshold=args.conf_threshold,
            iou_threshold=0.50,
        )

        # 1. Held-out COCO road eval (180 imgs)
        coco_preds: dict[int, list[Detection]] = {}
        for iid, p in coco_paths.items():
            res = det.detect(load_rgb_image(p), frame_id=iid, timestamp=0.0)
            coco_preds[iid] = res.detections
        coco_metrics = compute_detection_metrics(
            coco_preds,
            coco_gt,
            classes=CANONICAL_ROAD_CLASSES,
            conf_threshold=args.conf_threshold,
            iou_threshold=0.50,
            image_conditions=coco_conds,
        )

        # 2. Held-out KITTI driving eval (seq 0000, 154 frames)
        kitti_preds: dict[int, list[Detection]] = {}
        for fidx, p in kitti_paths.items():
            res = det.detect(load_rgb_image(p), frame_id=fidx, timestamp=fidx * 0.1)
            kitti_preds[fidx] = res.detections
        kitti_metrics = compute_detection_metrics(
            kitti_preds,
            kitti_gt,
            classes=("car", "person", "bicycle"),
            conf_threshold=args.conf_threshold,
            iou_threshold=0.50,
        )

        del det
        gc.collect()
        if args.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        candidates_out[name] = {
            "speed_vram": speed_vram,
            "coco_dev": coco_dev_metrics,
            "kitti_driving_dev": kitti_dev_metrics,
            "coco_eval": coco_metrics,
            "kitti_driving_eval": kitti_metrics,
        }
        print(
            f"  DEV -> COCO mAP50:95={coco_dev_metrics['map50_95']:.4f}, small_rec={coco_dev_metrics['by_size']['small']['recall']:.4f}, "
            f"KITTI-0014 mAP50={kitti_dev_metrics['map50']:.4f} | "
            f"HOLDOUT -> COCO mAP50={coco_metrics['map50']:.4f}, mAP50:95={coco_metrics['map50_95']:.4f}, "
            f"KITTI-0000 mAP50={kitti_metrics['map50']:.4f}",
            flush=True,
        )

    # Select primary detector STRICTLY from DEV splits + speed/VRAM (never touching eval holdout!)
    scored = []
    for name, d in candidates_out.items():
        score = (
            0.35 * d["coco_dev"]["map50_95"]
            + 0.30 * d["kitti_driving_dev"]["map50"]
            + 0.20 * d["coco_dev"]["by_size"]["small"]["recall"]
            + 0.15 * min(1.0, d["speed_vram"]["fps_p50"] / 40.0)
        )
        scored.append((score, name))
    scored.sort(reverse=True)
    primary_detector = scored[0][1]
    print(f"=== Selected Primary Detector (from DEV splits): {primary_detector} (scores={[(n, round(s, 4)) for s, n in scored]}) ===", flush=True)

    # 3. Traffic Light Localization & State Feasibility Evaluation on LISA holdout (primary + runner-up)
    lisa_results = {}
    for name in (primary_detector, scored[1][1]):
        lisa_results[name] = _evaluate_lisa_traffic_lights(
            name, lisa_root / "eval_samples.json", device=args.device, conf_threshold=args.conf_threshold
        )
        print(
            f"  LISA TL [{name}]: loc_IoU50_R={lisa_results[name]['localization_iou50']['recall']:.4f}, "
            f"loc_IoU30_R={lisa_results[name]['localization_iou30']['recall']:.4f}, "
            f"GT_crop_prec={lisa_results[name]['state_on_gt_crops']['precision_when_answered']:.4f}, "
            f"E2E_state_rec={lisa_results[name]['state_end_to_end_tp_crops']['overall_end_to_end_state_recall']:.4f}",
            flush=True,
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "operating_conf_threshold": args.conf_threshold,
        "selection_basis": "dev_splits_only (COCO dev 60 imgs + KITTI dev seq 0014 + comma2k19 speed/VRAM)",
        "selection_ranking": [{"detector": n, "composite_dev_score": round(s, 4)} for s, n in scored],
        "selected_primary_detector": primary_detector,
        "candidates": candidates_out,
        "lisa_traffic_light_eval": lisa_results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "detection_eval_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _save_comparison_chart(payload, args.out_dir / "detection_model_comparison.png")
    _save_detection_gallery(primary_detector, coco_paths, kitti_paths, comma_vid, args.out_dir / "detection_examples.png", device=args.device)
    print(f"Saved detection evaluation results and visuals to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
