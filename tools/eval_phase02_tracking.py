"""AURA Drive — Phase 02 Multi-Object Tracking Evaluation Suite (Workstream E).

Evaluates ByteTrack vs. clean-room KalmanIoU (SORT-style fallback) on:
1. Independent Karlsruhe German driving sequences with full real-world tracking GT:
   - KITTI Tracking dev sequence 0014 (106 frames @ 10 Hz, 17 tracks)
   - KITTI Tracking held-out eval sequence 0000 (154 frames @ 10 Hz, 15 tracks: cars, vans, cyclists, pedestrians)
   Reports exact CLEAR MOT (MOTA, MOTP, ID switches, fragmentations, MT/PT/ML, false tracks,
   occlusion recovery), Identity (IDF1, IDP, IDR), and HOTA (HOTA, DetA, AssA).
2. Stress tests on KITTI seq 0000:
   - Intermittent detector dropout (every 3rd frame scheduled `predict_only()` coasting)
   - Explicit verification of OBSERVED vs PREDICTED counts and zero cross-stream ID leakage.
3. Continuous 60-second MIT comma2k19 real-road tracking diagnostics (track count, lifetime,
   fragmentation indicators, visual tracking montage & demo video snippets — explicitly
   distinguished as unlabeled continuous video diagnostics rather than GT benchmark scores).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import replace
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

from inference.visualizer_v2 import PerceptionVisualizerV2, draw_tracks
from src.contracts import ObservationStatus, TrackingResult
from src.detection.adapters import build_detector
from src.detection.taxonomy import map_to_canonical
from src.perception.comma10k import load_rgb_image
from src.tracking import build_tracker, compute_tracking_metrics


def _load_kitti_gt(ann_json: Path) -> dict[int, list[dict[str, Any]]]:
    raw = json.loads(ann_json.read_text(encoding="utf-8"))
    gt_by_frame: dict[int, list[dict[str, Any]]] = {}
    for row in raw["rows"]:
        fidx = int(row["frame"])
        gt_by_frame.setdefault(fidx, [])
        x, y, w, h = float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])
        if w <= 0 or h <= 0:
            continue
        if bool(row.get("ignore", False)):
            gt_by_frame[fidx].append({"bbox": (x, y, x + w, y + h), "ignore": True})
            continue
        cname = map_to_canonical(str(row.get("class_name", row.get("category", ""))))
        if cname is None:
            continue
        gt_by_frame[fidx].append({
            "track_id": int(row["track_id"]),
            "canonical_class": cname,
            "bbox": (x, y, x + w, y + h),
            "ignore": False,
        })
    return gt_by_frame


def _run_detector_on_frames(
    detector_name: str, frames_dir: Path, device: str, fps: float = 10.0, conf_threshold: float = 0.10
) -> tuple[list[Path], dict[int, list[Any]], tuple[int, int]]:
    pngs = sorted(frames_dir.rglob("*.png"), key=lambda p: int(p.stem))
    if not pngs:
        raise FileNotFoundError(f"No KITTI tracking frames found under {frames_dir}")
    frame_ids = [int(p.stem) for p in pngs]
    expected = list(range(min(frame_ids), max(frame_ids) + 1))
    if frame_ids != expected:
        raise RuntimeError(f"Non-contiguous KITTI tracking frame IDs under {frames_dir}: {len(frame_ids)} vs {len(expected)}")
    det = build_detector(detector_name, device=device, conf_threshold=conf_threshold)
    dets_by_frame: dict[int, list[Any]] = {}
    img_hw = (0, 0)
    try:
        for fid, fp in zip(frame_ids, pngs):
            rgb = load_rgb_image(fp)
            img_hw = rgb.shape[:2]
            res = det.detect(rgb, frame_id=fid, timestamp=fid / fps)
            # Filter to KITTI-evaluated road-user classes (car, person, bicycle)
            dets_by_frame[fid] = [
                d for d in res.detections if d.canonical_class in {"car", "truck", "bus", "person", "bicycle", "motorcycle"}
            ]
    finally:
        del det
        gc.collect()
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return pngs, dets_by_frame, img_hw


def _eval_tracker_on_sequence(
    tracker_name: str,
    dets_by_frame: dict[int, list[Any]],
    gt_by_frame: dict[int, list[dict[str, Any]]],
    image_hw: tuple[int, int],
    stream_id: str,
    fps: float = 10.0,
    detect_stride: int = 1,
    high_thresh: float = 0.45,
    low_thresh: float = 0.10,
    min_hits: int = 2,
    include_predicted: bool = True,
    allowed_classes: set[str] | None = None,
) -> tuple[dict[str, Any], dict[int, TrackingResult]]:
    kwargs: dict[str, Any] = {
        "high_thresh": high_thresh,
        "init_thresh": high_thresh,
        "iou_threshold": 0.25,
        "class_aware": True,
        "min_hits": min_hits,
        "max_lost_frames": 15,
        "max_lost_seconds": 2.0,
        "default_fps": fps,
        "include_tentative": False,
        "include_predicted": include_predicted,
    }
    if tracker_name == "bytetrack":
        kwargs["low_thresh"] = low_thresh
    tracker = build_tracker(tracker_name, **kwargs)

    preds_by_frame: dict[int, TrackingResult] = {}
    filtered_gt: dict[int, list[dict[str, Any]]] = {}
    update_ms: list[float] = []
    obs_total = 0
    pred_total = 0

    for fidx in sorted(dets_by_frame.keys()):
        ts = fidx / fps
        frame_dets = dets_by_frame[fidx]
        if allowed_classes is not None:
            frame_dets = [d for d in frame_dets if d.canonical_class in allowed_classes]
            filtered_gt[fidx] = [
                g for g in gt_by_frame.get(fidx, []) if g.get("ignore", False) or g.get("canonical_class") in allowed_classes
            ]
        else:
            filtered_gt[fidx] = gt_by_frame.get(fidx, [])

        if fidx % detect_stride == 0:
            res = tracker.update(frame_dets, frame_id=fidx, timestamp=ts, stream_id=stream_id, image_hw=image_hw)
        else:
            res = tracker.predict_only(frame_id=fidx, timestamp=ts, stream_id=stream_id, image_hw=image_hw)
        preds_by_frame[fidx] = res
        update_ms.append(res.update_ms)
        obs_total += res.observed_track_count
        pred_total += res.predicted_track_count

    metrics = compute_tracking_metrics(preds_by_frame, filtered_gt, iou_threshold=0.50, class_aware=True)
    # Remove bulky per-alpha dict from summary top-level (keep compact rounded copy)
    hota_alphas = {f"{k:.2f}": {mk: round(mv, 4) for mk, mv in v.items()} for k, v in metrics.pop("hota_by_alpha").items()}
    summary = {
        "tracker": tracker_name,
        "stream_id": stream_id,
        "frames": len(dets_by_frame),
        "detect_stride": detect_stride,
        "mean_update_ms": round(float(np.mean(update_ms)), 3),
        "p95_update_ms": round(float(np.percentile(update_ms, 95)), 3),
        "observed_track_instances": obs_total,
        "predicted_track_instances": pred_total,
        "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()},
        "hota_by_alpha": hota_alphas,
    }
    return summary, preds_by_frame


def _save_tracking_visuals(
    pngs: list[Path],
    bt_preds: dict[int, TrackingResult],
    eval_summary: dict[str, Any],
    out_dir: Path,
) -> None:
    viz = PerceptionVisualizerV2()
    # 1. Montage of 6 frames showing persistent track IDs & trails across KITTI seq 0000
    picks = [15, 40, 65, 90, 115, 140]
    tiles = []
    for fidx in picks:
        if fidx >= len(pngs):
            continue
        rgb = load_rgb_image(pngs[fidx])
        res = bt_preds[fidx]
        drawn = draw_tracks(rgb.copy(), res.active_tracks, draw_trails=True)
        resized = cv2.resize(drawn, (620, 210), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(resized, (0, 0), (620, 22), (15, 20, 28), -1)
        cv2.putText(
            resized,
            f"KITTI seq0000 f={fidx:03d} (t={fidx*0.1:.1f}s) | ByteTrack: {res.observed_track_count} OBS / {res.predicted_track_count} PRED",
            (8, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (236, 242, 248),
            1,
            cv2.LINE_AA,
        )
        tiles.append(resized)
    grid = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])))
    Image.fromarray(viz._apply_stamp(grid)).save(out_dir / "tracking_examples_kitti0000.png")

    # 2. Bar chart comparing ByteTrack vs KalmanIoU vs Strided ByteTrack on KITTI seq 0000
    labels = ["ByteTrack\n(every frame)", "KalmanIoU\n(every frame)", "ByteTrack\n(stride=2 coast)", "ByteTrack\n(stride=3 coast)"]
    keys = ["bytetrack_stride1", "kalman_iou_stride1", "bytetrack_stride2", "bytetrack_stride3"]
    mota = [eval_summary["eval_seq0000"][k]["metrics"]["mota"] for k in keys]
    idf1 = [eval_summary["eval_seq0000"][k]["metrics"]["idf1"] for k in keys]
    hota = [eval_summary["eval_seq0000"][k]["metrics"]["hota"] for k in keys]
    idsw = [eval_summary["eval_seq0000"][k]["metrics"]["id_switches"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=140)
    x = np.arange(len(labels))
    w = 0.25
    axes[0].bar(x - w, mota, w, label="MOTA", color="#38bdf8")
    axes[0].bar(x, idf1, w, label="IDF1", color="#34d399")
    axes[0].bar(x + w, hota, w, label="HOTA", color="#818cf8")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylim(min(0.0, min(mota) - 0.1), 1.0)
    axes[0].set_title("KITTI seq0000 Tracking Quality (ByteTrack vs Fallback & Strided)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, idsw, 0.45, color="#fb923c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("ID Switches (lower is better)")
    axes[1].set_title("Identity Stability (ID Switches on KITTI seq0000)")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("AURA Drive Phase 02 — Multi-Object Tracking Evaluation", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "tracking_comparison.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Phase 02 multi-object trackers on KITTI Tracking & comma2k19")
    parser.add_argument("--detector", type=str, default="rt_detr_v2_r18")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "reports/assets/phase02")
    args = parser.parse_args()

    kitti_root = _REPO_ROOT / "data/raw/phase02/kitti_tracking"
    results: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "detector": args.detector,
        "device": args.device,
    }

    # 1. Dev sequence 0014 (all classes + car-only dev tuning)
    print(f"=== Running {args.detector} on KITTI dev seq 0014 ===", flush=True)
    _, dev_dets, dev_hw = _run_detector_on_frames(args.detector, kitti_root / "seq_0014_frames", args.device)
    dev_gt = _load_kitti_gt(kitti_root / "dev_0014_annotations.json")
    dev_bt, _ = _eval_tracker_on_sequence("bytetrack", dev_dets, dev_gt, dev_hw, "kitti_0014")
    dev_sort, _ = _eval_tracker_on_sequence("kalman_iou", dev_dets, dev_gt, dev_hw, "kitti_0014")
    dev_bt_car, _ = _eval_tracker_on_sequence(
        "bytetrack", dev_dets, dev_gt, dev_hw, "kitti_0014_car",
        high_thresh=0.60, low_thresh=0.20, min_hits=3, include_predicted=False, allowed_classes={"car"},
    )
    dev_sort_car, _ = _eval_tracker_on_sequence(
        "kalman_iou", dev_dets, dev_gt, dev_hw, "kitti_0014_car",
        high_thresh=0.60, low_thresh=0.20, min_hits=3, include_predicted=False, allowed_classes={"car"},
    )
    results["dev_seq0014"] = {
        "bytetrack_stride1": dev_bt,
        "kalman_iou_stride1": dev_sort,
        "bytetrack_car_tuned": dev_bt_car,
        "kalman_iou_car_tuned": dev_sort_car,
    }
    print(f"  dev0014 ByteTrack (all, 0.45): MOTA={dev_bt['metrics']['mota']:.4f}, IDF1={dev_bt['metrics']['idf1']:.4f}, HOTA={dev_bt['metrics']['hota']:.4f}, IDSW={dev_bt['metrics']['id_switches']}", flush=True)
    print(f"  dev0014 ByteTrack (car, 0.60): MOTA={dev_bt_car['metrics']['mota']:.4f}, IDF1={dev_bt_car['metrics']['idf1']:.4f}, HOTA={dev_bt_car['metrics']['hota']:.4f}, IDSW={dev_bt_car['metrics']['id_switches']}", flush=True)
    print(f"  dev0014 KalmanIoU (car, 0.60): MOTA={dev_sort_car['metrics']['mota']:.4f}, IDF1={dev_sort_car['metrics']['idf1']:.4f}, HOTA={dev_sort_car['metrics']['hota']:.4f}, IDSW={dev_sort_car['metrics']['id_switches']}", flush=True)

    # 2. Held-out eval sequence 0000
    print(f"=== Running {args.detector} on KITTI held-out eval seq 0000 ===", flush=True)
    eval_pngs, eval_dets, eval_hw = _run_detector_on_frames(args.detector, kitti_root / "seq_0000_frames", args.device)
    eval_gt = _load_kitti_gt(kitti_root / "eval_0000_annotations.json")
    ev_bt1, bt_preds = _eval_tracker_on_sequence("bytetrack", eval_dets, eval_gt, eval_hw, "kitti_0000", detect_stride=1)
    ev_sort1, _ = _eval_tracker_on_sequence("kalman_iou", eval_dets, eval_gt, eval_hw, "kitti_0000", detect_stride=1)
    ev_bt2, _ = _eval_tracker_on_sequence("bytetrack", eval_dets, eval_gt, eval_hw, "kitti_0000", detect_stride=2)
    ev_bt3, _ = _eval_tracker_on_sequence("bytetrack", eval_dets, eval_gt, eval_hw, "kitti_0000", detect_stride=3)
    ev_bt_car, _ = _eval_tracker_on_sequence(
        "bytetrack", eval_dets, eval_gt, eval_hw, "kitti_0000_car",
        detect_stride=1, high_thresh=0.60, low_thresh=0.20, min_hits=3, include_predicted=False, allowed_classes={"car"},
    )
    ev_sort_car, _ = _eval_tracker_on_sequence(
        "kalman_iou", eval_dets, eval_gt, eval_hw, "kitti_0000_car",
        detect_stride=1, high_thresh=0.60, low_thresh=0.20, min_hits=3, include_predicted=False, allowed_classes={"car"},
    )
    ev_bt_car_s2, _ = _eval_tracker_on_sequence(
        "bytetrack", eval_dets, eval_gt, eval_hw, "kitti_0000_car_s2",
        detect_stride=2, high_thresh=0.60, low_thresh=0.20, min_hits=3, include_predicted=True, allowed_classes={"car"},
    )
    results["eval_seq0000"] = {
        "bytetrack_stride1": ev_bt1,
        "kalman_iou_stride1": ev_sort1,
        "bytetrack_stride2": ev_bt2,
        "bytetrack_stride3": ev_bt3,
        "bytetrack_car_tuned": ev_bt_car,
        "kalman_iou_car_tuned": ev_sort_car,
        "bytetrack_car_stride2": ev_bt_car_s2,
    }
    for k, v in results["eval_seq0000"].items():
        m = v["metrics"]
        print(
            f"  eval0000 {k}: MOTA={m['mota']:.4f}, IDF1={m['idf1']:.4f}, HOTA={m['hota']:.4f}, "
            f"IDSW={m['id_switches']}, FRAG={m['fragmentations']}, FP_tracks={m['false_tracks']}, "
            f"OBS={v['observed_track_instances']}, PRED={v['predicted_track_instances']}",
            flush=True,
        )

    # 3. Verify zero cross-stream track ID leakage on two consecutive streams
    tr = build_tracker("bytetrack", high_thresh=0.45, low_thresh=0.10, min_hits=1)
    r_a = tr.update(eval_dets[0], frame_id=0, timestamp=0.0, stream_id="clip_A", image_hw=eval_hw)
    clip_b_dets = [replace(d, frame_id=0, timestamp=0.0) for d in eval_dets[1]]
    r_b = tr.update(clip_b_dets, frame_id=0, timestamp=0.0, stream_id="clip_B", image_hw=eval_hw)
    clip_b_ids = [t.track_id for t in r_b.active_tracks]
    results["cross_stream_isolation_check"] = {
        "clip_A_track_ids": [t.track_id for t in r_a.active_tracks],
        "clip_B_track_ids_after_switch": clip_b_ids,
        "reset_to_id_1_verified": (not clip_b_ids) or (min(clip_b_ids) == 1),
    }

    # 4. Unlabeled continuous comma2k19 60s tracking stability diagnostics (explicitly NOT GT benchmark)
    print(f"=== Running unlabeled continuous tracking diagnostics on comma2k19 (300 frames) ===", flush=True)
    comma_vid = _REPO_ROOT / "data/raw/phase02/videos/comma2k19_day_highway/video.mp4"
    det = build_detector(args.detector, device=args.device, conf_threshold=0.10)
    bt_comma = build_tracker("bytetrack", high_thresh=0.45, low_thresh=0.10, min_hits=2, max_lost_frames=20, max_lost_seconds=1.5, default_fps=20.0)
    cap = cv2.VideoCapture(str(comma_vid))
    track_lifetimes: dict[int, int] = {}
    active_counts: list[int] = []
    obs_c = pred_c = 0
    try:
        for fidx in range(300):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            dres = det.detect(rgb, frame_id=fidx, timestamp=fidx / 20.0)
            tres = bt_comma.update(dres.detections, frame_id=fidx, timestamp=fidx / 20.0, stream_id="comma2k19_day", image_hw=rgb.shape[:2])
            active_counts.append(len(tres.active_tracks))
            obs_c += tres.observed_track_count
            pred_c += tres.predicted_track_count
            for trk in tres.active_tracks:
                track_lifetimes[trk.track_id] = max(track_lifetimes.get(trk.track_id, 0), trk.age_frames)
    finally:
        cap.release()
        del det
        gc.collect()
        if args.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    lifetimes = list(track_lifetimes.values())
    results["comma2k19_unlabeled_continuous_diagnostics"] = {
        "note": "Unlabeled real-road diagnostic only (no GT identities); NOT a formal MOT benchmark.",
        "frames_evaluated": len(active_counts),
        "unique_confirmed_tracks": len(lifetimes),
        "mean_active_tracks_per_frame": round(float(np.mean(active_counts)), 2) if active_counts else 0.0,
        "median_track_age_frames": round(float(np.median(lifetimes)), 1) if lifetimes else 0.0,
        "max_track_age_frames": int(max(lifetimes)) if lifetimes else 0,
        "observed_instances": obs_c,
        "predicted_coasted_instances": pred_c,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "tracking_eval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _save_tracking_visuals(eval_pngs, bt_preds, results, args.out_dir)
    print(f"Saved tracking evaluation results and visuals to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
