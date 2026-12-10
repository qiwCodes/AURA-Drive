"""Phase 07 Workstreams A & B — Compatibility Audit, Model Export, Cold/Warm Benchmarks & Preregistered Parity Gates.

Evaluates all 3 frozen Phase 01–02 models (MobileNetV3-Large U-Net, RT-DETRv2-R18, Depth Anything V2 Small)
across:
  - Frozen PyTorch baseline (untouched Phase 01–02 adapters)
  - Optimized PyTorch (AMP FP16 + channels_last + shared GPU RGB)
  - ONNX Runtime CUDA (FP32, CUDAExecutionProvider, IOBinding, disable_cpu_ep_fallback)
  - TensorRT FP16 (native TRT 10.7 FP16 on dedicated non-default CUDA stream)
  - Explicit CPU fallback (diagnostics & compatibility verification)

All task-level parity gates are loaded directly from `configs/phase07_preregistration.yaml`.
Frozen checkpoints and historical Phase 01–06 results remain completely untouched.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.segmentation_fast import FastSegmentationAdapter
from simulation.core.closed_loop import ClosedLoopSimulator
from simulation.scenarios.loader import scenario_from_dict
from simulation.sensors.virtual_camera import PerspectiveVirtualCamera, VirtualCameraConfig
from src.contracts.simulation import ExecutionPolicy, SimulationMode
from src.depth.depth_anything import DepthAnythingV2Adapter
from src.detection.adapters import build_detector
from src.inference_backends import (
    InferenceBackendKind,
    audit_inference_environment,
    build_model_backend,
    export_all_phase07_models,
)
from src.inference_backends.exporters import DEFAULT_EXPORT_DIR
from src.inference_backends.backends import upload_rgb
from src.perception.comma10k import ROAD_CLASS_NAMES, decode_mask_rgb, load_rgb_image
from src.tracking.bytetrack import ByteTrackTracker

ASSETS_DIR = REPO_ROOT / "reports/assets/phase07"
PREREG_PATH = REPO_ROOT / "configs/phase07_preregistration.yaml"


def parity_selected_backends() -> tuple[InferenceBackendKind, InferenceBackendKind, InferenceBackendKind]:
    from tools.phase07r_promotion import load_validated_selection

    try:
        selected = load_validated_selection()
        return tuple(InferenceBackendKind(selected[role]) for role in ("segmentation", "detection", "depth"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, AssertionError, ImportError) as exc:
        print(f"Backend promotion evidence unavailable or invalid: {exc}. Using frozen backends.", file=sys.stderr)
        frozen = InferenceBackendKind.PYTORCH_FROZEN_BASELINE
        return frozen, frozen, frozen


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _percentiles(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _box_iou_matrix(boxes_a: list[tuple[float, float, float, float]], boxes_b: list[tuple[float, float, float, float]]) -> np.ndarray:
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def _greedy_match(boxes_a: list[tuple[float, float, float, float]], boxes_b: list[tuple[float, float, float, float]], iou_thr: float = 0.30) -> list[tuple[int, int, float]]:
    mat = _box_iou_matrix(boxes_a, boxes_b)
    pairs: list[tuple[float, int, int]] = []
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] >= iou_thr:
                pairs.append((float(mat[i, j]), i, j))
    pairs.sort(reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    matched: list[tuple[int, int, float]] = []
    for iou, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            matched.append((i, j, iou))
    return matched


def _load_comma10k_val_subset(count: int = 60) -> list[dict[str, Any]]:
    split_path = REPO_ROOT / "data/processed/splits/val.json"
    data_root = REPO_ROOT / "data/raw/comma10k"
    entries = sorted(json.loads(split_path.read_text(encoding="utf-8")), key=lambda e: e["filename"])
    indices = np.linspace(0, len(entries) - 1, count, dtype=int)
    samples: list[dict[str, Any]] = []
    for idx in indices:
        entry = entries[int(idx)]
        img = load_rgb_image(data_root / entry["image_relpath"])
        mask_rgb = load_rgb_image(data_root / entry["mask_relpath"])
        mask_ids, _ = decode_mask_rgb(mask_rgb, allow_driver_class=False)
        samples.append({"filename": entry["filename"], "rgb": img, "gt_mask": mask_ids})
    return samples


def _load_kitti_dev_0014(count: int = 60) -> list[dict[str, Any]]:
    seq_dir = REPO_ROOT / "data/raw/phase02/kitti_tracking/seq_0014_frames/0014"
    ann_path = REPO_ROOT / "data/raw/phase02/kitti_tracking/dev_0014_annotations.json"
    ann_doc = json.loads(ann_path.read_text(encoding="utf-8"))
    by_frame: dict[int, list[tuple[float, float, float, float]]] = {}
    for row in ann_doc.get("rows", []):
        if row.get("ignore"):
            continue
        fidx = int(row["frame"])
        x, y, w, h = float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])
        if w > 1.0 and h > 1.0:
            by_frame.setdefault(fidx, []).append((x, y, x + w, y + h))
    frames: list[dict[str, Any]] = []
    for i in range(count):
        fpath = seq_dir / f"{i:06d}.png"
        bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing KITTI 0014 frame: {fpath}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append({"frame_id": i, "timestamp": round(i * 0.1, 4), "rgb": rgb, "gt_boxes": by_frame.get(i, [])})
    return frames


def _load_virtual_camera_parity_suite(prereg: dict[str, Any]) -> list[dict[str, Any]]:
    vc_cfg = prereg["pinned_parity_inputs"]["virtual_camera_parity_suite"]
    raw_manifest = json.loads((REPO_ROOT / vc_cfg["manifest"]).read_text(encoding="utf-8"))
    spec_map = {item["scenario_id"]: scenario_from_dict(item) for item in raw_manifest["scenarios"]}
    seed = int(vc_cfg["seed"])
    runs: list[tuple[str, str]] = [(sid, "daylight") for sid in vc_cfg["scenarios"]]
    for ov in vc_cfg["lighting_overrides"]:
        runs.append((str(ov["scenario_id"]), str(ov["lighting"])))

    dataset: list[dict[str, Any]] = []
    fid = 0
    for sid, lighting in runs:
        spec = spec_map[sid]
        sim = ClosedLoopSimulator(
            spec,
            simulation_mode=SimulationMode.SIM_ORACLE,
            execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
            seed=seed,
        )
        cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset=lighting))
        step_res = sim.reset(seed)
        while True:
            if sim.step_index % 5 == 0:
                snap = getattr(step_res, "snapshot", step_res)
                cam_frame, gt = cam.render(
                    road=sim.road,
                    ego_x_m=snap.ego_true.x_m,
                    ego_y_m=snap.ego_true.y_m,
                    ego_yaw_rad=snap.ego_true.yaw_rad,
                    actors=sim._actor_states(snap.sim_time_sec),
                    frame_id=fid,
                    timestamp_sec=snap.sim_time_sec,
                )
                gt_boxes = [
                    tuple(float(v) for v in obj.bbox_xyxy)
                    for obj in gt.object_annotations
                    if obj.canonical_class != "barrier" and obj.visibility_ratio >= 0.20
                ]
                dataset.append({
                    "tag": f"{sid}__{lighting}",
                    "frame_id": fid,
                    "timestamp": float(snap.sim_time_sec),
                    "rgb": cam_frame.rgb_image,
                    "gt_mask": gt.semantic_mask_5class,
                    "gt_boxes": gt_boxes,
                    "is_empty_gt": len(gt_boxes) == 0,
                })
                fid += 1
            if sim.is_finished:
                break
            step_res = sim.step()
    return dataset


def _compute_seg_confusion(preds: list[np.ndarray], gts: list[np.ndarray], num_classes: int = 5) -> np.ndarray:
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    for pred, gt in zip(preds, gts, strict=True):
        valid = (gt >= 0) & (gt < num_classes)
        if not np.any(valid):
            continue
        idx = gt[valid].astype(np.int64) * num_classes + pred[valid].astype(np.int64)
        conf += np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return conf


def _ious_from_confusion(conf: np.ndarray) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    valid_vals: list[float] = []
    for c, name in enumerate(ROAD_CLASS_NAMES):
        tp = int(conf[c, c])
        fp = int(conf[:, c].sum() - tp)
        fn = int(conf[c, :].sum() - tp)
        denom = tp + fp + fn
        if denom == 0:
            out[name] = None
        else:
            val = tp / denom
            out[name] = round(val, 6)
            valid_vals.append(val)
    out["miou"] = round(float(np.mean(valid_vals)) if valid_vals else 0.0, 6)
    return out


def _boundary_mask(mask: np.ndarray, class_ids: tuple[int, ...]) -> np.ndarray:
    bin_m = np.isin(mask, class_ids).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    return (cv2.dilate(bin_m, kernel) - cv2.erode(bin_m, kernel)) > 0


def _reset_cuda_stats() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _cuda_mem_mib() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"allocated_mib": 0.0, "reserved_mib": 0.0, "peak_allocated_mib": 0.0, "peak_reserved_mib": 0.0}
    return {
        "allocated_mib": round(torch.cuda.memory_allocated() / (1024**2), 3),
        "reserved_mib": round(torch.cuda.memory_reserved() / (1024**2), 3),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 3),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 3),
    }


def _benchmark_single_model(role: str, backend_name: str, sample_rgb: np.ndarray, *, export_dir: Path, warm_iters: int = 40) -> dict[str, Any]:
    _reset_cuda_stats()
    t_init0 = perf_counter()
    use_shared_gpu = False
    if backend_name == "frozen_phase01_02_baseline":
        if role == "segmentation":
            adapter = FastSegmentationAdapter(device="cuda", amp_fp16=True)
        elif role == "detection":
            adapter = build_detector("rt_detr_v2_r18", device="cuda", amp_fp16=True)
        else:
            adapter = DepthAnythingV2Adapter(device="cuda", amp_fp16=True)
        prov = {
            "backend_kind": "frozen_phase01_02_baseline",
            "actual_provider": "PyTorch CUDA (Frozen Phase 01-02 Adapter)",
            "precision": "amp_fp16",
            "is_gpu_accelerated": True,
        }
    else:
        kind = InferenceBackendKind(backend_name)
        device = "cpu" if kind == InferenceBackendKind.CPU_FALLBACK else "cuda"
        adapter = build_model_backend(role, kind, export_dir=export_dir, device=device, allow_cpu_fallback=False)
        prov = adapter.provenance.to_dict()
        use_shared_gpu = kind in {
            InferenceBackendKind.PYTORCH_OPTIMIZED,
            InferenceBackendKind.ONNXRUNTIME_CUDA,
            InferenceBackendKind.TENSORRT_FP16,
        }
    init_ms = (perf_counter() - t_init0) * 1000.0

    def _run_one(fid: int) -> Any:
        if use_shared_gpu:
            gpu_rgb = upload_rgb(sample_rgb, torch.device("cuda"))
            return adapter.predict_from_gpu_rgb(gpu_rgb, sample_rgb.shape[:2], fid, fid * 0.1, image_rgb=sample_rgb)
        if role == "segmentation":
            return adapter.predict_frame(sample_rgb, fid, fid * 0.1)
        if role == "detection":
            return adapter.detect(sample_rgb, fid, fid * 0.1)
        return adapter.estimate(sample_rgb, fid, fid * 0.1)

    t_cold0 = perf_counter()
    first = _run_one(0)
    if torch.cuda.is_available() and prov.get("is_gpu_accelerated"):
        torch.cuda.synchronize()
    first_frame_ms = (perf_counter() - t_cold0) * 1000.0

    iters = 5 if backend_name == "cpu_fallback" else warm_iters
    warmup = 1 if backend_name == "cpu_fallback" else 8
    for i in range(warmup):
        _run_one(i + 1)
    if torch.cuda.is_available() and prov.get("is_gpu_accelerated"):
        torch.cuda.synchronize()

    latencies: list[float] = []
    for i in range(iters):
        t0 = perf_counter()
        _run_one(100 + i)
        if torch.cuda.is_available() and prov.get("is_gpu_accelerated"):
            torch.cuda.synchronize()
        latencies.append((perf_counter() - t0) * 1000.0)

    mem = _cuda_mem_mib()
    if hasattr(adapter, "close"):
        adapter.close()
    del adapter
    _reset_cuda_stats()

    stats = _percentiles(latencies)
    return {
        "role": role,
        "backend": backend_name,
        "provenance": prov,
        "validity_status": first.validity_status.value,
        "cold_init_ms": round(init_ms, 3),
        "cold_first_frame_ms": round(first_frame_ms, 3),
        "cold_total_ms": round(init_ms + first_frame_ms, 3),
        "warm_latency_ms": stats,
        "warm_model_only_fps": round(1000.0 / stats["mean"], 3) if stats["mean"] > 0 else 0.0,
        "cuda_memory_mib": mem,
    }


def _eval_segmentation_parity(
    backends: list[str],
    comma_samples: list[dict[str, Any]],
    vc_samples: list[dict[str, Any]],
    gates: dict[str, Any],
    export_dir: Path,
) -> dict[str, Any]:
    results_by_backend: dict[str, dict[str, Any]] = {}
    baseline_masks_comma: list[np.ndarray] = []
    baseline_masks_vc: list[np.ndarray] = []
    baseline_comma_ious: dict[str, float | None] = {}
    baseline_vc_ious: dict[str, float | None] = {}
    baseline_mycar_fp_vc: float = 0.0

    for bname in ["frozen_phase01_02_baseline"] + backends:
        _reset_cuda_stats()
        if bname == "frozen_phase01_02_baseline":
            adapter = FastSegmentationAdapter(device="cuda", amp_fp16=True)
            use_gpu = False
        else:
            kind = InferenceBackendKind(bname)
            adapter = build_model_backend("segmentation", kind, export_dir=export_dir, device="cuda", allow_cpu_fallback=False)
            use_gpu = True

        def _pred_all(samples: list[dict[str, Any]]) -> tuple[list[np.ndarray], int]:
            masks: list[np.ndarray] = []
            non_finite = 0
            for idx, s in enumerate(samples):
                rgb = s["rgb"]
                if use_gpu:
                    res = adapter.predict_from_gpu_rgb(upload_rgb(rgb, torch.device("cuda")), rgb.shape[:2], idx, idx * 0.1)
                else:
                    res = adapter.predict_frame(rgb, idx, idx * 0.1)
                if res.class_mask is None or res.validity_status.value != "valid":
                    non_finite += 1
                    masks.append(np.full(rgb.shape[:2], 2, dtype=np.uint8))
                else:
                    masks.append(res.class_mask)
            return masks, non_finite

        comma_preds, nf_c = _pred_all(comma_samples)
        vc_preds, nf_v = _pred_all(vc_samples)
        if hasattr(adapter, "close"):
            adapter.close()
        del adapter
        _reset_cuda_stats()

        comma_ious = _ious_from_confusion(_compute_seg_confusion(comma_preds, [s["gt_mask"] for s in comma_samples]))
        vc_ious = _ious_from_confusion(_compute_seg_confusion(vc_preds, [s["gt_mask"] for s in vc_samples]))
        # my_car FP area % on virtual camera (where GT has ZERO my_car pixels)
        vc_mycar_fp_pct = float(np.mean([np.mean(m == 4) * 100.0 for m in vc_preds]))

        if bname == "frozen_phase01_02_baseline":
            baseline_masks_comma = comma_preds
            baseline_masks_vc = vc_preds
            baseline_comma_ious = comma_ious
            baseline_vc_ious = vc_ious
            baseline_mycar_fp_vc = vc_mycar_fp_pct
            results_by_backend[bname] = {
                "comma10k_val_ious": comma_ious,
                "virtual_camera_ious": vc_ious,
                "virtual_camera_my_car_fp_area_pct": round(vc_mycar_fp_pct, 4),
                "non_finite_count": nf_c + nf_v,
                "is_baseline": True,
            }
            continue

        pix_agree_comma = float(np.mean([np.mean(p == b) for p, b in zip(comma_preds, baseline_masks_comma, strict=True)]))
        pix_agree_vc = float(np.mean([np.mean(p == b) for p, b in zip(vc_preds, baseline_masks_vc, strict=True)]))
        # Road/lane boundary IoU vs baseline
        bnd_ious: list[float] = []
        for p, b in zip(comma_preds + vc_preds, baseline_masks_comma + baseline_masks_vc, strict=True):
            bp = _boundary_mask(p, (0, 1))
            bb = _boundary_mask(b, (0, 1))
            union = int(np.count_nonzero(bp | bb))
            if union > 0:
                bnd_ious.append(int(np.count_nonzero(bp & bb)) / union)

        miou_drop_comma = round(float((baseline_comma_ious["miou"] or 0.0) - (comma_ious["miou"] or 0.0)), 6)
        miou_drop_vc = round(float((baseline_vc_ious["miou"] or 0.0) - (vc_ious["miou"] or 0.0)), 6)
        road_drop_comma = round(float((baseline_comma_ious["road"] or 0.0) - (comma_ious["road"] or 0.0)), 6)
        road_drop_vc = round(float((baseline_vc_ious["road"] or 0.0) - (vc_ious["road"] or 0.0)), 6)
        lane_drop_comma = round(float((baseline_comma_ious["lane_markings"] or 0.0) - (comma_ious["lane_markings"] or 0.0)), 6)
        lane_drop_vc = round(float((baseline_vc_ious["lane_markings"] or 0.0) - (vc_ious["lane_markings"] or 0.0)), 6)
        rare_drops = []
        for reference, candidate in ((baseline_comma_ious, comma_ious), (baseline_vc_ious, vc_ious)):
            for cname in ("lane_markings", "movable", "my_car"):
                if reference[cname] is not None and candidate[cname] is not None:
                    rare_drops.append(float(reference[cname]) - float(candidate[cname]))
        max_rare_drop = round(max(rare_drops) if rare_drops else 0.0, 6)
        mycar_fp_inc_pp = round(vc_mycar_fp_pct - baseline_mycar_fp_vc, 4)

        checks = {
            "max_miou_drop": max(miou_drop_comma, miou_drop_vc) <= float(gates["max_miou_drop"]),
            "max_road_iou_drop": max(road_drop_comma, road_drop_vc) <= float(gates["max_road_iou_drop"]),
            "max_lane_iou_drop": max(lane_drop_comma, lane_drop_vc) <= float(gates["max_lane_iou_drop"]),
            "max_rare_class_iou_drop": max_rare_drop <= float(gates["max_rare_class_iou_drop"]),
            "min_pixel_agreement": min(pix_agree_comma, pix_agree_vc) >= float(gates["min_pixel_agreement"]),
            "max_my_car_fp_area_increase_pp": mycar_fp_inc_pp <= float(gates["max_my_car_fp_area_increase_pp"]),
            "max_non_finite_outputs": (nf_c + nf_v) <= int(gates["max_non_finite_outputs"]),
        }
        results_by_backend[bname] = {
            "comma10k_val_ious": comma_ious,
            "virtual_camera_ious": vc_ious,
            "virtual_camera_my_car_fp_area_pct": round(vc_mycar_fp_pct, 4),
            "pixel_agreement_comma10k": round(pix_agree_comma, 6),
            "pixel_agreement_virtual_camera": round(pix_agree_vc, 6),
            "road_lane_boundary_iou_vs_baseline": round(float(np.mean(bnd_ious)) if bnd_ious else 1.0, 6),
            "miou_drop_comma10k": miou_drop_comma,
            "miou_drop_virtual_camera": miou_drop_vc,
            "road_iou_drop_max": max(road_drop_comma, road_drop_vc),
            "lane_iou_drop_max": max(lane_drop_comma, lane_drop_vc),
            "rare_class_iou_drop_max": max_rare_drop,
            "my_car_fp_area_increase_pp": mycar_fp_inc_pp,
            "non_finite_count": nf_c + nf_v,
            "gate_checks": checks,
            "all_gates_passed": all(checks.values()),
        }
    return results_by_backend


def _eval_detection_parity(
    backends: list[str],
    kitti_samples: list[dict[str, Any]],
    vc_samples: list[dict[str, Any]],
    gates: dict[str, Any],
    export_dir: Path,
) -> dict[str, Any]:
    results_by_backend: dict[str, dict[str, Any]] = {}
    base_kitti_dets: list[list[Any]] = []
    base_vc_dets: list[list[Any]] = []
    base_metrics: dict[str, Any] = {}

    for bname in ["frozen_phase01_02_baseline"] + backends:
        _reset_cuda_stats()
        if bname == "frozen_phase01_02_baseline":
            adapter = build_detector("rt_detr_v2_r18", device="cuda", amp_fp16=True)
            use_gpu = False
        else:
            kind = InferenceBackendKind(bname)
            adapter = build_model_backend("detection", kind, export_dir=export_dir, device="cuda", allow_cpu_fallback=False)
            use_gpu = True

        def _run_suite(samples: list[dict[str, Any]], stream_name: str) -> tuple[list[list[Any]], dict[str, Any]]:
            tracker = ByteTrackTracker(default_fps=10.0)
            all_dets: list[list[Any]] = []
            tp = fp = fn = empty_fp = nf = 0
            unique_tracks: set[int] = set()
            for idx, s in enumerate(samples):
                rgb = s["rgb"]
                if use_gpu:
                    res = adapter.predict_from_gpu_rgb(upload_rgb(rgb, torch.device("cuda")), rgb.shape[:2], idx, idx * 0.1, image_rgb=rgb)
                else:
                    res = adapter.detect(rgb, idx, idx * 0.1)
                if res.validity_status.value != "valid":
                    nf += 1
                    dets = []
                else:
                    dets = list(res.detections)
                all_dets.append(dets)
                tr = tracker.update(dets, idx, idx * 0.1, stream_name, rgb.shape[:2])
                for t in tr.active_tracks:
                    unique_tracks.add(t.track_id)
                pred_boxes = [d.bbox.as_tuple() for d in dets]
                gt_boxes = s["gt_boxes"]
                matched = _greedy_match(pred_boxes, gt_boxes, iou_thr=0.30)
                tp += len(matched)
                frame_fp = len(pred_boxes) - len(matched)
                fp += frame_fp
                fn += len(gt_boxes) - len(matched)
                if len(gt_boxes) == 0:
                    empty_fp += frame_fp
            prec = tp / (tp + fp) if (tp + fp) else 1.0
            rec = tp / (tp + fn) if (tp + fn) else 1.0
            return all_dets, {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "empty_scene_fp": empty_fp,
                "unique_track_ids": len(unique_tracks),
                "non_finite_count": nf,
            }

        k_dets, k_met = _run_suite(kitti_samples, f"kitti_{bname}")
        v_dets, v_met = _run_suite(vc_samples, f"vc_{bname}")
        if hasattr(adapter, "close"):
            adapter.close()
        del adapter
        _reset_cuda_stats()

        if bname == "frozen_phase01_02_baseline":
            base_kitti_dets = k_dets
            base_vc_dets = v_dets
            base_metrics = {"kitti": k_met, "vc": v_met}
            results_by_backend[bname] = {"kitti_0014": k_met, "virtual_camera": v_met, "is_baseline": True}
            continue

        matched_ious: list[float] = []
        conf_shifts: list[float] = []
        missed_vs_base = 0
        total_base_boxes = 0
        for dets, bdets in zip(k_dets + v_dets, base_kitti_dets + base_vc_dets, strict=True):
            total_base_boxes += len(bdets)
            p_boxes = [d.bbox.as_tuple() for d in dets]
            b_boxes = [d.bbox.as_tuple() for d in bdets]
            m = _greedy_match(p_boxes, b_boxes, iou_thr=0.30)
            missed_vs_base += len(b_boxes) - len(m)
            for i, j, iou in m:
                matched_ious.append(iou)
                conf_shifts.append(abs(float(dets[i].confidence) - float(bdets[j].confidence)))

        prec_drop = max(base_metrics["kitti"]["precision"] - k_met["precision"], base_metrics["vc"]["precision"] - v_met["precision"])
        rec_drop = max(base_metrics["kitti"]["recall"] - k_met["recall"], base_metrics["vc"]["recall"] - v_met["recall"])
        mean_iou = float(np.mean(matched_ious)) if matched_ious else 1.0
        mean_conf_shift = float(np.mean(conf_shifts)) if conf_shifts else 0.0
        empty_fp_inc = (k_met["empty_scene_fp"] + v_met["empty_scene_fp"]) - (base_metrics["kitti"]["empty_scene_fp"] + base_metrics["vc"]["empty_scene_fp"])
        nf_total = k_met["non_finite_count"] + v_met["non_finite_count"]

        checks = {
            "max_precision_drop": prec_drop <= float(gates["max_precision_drop"]),
            "max_recall_drop": rec_drop <= float(gates["max_recall_drop"]),
            "min_matched_box_mean_iou": mean_iou >= float(gates["min_matched_box_mean_iou"]),
            "max_mean_confidence_shift": mean_conf_shift <= float(gates["max_mean_confidence_shift"]),
            "max_empty_scene_fp_increase": empty_fp_inc <= int(gates["max_empty_scene_fp_increase"]),
            "max_non_finite_outputs": nf_total <= int(gates["max_non_finite_outputs"]),
        }
        results_by_backend[bname] = {
            "kitti_0014": k_met,
            "virtual_camera": v_met,
            "precision_drop_max": round(prec_drop, 6),
            "recall_drop_max": round(rec_drop, 6),
            "matched_box_mean_iou_vs_baseline": round(mean_iou, 6),
            "mean_confidence_shift_vs_baseline": round(mean_conf_shift, 6),
            "missed_detections_vs_baseline": missed_vs_base,
            "total_baseline_boxes": total_base_boxes,
            "empty_scene_fp_increase": empty_fp_inc,
            "non_finite_count": nf_total,
            "gate_checks": checks,
            "all_gates_passed": all(checks.values()),
        }
    return results_by_backend


def _eval_depth_parity(
    backends: list[str],
    kitti_samples: list[dict[str, Any]],
    vc_samples: list[dict[str, Any]],
    gates: dict[str, Any],
    export_dir: Path,
) -> dict[str, Any]:
    results_by_backend: dict[str, dict[str, Any]] = {}
    base_maps_k: list[np.ndarray] = []
    base_maps_v: list[np.ndarray] = []
    base_temp_jitter: float = 0.0

    def _norm_depth(d: np.ndarray) -> np.ndarray:
        lo, hi = float(np.percentile(d, 2)), float(np.percentile(d, 98))
        return np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    def _temporal_jitter(maps: list[np.ndarray], samples: list[dict[str, Any]]) -> float:
        diffs = [float(np.mean(np.abs(_norm_depth(b) - _norm_depth(a))))
                 for idx, (a, b) in enumerate(zip(maps[:-1], maps[1:], strict=True))
                 if samples[idx].get("tag") == samples[idx + 1].get("tag")]
        return float(np.mean(diffs)) if diffs else 0.0

    for bname in ["frozen_phase01_02_baseline"] + backends:
        _reset_cuda_stats()
        if bname == "frozen_phase01_02_baseline":
            adapter = DepthAnythingV2Adapter(device="cuda", amp_fp16=True)
            use_gpu = False
        else:
            kind = InferenceBackendKind(bname)
            adapter = build_model_backend("depth", kind, export_dir=export_dir, device="cuda", allow_cpu_fallback=False)
            use_gpu = True

        def _pred_depth(samples: list[dict[str, Any]]) -> tuple[list[np.ndarray], int]:
            out: list[np.ndarray] = []
            nf = 0
            for idx, s in enumerate(samples):
                rgb = s["rgb"]
                if use_gpu:
                    res = adapter.predict_from_gpu_rgb(upload_rgb(rgb, torch.device("cuda")), rgb.shape[:2], idx, idx * 0.1)
                else:
                    res = adapter.estimate(rgb, idx, idx * 0.1)
                dmap = res.relative_depth_map
                if dmap is None or res.validity_status.value != "valid" or not np.isfinite(dmap).all():
                    nf += 1
                    out.append(np.zeros(rgb.shape[:2], dtype=np.float32))
                else:
                    out.append(dmap.astype(np.float32, copy=False))
            return out, nf

        k_maps, nf_k = _pred_depth(kitti_samples)
        v_maps, nf_v = _pred_depth(vc_samples)
        if hasattr(adapter, "close"):
            adapter.close()
        del adapter
        _reset_cuda_stats()

        jitter = 0.5 * (_temporal_jitter(k_maps, kitti_samples) + _temporal_jitter(v_maps, vc_samples))
        if bname == "frozen_phase01_02_baseline":
            base_maps_k = k_maps
            base_maps_v = v_maps
            base_temp_jitter = jitter
            results_by_backend[bname] = {
                "metric_interpretation": "STRICTLY_RELATIVE_NON_METRIC",
                "temporal_jitter_norm_l1": round(jitter, 6),
                "non_finite_count": nf_k + nf_v,
                "is_baseline": True,
            }
            continue

        spearmans: list[float] = []
        pair_agrees: list[float] = []
        rng = np.random.default_rng(707)
        for pm, bm in zip(k_maps + v_maps, base_maps_k + base_maps_v, strict=True):
            # Stride-sample ~4,000 pixels for fast exact Spearman rank correlation
            p_sub = pm[::6, ::6].ravel()
            b_sub = bm[::6, ::6].ravel()
            rho = float(spearmanr(p_sub, b_sub).statistic) if np.ptp(p_sub) and np.ptp(b_sub) else 0.0
            spearmans.append(rho)
            # 500 random pixel pairs ordering agreement
            n = p_sub.size
            ia = rng.integers(0, n, size=500)
            ib = rng.integers(0, n, size=500)
            diff_b = b_sub[ia] - b_sub[ib]
            valid_p = np.abs(diff_b) > 1e-4
            if np.any(valid_p):
                agree = np.mean((p_sub[ia][valid_p] > p_sub[ib][valid_p]) == (b_sub[ia][valid_p] > b_sub[ib][valid_p]))
                pair_agrees.append(float(agree))

        mean_rho = float(np.mean(spearmans)) if spearmans else 0.0
        min_rho = float(np.min(spearmans)) if spearmans else 0.0
        mean_pair = float(np.mean(pair_agrees)) if pair_agrees else 0.0
        temp_deg_pct = ((jitter - base_temp_jitter) / max(base_temp_jitter, 1e-6)) * 100.0
        nf_total = nf_k + nf_v

        checks = {
            "min_spearman_rank_corr": mean_rho >= float(gates["min_spearman_rank_corr"]),
            "min_pairwise_ordering_agreement": mean_pair >= float(gates["min_pairwise_ordering_agreement"]),
            "max_temporal_stability_degradation_pct": temp_deg_pct <= float(gates["max_temporal_stability_degradation_pct"]),
            "max_non_finite_outputs": nf_total <= int(gates["max_non_finite_outputs"]),
        }
        results_by_backend[bname] = {
            "metric_interpretation": "STRICTLY_RELATIVE_NON_METRIC",
            "spearman_rank_corr_mean": round(mean_rho, 6),
            "spearman_rank_corr_min": round(min_rho, 6),
            "pairwise_ordering_agreement": round(mean_pair, 6),
            "temporal_jitter_norm_l1": round(jitter, 6),
            "temporal_stability_degradation_pct": round(temp_deg_pct, 4),
            "non_finite_count": nf_total,
            "gate_checks": checks,
            "all_gates_passed": all(checks.values()),
        }
    return results_by_backend


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 07 Workstreams A & B Audit, Export, Benchmark & Parity Suite")
    parser.add_argument("--skip-export", action="store_true", help="Reuse existing exports in checkpoints/phase07/exports")
    parser.add_argument("--build-trt-fp32", action="store_true", default=True, help="Also build TensorRT FP32 engines for FP32 vs FP16 comparison")
    args = parser.parse_args()

    prereg = yaml.safe_load(PREREG_PATH.read_text(encoding="utf-8"))
    export_dir = DEFAULT_EXPORT_DIR

    if not args.skip_export:
        print("[Workstream A] Auditing RTX 2060 / CUDA / ORT / TensorRT runtime compatibility...")
        compat = audit_inference_environment(run_live_smoke=True)
        compat["generated_utc"] = datetime.now(UTC).isoformat()
        _write_json(ASSETS_DIR / "workstream_a_compatibility_audit.json", compat)
        print(f"  CUDA={compat['pytorch']['cuda_version']} ORT={compat['onnxruntime']['version']} TRT={compat['tensorrt']['version']}")
        print("[Workstream B] Exporting all 3 frozen models to ONNX + TensorRT FP16 (+ FP32 comparison)...")
        export_manifest = export_all_phase07_models(export_dir, build_trt_fp16=True, build_trt_fp32=args.build_trt_fp32)
        export_manifest["generated_utc"] = datetime.now(UTC).isoformat()
        _write_json(ASSETS_DIR / "workstream_b_export_manifest.json", export_manifest)
    else:
        export_manifest = json.loads((export_dir / "export_manifest.json").read_text(encoding="utf-8"))

    for rec in export_manifest["records"]:
        sz_mb = rec["artifact_size_bytes"] / (1024**2)
        print(f"  Export {rec['model_id']} [{rec['export_format']}]: success={rec['success']} size={sz_mb:.2f} MiB dur={rec['export_duration_sec']:.2f}s ops={rec['operator_count']}")

    print("[Workstream B] Loading preregistered datasets, including the full virtual camera sequences...")
    comma_samples = _load_comma10k_val_subset(60)
    kitti_samples = _load_kitti_dev_0014(60)
    vc_samples = _load_virtual_camera_parity_suite(prereg)
    print(f"  Loaded: comma10k={len(comma_samples)}, kitti0014={len(kitti_samples)}, virtual_cam={len(vc_samples)}")

    sample_640x480 = vc_samples[0]["rgb"]
    print("[Workstream B] Benchmarking cold-start, warm latency & CUDA VRAM per model and backend (640x480)...")
    bench_backends = [
        "frozen_phase01_02_baseline",
        InferenceBackendKind.PYTORCH_OPTIMIZED.value,
        InferenceBackendKind.ONNXRUNTIME_CUDA.value,
        InferenceBackendKind.TENSORRT_FP16.value,
        InferenceBackendKind.CPU_FALLBACK.value,
    ]
    benchmarks: dict[str, list[dict[str, Any]]] = {}
    for role in ("segmentation", "detection", "depth"):
        benchmarks[role] = []
        for bname in bench_backends:
            row = _benchmark_single_model(role, bname, sample_640x480, export_dir=export_dir, warm_iters=40)
            benchmarks[role].append(row)
            print(f"  Bench {role:12s} | {bname:28s} | warm={row['warm_latency_ms']['mean']:7.2f} ms (P95={row['warm_latency_ms']['p95']:6.2f}) | FPS={row['warm_model_only_fps']:6.1f} | VRAM_peak={row['cuda_memory_mib']['peak_reserved_mib']:6.1f} MiB")

    _write_json(ASSETS_DIR / "workstream_b_model_benchmarks.json", {
        "schema_version": "7.0.0-workstream-b-benchmarks",
        "generated_utc": datetime.now(UTC).isoformat(),
        "input_resolution_hw": list(sample_640x480.shape[:2]),
        "benchmarks": benchmarks,
    })

    print("[Workstream B] Evaluating preregistered task-level parity gates on all accelerated GPU backends...")
    gpu_backends = [
        InferenceBackendKind.PYTORCH_OPTIMIZED.value,
        InferenceBackendKind.ONNXRUNTIME_CUDA.value,
        InferenceBackendKind.TENSORRT_FP16.value,
    ]
    gates = prereg["model_export_parity_gates"]
    seg_parity = _eval_segmentation_parity(gpu_backends, comma_samples, vc_samples, gates["segmentation_mobilenet_v3_large_unet"], export_dir)
    det_parity = _eval_detection_parity(gpu_backends, kitti_samples, vc_samples, gates["detection_rtdetr_v2_r18"], export_dir)
    dep_parity = _eval_depth_parity(gpu_backends, kitti_samples, vc_samples, gates["depth_anything_v2_small"], export_dir)

    # Select fastest parity-passing GPU backend per model
    promotions: dict[str, dict[str, Any]] = {}
    for role, parity_map in (("segmentation", seg_parity), ("detection", det_parity), ("depth", dep_parity)):
        passing = []
        for bname in gpu_backends:
            baseline = parity_map["frozen_phase01_02_baseline"]
            baseline_invalid = baseline.get("non_finite_count", 0) + sum(
                baseline.get(dataset, {}).get("non_finite_count", 0) for dataset in ("kitti_0014", "virtual_camera")
            )
            if not baseline_invalid and parity_map[bname]["all_gates_passed"]:
                b_row = next(r for r in benchmarks[role] if r["backend"] == bname)
                passing.append((b_row["warm_latency_ms"]["mean"], bname))
        passing.sort()
        promotions[role] = {
            "promoted_backend": passing[0][1] if passing else InferenceBackendKind.PYTORCH_FROZEN_BASELINE.value,
            "promoted_warm_mean_ms": passing[0][0] if passing else None,
            "passing_backends": [b for _, b in passing],
        }
        print(f"  Parity Promotion [{role:12s}]: {promotions[role]['promoted_backend']} (passing={promotions[role]['passing_backends']})")

    _write_json(ASSETS_DIR / "workstream_b_parity_results.json", {
        "schema_version": "7.0.0-workstream-b-parity",
        "generated_utc": datetime.now(UTC).isoformat(),
        "preregistration_path": "configs/phase07_preregistration.yaml",
        "datasets": {
            "comma10k_val_count": len(comma_samples),
            "kitti_0014_count": len(kitti_samples),
            "virtual_camera_count": len(vc_samples),
            "virtual_camera_frames_per_run": dict(sorted(Counter(s["tag"] for s in vc_samples).items())),
        },
        "segmentation": seg_parity,
        "detection": det_parity,
        "depth": dep_parity,
        "promotion_decisions": promotions,
    })
    print("[Workstreams A & B] Complete!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
