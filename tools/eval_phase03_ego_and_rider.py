"""AURA Drive — Phase 03 Independent Evaluation of Ego-Masking (Protocol D) & Rider Association (Protocol E).

Protocol D (Ego-Vehicle Masking):
- Measures ego-hood false-positive suppression rate, genuine-object false suppression rate,
  detection precision/recall delta, mask area excluded, raw my_car bleed outside ROI, and
  depth visualization dynamic range recovery across:
  1. comma2k19_day_highway (300 frames, visible ego hood — track #14 mitigation)
  2. comma2k19_dawn_highway (200 frames, dawn glare + visible ego hood)
  3. KITTI Tracking 0014 (dev), 0000 (Phase 02 regression), and untouched 0012 & 0002 (no ego hood!)
  4. COCO val2017 road eval (180 images, uncalibrated / no ego hood!)

Protocol E (Conservative Rider-Bicycle & Rider-Motorcycle Association):
- Evaluates composite cyclist/motorcyclist association against independent KITTI Tracking
  Cyclist & Pedestrian ground truth across 0000 (Phase 02 regression) and untouched drive-disjoint
  0012 & 0002, plus COCO road eval pedestrian/bicycle false-merge audit.
- Reports association precision, recall, false merges, missed merges, cyclist AP50 before vs after,
  and track identity stability.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.segmentation_fast import DEFAULT_CHECKPOINT_PATH
from src.contracts.perception import BoundingBoxXYXY, ValidityStatus
from src.depth.depth_anything import DepthAnythingV2Adapter
from src.depth.object_depth import summarize_object_relative_depth
from src.detection.adapters import build_detector
from src.fusion.ego_mask import EgoMaskConfig, EgoMaskEvaluator, compute_ego_excluded_depth_normalization
from src.fusion.rider_association import RiderAssociationConfig, RiderAssociationStatus, RiderAssociator
from src.geometry import load_camera_registry
from src.tracking.bytetrack import ByteTrackTracker
from tools.temporal_consistency import load_trusted_phase01_adapter

CAMERAS_YAML = REPO_ROOT / "configs/phase03_cameras.yaml"
SPATIAL_YAML = REPO_ROOT / "configs/phase03_spatial.yaml"
OUT_DIR = REPO_ROOT / "reports/assets/phase03"


def _load_spatial_cfg() -> dict[str, Any]:
    return yaml.safe_load(SPATIAL_YAML.read_text(encoding="utf-8"))


def _build_ego_cfg(spatial_cfg: dict[str, Any]) -> EgoMaskConfig:
    ec = spatial_cfg["ego_mask"]
    return EgoMaskConfig(
        my_car_class_id=int(ec["my_car_class_id"]),
        road_class_id=int(ec["road_class_id"]),
        movable_class_id=int(ec["movable_class_id"]),
        temporal_ema_alpha=float(ec["temporal_ema_alpha"]),
        min_my_car_overlap_ratio=float(ec["min_my_car_overlap_ratio"]),
        min_roi_overlap_ratio=float(ec["min_roi_overlap_ratio"]),
        bottom_edge_margin_frac=float(ec["bottom_edge_margin_frac"]),
        ego_vehicle_classes=tuple(ec["ego_vehicle_classes"]),
        exclude_ego_from_depth_viz=bool(ec["exclude_ego_from_depth_viz"]),
    )


def _build_rider_cfg(spatial_cfg: dict[str, Any]) -> RiderAssociationConfig:
    rc = spatial_cfg["rider_association"]
    return RiderAssociationConfig(
        min_confidence=float(rc["min_confidence"]),
        ambiguous_floor=float(rc["ambiguous_confidence_floor"]),
        max_horiz_offset_ratio=float(rc["max_horizontal_center_offset_ratio"]),
        max_depth_diff_norm=float(rc["max_relative_depth_diff_norm"]),
        temporal_bonus=float(rc["temporal_consistency_bonus"]),
    )


def _ioa(box: BoundingBoxXYXY, region: BoundingBoxXYXY) -> float:
    ix1, iy1 = max(box.x1, region.x1), max(box.y1, region.y1)
    ix2, iy2 = min(box.x2, region.x2), min(box.y2, region.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, box.width * box.height)
    return inter / area


def _compute_ap50_single_class(
    preds_by_frame: dict[int, list[tuple[BoundingBoxXYXY, float]]],
    gts_by_frame: dict[int, list[BoundingBoxXYXY]],
    iou_thresh: float = 0.50,
    ignore_by_frame: dict[int, list[BoundingBoxXYXY]] | None = None,
) -> dict[str, Any]:
    all_preds = []
    total_gt = sum(len(v) for v in gts_by_frame.values())
    for fid, plist in preds_by_frame.items():
        for box, score in plist:
            all_preds.append((score, fid, box))
    all_preds.sort(key=lambda x: x[0], reverse=True)
    matched: dict[int, set[int]] = defaultdict(set)
    tp = np.zeros(len(all_preds), dtype=np.float64)
    fp = np.zeros(len(all_preds), dtype=np.float64)
    ignored_preds = 0
    for idx, (_, fid, box) in enumerate(all_preds):
        gts = gts_by_frame.get(fid, [])
        best_iou, best_gi = 0.0, -1
        for gi, gbox in enumerate(gts):
            if gi in matched[fid]:
                continue
            ov = box.iou(gbox)
            if ov > best_iou:
                best_iou, best_gi = ov, gi
        if best_gi >= 0 and best_iou >= iou_thresh:
            tp[idx] = 1.0
            matched[fid].add(best_gi)
        else:
            # Standard KITTI devkit rule: unmatched predictions inside DontCare regions (IoA >= 0.5) are ignored
            ignores = ignore_by_frame.get(fid, []) if ignore_by_frame else []
            if any(_ioa(box, ig) >= 0.50 for ig in ignores):
                ignored_preds += 1
            else:
                fp[idx] = 1.0
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    rec = tp_cum / max(1, total_gt)
    prec = tp_cum / np.maximum(1.0, tp_cum + fp_cum)
    # 101-point COCO AP50
    ap = 0.0
    for r_thr in np.linspace(0.0, 1.0, 101):
        m = rec >= r_thr
        ap += float(np.max(prec[m])) if np.any(m) else 0.0
    ap /= 101.0
    tp_n = int(tp.sum())
    fp_n = int(fp.sum())
    fn_n = max(0, total_gt - tp_n)
    return {
        "gt_count": total_gt,
        "pred_count": len(all_preds),
        "ignored_dontcare_preds": ignored_preds,
        "tp": tp_n,
        "fp": fp_n,
        "fn": fn_n,
        "precision": round(tp_n / max(1, tp_n + fp_n), 4),
        "recall": round(tp_n / max(1, total_gt), 4),
        "ap50": round(ap, 4),
    }


def _load_kitti_2d_boxes(label_path: Path) -> tuple[dict[int, list[dict[str, Any]]], dict[int, list[BoundingBoxXYXY]]]:
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    dontcare: dict[int, list[BoundingBoxXYXY]] = defaultdict(list)
    for line in label_path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 10:
            continue
        cls = p[2]
        x1, y1, x2, y2 = map(float, p[6:10])
        if x2 <= x1 or y2 <= y1:
            continue
        fid = int(p[0])
        if cls == "DontCare":
            dontcare[fid].append(BoundingBoxXYXY(x1, y1, x2, y2))
            continue
        by_frame[fid].append(
            {"track_id": int(p[1]), "class": cls, "bbox": BoundingBoxXYXY(x1, y1, x2, y2)}
        )
    return by_frame, dontcare


def evaluate_ego_mask_comma2k19(
    clip_name: str,
    video_path: Path,
    profile: Any,
    seg_adapter: Any,
    detector: Any,
    depth_adapter: Any,
    max_frames: int,
    ego_cfg: EgoMaskConfig,
) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    tracker = ByteTrackTracker(high_thresh=0.45, low_thresh=0.30, min_hits=2, max_lost_frames=20, max_lost_seconds=1.0, default_fps=20.0)
    ego_eval_det = EgoMaskEvaluator(ego_cfg)
    ego_eval_trk = EgoMaskEvaluator(ego_cfg)

    total_dets = hood_candidate_dets = hood_suppressed_dets = non_hood_dets = non_hood_suppressed_dets = ambiguous_dets = 0
    total_trks = hood_candidate_trks = hood_suppressed_trks = non_hood_trks = non_hood_suppressed_trks = 0
    suppressed_track_ids: dict[int, int] = defaultdict(int)
    reason_counts: dict[str, int] = defaultdict(int)
    excl_ratios, bleed_ratios = [], []
    raw_depth_p98, excl_depth_p98 = [], []
    frames_run = 0

    def _is_heuristic_hood_box(cls_name: str, bbox: BoundingBoxXYXY, h: int, w: int) -> bool:
        return (
            cls_name in ("car", "truck", "bus")
            and bbox.y2 >= 0.94 * h
            and bbox.y1 >= 0.60 * h
            and bbox.width >= 0.35 * w
        )

    for fid in range(max_frames):
        ok, bgr = cap.read()
        if not ok:
            break
        frames_run += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        seg_res = seg_adapter.predict_frame(rgb, frame_id=fid, timestamp=fid / 20.0, compute_confidence=False)
        det_res = detector.detect(rgb, frame_id=fid, timestamp=fid / 20.0)
        trk_res = tracker.update(det_res.detections, fid, fid / 20.0, clip_name, (h, w))

        # Audit BOTH raw detections AND active ByteTrack tracks using separate EgoMaskEvaluator instances
        ego_det = ego_eval_det.evaluate(
            det_res.detections, profile, (h, w), seg_mask=seg_res.class_mask, stream_id=f"{clip_name}_det"
        )
        ego_trk = ego_eval_trk.evaluate(
            trk_res.active_tracks, profile, (h, w), seg_mask=seg_res.class_mask, stream_id=f"{clip_name}_trk"
        )
        excl_ratios.append(ego_det.excluded_area_ratio)
        bleed_ratios.append(ego_det.false_my_car_outside_roi_ratio)

        if fid % 10 == 0:
            dep_res = depth_adapter.estimate(rgb, frame_id=fid, timestamp=fid / 20.0)
            if dep_res.relative_depth_map is not None:
                raw_norm = dep_res.normalization_metadata
                excl_norm = compute_ego_excluded_depth_normalization(
                    dep_res.relative_depth_map, ego_det.depth_viz_exclusion_mask
                )
                if "p_high" in raw_norm and np.isfinite(excl_norm["p_high"]):
                    raw_depth_p98.append(float(raw_norm["p_high"]))
                    excl_depth_p98.append(float(excl_norm["p_high"]))

        for det, dec in zip(det_res.detections, ego_det.decisions):
            total_dets += 1
            reason_counts[dec.reason_code] += 1
            if dec.ambiguous:
                ambiguous_dets += 1
            if _is_heuristic_hood_box(det.canonical_class, det.bbox, h, w):
                hood_candidate_dets += 1
                if dec.suppressed:
                    hood_suppressed_dets += 1
            else:
                non_hood_dets += 1
                if dec.suppressed:
                    non_hood_suppressed_dets += 1

        for tr, dec in zip(trk_res.active_tracks, ego_trk.decisions):
            total_trks += 1
            if dec.suppressed:
                suppressed_track_ids[int(tr.track_id)] += 1
            if _is_heuristic_hood_box(tr.canonical_class, tr.bbox, h, w):
                hood_candidate_trks += 1
                if dec.suppressed:
                    hood_suppressed_trks += 1
            else:
                non_hood_trks += 1
                if dec.suppressed:
                    non_hood_suppressed_trks += 1
    cap.release()

    return {
        "clip": clip_name,
        "frames": frames_run,
        "has_visible_ego_hood": True,
        "audit_label_provenance": "heuristic_hood_roi_proxy_no_external_comma2k19_object_labels",
        "total_detections": total_dets,
        "audited_ego_hood_fp_detections": hood_candidate_dets,
        "ego_hood_suppressed_count": hood_suppressed_dets,
        "ego_fp_suppression_rate": round(hood_suppressed_dets / max(1, hood_candidate_dets), 4) if hood_candidate_dets else None,
        "non_hood_detections": non_hood_dets,
        "heuristic_non_hood_suppression_count": non_hood_suppressed_dets,
        "heuristic_non_hood_suppression_rate": round(non_hood_suppressed_dets / max(1, non_hood_dets), 5),
        "track_level_audit": {
            "total_active_track_observations": total_trks,
            "heuristic_hood_track_observations": hood_candidate_trks,
            "hood_tracks_suppressed": hood_suppressed_trks,
            "hood_track_suppression_rate": round(hood_suppressed_trks / max(1, hood_candidate_trks), 4) if hood_candidate_trks else None,
            "non_hood_track_observations": non_hood_trks,
            "non_hood_tracks_suppressed": non_hood_suppressed_trks,
            "suppressed_track_id_frame_counts": dict(suppressed_track_ids),
        },
        "ambiguous_count": ambiguous_dets,
        "excluded_mask_area_ratio_mean": round(float(np.mean(excl_ratios)), 4) if excl_ratios else 0.0,
        "raw_my_car_bleed_outside_roi_mean": round(float(np.mean(bleed_ratios)), 4) if bleed_ratios else 0.0,
        "raw_my_car_bleed_outside_roi_max": round(float(np.max(bleed_ratios)), 4) if bleed_ratios else 0.0,
        "depth_viz_p98_before_mean": round(float(np.mean(raw_depth_p98)), 3) if raw_depth_p98 else None,
        "depth_viz_p98_after_ego_excl_mean": round(float(np.mean(excl_depth_p98)), 3) if excl_depth_p98 else None,
        "reason_counts": dict(reason_counts),
    }


def evaluate_kitti_ego_and_rider(
    seq_id: str,
    split_name: str,
    frames_dir: Path,
    label_path: Path,
    profile: Any,
    seg_adapter: Any,
    detector: Any,
    depth_adapter: Any,
    ego_cfg: EgoMaskConfig,
    rider_cfg: RiderAssociationConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    gt_2d, dontcare_2d = _load_kitti_2d_boxes(label_path)
    frame_files = sorted(frames_dir.glob("*.png"))

    ego_eval = EgoMaskEvaluator(ego_cfg)
    tracker = ByteTrackTracker(high_thresh=0.45, low_thresh=0.20, min_hits=2, max_lost_frames=10, max_lost_seconds=1.0, default_fps=10.0)
    # Dedicated RiderAssociator instances for detection vs tracking so temporal association history is never wiped
    rider_assoc_det = RiderAssociator(rider_cfg)
    rider_assoc_trk = RiderAssociator(rider_cfg)

    total_dets = 0
    suppressed_dets = 0
    raw_my_car_ratios = []
    verified_excl_ratios = []
    car_preds_before: dict[int, list[tuple[BoundingBoxXYXY, float]]] = defaultdict(list)
    car_preds_after: dict[int, list[tuple[BoundingBoxXYXY, float]]] = defaultdict(list)
    car_gts: dict[int, list[BoundingBoxXYXY]] = defaultdict(list)

    cyc_gts: dict[int, list[BoundingBoxXYXY]] = defaultdict(list)
    ped_gts: dict[int, list[BoundingBoxXYXY]] = defaultdict(list)
    raw_bicycle_preds: dict[int, list[tuple[BoundingBoxXYXY, float]]] = defaultdict(list)
    assoc_cyclist_preds: dict[int, list[tuple[BoundingBoxXYXY, float]]] = defaultdict(list)
    raw_person_preds: dict[int, list[tuple[BoundingBoxXYXY, float]]] = defaultdict(list)
    unassoc_person_preds: dict[int, list[tuple[BoundingBoxXYXY, float]]] = defaultdict(list)

    status_counts: dict[str, int] = defaultdict(int)
    false_merges_on_ped = 0
    true_merges_on_cyc = 0
    unmatched_composites = 0
    total_composite_merges = 0
    gt_cyc_total_frames: dict[int, int] = defaultdict(int)
    gt_cyc_to_entity_ids: dict[int, list[str]] = defaultdict(list)

    for fpath in frame_files:
        fid = int(fpath.stem)
        bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        seg_res = seg_adapter.predict_frame(rgb, frame_id=fid, timestamp=fid / 10.0, compute_confidence=False)
        det_res = detector.detect(rgb, frame_id=fid, timestamp=fid / 10.0)
        dep_res = depth_adapter.estimate(rgb, frame_id=fid, timestamp=fid / 10.0)
        trk_res = tracker.update(det_res.detections, fid, fid / 10.0, f"kitti_{seq_id}", (h, w))

        obj_depths = {}
        for idx, d in enumerate(det_res.detections):
            obj_depths[f"det:{idx}"] = summarize_object_relative_depth(
                d.bbox, dep_res, seg_res.class_mask, canonical_class=d.canonical_class
            )
        for tr in trk_res.active_tracks:
            obj_depths[f"track:{tr.track_id}"] = summarize_object_relative_depth(
                tr.bbox, dep_res, seg_res.class_mask, canonical_class=tr.canonical_class
            )

        ego_res = ego_eval.evaluate(
            det_res.detections, profile, (h, w), seg_mask=seg_res.class_mask, stream_id=f"kitti_{seq_id}"
        )
        total_dets += len(det_res.detections)
        suppressed_dets += len(ego_res.suppressed_indices)
        verified_excl_ratios.append(ego_res.excluded_area_ratio)
        if ego_res.raw_my_car_mask is not None:
            raw_my_car_ratios.append(float(np.mean(ego_res.raw_my_car_mask)))

        frame_cyc_gt_recs = []
        for g in gt_2d.get(fid, []):
            if g["class"] in ("Car", "Van"):
                car_gts[fid].append(g["bbox"])
            elif g["class"] == "Cyclist":
                cyc_gts[fid].append(g["bbox"])
                frame_cyc_gt_recs.append(g)
                gt_cyc_total_frames[g["track_id"]] += 1
            elif g["class"] == "Pedestrian":
                ped_gts[fid].append(g["bbox"])

        for idx, d in enumerate(det_res.detections):
            if d.canonical_class == "car":
                car_preds_before[fid].append((d.bbox, d.confidence))
                if idx in ego_res.kept_indices:
                    car_preds_after[fid].append((d.bbox, d.confidence))
            elif d.canonical_class == "bicycle":
                raw_bicycle_preds[fid].append((d.bbox, d.confidence))
            elif d.canonical_class == "person":
                raw_person_preds[fid].append((d.bbox, d.confidence))

        # 2. Rider association on detections with strict 1-to-1 matching & original person-box false-merge audit
        det_entities = rider_assoc_det.associate(
            det_res.detections, object_depths=obj_depths, stream_id=f"kitti_det_{seq_id}", frame_id=fid
        )
        cyc_composites = []
        for ent in det_entities:
            status_counts[ent.status.value] += 1
            if ent.status == RiderAssociationStatus.CYCLIST:
                total_composite_merges += 1
                assoc_cyclist_preds[fid].append((ent.bbox, ent.confidence))
                cyc_composites.append(ent)
            elif ent.status in (RiderAssociationStatus.UNASSOCIATED_PERSON, RiderAssociationStatus.AMBIGUOUS_ASSOCIATION) and ent.canonical_class == "person":
                unassoc_person_preds[fid].append((ent.bbox, ent.confidence))

        # Strict 1-to-1 matching of composite cyclists to GT Cyclists at IoU >= 0.40
        used_cyc_gt: set[int] = set()
        for ent in sorted(cyc_composites, key=lambda e: e.confidence, reverse=True):
            best_ov, best_gi = 0.0, -1
            for gi, gb in enumerate(cyc_gts.get(fid, [])):
                if gi in used_cyc_gt:
                    continue
                ov = ent.bbox.iou(gb)
                if ov > best_ov:
                    best_ov, best_gi = ov, gi
            if best_gi >= 0 and best_ov >= 0.40:
                used_cyc_gt.add(best_gi)
                true_merges_on_cyc += 1
            else:
                unmatched_composites += 1
                # Audit pedestrian false-merge using BOTH composite union box AND original person member box!
                orig_person_box = (
                    det_res.detections[ent.rider_index].bbox
                    if ent.rider_index is not None and 0 <= ent.rider_index < len(det_res.detections)
                    else ent.bbox
                )
                best_ped_ov = max(
                    (max(ent.bbox.iou(pb), orig_person_box.iou(pb)) for pb in ped_gts.get(fid, [])),
                    default=0.0,
                )
                if best_ped_ov >= 0.40:
                    false_merges_on_ped += 1

        # 3. Track-level composite identity stability with strict 1-to-1 Hungarian matching (separate associator!)
        trk_entities = rider_assoc_trk.associate(
            trk_res.active_tracks, object_depths=obj_depths, stream_id=f"kitti_trk_{seq_id}", frame_id=fid
        )
        trk_cycs = [e for e in trk_entities if e.status == RiderAssociationStatus.CYCLIST]
        if trk_cycs and frame_cyc_gt_recs:
            iou_mat = np.zeros((len(trk_cycs), len(frame_cyc_gt_recs)), dtype=np.float64)
            for ti, ent in enumerate(trk_cycs):
                for gi, g in enumerate(frame_cyc_gt_recs):
                    iou_mat[ti, gi] = ent.bbox.iou(g["bbox"])
            r_ind, c_ind = linear_sum_assignment(-iou_mat)
            for ti, gi in zip(r_ind, c_ind):
                if iou_mat[ti, gi] >= 0.40:
                    gt_cyc_to_entity_ids[frame_cyc_gt_recs[gi]["track_id"]].append(trk_cycs[ti].entity_id)

    car_before = _compute_ap50_single_class(car_preds_before, car_gts, ignore_by_frame=dontcare_2d)
    car_after = _compute_ap50_single_class(car_preds_after, car_gts, ignore_by_frame=dontcare_2d)
    ego_report = {
        "sequence": seq_id,
        "split": split_name,
        "frames": len(frame_files),
        "has_visible_ego_hood": False,
        "total_detections": total_dets,
        "suppressed_detections": suppressed_dets,
        "genuine_object_false_suppression_rate": round(suppressed_dets / max(1, total_dets), 6),
        "raw_kitti_my_car_hallucination_area_mean": round(float(np.mean(raw_my_car_ratios)), 4) if raw_my_car_ratios else 0.0,
        "raw_kitti_my_car_hallucination_area_max": round(float(np.max(raw_my_car_ratios)), 4) if raw_my_car_ratios else 0.0,
        "verified_ego_mask_excluded_area_mean": round(float(np.mean(verified_excl_ratios)), 6) if verified_excl_ratios else 0.0,
        "car_ap50_before": car_before["ap50"],
        "car_ap50_after": car_after["ap50"],
        "car_precision_before_after": [car_before["precision"], car_after["precision"]],
        "car_recall_before_after": [car_before["recall"], car_after["recall"]],
    }

    raw_bike_vs_cyc = _compute_ap50_single_class(raw_bicycle_preds, cyc_gts, iou_thresh=0.50, ignore_by_frame=dontcare_2d)
    assoc_cyc_vs_cyc_50 = _compute_ap50_single_class(assoc_cyclist_preds, cyc_gts, iou_thresh=0.50, ignore_by_frame=dontcare_2d)
    assoc_cyc_vs_cyc_30 = _compute_ap50_single_class(assoc_cyclist_preds, cyc_gts, iou_thresh=0.30, ignore_by_frame=dontcare_2d)
    raw_ped_eval = _compute_ap50_single_class(raw_person_preds, ped_gts, iou_thresh=0.50, ignore_by_frame=dontcare_2d)
    unassoc_ped_eval = _compute_ap50_single_class(unassoc_person_preds, ped_gts, iou_thresh=0.50, ignore_by_frame=dontcare_2d)

    id_stabilities = []
    total_id_switches = 0
    matched_track_frames = 0
    total_gt_cyc_frames = sum(gt_cyc_total_frames.values())
    for gtid, eids in gt_cyc_to_entity_ids.items():
        if eids:
            matched_track_frames += len(eids)
            counts = defaultdict(int)
            for i, e in enumerate(eids):
                counts[e] += 1
                if i > 0 and e != eids[i - 1]:
                    total_id_switches += 1
            id_stabilities.append(max(counts.values()) / len(eids))

    rider_report = {
        "sequence": seq_id,
        "split": split_name,
        "frames": len(frame_files),
        "kitti_cyclist_gt_boxes": sum(len(v) for v in cyc_gts.values()),
        "kitti_pedestrian_gt_boxes": sum(len(v) for v in ped_gts.values()),
        "status_counts": dict(status_counts),
        "total_composite_cyclists_emitted": total_composite_merges,
        "true_merges_matching_kitti_cyclist_iou40_1to1": true_merges_on_cyc,
        "unmatched_composites_iou40": unmatched_composites,
        "false_merges_matching_kitti_pedestrian_iou40_union_or_person": false_merges_on_ped,
        "association_precision_iou40": round(true_merges_on_cyc / max(1, total_composite_merges), 4) if total_composite_merges else None,
        "association_recall_iou40": round(true_merges_on_cyc / max(1, sum(len(v) for v in cyc_gts.values())), 4) if sum(len(v) for v in cyc_gts.values()) else None,
        "baseline_raw_bicycle_vs_kitti_cyclist_note": "Taxonomy mismatch baseline (COCO bicycle-only vs KITTI combined rider+bike Cyclist)",
        "baseline_raw_bicycle_ap50": raw_bike_vs_cyc["ap50"],
        "composite_cyclist_vs_kitti_cyclist_iou50": assoc_cyc_vs_cyc_50,
        "composite_cyclist_vs_kitti_cyclist_iou30": assoc_cyc_vs_cyc_30,
        "pedestrian_ap50_before_vs_after_removing_associated_riders": {
            "raw_person_ap50": raw_ped_eval["ap50"],
            "unassociated_person_ap50": unassoc_ped_eval["ap50"],
            "raw_person_fp": raw_ped_eval["fp"],
            "unassociated_person_fp": unassoc_ped_eval["fp"],
        },
        "composite_track_identity_stability_mean": round(float(np.mean(id_stabilities)), 4) if id_stabilities else None,
        "composite_track_id_switches": total_id_switches,
        "composite_track_matched_frame_coverage": round(matched_track_frames / max(1, total_gt_cyc_frames), 4) if total_gt_cyc_frames else None,
        "tracked_gt_cyclists_observed": len(gt_cyc_to_entity_ids),
    }
    return ego_report, rider_report


def evaluate_coco_false_suppression_and_rider(
    profile_missing: Any,
    detector: Any,
    ego_cfg: EgoMaskConfig,
    rider_cfg: RiderAssociationConfig,
    max_images: int = 180,
) -> dict[str, Any]:
    coco_ann = json.loads((REPO_ROOT / "data/raw/phase02/coco_road_eval/eval_annotations.json").read_text(encoding="utf-8"))
    img_dir = REPO_ROOT / "data/raw/phase02/coco_road_eval/images"
    gt_by_img: dict[int, list[BoundingBoxXYXY]] = defaultdict(list)
    for ann in coco_ann.get("annotations", []):
        bx, by, bw, bh = ann["bbox"]
        if bw > 0 and bh > 0:
            gt_by_img[int(ann["image_id"])].append(BoundingBoxXYXY(bx, by, bx + bw, by + bh))

    ego_eval = EgoMaskEvaluator(ego_cfg)
    rider_assoc = RiderAssociator(rider_cfg)

    total_dets = 0
    suppressed = 0
    labeled_gt_tp_dets = 0
    labeled_gt_suppressed = 0
    status_counts: dict[str, int] = defaultdict(int)
    images_run = 0
    for img_info in coco_ann["images"][:max_images]:
        fpath = img_dir / img_info["file_name"]
        bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        images_run += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        det_res = detector.detect(rgb, frame_id=images_run, timestamp=float(images_run))
        ego_res = ego_eval.evaluate(det_res.detections, profile_missing, (h, w), stream_id=f"coco_{images_run}")
        total_dets += len(det_res.detections)
        suppressed += len(ego_res.suppressed_indices)
        supp_set = set(ego_res.suppressed_indices)
        gts = gt_by_img.get(int(img_info["id"]), [])
        for d_idx, d in enumerate(det_res.detections):
            if any(d.bbox.iou(gb) >= 0.50 for gb in gts):
                labeled_gt_tp_dets += 1
                if d_idx in supp_set:
                    labeled_gt_suppressed += 1
        ents = rider_assoc.associate(det_res.detections, stream_id=f"coco_{images_run}", frame_id=images_run)
        for e in ents:
            status_counts[e.status.value] += 1

    return {
        "audit_role": "uncalibrated_no_hood_camera_guard_with_labeled_coco_gt_matching",
        "images_evaluated": images_run,
        "total_detections": total_dets,
        "ego_suppressed_count": suppressed,
        "ego_false_suppression_rate": round(suppressed / max(1, total_dets), 6),
        "labeled_coco_gt_matched_tp_detections": labeled_gt_tp_dets,
        "labeled_coco_gt_false_suppressions": labeled_gt_suppressed,
        "rider_association_status_counts": dict(status_counts),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Phase 03 Ego-Masking (Protocol D) & Rider Association (Protocol E).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spatial_cfg = _load_spatial_cfg()
    ego_cfg = _build_ego_cfg(spatial_cfg)
    rider_cfg = _build_rider_cfg(spatial_cfg)
    registry = load_camera_registry(CAMERAS_YAML)
    seg_adapter = load_trusted_phase01_adapter(DEFAULT_CHECKPOINT_PATH, device=args.device)
    seg_adapter.compute_confidence = False
    detector = build_detector("rt_detr_v2_r18", device=args.device, amp_fp16=True, conf_threshold=0.30)
    depth_adapter = DepthAnythingV2Adapter(device=args.device, input_hw=(294, 392), amp_fp16=False)

    print("=== Protocol D: comma2k19 Day & Dawn Ego-Hood Suppression (Detection + Track Audit) ===")
    c2k_day = evaluate_ego_mask_comma2k19(
        "comma2k19_day_highway",
        REPO_ROOT / "data/raw/phase02/videos/comma2k19_day_highway/video.mp4",
        registry["comma2k19_eon_nominal"],
        seg_adapter,
        detector,
        depth_adapter,
        max_frames=300,
        ego_cfg=ego_cfg,
    )
    print("comma2k19_day:", json.dumps(c2k_day, indent=2))

    c2k_dawn = evaluate_ego_mask_comma2k19(
        "comma2k19_dawn_highway",
        REPO_ROOT / "data/raw/phase02/videos/comma2k19_dawn_highway/video.mp4",
        registry["comma2k19_eon_nominal"],
        seg_adapter,
        detector,
        depth_adapter,
        max_frames=200,
        ego_cfg=ego_cfg,
    )
    print("comma2k19_dawn:", json.dumps(c2k_dawn, indent=2))

    print("=== Protocols D & E: KITTI 0014 (dev), 0000 (reg), 0012 & 0002 (untouched disjoint eval) ===")
    kitti_specs = [
        ("0014", "dev", REPO_ROOT / "data/raw/phase02/kitti_tracking/seq_0014_frames/0014"),
        ("0000", "phase02_regression", REPO_ROOT / "data/raw/phase02/kitti_tracking/seq_0000_frames/0000"),
        ("0012", "untouched_disjoint_final_eval", REPO_ROOT / "data/raw/phase03/kitti_disjoint_eval/seq_0012_frames/0012"),
        ("0002", "untouched_disjoint_final_eval", REPO_ROOT / "data/raw/phase03/kitti_disjoint_eval/seq_0002_frames/0002"),
    ]
    kitti_ego = {}
    kitti_rider = {}
    for seq_id, split_name, fdir in kitti_specs:
        lpath = REPO_ROOT / f"data/raw/phase03/kitti_official/label_2/training/label_02/{seq_id}.txt"
        er, rr = evaluate_kitti_ego_and_rider(
            seq_id, split_name, fdir, lpath, registry[f"kitti_tracking_{seq_id}"], seg_adapter, detector, depth_adapter, ego_cfg, rider_cfg
        )
        kitti_ego[seq_id] = er
        kitti_rider[seq_id] = rr
        print(f"KITTI {seq_id} ego:", er["genuine_object_false_suppression_rate"], "raw my_car hallucination:", er["raw_kitti_my_car_hallucination_area_mean"])
        print(f"KITTI {seq_id} rider:", rr["baseline_raw_bicycle_ap50"], "->", rr["composite_cyclist_vs_kitti_cyclist_iou50"])

    print("=== COCO Eval False-Suppression & Rider Audit ===")
    coco_audit = evaluate_coco_false_suppression_and_rider(
        registry["uncalibrated_missing_fallback"], detector, ego_cfg, rider_cfg, max_images=180
    )
    print("COCO audit:", json.dumps(coco_audit, indent=2))

    ego_payload = {
        "schema_version": "3.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "resolved_spatial_config": spatial_cfg["ego_mask"],
        "comma2k19_day_highway": c2k_day,
        "comma2k19_dawn_highway": c2k_dawn,
        "kitti_no_hood_cameras": kitti_ego,
        "coco_eval_no_hood_audit": coco_audit,
    }
    rider_payload = {
        "schema_version": "3.0.0",
        "generated_at_utc": ego_payload["generated_at_utc"],
        "resolved_spatial_config": spatial_cfg["rider_association"],
        "kitti_cyclist_evaluation": kitti_rider,
        "coco_eval_rider_status_distribution": coco_audit["rider_association_status_counts"],
    }
    (OUT_DIR / "ego_mask_eval_results.json").write_text(json.dumps(ego_payload, indent=2), encoding="utf-8")
    (OUT_DIR / "rider_association_eval_results.json").write_text(json.dumps(rider_payload, indent=2), encoding="utf-8")
    print("Saved ego_mask_eval_results.json and rider_association_eval_results.json")

    del depth_adapter, detector, seg_adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
