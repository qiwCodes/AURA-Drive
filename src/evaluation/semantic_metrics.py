"""Phase 07R box and spatial evaluation on explicitly versioned support."""

from collections import Counter
from dataclasses import dataclass
from math import hypot

import numpy as np

from src.contracts.perception import BoundingBoxXYXY
from src.detection.taxonomy import map_to_canonical

PROTOCOL = "7.1.0-semantic-evaluation"
PROTECTED_CLASSES = ("person", "bicycle", "motorcycle")


def canonical_label(label: str) -> str:
    """Use the shared COCO/KITTI taxonomy. Unsupported labels never match semantically."""
    return map_to_canonical(label) or "unsupported:" + label.casefold().strip()


@dataclass(frozen=True)
class LabeledBox:
    label: str
    box: BoundingBoxXYXY
    distance_m: float | None = None
    visibility: float | None = None


def match_boxes(predictions, annotations, *, class_aware: bool, descending_iou: bool = False):
    scored = []
    for i, pred in enumerate(predictions):
        cls = canonical_label(pred.label)
        for j, gt in enumerate(annotations):
            if class_aware and (cls.startswith("unsupported:") or cls != canonical_label(gt.label)):
                continue
            iou = pred.box.iou(gt.box)
            if iou >= .30:
                scored.append((i, j, iou))
    key = (lambda p: (-p[2], p[1], p[0])) if descending_iou else (lambda p: (p[0], -p[2], p[1]))
    used_pred, used_gt = set(), set()
    pairs = []
    for i, j, _ in sorted(scored, key=key):
        if i not in used_pred and j not in used_gt:
            pairs.append((i, j))
            used_pred.add(i)
            used_gt.add(j)
    return pairs


def _rates(tp: int, fp: int, fn: int) -> dict:
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None}


def distance_slice(distance):
    return "unavailable" if distance is None else "0–15 m" if distance < 15 else "15–30 m" if distance < 30 else "30–50 m" if distance < 50 else "≥50 m"


def detection_summary(frames) -> dict:
    tp, fp, fn, visible, predicted, matched = (Counter() for _ in range(6))
    confusion = {}
    slices = {k: {} for k in ("distance", "visibility")}
    empty_fp = frame_count = 0
    for preds, gt in frames:
        frame_count += 1
        empty_fp += len(preds) if not gt else 0
        pred_classes = [canonical_label(obj.label) for obj in preds]
        gt_classes = [canonical_label(obj.label) for obj in gt]
        visible.update(gt_classes)
        predicted.update(pred_classes)
        agnostic = match_boxes(preds, gt, class_aware=False)
        aware = match_boxes(preds, gt, class_aware=True)
        for k, pairs in (("class_agnostic", agnostic), ("class_aware", aware)):
            tp[k] += len(pairs)
            fp[k] += len(preds) - len(pairs)
            fn[k] += len(gt) - len(pairs)
        matched.update(gt_classes[j] for _, j in aware)
        ag_preds, ag_gt = map(set, zip(*agnostic)) if agnostic else (set(), set())
        cross = [(gt_classes[j], pred_classes[i]) for i, j in agnostic]
        cross.extend(("background", cls) for i, cls in enumerate(pred_classes) if i not in ag_preds)
        cross.extend((cls, "background") for j, cls in enumerate(gt_classes) if j not in ag_gt)
        for label, pred in cross:
            confusion.setdefault(label, Counter())[pred] += 1
        ok = {j for _, j in aware}
        for j, annotation in enumerate(gt):
            visibility = annotation.visibility
            strata = (("distance", distance_slice(annotation.distance_m)),
                       ("visibility", "unavailable" if visibility is None else "0.20–0.50" if visibility < .50 else "0.50–1.00"))
            for kind, label in strata:
                bucket = slices[kind].setdefault(label, {"visible": 0, "matched": 0})
                bucket["visible"] += 1
                bucket["matched"] += int(j in ok)
    for stratification in slices.values():
        for row in stratification.values():
            row["recall"] = row["matched"] / row["visible"]
    return {
        "protocol": PROTOCOL, "frames": frame_count, "visible_annotations": sum(visible.values()),
        **{k: _rates(tp[k], fp[k], fn[k]) for k in ("class_agnostic", "class_aware")},
        "per_class": {cls: _rates(matched[cls], predicted[cls] - matched[cls], visible[cls] - matched[cls])
                      for cls in sorted(visible.keys() | predicted.keys())},
        "protected_class_recall": {c: matched[c] / visible[c] if visible[c] else None for c in PROTECTED_CLASSES},
        "confusion": {gt: dict(pred) for gt, pred in confusion.items()}, "slices": slices,
        "matched_annotations": tp["class_aware"], "unmatched_annotations": fn["class_aware"],
        "empty_scene_false_positives": empty_fp,
    }


def spatial_summary(visible, matches, resolved, support) -> dict:
    """Evaluate error on the fixed common resolved support, coverage on all GT."""
    pairs = [resolved[k] for k in sorted(support)]
    dist = np.asarray([hypot(x, y) for x, y, _, _ in pairs])
    dx = np.asarray([x for x, _, _, _ in pairs])
    dy = np.asarray([y for _, y, _, _ in pairs])
    calibrated = [(one, ninetyfive) for _, _, one, ninetyfive in pairs if one is not None]
    bins = {}
    classes = {}
    for identity, (cls, distance) in visible.items():
        for bucket, label in ((bins, distance_slice(distance)), (classes, cls)):
            row = bucket.setdefault(label, {"visible": 0, "resolved": 0, "matched": 0})
            row["visible"] += 1
            row["resolved"] += int(identity in resolved)
            row["matched"] += int(identity in matches)
    for bucket in (bins, classes):
        for row in bucket.values():
            row["coverage"] = row["resolved"] / row["visible"]
    return {
        "visible_instances": len(visible), "matched_instances": len(matches), "resolved_instances": len(resolved),
        "unmatched_annotations": len(visible) - len(matches),
        "coverage": len(resolved) / len(visible) if visible else None,
        "common_resolved_support_size": len(support), "per_class": classes, "distance_bins": bins,
        "longitudinal_bias_m": float(dx.mean()) if pairs else None, "lateral_bias_m": float(dy.mean()) if pairs else None,
        "longitudinal_mae_m": float(np.abs(dx).mean()) if pairs else None, "lateral_mae_m": float(np.abs(dy).mean()) if pairs else None,
        "longitudinal_rmse_m": float(np.sqrt(np.mean(dx**2))) if pairs else None,
        "lateral_rmse_m": float(np.sqrt(np.mean(dy**2))) if pairs else None,
        "mean_euclidean_error_m": float(dist.mean()) if pairs else None, "median_error_m": float(np.median(dist)) if pairs else None,
        "p90_error_m": float(np.percentile(dist, 90)) if pairs else None, "p95_error_m": float(np.percentile(dist, 95)) if pairs else None,
        "uncertainty_1sigma_coverage": sum(x[0] for x in calibrated) / len(calibrated) if calibrated else None,
        "uncertainty_95pct_coverage": sum(x[1] for x in calibrated) / len(calibrated) if calibrated else None,
        "uncertainty_sample_count": len(calibrated),
    }
