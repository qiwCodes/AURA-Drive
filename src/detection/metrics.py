"""NumPy-only COCO-style AP and operating-point metrics for XYXY boxes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.contracts import BoundingBoxXYXY, Detection

from .taxonomy import CANONICAL_ROAD_CLASSES

COCO_IOU_THRESHOLDS = tuple(value / 100 for value in range(50, 96, 5))
_RECALL_GRID = np.linspace(0.0, 1.0, 101)
_COCO_MAX_DETECTIONS = 100
_SIZES = ("small", "medium", "large")
_ImageId = str | int
_Row = Detection | Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _EvalBox:
    bbox: BoundingBoxXYXY
    score: float = 0.0
    crowd: bool = False


@dataclass(frozen=True, slots=True)
class _ImageClass:
    scores: np.ndarray
    detection_sizes: np.ndarray
    gt_sizes: np.ndarray
    crowd: np.ndarray
    overlaps: np.ndarray


def _group_rows(rows: Sequence[_Row], classes: set[str], *, is_prediction: bool) -> dict[str, list[_EvalBox]]:
    grouped = defaultdict(list)
    for row in rows:
        name = row.canonical_class if isinstance(row, Detection) else row.get("canonical_class", row.get("class"))
        if not isinstance(name, str):
            raise ValueError("Each evaluation row requires a canonical_class string")
        if name not in classes:
            continue
        box = row.bbox if isinstance(row, Detection) else row["bbox"]
        if isinstance(box, Mapping):
            box = BoundingBoxXYXY(box["x1"], box["y1"], box["x2"], box["y2"])
        elif not isinstance(box, BoundingBoxXYXY):
            box = BoundingBoxXYXY(*box)

        if is_prediction:
            score = row.confidence if isinstance(row, Detection) else row.get("confidence", row.get("score"))
            if score is None or not 0 <= score <= 1:
                raise ValueError("Each prediction requires a confidence in [0, 1]")
            grouped[name].append(_EvalBox(box, score=float(score)))
        else:
            crowd = False if isinstance(row, Detection) else row.get("iscrowd", False)
            if crowd not in (0, 1):
                raise ValueError("Ground-truth iscrowd must be a boolean or 0/1")
            grouped[name].append(_EvalBox(box, crowd=bool(crowd)))
    return grouped


def _size_indices(areas: np.ndarray) -> np.ndarray:
    # 0 for [0, 1024), 1 for [1024, 9216], 2 for (9216, infinity).
    return (areas >= 32**2).astype(np.intp) + (areas > 96**2).astype(np.intp)


def _prepare_image_class(predictions: Sequence[_EvalBox], truths: Sequence[_EvalBox]) -> _ImageClass:
    ranked = sorted(predictions, key=lambda prediction: prediction.score, reverse=True)
    scores = np.array([row.score for row in ranked], dtype=np.float64)
    crowd = np.array([row.crowd for row in truths], dtype=bool)
    pred_areas = np.array([row.bbox.area for row in ranked], dtype=np.float64)
    gt_areas = np.array([row.bbox.area for row in truths], dtype=np.float64)
    pred = np.array([row.bbox.as_tuple() for row in ranked], dtype=np.float64).reshape(-1, 4)
    gt = np.array([row.bbox.as_tuple() for row in truths], dtype=np.float64).reshape(-1, 4)
    upper_left = np.maximum(pred[:, None, :2], gt[None, :, :2])
    lower_right = np.minimum(pred[:, None, 2:], gt[None, :, 2:])
    intersection = np.maximum(lower_right - upper_left, 0).prod(axis=2)
    union = pred_areas[:, None] + gt_areas[None, :] - intersection
    # COCO crowd overlap measures the fraction of the detection covered by the crowd.
    denominator = np.where(crowd[None, :], pred_areas[:, None], union)
    return _ImageClass(scores, _size_indices(pred_areas), _size_indices(gt_areas), crowd, intersection / denominator)


def _match(image: _ImageClass, threshold: float, max_predictions: int) -> np.ndarray:
    """Match ranked predictions greedily, preferring regular GT over crowd GT."""
    matches = np.full(max_predictions, -1, dtype=np.intp)
    used = np.zeros(len(image.crowd), dtype=bool)
    for index, overlaps in enumerate(image.overlaps[:max_predictions]):
        eligible = overlaps >= threshold
        candidates = np.flatnonzero(eligible & ~image.crowd & ~used)
        if not candidates.size:
            candidates = np.flatnonzero(eligible & image.crowd)
        if candidates.size:
            # Equal-IoU matches go to the last eligible GT, as in COCO evaluation.
            candidates = candidates[::-1]
            target = candidates[np.argmax(overlaps[candidates])]
            matches[index] = target
            used[target] = True
    return matches


def _ap(tp: np.ndarray, fp: np.ndarray, truth_count: int) -> float:
    cumulative_tp = np.cumsum(tp)
    detections = cumulative_tp + np.cumsum(fp)
    recall = cumulative_tp / truth_count
    precision = np.divide(cumulative_tp, detections, out=np.zeros_like(recall), where=detections > 0)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, _RECALL_GRID, side="left")
    return float(np.append(envelope, 0.0)[indices].mean())


def _class_ap(images: list[_ImageClass], thresholds: tuple[float, ...]) -> tuple[float | None, float | None]:
    truth_count = sum(np.count_nonzero(~image.crowd) for image in images)
    if truth_count == 0:
        return None, None
    limits = [min(len(image.scores), _COCO_MAX_DETECTIONS) for image in images]
    scores = np.concatenate([image.scores[:limit] for image, limit in zip(images, limits, strict=True)])
    order = np.argsort(-scores, kind="stable")

    ap_by_iou = {}
    for threshold in dict.fromkeys((0.5, *thresholds)):
        true_positives, false_positives = [], []
        for image, limit in zip(images, limits, strict=True):
            matches = _match(image, threshold, limit)
            tp = matches >= 0
            tp[tp] = ~image.crowd[matches[tp]]
            true_positives.append(tp)
            false_positives.append(matches < 0)
        ap_by_iou[threshold] = _ap(
            np.concatenate(true_positives)[order], np.concatenate(false_positives)[order], truth_count,
        )
    return ap_by_iou[0.5], sum(ap_by_iou[threshold] for threshold in thresholds) / len(thresholds)


def _size_counts(images: list[_ImageClass], conf_threshold: float, iou_threshold: float) -> np.ndarray:
    counts = np.zeros((3, len(_SIZES)), dtype=np.int64)
    for image in images:
        limit = int(np.searchsorted(-image.scores, -conf_threshold, side="right"))
        matches = _match(image, iou_threshold, limit)
        assigned = np.zeros(len(image.crowd), dtype=bool)
        assigned[matches[matches >= 0]] = True
        counts[0] += np.bincount(image.gt_sizes[assigned & ~image.crowd], minlength=len(_SIZES))
        counts[1] += np.bincount(image.detection_sizes[:limit][matches < 0], minlength=len(_SIZES))
        counts[2] += np.bincount(image.gt_sizes[~assigned & ~image.crowd], minlength=len(_SIZES))
    return counts


def _operating_point(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    tp, fp, fn = int(tp), int(fp), int(fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def _summarize(
    by_class: Mapping[str, Mapping[_ImageId, _ImageClass]],
    thresholds: tuple[float, ...],
    conf_threshold: float,
    iou_threshold: float,
    image_ids: set[_ImageId] | None = None,
) -> dict[str, Any]:
    per_class = {}
    all_counts = np.zeros((3, len(_SIZES)), dtype=np.int64)
    ap50_values, ap50_95_values = [], []
    for name, records in by_class.items():
        images = [image for image_id, image in records.items() if image_ids is None or image_id in image_ids]
        ap50, ap50_95 = _class_ap(images, thresholds)
        if ap50 is not None:
            ap50_values.append(ap50)
            ap50_95_values.append(ap50_95)
        counts = _size_counts(images, conf_threshold, iou_threshold)
        per_class[name] = {"ap50": ap50, "ap50_95": ap50_95, **_operating_point(*counts.sum(axis=1))}
        all_counts += counts

    return {
        "per_class": per_class,
        "map50": float(np.mean(ap50_values)) if ap50_values else 0.0,
        "map50_95": float(np.mean(ap50_95_values)) if ap50_95_values else 0.0,
        **_operating_point(*all_counts.sum(axis=1)),
        "by_size": {size: _operating_point(*all_counts[:, i]) for i, size in enumerate(_SIZES)},
    }


def compute_detection_metrics(
    predictions_by_image: Mapping[_ImageId, Sequence[_Row]],
    ground_truth_by_image: Mapping[_ImageId, Sequence[_Row]],
    classes: Sequence[str] = CANONICAL_ROAD_CLASSES,
    iou_thresholds: Sequence[float] = COCO_IOU_THRESHOLDS,
    *,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    image_conditions: Mapping[_ImageId, str] | None = None,
) -> dict[str, Any]:
    """Evaluate class-aware one-to-one matches across image IDs (strings or ints).

    Rows may be ``Detection`` objects or mappings with ``canonical_class``
    (or ``class``) and an XYXY ``bbox``. Boxes can be contracts, coordinate
    sequences, or serialized coordinate dicts. Predictions require a
    ``confidence`` (or ``score``). GT mappings can mark ``iscrowd`` regions.

    AP uses 101 recall levels, the monotone precision envelope, and the top
    100 predictions per image and class at all scores. AP50 always uses IoU
    0.50 and AP50:95 averages the configured levels. A class without regular
    GT has null AP and is excluded from mAP. An empty mean is reported as 0.

    Operating-point metrics use all predictions at or above the confidence
    cutoff and micro-average counts across classes. ``by_size`` assigns TP
    and FN by GT box area and FP by predicted box area. Small is below 1024
    px², medium is 1024 through 9216 px², and large is above 9216 px². With
    ``image_conditions``, ``by_condition`` repeats the metrics per condition.
    """
    thresholds = tuple(float(threshold) for threshold in iou_thresholds)
    if not thresholds or not all(0 <= threshold <= 1 for threshold in thresholds):
        raise ValueError("iou_thresholds must contain IoU thresholds in [0, 1]")
    if not 0 <= conf_threshold <= 1 or not 0 <= iou_threshold <= 1:
        raise ValueError("conf_threshold and iou_threshold must be in [0, 1]")
    class_names = set(classes)
    if len(class_names) != len(classes):
        raise ValueError("classes must contain unique names")

    by_class: dict[str, dict[_ImageId, _ImageClass]] = {name: {} for name in classes}
    image_ids = predictions_by_image.keys() | ground_truth_by_image.keys()
    # Fix the image order for global score ties, with integers before strings.
    for image_id in sorted(image_ids, key=lambda value: (isinstance(value, str), value)):
        predictions = _group_rows(predictions_by_image.get(image_id, ()), class_names, is_prediction=True)
        truths = _group_rows(ground_truth_by_image.get(image_id, ()), class_names, is_prediction=False)
        for name in predictions.keys() | truths.keys():
            by_class[name][image_id] = _prepare_image_class(predictions.get(name, ()), truths.get(name, ()))

    metrics = _summarize(by_class, thresholds, conf_threshold, iou_threshold)
    if image_conditions is not None:
        condition_images = defaultdict(set)
        for image_id, condition in image_conditions.items():
            if image_id in image_ids:
                condition_images[condition].add(image_id)
        metrics["by_condition"] = {
            condition: _summarize(by_class, thresholds, conf_threshold, iou_threshold, subset)
            for condition, subset in sorted(condition_images.items())
        }
    return metrics
