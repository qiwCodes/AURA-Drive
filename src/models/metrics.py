"""Streaming confusion-matrix metrics for semantic segmentation."""

from __future__ import annotations

from collections.abc import Sequence
from operator import index

import numpy as np
import torch

from src.perception.comma10k import ROAD_CLASS_NAMES, UNKNOWN_CLASS_ID


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros_like(denominator, dtype=np.float64), where=denominator > 0)


def _summarize(confusion: np.ndarray, class_names: tuple[str, ...]) -> dict:
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    correct = confusion.diagonal()
    union = support + predicted - correct
    present = union > 0
    iou = _safe_ratio(correct, union)
    dice = _safe_ratio(2 * correct, support + predicted)
    precision = _safe_ratio(correct, predicted)
    recall = _safe_ratio(correct, support)
    valid_pixels = int(support.sum())
    return {
        "mean_iou": float(iou[present].mean()) if present.any() else 0.0,
        "mean_dice": float(dice[present].mean()) if present.any() else 0.0,
        "pixel_accuracy": int(correct.sum()) / valid_pixels if valid_pixels else 0.0,
        "per_class_iou": dict(zip(class_names, iou.tolist(), strict=True)),
        "per_class_dice": dict(zip(class_names, dice.tolist(), strict=True)),
        "per_class_precision": dict(zip(class_names, precision.tolist(), strict=True)),
        "per_class_recall": dict(zip(class_names, recall.tolist(), strict=True)),
        "per_class_support": dict(zip(class_names, support.tolist(), strict=True)),
        "valid_pixels": valid_pixels,
        "confusion_matrix": confusion.tolist(),
    }


def compute_majority_baseline(
    class_pixel_counts: dict[str, int], class_names: Sequence[str] = ROAD_CLASS_NAMES
) -> dict:
    """Score a constant prediction of the largest class in the supplied counts."""
    names = tuple(class_names)
    counts = np.array([index(class_pixel_counts.get(name, 0)) for name in names], dtype=np.int64)
    if (counts < 0).any():
        raise ValueError("Class pixel counts must be non-negative")
    confusion = np.zeros((len(names), len(names)), dtype=np.int64)
    majority_id = int(counts.argmax()) if counts.any() else None
    if majority_id is not None:
        confusion[:, majority_id] = counts
    return {
        **_summarize(confusion, names),
        "majority_class": names[majority_id] if majority_id is not None else None,
        "majority_class_id": majority_id,
    }


def _to_tensor(values: torch.Tensor | np.ndarray) -> torch.Tensor:
    if isinstance(values, np.ndarray):
        return torch.as_tensor(np.ascontiguousarray(values))
    return values


class SegmentationMetrics:
    """Accumulate counts with true classes as rows and predicted classes as columns.

    Macro IoU and Dice omit classes absent in both the target and the prediction.
    Undefined individual class scores are reported as zero, alongside the support.
    """

    compute_majority_baseline = staticmethod(compute_majority_baseline)

    def __init__(
        self, num_classes: int = 5, class_names: Sequence[str] = ROAD_CLASS_NAMES,
        ignore_index: int = UNKNOWN_CLASS_ID,
    ) -> None:
        self.class_names = tuple(class_names)
        if num_classes <= 0 or len(set(self.class_names)) != num_classes or len(self.class_names) != num_classes:
            raise ValueError("class_names must contain one unique name per class")
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self) -> None:
        self._confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    @torch.no_grad()
    def update(self, preds_or_logits: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray) -> None:
        predictions = _to_tensor(preds_or_logits)
        target = _to_tensor(targets)
        if predictions.ndim == 4:
            if predictions.shape[1] != self.num_classes:
                raise ValueError(f"Logits must have exactly {self.num_classes} channels")
            predictions = predictions.argmax(dim=1)
        if predictions.ndim == 2:
            predictions = predictions.unsqueeze(0)
        if target.ndim == 2:
            target = target.unsqueeze(0)
        if target.ndim != 3 or predictions.shape != target.shape:
            raise ValueError("Predictions and targets must have matching [B, H, W] or [H, W] shapes")
        if any(values.is_floating_point() or values.is_complex() for values in (predictions, target)):
            raise ValueError("Predictions and targets must contain integer class IDs")

        target = target.to(device=predictions.device, dtype=torch.int64)
        valid = target != self.ignore_index
        target = target[valid]
        predictions = predictions.long()[valid]
        classes = self.num_classes
        invalid = (target < 0) | (target >= classes) | (predictions < 0) | (predictions >= classes)
        if invalid.any():
            raise ValueError(f"Class IDs at valid pixels must lie in [0, {classes - 1}]")
        histogram = torch.bincount(classes * target + predictions, minlength=classes**2)
        self._confusion += histogram.reshape(classes, classes).cpu().numpy()

    def compute(self) -> dict:
        return _summarize(self._confusion, self.class_names)
