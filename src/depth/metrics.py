"""Evaluate relative inverse depth against independent metric ground truth.

Larger predictions should agree with larger inverse ground-truth depth. The
``ssi_*`` error metrics are affine-aligned evaluation diagnostics. Each fit
uses the ground truth of that frame and serves offline evaluation only.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import isfinite, sqrt
from numbers import Integral
from typing import TypedDict

import numpy as np
from scipy.stats import kendalltau, rankdata

_RANGES = ("near", "mid", "far")
_KENDALL_SAMPLE_LIMIT = 2048
_PAIR_MIN_SEPARATION = 0.05


class _SSIMetrics(TypedDict):
    ssi_abs_rel: float | None
    ssi_delta1: float | None
    ssi_delta2: float | None
    ssi_rmse: float | None
    ssi_aligned_pixels: int


class _SliceMetrics(_SSIMetrics):
    spearman_rho: float | None
    kendall_tau: float | None
    pairwise_order_acc: float | None
    correct_pairs: int
    eligible_pairs: int
    valid_gt_pixels: int
    evaluated_pixels: int


class _FrameMetrics(_SliceMetrics):
    total_pixels: int
    finite_pred_pixels: int
    finite_ratio: float
    range_bins: dict[str, _SliceMetrics]


class _AggregateMetrics(_FrameMetrics):
    frame_count: int


def _spearman_rho(pred: np.ndarray, gt_inverse: np.ndarray) -> float | None:
    if pred.size < 2:
        return None
    pred_rank, gt_rank = rankdata(pred), rankdata(gt_inverse)
    pred_rank -= pred_rank.mean()
    gt_rank -= gt_rank.mean()
    denominator = sqrt(float((pred_rank @ pred_rank) * (gt_rank @ gt_rank)))
    if denominator == 0:
        return None
    return float(np.clip((pred_rank @ gt_rank) / denominator, -1, 1))


def _kendall_tau(pred: np.ndarray, gt_inverse: np.ndarray, rng: np.random.Generator) -> float | None:
    if pred.size < 2:
        return None
    if pred.size > _KENDALL_SAMPLE_LIMIT:
        sample = rng.choice(pred.size, size=_KENDALL_SAMPLE_LIMIT, replace=False)
        pred, gt_inverse = pred[sample], gt_inverse[sample]
    tau = float(kendalltau(pred, gt_inverse, variant="b").statistic)
    return tau if isfinite(tau) else None


def _pair_counts(
    pred: np.ndarray, z: np.ndarray, num_pairs: int, rng: np.random.Generator,
) -> tuple[int, int]:
    n = pred.size
    if n < 2 or num_pairs == 0:
        return 0, 0
    if n * (n - 1) // 2 <= num_pairs:
        i, j = np.triu_indices(n, k=1)
    else:
        i = rng.integers(n, size=num_pairs)
        j = rng.integers(n - 1, size=num_pairs)
        j += j >= i  # Sample distinct endpoints uniformly within each pair.

    z_i, z_j = z[i], z[j]
    eligible = np.abs(z_i - z_j) / np.maximum(z_i, z_j) >= _PAIR_MIN_SEPARATION
    pred_i, pred_j = pred[i], pred[j]
    correct = ((pred_i > pred_j) & (z_i < z_j)) | ((pred_i < pred_j) & (z_i > z_j))
    return int(np.count_nonzero(eligible & correct)), int(np.count_nonzero(eligible))


def _fit_aligned_depth(pred: np.ndarray, gt_inverse: np.ndarray, max_depth: float) -> np.ndarray | None:
    if pred.size < 2:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        centered = pred - pred.mean()
        sum_squares = float(centered @ centered)
        if not isfinite(sum_squares) or sum_squares <= 0:
            return None
        gt_mean = gt_inverse.mean()
        scale = float(centered @ (gt_inverse - gt_mean)) / sum_squares
        if not isfinite(scale) or scale <= 0:
            return None
        # Evaluate scale * pred + shift in centered form for numerical stability.
        aligned_inverse = gt_mean + scale * centered
        if not np.isfinite(aligned_inverse).all():
            return None
        # The inverse floor also counts nonpositive fits as far predictions.
        return 1.0 / np.maximum(aligned_inverse, 1.0 / max_depth)


def _ssi_errors(aligned: np.ndarray | None, z: np.ndarray) -> _SSIMetrics:
    if aligned is None or not z.size:
        return dict(ssi_abs_rel=None, ssi_delta1=None, ssi_delta2=None, ssi_rmse=None, ssi_aligned_pixels=0)
    residual = aligned - z
    delta = np.maximum(aligned / z, z / aligned)
    return {
        "ssi_abs_rel": float(np.mean(np.abs(residual) / z)),
        "ssi_delta1": float(np.mean(delta < 1.25)),
        "ssi_delta2": float(np.mean(delta < 1.25**2)),
        "ssi_rmse": sqrt(float(np.mean(residual**2))),
        "ssi_aligned_pixels": z.size,
    }


def _slice_metrics(
    pred: np.ndarray,
    z: np.ndarray,
    aligned: np.ndarray | None,
    valid_gt_pixels: int,
    num_pairs: int,
    rng: np.random.Generator,
) -> _SliceMetrics:
    inverse = 1.0 / z
    correct, eligible = _pair_counts(pred, z, num_pairs, rng)
    return {
        "spearman_rho": _spearman_rho(pred, inverse),
        "kendall_tau": _kendall_tau(pred, inverse, rng),
        "pairwise_order_acc": correct / eligible if eligible else None,
        "correct_pairs": correct,
        "eligible_pairs": eligible,
        "valid_gt_pixels": valid_gt_pixels,
        "evaluated_pixels": pred.size,
        **_ssi_errors(aligned, z),
    }


def _range_masks(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    near, far = z < 15, z > 40
    return near, ~(near | far), far


def evaluate_relative_depth_frame(
    pred_rel_inv_depth: np.ndarray,
    gt_metric_depth: np.ndarray,
    valid_mask: np.ndarray | None = None,
    min_depth: float = 1.0,
    max_depth: float = 80.0,
    num_pairs: int = 5000,
    seed: int = 42,
) -> _FrameMetrics:
    """Score aligned maps. Decode KITTI uint16 ground truth to meters first.

    Eligible ground truth is finite, positive, within the inclusive depth
    limits, and inside the optional mask. ``valid_gt_pixels`` counts these
    pixels before checking predictions. ``evaluated_pixels`` counts their
    finite predictions. ``finite_ratio`` measures the entire prediction map.

    Ranks use inverse ground truth. Kendall tau-b samples up to 2048 pixels.
    Pairwise accuracy enumerates small sets or samples up to ``num_pairs``
    candidates with replacement, keeping pairs separated by at least 5% of
    the farther depth. Prediction ties count as incorrect. Undefined scores
    are None. SSI fits a single positive-scale least-squares alignment in
    inverse depth, then caps the inverted depth at ``max_depth``. The near
    (<15 m), mid (15–40 m inclusive), and far (>40 m) bins reuse that fit.
    """
    if not 0 <= min_depth <= max_depth or not 0 < max_depth < float("inf"):
        raise ValueError("Depth limits must be finite with 0 <= min_depth <= max_depth and max_depth > 0")
    if not isinstance(num_pairs, Integral) or isinstance(num_pairs, bool) or num_pairs < 0:
        raise ValueError("num_pairs must be a non-negative integer")
    pred, gt = np.asarray(pred_rel_inv_depth), np.asarray(gt_metric_depth)
    if pred.shape != gt.shape:
        raise ValueError("Prediction and ground truth must have the same spatial shape")
    if pred.dtype.kind not in "fiu" or gt.dtype.kind not in "fiu":
        raise ValueError("Prediction and ground truth must contain real numeric values")

    gt_valid = np.isfinite(gt) & (gt > 0) & (gt >= min_depth) & (gt <= max_depth)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != gt.shape:
            raise ValueError("valid_mask must have the same spatial shape as ground truth")
        gt_valid &= mask
    finite_pred = np.isfinite(pred)
    pred_at_gt = finite_pred[gt_valid]
    gt_z = gt[gt_valid].astype(np.float64, copy=False)
    z, pred_values = gt_z[pred_at_gt], pred[gt_valid & finite_pred].astype(np.float64, copy=False)
    aligned = _fit_aligned_depth(pred_values, 1.0 / z, max_depth)
    rng = np.random.default_rng(seed)
    overall = _slice_metrics(pred_values, z, aligned, gt_z.size, num_pairs, rng)

    range_bins = {}
    for name, gt_bin, evaluated_bin in zip(_RANGES, _range_masks(gt_z), _range_masks(z), strict=True):
        range_bins[name] = _slice_metrics(
            pred_values[evaluated_bin], z[evaluated_bin], None if aligned is None else aligned[evaluated_bin],
            int(np.count_nonzero(gt_bin)), num_pairs, rng,
        )
    finite_count = int(np.count_nonzero(finite_pred))
    return {
        **overall,
        "total_pixels": pred.size,
        "finite_pred_pixels": finite_count,
        "finite_ratio": finite_count / pred.size if pred.size else 0.0,
        "range_bins": range_bins,
    }


def _mean(values: Iterable[float | None]) -> float | None:
    defined = [value for value in values if value is not None]
    return sum(defined) / len(defined) if defined else None


def _weighted_mean(values: Iterable[tuple[float | None, int]], *, rmse: bool = False) -> float | None:
    total, count = 0.0, 0
    for value, weight in values:
        if value is not None:
            total += (value**2 if rmse else value) * weight
            count += weight
    if count == 0:
        return None
    return sqrt(total / count) if rmse else total / count


def _aggregate_slices(rows: Sequence[_SliceMetrics]) -> _SliceMetrics:
    correct = sum(row["correct_pairs"] for row in rows)
    eligible = sum(row["eligible_pairs"] for row in rows)
    return {
        "spearman_rho": _mean(row["spearman_rho"] for row in rows),
        "kendall_tau": _mean(row["kendall_tau"] for row in rows),
        "pairwise_order_acc": correct / eligible if eligible else None,
        "correct_pairs": correct,
        "eligible_pairs": eligible,
        "valid_gt_pixels": sum(row["valid_gt_pixels"] for row in rows),
        "evaluated_pixels": sum(row["evaluated_pixels"] for row in rows),
        "ssi_aligned_pixels": sum(row["ssi_aligned_pixels"] for row in rows),
        "ssi_abs_rel": _weighted_mean((row["ssi_abs_rel"], row["ssi_aligned_pixels"]) for row in rows),
        "ssi_delta1": _weighted_mean((row["ssi_delta1"], row["ssi_aligned_pixels"]) for row in rows),
        "ssi_delta2": _weighted_mean((row["ssi_delta2"], row["ssi_aligned_pixels"]) for row in rows),
        "ssi_rmse": _weighted_mean(((row["ssi_rmse"], row["ssi_aligned_pixels"]) for row in rows), rmse=True),
    }


def aggregate_relative_depth_metrics(frame_metrics: Iterable[_FrameMetrics]) -> _AggregateMetrics:
    """Average ranks per contributing frame and pool pair and SSI pixel counts.

    Undefined metrics contribute no support. Pooled RMSE is the square root
    of the pixel-weighted mean of the frame mean squared errors.
    """
    rows = list(frame_metrics)
    pixels = sum(row["total_pixels"] for row in rows)
    finite = sum(row["finite_pred_pixels"] for row in rows)
    return {
        **_aggregate_slices(rows),
        "frame_count": len(rows),
        "total_pixels": pixels,
        "finite_pred_pixels": finite,
        "finite_ratio": finite / pixels if pixels else 0.0,
        "range_bins": {name: _aggregate_slices([row["range_bins"][name] for row in rows]) for name in _RANGES},
    }
