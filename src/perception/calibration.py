"""Post-hoc segmentation confidence calibration for frozen model logits."""

from __future__ import annotations

import json
from collections.abc import Hashable, Iterable, Iterator
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from .comma10k import ROAD_CLASS_NAMES


_PIXEL_CHUNK = 32_768
_TEMPERATURE_BOUNDS = (0.05, 10.0)
_THRESHOLDS = np.array([0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99])
Logits = np.ndarray | torch.Tensor
_Batch = tuple[Logits, Logits]
_Rows = tuple[np.ndarray, np.ndarray]


def _positive_temperature(temperature: float) -> float:
    if isinstance(temperature, (bool, np.bool_)) or not isinstance(temperature, Real):
        raise ValueError("temperature must be finite and strictly positive")
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and strictly positive")
    return float(temperature)


@dataclass(frozen=True, kw_only=True)
class CalibrationArtifact:
    """Versioned sidecar tied to a frozen checkpoint and a calibration split."""

    schema_version: str = "3.0.0"
    model_id: str
    checkpoint_sha256: str
    method: str = "temperature_scaling"
    temperature: float
    fit_split: str
    fit_sample_count: int
    fit_nll_before: float
    fit_nll_after: float
    argmax_preservation_verified: bool
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "temperature", _positive_temperature(self.temperature))
        if self.schema_version != "3.0.0" or self.method != "temperature_scaling":
            raise ValueError("Unsupported calibration schema version or method")
        if (not isinstance(self.fit_sample_count, Integral) or isinstance(self.fit_sample_count, bool)
                or self.fit_sample_count < 0):
            raise ValueError("fit_sample_count must be a nonnegative integer")
        object.__setattr__(self, "fit_sample_count", int(self.fit_sample_count))
        for name in ("fit_nll_before", "fit_nll_after"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, float(value))
        if not isinstance(self.argmax_preservation_verified, (bool, np.bool_)):
            raise ValueError("argmax_preservation_verified must be boolean")
        object.__setattr__(self, "argmax_preservation_verified", bool(self.argmax_preservation_verified))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        data = json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"
        temporary_path = None
        try:
            with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(data)
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @classmethod
    def load_json(cls, path: str | Path) -> CalibrationArtifact:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Calibration artifact must be a JSON object")
        return cls(**data)


def validate_disjoint_split_ids(fit_ids: Iterable[Hashable], eval_ids: Iterable[Hashable]) -> None:
    """Reject overlap in the supplied validation and evaluation IDs, such as route IDs."""
    overlap = set(fit_ids).intersection(eval_ids)
    if overlap:
        raise ValueError(f"Calibration fit and evaluation splits overlap on {len(overlap)} ID(s)")


def _as_numpy(values: Logits) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        tensor = values.detach().cpu()
        return (tensor.float() if tensor.dtype == torch.bfloat16 else tensor).numpy()
    return np.asarray(values)


def _default_class_axis(logits: Logits) -> int:
    if logits.ndim == 3:
        return -1 if logits.shape[-1] == len(ROAD_CLASS_NAMES) != logits.shape[0] else 0
    if logits.ndim == 4 and logits.shape[-1] != len(ROAD_CLASS_NAMES):
        if isinstance(logits, torch.Tensor) or logits.shape[1] == len(ROAD_CLASS_NAMES):
            return 1
    return -1


def _frames(
    logits: Logits, targets: Logits, *, class_axis: int | None = None,
    num_classes: int | None = None, boundary_mask: np.ndarray | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    """Yield (N,C) samples or channel-last individual image views and their labels."""
    scores = logits if isinstance(logits, torch.Tensor) else np.asarray(logits)
    labels = targets if isinstance(targets, torch.Tensor) else np.asarray(targets)
    if boundary_mask is not None:
        boundary_mask = np.asarray(boundary_mask)
        if boundary_mask.shape != labels.shape or boundary_mask.dtype.kind != "b":
            raise ValueError("boundary_mask must be boolean and match targets")
    if scores.ndim == 4 and labels.ndim == 2 and scores.shape[0] == 1:
        labels = labels[None]
        if boundary_mask is not None:
            boundary_mask = boundary_mask[None]
    if labels.ndim not in (1, 2, 3) or scores.ndim != labels.ndim + 1:
        raise ValueError("Expected pixel targets of shape (N,), (H,W), or (N,H,W)")
    candidates = [axis for axis in range(scores.ndim)
                  if scores.shape[:axis] + scores.shape[axis + 1:] == labels.shape
                  and (num_classes is None or scores.shape[axis] == num_classes)]
    if class_axis is None:
        # Use CHW for ambiguous single images and NHWC for ambiguous batches.
        preferred = 0 if labels.ndim == 2 else scores.ndim - 1
        axis = preferred if preferred in candidates else next(iter(candidates), -1)
    elif isinstance(class_axis, Integral) and -scores.ndim <= class_axis < scores.ndim and class_axis % scores.ndim in candidates:
        axis = class_axis % scores.ndim
    else:
        axis = -1
    if axis < 0 or scores.shape[axis] < 2:
        raise ValueError("logits shape or class axis does not match targets and classes")
    scores = scores.movedim(axis, -1) if isinstance(scores, torch.Tensor) else np.moveaxis(scores, axis, -1)
    # Transfer one image at a time even when the input is a device-resident batch.
    if labels.ndim != 3:
        scores, labels = scores[None], labels[None]
        if boundary_mask is not None:
            boundary_mask = boundary_mask[None]
    for index, (frame_scores, frame_targets) in enumerate(zip(scores, labels, strict=True)):
        frame_scores, frame_targets = _as_numpy(frame_scores), _as_numpy(frame_targets)
        if frame_scores.dtype.kind not in "fiu" or frame_targets.dtype.kind not in "iu":
            raise ValueError("logits must be real numbers and targets must be integer class IDs")
        yield frame_scores, frame_targets, None if boundary_mask is None else boundary_mask[index]


def _semantic_boundaries(labels: np.ndarray, classes: int, ignore_index: int) -> np.ndarray:
    """3×3 label gradient with masked-out centers and neighbors at ignored pixels."""
    if labels.ndim == 1:
        return np.zeros(labels.shape, dtype=bool)
    valid = labels != ignore_index
    labels = labels.astype(np.int64, copy=False)
    low = minimum_filter(np.where(valid, labels, classes), size=3)
    high = maximum_filter(np.where(valid, labels, -1), size=3)
    return valid & (low != high)


def _valid_rows(scores: np.ndarray, labels: np.ndarray, valid: np.ndarray) -> _Rows:
    targets = labels[valid]
    if np.any(targets < 0) or np.any(targets >= scores.shape[-1]):
        raise ValueError("target class ID is outside the logits class axis")
    rows = scores[valid]
    if not np.isfinite(rows).all():
        raise ValueError("logits for non-ignored targets must be finite")
    return rows, targets.astype(np.intp, copy=False)


def _chunk_bounds(labels: np.ndarray) -> Iterator[tuple[int, int]]:
    row_width = labels.shape[1] if labels.ndim == 2 else 1
    step = max(1, _PIXEL_CHUNK // max(1, row_width))
    for start in range(0, len(labels), step):
        yield start, min(start + step, len(labels))


def _centered_scaled(rows: np.ndarray, temperature: float) -> np.ndarray:
    scaled = rows.astype(np.float64, copy=True)
    with np.errstate(over="ignore"):
        scaled -= scaled.max(axis=1, keepdims=True)
        scaled /= temperature
    if not np.isfinite(scaled).all():
        raise ValueError("logit margins exceed the representable range at this temperature")
    return scaled


def _sample_frame(
    scores: np.ndarray, labels: np.ndarray, ignore_index: int, budget: int, rng: np.random.Generator,
) -> _Rows:
    valid = labels != ignore_index
    rows, targets = _valid_rows(scores, labels, valid)
    if len(rows) <= budget:
        return rows, targets
    strata = 2 * targets + _semantic_boundaries(labels, scores.shape[-1], ignore_index)[valid]
    groups, counts = np.unique(strata, return_counts=True)
    if len(groups) > budget:
        indices = rng.choice(len(rows), budget, replace=False)
    else:
        # Give each stratum a sample, then allocate the rest in proportion to its size.
        shares = (counts - 1) * ((budget - len(groups)) / (len(rows) - len(groups)))
        quotas = shares.astype(np.intp) + 1
        extra = np.argsort(quotas - 1 - shares, kind="stable")[:budget - quotas.sum()]
        quotas[extra] += 1
        indices = np.concatenate([
            rng.choice(np.flatnonzero(strata == group), quota, replace=False)
            for group, quota in zip(groups, quotas, strict=True)
        ])
    return rows[indices], targets[indices]


class TemperatureScaler:
    """Fit scalar temperature by bounded minimization of the sample's exact NLL.

    ``fit_from_logits`` uses every valid pixel. ``fit_streaming`` takes batches
    of ``(logits, targets)`` and retains a seeded, class/boundary-stratified
    sample per image. Its global reservoir caps the number of retained rows.
    The reported fit count and losses refer to the retained sample.
    """

    def __init__(self, *, seed: int = 42, samples_per_frame: int = 4096, max_fit_samples: int = 4_096_000) -> None:
        for count in (samples_per_frame, max_fit_samples):
            if not isinstance(count, Integral) or isinstance(count, bool) or count < 1:
                raise ValueError("sampling limits must be positive integers")
        self.seed = seed
        self.samples_per_frame = int(samples_per_frame)
        self.max_fit_samples = int(max_fit_samples)
        self.temperature = 1.0
        self.fit_sample_count = 0
        self.fit_nll_before: float | None = None
        self.fit_nll_after: float | None = None
        self.argmax_preservation_verified = False

    @staticmethod
    def calibrate_logits(logits: Logits, temperature: float) -> Logits:
        return logits / _positive_temperature(temperature)

    @staticmethod
    def calibrate_probabilities(logits: Logits, temperature: float, *, class_axis: int | None = None) -> Logits:
        """Compute softmax using the class axis inferred for standard segmentation layouts."""
        axis = _default_class_axis(logits) if class_axis is None else class_axis
        temperature = _positive_temperature(temperature)
        if isinstance(logits, torch.Tensor):
            centered = logits - logits.amax(dim=axis, keepdim=True)
            return (centered / temperature).softmax(dim=axis)
        scores = np.asarray(logits, dtype=np.float64)
        weights = np.exp((scores - scores.max(axis=axis, keepdims=True)) / temperature)
        return weights / weights.sum(axis=axis, keepdims=True)

    @staticmethod
    def verify_argmax_preserved(logits: Logits, temperature: float, *, class_axis: int | None = None) -> bool:
        axis = _default_class_axis(logits) if class_axis is None else class_axis
        scaled = TemperatureScaler.calibrate_logits(logits, temperature)
        if isinstance(logits, torch.Tensor):
            return torch.equal(logits.argmax(dim=axis), scaled.argmax(dim=axis))
        return bool(np.array_equal(logits.argmax(axis=axis), scaled.argmax(axis=axis)))

    def fit_from_logits(
        self, logits: Logits, targets: Logits, ignore_index: int = 255, *, class_axis: int | None = None,
    ) -> float:
        chunks = []
        for scores, labels, _ in _frames(logits, targets, class_axis=class_axis):
            for start, stop in _chunk_bounds(labels):
                chunk_labels = labels[start:stop]
                chunks.append(_valid_rows(scores[start:stop], chunk_labels, chunk_labels != ignore_index))
        return self._fit(chunks)

    def fit_streaming(
        self, batch_iterator: Iterable[_Batch], ignore_index: int = 255, *, class_axis: int | None = None,
    ) -> float:
        rng = np.random.default_rng(self.seed)
        chunks: list[_Rows] = []
        reservoir: _Rows | None = None
        seen = 0
        classes = None
        capacity = self.max_fit_samples
        for logits, targets in batch_iterator:
            for scores, labels, _ in _frames(logits, targets, class_axis=class_axis, num_classes=classes):
                classes = scores.shape[-1]
                rows, truth = _sample_frame(scores, labels, ignore_index, min(capacity, self.samples_per_frame), rng)
                if not len(rows):
                    continue
                if seen + len(rows) <= capacity:
                    chunks.append((rows, truth))
                else:
                    if reservoir is None:
                        fill = capacity - seen
                        chunks.append((rows[:fill], truth[:fill]))
                        reservoir = (np.concatenate([x for x, _ in chunks]), np.concatenate([y for _, y in chunks]))
                        chunks.clear()
                        rows, truth = rows[fill:], truth[fill:]
                        seen = capacity
                    # Merge the reservoir and the new block without copying the prior sample on every frame.
                    count = rng.hypergeometric(len(rows), seen, capacity)
                    if count:
                        old = rng.choice(capacity, count, replace=False)
                        new = rng.choice(len(rows), count, replace=False)
                        stored, stored_truth = reservoir
                        if not np.can_cast(rows.dtype, stored.dtype):
                            stored = stored.astype(np.result_type(stored, rows))
                            reservoir = stored, stored_truth
                        stored[old], stored_truth[old] = rows[new], truth[new]
                seen += len(rows)
        return self._fit(chunks if reservoir is None else [reservoir])

    def _fit(self, chunks: list[_Rows]) -> float:
        batches = [(rows[start:start + _PIXEL_CHUNK], truth[start:start + _PIXEL_CHUNK])
                   for rows, truth in chunks for start in range(0, len(rows), _PIXEL_CHUNK)]
        count = sum(len(rows) for rows, _ in batches)
        if not count:
            raise ValueError("Temperature fitting requires at least one non-ignored pixel")

        def nll(temperature: float) -> float:
            total = 0.0
            for rows, truth in batches:
                scaled = _centered_scaled(rows, temperature)
                terms = np.log(np.exp(scaled).sum(axis=1)) - scaled[np.arange(len(rows)), truth]
                total += float(np.sum(terms / count))
            return total

        before = nll(1.0)
        result = minimize_scalar(nll, bounds=_TEMPERATURE_BOUNDS, method="bounded")
        if not result.success:
            raise RuntimeError(f"Temperature optimization failed: {result.message}")
        temperature, after = min(
            [(1.0, before), (float(result.x), float(result.fun))]
            + [(limit, nll(limit)) for limit in _TEMPERATURE_BOUNDS], key=lambda candidate: candidate[1],
        )
        self.argmax_preservation_verified = all(self.verify_argmax_preserved(rows, temperature) for rows, _ in batches)
        self.temperature, self.fit_sample_count = temperature, count
        self.fit_nll_before, self.fit_nll_after = before, after
        return temperature

    def evaluate_streaming(
        self, batch_iterator: Iterable[_Batch | tuple[Logits, Logits, np.ndarray]], *,
        temperature: float | None = None, num_bins: int = 15, class_names: tuple[str, ...] = ROAD_CLASS_NAMES,
        ignore_index: int = 255, class_axis: int | None = None,
        fit_ids: Iterable[Hashable] | None = None, eval_ids: Iterable[Hashable] | None = None,
    ) -> dict[str, Any]:
        """Evaluate the selected temperature on every eligible pixel in a held-out stream."""
        if (fit_ids is None) != (eval_ids is None):
            raise ValueError("Provide both fit and evaluation split IDs to check for overlap")
        if fit_ids is not None and eval_ids is not None:
            validate_disjoint_split_ids(fit_ids, eval_ids)
        temperature = self.temperature if temperature is None else _positive_temperature(temperature)
        accumulator = CalibrationAccumulator(num_bins, class_names, ignore_index)
        for logits, targets, *boundary in batch_iterator:
            if len(boundary) > 1:
                raise ValueError("Evaluation batches require logits, targets, and an optional boundary mask")
            accumulator.update_from_logits(logits, targets, temperature=temperature,
                                           boundary_mask=boundary[0] if boundary else None, class_axis=class_axis)
        return accumulator.compute()


class _ReliabilityStats:
    def __init__(self, edges: np.ndarray) -> None:
        self.edges = edges
        self.bin_counts = np.zeros(len(edges) - 1, dtype=np.int64)
        self.bin_conf_sum = np.zeros_like(self.bin_counts, dtype=np.float64)
        self.bin_acc_sum = np.zeros_like(self.bin_conf_sum)
        self.nll_sum = self.brier_sum = 0.0

    def update(self, confidence: np.ndarray, event: np.ndarray, nll: np.ndarray, brier: np.ndarray) -> None:
        size = len(self.bin_counts)
        index = np.minimum(np.searchsorted(self.edges, confidence, side="right") - 1, size - 1)
        self.bin_counts += np.bincount(index, minlength=size)
        self.bin_conf_sum += np.bincount(index, weights=confidence, minlength=size)
        self.bin_acc_sum += np.bincount(index, weights=event, minlength=size)
        self.nll_sum += float(nll.sum())
        self.brier_sum += float(brier.sum())

    def compute(self) -> dict[str, Any]:
        count = int(self.bin_counts.sum())
        worst_gap, worst_index, weighted_gap = -1.0, None, 0.0
        bins = []
        for index, n in enumerate(self.bin_counts.tolist()):
            mean_conf = empirical_acc = gap = None
            fraction = n / count if count else 0.0
            if n:
                mean_conf, empirical_acc = float(self.bin_conf_sum[index] / n), float(self.bin_acc_sum[index] / n)
                gap = abs(mean_conf - empirical_acc)
                weighted_gap += fraction * gap
                if gap > worst_gap:
                    worst_gap, worst_index = gap, index
            bins.append({"bin_lo": float(self.edges[index]), "bin_hi": float(self.edges[index + 1]),
                         "count": n, "fraction": fraction, "mean_conf": mean_conf,
                         "empirical_acc": empirical_acc, "gap": gap})
        return {
            "sample_count": count, "ece": weighted_gap if count else None, "mce": worst_gap if count else None,
            "mce_bin_index": worst_index, "mce_bin_count": 0 if worst_index is None else bins[worst_index]["count"],
            "accuracy": float(self.bin_acc_sum.sum()) / count if count else None,
            "mean_confidence": float(self.bin_conf_sum.sum()) / count if count else None,
            "nll": self.nll_sum / count if count else None, "brier": self.brier_sum / count if count else None,
            "bin_counts": self.bin_counts.tolist(), "bin_conf_sum": self.bin_conf_sum.tolist(),
            "bin_acc_sum": self.bin_acc_sum.tolist(), "bins": bins,
        }


class CalibrationAccumulator:
    """Stream exact binned metrics with O(classes × bins) retained state.

    The global, boundary, and predicted-class reports use top-label confidence,
    multiclass NLL, and Brier summed across classes. In each one-vs-rest report,
    confidence is P(class), the empirical frequency is the class positive rate,
    and both losses are binary. Bin edges are left-closed, with 1 in the last bin.
    Background share sums the ground-truth shares of road and undrivable.
    """

    def __init__(self, num_bins: int = 15, class_names: tuple[str, ...] = ROAD_CLASS_NAMES, ignore_index: int = 255) -> None:
        if not isinstance(num_bins, Integral) or isinstance(num_bins, bool) or num_bins < 1:
            raise ValueError("num_bins must be a positive integer")
        if len(class_names) < 2 or any(not isinstance(name, str) for name in class_names) or len(set(class_names)) != len(class_names):
            raise ValueError("class_names requires at least two distinct class names")
        if not isinstance(ignore_index, Integral) or isinstance(ignore_index, bool):
            raise ValueError("ignore_index must be an integer label")
        self.num_bins = int(num_bins)
        self.class_names = tuple(class_names)
        self.ignore_index = int(ignore_index)
        edges = np.linspace(0, 1, num_bins + 1)
        self._global = _ReliabilityStats(edges)
        self._boundary = _ReliabilityStats(edges)
        self._ovr = [_ReliabilityStats(edges) for _ in self.class_names]
        self._predicted = [_ReliabilityStats(edges) for _ in self.class_names]
        self._coverage = np.zeros(len(_THRESHOLDS) + 1, dtype=np.int64)
        self._coverage_correct = np.zeros_like(self._coverage)

    def update_from_logits(
        self, logits_chw_or_nhwc: Logits, targets_hw: Logits, *, temperature: float = 1.0,
        boundary_mask: np.ndarray | None = None, class_axis: int | None = None,
    ) -> None:
        temperature = _positive_temperature(temperature)
        for scores, labels, boundary in _frames(logits_chw_or_nhwc, targets_hw, class_axis=class_axis,
                                               num_classes=len(self.class_names), boundary_mask=boundary_mask):
            for start, stop in _chunk_bounds(labels):
                region = labels[start:stop]
                valid = region != self.ignore_index
                if not valid.any():
                    continue
                rows, truth = _valid_rows(scores[start:stop], region, valid)
                if boundary is None:
                    # Include one row of halo to keep gradients exact at chunk edges.
                    lo, hi = max(0, start - 1), min(len(labels), stop + 1)
                    auto = _semantic_boundaries(labels[lo:hi], scores.shape[-1], self.ignore_index)
                    is_boundary = auto[start - lo:stop - lo][valid]
                else:
                    is_boundary = boundary[start:stop][valid]
                self._update_rows(rows, truth, is_boundary, temperature)

    def _update_rows(self, rows: np.ndarray, truth: np.ndarray, boundary: np.ndarray, temperature: float) -> None:
        scaled = _centered_scaled(rows, temperature)
        probabilities = np.exp(scaled)
        normalizer = probabilities.sum(axis=1)
        probabilities /= normalizer[:, None]
        log_normalizer = np.log(normalizer)
        index = np.arange(len(rows))
        predicted = rows.argmax(axis=1)
        conf = probabilities[index, predicted]
        correct = predicted == truth
        nll = log_normalizer - scaled[index, truth]
        errors = probabilities.copy()
        errors[index, truth] -= 1
        np.square(errors, out=errors)
        brier = errors.sum(axis=1)
        self._global.update(conf, correct, nll, brier)
        self._boundary.update(conf[boundary], correct[boundary], nll[boundary], brier[boundary])
        coverage_index = np.searchsorted(_THRESHOLDS, conf, side="right")
        self._coverage += np.bincount(coverage_index, minlength=len(self._coverage))
        self._coverage_correct += np.bincount(coverage_index[correct], minlength=len(self._coverage))

        # Compute the complement of top probability in log space, even when it rounds to 1.
        scaled[index, predicted] = -np.inf
        top_complement_nll = log_normalizer - logsumexp(scaled, axis=1)
        for c, (ovr, pred) in enumerate(zip(self._ovr, self._predicted, strict=True)):
            positive, selected = truth == c, predicted == c
            probability = probabilities[:, c]
            loss = np.empty_like(probability)
            loss[positive] = nll[positive]
            loss[selected & ~positive] = top_complement_nll[selected & ~positive]
            others = ~(selected | positive)
            loss[others] = -np.log1p(-probability[others])
            ovr.update(probability, positive, loss, errors[:, c])
            pred.update(conf[selected], correct[selected], nll[selected], brier[selected])

    def compute(self) -> dict[str, Any]:
        global_stats = self._global.compute()
        count = global_stats["sample_count"]
        classwise = {}
        for name, ovr, pred in zip(self.class_names, self._ovr, self._predicted, strict=True):
            stats = ovr.compute()
            predicted = pred.compute()
            classwise[name] = {"pixel_share": stats.pop("accuracy"),
                               "predicted_pixel_share": predicted["sample_count"] / count if count else None,
                               "one_vs_rest": stats, "predicted_class": predicted}
        background = {name: classwise[name]["pixel_share"] for name in ("road", "undrivable") if name in classwise}
        dominant = max(background, key=background.get) if count and background else None
        retained = np.cumsum(self._coverage[::-1])[::-1][1:].tolist()
        accurate = np.cumsum(self._coverage_correct[::-1])[::-1][1:].tolist()
        curve = [{"threshold": threshold, "count": n, "coverage": n / count if count else 0.0,
                  "selective_accuracy": correct / n if n else None}
                 for threshold, n, correct in zip(_THRESHOLDS.tolist(), retained, accurate, strict=True)]
        return {"num_bins": self.num_bins, "ignore_index": self.ignore_index, "global": global_stats,
                "classwise": classwise, "boundary": self._boundary.compute(), "confidence_vs_coverage": curve,
                "background_pixel_share": sum(background.values()) if count and background else None,
                "dominant_background_class": dominant,
                "dominant_background_pixel_share": None if dominant is None else background[dominant]}
