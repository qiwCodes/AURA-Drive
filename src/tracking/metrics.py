"""Sequence-level CLEAR MOT, Identity and HOTA evaluation for XYXY tracks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import sqrt
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.contracts import BoundingBoxXYXY, TrackingResult, TrackState

from .bytetrack import _box_overlaps, _gated_assignment, _is_integer, _unit_threshold
from .kalman import _validate_image_box

HOTA_ALPHA_THRESHOLDS = tuple(value / 100 for value in range(5, 96, 5))
_TrackId = int | str
_Row = TrackState | Mapping[str, Any]
_Score = float | int


@dataclass(frozen=True, slots=True)
class _EvalBox:
    identity: _TrackId
    bbox: BoundingBoxXYXY
    canonical_class: str | None


@dataclass(frozen=True, slots=True)
class _Frame:
    truth_ids: np.ndarray
    prediction_ids: np.ndarray
    ious: np.ndarray


def _parse_rows(
    rows: Sequence[_Row], *, ground_truth: bool = False,
) -> tuple[list[_EvalBox], list[BoundingBoxXYXY]]:
    boxes, ignore_boxes, seen_ids = [], [], set()
    for row in rows:
        if isinstance(row, TrackState):
            box, identity, name, ignore = row.bbox, row.track_id, row.canonical_class, False
        elif isinstance(row, Mapping):
            box = row.get("bbox")
            identity = row.get("track_id", row.get("id"))
            name = row.get("canonical_class", row.get("class"))
            ignore = ground_truth and row.get("ignore", False)
        else:
            raise ValueError("tracking rows must be TrackState objects or mappings")

        if not isinstance(box, BoundingBoxXYXY):
            try:
                if isinstance(box, Mapping):
                    box = BoundingBoxXYXY(box["x1"], box["y1"], box["x2"], box["y2"])
                else:
                    box = BoundingBoxXYXY(*box)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("each tracking row requires a valid XYXY bbox") from error
        _validate_image_box(box)
        if ignore not in (False, True):
            raise ValueError("ground-truth ignore must be a boolean or 0/1")
        if ignore:
            ignore_boxes.append(box)
            continue
        if not (isinstance(identity, str) or _is_integer(identity)):
            raise ValueError("each tracking row requires an integer or string track_id")
        if identity in seen_ids:
            raise ValueError(f"duplicate track_id {identity!r} in the same frame")
        if name is not None and (not isinstance(name, str) or not name):
            raise ValueError("canonical_class must be a non-empty string when supplied")
        boxes.append(_EvalBox(identity, box, name))
        seen_ids.add(identity)
    return boxes, ignore_boxes


def _eligible(ious: np.ndarray, threshold: float) -> np.ndarray:
    return (ious > 0) & (ious >= threshold)


def _ratio(numerator: float, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


@dataclass(slots=True)
class _ClearEvaluation:
    last_matches: dict[_TrackId, tuple[int, _TrackId]] = field(default_factory=dict)
    hits: Counter[_TrackId] = field(default_factory=Counter)
    matched_predictions: set[_TrackId] = field(default_factory=set)
    occlusion_gaps: set[_TrackId] = field(default_factory=set)
    recovered: set[_TrackId] = field(default_factory=set)
    id_switches: int = 0
    fragmentations: int = 0
    iou_sum: float = 0.0

    def match(
        self, frame_id: int, truths: list[_EvalBox], predictions: list[_EvalBox],
        ious: np.ndarray, threshold: float,
    ) -> list[int]:
        eligible = _eligible(ious, threshold)
        prediction_indices = {box.identity: index for index, box in enumerate(predictions)}
        continued = {}
        for row, truth in enumerate(truths):
            last = self.last_matches.get(truth.identity)
            if last is not None and last[0] == frame_id - 1:
                column = prediction_indices.get(last[1])
                if column is not None and eligible[row, column]:
                    continued[row] = column

        # Preserve previous-frame associations before matching the remaining detections.
        eligible[list(continued), :] = False
        eligible[:, list(continued.values())] = False
        rows, columns = _gated_assignment(ious, eligible)
        matched = continued | dict(zip(rows.tolist(), columns.tolist(), strict=True))
        for row, truth in enumerate(truths):
            column = matched.get(row)
            last = self.last_matches.get(truth.identity)
            if column is None:
                if last is not None:
                    self.occlusion_gaps.add(truth.identity)
                continue
            prediction_id = predictions[column].identity
            if last is not None:
                self.id_switches += prediction_id != last[1]
                if frame_id > last[0] + 1:
                    self.fragmentations += 1
                    self.occlusion_gaps.add(truth.identity)
                    if prediction_id == last[1]:
                        self.recovered.add(truth.identity)
            self.last_matches[truth.identity] = (frame_id, prediction_id)
            self.hits[truth.identity] += 1
            self.matched_predictions.add(prediction_id)
        self.iou_sum += float(ious[list(matched), list(matched.values())].sum())
        return list(matched.values())

    def summarize(self, truths: Counter[_TrackId], predictions: Counter[_TrackId]) -> dict[str, _Score]:
        gt_total, pred_total = truths.total(), predictions.total()
        tp = self.hits.total()
        fp, fn = pred_total - tp, gt_total - tp
        mostly_tracked = sum(5 * self.hits[identity] >= 4 * total for identity, total in truths.items())
        mostly_lost = sum(5 * self.hits[identity] < total for identity, total in truths.items())
        return {
            "tp": tp, "fp": fp, "fn": fn,
            "mota": _ratio(tp - fp - self.id_switches, gt_total),
            "motp": _ratio(self.iou_sum, tp),
            "precision": _ratio(tp, pred_total),
            "recall": _ratio(tp, gt_total),
            "f1": _ratio(2 * tp, gt_total + pred_total),
            "id_switches": self.id_switches,
            "fragmentations": self.fragmentations,
            "false_tracks": len(predictions) - len(self.matched_predictions),
            "mostly_tracked": mostly_tracked,
            "partially_tracked": len(truths) - mostly_tracked - mostly_lost,
            "mostly_lost": mostly_lost,
            "occlusion_gap_tracks": len(self.occlusion_gaps),
            "occlusion_recovered_tracks": len(self.recovered),
            "occlusion_recovery_rate": _ratio(len(self.recovered), len(self.occlusion_gaps)),
        }


def _index_rows(
    rows: list[_EvalBox], id_indices: dict[_TrackId, int], totals: Counter[_TrackId],
) -> np.ndarray:
    identities = [row.identity for row in rows]
    totals.update(identities)
    return np.array([id_indices.setdefault(identity, len(id_indices)) for identity in identities], dtype=np.intp)


def _pair_counts(frames: list[_Frame], shape: tuple[int, int], threshold: float) -> np.ndarray:
    counts = np.zeros(shape, dtype=np.int64)
    for frame in frames:
        rows, columns = np.nonzero(_eligible(frame.ious, threshold))
        counts[frame.truth_ids[rows], frame.prediction_ids[columns]] += 1
    return counts


def _identity_scores(potential: np.ndarray, gt_total: int, pred_total: int) -> dict[str, _Score]:
    # Total trajectory lengths are fixed. Maximizing IDTP minimizes IDFP + IDFN.
    rows, columns = linear_sum_assignment(potential, maximize=True)
    idtp = int(potential[rows, columns].sum())
    return {
        "idtp": idtp, "idfp": pred_total - idtp, "idfn": gt_total - idtp,
        "idf1": _ratio(2 * idtp, gt_total + pred_total),
        "idp": _ratio(idtp, pred_total),
        "idr": _ratio(idtp, gt_total),
    }


def _hota_at_alpha(
    frames: list[_Frame], alpha: float, potential: np.ndarray, support: np.ndarray, total_detections: int,
) -> dict[str, float]:
    # HOTA Eq. (15)–(16): prioritize TP count, potential association, then localization.
    association = potential / (support - potential)
    matches = np.zeros_like(potential)
    localization_weight = 1e-6
    for frame in frames:
        eligible = _eligible(frame.ious, alpha)
        if not eligible.any():
            continue
        alignment = association[np.ix_(frame.truth_ids, frame.prediction_ids)]
        scores = (alignment + localization_weight * frame.ious) / (1 + localization_weight)
        rows, columns = _gated_assignment(scores, eligible)
        matches[frame.truth_ids[rows], frame.prediction_ids[columns]] += 1
    tp = int(matches.sum())
    deta = _ratio(tp, total_detections - tp)
    assa = _ratio(float((matches**2 / (support - matches)).sum()), tp)
    return {"hota": sqrt(deta * assa), "deta": deta, "assa": assa}


def compute_tracking_metrics(
    predictions_by_frame: Mapping[int, Sequence[_Row] | TrackingResult],
    ground_truth_by_frame: Mapping[int, Sequence[_Row]],
    iou_threshold: float = 0.50,
    class_aware: bool = True,
    hota_alpha_thresholds: Sequence[float] = HOTA_ALPHA_THRESHOLDS,
) -> dict[str, Any]:
    """Evaluate one sequence in ascending integer frame order.

    Rows are TrackState objects or mappings with ``track_id`` (or ``id``),
    an XYXY ``bbox`` contract/sequence/mapping, and optionally ``canonical_class``
    (or ``class``). A missing class matches another missing class. Prediction
    frames also accept TrackingResult and score exactly its active_tracks.

    GT rows with ``ignore=True`` need only a box. After CLEAR matching at
    ``iou_threshold``, an unmatched prediction covered by an ignore box at
    that fraction of prediction area is removed from all metrics. Matches
    require positive overlap even at a threshold of zero.

    CLEAR preserves eligible matches from the immediately preceding frame.
    ID switches compare against each GT's last match, including across gaps.
    MOTP is mean matched IoU. GT coverage of at least 80% is mostly tracked,
    below 20% is mostly lost, and the intervening range is partially tracked.
    A resumed match after intervening unmatched or invisible frames counts
    as a fragmentation. Recovery is the fraction of previously matched GT
    identities with a visible miss or a visibility gap followed by reappearance
    that resume the same prediction identity at least once. Unmatched visible
    objects after a gap remain recovery candidates. Undefined ratios are zero.

    Identity matches whole trajectories using all eligible frame overlaps.
    HOTA uses the published per-alpha assignment (Luiten et al., Eq. 15–17)
    and reports means over 0.05 to 0.95 by default, along with ``hota_by_alpha``.
    Scores are fractions and MOTA can be negative.
    """
    threshold = _unit_threshold(iou_threshold, "iou_threshold")
    alphas = tuple(_unit_threshold(alpha, "HOTA alpha") for alpha in hota_alpha_thresholds)
    if not alphas or len(set(alphas)) != len(alphas) or 0 in alphas:
        raise ValueError("hota_alpha_thresholds must contain unique values in (0, 1]")
    frame_ids = predictions_by_frame.keys() | ground_truth_by_frame.keys()
    if not all(_is_integer(frame_id) and frame_id >= 0 for frame_id in frame_ids):
        raise ValueError("frame keys must be non-negative integers")

    frames = []
    truth_indices: dict[_TrackId, int] = {}
    prediction_indices: dict[_TrackId, int] = {}
    truth_totals: Counter[_TrackId] = Counter()
    prediction_totals: Counter[_TrackId] = Counter()
    clear = _ClearEvaluation()
    for frame_id in sorted(frame_ids):
        truths, ignore_boxes = _parse_rows(ground_truth_by_frame.get(frame_id, ()), ground_truth=True)
        prediction_rows = predictions_by_frame.get(frame_id, ())
        if isinstance(prediction_rows, TrackingResult):
            prediction_rows = prediction_rows.active_tracks
        predictions, _ = _parse_rows(prediction_rows)
        prediction_boxes = [row.bbox for row in predictions]
        ious = _box_overlaps([row.bbox for row in truths], prediction_boxes)
        if class_aware:
            true_classes = np.array([row.canonical_class for row in truths], dtype=object)
            pred_classes = np.array([row.canonical_class for row in predictions], dtype=object)
            ious *= true_classes[:, None] == pred_classes

        matched_columns = clear.match(int(frame_id), truths, predictions, ious, threshold)
        if ignore_boxes and predictions:
            overlap = _box_overlaps(prediction_boxes, ignore_boxes, intersection_over_first=True)
            keep = ~_eligible(overlap, threshold).any(axis=1)
            keep[matched_columns] = True
            predictions = [row for row, retained in zip(predictions, keep, strict=True) if retained]
            ious = ious[:, keep]

        frames.append(_Frame(
            _index_rows(truths, truth_indices, truth_totals),
            _index_rows(predictions, prediction_indices, prediction_totals),
            ious,
        ))

    gt_lengths = np.array([truth_totals[identity] for identity in truth_indices], dtype=np.int64)
    pred_lengths = np.array([prediction_totals[identity] for identity in prediction_indices], dtype=np.int64)
    support = gt_lengths[:, None] + pred_lengths
    potential = _pair_counts(frames, support.shape, threshold)
    gt_total, pred_total = truth_totals.total(), prediction_totals.total()
    hota_by_alpha = {}
    for alpha in alphas:
        alpha_potential = potential if alpha == threshold else _pair_counts(frames, support.shape, alpha)
        hota_by_alpha[alpha] = _hota_at_alpha(frames, alpha, alpha_potential, support, gt_total + pred_total)

    return {
        **clear.summarize(truth_totals, prediction_totals),
        **_identity_scores(potential, gt_total, pred_total),
        **{key: sum(values[key] for values in hota_by_alpha.values()) / len(alphas) for key in ("hota", "deta", "assa")},
        "hota_by_alpha": hota_by_alpha,
    }
