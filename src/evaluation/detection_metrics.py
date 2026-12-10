"""Detection metric aggregation definitions and Report 39 reconciliation utilities (F-04).

Exposes exact, Dashboard-consumable metric definitions distinguishing:
- Class-agnostic IoU >= 0.30 matching against visible non-barrier GT agents (visibility >= 0.20)
- Empty-GT frame conventions (recall = 1.0 by convention; precision = 1.0 iff FP == 0 else 0.0)
- Per-frame macro, per-scenario macro, pooled micro (all frames), and populated-GT-only averages
- Exact denominators and strict separation of FP detection counts vs frames containing >= 1 FP
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

DETECTION_METRIC_SCHEMA_VERSION = "6.0.0-detection-aggregation"

DETECTION_METRIC_DEFINITIONS: dict[str, dict[str, Any]] = {
    "matching_convention": {
        "id": "class_agnostic_iou_0.30_visible_non_barrier",
        "title": "Class-Agnostic 2D IoU Matching",
        "formula": "Greedy 1-to-1 match of predicted 2D box to visible non-barrier GT box (visibility_ratio >= 0.20) with IoU >= 0.30, ignoring class label mismatch.",
        "notes": "Because matching is class-agnostic, a vehicle misclassified as truck/car still counts as TP if IoU >= 0.30; class confusion is analyzed separately.",
    },
    "empty_gt_frame_convention": {
        "id": "empty_gt_recall_1_precision_binary",
        "title": "Empty-Ground-Truth Frame Convention",
        "formula": "When visible_gt == 0: frame_recall = 1.0 (convention); frame_precision = 1.0 if FP == 0 else 0.0.",
        "notes": "Because frame_recall = 1.0 on empty scenes, empty-GT scenarios inflate scenario-macro and frame-macro recall unless populated-GT or pooled-micro metrics are reported alongside.",
    },
    "scenario_macro_precision_recall": {
        "id": "scenario_macro_avg",
        "title": "Per-Scenario Macro-Average Precision & Recall",
        "formula": "Unweighted mean of each scenario's mean per-frame precision/recall across S scenarios (denominator = S).",
        "notes": "This is the aggregate reported in Phase 05 Report 39 (`aggregate_summary.mean_det_precision = 0.6589`, `mean_det_recall = 0.9118`, S = 9).",
    },
    "frame_macro_precision_recall": {
        "id": "frame_macro_avg",
        "title": "Per-Frame Macro-Average Precision & Recall",
        "formula": "Unweighted mean of per-frame precision/recall across all N evaluated frames (denominator = N).",
        "notes": "Differs slightly from scenario-macro when scenarios have unequal frame counts (e.g. 41 vs 46 frames).",
    },
    "pooled_micro_precision": {
        "id": "pooled_micro_precision",
        "title": "Pooled Micro-Average Precision",
        "formula": "sum(TP) / (sum(TP) + sum(FP)) across all evaluated frames (denominator = total predicted detections).",
        "notes": "Penalizes multiple false positives inside empty-GT frames directly in the denominator; never inflated by empty-GT zero-FP frames.",
    },
    "pooled_micro_recall": {
        "id": "pooled_micro_recall",
        "title": "Pooled Micro-Average Recall",
        "formula": "sum(TP) / (sum(TP) + sum(FN)) across all evaluated frames (denominator = total visible GT instances).",
        "notes": "Unaffected by empty-GT frames because empty-GT frames contribute 0 TP and 0 FN.",
    },
    "fp_detections_vs_fp_frames": {
        "id": "fp_detections_vs_fp_frames",
        "title": "False-Positive Detection Count vs Frames Containing False Positives",
        "formula": "empty_gt_fp_detections = sum(det_fp on empty-GT frames); empty_gt_frames_with_fp = count(frames where visible_gt == 0 and det_fp > 0).",
        "notes": "A single frame can emit >= 2 FP boxes, so empty_gt_fp_detections can exceed empty_gt_frames (e.g. 64 FP detections across 34 of 41 curved-road frames).",
    },
}


@dataclass(frozen=True)
class DetectionAggregationReport:
    schema_version: str
    total_scenarios: int
    populated_gt_scenarios: int
    empty_gt_scenarios: int
    total_frames: int
    populated_gt_frames: int
    empty_gt_frames: int
    total_tp: int
    total_fp: int
    total_fn: int
    total_predictions_denom: int
    total_gt_instances_denom: int
    populated_gt_tp: int
    populated_gt_fp: int
    populated_gt_fn: int
    empty_gt_fp_detections: int
    empty_gt_frames_with_fp: int | None
    all_frames_with_fp: int | None
    scenario_macro_precision_all: float
    scenario_macro_recall_all: float
    scenario_macro_precision_populated_only: float | None
    scenario_macro_recall_populated_only: float | None
    frame_macro_precision_all: float | None
    frame_macro_recall_all: float | None
    frame_macro_precision_populated_only: float | None
    frame_macro_recall_populated_only: float | None
    pooled_micro_precision_all: float | None
    pooled_micro_recall_all: float | None
    pooled_micro_precision_populated_only: float | None
    pooled_micro_recall_populated_only: float | None
    per_scenario: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "denominators": {
                "total_scenarios": self.total_scenarios,
                "populated_gt_scenarios": self.populated_gt_scenarios,
                "empty_gt_scenarios": self.empty_gt_scenarios,
                "total_frames": self.total_frames,
                "populated_gt_frames": self.populated_gt_frames,
                "empty_gt_frames": self.empty_gt_frames,
                "total_predictions_tp_plus_fp": self.total_predictions_denom,
                "total_gt_instances_tp_plus_fn": self.total_gt_instances_denom,
                "populated_gt_predictions_tp_plus_fp": self.populated_gt_tp + self.populated_gt_fp,
            },
            "counts": {
                "total_tp": self.total_tp,
                "total_fp": self.total_fp,
                "total_fn": self.total_fn,
                "populated_gt_tp": self.populated_gt_tp,
                "populated_gt_fp": self.populated_gt_fp,
                "populated_gt_fn": self.populated_gt_fn,
                "empty_gt_fp_detections": self.empty_gt_fp_detections,
                "empty_gt_frames_with_fp": self.empty_gt_frames_with_fp,
                "all_frames_with_fp": self.all_frames_with_fp,
            },
            "aggregates": {
                "scenario_macro_precision_all": round(self.scenario_macro_precision_all, 4),
                "scenario_macro_recall_all": round(self.scenario_macro_recall_all, 4),
                "scenario_macro_precision_populated_only": (
                    round(self.scenario_macro_precision_populated_only, 4)
                    if self.scenario_macro_precision_populated_only is not None
                    else None
                ),
                "scenario_macro_recall_populated_only": (
                    round(self.scenario_macro_recall_populated_only, 4)
                    if self.scenario_macro_recall_populated_only is not None
                    else None
                ),
                "frame_macro_precision_all": (
                    round(self.frame_macro_precision_all, 4) if self.frame_macro_precision_all is not None else None
                ),
                "frame_macro_recall_all": (
                    round(self.frame_macro_recall_all, 4) if self.frame_macro_recall_all is not None else None
                ),
                "frame_macro_precision_populated_only": (
                    round(self.frame_macro_precision_populated_only, 4)
                    if self.frame_macro_precision_populated_only is not None
                    else None
                ),
                "frame_macro_recall_populated_only": (
                    round(self.frame_macro_recall_populated_only, 4)
                    if self.frame_macro_recall_populated_only is not None
                    else None
                ),
                "pooled_micro_precision_all": (
                    round(self.pooled_micro_precision_all, 4) if self.pooled_micro_precision_all is not None else None
                ),
                "pooled_micro_recall_all": (
                    round(self.pooled_micro_recall_all, 4) if self.pooled_micro_recall_all is not None else None
                ),
                "pooled_micro_precision_populated_only": (
                    round(self.pooled_micro_precision_populated_only, 4)
                    if self.pooled_micro_precision_populated_only is not None
                    else None
                ),
                "pooled_micro_recall_populated_only": (
                    round(self.pooled_micro_recall_populated_only, 4)
                    if self.pooled_micro_recall_populated_only is not None
                    else None
                ),
            },
            "per_scenario": list(self.per_scenario),
            "metric_definitions": DETECTION_METRIC_DEFINITIONS,
        }


def reconcile_detection_metrics(
    scenario_entries: Sequence[Mapping[str, Any]],
    *,
    per_scenario_frame_records: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> DetectionAggregationReport:
    """Compute reconciled macro/micro/per-frame/per-scenario detection aggregates with verified denominators."""
    scen_precs_all: list[float] = []
    scen_recs_all: list[float] = []
    scen_precs_pop: list[float] = []
    scen_recs_pop: list[float] = []

    frame_precs_all: list[float] = []
    frame_recs_all: list[float] = []
    frame_precs_pop: list[float] = []
    frame_recs_pop: list[float] = []

    total_frames = 0
    empty_gt_frames = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    pop_tp = 0
    pop_fp = 0
    pop_fn = 0
    empty_fp_dets = 0
    empty_frames_with_fp: int | None = 0
    all_frames_with_fp: int | None = 0 if per_scenario_frame_records is not None else None

    per_scenario_rows: list[dict[str, Any]] = []
    pop_scenarios = 0
    empty_scenarios = 0

    for entry in scenario_entries:
        sid = str(entry["scenario_id"])
        ns = entry["neural_summary"]
        n_fr = int(ns["frames_evaluated"])
        n_empty = int(ns["empty_gt_frames"])
        tp = int(ns["total_det_tp"])
        fp = int(ns["total_det_fp"])
        fn = int(ns["total_det_fn"])
        empty_fp = int(ns["empty_gt_fp_detections"])
        mp = float(ns["mean_det_precision"])
        mr = float(ns["mean_det_recall"])

        total_frames += n_fr
        empty_gt_frames += n_empty
        total_tp += tp
        total_fp += fp
        total_fn += fn
        empty_fp_dets += empty_fp

        scen_precs_all.append(mp)
        scen_recs_all.append(mr)
        is_all_empty = n_empty == n_fr
        if is_all_empty:
            empty_scenarios += 1
        else:
            pop_scenarios += 1
            scen_precs_pop.append(mp)
            scen_recs_pop.append(mr)

        scen_empty_frames_with_fp: int | None = None
        scen_all_frames_with_fp: int | None = None
        if per_scenario_frame_records is not None:
            if sid not in per_scenario_frame_records:
                raise ValueError(f"per_scenario_frame_records missing required scenario {sid!r}")
            f_recs = per_scenario_frame_records[sid]
            if len(f_recs) != n_fr:
                raise ValueError(
                    f"Incomplete frame records for {sid!r}: got {len(f_recs)} frames, expected {n_fr}"
                )
            rec_tp = sum(int(fr["det_tp"]) for fr in f_recs)
            rec_fp = sum(int(fr["det_fp"]) for fr in f_recs)
            rec_fn = sum(int(fr["det_fn"]) for fr in f_recs)
            rec_empty = sum(1 for fr in f_recs if int(fr["visible_gt_objects"]) == 0)
            rec_empty_fp = sum(int(fr["det_fp"]) for fr in f_recs if int(fr["visible_gt_objects"]) == 0)
            if (rec_tp, rec_fp, rec_fn, rec_empty, rec_empty_fp) != (tp, fp, fn, n_empty, empty_fp):
                raise ValueError(
                    f"Frame records for {sid!r} disagree with scenario summary: "
                    f"frames=(tp={rec_tp}, fp={rec_fp}, fn={rec_fn}, empty={rec_empty}, empty_fp={rec_empty_fp}) vs "
                    f"summary=(tp={tp}, fp={fp}, fn={fn}, empty={n_empty}, empty_fp={empty_fp})"
                )
            scen_empty_frames_with_fp = 0
            scen_all_frames_with_fp = 0
            for fr in f_recs:
                f_gt = int(fr["visible_gt_objects"])
                f_tp = int(fr["det_tp"])
                f_fp = int(fr["det_fp"])
                f_fn = int(fr["det_fn"])
                f_p = float(fr["det_precision"])
                f_r = float(fr["det_recall"])
                frame_precs_all.append(f_p)
                frame_recs_all.append(f_r)
                if f_fp > 0:
                    scen_all_frames_with_fp += 1
                if f_gt == 0:
                    if f_fp > 0:
                        scen_empty_frames_with_fp += 1
                else:
                    pop_tp += f_tp
                    pop_fp += f_fp
                    pop_fn += f_fn
                    frame_precs_pop.append(f_p)
                    frame_recs_pop.append(f_r)
            assert empty_frames_with_fp is not None and all_frames_with_fp is not None
            empty_frames_with_fp += scen_empty_frames_with_fp
            all_frames_with_fp += scen_all_frames_with_fp
        else:
            # Exact algebraic derivation for pure empty-GT scenarios:
            # On every empty-GT frame, precision is 1.0 if FP == 0 else 0.0,
            # so mean_det_precision == (frames_without_fp / n_empty) => frames_with_fp == round((1 - mp) * n_empty).
            if is_all_empty:
                scen_empty_frames_with_fp = int(round((1.0 - mp) * n_empty))
                if empty_frames_with_fp is not None:
                    empty_frames_with_fp += scen_empty_frames_with_fp
            elif n_empty == 0:
                pop_tp += tp
                pop_fp += fp
                pop_fn += fn
                scen_empty_frames_with_fp = 0
            else:
                empty_frames_with_fp = None
                pop_tp += tp
                pop_fp += max(0, fp - empty_fp)
                pop_fn += fn

        micro_p = round(tp / float(tp + fp), 4) if (tp + fp) > 0 else None
        micro_r = round(tp / float(tp + fn), 4) if (tp + fn) > 0 else None
        per_scenario_rows.append(
            {
                "scenario_id": sid,
                "frames_evaluated": n_fr,
                "populated_gt_frames": n_fr - n_empty,
                "empty_gt_frames": n_empty,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "predictions_denom": tp + fp,
                "gt_instances_denom": tp + fn,
                "empty_gt_fp_detections": empty_fp,
                "empty_gt_frames_with_fp": scen_empty_frames_with_fp,
                "all_frames_with_fp": scen_all_frames_with_fp,
                "frame_macro_precision": round(mp, 4),
                "frame_macro_recall": round(mr, 4),
                "micro_precision": micro_p,
                "micro_recall": micro_r,
            }
        )

    # Frame-weighted macro when individual frame records aren't supplied can still be computed exactly
    # because every scenario's mean_det_precision is the arithmetic mean of its frames_evaluated!
    if frame_precs_all:
        f_macro_p_all = float(np.mean(frame_precs_all))
        f_macro_r_all = float(np.mean(frame_recs_all))
        f_macro_p_pop = float(np.mean(frame_precs_pop)) if frame_precs_pop else None
        f_macro_r_pop = float(np.mean(frame_recs_pop)) if frame_recs_pop else None
    else:
        f_macro_p_all = (
            sum(float(e["neural_summary"]["mean_det_precision"]) * int(e["neural_summary"]["frames_evaluated"]) for e in scenario_entries)
            / float(max(1, total_frames))
        )
        f_macro_r_all = (
            sum(float(e["neural_summary"]["mean_det_recall"]) * int(e["neural_summary"]["frames_evaluated"]) for e in scenario_entries)
            / float(max(1, total_frames))
        )
        pop_fr_only = [e for e in scenario_entries if int(e["neural_summary"]["empty_gt_frames"]) == 0]
        pop_fr_tot = sum(int(e["neural_summary"]["frames_evaluated"]) for e in pop_fr_only)
        f_macro_p_pop = (
            sum(float(e["neural_summary"]["mean_det_precision"]) * int(e["neural_summary"]["frames_evaluated"]) for e in pop_fr_only)
            / float(pop_fr_tot)
            if pop_fr_tot > 0
            else None
        )
        f_macro_r_pop = (
            sum(float(e["neural_summary"]["mean_det_recall"]) * int(e["neural_summary"]["frames_evaluated"]) for e in pop_fr_only)
            / float(pop_fr_tot)
            if pop_fr_tot > 0
            else None
        )

    pred_denom = total_tp + total_fp
    gt_denom = total_tp + total_fn
    pop_pred_denom = pop_tp + pop_fp
    pop_gt_denom = pop_tp + pop_fn

    return DetectionAggregationReport(
        schema_version=DETECTION_METRIC_SCHEMA_VERSION,
        total_scenarios=len(scenario_entries),
        populated_gt_scenarios=pop_scenarios,
        empty_gt_scenarios=empty_scenarios,
        total_frames=total_frames,
        populated_gt_frames=total_frames - empty_gt_frames,
        empty_gt_frames=empty_gt_frames,
        total_tp=total_tp,
        total_fp=total_fp,
        total_fn=total_fn,
        total_predictions_denom=pred_denom,
        total_gt_instances_denom=gt_denom,
        populated_gt_tp=pop_tp,
        populated_gt_fp=pop_fp,
        populated_gt_fn=pop_fn,
        empty_gt_fp_detections=empty_fp_dets,
        empty_gt_frames_with_fp=empty_frames_with_fp,
        all_frames_with_fp=all_frames_with_fp,
        scenario_macro_precision_all=float(np.mean(scen_precs_all)) if scen_precs_all else 0.0,
        scenario_macro_recall_all=float(np.mean(scen_recs_all)) if scen_recs_all else 0.0,
        scenario_macro_precision_populated_only=float(np.mean(scen_precs_pop)) if scen_precs_pop else None,
        scenario_macro_recall_populated_only=float(np.mean(scen_recs_pop)) if scen_recs_pop else None,
        frame_macro_precision_all=f_macro_p_all,
        frame_macro_recall_all=f_macro_r_all,
        frame_macro_precision_populated_only=f_macro_p_pop,
        frame_macro_recall_populated_only=f_macro_r_pop,
        pooled_micro_precision_all=(total_tp / float(pred_denom)) if pred_denom > 0 else None,
        pooled_micro_recall_all=(total_tp / float(gt_denom)) if gt_denom > 0 else None,
        pooled_micro_precision_populated_only=(pop_tp / float(pop_pred_denom)) if pop_pred_denom > 0 else None,
        pooled_micro_recall_populated_only=(pop_tp / float(pop_gt_denom)) if pop_gt_denom > 0 else None,
        per_scenario=tuple(per_scenario_rows),
    )
