"""Additive route endpoints and coverage-aware executed occupancy summaries."""

from collections import Counter


def summarize_occupancy(ticks) -> dict:
    samples = [tick.executed_occupancy for tick in ticks if tick.executed_occupancy is not None]
    states = Counter(sample["status"] for sample in samples)
    intervals = Counter(sample["interval_status"] for sample in samples)
    counts = {}
    for key in ("unknown", "occluded", "initial_unknown", "initial_occluded", "entered_unknown", "entered_occluded",
                "swept_unknown", "swept_occluded"):
        field = [r[key] for r in samples]
        measured = sum(v is not None for v in field)
        counts[key] = {"positive": sum(v is True for v in field) if measured else None, "measured": measured}
    return {
        "schema_version": "7.1.0-executed-occupancy", "samples": len(samples),
        "status": ("measured" if samples and states["measured"] == len(samples) and not set(intervals) - {"initial", "measured"}
                   else "indeterminate" if samples else "unavailable"),
        "point_status_counts": dict(states), "interval_status_counts": dict(intervals),
        "metrics": counts,
    }


def route_metrics(evaluation, spec, thresholds, occupancy: dict) -> dict:
    checks = evaluation.threshold_check.checks
    outcome = evaluation.outcome.value
    expected = spec.expected_outcome
    if spec.expect_collision_unavoidable:
        expected_match = checks.get("unavoidable_collision_detected")
    elif expected == "safe_fault_handled":
        expected_match = checks.get("safe_fault_outcome")
    else:
        expected_match = outcome == expected
    return {
        "schema_version": "7.1.0-route-metrics", "progress_m": evaluation.progress_m,
        "absolute_progress_target_m": spec.min_expected_progress_m, "progress_ratio": evaluation.route_completion_ratio,
        "progress_ratio_target": float(thresholds.get("nominal_min_progress_ratio", .85)),
        "progress_ratio_criterion_met": evaluation.route_completion_ratio >= float(thresholds.get("nominal_min_progress_ratio", .85)),
        "phase07_progress_criterion_met": evaluation.route_completion_ratio >= .85 and evaluation.collision_count == 0 and evaluation.progress_m > .5,
        "absolute_progress_criterion_met": evaluation.progress_m >= spec.min_expected_progress_m,
        "speed_rmse_mps": evaluation.speed_rmse_mps, "speed_rmse_criterion_met": checks.get("speed_rmse_within_threshold"),
        "frozen_evaluator_passed": evaluation.threshold_check.passed, "physical_standstill": evaluation.physical_standstill_reached,
        "collision_count": evaluation.collision_count, "outcome": outcome, "expected_outcome": expected,
        "expected_outcome_match": expected_match, "unknown_space_evaluation_status": occupancy["status"],
    }
