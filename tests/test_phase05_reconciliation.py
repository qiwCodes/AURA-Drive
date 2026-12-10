"""Automated verification tests for Phase 05 Reconciliation Gate (F-01..F-07)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from simulation.core.closed_loop import ClosedLoopSimulator
from simulation.scenarios.phase05_catalog import get_phase05_scenario
from simulation.world.road import SyntheticRoadWorld
from src.contracts.simulation import ExecutionPolicy, SimulationMode
from src.evaluation.detection_metrics import (
    DETECTION_METRIC_DEFINITIONS,
    reconcile_detection_metrics,
)
from src.evaluation.known_limitations import REQUIRED_NEURAL_LIMITATION_IDS
from src.evaluation.maneuver_acceptance import (
    MANEUVER_PROTOCOL_VERSION,
    ManeuverClass,
    audit_scenario_bypass_geometry,
    evaluate_maneuver_aware_acceptance,
)
from src.evaluation.memory_stability import (
    MEMORY_INTERPRETATION_VERSION,
    MemoryStabilityStatus,
    interpret_sustained_memory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
P05_ASSETS = REPO_ROOT / "reports" / "assets" / "phase05"
P06_ASSETS = REPO_ROOT / "reports" / "assets" / "phase06"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# =====================================================================
# F-01: Frozen Hashes Preserved
# =====================================================================

def test_f01_frozen_baseline_hashes_intact() -> None:
    expected = {
        "checkpoints/phase01/full_mobilenet_v3_large_unet/best.pt": "b3f3aa45a38063a01b77d1a6dff90c6eabc793c3b65ed7fb41aa20a47621016f",
        "configs/phase04_planning.yaml": "d83eefd04403529db0361cf14c6fa5a61048b1421da3498bbf17426ef5a9d2d4",
        "configs/phase05_simulator.yaml": "ebecfa5245c623687c15fa3f3d293586f07f68c4cabb966cbb21d58616ad28ed",
        "reports/assets/phase05/scenario_manifests.json": "9f5e747c3d5f0f13967cbd25140e58a827d25d3c6d885b5bbe5b14301ef6063b",
        "reports/assets/phase05/scenario_manifests_v5_1_lossless.json": "72742bece408cbb5a8d20e2ec6c925a1a5d56d836204da020064e6e57e64f7f2",
    }
    for rel, digest in expected.items():
        assert _sha256(REPO_ROOT / rel) == digest, f"Frozen asset modified: {rel}"


# =====================================================================
# F-02: Held-Out Maneuver-Aware Acceptance vs Frozen Historical v5
# =====================================================================

def test_f02_p5_ho_03_bypass_geometry_and_versioned_criteria() -> None:
    sc = get_phase05_scenario("p5_ho_03_left_shoulder_bypass")
    road = SyntheticRoadWorld(sc.road)
    geom = audit_scenario_bypass_geometry(sc, road)
    assert geom.centerline_pass_physically_impossible is True
    assert geom.corridor_intruding_actor_ids == ("ho_van",)
    assert geom.min_centerline_raw_lateral_clearance_m is not None
    assert geom.min_centerline_raw_lateral_clearance_m < 0.0  # -0.125 m overlap on centerline

    thresholds = yaml.safe_load((REPO_ROOT / "configs" / "phase05_simulator.yaml").read_text(encoding="utf-8"))[
        "acceptance_thresholds"
    ]
    sim = ClosedLoopSimulator(
        sc,
        simulation_mode=SimulationMode.SIM_ORACLE,
        execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
        seed=42,
    )
    run = sim.run_until_complete(frozen_thresholds=thresholds)
    # Historical Phase 05 v5.0.2-r511 frozen threshold check MUST remain False (7/8 preserved)
    assert run.evaluation.threshold_check is not None
    assert run.evaluation.threshold_check.passed is False
    assert run.evaluation.collision_count == 0
    assert run.evaluation.lane_boundary_violation_count == 0

    # Separately versioned v6.0.0 maneuver-aware protocol distinguishes centerline offset from tracking error
    v6 = evaluate_maneuver_aware_acceptance(
        run.evaluation,
        sc,
        sim.road,
        planned_tracking_ctes_m=[0.04, 0.05, 0.06],
        post_bypass_centerline_ds_m=[0.08, 0.05, 0.02],
    )
    assert v6.protocol_version == MANEUVER_PROTOCOL_VERSION
    assert v6.maneuver_class is ManeuverClass.INTENTIONAL_LATERAL_BYPASS
    assert v6.historical_v5_threshold_passed is False
    assert v6.passed is True
    assert v6.road_centerline_cte_rmse_m > 0.35

    # Missing planned-trajectory tracking samples must fail bypass check cleanly (never assume 0 tracking error)
    v6_missing = evaluate_maneuver_aware_acceptance(run.evaluation, sc, sim.road, planned_tracking_ctes_m=None)
    assert v6_missing.passed is False
    assert v6_missing.checks["planned_trajectory_tracking_measured"] is False
    assert v6_missing.checks["post_bypass_centerline_recovery_measured"] is False

    # Missing or empty settled post-bypass recovery samples MUST also fail bypass check (R-601 P1-2)
    v6_no_recovery = evaluate_maneuver_aware_acceptance(
        run.evaluation, sc, sim.road, planned_tracking_ctes_m=[0.01], post_bypass_centerline_ds_m=None
    )
    assert v6_no_recovery.passed is False
    assert v6_no_recovery.checks["post_bypass_centerline_recovery_measured"] is False

    v6_empty_recovery = evaluate_maneuver_aware_acceptance(
        run.evaluation, sc, sim.road, planned_tracking_ctes_m=[0.01], post_bypass_centerline_ds_m=[]
    )
    assert v6_empty_recovery.passed is False
    assert v6_empty_recovery.checks["post_bypass_centerline_recovery_measured"] is False

    # Excessive post-bypass deviation fails recovery gate
    v6_bad_recovery = evaluate_maneuver_aware_acceptance(
        run.evaluation,
        sc,
        sim.road,
        planned_tracking_ctes_m=[0.05],
        post_bypass_centerline_ds_m=[0.80],
    )
    assert v6_bad_recovery.passed is False
    assert v6_bad_recovery.checks["post_bypass_centerline_recovery_ok"] is False


# =====================================================================
# F-03: Sustained Memory Stability Semantics
# =====================================================================

def test_f03_positive_growth_classified_unstable() -> None:
    res = interpret_sustained_memory(
        ram_start_mb=500.0,
        ram_end_mb=680.0,
        ram_peak_mb=680.0,
        duration_sec=600.0,
        samples_mb=[500.0 + 18.0 * i for i in range(11)],
        sample_times_sec=[60.0 * i for i in range(11)],
    )
    assert res.interpretation_version == MEMORY_INTERPRETATION_VERSION
    assert res.status is MemoryStabilityStatus.UNSTABLE_POSITIVE_GROWTH
    assert res.proven_stable is False
    assert res.positive_growth_mb == pytest.approx(180.0)
    assert res.negative_drift_mb == 0.0
    assert res.sustained_trend_mb_per_min is not None and res.sustained_trend_mb_per_min > 15.0


def test_f03_negative_drift_never_automatically_proven_stable() -> None:
    # Summary-only negative drift (exact Workload 2 numbers)
    w2 = json.loads((P05_ASSETS / "sustained_sim_10min.json").read_text(encoding="utf-8"))
    assert w2["memory_stable"] is False  # Historical raw JSON untouched
    res_w2 = interpret_sustained_memory(
        ram_start_mb=float(w2["ram_start_mb"]),
        ram_end_mb=float(w2["ram_end_mb"]),
        ram_peak_mb=float(w2["ram_peak_mb"]),
        duration_sec=float(w2["wall_duration_sec"]),
        samples_mb=None,
    )
    assert res_w2.status is MemoryStabilityStatus.INCONCLUSIVE_NEGATIVE_DRIFT
    assert res_w2.proven_stable is False
    assert res_w2.negative_drift_mb < -180.0
    assert res_w2.peak_above_baseline_mb == pytest.approx(4.39, abs=0.05)

    # Time-series negative drift with flat tail is STILL inconclusive (contaminated baseline)
    res_ts_neg = interpret_sustained_memory(
        ram_start_mb=1750.0,
        ram_end_mb=1565.0,
        ram_peak_mb=1755.0,
        duration_sec=600.0,
        samples_mb=[1750.0, 1755.0, 1600.0, 1568.0, 1567.0, 1566.0, 1565.0, 1565.0],
    )
    assert res_ts_neg.status is MemoryStabilityStatus.INCONCLUSIVE_NEGATIVE_DRIFT
    assert res_ts_neg.proven_stable is False

    # Negative net drift MASKING a genuine post-trough positive memory leak MUST be flagged UNSTABLE_POSITIVE_GROWTH
    res_masked_leak = interpret_sustained_memory(
        ram_start_mb=1750.0,
        ram_end_mb=1570.0,
        ram_peak_mb=1755.0,
        duration_sec=600.0,
        samples_mb=[1750.0, 1755.0, 1300.0, 1345.0, 1390.0, 1435.0, 1480.0, 1525.0, 1570.0],
    )
    assert res_masked_leak.status is MemoryStabilityStatus.UNSTABLE_POSITIVE_GROWTH
    assert res_masked_leak.proven_stable is False


def test_f03_transient_peak_and_clean_stable_cases() -> None:
    res_peak = interpret_sustained_memory(
        ram_start_mb=500.0,
        ram_end_mb=506.0,
        ram_peak_mb=720.0,
        duration_sec=600.0,
        samples_mb=[500.0, 504.0, 505.0, 720.0, 507.0, 506.0, 506.0, 506.0],
    )
    assert res_peak.status is MemoryStabilityStatus.UNSTABLE_TRANSIENT_PEAK
    assert res_peak.proven_stable is False
    assert res_peak.peak_above_baseline_mb == pytest.approx(220.0)

    res_stable = interpret_sustained_memory(
        ram_start_mb=500.0,
        ram_end_mb=548.0,
        ram_peak_mb=550.0,
        duration_sec=600.0,
        samples_mb=[500.0, 545.0, 547.0, 548.0, 549.0, 550.0, 548.0, 548.0, 548.0],
    )
    assert res_stable.status is MemoryStabilityStatus.STABLE_BOUNDED
    assert res_stable.proven_stable is True
    assert res_stable.warmup_allocation_delta_mb is not None and res_stable.warmup_allocation_delta_mb > 40.0
    assert res_stable.post_warmup_net_growth_mb is not None and abs(res_stable.post_warmup_net_growth_mb) < 5.0


    # Even small negative net drift (-1.0 MB) MUST be inconclusive, NEVER proven_stable=True (R-601 P1-3)
    res_small_neg = interpret_sustained_memory(
        ram_start_mb=500.0,
        ram_end_mb=499.0,
        ram_peak_mb=501.0,
        duration_sec=600.0,
        samples_mb=[500.0, 501.0, 500.0, 499.5, 499.2, 499.0],
        sample_times_sec=[0.0, 120.0, 240.0, 360.0, 480.0, 600.0],
    )
    assert res_small_neg.status is MemoryStabilityStatus.INCONCLUSIVE_NEGATIVE_DRIFT
    assert res_small_neg.proven_stable is False


def test_f03_rejects_non_finite_inconsistent_or_non_increasing_timestamps() -> None:
    with pytest.raises(ValueError):
        interpret_sustained_memory(ram_start_mb=float("nan"), ram_end_mb=100.0, ram_peak_mb=100.0, duration_sec=60.0)
    with pytest.raises(ValueError):
        interpret_sustained_memory(ram_start_mb=500.0, ram_end_mb=510.0, ram_peak_mb=490.0, duration_sec=60.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        interpret_sustained_memory(
            ram_start_mb=500.0,
            ram_end_mb=502.0,
            ram_peak_mb=502.0,
            duration_sec=60.0,
            samples_mb=[500.0, 501.0, 501.5, 502.0],
            sample_times_sec=[0.0, 20.0, 20.0, 60.0],
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        interpret_sustained_memory(
            ram_start_mb=500.0,
            ram_end_mb=502.0,
            ram_peak_mb=502.0,
            duration_sec=60.0,
            samples_mb=[500.0, 501.0, 501.5, 502.0],
            sample_times_sec=[0.0, 30.0, 20.0, 60.0],
        )
    # Short 2- and 3-sample traces with duplicate/decreasing timestamps MUST also be rejected (R-602 P1-3)
    with pytest.raises(ValueError, match="strictly increasing"):
        interpret_sustained_memory(
            ram_start_mb=500.0,
            ram_end_mb=501.0,
            ram_peak_mb=501.0,
            duration_sec=60.0,
            samples_mb=[500.0, 501.0],
            sample_times_sec=[0.0, 0.0],
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        interpret_sustained_memory(
            ram_start_mb=500.0,
            ram_end_mb=502.0,
            ram_peak_mb=502.0,
            duration_sec=60.0,
            samples_mb=[500.0, 501.0, 502.0],
            sample_times_sec=[0.0, 30.0, 10.0],
        )


# =====================================================================
# F-04: Detection Metric Aggregation Reconciliation
# =====================================================================

def test_f04_detection_metrics_macro_micro_and_fp_vs_frames() -> None:
    hist_nc = json.loads((P05_ASSETS / "neural_camera_eval_results.json").read_text(encoding="utf-8"))
    rep = reconcile_detection_metrics(hist_nc["scenarios"])

    assert rep.total_scenarios == 9
    assert rep.populated_gt_scenarios == 5
    assert rep.empty_gt_scenarios == 4
    assert rep.total_frames == 389
    assert rep.empty_gt_frames == 164
    assert rep.populated_gt_frames == 225
    assert rep.total_tp == 234
    assert rep.total_fp == 158
    assert rep.total_fn == 37
    assert rep.total_predictions_denom == 392
    assert rep.total_gt_instances_denom == 271

    # Scenario-macro matches historical Report 39 aggregate_summary exactly
    assert round(rep.scenario_macro_precision_all, 4) == hist_nc["aggregate_summary"]["mean_det_precision"]
    assert round(rep.scenario_macro_recall_all, 4) == hist_nc["aggregate_summary"]["mean_det_recall"]

    # Pooled micro is strictly distinct from scenario-macro
    assert rep.pooled_micro_precision_all == pytest.approx(234 / 392, abs=1e-6)
    assert rep.pooled_micro_recall_all == pytest.approx(234 / 271, abs=1e-6)
    assert rep.pooled_micro_precision_populated_only == pytest.approx(234 / 282, abs=1e-6)
    assert rep.pooled_micro_recall_populated_only == pytest.approx(234 / 271, abs=1e-6)

    # Empty-GT FP detections (110) != empty-GT frames containing >=1 FP (78: 1 + 34 + 2 + 41)
    assert rep.empty_gt_fp_detections == 110
    assert rep.empty_gt_frames_with_fp == 78
    curved = next(r for r in rep.per_scenario if r["scenario_id"] == "p5_nom_02_curved_follow__neural_daylight")
    assert curved["empty_gt_fp_detections"] == 64
    assert curved["empty_gt_frames_with_fp"] == 34  # 34/41 frames had >=1 FP, NOT 64 frames!

    # Partial or mismatched frame records MUST fail closed (R-601 P1-4)
    sample_entry = [
        {
            "scenario_id": "probe_s",
            "neural_summary": {
                "frames_evaluated": 2,
                "empty_gt_frames": 0,
                "total_det_tp": 1,
                "total_det_fp": 3,
                "total_det_fn": 0,
                "empty_gt_fp_detections": 0,
                "mean_det_precision": 0.25,
                "mean_det_recall": 1.0,
            },
        }
    ]
    with pytest.raises(ValueError, match="Incomplete frame records"):
        reconcile_detection_metrics(
            sample_entry,
            per_scenario_frame_records={
                "probe_s": [{"visible_gt_objects": 1, "det_tp": 0, "det_fp": 2, "det_fn": 0, "det_precision": 0.0, "det_recall": 1.0}]
            },
        )
    with pytest.raises(ValueError, match="disagree with scenario summary"):
        reconcile_detection_metrics(
            sample_entry,
            per_scenario_frame_records={
                "probe_s": [
                    {"visible_gt_objects": 1, "det_tp": 1, "det_fp": 0, "det_fn": 0, "det_precision": 1.0, "det_recall": 1.0},
                    {"visible_gt_objects": 1, "det_tp": 0, "det_fp": 1, "det_fn": 0, "det_precision": 0.0, "det_recall": 1.0},
                ]
            },
        )

    # Empty-GT FP subtotal mismatch MUST also be rejected (R-602 P1-4)
    mixed_entry = [
        {
            "scenario_id": "mixed_s",
            "neural_summary": {
                "frames_evaluated": 2,
                "empty_gt_frames": 1,
                "total_det_tp": 1,
                "total_det_fp": 2,
                "total_det_fn": 0,
                "empty_gt_fp_detections": 2,
                "mean_det_precision": 0.6667,
                "mean_det_recall": 1.0,
            },
        }
    ]
    with pytest.raises(ValueError, match="empty_fp"):
        reconcile_detection_metrics(
            mixed_entry,
            per_scenario_frame_records={
                "mixed_s": [
                    {"visible_gt_objects": 0, "det_tp": 0, "det_fp": 0, "det_fn": 0, "det_precision": 1.0, "det_recall": 1.0},
                    {"visible_gt_objects": 1, "det_tp": 1, "det_fp": 2, "det_fn": 0, "det_precision": 0.3333, "det_recall": 1.0},
                ]
            },
        )

    # Definitions dictionary exposes required Dashboard entries
    for key in (
        "matching_convention",
        "empty_gt_frame_convention",
        "scenario_macro_precision_recall",
        "frame_macro_precision_recall",
        "pooled_micro_precision",
        "pooled_micro_recall",
        "fp_detections_vs_fp_frames",
    ):
        assert key in DETECTION_METRIC_DEFINITIONS


# =====================================================================
# F-07: Machine-Readable Known-Limitations Ledger (when generated)
# =====================================================================

def test_f07_known_limitations_ledger_present_and_complete() -> None:
    ledger_path = P06_ASSETS / "known_limitations_ledger.json"
    assert ledger_path.exists(), "Run tools/reconcile_phase05.py to generate known_limitations_ledger.json"
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert raw["weights_or_safety_caps_modified"] is False
    assert raw["live_neural_reproduction_executed"] is True
    assert raw["limitation_count"] == 8
    assert tuple(item["id"] for item in raw["limitations"]) == REQUIRED_NEURAL_LIMITATION_IDS
    nl02 = next(item for item in raw["limitations"] if item["id"] == "NL-02_my_car_hood_hallucination")
    assert nl02["evidence"]["live_measurement_available"] is True
    nl08 = next(item for item in raw["limitations"] if item["id"] == "NL-08_neural_real_time_factor_limitations")
    assert nl08["evidence"]["archived_phase05_10min_sustained"]["effective_neural_fps"] == 5.509
    assert nl08["evidence"]["fresh_live_reproduction_9_scenarios"] is not None
