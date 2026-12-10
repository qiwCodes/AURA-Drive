"""Phase 05 Closed-Loop Simulation Evaluation Suite (Workstreams I, J, M, N).

Runs:
1. Frozen pre-held-out config & manifest integrity checks.
2. Dev (5), Mandatory (32), Sanity Unavoidable (2), and Held-Out (8) suites across
   BOTH `SIM_ORACLE` and `SIM_PERCEPTION_SYNTHETIC` modes using `IndependentGroundTruthEvaluator`.
3. Dual Execution Policy audit (`deterministic_sim_time` vs `wall_clock_paced` with
   strict 40 ms deadline enforcement).
4. Determinism & render-frequency independence proof (`5 Hz` vs `60 Hz`).
5. Real-world replay containment & read-only playback isolation proof.
6. Workstream J `fault_08` 4-variant warmup ablation study (multi-seed).
7. Real RTX 2060 CUDA `SIM_NEURAL_CAMERA` closed-loop evaluation across 8 diverse scenarios
   (using frozen Phase 01-03 weights with ZERO ground-truth substitution).

Saves required machine-readable artifacts under `reports/assets/phase05/`:
- `phase05_eval_results.json`
- `warmup_ablation_results.json`
- `neural_camera_eval_results.json`
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.core.clock import SimulationClockConfig
from simulation.core.closed_loop import ClosedLoopSimulator, run_fault08_warmup_ablation_study
from simulation.evaluator.independent_evaluator import EVALUATOR_VERSION
from simulation.replay import ReplayPlaybackSession, ReplayStreamKind, verify_replay_determinism
from simulation.scenarios.loader import scenario_from_dict
from simulation.scenarios.phase05_catalog import (
    ALL_PHASE05_SCENARIOS,
    PHASE05_DEV_SCENARIOS,
    PHASE05_HELDOUT_SCENARIOS,
    PHASE05_MANDATORY_SCENARIOS,
    Phase05ScenarioSpec,
    get_phase05_scenario,
)
from simulation.sensors.neural_bridge import NeuralCameraPerceptionBridge
from simulation.sensors.virtual_camera import PerspectiveVirtualCamera, VirtualCameraConfig
from src.contracts.planning import BehaviorState, OperatingMode, PlanningResult, REAL_REPLAY_PROVENANCE_STAMP
from src.contracts.simulation import ExecutionPolicy, SimulationMode, SimulationOutcomeCategory
from src.simulation_adapters import PlannerControlAdapter, RealWorldReplayContainmentError, SimulatorFaultPolicy

OUT_DIR = ROOT / "reports" / "assets" / "phase05"
PHASE05_CFG_PATH = ROOT / "configs" / "phase05_simulator.yaml"
PHASE04_CFG_PATH = ROOT / "configs" / "phase04_planning.yaml"
MANIFESTS_PATH_HISTORICAL = OUT_DIR / "scenario_manifests.json"
LOSSLESS_MANIFESTS_PATH = OUT_DIR / "scenario_manifests_v5_1_lossless.json"
PHASE01_CKPT_PATH = ROOT / "checkpoints" / "phase01" / "full_mobilenet_v3_large_unet" / "best.pt"

EXPECTED_PHASE04_SHA256 = "d83eefd04403529db0361cf14c6fa5a61048b1421da3498bbf17426ef5a9d2d4"
EXPECTED_PHASE01_SHA256 = "b3f3aa45a38063a01b77d1a6dff90c6eabc793c3b65ed7fb41aa20a47621016f"
EXPECTED_PHASE05_CFG_SHA256 = "ebecfa5245c623687c15fa3f3d293586f07f68c4cabb966cbb21d58616ad28ed"
EXPECTED_HIST_MANIFEST_SHA256 = "9f5e747c3d5f0f13967cbd25140e58a827d25d3c6d885b5bbe5b14301ef6063b"
EXPECTED_LOSSLESS_MANIFEST_SHA256 = "72742bece408cbb5a8d20e2ec6c925a1a5d56d836204da020064e6e57e64f7f2"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_frozen_thresholds() -> dict[str, Any]:
    raw = yaml.safe_load(PHASE05_CFG_PATH.read_text(encoding="utf-8"))
    return dict(raw.get("acceptance_thresholds", {}))


def _summarize_suite(reports: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = Counter(r["outcome"] for r in reports)
    passed = sum(1 for r in reports if (r.get("threshold_check") or {}).get("passed") is True)
    non_sanity = [r for r in reports if r["category"] != "unavoidable_collision"]
    sanity = [r for r in reports if r["category"] == "unavoidable_collision"]
    plan_p95s = [r["planning_latency_p95_ms"] for r in reports if r["planning_latency_p95_ms"] is not None]
    ctrl_p95s = [r["controller_latency_p95_ms"] for r in reports if r["controller_latency_p95_ms"] is not None]
    return {
        "scenario_count": len(reports),
        "threshold_passed_count": passed,
        "threshold_pass_rate": round(passed / max(1, len(reports)), 4),
        "outcome_breakdown": dict(sorted(outcomes.items())),
        "non_sanity_collision_count": sum(r["collision_count"] for r in non_sanity),
        "sanity_unavoidable_collisions_detected": sum(1 for r in sanity if r["collision_count"] >= 1),
        "sanity_total": len(sanity),
        "red_light_violations": sum(1 for r in reports if r["red_light_violation"]),
        "lane_boundary_violation_scenarios": sum(1 for r in reports if r["lane_boundary_violation_count"] > 0),
        "unknown_space_violation_scenarios": sum(1 for r in reports if r["unknown_space_violation_count"] > 0),
        "unnecessary_stop_count": sum(1 for r in reports if r["unnecessary_stop"]),
        "recovery_observed_count": sum(1 for r in reports if r["recovery_observed"]),
        "mean_cross_track_rmse_m": round(float(np.mean([r["cross_track_rmse_m"] for r in non_sanity])), 4) if non_sanity else 0.0,
        "mean_heading_rmse_rad": round(float(np.mean([r["heading_rmse_rad"] for r in non_sanity])), 4) if non_sanity else 0.0,
        "mean_speed_rmse_mps": round(float(np.mean([r["speed_rmse_mps"] for r in non_sanity])), 4) if non_sanity else 0.0,
        "mean_progress_m": round(float(np.mean([r["progress_m"] for r in non_sanity])), 4) if non_sanity else 0.0,
        "max_planning_p95_ms": round(float(max(plan_p95s)), 4) if plan_p95s else None,
        "median_planning_p95_ms": round(float(np.median(plan_p95s)), 4) if plan_p95s else None,
        "max_controller_p95_ms": round(float(max(ctrl_p95s)), 4) if ctrl_p95s else None,
    }


def _run_suite(
    scenarios: tuple[Phase05ScenarioSpec, ...],
    mode: SimulationMode,
    thresholds: dict[str, Any],
    *,
    seed: int = 42,
    fault_policy: SimulatorFaultPolicy | None = None,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for sc in scenarios:
        sim = ClosedLoopSimulator(
            sc,
            simulation_mode=mode,
            execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
            lateral_controller_name="stanley",
            longitudinal_controller_name="pid",
            fault_policy=fault_policy,
            seed=seed,
        )
        run_res = sim.run_until_complete(record_replay=False, frozen_thresholds=thresholds)
        results.append(run_res.evaluation.to_dict())
    return {"summary": _summarize_suite(results), "scenarios": results}


def _run_dual_policy_audit(thresholds: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    target_ids = ("p5_nom_01_straight_follow", "p5_nom_02_curved_follow", "p5_nom_06_moving_lead_follow", "p5_tc_01_planner_deadline_overrun")
    rows: list[dict[str, Any]] = []
    for sid in target_ids:
        sc = get_phase05_scenario(sid)
        # Keep wall-clock-paced test compact (3.0 s sim time) so real-time pacing finishes briskly
        sc_short = replace(sc, duration_sec=min(sc.duration_sec, 3.0), min_expected_progress_m=min(sc.min_expected_progress_m, 12.0))
        det_sim = ClosedLoopSimulator(
            sc_short,
            simulation_mode=SimulationMode.SIM_ORACLE,
            execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
            fault_policy=SimulatorFaultPolicy(enforce_planner_deadline=False),
            seed=seed,
        )
        det_res = det_sim.run_until_complete(frozen_thresholds=thresholds)

        paced_sim = ClosedLoopSimulator(
            sc_short,
            simulation_mode=SimulationMode.SIM_ORACLE,
            execution_policy=ExecutionPolicy.WALL_CLOCK_PACED,
            clock_config=SimulationClockConfig(speed_multiplier=2.0),
            fault_policy=SimulatorFaultPolicy(enforce_planner_deadline=True, planner_deadline_ms=40.0),
            seed=seed,
        )
        paced_res = paced_sim.run_until_complete(frozen_thresholds=thresholds)
        rows.append(
            {
                "scenario_id": sid,
                "deterministic_sim_time": {
                    "outcome": det_res.evaluation.outcome.value,
                    "collision_count": det_res.evaluation.collision_count,
                    "planning_ticks": det_res.evaluation.planning_ticks,
                    "planning_deadline_miss_count": det_res.evaluation.planning_deadline_miss_count,
                    "planning_late_discarded_count": det_res.evaluation.planning_late_discarded_count,
                    "planning_latency_p50_ms": det_res.evaluation.planning_latency_p50_ms,
                    "planning_latency_p95_ms": det_res.evaluation.planning_latency_p95_ms,
                    "progress_m": det_res.evaluation.progress_m,
                },
                "wall_clock_paced_enforced_40ms": {
                    "outcome": paced_res.evaluation.outcome.value,
                    "collision_count": paced_res.evaluation.collision_count,
                    "planning_ticks": paced_res.evaluation.planning_ticks,
                    "planning_deadline_miss_count": paced_res.evaluation.planning_deadline_miss_count,
                    "planning_late_discarded_count": paced_res.evaluation.planning_late_discarded_count,
                    "planning_latency_p50_ms": paced_res.evaluation.planning_latency_p50_ms,
                    "planning_latency_p95_ms": paced_res.evaluation.planning_latency_p95_ms,
                    "progress_m": paced_res.evaluation.progress_m,
                },
            }
        )
    return {"scenarios": rows}


def _run_determinism_and_containment_proofs(thresholds: dict[str, Any]) -> dict[str, Any]:
    sc = get_phase05_scenario("p5_nom_02_curved_follow")
    sc_short = replace(sc, duration_sec=4.0)
    r5 = ClosedLoopSimulator(
        sc_short,
        simulation_mode=SimulationMode.SIM_PERCEPTION_SYNTHETIC,
        clock_config=SimulationClockConfig(render_hz=5.0),
        seed=42,
        simulation_run_id="det_proof",
    ).run_until_complete(record_replay=True, frozen_thresholds=thresholds)
    r60 = ClosedLoopSimulator(
        sc_short,
        simulation_mode=SimulationMode.SIM_PERCEPTION_SYNTHETIC,
        clock_config=SimulationClockConfig(render_hz=60.0),
        seed=42,
        simulation_run_id="det_proof",
    ).run_until_complete(record_replay=True, frozen_thresholds=thresholds)
    assert r5.replay is not None and r60.replay is not None
    det_rep = verify_replay_determinism(r5.replay, r60.replay, atol=0.0)

    # Real-world passive replay rejection proof
    adapter = PlannerControlAdapter()
    fake_real = PlanningResult(
        simulation_run_id="real_test",
        scenario_id="kitti_0014",
        source_frame_id=0,
        source_timestamp_sec=0.0,
        operating_mode=OperatingMode.OFFLINE_REAL_REPLAY,
        planner_state=BehaviorState.NO_METRIC_PLANNING,
        selected_candidate=None,
        candidate_summaries=(),
        planning_latency_ms=1.0,
        fallback_reason="real_world_footage",
        warnings=(),
        research_provenance=REAL_REPLAY_PROVENANCE_STAMP,
    )
    real_rejected = False
    try:
        adapter.validate_and_ingest_plan(fake_real, sim_time_sec=0.0, simulation_run_id="real_test", scenario_id="kitti_0014")
    except RealWorldReplayContainmentError:
        real_rejected = True

    playback = ReplayPlaybackSession(r5.replay, stream_kind=ReplayStreamKind.RECORDED_SIMULATION_REPLAY)
    return {
        "render_5hz_vs_60hz_determinism": det_rep.to_dict(),
        "real_world_replay_rejected_by_adapter": real_rejected,
        "recorded_replay_control_allowed": playback.is_closed_loop_control_allowed(),
    }


def run_neural_camera_evaluation(thresholds: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    """Run real frozen Phase 01-03 neural perception on RTX 2060 CUDA across 8 diverse scenarios."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    base_cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset="daylight"))
    bridge = NeuralCameraPerceptionBridge(base_cam, device=device, fps=10.0)

    eval_specs: list[tuple[str, str, float]] = [
        ("p5_nom_01_straight_follow", "daylight", 4.0),
        ("p5_nom_02_curved_follow", "daylight", 4.0),
        ("p5_nom_06_moving_lead_follow", "daylight", 4.0),
        ("p5_nom_05_stationary_lead_stop", "daylight", 4.5),
        ("p5_chal_03_crossing_pedestrian", "daylight", 4.5),
        ("p5_chal_05_occluded_obstacle", "daylight", 4.5),
        ("p5_nom_01_straight_follow", "overcast", 4.0),
        ("p5_nom_05_stationary_lead_stop", "dusk", 4.5),
        ("p5_nom_01_straight_follow", "glare", 4.0),
    ]

    results: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for base_sid, lighting, dur in eval_specs:
        base_sc = get_phase05_scenario(base_sid)
        sc = replace(
            base_sc,
            scenario_id=f"{base_sid}__neural_{lighting}",
            lighting_preset=lighting,
            duration_sec=dur,
            min_expected_progress_m=min(base_sc.min_expected_progress_m, 12.0),
        )
        cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset=lighting))
        bridge.virtual_camera = cam
        sim = ClosedLoopSimulator(
            sc,
            simulation_mode=SimulationMode.SIM_NEURAL_CAMERA,
            execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
            lateral_controller_name="stanley",
            longitudinal_controller_name="pid",
            neural_bridge=bridge,
            virtual_camera=cam,
            seed=seed,
        )
        run_res = sim.run_until_complete(record_replay=False, frozen_thresholds=thresholds)
        ev = run_res.evaluation.to_dict()
        ev["base_scenario_id"] = base_sid
        ev["lighting_preset"] = lighting
        results.append(ev)
        print(
            f"  [NEURAL] {sc.scenario_id}: outcome={ev['outcome']} coll={ev['collision_count']} "
            f"prog={ev['progress_m']:.2f}m valid={ev['planning_valid_count']}/{ev['planning_ticks']} "
            f"neural={ev.get('neural_summary')}",
            flush=True,
        )

    elapsed_sec = time.perf_counter() - t_start
    peak_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if device == "cuda" else 0.0
    peak_resv_mib = round(torch.cuda.max_memory_reserved() / (1024**2), 2) if device == "cuda" else 0.0

    # Aggregate perception metrics across all neural frames
    road_ious = [r["neural_summary"]["mean_road_iou"] for r in results if r.get("neural_summary") and r["neural_summary"].get("mean_road_iou") is not None]
    lane_ious = [r["neural_summary"]["mean_lane_iou"] for r in results if r.get("neural_summary") and r["neural_summary"].get("mean_lane_iou") is not None]
    mov_ious = [r["neural_summary"]["mean_movable_iou"] for r in results if r.get("neural_summary") and r["neural_summary"].get("mean_movable_iou") is not None]
    det_precs = [r["neural_summary"]["mean_det_precision"] for r in results if r.get("neural_summary") and r["neural_summary"].get("mean_det_precision") is not None]
    det_recs = [r["neural_summary"]["mean_det_recall"] for r in results if r.get("neural_summary") and r["neural_summary"].get("mean_det_recall") is not None]
    bev_errs = [r["neural_summary"]["mean_bev_object_pos_err_m"] for r in results if r.get("neural_summary") and r["neural_summary"].get("mean_bev_object_pos_err_m") is not None]

    del bridge
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "schema_version": "5.0.0",
        "evaluator_version": EVALUATOR_VERSION,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "phase01_checkpoint_sha256": _sha256_file(PHASE01_CKPT_PATH),
        "ground_truth_substitution_used": False,
        "elapsed_sec": round(elapsed_sec, 2),
        "peak_vram_allocated_mib": peak_alloc_mib,
        "peak_vram_reserved_mib": peak_resv_mib,
        "vram_within_3p5_gib_cap": peak_resv_mib <= 3584.0,
        "aggregate_summary": {
            "scenario_count": len(results),
            "outcome_breakdown": dict(sorted(Counter(r["outcome"] for r in results).items())),
            "total_collisions": sum(r["collision_count"] for r in results),
            "total_frames_evaluated": sum((r.get("neural_summary") or {}).get("frames_evaluated", 0) for r in results),
            "mean_road_iou": round(float(np.mean(road_ious)), 4) if road_ious else None,
            "mean_lane_iou": round(float(np.mean(lane_ious)), 4) if lane_ious else None,
            "mean_movable_iou": round(float(np.mean(mov_ious)), 4) if mov_ious else None,
            "mean_det_precision": round(float(np.mean(det_precs)), 4) if det_precs else None,
            "mean_det_recall": round(float(np.mean(det_recs)), 4) if det_recs else None,
            "mean_bev_object_pos_err_m": round(float(np.mean(bev_errs)), 4) if bev_errs else None,
        },
        "scenarios": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full Phase 05 evaluation suites and export JSON artifacts.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-neural", action="store_true", help="Skip RTX 2060 CUDA SIM_NEURAL_CAMERA evaluation")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    thresholds = _load_frozen_thresholds()
    cfg5_sha_before = _sha256_file(PHASE05_CFG_PATH)
    cfg4_sha = _sha256_file(PHASE04_CFG_PATH)
    ckpt1_sha = _sha256_file(PHASE01_CKPT_PATH)
    if not LOSSLESS_MANIFESTS_PATH.exists():
        raise FileNotFoundError(
            f"Frozen lossless scenario manifest missing: {LOSSLESS_MANIFESTS_PATH}. "
            "Export and freeze it before running held-out evaluation."
        )
    man_hist_sha = _sha256_file(MANIFESTS_PATH_HISTORICAL) if MANIFESTS_PATH_HISTORICAL.exists() else None
    man_sha_before = _sha256_file(LOSSLESS_MANIFESTS_PATH)

    assert cfg4_sha == EXPECTED_PHASE04_SHA256, f"Frozen Phase 04 config changed: {cfg4_sha}"
    assert ckpt1_sha == EXPECTED_PHASE01_SHA256, f"Frozen Phase 01 checkpoint changed: {ckpt1_sha}"
    assert cfg5_sha_before == EXPECTED_PHASE05_CFG_SHA256, f"Frozen Phase 05 config changed: {cfg5_sha_before}"
    assert man_hist_sha == EXPECTED_HIST_MANIFEST_SHA256, f"Historical scenario manifest changed: {man_hist_sha}"
    assert man_sha_before == EXPECTED_LOSSLESS_MANIFEST_SHA256, f"Frozen lossless manifest changed: {man_sha_before}"

    # Load ALL evaluated scenarios directly from the hashed lossless manifest and assert 100% catalog parity!
    manifest_raw = json.loads(LOSSLESS_MANIFESTS_PATH.read_text(encoding="utf-8"))
    loaded_scenarios = tuple(scenario_from_dict(entry) for entry in manifest_raw["scenarios"])
    assert len(loaded_scenarios) == len(ALL_PHASE05_SCENARIOS), "Lossless manifest scenario count mismatch"
    for loaded_sc, cat_sc in zip(loaded_scenarios, ALL_PHASE05_SCENARIOS, strict=True):
        assert loaded_sc == cat_sc, f"Lossless manifest diverged from catalog for {cat_sc.scenario_id}"

    dev_scenarios = tuple(s for s in loaded_scenarios if s.suite == "dev")
    mand_scenarios = tuple(s for s in loaded_scenarios if s.suite in {"mandatory", "sanity_unavoidable"})
    ho_scenarios = tuple(s for s in loaded_scenarios if s.suite == "heldout")

    print("[1/5] Running Dev, Mandatory + Sanity, and Held-Out suites from frozen lossless manifest...", flush=True)
    t0 = time.perf_counter()
    dev_oracle = _run_suite(dev_scenarios, SimulationMode.SIM_ORACLE, thresholds, seed=args.seed)
    dev_perc = _run_suite(dev_scenarios, SimulationMode.SIM_PERCEPTION_SYNTHETIC, thresholds, seed=args.seed)
    mand_oracle = _run_suite(mand_scenarios, SimulationMode.SIM_ORACLE, thresholds, seed=args.seed)
    mand_perc = _run_suite(mand_scenarios, SimulationMode.SIM_PERCEPTION_SYNTHETIC, thresholds, seed=args.seed)
    ho_oracle = _run_suite(ho_scenarios, SimulationMode.SIM_ORACLE, thresholds, seed=args.seed)
    ho_perc = _run_suite(ho_scenarios, SimulationMode.SIM_PERCEPTION_SYNTHETIC, thresholds, seed=args.seed)
    print(f"  Suites completed in {time.perf_counter() - t0:.1f}s", flush=True)
    print(f"  Mandatory Oracle: {mand_oracle['summary']}", flush=True)
    print(f"  Mandatory Perc:   {mand_perc['summary']}", flush=True)
    print(f"  Held-Out Oracle:  {ho_oracle['summary']}", flush=True)
    print(f"  Held-Out Perc:    {ho_perc['summary']}", flush=True)

    print("[2/5] Running Dual Execution Policy audit (deterministic vs wall-clock-paced 40 ms enforced)...", flush=True)
    dual_policy = _run_dual_policy_audit(thresholds, seed=args.seed)

    print("[3/5] Running Determinism (5 Hz vs 60 Hz render) & Real-World Replay Containment proofs...", flush=True)
    proofs = _run_determinism_and_containment_proofs(thresholds)

    cfg5_sha_after = _sha256_file(PHASE05_CFG_PATH)
    man_sha_after = _sha256_file(LOSSLESS_MANIFESTS_PATH)
    assert man_sha_before == man_sha_after, "Lossless manifest changed during evaluation"
    assert cfg5_sha_before == cfg5_sha_after, "Phase 05 config changed during evaluation"

    eval_payload = {
        "schema_version": "5.0.0",
        "evaluator_version": EVALUATOR_VERSION,
        "seed": args.seed,
        "frozen_integrity": {
            "phase01_checkpoint_sha256": ckpt1_sha,
            "phase04_config_sha256": cfg4_sha,
            "phase05_config_sha256_before": cfg5_sha_before,
            "phase05_config_sha256_after": cfg5_sha_after,
            "phase05_config_unchanged_during_heldout": cfg5_sha_before == cfg5_sha_after,
            "scenario_manifests_historical_sha256": man_hist_sha,
            "scenario_manifests_lossless_path": str(LOSSLESS_MANIFESTS_PATH.relative_to(ROOT)).replace("\\", "/"),
            "scenario_manifests_lossless_sha256_before": man_sha_before,
            "scenario_manifests_lossless_sha256_after": man_sha_after,
            "scenario_manifests_lossless_unchanged_during_heldout": man_sha_before == man_sha_after,
            "executed_from_verified_lossless_manifest": True,
        },
        "frozen_thresholds": thresholds,
        "dev_sim_oracle": dev_oracle,
        "dev_sim_perception_synthetic": dev_perc,
        "mandatory_sim_oracle": mand_oracle,
        "mandatory_sim_perception_synthetic": mand_perc,
        "heldout_sim_oracle": ho_oracle,
        "heldout_sim_perception_synthetic": ho_perc,
        "dual_execution_policy_audit": dual_policy,
        "determinism_and_containment_proofs": proofs,
    }
    (OUT_DIR / "phase05_eval_results.json").write_text(json.dumps(eval_payload, indent=2, allow_nan=False), encoding="utf-8")

    print("[4/5] Running Workstream J fault_08 4-variant warmup ablation (seeds 42, 101, 202)...", flush=True)
    primary_warmup = run_fault08_warmup_ablation_study(seed=args.seed)
    multi_seed_warmup = {str(s): run_fault08_warmup_ablation_study(seed=s) for s in (42, 101, 202)}
    warmup_payload = {
        "schema_version": "5.0.0",
        "primary_seed": args.seed,
        "phase04_config_sha256": _sha256_file(PHASE04_CFG_PATH),
        "primary_study": primary_warmup,
        "multi_seed_studies": multi_seed_warmup,
    }
    (OUT_DIR / "warmup_ablation_results.json").write_text(json.dumps(warmup_payload, indent=2, allow_nan=False), encoding="utf-8")

    if not args.skip_neural:
        print("[5/5] Running real RTX 2060 CUDA SIM_NEURAL_CAMERA closed-loop evaluation...", flush=True)
        neural_payload = run_neural_camera_evaluation(thresholds, seed=args.seed)
        (OUT_DIR / "neural_camera_eval_results.json").write_text(
            json.dumps(neural_payload, indent=2, allow_nan=False), encoding="utf-8"
        )
    else:
        print("[5/5] Skipped neural evaluation (--skip-neural).", flush=True)

    print("ALL PHASE 05 EVALUATION ARTIFACTS SAVED CLEANLY.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
