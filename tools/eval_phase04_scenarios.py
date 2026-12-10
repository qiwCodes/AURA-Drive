"""Comprehensive Phase 04 Scenario Evaluation, Ablation & Stress Suite Runner (Workstreams I, J, L, M).

Evaluates using the FROZEN configuration (`configs/phase04_planning.yaml`):
1. Mandatory Deterministic Acceptance Suite: Frenet Lattice vs Reference Baseline
2. Untouched Held-Out Final Evaluation Suite: Frenet Lattice vs Reference Baseline (strictly frozen config)
3. Perception Error Injection Modes A–E Comparison (grounded in Phase 03 empirical findings)
4. Randomized Seeded Stress Suite (24 scenarios x Oracle & Noisy Perception — honest failure reporting)
5. Motion Prediction Multi-Horizon Ablation (STATIC vs CONSTANT_VELOCITY vs BOUNDED_ALTERNATIVE)
6. Detailed candidate trajectory & rejection examples + publication-grade Matplotlib summary charts
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.contracts.planning import SimObstacleObservation, VelocityProvenance
from src.planning import PlanningEngineConfig
from src.prediction import (
    MotionHypothesisType,
    MotionPredictionConfig,
    MotionPredictor,
    evaluate_prediction_accuracy,
)
from simulation.scenario_runner import PerceptionMode, ScenarioRunner
from simulation.scenarios import (
    DEV_SCENARIOS,
    HELDOUT_FINAL_SCENARIOS,
    MANDATORY_ACCEPTANCE_SCENARIOS,
    generate_randomized_seeded_suite,
    get_scenario_by_id,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_motion_prediction_ablation() -> dict[str, Any]:
    """Compare STATIC, CONSTANT_VELOCITY, and BOUNDED_ALTERNATIVE across moving/braking/cut-in/crossing actors."""
    scen_ids = [
        "nom_04_slower_moving_lead",
        "chal_01_simulated_cut_in",
        "chal_02_abrupt_lead_decel",
        "chal_03_crossing_pedestrian",
        "chal_04_crossing_cyclist",
    ]
    horizons = (0.5, 1.0, 2.0, 3.0)
    results: dict[str, Any] = {}

    for hyp in (
        MotionHypothesisType.STATIC,
        MotionHypothesisType.CONSTANT_VELOCITY,
        MotionHypothesisType.BOUNDED_ALTERNATIVE,
    ):
        predictor = MotionPredictor(MotionPredictionConfig(horizon_sec=4.0, dt_sec=0.2, default_hypothesis=hyp))
        all_preds = []
        gt_map: dict[str, dict[float, tuple[float, float]]] = {}
        for sid in scen_ids:
            m = get_scenario_by_id(sid)
            for t_eval in (0.6, 1.4, 2.2, 3.0, 4.0):
                for a in m.actors:
                    ax, ay, ayaw, avx, avy = a.state_at(t_eval)
                    key = f"{sid}:{a.actor_id}:t{t_eval:.1f}"
                    obs = SimObstacleObservation(
                        object_id=key,
                        canonical_class=a.canonical_class,
                        x_m=ax,
                        y_m=ay,
                        length_m=a.length_m,
                        width_m=a.width_m,
                        yaw_rad=ayaw,
                        vx_mps=avx,
                        vy_mps=avy,
                        velocity_provenance=VelocityProvenance.SIMULATOR_GROUND_TRUTH,
                        bound_x_m=0.15,
                        bound_y_m=0.15,
                    )
                    p = predictor.predict_object(obs, hypothesis=hyp)
                    if p is not None:
                        all_preds.append(p)
                        gt_map[key] = {h: a.state_at(t_eval + h)[:2] for h in horizons}
        results[hyp.value] = evaluate_prediction_accuracy(all_preds, gt_map, horizons_sec=horizons)
    return results


def _collect_candidate_examples(cfg: PlanningEngineConfig, out_path: Path) -> None:
    """Record concrete accepted & rejected TrajectoryCandidate examples for auditability."""
    runner = ScenarioRunner(cfg, seed=42)
    sample_specs = [
        ("nom_03b_offset_hazard_bypass", PerceptionMode.MODE_A_SIM_ORACLE, 14),
        ("chal_06_unknown_occupancy_ahead", PerceptionMode.MODE_A_SIM_ORACLE, 12),
        ("chal_09_no_feasible_candidate", PerceptionMode.MODE_A_SIM_ORACLE, 0),
        ("nom_04_slower_moving_lead", PerceptionMode.MODE_C_SIM_PERCEPTION_NOISY, 16),
    ]
    examples = []
    for sid, pmode, idx in sample_specs:
        scen = get_scenario_by_id(sid)
        metrics, recs = runner.run_scenario(scen, mode=pmode, record_steps=True)
        r = recs[min(idx, len(recs) - 1)]
        rej = [c.to_dict() for c in r.result.candidate_summaries if not c.is_feasible][:5]
        acc = r.result.selected_candidate.to_dict() if r.result.selected_candidate is not None else None
        examples.append(
            {
                "scenario_id": sid,
                "perception_mode": pmode.value,
                "step_idx": r.step_idx,
                "t_sec": r.t_sec,
                "planner_state": r.result.planner_state.value,
                "fallback_active": r.result.fallback_active,
                "fallback_reason": r.result.fallback_reason,
                "selected_candidate": acc,
                "sample_rejected_candidates": rej,
                "independent_oracle_step": {
                    "collision": r.oracle_step.collision,
                    "min_gt_clearance_m": r.oracle_step.min_gt_clearance_m,
                    "entered_unknown_region": r.oracle_step.entered_unknown_region,
                    "invalid_plan_accepted": r.oracle_step.invalid_plan_accepted,
                },
                "scenario_metrics_summary": metrics.to_dict(),
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"examples": examples}, indent=2, allow_nan=False), encoding="utf-8")


def _plot_charts(results: dict[str, Any], assets_dir: Path) -> None:
    plt.style.use("dark_background")

    # 1. Frenet Lattice vs Reference Baseline (Mandatory + Held-Out)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=140)
    suites = ["mandatory_acceptance", "heldout_final"]
    labels = ["Mandatory (29)", "Held-Out (8)"]
    x = np.arange(len(suites))
    w = 0.34

    lat_pass = [results[f"{s}_frenet_lattice"]["passed_count"] / max(1, results[f"{s}_frenet_lattice"]["scenario_count"]) * 100.0 for s in suites]
    ref_pass = [results[f"{s}_reference_baseline"]["passed_count"] / max(1, results[f"{s}_reference_baseline"]["scenario_count"]) * 100.0 for s in suites]
    axes[0].bar(x - w / 2, lat_pass, w, label="Frenet Lattice", color="#22d3ee")
    axes[0].bar(x + w / 2, ref_pass, w, label="Reference Baseline", color="#94a3b8")
    axes[0].set_title("Acceptance Pass Rate (%)")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 112)
    axes[0].legend(fontsize=8)
    for xi, (lv, rv) in enumerate(zip(lat_pass, ref_pass)):
        axes[0].text(xi - w / 2, lv + 2, f"{lv:.1f}%", ha="center", fontsize=8)
        axes[0].text(xi + w / 2, rv + 2, f"{rv:.1f}%", ha="center", fontsize=8)

    lat_prog = [results[f"{s}_frenet_lattice"]["mean_route_progress_m"] for s in suites]
    ref_prog = [results[f"{s}_reference_baseline"]["mean_route_progress_m"] for s in suites]
    axes[1].bar(x - w / 2, lat_prog, w, label="Frenet Lattice", color="#22d3ee")
    axes[1].bar(x + w / 2, ref_prog, w, label="Reference Baseline", color="#94a3b8")
    axes[1].set_title("Mean Simulated Route Progress (m)")
    axes[1].set_xticks(x, labels)
    for xi, (lv, rv) in enumerate(zip(lat_prog, ref_prog)):
        axes[1].text(xi - w / 2, lv + 1, f"{lv:.1f}m", ha="center", fontsize=8)
        axes[1].text(xi + w / 2, rv + 1, f"{rv:.1f}m", ha="center", fontsize=8)

    lat_p95 = [results[f"{s}_frenet_lattice"]["overall_latency_p95_ms"] for s in suites]
    ref_p95 = [results[f"{s}_reference_baseline"]["overall_latency_p95_ms"] for s in suites]
    axes[2].bar(x - w / 2, lat_p95, w, label="Frenet Lattice", color="#22d3ee")
    axes[2].bar(x + w / 2, ref_p95, w, label="Reference Baseline", color="#94a3b8")
    axes[2].axhline(40.0, color="#ef4444", linestyle="--", linewidth=1, label="40 ms deadline")
    axes[2].set_title("Planning Latency P95 (ms)")
    axes[2].set_xticks(x, labels)
    axes[2].legend(fontsize=8)
    for xi, (lv, rv) in enumerate(zip(lat_p95, ref_p95)):
        axes[2].text(xi - w / 2, lv + 0.8, f"{lv:.1f}", ha="center", fontsize=8)
        axes[2].text(xi + w / 2, rv + 0.8, f"{rv:.1f}", ha="center", fontsize=8)

    fig.suptitle("Phase 04 Architecture Comparison: Frenet Lattice vs Centerline Reference Baseline (Frozen Config)", fontsize=11)
    fig.tight_layout()
    fig.savefig(assets_dir / "phase04_lattice_vs_baseline_chart.png")
    plt.close(fig)

    # 2. Perception Error Injection Modes A–E
    modes = results["perception_modes_a_to_e"]
    m_keys = list(modes.keys())
    short_names = ["A: Oracle", "B: Clean\nSimPerc", "C: Noisy\n(P03 IPM)", "D: Stale/\nIncomp", "E: Degraded\nCautious"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=140)
    prog_v = [modes[k]["mean_route_progress_m"] for k in m_keys]
    feas_v = [modes[k]["mean_feasible_plan_rate"] * 100.0 for k in m_keys]
    coll_v = [modes[k]["total_collisions_independent_oracle"] for k in m_keys]
    inv_v = [modes[k]["total_invalid_plans_accepted"] for k in m_keys]
    cols = ["#22d3ee", "#38bdf8", "#f59e0b", "#fb923c", "#a78bfa"]

    axes[0].bar(short_names, prog_v, color=cols)
    axes[0].set_title("Mean Route Progress (m)")
    for i, v in enumerate(prog_v):
        axes[0].text(i, v + 1, f"{v:.1f}m", ha="center", fontsize=8)

    axes[1].bar(short_names, feas_v, color=cols)
    axes[1].set_title("Feasible Plan Rate (%)")
    axes[1].set_ylim(0, 112)
    for i, v in enumerate(feas_v):
        axes[1].text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=8)

    xm = np.arange(len(m_keys))
    axes[2].bar(xm - 0.18, coll_v, 0.35, label="Oracle Collisions", color="#ef4444")
    axes[2].bar(xm + 0.18, inv_v, 0.35, label="Invalid Plans Accepted", color="#f59e0b")
    axes[2].set_xticks(xm, short_names)
    axes[2].set_title("Safety Violations (Lower = Safer)")
    axes[2].set_ylim(0, max(3, max(coll_v + inv_v) + 1))
    axes[2].legend(fontsize=8)

    fig.suptitle("Phase 04 Perception Degradation Comparison (Modes A-E, 8 Shared Scenarios, Independent Oracle)", fontsize=11)
    fig.tight_layout()
    fig.savefig(assets_dir / "phase04_modes_a_to_e_comparison.png")
    plt.close(fig)

    # 3. Motion Prediction Multi-Horizon Ablation
    mp = results["motion_prediction_ablation"]
    hs = ["0.5s", "1.0s", "2.0s", "3.0s"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=140)
    styles = {
        "static": ("#94a3b8", "--", "STATIC"),
        "constant_velocity": ("#38bdf8", "-", "CONSTANT_VELOCITY"),
        "bounded_alternative": ("#22d3ee", "-", "BOUNDED_ALTERNATIVE"),
    }
    for hkey, (col, ls, lbl) in styles.items():
        errs = [mp[hkey]["horizons"][h]["mean_error_m"] for h in hs]
        covs = [mp[hkey]["horizons"][h]["envelope_coverage_ratio"] * 100.0 for h in hs]
        axes[0].plot(hs, errs, marker="o", color=col, linestyle=ls, label=lbl, linewidth=2)
        axes[1].plot(hs, covs, marker="s", color=col, linestyle=ls, label=lbl, linewidth=2)
    axes[0].set_title("Mean Position Error vs Horizon (m)")
    axes[0].set_ylabel("Mean L2 Error (m)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Nominal Envelope Containment vs Horizon (%)")
    axes[1].set_ylabel("Containment (%) (Non-Probabilistic Bound)")
    axes[1].set_ylim(0, 108)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Phase 04 Motion Prediction Hypothesis Ablation (Moving, Braking, Cut-In, Crossing Actors)", fontsize=11)
    fig.tight_layout()
    fig.savefig(assets_dir / "phase04_motion_prediction_ablation.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full Phase 04 scenario evaluations and ablations.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase04_planning.yaml")
    parser.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "reports" / "assets" / "phase04")
    parser.add_argument("--exp-dir", type=Path, default=REPO_ROOT / "experiments" / "phase04")
    parser.add_argument("--stress-seed", type=int, default=202604)
    parser.add_argument("--stress-count", type=int, default=24)
    args = parser.parse_args()

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    args.exp_dir.mkdir(parents=True, exist_ok=True)

    cfg_sha256 = _sha256_file(args.config)
    cfg_lat = PlanningEngineConfig.from_yaml(args.config, planner_mode="frenet_lattice")
    cfg_ref = PlanningEngineConfig.from_yaml(args.config, planner_mode="reference_baseline")

    runner_lat = ScenarioRunner(cfg_lat, seed=42)
    runner_ref = ScenarioRunner(cfg_ref, seed=42)

    print(f"[Eval] Frozen config: {args.config} (SHA-256: {cfg_sha256[:16]}...)")

    print("[Eval 1/5] Running Dev + Mandatory Acceptance Suite (Frenet Lattice vs Reference Baseline)...")
    dev_lat = runner_lat.run_suite("dev_frenet_lattice", DEV_SCENARIOS)
    mand_lat = runner_lat.run_suite("mandatory_acceptance_frenet_lattice", MANDATORY_ACCEPTANCE_SCENARIOS)
    mand_ref = runner_ref.run_suite("mandatory_acceptance_reference_baseline", MANDATORY_ACCEPTANCE_SCENARIOS)
    print(
        f"  Mandatory Lattice:  {mand_lat.passed_count}/{mand_lat.scenario_count} passed | "
        f"coll={mand_lat.total_collisions_independent_oracle} invalid={mand_lat.total_invalid_plans_accepted} "
        f"prog={mand_lat.mean_route_progress_m:.1f}m"
    )
    print(
        f"  Mandatory Baseline: {mand_ref.passed_count}/{mand_ref.scenario_count} passed | "
        f"coll={mand_ref.total_collisions_independent_oracle} invalid={mand_ref.total_invalid_plans_accepted} "
        f"prog={mand_ref.mean_route_progress_m:.1f}m"
    )

    print("[Eval 2/5] Running UNTOUCHED Held-Out Final Evaluation Suite (Frozen Config)...")
    ho_lat = runner_lat.run_suite("heldout_final_frenet_lattice", HELDOUT_FINAL_SCENARIOS)
    ho_ref = runner_ref.run_suite("heldout_final_reference_baseline", HELDOUT_FINAL_SCENARIOS)
    print(
        f"  Held-Out Lattice:   {ho_lat.passed_count}/{ho_lat.scenario_count} passed | "
        f"coll={ho_lat.total_collisions_independent_oracle} invalid={ho_lat.total_invalid_plans_accepted} "
        f"prog={ho_lat.mean_route_progress_m:.1f}m"
    )
    print(
        f"  Held-Out Baseline:  {ho_ref.passed_count}/{ho_ref.scenario_count} passed | "
        f"coll={ho_ref.total_collisions_independent_oracle} invalid={ho_ref.total_invalid_plans_accepted} "
        f"prog={ho_ref.mean_route_progress_m:.1f}m"
    )

    print("[Eval 3/5] Running Perception Error Injection Comparison Modes A-E...")
    shared_ids = (
        "nom_01_straight_lane_follow",
        "nom_02_curved_reference_path",
        "nom_03_stationary_obstacle_ahead",
        "nom_04_slower_moving_lead",
        "chal_01_simulated_cut_in",
        "chal_02_abrupt_lead_decel",
        "chal_03_crossing_pedestrian",
        "chal_06_unknown_occupancy_ahead",
    )
    shared_scens = tuple(get_scenario_by_id(sid) for sid in shared_ids)
    modes_out: dict[str, Any] = {}
    for pm in PerceptionMode:
        rep = runner_lat.run_suite(f"modes_eval_{pm.value}", shared_scens, mode=pm)
        modes_out[pm.value] = rep.to_dict()
        print(
            f"  {pm.value:40s} pass={rep.passed_count}/{rep.scenario_count} "
            f"coll={rep.total_collisions_independent_oracle} invalid={rep.total_invalid_plans_accepted} "
            f"prog={rep.mean_route_progress_m:.1f}m feas={rep.mean_feasible_plan_rate*100:.1f}%"
        )

    print(f"[Eval 4/5] Running Randomized Seeded Stress Suite (seed={args.stress_seed}, n={args.stress_count})...")
    stress_scens = generate_randomized_seeded_suite(seed=args.stress_seed, count=args.stress_count)
    stress_ora = runner_lat.run_suite("randomized_stress_oracle", stress_scens, mode=PerceptionMode.MODE_A_SIM_ORACLE)
    stress_noi = runner_lat.run_suite("randomized_stress_noisy_sim_perception", stress_scens, mode=PerceptionMode.MODE_C_SIM_PERCEPTION_NOISY)
    print(
        f"  Stress Oracle: {stress_ora.passed_count}/{stress_ora.scenario_count} passed | "
        f"coll={stress_ora.total_collisions_independent_oracle} invalid={stress_ora.total_invalid_plans_accepted}"
    )
    print(
        f"  Stress Noisy:  {stress_noi.passed_count}/{stress_noi.scenario_count} passed | "
        f"coll={stress_noi.total_collisions_independent_oracle} invalid={stress_noi.total_invalid_plans_accepted}"
    )

    print("[Eval 5/5] Running Motion Prediction Multi-Horizon Ablation & Candidate Audit Examples...")
    mp_ablation = _run_motion_prediction_ablation()
    _collect_candidate_examples(cfg_lat, args.exp_dir / "candidate_examples_and_rejections.json")

    payload = {
        "schema_version": "4.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(args.config.relative_to(REPO_ROOT).as_posix()),
        "config_version": cfg_lat.config_version,
        "config_sha256": cfg_sha256,
        "dev_frenet_lattice": dev_lat.to_dict(),
        "mandatory_acceptance_frenet_lattice": mand_lat.to_dict(),
        "mandatory_acceptance_reference_baseline": mand_ref.to_dict(),
        "heldout_final_frenet_lattice": ho_lat.to_dict(),
        "heldout_final_reference_baseline": ho_ref.to_dict(),
        "perception_modes_a_to_e": modes_out,
        "randomized_stress_oracle": stress_ora.to_dict(),
        "randomized_stress_noisy_sim_perception": stress_noi.to_dict(),
        "motion_prediction_ablation": mp_ablation,
    }
    out_json = args.assets_dir / "phase04_eval_results.json"
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    _plot_charts(payload, args.assets_dir)
    print(f"[Eval] Complete! Saved {out_json} and summary charts in {args.assets_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
