"""Run matched Phase 07 planner and adapter benchmarks in software simulation."""

from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.adapters.simulator_adapter import ResearchSimulatorAdapter
from simulation.core.closed_loop import ClosedLoopSimulator
from simulation.scenarios.phase05_catalog import get_phase05_scenario
from src.planning.experimental_v7 import run_matched_high_density_benchmark


def benchmark_inspection(*, seed: int = 42, order_offset: int = 0) -> dict:
    scenario = get_phase05_scenario("p5_dev_01_straight_offset_recovery")
    profiles = ("direct", "lightweight", "full_research")
    rates = {name: [] for name in profiles}
    for trial in range(5):
        direct = ClosedLoopSimulator(scenario, seed=seed)
        lightweight = ResearchSimulatorAdapter(scenario, seed=seed, inspection_mode="lightweight")
        full = ResearchSimulatorAdapter(scenario, seed=seed)
        runners = (direct, lightweight, full)
        traces = [[], [], []]
        try:
            for runner in runners:
                for _ in range(20):
                    runner.step()
            elapsed = [0.0, 0.0, 0.0]
            for block in range(10):
                offset = (trial + block + order_offset) % len(runners)
                for index in (*range(offset, len(runners)), *range(offset)):
                    start = perf_counter()
                    steps = [runners[index].step() for _ in range(25)]
                    elapsed[index] += perf_counter() - start
                    traces[index].extend(step.replay_frame for step in steps)
            for direct_frame, light_frame, full_frame in zip(*traces, strict=True):
                if not direct_frame.ego_true == light_frame.ego_true == full_frame.ego_true:
                    raise AssertionError(f"Physics mismatch at step {direct_frame.step_index}")
                for key in ("planner_state", "selected_candidate_id", "selected_trajectory_xy"):
                    if not direct_frame.planning_summary[key] == light_frame.planning_summary[key] == full_frame.planning_summary[key]:
                        raise AssertionError(f"Planning mismatch for {key} at step {direct_frame.step_index}")
            for profile, seconds in zip(profiles, elapsed, strict=True):
                rates[profile].append(250 / seconds)
        finally:
            lightweight.close()
            full.close()
    medians = {profile: median(samples) for profile, samples in rates.items()}
    degradation = {profile: 100 * (1 - medians[profile] / medians["direct"]) for profile in profiles[1:]}
    return {"scenario_id": scenario.scenario_id, "seed": seed, "trials": 5, "warmup_steps": 20, "measured_steps": 250,
            "rates_steps_per_sec": rates, "median_steps_per_sec": medians, "degradation_pct": degradation,
            "lightweight_passes_5pct_target": degradation["lightweight"] <= 5.0, "max_physics_diff_m": 0.0}


def main() -> None:
    out = ROOT / "reports/assets/phase07"
    out.mkdir(parents=True, exist_ok=True)
    for filename, report in (
        ("workstream_g_high_density_planner.json", run_matched_high_density_benchmark(
            obstacle_counts=(0, 1, 3, 5, 6, 10, 12, 20, 30, 40, 50))),
        ("workstream_h_inspection_profiles.json", benchmark_inspection()),
    ):
        path = out / filename
        report["generated_utc"] = datetime.now(UTC).isoformat()
        report["provenance"] = "SIMULATION_ONLY_EXPERIMENTAL_RESEARCH"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
