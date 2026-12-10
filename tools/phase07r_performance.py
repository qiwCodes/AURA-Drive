"""Run preregistered CPU benchmarks in separate local processes."""

import argparse
import json
from pathlib import Path
from statistics import median, stdev
import subprocess
import sys

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / "reports/assets/phase07r"
LOGS = ROOT / "experiments/phase07r"
CONFIG = ROOT / "configs/phase07r_evaluation.yaml"


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def host_sample():
    memory = psutil.virtual_memory()
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        gpu_load, gpu_memory = map(int, gpu.split(","))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        gpu_load = gpu_memory = None
    return {"cpu_pct": psutil.cpu_percent(interval=.3), "available_ram_bytes": memory.available,
            "gpu_utilization_pct": gpu_load, "gpu_memory_used_mib": gpu_memory}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("planner", "inspection", "inspection-child"))
    parser.add_argument("--round", type=int)
    args = parser.parse_args()
    if args.mode == "planner":
        from src.planning.experimental_v7 import run_matched_high_density_benchmark

        result = run_matched_high_density_benchmark(
            obstacle_counts=(0, 1, 3, 5, 6, 10, 12, 20, 30, 40, 50), capture_publication=True,
        )
        attempts = result["publication_attempts"]
        result["enforced_late_accepted"] = sum(row["wallclock_enforced"] and row["deadline_missed"] and row["accepted"] for row in attempts)
        write(OUTPUT / "publication_deadline_evaluation.json", result)
        print(f"Recorded {len(attempts)} attempts; enforced late acceptance={result['enforced_late_accepted']}", flush=True)
        return

    protocol = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["inspection"]
    if args.mode == "inspection-child":
        from tools.benchmark_phase07_planning_and_inspection import benchmark_inspection

        start = host_sample()
        result = benchmark_inspection(seed=protocol["seeds"][args.round], order_offset=args.round % 3)
        result.update(round_index=args.round, pid=psutil.Process().pid, start_load=start, end_load=host_sample())
        warmup = (result["warmup_steps"], result["measured_steps"], result["trials"])
        assert warmup == (protocol["warmup_steps"], protocol["measured_steps"], protocol["trials_per_process"])
        assert result["scenario_id"] == protocol["scenario_id"]
        write(LOGS / f"inspection_round_{args.round}.json", result)
        return

    rounds = []
    for index in range(len(protocol["seeds"])):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "inspection-child", "--round", str(index)], check=True)
        rounds.append(json.loads((LOGS / f"inspection_round_{index}.json").read_text(encoding="utf-8")))
    assert len({row["pid"] for row in rounds}) == len(rounds)
    summary = {}
    for profile in ("lightweight", "full_research"):
        paired = [[100 * (1 - observed / direct) for direct, observed in zip(
            row["rates_steps_per_sec"]["direct"], row["rates_steps_per_sec"][profile], strict=True,
        )] for row in rounds]
        estimates = [median(trial) for trial in paired]
        interval = [min(estimates), max(estimates)]
        target = protocol["target_max_degradation_pct"]
        summary[profile] = {"median_degradation_pct": median(estimates), "round_stddev_pct": stdev(estimates),
                            "median_sign_interval_93_75_pct": interval, "worst_paired_trial_pct": max(map(max, paired)),
                            "paired_trial_degradation_pct": paired, "round_medians_pct": estimates,
                            "status": "PASS" if interval[1] <= target else "MISS" if interval[0] > target else "INCONCLUSIVE"}
    write(OUTPUT / "inspection_benchmark.json", {
        "schema_version": "7.1.0-inspection-benchmark", "protocol": protocol, "rounds": rounds, "summary": summary,
    })
    print(json.dumps({p: {k: v for k, v in m.items() if k != "paired_trial_degradation_pct"} for p, m in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
