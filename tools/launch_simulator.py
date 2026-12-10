"""Local Windows launcher for the AURA Drive Phase 05 Interactive Simulation Research UI.

Usage:
    .\\.venv\\Scripts\\python.exe tools\\launch_simulator.py --port 8765
    .\\.venv\\Scripts\\python.exe tools\\launch_simulator.py --port 8765 --scenario p5_nom_01_straight_follow --mode sim_oracle

SIMULATION ONLY — EXPERIMENTAL RESEARCH.
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.app.server import run_simulator_server


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch AURA Drive Phase 05 Interactive Simulation Research UI (SIMULATION ONLY)"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Local bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port (default: 8765)")
    parser.add_argument(
        "--scenario",
        default="p5_nom_01_straight_follow",
        help="Initial Phase 05 scenario_id (default: p5_nom_01_straight_follow)",
    )
    parser.add_argument(
        "--mode",
        default="sim_oracle",
        choices=("sim_oracle", "sim_perception_synthetic", "sim_neural_camera"),
        help="Initial simulation mode (default: sim_oracle)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic simulation seed (default: 42)")
    parser.add_argument("--open-browser", action="store_true", help="Open local browser automatically")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/"
    print("=" * 72)
    print("AURA Drive — Phase 05 Closed-Loop Simulation Research Interface")
    print("BANNER: SIMULATION ONLY — EXPERIMENTAL RESEARCH")
    print(f"URL:      {url}")
    print(f"Scenario: {args.scenario} | Mode: {args.mode} | Seed: {args.seed}")
    print("Press Ctrl+C to stop the local research server.")
    print("=" * 72)

    if args.open_browser:
        webbrowser.open(url)

    run_simulator_server(
        host=args.host,
        port=args.port,
        initial_scenario_id=args.scenario,
        initial_mode=args.mode,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
