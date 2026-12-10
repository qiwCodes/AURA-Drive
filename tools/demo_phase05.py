"""Phase 05 Demonstration & Synchronized Multi-Panel Video Generator (15 Required Demonstrations).

Produces:
- Crisp publication-grade PNG figures under `reports/assets/phase05/` (git-tracked, lightweight).
- Synchronized multi-panel MP4 simulation videos under `experiments/phase05/demos/` (gitignored).
- Versioned deterministic replay JSON files under `experiments/phase05/replays/` (gitignored).

Every video and figure carries the explicit `SIMULATION ONLY — EXPERIMENTAL RESEARCH` stamp
and visually separates ground-truth actors (dashed cyan) from AI perceived observations (solid coral).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.controllers import run_controller_comparison_suite
from simulation.core.closed_loop import ClosedLoopSimulator, run_fault08_warmup_ablation_study
from simulation.replay import save_replay
from simulation.scenarios.phase05_catalog import get_phase05_scenario
from simulation.sensors.neural_bridge import NeuralCameraPerceptionBridge
from simulation.sensors.virtual_camera import PerspectiveVirtualCamera, VirtualCameraConfig
from src.contracts.simulation import ExecutionPolicy, SimulationMode

ASSETS_DIR = ROOT / "reports" / "assets" / "phase05"
VIDEO_DIR = ROOT / "experiments" / "phase05" / "demos"
REPLAY_DIR = ROOT / "experiments" / "phase05" / "replays"


def _render_bev_panel(payload: dict[str, Any], width: int = 640, height: int = 480) -> np.ndarray:
    """Render metric ego-centered scientific BEV panel (RGB uint8)."""
    img = np.full((height, width, 3), (8, 13, 20), dtype=np.uint8)
    ego = payload["ego_true"]
    ex, ey, eyaw = float(ego["x_m"]), float(ego["y_m"]), float(ego["yaw_rad"])
    c, s = math.cos(eyaw), math.sin(eyaw)
    x_min, x_max, y_half = -8.0, 52.0, 16.0

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        dx, dy = wx - ex, wy - ey
        lx, ly = dx * c + dy * s, -dx * s + dy * c
        u = int(round(width * 0.5 - (ly / y_half) * (width * 0.46)))
        v = int(round(height - ((lx - x_min) / (x_max - x_min)) * height))
        return u, v

    # Grid lines
    for gx in range(0, 55, 10):
        _, pv = to_px(ex + gx * c, ey + gx * s)
        cv2.line(img, (0, pv), (width, pv), (22, 34, 52), 1)
        cv2.putText(img, f"{gx}m", (6, max(14, pv - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 130, 155), 1, cv2.LINE_AA)

    # Road boundaries
    road = payload.get("road_preview", {})
    for key, col in (("left_boundary_xy", (90, 108, 130)), ("right_boundary_xy", (90, 108, 130)), ("centerline_xy", (120, 138, 160))):
        pts = road.get(key) or []
        if len(pts) >= 2:
            arr = np.array([to_px(p[0], p[1]) for p in pts], dtype=np.int32)
            cv2.polylines(img, [arr], False, col, 2 if "boundary" in key else 1, cv2.LINE_AA)

    # Unknown regions
    for poly in road.get("unknown_regions_xy") or []:
        if len(poly) >= 3:
            arr = np.array([to_px(p[0], p[1]) for p in poly], dtype=np.int32)
            overlay = img.copy()
            cv2.fillPoly(overlay, [arr], (220, 145, 20))
            cv2.addWeighted(overlay, 0.28, img, 0.72, 0, img)
            cv2.polylines(img, [arr], True, (245, 168, 25), 2, cv2.LINE_AA)

    # Executed ego trail
    trail = payload.get("ego_trail_xy") or []
    if len(trail) >= 2:
        arr = np.array([to_px(p[0], p[1]) for p in trail], dtype=np.int32)
        cv2.polylines(img, [arr], False, (56, 189, 248), 2, cv2.LINE_AA)

    # Planning candidates & selected plan
    plan = payload.get("planning_summary") or {}
    for cand_pts in plan.get("candidate_paths_xy") or []:
        if len(cand_pts) >= 2:
            arr = np.array([to_px(p[0], p[1]) for p in cand_pts], dtype=np.int32)
            cv2.polylines(img, [arr], False, (58, 74, 96), 1, cv2.LINE_AA)
    sel_pts = plan.get("selected_trajectory_xy") or []
    if len(sel_pts) >= 2:
        arr = np.array([to_px(p[0], p[1]) for p in sel_pts], dtype=np.int32)
        sel_col = (245, 158, 11) if plan.get("is_fallback") else (16, 185, 129)
        cv2.polylines(img, [arr], False, sel_col, 3, cv2.LINE_AA)

    def draw_box(wx: float, wy: float, wyaw: float, length: float, wid: float, col: tuple[int, int, int], fill: bool = True) -> None:
        hl, hw = 0.5 * length, 0.5 * wid
        ca, sa = math.cos(wyaw), math.sin(wyaw)
        pts = np.array(
            [to_px(wx + ca * lx - sa * ly, wy + sa * lx + ca * ly) for lx, ly in ((hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw))],
            dtype=np.int32,
        )
        if fill:
            ov = img.copy()
            cv2.fillPoly(ov, [pts], col)
            cv2.addWeighted(ov, 0.30, img, 0.70, 0, img)
        cv2.polylines(img, [pts], True, col, 2, cv2.LINE_AA)

    # GT actors (cyan) vs AI perceived actors (coral)
    for a in payload.get("actors") or []:
        draw_box(float(a["x_m"]), float(a["y_m"]), float(a["yaw_rad"]), float(a["length_m"]), float(a["width_m"]), (34, 211, 238), fill=False)
    for o in (payload.get("perception_summary") or {}).get("observed_actors") or []:
        draw_box(float(o["x_m"]), float(o["y_m"]), float(o.get("yaw_rad", 0.0)), float(o.get("length_m", 4.2)), float(o.get("width_m", 1.8)), (244, 63, 94), fill=True)

    # Ego vehicle
    vp = payload.get("vehicle_parameters") or {"length_m": 4.5, "width_m": 1.85}
    draw_box(ex, ey, eyaw, float(vp["length_m"]), float(vp["width_m"]), (56, 189, 248), fill=True)

    cv2.putText(img, "SCIENTIFIC BEV (GT=Cyan outline | AI=Coral fill | Plan=Green/Amber)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 230, 242), 1, cv2.LINE_AA)
    return img


def _render_telemetry_panel(payload: dict[str, Any], width: int = 640, height: int = 480) -> np.ndarray:
    """Render dark-mode telemetry summary card (RGB uint8)."""
    img = np.full((height, width, 3), (12, 18, 28), dtype=np.uint8)
    ego = payload["ego_true"]
    plan = payload.get("planning_summary") or {}
    ctrl = payload.get("control_summary") or {}
    perc = payload.get("perception_summary") or {}
    cl_val = payload.get("min_clearance_m")
    cl_str = f"{float(cl_val):.2f} m" if cl_val is not None else "clear"
    lines = [
        ("SIMULATION ONLY - EXPERIMENTAL RESEARCH", (245, 158, 11), 0.60, 2),
        (f"Scenario: {payload['scenario_id']}", (226, 232, 240), 0.52, 1),
        (f"Mode: {payload['simulation_mode'].upper()}  |  Outcome: {payload['outcome'].upper()}", (56, 189, 248), 0.50, 1),
        (f"Sim Time: {payload['sim_time_sec']:.2f} s  |  Step: {payload['step_index']}  |  Seed: {payload['seed']}", (200, 214, 229), 0.48, 1),
        ("", (0, 0, 0), 0.3, 1),
        (f"Ego Speed: {ego['speed_mps']:.2f} m/s  |  Target: {ctrl.get('target_speed_mps', 0.0):.2f} m/s", (16, 185, 129), 0.50, 1),
        (f"Accel: {ego['accel_mps2']:+.2f} m/s^2  |  Steer: {math.degrees(ego['steering_angle_rad']):+.1f} deg", (226, 232, 240), 0.48, 1),
        (f"CTE: {ctrl.get('cross_track_error_m', 0.0):+.3f} m  |  Heading Err: {ctrl.get('heading_error_rad', 0.0):+.3f} rad", (226, 232, 240), 0.48, 1),
        (f"Planner State: {plan.get('planner_state', '--')}  |  Behavior: {plan.get('behavior_state', '--')}", (250, 204, 21), 0.48, 1),
        (f"Active Controller: {ctrl.get('controller_name', '--')}  |  Fallback: {ctrl.get('is_fallback_control', False)}", (226, 232, 240), 0.48, 1),
        (f"Plan Lat: {plan.get('compute_latency_ms') or 0.0:.2f} ms  |  Ctrl Lat: {ctrl.get('compute_latency_ms') or 0.0:.3f} ms", (167, 139, 250), 0.48, 1),
        (f"Obs Age: {perc.get('observation_age_sec', 0.0):.2f} s  |  Plan Age: {ctrl.get('plan_age_sec') or 0.0:.2f} s", (200, 214, 229), 0.48, 1),
        (f"Min Clearance: {cl_str}  |  Collisions: {payload.get('collision_count', 0)}", (244, 63, 94) if payload.get("collision_count", 0) > 0 else (16, 185, 129), 0.50, 1),
        (f"Deadline Misses: {payload.get('deadline_misses', 0)}  |  Lighting: {payload.get('lighting_preset', 'daylight')}", (200, 214, 229), 0.48, 1),
    ]
    nm = perc.get("neural_metrics")
    if nm:
        r_str = f"{float(nm['road_iou']):.3f}" if nm.get("road_iou") is not None else "n/a"
        l_str = f"{float(nm['lane_iou']):.3f}" if nm.get("lane_iou") is not None else "n/a"
        m_str = f"{float(nm['movable_iou']):.3f}" if nm.get("movable_iou") is not None else "n/a"
        lines.append(
            (
                f"Neural: Road IoU={r_str} Lane={l_str} Mov={m_str}",
                (167, 139, 250),
                0.46,
                1,
            )
        )
    y = 34
    for text, col, scale, thick in lines:
        if text:
            cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)
        y += 28
    # Recent events box
    cv2.putText(img, "RECENT EVENTS:", (16, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1, cv2.LINE_AA)
    y += 26
    for ev in (payload.get("recent_events") or [])[-3:]:
        msg = f"t={ev.get('sim_time_sec', 0.0):.2f}s [{ev.get('source', 'sim')}] {ev.get('message', ev.get('event_type', ''))}"[:74]
        cv2.putText(img, msg, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (203, 213, 225), 1, cv2.LINE_AA)
        y += 20
    return img


def _compose_quad_frame(cam_rgb: np.ndarray, overlay_rgb: np.ndarray, bev_rgb: np.ndarray, telem_rgb: np.ndarray) -> np.ndarray:
    top = np.hstack([cam_rgb, overlay_rgb])
    bot = np.hstack([bev_rgb, telem_rgb])
    quad = np.vstack([top, bot])
    # Top safety bar
    cv2.rectangle(quad, (0, 0), (quad.shape[1], 24), (20, 14, 18), -1)
    cv2.putText(
        quad,
        "SIMULATION ONLY - EXPERIMENTAL RESEARCH | AURA Drive Phase 05 Synchronized 4-Panel Demo",
        (12, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (245, 178, 32),
        1,
        cv2.LINE_AA,
    )
    return quad


def _record_demo(
    demo_name: str,
    scenario_id: str,
    mode: SimulationMode,
    *,
    lighting_override: str | None = None,
    max_duration_sec: float | None = None,
    save_video: bool = True,
    save_replay_file: bool = False,
    neural_bridge: NeuralCameraPerceptionBridge | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    sc = get_phase05_scenario(scenario_id)
    if lighting_override is not None:
        sc = replace(sc, lighting_preset=lighting_override)
    if max_duration_sec is not None:
        sc = replace(sc, duration_sec=min(sc.duration_sec, max_duration_sec))

    cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset=sc.lighting_preset))
    if neural_bridge is not None:
        neural_bridge.virtual_camera = cam

    sim = ClosedLoopSimulator(
        sc,
        simulation_mode=mode,
        execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
        lateral_controller_name="stanley",
        longitudinal_controller_name="pid",
        neural_bridge=neural_bridge,
        virtual_camera=cam,
        seed=seed,
    )

    video_path = VIDEO_DIR / f"{demo_name}.mp4"
    writer = None
    if save_video:
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (1280, 960))

    snapshots_quad: list[np.ndarray] = []
    step_count = int(round(sc.duration_sec / 0.02))
    # Capture frame at t=0 and every 5 physics ticks (10 Hz video)
    for k in range(step_count + 1):
        if k > 0:
            sim.step()
        if k % 5 == 0:
            payload = sim.get_ui_state_payload()
            cam_rgb, ov_rgb = sim.render_front_camera_rgb()
            bev_rgb = _render_bev_panel(payload)
            telem_rgb = _render_telemetry_panel(payload)
            quad = _compose_quad_frame(cam_rgb, ov_rgb, bev_rgb, telem_rgb)
            if writer is not None:
                writer.write(cv2.cvtColor(quad, cv2.COLOR_RGB2BGR))
            if k in {step_count // 3, (2 * step_count) // 3, step_count} or (len(snapshots_quad) == 0 and k >= 10):
                snapshots_quad.append(quad)

    if writer is not None:
        writer.release()

    # Save representative PNG frame (prefer mid/interesting frame)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    png_path = ASSETS_DIR / f"{demo_name}.png"
    chosen = snapshots_quad[min(len(snapshots_quad) - 1, 1)] if snapshots_quad else _compose_quad_frame(
        *sim.render_front_camera_rgb(), _render_bev_panel(sim.get_ui_state_payload()), _render_telemetry_panel(sim.get_ui_state_payload())
    )
    # Resize cleanly to 960x720 for crisp lightweight report PNG
    small = cv2.resize(chosen, (960, 720), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(png_path), cv2.cvtColor(small, cv2.COLOR_RGB2BGR))

    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"

    model_revs: dict[str, str] = {}
    if mode is SimulationMode.SIM_NEURAL_CAMERA:
        model_revs = {
            "phase01_unet_best_pt_sha256": _sha256(ROOT / "checkpoints" / "phase01" / "full_mobilenet_v3_large_unet" / "best.pt"),
            "phase03_calibration_sha256": _sha256(ROOT / "configs" / "phase03_segmentation_calibration.json"),
            "phase02_models_config_sha256": _sha256(ROOT / "configs" / "phase02_models.yaml"),
        }
    rec = sim.export_replay_record(
        config_sha256=_sha256(ROOT / "configs" / "phase05_simulator.yaml"),
        phase04_config_sha256=_sha256(ROOT / "configs" / "phase04_planning.yaml"),
        model_revisions=model_revs,
    )
    replay_file_name = None
    if save_replay_file:
        REPLAY_DIR.mkdir(parents=True, exist_ok=True)
        out_rep = save_replay(REPLAY_DIR / f"{demo_name}_replay.json", rec)
        replay_file_name = out_rep.name

    ev = rec.evaluation_summary
    print(f"  [DEMO] {demo_name}: outcome={ev['outcome']} coll={ev['collision_count']} prog={ev['progress_m']:.2f}m", flush=True)
    return {
        "demo_name": demo_name,
        "scenario_id": sc.scenario_id,
        "mode": mode.value,
        "lighting_preset": sc.lighting_preset,
        "outcome": ev["outcome"],
        "collision_count": ev["collision_count"],
        "progress_m": round(float(ev["progress_m"]), 3),
        "cross_track_rmse_m": round(float(ev["cross_track_rmse_m"]), 4),
        "png_asset": str(png_path.relative_to(ROOT)).replace("\\", "/"),
        "mp4_local": str(video_path.relative_to(ROOT)).replace("\\", "/") if save_video else None,
        "replay_local": replay_file_name,
    }


def _generate_controller_comparison_plot() -> dict[str, Any]:
    cmp = run_controller_comparison_suite()
    matrix = cmp["matrix"]
    labels: list[str] = []
    cte_vals: list[float] = []
    spd_vals: list[float] = []
    lat_vals: list[float] = []
    for lat_name, lon_map in matrix.items():
        for lon_name, entry in lon_map.items():
            agg = entry["aggregate"]
            labels.append(f"{lat_name}+{lon_name}")
            cte_vals.append(float(agg["cross_track_rmse_m"]))
            spd_vals.append(float(agg["speed_rmse_mps"]))
            lat_vals.append(float(agg["latency_p95_ms"]))

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=130)
    fig.patch.set_facecolor("#0b0f14")
    for ax in axes:
        ax.set_facecolor("#111822")
    colors = ["#38bdf8" if "stanley+pid" not in lb else "#10b981" for lb in labels]

    axes[0].barh(labels, cte_vals, color=colors)
    axes[0].set_title("Cross-Track RMSE (m) — Lower Better")
    axes[0].set_xlabel("m")

    axes[1].barh(labels, spd_vals, color=colors)
    axes[1].set_title("Speed RMSE (m/s) — Lower Better")
    axes[1].set_xlabel("m/s")

    axes[2].barh(labels, lat_vals, color=colors)
    axes[2].axvline(5.0, color="#f59e0b", linestyle="--", label="5.0 ms SLA")
    axes[2].set_title("Controller P95 Latency (ms)")
    axes[2].set_xlabel("ms")
    axes[2].legend(fontsize=8)

    fig.suptitle("SIMULATION ONLY — Phase 05 Dev-Suite Controller Comparison (Selected: Stanley + PID)", color="#f59e0b", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_png = ASSETS_DIR / "demo_03_controller_comparison.png"
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return {
        "demo_name": "demo_03_controller_comparison",
        "selected_primary_lateral": cmp["selected_primary_lateral"],
        "selected_primary_longitudinal": cmp["selected_primary_longitudinal"],
        "png_asset": str(out_png.relative_to(ROOT)).replace("\\", "/"),
    }


def _generate_warmup_ablation_plot() -> dict[str, Any]:
    variants = run_fault08_warmup_ablation_study(seed=42)
    names = list(variants.keys())
    vel_rmse = [variants[k]["velocity_rmse_mps"] or 0.0 for k in names]
    t_first = [variants[k]["time_to_first_valid_plan_sec"] or 0.0 for k in names]
    prog = [variants[k]["progress_m"] for k in names]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=130)
    fig.patch.set_facecolor("#0b0f14")
    for ax in axes:
        ax.set_facecolor("#111822")
    cols = ["#f43f5e", "#f59e0b", "#38bdf8", "#10b981"]

    axes[0].barh(names, vel_rmse, color=cols)
    axes[0].set_title("Velocity Estimation RMSE (m/s)")
    axes[0].set_xlabel("m/s")

    axes[1].barh(names, t_first, color=cols)
    axes[1].set_title("Time to First Valid Plan (s)")
    axes[1].set_xlabel("sec")

    axes[2].barh(names, prog, color=cols)
    axes[2].set_title("Collision-Free Progress (m)")
    axes[2].set_xlabel("m")

    fig.suptitle("SIMULATION ONLY — Workstream J fault_08 Warmup & Horizon Ablation (Zero Ego Freeze)", color="#f59e0b", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_png = ASSETS_DIR / "demo_12_fault08_warmup_ablation.png"
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return {
        "demo_name": "demo_12_fault08_warmup_ablation",
        "png_asset": str(out_png.relative_to(ROOT)).replace("\\", "/"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 15 Phase 05 visual demonstrations & videos.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)

    demos_summary: list[dict[str, Any]] = []
    print("Generating 15 Phase 05 Demonstrations (PNGs + Synchronized Multi-Panel MP4s + Replays)...", flush=True)

    # Non-neural demos (1..9 + 12..14) — full scenario duration for accurate completion outcomes!
    demos_summary.append(_record_demo("demo_01_straight_closed_loop", "p5_nom_01_straight_follow", SimulationMode.SIM_ORACLE, save_replay_file=True, seed=args.seed))
    demos_summary.append(_record_demo("demo_02_curved_road_tracking", "p5_nom_02_curved_follow", SimulationMode.SIM_ORACLE, seed=args.seed))
    demos_summary.append(_generate_controller_comparison_plot())
    demos_summary.append(_record_demo("demo_04_moving_lead_following", "p5_nom_06_moving_lead_follow", SimulationMode.SIM_ORACLE, seed=args.seed))
    demos_summary.append(_record_demo("demo_05_abrupt_lead_braking_stop", "p5_chal_02_abrupt_lead_braking", SimulationMode.SIM_ORACLE, seed=args.seed))
    demos_summary.append(_record_demo("demo_06_cut_in_vehicle_response", "p5_chal_01_cut_in_vehicle", SimulationMode.SIM_ORACLE, seed=args.seed))
    demos_summary.append(_record_demo("demo_07_crossing_pedestrian_yield", "p5_chal_03_crossing_pedestrian", SimulationMode.SIM_ORACLE, seed=args.seed))
    demos_summary.append(_record_demo("demo_08_occluded_obstacle_synth_perc", "p5_chal_05_occluded_obstacle", SimulationMode.SIM_PERCEPTION_SYNTHETIC, save_replay_file=True, seed=args.seed))
    demos_summary.append(_record_demo("demo_09_red_light_stop_and_go", "p5_chal_08_synthetic_traffic_light", SimulationMode.SIM_ORACLE, seed=args.seed))
    demos_summary.append(_generate_warmup_ablation_plot())
    demos_summary.append(_record_demo("demo_13_failure_deadline_overrun", "p5_tc_01_planner_deadline_overrun", SimulationMode.SIM_ORACLE, save_replay_file=True, seed=args.seed))
    demos_summary.append(_record_demo("demo_14_failure_unavoidable_collision", "p5_sanity_01_unavoidable_wall", SimulationMode.SIM_ORACLE, save_replay_file=True, seed=args.seed))

    # Real RTX 2060 CUDA SIM_NEURAL_CAMERA demos (10, 11, 15)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset="daylight"))
    bridge = NeuralCameraPerceptionBridge(cam, device=device, fps=10.0)
    demos_summary.append(_record_demo("demo_10_neural_camera_nominal", "p5_nom_01_straight_follow", SimulationMode.SIM_NEURAL_CAMERA, max_duration_sec=4.0, save_replay_file=True, neural_bridge=bridge, seed=args.seed))
    demos_summary.append(_record_demo("demo_11_neural_camera_lead_vehicle", "p5_nom_06_moving_lead_follow", SimulationMode.SIM_NEURAL_CAMERA, max_duration_sec=4.0, neural_bridge=bridge, seed=args.seed))
    demos_summary.append(_record_demo("demo_15_failure_neural_dusk_mismatch", "p5_nom_05_stationary_lead_stop", SimulationMode.SIM_NEURAL_CAMERA, lighting_override="dusk", max_duration_sec=4.5, neural_bridge=bridge, seed=args.seed))

    del bridge
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    manifest = {
        "schema_version": "5.0.0",
        "demo_count": len(demos_summary),
        "demos": demos_summary,
    }
    (ASSETS_DIR / "phase05_demos_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(f"ALL {len(demos_summary)} DEMONSTRATIONS GENERATED SUCCESSFULLY.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
