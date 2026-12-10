"""Generate all Phase 04 synthetic planning demos (12), failure gallery, and passive Phase 03 real-data diagnostics (4).

Strict safety & epistemic containment:
- Synthetic planning demos (12) are stamped `SIMULATION ONLY - EXPERIMENTAL PLANNING` and saved as PNGs
  in `reports/assets/phase04/` plus MP4 videos and machine-readable JSON traces in `experiments/phase04/demos/`.
- Passive Phase 03 real-data diagnostics (4) are stamped `EXPERIMENTAL OFFLINE PERCEPTION - NOT DRIVING GUIDANCE`,
  run strictly through `Phase03SceneAdapter.audit_real_replay()` and `OperatingMode.OFFLINE_REAL_REPLAY`,
  and assert ZERO emitted trajectories (`selected_candidate is None`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.visualizer_v2 import PHASE02_STAMP, PerceptionVisualizerV2
from src.contracts.planning import BehaviorState, OperatingMode
from src.fusion import (
    LaneReconstructionConfig,
    SpatialFusionConfig,
    SpatialSceneFuser,
    TemporalBEVConfig,
    UnavailableEgoMotionProvider,
)
from src.geometry import BEVGridSpec, load_camera_registry
from src.perception.orchestrator import SchedulePolicy
from src.planning import (
    Phase03SceneAdapter,
    PlanningEngine,
    PlanningEngineConfig,
)
from simulation.scenario_runner import PerceptionMode, ScenarioRunner, ScenarioStepRecord
from simulation.scenarios import ScenarioManifest, get_scenario_by_id
from tools.demo_phase03 import (
    CAMERAS_YAML,
    _build_orchestrator,
    _draw_camera_overlay,
    _load_spatial_cfg,
    open_validated_video,
)
from visualization.bev_2d import ScientificBEVRenderer
from visualization.planning_viz import (
    SYNTHETIC_WATERMARK,
    render_planning_2d,
    render_planning_combined,
    render_real_replay_diagnostic_panel,
)


def _write_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: float = 5.0) -> None:
    if not frames_bgr:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames_bgr:
        if fr.shape[:2] != (h, w):
            fr = cv2.resize(fr, (w, h))
        writer.write(fr)
    writer.release()


def _save_demo_trace(
    demo_name: str,
    manifest: ScenarioManifest,
    metrics: Any,
    records: list[ScenarioStepRecord],
    json_dir: Path,
) -> Path:
    json_dir.mkdir(parents=True, exist_ok=True)
    out_path = json_dir / f"{demo_name}_trace.json"
    payload = {
        "demo_name": demo_name,
        "watermark": SYNTHETIC_WATERMARK,
        "scenario_id": manifest.scenario_id,
        "description": manifest.description,
        "metrics": metrics.to_dict(),
        "sample_steps": [
            {
                "step_idx": r.step_idx,
                "t_sec": r.t_sec,
                "ego_true": r.ego_true.to_dict(),
                "planner_state": r.result.planner_state.value,
                "fallback_active": r.result.fallback_active,
                "fallback_reason": r.result.fallback_reason,
                "selected_candidate_id": r.result.selected_candidate.candidate_id if r.result.selected_candidate else None,
                "selected_cost": (
                    r.result.selected_candidate.cost_breakdown.to_dict()
                    if (r.result.selected_candidate and r.result.selected_candidate.cost_breakdown)
                    else None
                ),
                "feasible_count": r.result.feasible_candidates_count,
                "rejected_count": r.result.rejected_candidates_count,
                "planning_latency_ms": r.result.planning_latency_ms,
                "oracle_collision": r.oracle_step.collision,
                "oracle_min_gt_clearance_m": r.oracle_step.min_gt_clearance_m,
            }
            for r in records[::3]
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return out_path


def _generate_synthetic_demos(
    cfg: PlanningEngineConfig,
    assets_dir: Path,
    exp_dir: Path,
    *,
    write_videos: bool = True,
) -> list[dict[str, Any]]:
    runner = ScenarioRunner(cfg, seed=42)
    assets_dir.mkdir(parents=True, exist_ok=True)
    video_dir = exp_dir / "demos"
    video_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict[str, Any]] = []

    single_demos: list[tuple[str, str, PerceptionMode, int, str]] = [
        ("demo01_nominal_lane_following", "nom_01_straight_lane_follow", PerceptionMode.MODE_A_SIM_ORACLE, 15, "2d"),
        ("demo02_curved_reference_path", "nom_02_curved_reference_path", PerceptionMode.MODE_A_SIM_ORACLE, 18, "2d"),
        ("demo03_stationary_obstacle", "nom_03_stationary_obstacle_ahead", PerceptionMode.MODE_A_SIM_ORACLE, 14, "2d"),
        ("demo04_slower_moving_lead", "nom_04_slower_moving_lead", PerceptionMode.MODE_A_SIM_ORACLE, 18, "2d"),
        ("demo05_simulated_cut_in", "chal_01_simulated_cut_in", PerceptionMode.MODE_A_SIM_ORACLE, 14, "2d"),
        ("demo06_crossing_pedestrian_cyclist", "chal_03_crossing_pedestrian", PerceptionMode.MODE_A_SIM_ORACLE, 12, "2d"),
        ("demo07_unknown_occupancy_fallback", "chal_06_unknown_occupancy_ahead", PerceptionMode.MODE_A_SIM_ORACLE, 14, "2d"),
        ("demo08_stale_perception_fallback", "fault_03_stale_detections", PerceptionMode.MODE_A_SIM_ORACLE, 10, "2d"),
        ("demo09_no_feasible_trajectory", "chal_09_no_feasible_candidate", PerceptionMode.MODE_A_SIM_ORACLE, 0, "2d"),
        ("demo10_recovery_after_valid_inputs", "fault_12_recovery_after_valid_inputs_return", PerceptionMode.MODE_A_SIM_ORACLE, 14, "2d"),
        ("demo12_combined_2d_2p5d_planning", "nom_03b_offset_hazard_bypass", PerceptionMode.MODE_A_SIM_ORACLE, 16, "combined"),
    ]

    saved_for_gallery: dict[str, np.ndarray] = {}

    for demo_name, scen_id, pmode, key_idx, view_kind in single_demos:
        scen = get_scenario_by_id(scen_id)
        metrics, records = runner.run_scenario(scen, mode=pmode, record_steps=True)
        k_idx = min(key_idx, max(0, len(records) - 1))
        render_fn = render_planning_combined if view_kind == "combined" else render_planning_2d

        key_img = render_fn(records[k_idx], scen, title=f"{demo_name} ({scen_id})")
        png_path = assets_dir / f"{demo_name}.png"
        cv2.imwrite(str(png_path), key_img)

        if demo_name in {
            "demo07_unknown_occupancy_fallback",
            "demo08_stale_perception_fallback",
            "demo09_no_feasible_trajectory",
            "demo10_recovery_after_valid_inputs",
        }:
            saved_for_gallery[demo_name] = key_img

        mp4_path: Path | None = None
        if write_videos:
            frames = [render_fn(r, scen, title=f"{demo_name} ({scen_id})") for r in records]
            mp4_path = video_dir / f"{demo_name}.mp4"
            _write_mp4(frames, mp4_path, fps=5.0)

        trace_path = _save_demo_trace(demo_name, scen, metrics, records, video_dir)
        manifest_entries.append(
            {
                "demo_name": demo_name,
                "type": "synthetic_planning",
                "scenario_id": scen_id,
                "perception_mode": pmode.value,
                "png_path": str(png_path.relative_to(REPO_ROOT)),
                "mp4_path": str(mp4_path.relative_to(REPO_ROOT)) if mp4_path else None,
                "trace_json": str(trace_path.relative_to(REPO_ROOT)),
                "passed_acceptance": metrics.passed_acceptance,
                "collisions_independent_oracle": metrics.collision_count_independent_oracle,
                "invalid_plans_accepted": metrics.invalid_plan_accepted_count,
                "key_frame_state": records[k_idx].result.planner_state.value,
                "route_progress_m": metrics.simulated_route_progress_m,
            }
        )

    # Demo 11: Side-by-side Oracle vs Noisy SIM_PERCEPTION comparison!
    scen11 = get_scenario_by_id("nom_04_slower_moving_lead")
    m_ora, recs_ora = runner.run_scenario(scen11, mode=PerceptionMode.MODE_A_SIM_ORACLE, record_steps=True)
    m_noi, recs_noi = runner.run_scenario(scen11, mode=PerceptionMode.MODE_C_SIM_PERCEPTION_NOISY, record_steps=True)
    k11 = min(16, len(recs_ora) - 1, len(recs_noi) - 1)
    img_l = render_planning_2d(recs_ora[k11], scen11, title="MODE A: SIM_ORACLE (Exact GT)")
    img_r = render_planning_2d(recs_noi[k11], scen11, title="MODE C: SIM_PERCEPTION NOISY (Phase 03 IPM Noise)")
    # Resize side-by-side to clean 1600px width
    comp_pair = np.hstack([img_l, img_r])
    comp_small = cv2.resize(comp_pair, (1600, int(round(comp_pair.shape[0] * (1600.0 / comp_pair.shape[1])))), interpolation=cv2.INTER_AREA)
    png11 = assets_dir / "demo11_oracle_vs_noisy_perception.png"
    cv2.imwrite(str(png11), comp_small)
    mp4_11: Path | None = None
    if write_videos:
        n_min = min(len(recs_ora), len(recs_noi))
        frames11 = []
        for idx in range(n_min):
            fl = render_planning_2d(recs_ora[idx], scen11, title="MODE A: SIM_ORACLE")
            fr = render_planning_2d(recs_noi[idx], scen11, title="MODE C: SIM_PERCEPTION NOISY")
            pair = np.hstack([fl, fr])
            frames11.append(cv2.resize(pair, (1440, int(round(pair.shape[0] * (1440.0 / pair.shape[1])))), interpolation=cv2.INTER_AREA))
        mp4_11 = video_dir / "demo11_oracle_vs_noisy_perception.mp4"
        _write_mp4(frames11, mp4_11, fps=5.0)
    trace11 = _save_demo_trace("demo11_oracle_vs_noisy_perception", scen11, m_noi, recs_noi, video_dir)
    manifest_entries.append(
        {
            "demo_name": "demo11_oracle_vs_noisy_perception",
            "type": "synthetic_planning_comparison",
            "scenario_id": scen11.scenario_id,
            "perception_mode": "mode_a_vs_mode_c",
            "png_path": str(png11.relative_to(REPO_ROOT)),
            "mp4_path": str(mp4_11.relative_to(REPO_ROOT)) if mp4_11 else None,
            "trace_json": str(trace11.relative_to(REPO_ROOT)),
            "oracle_progress_m": m_ora.simulated_route_progress_m,
            "noisy_progress_m": m_noi.simulated_route_progress_m,
            "oracle_collisions": m_ora.collision_count_independent_oracle,
            "noisy_collisions": m_noi.collision_count_independent_oracle,
        }
    )

    # Build 2x2 Failure & Fallback Gallery PNG
    gal_keys = [
        "demo09_no_feasible_trajectory",
        "demo07_unknown_occupancy_fallback",
        "demo08_stale_perception_fallback",
        "demo10_recovery_after_valid_inputs",
    ]
    tiles = [cv2.resize(saved_for_gallery[k], (760, 486), interpolation=cv2.INTER_AREA) for k in gal_keys if k in saved_for_gallery]
    if len(tiles) == 4:
        gal = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
        cv2.imwrite(str(assets_dir / "phase04_failure_gallery.png"), gal)

    return manifest_entries


def _load_video_frames_rgb(video_path: Path, frame_indices: list[int]) -> list[tuple[int, np.ndarray]]:
    cap = open_validated_video(video_path)
    out = []
    for fi in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.release()
            raise RuntimeError(f"Failed to read frame {fi} from {video_path}")
        out.append((fi, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    return out


def _generate_real_replay_diagnostics(
    cfg: PlanningEngineConfig,
    assets_dir: Path,
    *,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    """Generate all 4 mandatory passive Phase 03 real-data eligibility diagnostics (ZERO trajectories!)."""
    adapter = Phase03SceneAdapter()
    engine = PlanningEngine(cfg)
    spatial_cfg = _load_spatial_cfg()
    registry = load_camera_registry(CAMERAS_YAML)
    bg = spatial_cfg["bev_grid"]
    lc = spatial_cfg["lane_reconstruction"]
    tc = spatial_cfg["temporal_bev"]
    grid = BEVGridSpec(
        float(bg["x_min_m"]), float(bg["x_max_m"]), float(bg["y_min_m"]), float(bg["y_max_m"]), float(bg["resolution_m_per_cell"])
    )
    bev_viz = ScientificBEVRenderer(bev_size_wh=(440, 560), stamp_text=PHASE02_STAMP)
    viz_v2 = PerceptionVisualizerV2(stamp_text=PHASE02_STAMP)

    orch = _build_orchestrator(device, SchedulePolicy.EVERY_FRAME, fps=10.0, strides=(1, 1, 1))
    fuser = SpatialSceneFuser(
        SpatialFusionConfig(
            allow_non_metric_fitting=True,
            allow_non_metric_stabilization=True,
            lane_reconstruction=LaneReconstructionConfig(
                min_component_area_px=int(lc["min_component_area_px"]),
                min_bev_points=int(lc["min_bev_points"]),
                min_x_span_m=float(lc["min_x_span_m"]),
            ),
            temporal_bev=TemporalBEVConfig(
                filter_mode=str(tc.get("filter_mode", "adaptive_kalman_ema")),
                base_ema_alpha=float(tc["base_ema_alpha"]),
                min_ema_alpha=float(tc["min_ema_alpha"]),
                max_ema_alpha=float(tc["max_ema_alpha"]),
                max_missing_frames=int(tc["max_missing_frames"]),
                max_stale_seconds=float(tc["max_stale_seconds"]),
            ),
        ),
        grid_spec=grid,
    )

    entries: list[dict[str, Any]] = []

    def _run_passive_case(
        diag_name: str,
        title: str,
        cam_title: str,
        frames_rgb: list[tuple[int, np.ndarray]],
        camera_profile_id: str,
        stream_id: str,
        fps: float,
        neutralize_false_my_car: bool = False,
    ) -> dict[str, Any]:
        orch.reset_stream(stream_id)
        fuser.reset_stream(stream_id)
        prof = registry[camera_profile_id]
        pf = scene = payload = rgb = None
        for fid, frgb in frames_rgb:
            rgb = frgb
            pf = orch.process_rgb(frgb, stream_id=stream_id, frame_id=fid, timestamp=fid / fps)
            scene, payload = fuser.fuse(pf, prof, UnavailableEgoMotionProvider().get_delta())
        assert pf is not None and scene is not None and payload is not None and rgb is not None

        # Passive audit & strict containment enforcement
        audit = adapter.audit_real_replay(scene)
        ctx = adapter.adapt_bev_scene(
            scene,
            payload,
            simulation_run_id="phase04_real_audit",
            scenario_id=diag_name,
            ego_state=None,
            route_intent=None,
            is_real_world_footage=True,
        )
        engine.reset()
        plan_res = engine.plan(ctx)

        # HARD SAFETY ASSERTIONS — ZERO trajectories permitted on real-world recorded footage!
        assert audit.planning_blocked_real_footage is True
        assert audit.emitted_trajectory is None
        assert ctx.operating_mode == OperatingMode.OFFLINE_REAL_REPLAY
        assert plan_res.selected_candidate is None
        assert plan_res.planner_state == BehaviorState.NO_METRIC_PLANNING

        supp_ids = {d["source_track_id"] for d in scene.suppressed_ego_detections if d.get("source_track_id") is not None}
        cam_rgb = _draw_camera_overlay(
            viz_v2,
            rgb,
            pf,
            suppressed_ids=supp_ids if not neutralize_false_my_car else None,
            verified_ego_mask=payload.verified_ego_mask,
            neutralize_false_my_car_in_overlay=neutralize_false_my_car,
        )
        side_rgb = bev_viz.render_side_by_side(
            cam_rgb,
            scene,
            bev_road_mask=payload.bev_road_mask,
            camera_title=cam_title,
            stamp=False,
        )
        src_bgr = cv2.cvtColor(side_rgb, cv2.COLOR_RGB2BGR)

        diag_img = render_real_replay_diagnostic_panel(
            source_image_bgr=src_bgr,
            report=audit,
            engine_result=plan_res,
            title=title,
        )
        png_path = assets_dir / f"{diag_name}.png"
        cv2.imwrite(str(png_path), diag_img)

        return {
            "demo_name": diag_name,
            "type": "passive_real_data_eligibility_diagnostic",
            "stream_id": stream_id,
            "camera_profile_id": camera_profile_id,
            "spatial_mode": audit.spatial_mode,
            "calibration_status": audit.calibration_status,
            "planning_blocked_real_footage": audit.planning_blocked_real_footage,
            "emitted_trajectory": audit.emitted_trajectory,
            "engine_state": plan_res.planner_state.value,
            "planning_eligible_for_simulation_if_synthetic": audit.planning_eligible_for_simulation_if_synthetic,
            "spatial_object_count": audit.spatial_object_count,
            "image_plane_only_object_count": audit.image_plane_only_object_count,
            "eligibility_failure_reasons": list(audit.eligibility_failure_reasons),
            "png_path": str(png_path.relative_to(REPO_ROOT)),
        }

    # 1. comma2k19 day (3-frame warmup -> frame 60, NON_METRIC, estimated calibration)
    day_vid = REPO_ROOT / "data" / "raw" / "phase02" / "videos" / "comma2k19_day_highway" / "video.mp4"
    day_frames = _load_video_frames_rgb(day_vid, [58, 59, 60])
    entries.append(
        _run_passive_case(
            "diag01_comma2k19_day_eligibility",
            "Passive Real Audit 01: comma2k19 Day (NON_METRIC - NO TRAJECTORY)",
            "comma2k19 DAY | NON-METRIC BEV | PASSIVE ELIGIBILITY AUDIT ONLY",
            day_frames,
            "comma2k19_eon_nominal",
            "diag01_comma2k19_day",
            20.0,
        )
    )

    # 2. comma2k19 dawn (3-frame warmup -> frame 60, NON_METRIC, estimated calibration)
    dawn_vid = REPO_ROOT / "data" / "raw" / "phase02" / "videos" / "comma2k19_dawn_highway" / "video.mp4"
    dawn_frames = _load_video_frames_rgb(dawn_vid, [58, 59, 60])
    entries.append(
        _run_passive_case(
            "diag02_comma2k19_dawn_eligibility",
            "Passive Real Audit 02: comma2k19 Dawn (NON_METRIC - NO TRAJECTORY)",
            "comma2k19 DAWN | LOW SUN | NON-METRIC PASSIVE ELIGIBILITY AUDIT",
            dawn_frames,
            "comma2k19_eon_nominal",
            "diag02_comma2k19_dawn",
            20.0,
        )
    )

    # 3. KITTI 0002 metric-estimated replay (3-frame warmup #155..#157 for ByteTrack confirmation!)
    kitti_dir = REPO_ROOT / "data" / "raw" / "phase03" / "kitti_disjoint_eval" / "seq_0002_frames" / "0002"
    kitti_frames = []
    for fid in (155, 156, 157):
        kp = kitti_dir / f"{fid:06d}.png"
        kbgr = cv2.imread(str(kp), cv2.IMREAD_COLOR)
        if kbgr is None:
            raise FileNotFoundError(f"Missing KITTI frame: {kp}")
        kitti_frames.append((fid, cv2.cvtColor(kbgr, cv2.COLOR_BGR2RGB)))
    entries.append(
        _run_passive_case(
            "diag03_kitti_metric_estimated_replay",
            "Passive Real Audit 03: KITTI 0002 Metric-Estimated Replay (Blocked for Planning)",
            "KITTI 0002 #157 | CORRECTED EGO MASK | REAL FOOTAGE BLOCKED FOR PLANNING",
            kitti_frames,
            "kitti_tracking_0002",
            "diag03_kitti0002",
            10.0,
            neutralize_false_my_car=True,
        )
    )

    # 4. Missing-calibration fallback (IMAGE_PLANE_ONLY -> NO_METRIC_PLANNING)
    entries.append(
        _run_passive_case(
            "diag04_missing_calibration_fallback",
            "Passive Real Audit 04: Missing Camera Calibration Fallback (IMAGE_PLANE_ONLY)",
            "MISSING CALIBRATION | IMAGE-PLANE-ONLY FALLBACK | NO METRIC PLANNING",
            kitti_frames,
            "uncalibrated_missing_fallback",
            "diag04_missing_calib",
            10.0,
            neutralize_false_my_car=True,
        )
    )

    orch.close()
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Phase 04 synthetic demos and passive real-data diagnostics.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase04_planning.yaml")
    parser.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "reports" / "assets" / "phase04")
    parser.add_argument("--exp-dir", type=Path, default=REPO_ROOT / "experiments" / "phase04")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-videos", action="store_true")
    args = parser.parse_args()

    cfg = PlanningEngineConfig.from_yaml(args.config)
    print("[Phase 04 Demos] Generating 12 synthetic planning demos + failure gallery...")
    syn_entries = _generate_synthetic_demos(cfg, args.assets_dir, args.exp_dir, write_videos=not args.no_videos)
    print(f"[Phase 04 Demos] Completed {len(syn_entries)} synthetic demos.")

    print("[Phase 04 Demos] Generating 4 passive Phase 03 real-data eligibility diagnostics (ZERO trajectories)...")
    diag_entries = _generate_real_replay_diagnostics(cfg, args.assets_dir, device=args.device)
    print(f"[Phase 04 Demos] Completed {len(diag_entries)} passive real-data diagnostics.")

    manifest = {
        "schema_version": "4.0.0",
        "config_version": cfg.config_version,
        "synthetic_demos_count": len(syn_entries),
        "real_replay_diagnostics_count": len(diag_entries),
        "synthetic_demos": syn_entries,
        "real_replay_diagnostics": diag_entries,
        "failure_gallery_png": "reports/assets/phase04/phase04_failure_gallery.png",
    }
    out_manifest = args.assets_dir / "demos_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[Phase 04 Demos] Saved manifest to {out_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
