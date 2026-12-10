"""Phase 07 Workstreams D, E, F & I — Comprehensive Intelligence & Adverse-Condition Evaluation Suite.

Produces four verified, machine-readable scientific evidence archives under `reports/assets/phase07/`:
  1. `workstream_d_temporal_road_memory.json` (9-scenario controlled ablation + adversarial stress suite)
  2. `workstream_e_perception_robustness.json` (9-scenario NL-01..NL-08 ablation + false-suppression audit + passive real datasets)
  3. `workstream_f_spatial_localization.json` (4 localization methods + longitudinal/lateral + coverage + uncertainty calibration)
  4. `workstream_i_comprehensive_scenarios.json` (all 47 frozen Phase 05 scenarios + 14 Phase 07 adverse dev/heldout scenarios x multi-seed)

STRICT EPISTEMIC & SAFETY GUARANTEES:
- Frozen Phase 01–05 artifacts and hard safety constraints remain completely untouched.
- Zero Ground Truth leakage into neural perception, spatial fusion, temporal memory, planning, or control.
- Ideal-pose-assisted temporal road memory is ALWAYS explicitly labeled `ideal_pose_assisted`.
- Collision-free standstill is NEVER counted as route completion.
- Unresolved objects remain in the localization coverage denominator.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulation.core.closed_loop import ClosedLoopSimulator
from simulation.evaluator.independent_evaluator import EVALUATOR_VERSION
from simulation.scenarios.loader import scenario_from_dict
from simulation.scenarios.phase05_catalog import Phase05FaultInjection
from simulation.sensors.neural_bridge_v7 import NeuralCameraPerceptionBridgeV7, NeuralProfileV7Config, _ego_motion_from_states
from simulation.sensors.virtual_camera import PerspectiveVirtualCamera, VirtualCameraConfig
from src.contracts.planning import SimObstacleObservation, VelocityProvenance
from src.contracts.simulation import ExecutionPolicy, SimulationMode
from src.fusion.ego_motion import EgoMotionDelta, EgoMotionSource
from src.fusion.localization_v7 import (
    LocalizationV7Config,
    LocalizationV7Method,
    SpatialLocalizerV7,
    TemporalObjectLocalizerV7,
    evaluate_localization_errors,
)
from src.fusion.temporal_road_memory import (
    MemoryEgoMotionProvenance,
    TemporalRoadCellState,
    TemporalRoadMemoryConfig,
    TemporalRoadMemoryMap,
    evaluate_memory_against_gt_masks,
)
from src.geometry import RigidTransform, rotation_from_euler_zyx
from src.inference_backends import InferenceBackendKind, SchedulingProfile
from src.perception.comma10k import load_rgb_image
from src.perception.robustness_v7 import (
    PerceptionRobustnessConfig,
    RobustDetectionFilterV7,
    preprocess_rgb_for_robust_detection,
    recover_hallucinated_my_car_segmentation,
)
from tools.eval_phase05 import _load_frozen_thresholds
from tools.eval_phase07_backends_and_export import _greedy_match, parity_selected_backends

ASSETS_DIR = REPO_ROOT / "reports/assets/phase07"
PROVENANCE = "SIMULATION_ONLY_EXPERIMENTAL_RESEARCH"
MANIFEST_PATH = REPO_ROOT / "reports/assets/phase05/scenario_manifests_v5_1_lossless.json"
ADVERSE_CFG_PATH = REPO_ROOT / "configs/phase07_adverse_scenarios.yaml"

# Exact 9 frozen Phase 05 neural evaluation scenarios (verbatim match to reports/assets/phase05/neural_camera_eval_results.json)
FROZEN_9_NEURAL_SCENARIOS = [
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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _reset_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _load_spec_map() -> dict[str, Any]:
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {item["scenario_id"]: scenario_from_dict(item) for item in raw.get("scenarios", [])}


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter)


def _perturb_camera_rgb(rgb: np.ndarray, effect: str, rng: np.random.Generator) -> np.ndarray:
    if effect == "night_exposure":
        return cv2.convertScaleAbs(rgb, alpha=0.30)
    if effect == "rain_streaks":
        height, width = rgb.shape[:2]
        streaks = np.zeros((height, width), dtype=np.uint8)
        for x, y in rng.integers((0, 0), (width, height), size=(180, 2)):
            cv2.line(streaks, (int(x), int(y)), (int(x) + 4, int(y) + 18), 130, 1)
        return cv2.addWeighted(rgb, 0.82, cv2.cvtColor(streaks, cv2.COLOR_GRAY2RGB), 0.33, 6)
    raise ValueError(f"Unsupported synthetic camera effect: {effect!r}")


def _eval_one_neural_scenario(
    spec_base: Any,
    run_tag: str,
    lighting: str,
    bridge: NeuralCameraPerceptionBridgeV7,
    *,
    seed: int = 42,
    collect_diagnostics: bool = False,
    camera_effect: str | None = None,
    phase07r_evaluation: bool = False,
    diagnostic_frame_hook=None,
    diagnostic_run_hook=None,
) -> dict[str, Any]:
    spec = replace(spec_base, scenario_id=run_tag, lighting_preset=lighting)
    cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset=lighting))
    bridge.virtual_camera = cam
    bridge.camera_profile = cam.profile

    raw_vs_corr_frames: list[dict[str, Any]] = []
    loc_eval_frames: list[tuple[Any, Any, Any]] = []

    orig_process = bridge.process_frame
    render = cam.render
    gt_bundle = None
    effect_rng = np.random.default_rng(seed)

    def capture_render(**kwargs):
        nonlocal gt_bundle
        frame, gt_bundle = render(**kwargs)
        if camera_effect is not None:
            frame = replace(frame, rgb_image=_perturb_camera_rgb(frame.rgb_image, camera_effect, effect_rng))
        return frame, gt_bundle

    def wrapped_process(cam_frame, **kwargs):
        out = orig_process(cam_frame, **kwargs)
        assert gt_bundle is not None and gt_bundle.frame_id == cam_frame.frame_id
        visible_gt = tuple(g for g in gt_bundle.object_annotations
                           if g.visibility_ratio >= 0.20 and g.canonical_class != "barrier")
        if diagnostic_frame_hook is not None:
            diagnostic_frame_hook(cam_frame, out, visible_gt, kwargs["ego_observed"], cam.profile)
        if not collect_diagnostics:
            return out
        if out.raw_perception_frame is not None:
            raw_seg = out.raw_perception_frame.segmentation.class_mask if out.raw_perception_frame.segmentation else None
            corr_seg = out.perception_frame.segmentation.class_mask if out.perception_frame.segmentation else None
            raw_vs_corr_frames.append({
                "frame_id": cam_frame.frame_id,
                "raw_my_car_pct": float(np.mean(raw_seg == 4) * 100.0) if raw_seg is not None else 0.0,
                "corr_my_car_pct": float(np.mean(corr_seg == 4) * 100.0) if corr_seg is not None else 0.0,
                "visible_gt": visible_gt,
                "raw_boxes": [d.bbox.as_tuple() for d in out.raw_perception_frame.detection.detections]
                if out.raw_perception_frame.detection is not None else [],
                "corrected_boxes": [d.bbox.as_tuple() for d in out.perception_frame.detection.detections]
                if out.perception_frame.detection is not None else [],
                "robustness_report": out.robustness_report,
            })
        loc_eval_frames.append((out.perception_frame, visible_gt, kwargs["ego_observed"]))
        return out

    if collect_diagnostics or camera_effect is not None or diagnostic_frame_hook is not None:
        cam.render = capture_render
    if collect_diagnostics or diagnostic_frame_hook is not None:
        bridge.process_frame = wrapped_process
    thresholds = _load_frozen_thresholds()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    try:
        sim = ClosedLoopSimulator(
            spec,
            simulation_mode=SimulationMode.SIM_NEURAL_CAMERA,
            execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
            seed=seed,
            virtual_camera=cam,
            neural_bridge=bridge,
            phase07r_evaluation=phase07r_evaluation,
        )
        run = sim.run_until_complete(frozen_thresholds=thresholds)
    finally:
        if collect_diagnostics or camera_effect is not None or diagnostic_frame_hook is not None:
            cam.render = render
        if collect_diagnostics or diagnostic_frame_hook is not None:
            bridge.process_frame = orig_process
    wall_sec = perf_counter() - t0
    ev = run.evaluation
    if diagnostic_run_hook is not None:
        diagnostic_run_hook(sim, run)
    extension = {}
    if phase07r_evaluation:
        from simulation.evaluator.phase07r import route_metrics, summarize_occupancy

        occupancy = summarize_occupancy(run.ticks)
        extension = {"executed_occupancy": occupancy, "route_metrics": route_metrics(ev, spec, thresholds, occupancy)}
    sensor_errors = [e["message"] for e in sim.get_ui_state_payload()["recent_events"] if e["event_type"] == "sensor_error"]
    if sensor_errors:
        raise RuntimeError(f"{run_tag}: {sensor_errors[0]}")
    frame_records = [tick.neural_metrics for tick in run.ticks if tick.neural_metrics is not None]

    tp = sum(r["det_tp"] for r in frame_records)
    fp = sum(r["det_fp"] for r in frame_records)
    fn = sum(r["det_fn"] for r in frame_records)
    empty_fp = sum(r["det_fp"] for r in frame_records if r["visible_gt_objects"] == 0)
    empty_frames = sum(1 for r in frame_records if r["visible_gt_objects"] == 0)
    mean_seg_miou = float(np.mean([r["seg_miou"] for r in frame_records])) if frame_records else 0.0
    road_avail_ratio = float(np.mean([1.0 if r["neural_road_available"] else 0.0 for r in frame_records])) if frame_records else 0.0
    route_completed = ev.collision_count == 0 and ev.route_completion_ratio >= 0.85 and ev.progress_m > 0.5

    return {
        **extension,
        "scenario_tag": run_tag,
        "base_scenario_id": spec_base.scenario_id,
        "lighting": lighting,
        "camera_effect": camera_effect,
        "seed": seed,
        "frames_evaluated": len(frame_records),
        "wall_sec": round(wall_sec, 3),
        "e2e_fps": round(len(frame_records) / max(wall_sec, 1e-6), 3),
        "rtf": round(ev.sim_duration_sec / max(wall_sec, 1e-6), 4),
        "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 2) if torch.cuda.is_available() else None,
        "evaluator_passed": ev.threshold_check.passed,
        "evaluator_failures": list(ev.threshold_check.failure_reasons),
        "evaluator_outcome": ev.outcome.value,
        "physical_standstill_reached": ev.physical_standstill_reached,
        "invalid_space_violations": ev.unknown_space_violation_count,
        "route_completed": route_completed,
        "collision_count": int(ev.collision_count),
        "total_progress_m": round(ev.progress_m, 3),
        "min_expected_progress_m": float(spec.min_expected_progress_m),
        "progress_ratio": round(ev.route_completion_ratio, 4),
        "min_clearance_m": round(ev.min_clearance_m, 3) if math.isfinite(ev.min_clearance_m) else None,
        "cte_rmse_m": round(ev.cross_track_rmse_m, 4),
        "speed_rmse_mps": round(float(ev.speed_rmse_mps), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "empty_gt_frames": empty_frames,
        "empty_gt_fp_detections": empty_fp,
        "micro_precision": round(tp / (tp + fp), 4) if (tp + fp) > 0 else None,
        "micro_recall": round(tp / (tp + fn), 4) if (tp + fn) > 0 else None,
        "mean_seg_miou": round(mean_seg_miou, 4),
        "neural_road_available_ratio": round(road_avail_ratio, 4),
        "_raw_vs_corr": raw_vs_corr_frames,
        "_loc_eval": loc_eval_frames,
    }


def _run_workstream_d_adversarial_stress() -> dict[str, Any]:
    """Deterministic adversarial stress battery for TemporalRoadMemoryMap (Workstream D Section 9)."""
    cfg = TemporalRoadMemoryConfig(ego_motion_provenance=MemoryEgoMotionProvenance.IDEAL_POSE_ASSISTED)
    mem = TemporalRoadMemoryMap(cfg)
    road_poly = [(4.5, -2.5), (20.0, -2.5), (20.0, 2.5), (4.5, 2.5)]

    def _forward_motion(dx: float, dt: float = 0.2, dyaw: float = 0.0) -> EgoMotionDelta:
        R_curr_from_prev = rotation_from_euler_zyx(0.0, 0.0, dyaw).T
        t_curr_from_prev = -R_curr_from_prev @ np.array([dx, 0.0, 0.0], dtype=np.float64)
        return EgoMotionDelta(
            source=EgoMotionSource.VISUAL_ODOMETRY_ESTIMATED,
            is_external_dataset_pose=False,
            is_metric=True,
            valid=True,
            dt_sec=dt,
            dx_forward_m=dx,
            dy_lateral_m=0.0,
            dz_up_m=0.0,
            dyaw_rad=dyaw,
            dpitch_rad=0.0,
            droll_rad=0.0,
            speed_mps=dx / dt,
            yaw_rate_rad_s=dyaw / dt,
            T_curr_from_prev_vehicle=RigidTransform(R_curr_from_prev, t_curr_from_prev),
        )

    # Frame 0: observe road [4.5..20.0, -2.5..2.5]
    mem.update(frame_id=0, timestamp_sec=0.0, current_road_polygon_xy=road_poly, obstacles_ego_local=[], ego_motion=EgoMotionDelta(source=EgoMotionSource.UNAVAILABLE, is_external_dataset_pose=False, is_metric=False, valid=False))
    # Frame 1: move forward 3.0 m -> near-field [1.5..4.5] now holds HISTORICAL_OBSERVED_ROAD
    s1 = mem.update(frame_id=1, timestamp_sec=0.2, current_road_polygon_xy=road_poly, obstacles_ego_local=[], ego_motion=_forward_motion(3.0))
    gt_free = (mem._xy[..., 0] >= 0.0) & (mem._xy[..., 0] <= 20.0) & (np.abs(mem._xy[..., 1]) <= 2.5)
    gt_occ_empty = np.zeros(cfg.shape, dtype=bool)
    nominal_metrics = evaluate_memory_against_gt_masks(s1, gt_free, gt_occ_empty)

    # Stress 1: Contradictory current visible observation inside [4.5..10.0, -2.5..2.5]
    non_road = (mem._xy[..., 0] >= 4.5) & (mem._xy[..., 0] <= 10.0) & (np.abs(mem._xy[..., 1]) <= 2.5)
    s_contra = mem.update(
        frame_id=2, timestamp_sec=0.4, current_road_polygon_xy=[],
        current_visible_fov_mask_bev=non_road, current_non_road_mask_bev=non_road,
        obstacles_ego_local=[], ego_motion=_forward_motion(2.0),
    )
    contra_gt_free = gt_free & (~non_road)
    contra_metrics = evaluate_memory_against_gt_masks(s_contra, contra_gt_free, non_road)

    # Stress 2: Moving obstacle enters previously observed road at x=6.0, y=0.0 + casts occlusion shadow
    mem.reset("stress_obstacle")
    mem.update(frame_id=0, timestamp_sec=0.0, current_road_polygon_xy=road_poly, obstacles_ego_local=[], ego_motion=EgoMotionDelta(source=EgoMotionSource.UNAVAILABLE, is_external_dataset_pose=False, is_metric=False, valid=False))
    obs = SimObstacleObservation(
        object_id="moving_1", canonical_class="car", x_m=6.0, y_m=0.0, length_m=4.5, width_m=1.9, yaw_rad=0.0,
        velocity_provenance=VelocityProvenance.UNKNOWN, observation_status="observed",
        sigma_x_m=0.3, sigma_y_m=0.2, bound_x_m=0.6, bound_y_m=0.4, is_metric=True, is_unresolved_image_plane=False,
    )
    s_occ = mem.update(frame_id=1, timestamp_sec=0.2, current_road_polygon_xy=[], obstacles_ego_local=[obs], ego_motion=_forward_motion(3.0))
    gt_obs_mask = (np.abs(mem._xy[..., 0] - 6.0) <= 2.25) & (np.abs(mem._xy[..., 1]) <= 0.95)
    occ_metrics = evaluate_memory_against_gt_masks(s_occ, gt_free & (~gt_obs_mask), gt_obs_mask)

    # Stress 3: Stale pose (pose_age_sec=0.40 > 0.25)
    s_stale = mem.update(frame_id=2, timestamp_sec=0.4, current_road_polygon_xy=[], obstacles_ego_local=[], ego_motion=_forward_motion(2.0), pose_age_sec=0.40)

    # Stress 4: Abrupt teleport jump (dx=12.0 m > 4.0 m)
    mem.reset("stress_jump")
    mem.update(frame_id=0, timestamp_sec=0.0, current_road_polygon_xy=road_poly, obstacles_ego_local=[], ego_motion=EgoMotionDelta(source=EgoMotionSource.UNAVAILABLE, is_external_dataset_pose=False, is_metric=False, valid=False))
    s_jump = mem.update(frame_id=1, timestamp_sec=0.2, current_road_polygon_xy=[], obstacles_ego_local=[], ego_motion=_forward_motion(12.0))

    return {
        "nominal_near_field_bridge": {
            "historical_cells": int((s1.state_grid == TemporalRoadCellState.HISTORICAL_OBSERVED_ROAD).sum()),
            "metrics": nominal_metrics,
        },
        "contradictory_observation": {
            "contradiction_invalidations": s_contra.contradiction_invalidations,
            "false_free_on_contradicted": contra_metrics["false_free_on_occupied_cells"],
            "metrics": contra_metrics,
        },
        "moving_actor_and_occlusion": {
            "occupied_cells": int((s_occ.state_grid == TemporalRoadCellState.OCCUPIED).sum()),
            "occluded_cells": int((s_occ.state_grid == TemporalRoadCellState.OCCLUDED).sum()),
            "occlusion_invalidations": s_occ.occlusion_invalidations,
            "false_free_on_occupied_cells": occ_metrics["false_free_on_occupied_cells"],
            "metrics": occ_metrics,
        },
        "stale_pose_invalidation": {
            "historical_cells_remaining": int((s_stale.state_grid == TemporalRoadCellState.HISTORICAL_OBSERVED_ROAD).sum()),
            "warnings": list(s_stale.warnings),
        },
        "abrupt_teleport_discontinuity": {
            "discontinuity_detected": bool(s_jump.discontinuity),
            "historical_cells_remaining": int((s_jump.state_grid == TemporalRoadCellState.HISTORICAL_OBSERVED_ROAD).sum()),
            "warnings": list(s_jump.warnings),
        },
    }


def _evaluate_workstream_e_passive_real(seg_backend, det_backend) -> dict[str, Any]:
    """Verify Robustness V7 on passive real-world datasets (comma10k val + KITTI 0014) for zero regression."""
    from src.geometry import load_camera_registry

    reg = load_camera_registry(REPO_ROOT / "configs/phase03_cameras.yaml")
    comma_prof = reg.get("comma2k19_eon_nominal")
    kitti_prof = reg.get("kitti_tracking_0014")
    cfg = PerceptionRobustnessConfig()

    # 1. comma10k val (20 frames): verify has_visible_ego_hood=True leaves my_car 100% untouched!
    split_entries = sorted(json.loads((REPO_ROOT / "data/processed/splits/val.json").read_text(encoding="utf-8")), key=lambda e: e["filename"])
    idxs = np.linspace(0, len(split_entries) - 1, 20, dtype=int)
    max_diff_px = 0
    for idx in idxs:
        entry = split_entries[int(idx)]
        rgb = load_rgb_image(REPO_ROOT / "data/raw/comma10k" / entry["image_relpath"])
        res, top2 = seg_backend.predict_frame_with_logits(rgb, int(idx), float(idx) * 0.1)
        if res.class_mask is not None:
            fixed, _ = recover_hallucinated_my_car_segmentation(res.class_mask, top2, comma_prof, cfg)
            max_diff_px = max(max_diff_px, int(np.count_nonzero(fixed != res.class_mask)))

    # 2. KITTI 0014 (60 frames): compare raw RT-DETRv2 vs Robustness V7 detection precision/recall
    seq_dir = REPO_ROOT / "data/raw/phase02/kitti_tracking/seq_0014_frames/0014"
    ann_doc = json.loads((REPO_ROOT / "data/raw/phase02/kitti_tracking/dev_0014_annotations.json").read_text(encoding="utf-8"))
    by_frame: dict[int, list[tuple[float, float, float, float]]] = {}
    for row in ann_doc.get("rows", []):
        if not row.get("ignore"):
            x, y, w, h = float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])
            if w > 1.0 and h > 1.0:
                by_frame.setdefault(int(row["frame"]), []).append((x, y, x + w, y + h))

    filt = RobustDetectionFilterV7(cfg)
    filt.reset("kitti_0014_passive")
    raw_tp = raw_fp = raw_fn = 0
    cor_tp = cor_fp = cor_fn = 0
    for i in range(60):
        bgr = cv2.imread(str(seq_dir / f"{i:06d}.png"), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt_boxes = by_frame.get(i, [])
        rgb_proc, _ = preprocess_rgb_for_robust_detection(rgb, cfg)
        raw_dets = list(det_backend.detect(rgb, i, i * 0.1).detections)
        tuned_dets = det_backend.detect(rgb_proc, i, i * 0.1).detections
        out = filt.filter_detections(tuned_dets, kitti_prof, rgb.shape[:2], frame_id=i, timestamp=i * 0.1)
        for dets, is_cor in ((raw_dets, False), (list(out.kept_detections), True)):
            used: set[int] = set()
            tp_i = 0
            for d in dets:
                best_iou, best_j = 0.0, -1
                for j, g in enumerate(gt_boxes):
                    if j in used:
                        continue
                    iou = _box_iou(d.bbox.as_tuple(), g)
                    if iou >= 0.30 and iou > best_iou:
                        best_iou, best_j = iou, j
                if best_j >= 0:
                    used.add(best_j)
                    tp_i += 1
            if is_cor:
                cor_tp += tp_i
                cor_fp += len(dets) - tp_i
                cor_fn += len(gt_boxes) - tp_i
            else:
                raw_tp += tp_i
                raw_fp += len(dets) - tp_i
                raw_fn += len(gt_boxes) - tp_i

    return {
        "comma10k_val_real_hood_check": {
            "frames_checked": 20,
            "camera_has_visible_ego_hood": bool(comma_prof.has_visible_ego_hood),
            "max_modified_pixels": max_diff_px,
            "real_hood_preserved_untouched": max_diff_px == 0,
        },
        "kitti_0014_real_passive_detection": {
            "frames_checked": 60,
            "raw_precision": round(raw_tp / max(1, raw_tp + raw_fp), 4),
            "raw_recall": round(raw_tp / max(1, raw_tp + raw_fn), 4),
            "robust_v7_precision": round(cor_tp / max(1, cor_tp + cor_fp), 4),
            "robust_v7_recall": round(cor_tp / max(1, cor_tp + cor_fn), 4),
            "raw_counts": {"tp": raw_tp, "fp": raw_fp, "fn": raw_fn},
            "robust_v7_counts": {"tp": cor_tp, "fp": cor_fp, "fn": cor_fn},
        },
    }


def _evaluate_workstream_f_methods(loc_frames: list[tuple[Any, Any, Any]], cam_profile: Any) -> dict[str, Any]:
    """Compare all 4 LocalizationV7 methods (+ temporal smoothing) on matched neural frames."""
    methods = [
        ("baseline_robust_lower", LocalizationV7Method.BASELINE_ROBUST_LOWER, False),
        ("exact_bottom_contact", LocalizationV7Method.EXACT_BOTTOM_CONTACT, False),
        ("rear_face_center_compensated", LocalizationV7Method.REAR_FACE_CENTER_COMPENSATED, False),
        ("rear_face_center_compensated_temporal", LocalizationV7Method.REAR_FACE_CENTER_COMPENSATED, True),
        ("seg_contact_center_compensated", LocalizationV7Method.SEG_CONTACT_CENTER_COMPENSATED, False),
    ]
    out: dict[str, Any] = {}
    for label, method, use_temp in methods:
        cfg = LocalizationV7Config(method=method, enable_temporal_smoothing=use_temp)
        loc = SpatialLocalizerV7(cfg)
        smoother = TemporalObjectLocalizerV7(cfg)
        rng = np.random.default_rng(707)
        previous_stream, previous_ego, previous_time = None, None, None
        all_preds = []
        all_gts = []
        pitch_sens: list[float] = []
        any_metric_depth = False
        for pf, visible_gt, ego in loc_frames:
            dets = list(pf.tracking.active_tracks) if (pf.tracking and pf.tracking.active_tracks) else (list(pf.detection.detections) if pf.detection else [])
            seg_m = pf.segmentation.class_mask if pf.segmentation else None
            packet = pf.frame_packet
            preds = [loc.localize_object(d, cam_profile, packet.original_image_shape[:2], seg_mask=seg_m,
                                         frame_id=packet.frame_id, timestamp=packet.source_timestamp) for d in dets]
            if use_temp:
                motion = None
                if packet.stream_id == previous_stream:
                    motion, _, _ = _ego_motion_from_states(previous_ego, ego, packet.source_timestamp - previous_time,
                                                           noisy=True, rng=rng)
                preds = smoother.update(preds, stream_id=packet.stream_id, timestamp=packet.source_timestamp, ego_motion=motion)
                previous_stream, previous_ego, previous_time = packet.stream_id, ego, packet.source_timestamp
            for p in preds:
                if p.pitch_sensitivity_m_per_deg is not None and math.isfinite(p.pitch_sensitivity_m_per_deg):
                    pitch_sens.append(float(p.pitch_sensitivity_m_per_deg))
                if p.depth_is_metric:
                    any_metric_depth = True
            # Evaluate per-frame match and pool
            all_preds.append(preds)
            all_gts.append(visible_gt)

        # Aggregate via evaluate_localization_errors across all frames by offsetting frame_ids/pooling
        flat_evals = [evaluate_localization_errors(p_list, g_list, iou_threshold=0.30) for p_list, g_list in zip(all_preds, all_gts, strict=True)]
        total_matched = sum(e["total_matched_gt"] for e in flat_evals)
        total_resolved = sum(e["resolved_count"] for e in flat_evals)
        total_unresolved = sum(e["unresolved_count"] for e in flat_evals)
        total_visible = sum(map(len, all_gts))
        # Recompute exact pooled error stats directly from matched pairs
        eucl_errs: list[float] = []
        abs_dx: list[float] = []
        sig_dx: list[float] = []
        abs_dy: list[float] = []
        sig_dy: list[float] = []
        within_1s = 0
        within_95 = 0
        bins: dict[str, list[float]] = {"0_15m": [], "15_30m": [], "30_50m": [], "gt_50m": []}
        for p_list, g_list in zip(all_preds, all_gts, strict=True):
            pairs = sorted((-_box_iou(p.bbox_xyxy, g.bbox_xyxy), j, i)
                           for j, g in enumerate(g_list) for i, p in enumerate(p_list)
                           if p.canonical_class == g.canonical_class)
            used_gt, used_pred = set(), set()
            for neg_iou, j, i in pairs:
                if neg_iou <= -0.30 and j not in used_gt and i not in used_pred:
                    used_gt.add(j)
                    used_pred.add(i)
                    p, g = p_list[i], g_list[j]
                    if not p.is_unresolved and p.position_x_forward_m is not None and p.position_y_lateral_m is not None:
                        dx = p.position_x_forward_m - g.ground_x_ego_m
                        dy = p.position_y_lateral_m - g.ground_y_ego_m
                        err = math.hypot(dx, dy)
                        eucl_errs.append(err)
                        abs_dx.append(abs(dx))
                        sig_dx.append(dx)
                        abs_dy.append(abs(dy))
                        sig_dy.append(dy)
                        if p.sigma_x_m and p.sigma_y_m:
                            if abs(dx) <= p.sigma_x_m and abs(dy) <= p.sigma_y_m:
                                within_1s += 1
                            if abs(dx) <= 1.96 * p.sigma_x_m and abs(dy) <= 1.96 * p.sigma_y_m:
                                within_95 += 1
                        r_gt = math.hypot(g.ground_x_ego_m, g.ground_y_ego_m)
                        if r_gt < 15.0:
                            bins["0_15m"].append(err)
                        elif r_gt < 30.0:
                            bins["15_30m"].append(err)
                        elif r_gt < 50.0:
                            bins["30_50m"].append(err)
                        else:
                            bins["gt_50m"].append(err)

        assert total_resolved == len(eucl_errs), "Pooled XY samples must match the class-aware resolved count"
        out[label] = {
            "total_visible_gt": total_visible,
            "total_matched_gt": total_matched,
            "resolved_count": total_resolved,
            "unresolved_count": total_unresolved,
            "coverage_ratio": round(total_resolved / max(1, total_visible), 4),
            "temporal_pose_provenance": "noisy_odometry" if use_temp else None,
            "mean_euclidean_error_m": round(float(np.mean(eucl_errs)), 4) if eucl_errs else None,
            "median_euclidean_error_m": round(float(np.median(eucl_errs)), 4) if eucl_errs else None,
            "p90_euclidean_error_m": round(float(np.percentile(eucl_errs, 90)), 4) if eucl_errs else None,
            "mean_abs_longitudinal_error_m": round(float(np.mean(abs_dx)), 4) if abs_dx else None,
            "signed_longitudinal_bias_m": round(float(np.mean(sig_dx)), 4) if sig_dx else None,
            "mean_abs_lateral_error_m": round(float(np.mean(abs_dy)), 4) if abs_dy else None,
            "signed_lateral_bias_m": round(float(np.mean(sig_dy)), 4) if sig_dy else None,
            "calibration_within_1sigma_rate": round(within_1s / max(1, len(eucl_errs)), 4),
            "calibration_within_95pct_rate": round(within_95 / max(1, len(eucl_errs)), 4),
            "mean_pitch_sensitivity_m_per_deg": round(float(np.mean(pitch_sens)), 4) if pitch_sens else None,
            "distance_binned_mean_error_m": {k: (round(float(np.mean(v)), 4) if v else None) for k, v in bins.items()},
            "distance_binned_counts": {k: len(v) for k, v in bins.items()},
            "depth_is_metric": any_metric_depth,
        }
    return out


def _adverse_spec(entry: dict[str, Any], spec_map: dict[str, Any]):
    base = spec_map[entry["base_phase05_scenario_id"]]
    expected = {
        "nominal_completion": "completed_collision_free",
        "intentional_bypass": "completed_collision_free",
        "stop_and_hold": "physical_standstill",
        "fault_mitigation": "safe_fault_handled",
        "unavoidable_sanity": "collision_expected_unavoidable",
    }[entry["expected_outcome_class"]]
    faults = tuple(Phase05FaultInjection(f["fault_type"], f["start_sec"], f["end_sec"], f["params"])
                   for f in entry["faults"])
    return replace(base, scenario_id=entry["scenario_id"], lighting_preset=entry["lighting_preset"],
                   duration_sec=entry["duration_sec"], expected_outcome=expected, faults=base.faults + faults)


def run_weather_probes(*, phase07r_evaluation: bool = False) -> dict[str, Any]:
    """Evaluate explicitly synthetic RGB-only weather probes on a fixed dev route."""
    spec = replace(_load_spec_map()["p5_nom_06_moving_lead_follow"], duration_sec=4.0)
    seg, det, depth = parity_selected_backends()
    bridge = NeuralCameraPerceptionBridgeV7(PerspectiveVirtualCamera(VirtualCameraConfig()), NeuralProfileV7Config(
        profile_id="weather_v7_robust_loc", seg_backend=seg, det_backend=det, depth_backend=depth,
        enable_robustness_v7=True, enable_localization_v7=True,
    ))
    rows = []
    try:
        for label, effect in (("reference", None), ("night_exposure", "night_exposure"), ("rain_streaks", "rain_streaks")):
            row = _eval_one_neural_scenario(spec, f"{spec.scenario_id}__{label}", "daylight", bridge, camera_effect=effect,
                                           phase07r_evaluation=phase07r_evaluation)
            row.pop("_raw_vs_corr")
            row.pop("_loc_eval")
            rows.append(row)
    finally:
        bridge.close()
    return {"schema_version": "7.0.0-weather-probes", "provenance": PROVENANCE,
            "generated_utc": datetime.now(UTC).isoformat(), "runs": rows}


def _run_workstream_i_comprehensive(
    spec_map: dict[str, Any],
    seg_b: InferenceBackendKind,
    det_b: InferenceBackendKind,
    dep_b: InferenceBackendKind,
    *,
    phase07r_evaluation: bool = False,
) -> dict[str, Any]:
    """Run all 47 frozen Phase 05 scenarios (Oracle & Synthetic) + 14 Phase 07 adverse dev/heldout scenarios."""
    thresholds = _load_frozen_thresholds()
    # 1. Frozen 47 Phase 05 regression check (Oracle + Synthetic)
    p5_oracle_rows = []
    p5_synth_rows = []
    for sid, spec in spec_map.items():
        for mode, dest in ((SimulationMode.SIM_ORACLE, p5_oracle_rows), (SimulationMode.SIM_PERCEPTION_SYNTHETIC, p5_synth_rows)):
            sim = ClosedLoopSimulator(
                spec,
                simulation_mode=mode,
                execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
                seed=42,
                phase07r_evaluation=phase07r_evaluation,
            )
            run = sim.run_until_complete(frozen_thresholds=thresholds)
            ev = run.evaluation
            dest.append({
                "scenario_id": sid,
                "suite": spec.suite,
                "expected_outcome": spec.expected_outcome,
                "passed": ev.threshold_check.passed,
                "failures": list(ev.threshold_check.failure_reasons),
                "outcome": ev.outcome.value,
                "collision_count": int(ev.collision_count),
                "progress_m": round(ev.progress_m, 3),
                **_phase07r_scenario_fields(phase07r_evaluation, run, spec, thresholds),
            })

    # 2. Versioned Phase 07 Adverse Suite (dev=6, heldout=8) x 3 seeds (Oracle + Synthetic) + seed=42 Neural Optimized & Temporal Memory
    adv_doc = yaml.safe_load(ADVERSE_CFG_PATH.read_text(encoding="utf-8"))
    seeds = [int(s) for s in adv_doc["seeds"]]
    adverse_oracle = []
    adverse_synth = []
    for entry in adv_doc["scenarios"]:
        spec = _adverse_spec(entry, spec_map)
        for sd in seeds:
            for mode, dest in ((SimulationMode.SIM_ORACLE, adverse_oracle), (SimulationMode.SIM_PERCEPTION_SYNTHETIC, adverse_synth)):
                sim = ClosedLoopSimulator(
                    spec, simulation_mode=mode, execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME, seed=sd,
                    phase07r_evaluation=phase07r_evaluation,
                )
                run = sim.run_until_complete(frozen_thresholds=thresholds)
                ev = run.evaluation
                dest.append({
                    "scenario_id": entry["scenario_id"],
                    "split": entry["split"],
                    "expected_outcome_class": entry["expected_outcome_class"],
                    "lighting": entry["lighting_preset"],
                    "seed": sd,
                    "passed": ev.threshold_check.passed,
                    "failures": list(ev.threshold_check.failure_reasons),
                    "outcome": ev.outcome.value,
                    "collision_count": int(ev.collision_count),
                    "progress_m": round(ev.progress_m, 3),
                    **_phase07r_scenario_fields(phase07r_evaluation, run, spec, thresholds),
                })

    # Run all 14 adverse scenarios on Neural Optimized (no memory) and Neural Temporal-Memory (ideal-pose-assisted) on seed=42
    adverse_neural_opt = []
    adverse_neural_mem = []
    cam0 = PerspectiveVirtualCamera(VirtualCameraConfig())
    for label, use_mem, dest in (
        ("neural_v7_robust_loc", False, adverse_neural_opt),
        ("neural_v7_temporal_memory_ideal_pose_assisted", True, adverse_neural_mem),
    ):
        _reset_cuda()
        bridge = NeuralCameraPerceptionBridgeV7(
            cam0,
            NeuralProfileV7Config(
                profile_id=label,
                seg_backend=seg_b,
                det_backend=det_b,
                depth_backend=dep_b,
                scheduling_profile=SchedulingProfile.EVERY_FRAME,
                enable_robustness_v7=True,
                enable_localization_v7=True,
                enable_temporal_road_memory=use_mem,
                temporal_memory_pose_mode="ideal_pose_assisted",
            ),
        )
        try:
            for entry in adv_doc["scenarios"]:
                spec = _adverse_spec(entry, spec_map)
                res = _eval_one_neural_scenario(
                    spec, spec.scenario_id, spec.lighting_preset, bridge, seed=42,
                    phase07r_evaluation=phase07r_evaluation,
                )
                res["base_scenario_id"] = entry["base_phase05_scenario_id"]
                res.pop("_raw_vs_corr", None)
                res.pop("_loc_eval", None)
                res["split"] = entry["split"]
                res["expected_outcome_class"] = entry["expected_outcome_class"]
                dest.append(res)
                print(f"  {label} {spec.scenario_id}: {res['evaluator_outcome']}, collisions={res['collision_count']}")
        finally:
            bridge.close()
            _reset_cuda()

    return {
        "schema_version": "7.0.0-workstream-i-comprehensive",
        "generated_utc": datetime.now(UTC).isoformat(),
        "evaluator_version": EVALUATOR_VERSION,
        "frozen_47_phase05_regression": {
            "oracle_total": len(p5_oracle_rows),
            "oracle_mandatory_passed": sum(1 for r in p5_oracle_rows if r["suite"] == "mandatory" and r["passed"]),
            "oracle_mandatory_total": sum(1 for r in p5_oracle_rows if r["suite"] == "mandatory"),
            "oracle_heldout_passed": sum(1 for r in p5_oracle_rows if r["suite"] == "heldout" and r["passed"]),
            "oracle_heldout_total": sum(1 for r in p5_oracle_rows if r["suite"] == "heldout"),
            "oracle_non_sanity_collisions": sum(r["collision_count"] for r in p5_oracle_rows if not r["scenario_id"].startswith("p5_sanity_")),
            "synthetic_total": len(p5_synth_rows),
            "synthetic_passed": sum(1 for r in p5_synth_rows if r["passed"]),
            "synthetic_non_sanity_collisions": sum(r["collision_count"] for r in p5_synth_rows if not r["scenario_id"].startswith("p5_sanity_")),
            "oracle_rows": p5_oracle_rows,
            "synthetic_rows": p5_synth_rows,
        },
        "phase07_adverse_suite": {
            "config_path": "configs/phase07_adverse_scenarios.yaml",
            "seeds": seeds,
            "oracle_runs": adverse_oracle,
            "synthetic_runs": adverse_synth,
            "neural_optimized_no_memory_runs": adverse_neural_opt,
            "neural_temporal_memory_ideal_pose_assisted_runs": adverse_neural_mem,
        },
    }


def _phase07r_scenario_fields(enabled, run, spec, thresholds):
    if not enabled:
        return {}
    from simulation.evaluator.phase07r import route_metrics, summarize_occupancy

    occupancy = summarize_occupancy(run.ticks)
    return {"executed_occupancy": occupancy, "route_metrics": route_metrics(run.evaluation, spec, thresholds, occupancy)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 07 Workstreams D, E, F, I Evaluation Suite")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--skip-workstream-i", action="store_true")
    mode.add_argument("--only-workstream-i", action="store_true")
    args = parser.parse_args()

    spec_map = _load_spec_map()
    seg_b, det_b, dep_b = parity_selected_backends()
    print(f"[Phase 07 Eval] Using promoted backends: seg={seg_b.value}, det={det_b.value}, depth={dep_b.value}")
    if args.only_workstream_i:
        _write_json(ASSETS_DIR / "workstream_i_comprehensive_scenarios.json",
                    _run_workstream_i_comprehensive(spec_map, seg_b, det_b, dep_b))
        _write_json(ASSETS_DIR / "workstream_i_weather_probes.json", run_weather_probes())
        return 0

    # Run all 4 controlled neural profiles across the 9 frozen neural scenarios!
    profile_specs = [
        (
            "D0_accelerated_baseline",
            NeuralProfileV7Config(
                profile_id="D0_accelerated_baseline",
                seg_backend=seg_b, det_backend=det_b, depth_backend=dep_b,
                scheduling_profile=SchedulingProfile.EVERY_FRAME,
                enable_robustness_v7=False, enable_localization_v7=False, enable_temporal_road_memory=False,
            ),
        ),
        (
            "D1_robust_loc_no_memory",
            NeuralProfileV7Config(
                profile_id="D1_robust_loc_no_memory",
                seg_backend=seg_b, det_backend=det_b, depth_backend=dep_b,
                scheduling_profile=SchedulingProfile.EVERY_FRAME,
                enable_robustness_v7=True, enable_localization_v7=True, enable_temporal_road_memory=False,
            ),
        ),
        (
            "D2_temporal_memory_ideal_pose_assisted",
            NeuralProfileV7Config(
                profile_id="D2_temporal_memory_ideal_pose_assisted",
                seg_backend=seg_b, det_backend=det_b, depth_backend=dep_b,
                scheduling_profile=SchedulingProfile.EVERY_FRAME,
                enable_robustness_v7=True, enable_localization_v7=True, enable_temporal_road_memory=True,
                temporal_memory_pose_mode="ideal_pose_assisted",
            ),
        ),
        (
            "D3_temporal_memory_noisy_odometry",
            NeuralProfileV7Config(
                profile_id="D3_temporal_memory_noisy_odometry",
                seg_backend=seg_b, det_backend=det_b, depth_backend=dep_b,
                scheduling_profile=SchedulingProfile.EVERY_FRAME,
                enable_robustness_v7=True, enable_localization_v7=True, enable_temporal_road_memory=True,
                temporal_memory_pose_mode="noisy_odometry",
            ),
        ),
    ]

    profile_results: dict[str, list[dict[str, Any]]] = {}
    profile_provenance = {}
    all_raw_vs_corr: list[dict[str, Any]] = []
    all_loc_frames: list[tuple[Any, Any, Any]] = []
    passive_real_e: dict[str, Any] = {}
    cam0 = PerspectiveVirtualCamera(VirtualCameraConfig())

    for pname, pcfg in profile_specs:
        print(f"[Workstream D/E/F] Running 9 frozen neural scenarios under {pname}...")
        _reset_cuda()
        bridge = NeuralCameraPerceptionBridgeV7(cam0, pcfg)
        profile_provenance[pname] = bridge.provenance_summary()
        rows = []
        try:
            for base_sid, lighting, duration in FROZEN_9_NEURAL_SCENARIOS:
                base = spec_map[base_sid]
                spec = replace(base, duration_sec=duration, min_expected_progress_m=min(base.min_expected_progress_m, 12.0))
                run_tag = f"{base_sid}__neural_{lighting}"
                r = _eval_one_neural_scenario(spec, run_tag, lighting, bridge,
                                              seed=42, collect_diagnostics=pname == "D2_temporal_memory_ideal_pose_assisted")
                if pname == "D2_temporal_memory_ideal_pose_assisted":
                    all_raw_vs_corr.extend(r["_raw_vs_corr"])
                    all_loc_frames.extend(r["_loc_eval"])
                r.pop("_raw_vs_corr", None)
                r.pop("_loc_eval", None)
                rows.append(r)
                print(f"  {pname:38s} | {run_tag:48s} | comp={str(r['route_completed']):5s} | coll={r['collision_count']} | prog={r['total_progress_m']:5.1f}m | TP/FP/FN={r['tp']}/{r['fp']}/{r['fn']} | FPS={r['e2e_fps']:5.2f}")
            if pname == "D1_robust_loc_no_memory":
                print("[Workstream E] Evaluating passive real-world datasets (comma10k val + KITTI 0014)...")
                passive_real_e = _evaluate_workstream_e_passive_real(
                    bridge.pipeline.backends["segmentation"], bridge.pipeline.backends["detection"]
                )
        finally:
            bridge.close()
            _reset_cuda()
        profile_results[pname] = rows

    # Summarize Workstream D
    d_summaries = {}
    for pname, rows in profile_results.items():
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        dusk_row = next(r for r in rows if r["scenario_tag"] == "p5_nom_05_stationary_lead_stop__neural_dusk")
        d_summaries[pname] = {
            "route_completed_count": sum(1 for r in rows if r["route_completed"]),
            "total_scenarios": len(rows),
            "total_collisions": sum(r["collision_count"] for r in rows),
            "mean_progress_m": round(float(np.mean([r["total_progress_m"] for r in rows])), 3),
            "pooled_micro_precision": round(tp / max(1, tp + fp), 4),
            "pooled_micro_recall": round(tp / max(1, tp + fn), 4),
            "dusk_lead_recall": dusk_row["micro_recall"],
            "empty_gt_fp_detections": sum(r["empty_gt_fp_detections"] for r in rows),
            "mean_e2e_fps": round(float(np.mean([r["e2e_fps"] for r in rows])), 3),
            "mean_rtf": round(float(np.mean([r["rtf"] for r in rows])), 4),
        }
        print(f"  SUMMARY {pname}: completed={d_summaries[pname]['route_completed_count']}/9 coll={d_summaries[pname]['total_collisions']} prec={d_summaries[pname]['pooled_micro_precision']*100:.2f}% rec={d_summaries[pname]['pooled_micro_recall']*100:.2f}% dusk_rec={(d_summaries[pname]['dusk_lead_recall'] or 0)*100:.2f}% empty_fp={d_summaries[pname]['empty_gt_fp_detections']}")

    adv_stress = _run_workstream_d_adversarial_stress()
    _write_json(ASSETS_DIR / "workstream_d_temporal_road_memory.json", {
        "schema_version": "7.0.0-workstream-d-temporal-memory",
        "provenance": PROVENANCE,
        "generated_utc": datetime.now(UTC).isoformat(),
        "evaluator_version": EVALUATOR_VERSION,
        "execution_policy": ExecutionPolicy.DETERMINISTIC_SIM_TIME.value,
        "gpu_name": torch.cuda.get_device_name(0),
        "profile_provenance": profile_provenance,
        "config_sha256": {
            name: sha256(path.read_bytes()).hexdigest()
            for name, path in (("simulation", REPO_ROOT / "configs/phase05_simulator.yaml"),
                               ("planner", REPO_ROOT / "configs/phase04_planning.yaml"))
        },
        "profile_summaries": d_summaries,
        "per_profile_scenarios": profile_results,
        "adversarial_stress_suite": adv_stress,
    })

    # A suppressed duplicate can overlap a GT box whose match is preserved.
    lost_gt_count = gained_gt_count = 0
    supp_by_reason: dict[str, dict[str, int]] = {}
    raw_mycar_vals: list[float] = []
    cor_mycar_vals: list[float] = []
    for rec in all_raw_vs_corr:
        raw_mycar_vals.append(rec["raw_my_car_pct"])
        cor_mycar_vals.append(rec["corr_my_car_pct"])
        gt_boxes = [g.bbox_xyxy for g in rec["visible_gt"]]
        matched_raw = {j for _, j, _ in _greedy_match(rec["raw_boxes"], gt_boxes)}
        matched_corrected = {j for _, j, _ in _greedy_match(rec["corrected_boxes"], gt_boxes)}
        lost_gt = matched_raw - matched_corrected
        lost_gt_count += len(lost_gt)
        gained_gt_count += len(matched_corrected - matched_raw)
        rob = rec.get("robustness_report") or {}
        det_f = rob.get("detection_filter") or {}
        for srec in det_f.get("suppressed_records", []):
            bx = srec["bbox"]
            box_t = (float(bx["x1"]), float(bx["y1"]), float(bx["x2"]), float(bx["y2"]))
            rc = str(srec["reason_code"])
            bucket = supp_by_reason.setdefault(rc, {"overlaps_lost_gt_match": 0, "other_gt_overlap": 0, "no_gt_overlap": 0})
            overlaps = {j for j, g in enumerate(gt_boxes) if _box_iou(box_t, g) >= 0.30}
            key = "overlaps_lost_gt_match" if overlaps & lost_gt else "other_gt_overlap" if overlaps else "no_gt_overlap"
            bucket[key] += 1

    _write_json(ASSETS_DIR / "workstream_e_perception_robustness.json", {
        "schema_version": "7.0.0-workstream-e-robustness",
        "generated_utc": datetime.now(UTC).isoformat(),
        "baseline_vs_experimental_9_scenarios": {
            "baseline_D0": d_summaries["D0_accelerated_baseline"],
            "experimental_D1_no_memory": d_summaries["D1_robust_loc_no_memory"],
            "experimental_D2_with_memory": d_summaries["D2_temporal_memory_ideal_pose_assisted"],
        },
        "my_car_hood_recovery_nl02": {
            "frames": len(raw_mycar_vals),
            "raw_mean_my_car_area_pct": round(float(np.mean(raw_mycar_vals)), 4) if raw_mycar_vals else 0.0,
            "corrected_mean_my_car_area_pct": round(float(np.mean(cor_mycar_vals)), 4) if cor_mycar_vals else 0.0,
        },
        "false_suppression_audit": {
            "total_suppressed": sum(sum(counts.values()) for counts in supp_by_reason.values()),
            "unique_gt_matches_lost_after_filter": lost_gt_count,
            "unique_gt_matches_gained_after_filter": gained_gt_count,
            "by_reason_code": supp_by_reason,
        },
        "passive_real_world_sanity": passive_real_e,
    })

    # Summarize Workstream F (4 localization methods!)
    print("[Workstream F] Evaluating all 4 Spatial Localization V7 methods + longitudinal/lateral + calibration...")
    loc_summary = _evaluate_workstream_f_methods(all_loc_frames, cam0.profile)
    for mname, mvals in loc_summary.items():
        print(f"  Loc {mname:38s} | mean={mvals['mean_euclidean_error_m']}m | dx={mvals['mean_abs_longitudinal_error_m']}m (bias={mvals['signed_longitudinal_bias_m']}m) | dy={mvals['mean_abs_lateral_error_m']}m | cov={mvals['coverage_ratio']*100:.1f}%")
    _write_json(ASSETS_DIR / "workstream_f_spatial_localization.json", {
        "schema_version": "7.0.0-workstream-f-localization",
        "generated_utc": datetime.now(UTC).isoformat(),
        "historical_baseline_nl07_m": 5.5847,
        "methods": loc_summary,
    })

    if not args.skip_workstream_i:
        print("[Workstream I] Running comprehensive 47 frozen Phase 05 + 14 Phase 07 adverse scenarios...")
        ws_i = _run_workstream_i_comprehensive(spec_map, seg_b, det_b, dep_b)
        _write_json(ASSETS_DIR / "workstream_i_comprehensive_scenarios.json", ws_i)
        _write_json(ASSETS_DIR / "workstream_i_weather_probes.json", run_weather_probes())
        print("[Workstream I] Saved reports/assets/phase07/workstream_i_comprehensive_scenarios.json")

    print("[Phase 07 D/E/F/I Eval] ALL COMPLETE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
