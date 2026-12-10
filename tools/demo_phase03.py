"""AURA Drive — Phase 03 Offline Visual Demonstrator Suite (Demos 1–10, Workstreams L & M).

Produces all 10 required offline demonstrations driven strictly by actual Phase 01–03
pipeline outputs (PerceptionOrchestrator -> SpatialSceneFuser -> BEVSceneFrame v3.0.0):
  1. comma2k19 daytime camera + 2D BEV (explicit NON_METRIC + verified recorded global_pose)
  2. comma2k19 dawn camera + 2D BEV (explicit NON_METRIC + unavailable pose fallback)
  3. KITTI 0002 calibrated camera + 2D BEV (METRIC_ESTIMATED + verified OXTS pose)
  4. Ego-hood detection before vs after correction (comma2k19 day: track #14 + depth recovery)
  5. Raw vs temporally stabilized lane geometry (comma2k19 day)
  6. Rider association comparison (untouched KITTI 0012: split person+bike vs composite cyclist)
  7. Spatial uncertainty visualization (KITTI 0000: ellipses, reliable limit, image-plane-only TL)
  8. Missing-calibration fallback (IMAGE_PLANE_ONLY, zero fabricated coordinates)
  9. Lightweight 2.5D spatial visualization (perspective & orthographic + JSON sequence for viewer_2p5d.html)
 10. Ground-truth vs estimated localization visualization (untouched KITTI 0002 3D GT diamonds vs estimates)

All real-road exports carry: EXPERIMENTAL OFFLINE PERCEPTION — NOT DRIVING GUIDANCE.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.segmentation_fast import DEFAULT_CHECKPOINT_PATH
from inference.visualizer_v2 import (
    PHASE02_STAMP,
    PerceptionVisualizerV2,
    _draw_label_pill,
    draw_detections,
    draw_tracks,
    render_relative_depth_colormap,
)
from src.contracts import PerceptionFrame, SpatialMode
from src.depth.depth_anything import DepthAnythingV2Adapter
from src.detection.adapters import build_detector
from src.detection.traffic_light import TrafficLightStateClassifier
from src.fusion import (
    EgoMaskConfig,
    EgoMaskEvaluator,
    EgoMotionSource,
    LaneReconstructionConfig,
    RecordedPoseEgoMotionProvider,
    RiderAssociationConfig,
    RiderAssociationStatus,
    RiderAssociator,
    SpatialFusionConfig,
    SpatialSceneFuser,
    TemporalBEVConfig,
    UnavailableEgoMotionProvider,
    compute_ego_excluded_depth_normalization,
    load_comma2k19_global_poses,
    load_kitti_oxts_poses,
)
from src.fusion.localization import ContactPointMethod
from src.geometry import (
    BEVGridSpec,
    load_camera_registry,
    project_vehicle_to_image,
    propagate_ground_projection_uncertainty,
)
from src.perception.orchestrator import (
    OrchestratorConfig,
    PerceptionMode,
    PerceptionOrchestrator,
    SchedulePolicy,
)
from src.tracking.bytetrack import ByteTrackTracker
from tools.eval_phase03_geometry import _build_localizer_cfg, _load_kitti_3d_labels
from tools.temporal_consistency import load_trusted_phase01_adapter
from visualization import BEVOverlayToggles, ScientificBEVRenderer, Spatial2p5DCamera, Spatial2p5DRenderer

ASSETS_DIR = REPO_ROOT / "reports/assets/phase03"
DEMOS_DIR = REPO_ROOT / "experiments/phase03/demos"
CAMERAS_YAML = REPO_ROOT / "configs/phase03_cameras.yaml"
SPATIAL_YAML = REPO_ROOT / "configs/phase03_spatial.yaml"


def _load_spatial_cfg() -> dict[str, Any]:
    return yaml.safe_load(SPATIAL_YAML.read_text(encoding="utf-8"))


def compute_profile_object_reliable_x_m(
    profile: Any,
    spatial_cfg: dict[str, Any] | None = None,
    *,
    detection_confidence: float = 0.85,
    staleness_sec: float = 0.0,
) -> float | None:
    """Derive centerline object localization reliability ceiling from camera calibration & spatial uncertainty config."""
    cfg = spatial_cfg if spatial_cfg is not None else _load_spatial_cfg()
    unc_cfg = _build_localizer_cfg(cfg, ContactPointMethod.ROBUST_LOWER_REGION).uncertainty_config
    max_reliable_x: float | None = None
    for x_m in np.linspace(3.0, 45.0, 421):
        uv, ok, _ = project_vehicle_to_image(np.array([[float(x_m), 0.0, 0.0]]), profile)
        if not ok[0]:
            continue
        est = propagate_ground_projection_uncertainty(
            float(uv[0, 0]),
            float(uv[0, 1]),
            profile,
            unc_cfg,
            detection_confidence=detection_confidence,
            staleness_sec=staleness_sec,
        )
        if est.reliability_status in ("reliable", "degraded"):
            max_reliable_x = round(float(x_m), 2)
    return max_reliable_x


def open_validated_video(video_path: Path) -> cv2.VideoCapture:
    """Open a video file and verify at least one valid frame decodes cleanly."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video stream: {video_path}")
    ok, frame = cap.read()
    if not ok or frame is None or frame.size == 0:
        cap.release()
        raise RuntimeError(f"Corrupted or unreadable video stream (first frame failed): {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return cap


def _save_png(rgb: np.ndarray | None, path: Path) -> None:
    if rgb is None or not isinstance(rgb, np.ndarray) or rgb.size == 0:
        raise RuntimeError(f"Cannot write empty/None PNG screenshot to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed for {path}")


def _open_writer(path: Path, fps: float, wh: tuple[int, int]) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, wh)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {path}")
    return writer


def _build_orchestrator(device: str, schedule: SchedulePolicy, fps: float, strides=(1, 2, 4)) -> PerceptionOrchestrator:
    seg = load_trusted_phase01_adapter(DEFAULT_CHECKPOINT_PATH, device=device)
    seg.compute_confidence = False
    det = build_detector(
        "rt_detr_v2_r18",
        device=device,
        amp_fp16=True,
        conf_threshold=0.30,
        traffic_light_classifier=TrafficLightStateClassifier(),
    )
    trk = ByteTrackTracker(
        high_thresh=0.45,
        low_thresh=0.30,
        min_hits=2,
        max_lost_frames=max(10, int(round(fps))),
        max_lost_seconds=1.0,
        default_fps=fps,
        include_predicted=True,
    )
    dep = DepthAnythingV2Adapter(device=device, amp_fp16=False, input_hw=(294, 392))
    cfg = OrchestratorConfig(
        mode=PerceptionMode.FULL,
        schedule_policy=schedule,
        seg_stride=strides[0],
        det_stride=strides[1],
        depth_stride=strides[2],
        max_stale_frames=12,
        max_stale_seconds=0.75,
        compute_seg_confidence=False,
    )
    return PerceptionOrchestrator(cfg, segmentation=seg, detector=det, tracker=trk, depth_estimator=dep)


def _draw_camera_overlay(
    viz_v2: PerceptionVisualizerV2,
    rgb: np.ndarray,
    pf: PerceptionFrame,
    suppressed_ids: set[int] | None = None,
    composites: list[dict[str, Any]] | None = None,
    verified_ego_mask: np.ndarray | None = None,
    neutralize_false_my_car_in_overlay: bool = False,
) -> np.ndarray:
    """Render camera overlay distinguishing raw diagnostic masks vs corrected ego-mask spatial inputs.

    When ``neutralize_false_my_car_in_overlay=True`` and ``verified_ego_mask`` is supplied, raw
    ``my_car`` pixels outside ``verified_ego_mask`` are rendered with a neutral dark-slate diagnostic
    tint (never relabeled as ``road`` or verified free space) so KITTI panels do not confuse raw
    Phase 01 hallucinations with corrected spatial-fusion inputs.
    """
    if pf.segmentation is not None and pf.segmentation.class_mask is not None:
        raw_mask = pf.segmentation.class_mask
        out = viz_v2.render_segmentation_only(rgb, raw_mask, alpha=0.35, stamp=False)
        if neutralize_false_my_car_in_overlay and verified_ego_mask is not None:
            false_my_car = (raw_mask == 4) & (~verified_ego_mask)
            if np.any(false_my_car):
                # Restore base camera pixel with subtle neutral slate tint (explicitly NOT road/free-space)
                neutral = np.rint(rgb[false_my_car].astype(np.float32) * 0.72 + np.array([42.0, 48.0, 56.0]) * 0.28).astype(np.uint8)
                out[false_my_car] = neutral
    else:
        out = rgb.copy()
    if pf.tracking is not None and pf.tracking.active_tracks:
        tracks = [t for t in pf.tracking.active_tracks if not suppressed_ids or t.track_id not in suppressed_ids]
        draw_tracks(out, tracks, pf.object_depths, draw_trails=True)
    elif pf.detection is not None and pf.detection.detections:
        draw_detections(out, pf.detection.detections, pf.object_depths)
    if composites:
        for obj in composites:
            x1, y1, x2, y2 = (int(round(v)) for v in obj["bbox_xyxy"])
            cv2.rectangle(out, (x1, y1), (x2, y2), (52, 211, 153), 3, cv2.LINE_AA)
            _draw_label_pill(
                out,
                f"COMPOSITE {obj['canonical_class'].upper()} (tracks {obj['composite_member_track_ids']})",
                x1,
                max(18, y1 - 6),
                (52, 211, 153),
                scale=0.45,
            )
    return out


def _pad_even(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if h % 2 or w % 2:
        return cv2.copyMakeBorder(img, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
    return img


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 10 Phase 03 offline research demonstrations.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DEMOS_DIR.mkdir(parents=True, exist_ok=True)
    spatial_cfg = _load_spatial_cfg()
    registry = load_camera_registry(CAMERAS_YAML)
    bg = spatial_cfg["bev_grid"]
    lc = spatial_cfg["lane_reconstruction"]
    tc = spatial_cfg["temporal_bev"]
    grid = BEVGridSpec(float(bg["x_min_m"]), float(bg["x_max_m"]), float(bg["y_min_m"]), float(bg["y_max_m"]), float(bg["resolution_m_per_cell"]))

    bev_viz = ScientificBEVRenderer(bev_size_wh=(460, 620), stamp_text=PHASE02_STAMP)
    viz_2p5d = Spatial2p5DRenderer(size_wh=(960, 540), camera=Spatial2p5DCamera(mode="perspective"), stamp_text=PHASE02_STAMP)
    viz_2p5d_ortho = Spatial2p5DRenderer(
        size_wh=(960, 540),
        camera=Spatial2p5DCamera(mode="orthographic", eye_x_m=18.0, eye_y_m=0.0, eye_z_m=30.0, look_x_m=18.0, look_y_m=0.0, look_z_m=0.0, ortho_span_m=48.0),
        stamp_text=PHASE02_STAMP,
    )
    viz_v2 = PerceptionVisualizerV2(stamp_text=PHASE02_STAMP)
    manifest: dict[str, Any] = {
        "schema_version": "3.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "resolved_spatial_config": {"bev_grid": bg, "lane_reconstruction": lc, "temporal_bev": tc},
        "demos": {},
    }

    # --- Build one scheduled orchestrator (for 20Hz comma2k19) & switch to EVERY_FRAME for 10Hz KITTI ---
    orch = _build_orchestrator(args.device, SchedulePolicy.SCHEDULED, fps=20.0, strides=(1, 2, 4))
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
    fuser_raw = SpatialSceneFuser(
        SpatialFusionConfig(
            allow_non_metric_fitting=True,
            allow_non_metric_stabilization=True,
            lane_reconstruction=LaneReconstructionConfig(
                min_component_area_px=int(lc["min_component_area_px"]),
                min_bev_points=int(lc["min_bev_points"]),
                min_x_span_m=float(lc["min_x_span_m"]),
            ),
            temporal_bev=TemporalBEVConfig(filter_mode="raw_passthrough"),
        ),
        grid_spec=grid,
    )

    # =========================================================================
    # DEMOS 1, 4, 5: comma2k19 Daytime (160 frames @ 20Hz = 8s)
    # =========================================================================
    print("Generating Demos 1 (Day BEV), 4 (Ego-Hood Before/After), and 5 (Raw vs Stabilized Lanes)...")
    c2k_pose_dir = REPO_ROOT / "data/raw/phase03/comma2k19_pose/comma2k19_day_highway"
    c2k_poses = load_comma2k19_global_poses(c2k_pose_dir)
    c2k_provider = RecordedPoseEgoMotionProvider(c2k_poses, EgoMotionSource.RECORDED_POSE_COMMA2K19)
    c2k_times = np.load(c2k_pose_dir / "frame_times", allow_pickle=False)
    c2k_t0 = float(c2k_times[0])
    prof_c2k = registry["comma2k19_eon_nominal"]

    cap = open_validated_video(REPO_ROOT / "data/raw/phase02/videos/comma2k19_day_highway/video.mp4")
    orch.reset_stream("demo01_c2k_day")
    fuser.reset_stream("demo01_c2k_day")
    fuser_raw.reset_stream("demo01_c2k_day")

    w1 = w4 = w5 = None
    p1_mp4 = DEMOS_DIR / "demo01_comma2k19_day_bev.mp4"
    p4_mp4 = DEMOS_DIR / "demo04_ego_hood_before_after.mp4"
    p5_mp4 = DEMOS_DIR / "demo05_lanes_raw_vs_stabilized.mp4"
    shot_d1 = shot_d4 = shot_d5 = None
    last_f1 = last_f4 = last_f5 = None
    c2k_sample_scene = None
    day_frames = 0

    for fid in range(160):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        day_frames += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ts = float(c2k_times[fid] - c2k_t0)
        pf = orch.process_rgb(rgb, stream_id="demo01_c2k_day", frame_id=fid, timestamp=ts)
        motion = c2k_provider.get_delta(fid - 1, fid) if fid > 0 else UnavailableEgoMotionProvider().get_delta()
        scene, payload = fuser.fuse(pf, prof_c2k, motion)
        scene_raw, payload_raw = fuser_raw.fuse(pf, prof_c2k, motion)

        supp_ids = {d["source_track_id"] for d in scene.suppressed_ego_detections if d.get("source_track_id") is not None}

        # Demo 1: Side-by-side camera (ego-hood suppressed) + 2D BEV (non-metric)
        cam_clean = _draw_camera_overlay(viz_v2, rgb, pf, suppressed_ids=supp_ids)
        f1 = _pad_even(
            bev_viz.render_side_by_side(
                cam_clean,
                scene,
                bev_road_mask=payload.bev_road_mask,
                camera_title="comma2k19 DAY | EGO-HOOD SUPPRESSED | RECORDED POSE (NON-METRIC BEV)",
                stamp=True,
            )
        )
        if w1 is None:
            w1 = _open_writer(p1_mp4, 20.0, (f1.shape[1], f1.shape[0]))
        w1.write(cv2.cvtColor(f1, cv2.COLOR_RGB2BGR))

        # Demo 4: Before (raw Phase 02 w/ ego hood car + compressed depth) vs After (suppressed + recovered depth)
        cam_before = _draw_camera_overlay(viz_v2, rgb, pf, suppressed_ids=None)
        dep_before = render_relative_depth_colormap(
            pf.depth.relative_depth_map if pf.depth else None,
            pf.depth.normalization_metadata if pf.depth else None,
            target_hw=(360, 480),
        )
        dep_after = render_relative_depth_colormap(
            pf.depth.relative_depth_map if pf.depth else None,
            payload.ego_excluded_depth_norm_meta,
            target_hw=(360, 480),
        )
        c_bef = cv2.resize(cam_before, (480, 360), interpolation=cv2.INTER_LINEAR)
        c_aft = cv2.resize(cam_clean, (480, 360), interpolation=cv2.INTER_LINEAR)
        _draw_label_pill(c_bef, f"BEFORE: Raw Tracks (Ego Hood Self-Det) #{fid}", 8, 22, (239, 68, 68))
        _draw_label_pill(c_aft, f"AFTER: Ego-Hood Suppressed ({len(scene.suppressed_ego_detections)} supp.)", 8, 22, (52, 211, 153))
        _draw_label_pill(dep_before, "BEFORE: Depth Viz Compressed by Ego Hood", 8, 22, (245, 158, 11))
        _draw_label_pill(dep_after, "AFTER: Ego Excluded from Viz Norm (Raw Map Unchanged)", 8, 22, (56, 189, 248))
        f4 = _pad_even(viz_v2._apply_stamp(np.vstack((np.hstack((c_bef, c_aft)), np.hstack((dep_before, dep_after))))))
        if w4 is None:
            w4 = _open_writer(p4_mp4, 20.0, (f4.shape[1], f4.shape[0]))
        w4.write(cv2.cvtColor(f4, cv2.COLOR_RGB2BGR))

        # Demo 5: Raw BEV lanes vs Temporally Stabilized BEV lanes
        b_raw = bev_viz.render_bev(scene_raw, bev_road_mask=payload_raw.bev_road_mask, stamp=False)
        b_stb = bev_viz.render_bev(scene, bev_road_mask=payload.bev_road_mask, stamp=False)
        _draw_label_pill(b_raw, "RAW PER-FRAME BEV LANES (UNSTABILIZED)", 8, 578, (248, 113, 113), scale=0.40)
        _draw_label_pill(b_stb, "CAUSAL EGO-MOTION STABILIZED BEV LANES", 8, 578, (52, 211, 153), scale=0.40)
        f5 = _pad_even(viz_v2._apply_stamp(np.hstack((b_raw, b_stb))))
        if w5 is None:
            w5 = _open_writer(p5_mp4, 20.0, (f5.shape[1], f5.shape[0]))
        w5.write(cv2.cvtColor(f5, cv2.COLOR_RGB2BGR))

        last_f1, last_f4, last_f5 = f1, f4, f5
        if len(scene.suppressed_ego_detections) > 0 and (shot_d4 is None or fid in (40, 80, 100)):
            shot_d4 = f4
        if fid == 80 or c2k_sample_scene is None:
            if fid == 80 or shot_d1 is None:
                shot_d1 = f1
                shot_d5 = f5
                c2k_sample_scene = scene.to_dict()

    cap.release()
    for w in (w1, w4, w5):
        if w is not None:
            w.release()
    _save_png(shot_d1 if shot_d1 is not None else last_f1, ASSETS_DIR / "demo01_comma2k19_day_bev.png")
    _save_png(shot_d4 if shot_d4 is not None else last_f4, ASSETS_DIR / "demo04_ego_hood_before_after.png")
    _save_png(shot_d5 if shot_d5 is not None else last_f5, ASSETS_DIR / "demo05_lanes_raw_vs_stabilized.png")
    (ASSETS_DIR / "sample_bev_scene_frame_comma2k19_non_metric.json").write_text(
        json.dumps(c2k_sample_scene, indent=2, allow_nan=False), encoding="utf-8"
    )
    manifest["demos"]["demo01_comma2k19_day"] = {"video": str(p1_mp4.relative_to(REPO_ROOT).as_posix()), "screenshot": "reports/assets/phase03/demo01_comma2k19_day_bev.png", "frames": day_frames}
    manifest["demos"]["demo04_ego_hood_before_after"] = {"video": str(p4_mp4.relative_to(REPO_ROOT).as_posix()), "screenshot": "reports/assets/phase03/demo04_ego_hood_before_after.png", "frames": day_frames}
    manifest["demos"]["demo05_lanes_raw_vs_stabilized"] = {"video": str(p5_mp4.relative_to(REPO_ROOT).as_posix()), "screenshot": "reports/assets/phase03/demo05_lanes_raw_vs_stabilized.png", "frames": day_frames}

    # =========================================================================
    # DEMO 2: comma2k19 Dawn (120 frames @ 20Hz = 6s, UNAVAILABLE pose fallback)
    # =========================================================================
    print("Generating Demo 2 (comma2k19 Dawn BEV)...")
    cap = open_validated_video(REPO_ROOT / "data/raw/phase02/videos/comma2k19_dawn_highway/video.mp4")
    orch.reset_stream("demo02_c2k_dawn")
    fuser.reset_stream("demo02_c2k_dawn")
    w2 = None
    p2_mp4 = DEMOS_DIR / "demo02_comma2k19_dawn_bev.mp4"
    shot_d2 = last_f2 = None
    dawn_frames = 0
    for fid in range(120):
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        dawn_frames += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pf = orch.process_rgb(rgb, stream_id="demo02_c2k_dawn", frame_id=fid, timestamp=fid / 20.0)
        scene, payload = fuser.fuse(pf, prof_c2k, UnavailableEgoMotionProvider().get_delta())
        supp_ids = {d["source_track_id"] for d in scene.suppressed_ego_detections if d.get("source_track_id") is not None}
        cam_clean = _draw_camera_overlay(viz_v2, rgb, pf, suppressed_ids=supp_ids)
        f2 = _pad_even(
            bev_viz.render_side_by_side(
                cam_clean,
                scene,
                bev_road_mask=payload.bev_road_mask,
                camera_title="comma2k19 DAWN | LOW SUN | NON-METRIC + POSE UNAVAILABLE FALLBACK",
                stamp=True,
            )
        )
        if w2 is None:
            w2 = _open_writer(p2_mp4, 20.0, (f2.shape[1], f2.shape[0]))
        w2.write(cv2.cvtColor(f2, cv2.COLOR_RGB2BGR))
        last_f2 = f2
        if fid == 60 or shot_d2 is None:
            shot_d2 = f2
    cap.release()
    if w2 is not None:
        w2.release()
    _save_png(shot_d2 if shot_d2 is not None else last_f2, ASSETS_DIR / "demo02_comma2k19_dawn_bev.png")
    manifest["demos"]["demo02_comma2k19_dawn"] = {"video": str(p2_mp4.relative_to(REPO_ROOT).as_posix()), "screenshot": "reports/assets/phase03/demo02_comma2k19_dawn_bev.png", "frames": dawn_frames}

    # Switch orchestrator to deterministic EVERY_FRAME for KITTI 10Hz sequences
    orch.close()
    del orch
    gc.collect()
    orch = _build_orchestrator(args.device, SchedulePolicy.EVERY_FRAME, fps=10.0, strides=(1, 1, 1))

    # =========================================================================
    # DEMOS 3, 9, 10: Untouched KITTI 0002 (120 frames @ 10Hz = 12s)
    # =========================================================================
    print("Generating Demos 3 (KITTI Calibrated BEV), 9 (2.5D Perspective & Ortho), and 10 (GT vs Estimated)...")
    prof_0002 = registry["kitti_tracking_0002"]
    poses_0002 = load_kitti_oxts_poses(REPO_ROOT / "data/raw/phase03/kitti_official/oxts/training/oxts/0002.txt", fps=10.0)
    prov_0002 = RecordedPoseEgoMotionProvider(poses_0002, EgoMotionSource.RECORDED_POSE_KITTI_OXTS)
    gt_0002 = _load_kitti_3d_labels(REPO_ROOT / "data/raw/phase03/kitti_official/label_2/training/label_02/0002.txt", prof_0002)
    frames_0002 = sorted((REPO_ROOT / "data/raw/phase03/kitti_disjoint_eval/seq_0002_frames/0002").glob("*.png"))[:160]

    orch.reset_stream("demo03_kitti0002")
    fuser.reset_stream("demo03_kitti0002")
    w3 = w9 = w10 = None
    p3_mp4 = DEMOS_DIR / "demo03_kitti_calibrated_bev.mp4"
    p9_mp4 = DEMOS_DIR / "demo09_spatial_2p5d_kitti0002.mp4"
    p10_mp4 = DEMOS_DIR / "demo10_gt_vs_estimated_kitti0002.mp4"
    shot_d3 = shot_d9 = shot_d9_ortho = shot_d10 = None
    best_0002_score = -1
    best_0002_scene: dict[str, Any] | None = None
    best_0002_fid = 0
    all_scenes_0002: list[dict[str, Any]] = []

    # Derive centerline object reliability cutoff directly from calibrated camera profile + spatial uncertainty config
    kitti_0002_obj_reliable_x_m = compute_profile_object_reliable_x_m(prof_0002, spatial_cfg, detection_confidence=0.85)

    for fpath in frames_0002:
        fid = int(fpath.stem)
        rgb = cv2.cvtColor(cv2.imread(str(fpath), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        pf = orch.process_rgb(rgb, stream_id="demo03_kitti0002", frame_id=fid, timestamp=fid / 10.0)
        motion = prov_0002.get_delta(fid - 1, fid) if fid > 0 else UnavailableEgoMotionProvider().get_delta()
        scene, payload = fuser.fuse(pf, prof_0002, motion)
        scene_dict = scene.to_dict()
        all_scenes_0002.append(scene_dict)

        gt_objs = [{"x_forward_m": g["gt_x_fwd_m"], "y_lateral_m": g["gt_y_left_m"], "class": g["canonical_class"]} for g in gt_0002.get(fid, [])]
        near_gt = sum(1 for g in gt_objs if 0.0 < g["x_forward_m"] <= 35.0 and abs(g["y_lateral_m"]) <= 12.0)
        cam_ov = _draw_camera_overlay(
            viz_v2, rgb, pf, verified_ego_mask=payload.verified_ego_mask, neutralize_false_my_car_in_overlay=True
        )

        # Demo 3: Calibrated BEV (predictions only)
        # Wire measured calibration-derived object uncertainty cutoff directly from camera profile + uncertainty config
        f3 = _pad_even(
            bev_viz.render_side_by_side(
                cam_ov,
                scene,
                bev_road_mask=payload.bev_road_mask,
                object_reliable_x_m=kitti_0002_obj_reliable_x_m,
                camera_title="KITTI 0002 (UNTOUCHED) | CORRECTED EGO MASK (my_car NEUTRALIZED != FREE SPACE) | METRIC BEV",
                stamp=True,
            )
        )
        if w3 is None:
            w3 = _open_writer(p3_mp4, 10.0, (f3.shape[1], f3.shape[0]))
        w3.write(cv2.cvtColor(f3, cv2.COLOR_RGB2BGR))

        # Demo 9: Lightweight 2.5D Perspective Visualization driven by actual BEVSceneFrame
        f9 = _pad_even(viz_2p5d.render(scene, ground_truth_objects=None, stamp=True))
        if w9 is None:
            w9 = _open_writer(p9_mp4, 10.0, (f9.shape[1], f9.shape[0]))
        w9.write(cv2.cvtColor(f9, cv2.COLOR_RGB2BGR))

        # Demo 10: Ground Truth (green hollow diamonds) vs Estimated Spatial Positions
        f10 = _pad_even(
            bev_viz.render_side_by_side(
                cam_ov,
                scene,
                bev_road_mask=payload.bev_road_mask,
                ground_truth_objects=gt_objs,
                object_reliable_x_m=kitti_0002_obj_reliable_x_m,
                camera_title="KITTI 0002 | GREEN DIAMONDS = INDEPENDENT 3D GT vs CYAN = MONOCULAR EST.",
                stamp=True,
            )
        )
        if w10 is None:
            w10 = _open_writer(p10_mp4, 10.0, (f10.shape[1], f10.shape[0]))
        w10.write(cv2.cvtColor(f10, cv2.COLOR_RGB2BGR))

        # Score frames to select a representative rich screenshot with multiple spatial objects, lanes, and near GT
        score_0002 = 4 * len(scene.spatial_objects) + 2 * min(near_gt, 4) + min(len(scene.lane_boundaries), 3)
        if score_0002 > best_0002_score and fid >= 5:
            best_0002_score = score_0002
            best_0002_fid = fid
            best_0002_scene = scene_dict
            shot_d3 = f3
            shot_d9 = f9
            shot_d9_ortho = _pad_even(viz_2p5d_ortho.render(scene, stamp=True))
            shot_d10 = f10

    for w in (w3, w9, w10):
        if w is not None:
            w.release()
    _save_png(shot_d3, ASSETS_DIR / "demo03_kitti_calibrated_bev.png")
    _save_png(shot_d9, ASSETS_DIR / "demo09_spatial_2p5d_kitti0002.png")
    _save_png(shot_d9_ortho, ASSETS_DIR / "demo09_spatial_2p5d_ortho.png")
    _save_png(shot_d10, ASSETS_DIR / "demo10_gt_vs_estimated_kitti0002.png")
    seq_start = max(0, best_0002_fid - 25)
    exported_seq_0002 = all_scenes_0002[seq_start : seq_start + 60]
    (ASSETS_DIR / "sample_bev_scene_frame_kitti0002.json").write_text(
        json.dumps(best_0002_scene, indent=2, allow_nan=False), encoding="utf-8"
    )
    (ASSETS_DIR / "sample_bev_sequence_kitti0002.json").write_text(
        json.dumps({"frames": exported_seq_0002}, indent=2, allow_nan=False), encoding="utf-8"
    )
    manifest["demos"]["demo03_kitti_calibrated"] = {"video": str(p3_mp4.relative_to(REPO_ROOT).as_posix()), "screenshot": "reports/assets/phase03/demo03_kitti_calibrated_bev.png", "frames": len(frames_0002)}
    manifest["demos"]["demo09_spatial_2p5d"] = {
        "video": str(p9_mp4.relative_to(REPO_ROOT).as_posix()),
        "screenshot_perspective": "reports/assets/phase03/demo09_spatial_2p5d_kitti0002.png",
        "screenshot_orthographic": "reports/assets/phase03/demo09_spatial_2p5d_ortho.png",
        "interactive_html_viewer": "visualization/viewer_2p5d.html",
        "interactive_scene_sequence_json": "reports/assets/phase03/sample_bev_sequence_kitti0002.json",
        "frames": len(frames_0002),
    }
    manifest["demos"]["demo10_gt_vs_estimated"] = {"video": str(p10_mp4.relative_to(REPO_ROOT).as_posix()), "screenshot": "reports/assets/phase03/demo10_gt_vs_estimated_kitti0002.png", "frames": len(frames_0002)}

    # =========================================================================
    # DEMO 6: Rider Association Comparison (Untouched KITTI 0012, 78 frames)
    # =========================================================================
    print("Generating Demo 6 (Rider Association Comparison on Untouched KITTI 0012)...")
    prof_0012 = registry["kitti_tracking_0012"]
    poses_0012 = load_kitti_oxts_poses(REPO_ROOT / "data/raw/phase03/kitti_official/oxts/training/oxts/0012.txt", fps=10.0)
    prov_0012 = RecordedPoseEgoMotionProvider(poses_0012, EgoMotionSource.RECORDED_POSE_KITTI_OXTS)
    frames_0012 = sorted((REPO_ROOT / "data/raw/phase03/kitti_disjoint_eval/seq_0012_frames/0012").glob("*.png"))

    orch.reset_stream("demo06_kitti0012")
    fuser.reset_stream("demo06_kitti0012")
    w6 = None
    p6_mp4 = DEMOS_DIR / "demo06_rider_association_kitti0012.mp4"
    shot_d6 = last_f6 = None
    k0012_frames = 0
    for fpath in frames_0012:
        fid = int(fpath.stem)
        bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to decode KITTI 0012 frame: {fpath}")
        k0012_frames += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pf = orch.process_rgb(rgb, stream_id="demo06_kitti0012", frame_id=fid, timestamp=fid / 10.0)
        motion = prov_0012.get_delta(fid - 1, fid) if fid > 0 else UnavailableEgoMotionProvider().get_delta()
        scene, _ = fuser.fuse(pf, prof_0012, motion)
        composites = [
            o.to_dict() for o in (scene.spatial_objects + scene.image_plane_only_objects)
            if o.canonical_class in ("cyclist", "motorcyclist")
        ]
        cam_raw = _draw_camera_overlay(viz_v2, rgb, pf)
        cam_assoc = _draw_camera_overlay(viz_v2, rgb, pf, composites=composites)
        r_top = cv2.resize(cam_raw, (960, 290), interpolation=cv2.INTER_LINEAR)
        r_bot = cv2.resize(cam_assoc, (960, 290), interpolation=cv2.INTER_LINEAR)
        _draw_label_pill(r_top, f"BEFORE: Raw Split COCO person + bicycle (KITTI 0012 #{fid})", 10, 24, (245, 158, 11))
        _draw_label_pill(r_bot, f"AFTER: Conservative Rider Association ({len(composites)} composite cyclist)", 10, 24, (52, 211, 153))
        f6 = _pad_even(viz_v2._apply_stamp(np.vstack((r_top, r_bot))))
        if w6 is None:
            w6 = _open_writer(p6_mp4, 10.0, (f6.shape[1], f6.shape[0]))
        w6.write(cv2.cvtColor(f6, cv2.COLOR_RGB2BGR))
        last_f6 = f6
        if composites and (shot_d6 is None or fid == 20):
            shot_d6 = f6
    if w6 is not None:
        w6.release()
    _save_png(shot_d6 if shot_d6 is not None else last_f6, ASSETS_DIR / "demo06_rider_association_comparison.png")
    manifest["demos"]["demo06_rider_association"] = {
        "video": str(p6_mp4.relative_to(REPO_ROOT).as_posix()),
        "screenshot": "reports/assets/phase03/demo06_rider_association_comparison.png",
        "frames": k0012_frames,
        "composite_rider_screenshot_found": shot_d6 is not None,
    }

    # =========================================================================
    # DEMOS 7 & 8: Spatial Uncertainty (KITTI 0000) & Missing Calibration Fallback
    # =========================================================================
    print("Generating Demos 7 (Spatial Uncertainty) & 8 (Missing-Calibration Fallback)...")
    prof_0000 = registry["kitti_tracking_0000"]
    prof_missing = registry["uncalibrated_missing_fallback"]
    poses_0000 = load_kitti_oxts_poses(REPO_ROOT / "data/raw/phase03/kitti_official/oxts/training/oxts/0000.txt", fps=10.0)
    prov_0000 = RecordedPoseEgoMotionProvider(poses_0000, EgoMotionSource.RECORDED_POSE_KITTI_OXTS)
    frames_0000 = sorted((REPO_ROOT / "data/raw/phase02/kitti_tracking/seq_0000_frames/0000").glob("*.png"))[:40]
    gt_0000 = _load_kitti_3d_labels(REPO_ROOT / "data/raw/phase03/kitti_official/label_2/training/label_02/0000.txt", prof_0000)

    orch.reset_stream("demo07_kitti0000")
    fuser.reset_stream("demo07_kitti0000")
    best_unc_frame = None
    best_unc_score = -1
    missing_frame_img = None
    missing_scene_dict = None

    kitti_0000_obj_reliable_x_m = compute_profile_object_reliable_x_m(prof_0000, spatial_cfg, detection_confidence=0.85)
    for fpath in frames_0000:
        fid = int(fpath.stem)
        rgb = cv2.cvtColor(cv2.imread(str(fpath), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        pf = orch.process_rgb(rgb, stream_id="demo07_kitti0000", frame_id=fid, timestamp=fid / 10.0)
        motion = prov_0000.get_delta(fid - 1, fid) if fid > 0 else UnavailableEgoMotionProvider().get_delta()
        scene, payload = fuser.fuse(pf, prof_0000, motion)
        score = len(scene.spatial_objects) + 2 * len(scene.image_plane_only_objects)
        if score > best_unc_score:
            best_unc_score = score
            gt_objs = [{"x_forward_m": g["gt_x_fwd_m"], "y_lateral_m": g["gt_y_left_m"]} for g in gt_0000.get(fid, [])]
            cam_ov = _draw_camera_overlay(
                viz_v2, rgb, pf, verified_ego_mask=payload.verified_ego_mask, neutralize_false_my_car_in_overlay=True
            )
            best_unc_frame = bev_viz.render_side_by_side(
                cam_ov,
                scene,
                bev_road_mask=payload.bev_road_mask,
                ground_truth_objects=gt_objs,
                object_reliable_x_m=kitti_0000_obj_reliable_x_m,
                camera_title="DEMO 7: CORRECTED EGO MASK | NOMINAL UNCERTAINTY ELLIPSES & GROUND IPM CAP",
                stamp=True,
            )
        if fid == 20:
            # Demo 8: Exact same PerceptionFrame fed with MISSING calibration profile!
            fuser_miss = SpatialSceneFuser(SpatialFusionConfig(), grid_spec=grid)
            sc_miss, _ = fuser_miss.fuse(pf, prof_missing, UnavailableEgoMotionProvider().get_delta())
            missing_scene_dict = sc_miss.to_dict()
            cam_ov = _draw_camera_overlay(viz_v2, rgb, pf)
            missing_frame_img = bev_viz.render_side_by_side(
                cam_ov,
                sc_miss,
                camera_title="DEMO 8: MISSING CALIBRATION -> IMAGE_PLANE_ONLY FALLBACK (ZERO FAKE BEV)",
                stamp=True,
            )

    _save_png(best_unc_frame, ASSETS_DIR / "demo07_spatial_uncertainty_kitti0000.png")
    _save_png(missing_frame_img, ASSETS_DIR / "demo08_missing_calibration_fallback.png")
    (ASSETS_DIR / "sample_bev_scene_frame_missing_calib.json").write_text(
        json.dumps(missing_scene_dict, indent=2, allow_nan=False), encoding="utf-8"
    )
    manifest["demos"]["demo07_spatial_uncertainty"] = {"screenshot": "reports/assets/phase03/demo07_spatial_uncertainty_kitti0000.png"}
    manifest["demos"]["demo08_missing_calibration_fallback"] = {
        "screenshot": "reports/assets/phase03/demo08_missing_calibration_fallback.png",
        "sample_json": "reports/assets/phase03/sample_bev_scene_frame_missing_calib.json",
    }

    (ASSETS_DIR / "demos_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("All 10 Phase 03 demonstrations generated successfully!")

    orch.close()
    del orch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
