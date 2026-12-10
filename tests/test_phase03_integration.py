"""AURA Drive — Phase 03 End-to-End Integration & Failure-Injection Regression Suite (Workstream P / T-307)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.contracts import (
    DEPTH_SEMANTICS_RELATIVE_INVERSE,
    BEVSceneFrame,
    BoundingBoxXYXY,
    ComponentFreshness,
    DegradedModeStatus,
    DepthResult,
    Detection,
    DetectionResult,
    FramePacket,
    ObservationStatus,
    PerceptionFrame,
    SegmentationResult,
    SpatialMode,
    TrackLifecycleState,
    TrackingResult,
    TrackState,
    ValidityStatus,
)
from src.fusion import (
    EgoMotionDelta,
    EgoMotionSource,
    SpatialFusionConfig,
    SpatialSceneFuser,
    UnavailableEgoMotionProvider,
)
from src.geometry import (
    BEVGridSpec,
    CalibrationStatus,
    GroundPlane,
    RigidTransform,
    load_camera_registry,
    make_missing_camera_profile,
    project_pixel_to_ground,
    project_vehicle_to_image,
)
from src.perception.calibration import CalibrationArtifact, TemperatureScaler, validate_disjoint_split_ids
from src.perception.orchestrator import (
    OrchestratorConfig,
    PerceptionMode,
    PerceptionOrchestrator,
    SchedulePolicy,
)
from visualization import ScientificBEVRenderer, Spatial2p5DCamera, Spatial2p5DRenderer

REPO_ROOT = Path(__file__).resolve().parents[1]
CAMERAS_YAML = REPO_ROOT / "configs/phase03_cameras.yaml"


def _make_frame(
    stream_id: str,
    frame_id: int,
    ts: float,
    hw: tuple[int, int] = (375, 1242),
    *,
    tracks: list[TrackState] | None = None,
    dets: list[Detection] | None = None,
    seg_mask: np.ndarray | None = None,
    seg_status: ValidityStatus = ValidityStatus.VALID,
    depth_map: np.ndarray | None = None,
    depth_status: ValidityStatus = ValidityStatus.VALID,
    seg_lag: int = 0,
    depth_lag: int = 0,
) -> PerceptionFrame:
    h, w = hw
    img = np.full((h, w, 3), 48, dtype=np.uint8)
    pkt = FramePacket(stream_id, frame_id, ts, (h, w, 3), image_rgb=img)
    seg = SegmentationResult(
        max(0, frame_id - seg_lag), max(0.0, ts - seg_lag * 0.1), seg_mask, {}, "mock_seg", seg_status
    ) if seg_mask is not None or seg_status != ValidityStatus.VALID else None
    det_res = DetectionResult(frame_id, ts, dets or [], "mock_det", ValidityStatus.VALID)
    trk_res = TrackingResult(frame_id, ts, stream_id, tracks or [], "mock_trk", ValidityStatus.VALID) if tracks is not None else None
    dep_res = DepthResult(
        max(0, frame_id - depth_lag), max(0.0, ts - depth_lag * 0.1),
        depth_map, DEPTH_SEMANTICS_RELATIVE_INVERSE, {"p_low": 0.5, "p_high": 8.0}, "mock_dep", depth_status,
    ) if depth_map is not None or depth_status != ValidityStatus.VALID else None

    fresh = {
        "segmentation": ComponentFreshness("segmentation", max(0, frame_id - seg_lag) if seg else None, max(0.0, ts - seg_lag * 0.1) if seg else None, seg_lag if seg else None, seg_lag * 0.1 if seg else None, seg_lag > 0, seg_status if seg else ValidityStatus.MISSING),
        "detection": ComponentFreshness("detection", frame_id, ts, 0, 0.0, False, ValidityStatus.VALID),
        "tracking": ComponentFreshness("tracking", frame_id if trk_res else None, ts if trk_res else None, 0 if trk_res else None, 0.0 if trk_res else None, False, ValidityStatus.VALID if trk_res else ValidityStatus.MISSING),
        "depth": ComponentFreshness("depth", max(0, frame_id - depth_lag) if dep_res else None, max(0.0, ts - depth_lag * 0.1) if dep_res else None, depth_lag if dep_res else None, depth_lag * 0.1 if dep_res else None, depth_lag > 0, depth_status if dep_res else ValidityStatus.MISSING),
    }
    return PerceptionFrame(
        frame_packet=pkt,
        segmentation=seg,
        detection=det_res,
        tracking=trk_res,
        depth=dep_res,
        freshness=fresh,
        model_versions={"segmentation": "mock_seg", "detection": "mock_det"},
    )


def test_end_to_end_fusion_and_rendering_all_three_modes() -> None:
    registry = load_camera_registry(CAMERAS_YAML)
    fuser = SpatialSceneFuser(SpatialFusionConfig(), grid_spec=BEVGridSpec())
    bev = ScientificBEVRenderer()
    v2p5d = Spatial2p5DRenderer(camera=Spatial2p5DCamera(mode="perspective"))

    # 1. METRIC_ESTIMATED (KITTI 0000) with car + elevated traffic light + lane/road mask
    prof_kitti = registry["kitti_tracking_0000"]
    uv_car, ok, _ = project_vehicle_to_image(np.array([[15.0, -0.5, 0.0]]), prof_kitti)
    assert ok[0]
    u_c, v_c = float(uv_car[0, 0]), float(uv_car[0, 1])
    mask = np.full((375, 1242), 2, dtype=np.uint8)
    mask[200:375, 200:1050] = 0  # road
    mask[220:360, 480:492] = 1   # lane
    mask[220:360, 740:752] = 1   # lane
    tracks = [
        TrackState(1, "s_kitti", "car", BoundingBoxXYXY(u_c - 40, v_c - 70, u_c + 40, v_c), 0.92, 0.0, 0.0, 0, 0, 1, 1, 0, TrackLifecycleState.CONFIRMED, ObservationStatus.OBSERVED),
        TrackState(2, "s_kitti", "traffic_light", BoundingBoxXYXY(600, 40, 625, 95), 0.85, 0.0, 0.0, 0, 0, 1, 1, 0, TrackLifecycleState.CONFIRMED, ObservationStatus.OBSERVED),
    ]
    pf_kitti = _make_frame("s_kitti", 0, 0.0, (375, 1242), tracks=tracks, seg_mask=mask, depth_map=np.full((375, 1242), 3.0, dtype=np.float32))
    scene_m, payload_m = fuser.fuse(pf_kitti, prof_kitti)
    assert scene_m.spatial_mode == SpatialMode.METRIC_ESTIMATED
    assert len(scene_m.spatial_objects) == 1
    assert scene_m.spatial_objects[0].position_x_forward_m == pytest.approx(15.0, abs=1.0)
    assert any(o.canonical_class == "traffic_light" and o.position_x_forward_m is None for o in scene_m.image_plane_only_objects)
    json_str = json.dumps(scene_m.to_dict(), allow_nan=False)
    assert '"schema_version": "3.0.0"' in json_str
    assert bev.render_bev(scene_m, bev_road_mask=payload_m.bev_road_mask).dtype == np.uint8
    assert v2p5d.render(scene_m).dtype == np.uint8

    # 2. NON_METRIC (comma2k19 nominal) suppresses ego hood track #14 & never emits metric meters
    prof_c2k = registry["comma2k19_eon_nominal"]
    c2k_mask = np.full((874, 1164), 2, dtype=np.uint8)
    c2k_mask[630:874, :] = 4  # my_car
    c2k_mask[470:630, 200:960] = 0
    c2k_tracks = [
        TrackState(14, "s_c2k", "car", BoundingBoxXYXY(5, 620, 1160, 870), 0.91, 0.0, 0.0, 0, 0, 1, 1, 0, TrackLifecycleState.CONFIRMED, ObservationStatus.OBSERVED),
        TrackState(5, "s_c2k", "car", BoundingBoxXYXY(510, 440, 620, 535), 0.88, 0.0, 0.0, 0, 0, 1, 1, 0, TrackLifecycleState.CONFIRMED, ObservationStatus.OBSERVED),
    ]
    pf_c2k = _make_frame("s_c2k", 0, 0.0, (874, 1164), tracks=c2k_tracks, seg_mask=c2k_mask, depth_map=np.full((874, 1164), 4.0, dtype=np.float32))
    scene_nm, payload_nm = fuser.fuse(pf_c2k, prof_c2k)
    assert scene_nm.spatial_mode == SpatialMode.NON_METRIC
    assert len(scene_nm.suppressed_ego_detections) == 1
    assert scene_nm.suppressed_ego_detections[0]["source_track_id"] == 14
    assert all(o.position_x_forward_m is None and o.position_y_lateral_m is None for o in scene_nm.spatial_objects)
    assert bev.render_bev(scene_nm, bev_road_mask=payload_nm.bev_road_mask).dtype == np.uint8
    assert v2p5d.render(scene_nm).dtype == np.uint8

    # 3. IMAGE_PLANE_ONLY (missing calibration fallback)
    prof_miss = make_missing_camera_profile("missing_cam")
    scene_ip, _ = fuser.fuse(pf_kitti, prof_miss)
    assert scene_ip.spatial_mode == SpatialMode.IMAGE_PLANE_ONLY
    assert scene_ip.spatial_objects == []
    assert len(scene_ip.image_plane_only_objects) == 2
    assert bev.render_bev(scene_ip).dtype == np.uint8
    assert v2p5d.render(scene_ip).dtype == np.uint8


def test_failure_injection_suite_all_phase03_scenarios() -> None:
    registry = load_camera_registry(CAMERAS_YAML)
    prof_kitti = registry["kitti_tracking_0000"]
    fuser = SpatialSceneFuser(SpatialFusionConfig(), grid_spec=BEVGridSpec())

    # A. Incorrect camera resolution -> intrinsics rescaled cleanly with explicit warning
    pf_wrong_res = _make_frame("s_res", 0, 0.0, (188, 621), tracks=[], seg_mask=np.zeros((188, 621), dtype=np.uint8))
    sc_res, _ = fuser.fuse(pf_wrong_res, prof_kitti)
    assert any("rescal" in w.lower() or "resolution" in w.lower() for w in sc_res.warnings)

    # B. Stale segmentation, stale depth, non-finite depth, and near-horizon + occluded contact objects
    bad_depth = np.full((375, 1242), 2.5, dtype=np.float32)
    bad_depth[10, 10] = np.nan
    tracks = [
        # Near horizon object (bottom edge right near horizon v=175)
        TrackState(10, "s_fail", "car", BoundingBoxXYXY(580, 140, 640, 176), 0.85, 0.0, 0.2, 0, 2, 3, 3, 0, TrackLifecycleState.CONFIRMED, ObservationStatus.OBSERVED),
        # Bottom-clipped occluded ground contact object (y2 == 374)
        TrackState(11, "s_fail", "car", BoundingBoxXYXY(450, 250, 620, 374), 0.90, 0.0, 0.2, 0, 2, 3, 3, 0, TrackLifecycleState.CONFIRMED, ObservationStatus.OBSERVED),
    ]
    pf_fail = _make_frame(
        "s_fail", 2, 0.2, (375, 1242), tracks=tracks,
        seg_mask=np.zeros((375, 1242), dtype=np.uint8), seg_status=ValidityStatus.STALE, seg_lag=2,
        depth_map=bad_depth, depth_status=ValidityStatus.STALE, depth_lag=2,
    )
    sc_fail, _ = fuser.fuse(pf_fail, prof_kitti, UnavailableEgoMotionProvider().get_delta())
    assert sc_fail.spatial_objects == []
    assert len(sc_fail.image_plane_only_objects) == 2
    assert sc_fail.component_freshness["segmentation"].is_stale is True
    assert sc_fail.component_freshness["depth"].validity_status == ValidityStatus.INVALID

    # C. False ego segmentation on KITTI (purple my_car covering whole lower road) -> ZERO suppression
    false_ego_mask = np.full((375, 1242), 4, dtype=np.uint8)
    car_tr = TrackState(20, "s_kitti_false_ego", "car", BoundingBoxXYXY(500, 200, 680, 320), 0.95, 0.0, 0.0, 0, 0, 1, 1, 0, TrackLifecycleState.CONFIRMED, ObservationStatus.OBSERVED)
    pf_false_ego = _make_frame("s_kitti_false_ego", 0, 0.0, (375, 1242), tracks=[car_tr], seg_mask=false_ego_mask)
    sc_fe, payload_fe = fuser.fuse(pf_false_ego, prof_kitti)
    assert sc_fe.suppressed_ego_detections == []
    assert not np.any(payload_fe.verified_ego_mask)

    # D. Sudden yaw movement & temporary object disappearance + ID switch + stream transition reset
    sudden_yaw = EgoMotionDelta(
        source=EgoMotionSource.SYNTHETIC_GROUND_TRUTH, is_external_dataset_pose=False, is_metric=True, valid=True,
        dt_sec=0.1, dx_forward_m=1.0, dy_lateral_m=0.0, dz_up_m=0.0, dyaw_rad=0.12, dpitch_rad=0.0, droll_rad=0.0,
        speed_mps=10.0, yaw_rate_rad_s=1.2,
        T_curr_from_prev_vehicle=RigidTransform(np.eye(3), np.array([-1.0, 0.0, 0.0])),
    )
    pf_empty = _make_frame("s_kitti_false_ego", 1, 0.1, (375, 1242), tracks=[], seg_mask=np.full((375, 1242), 2, dtype=np.uint8))
    sc_dis, _ = fuser.fuse(pf_empty, prof_kitti, sudden_yaw)
    assert sc_dis.spatial_objects == []

    # Scene transition (new stream_id) resets cleanly without leaking prior state
    pf_new_stream = _make_frame("s_new_scene", 0, 0.0, (375, 1242), tracks=[], seg_mask=np.full((375, 1242), 2, dtype=np.uint8))
    sc_new, _ = fuser.fuse(pf_new_stream, prof_kitti)
    assert sc_new.stream_id == "s_new_scene"
    assert sc_new.lane_boundaries == []

    # E. Pitch perturbation & non-flat ground sensitivity
    p_flat = project_pixel_to_ground(610.0, 230.0, prof_kitti)
    sloped_ground = GroundPlane.from_vehicle_plane().perturb_slope(pitch_delta_rad=-math.radians(1.5), roll_delta_rad=0.0)
    p_sloped = project_pixel_to_ground(610.0, 230.0, prof_kitti, ground_plane_vehicle=sloped_ground)
    assert p_flat.valid and p_sloped.valid and abs(p_sloped.x_forward_m - p_flat.x_forward_m) > 0.5


def test_orchestrator_oom_isolation_and_corrupted_video_guard(tmp_path: Path) -> None:
    class _OOMDetector:
        model_id = "oom_det"
        def detect(self, image_rgb, frame_id, timestamp):
            raise torch.cuda.OutOfMemoryError("simulated OOM")

    orch = PerceptionOrchestrator(
        OrchestratorConfig(mode=PerceptionMode.DETECTION_ONLY, schedule_policy=SchedulePolicy.EVERY_FRAME, queue_max_size=2),
        detector=_OOMDetector(),
    )
    fuser = SpatialSceneFuser(SpatialFusionConfig())
    prof = load_camera_registry(CAMERAS_YAML)["kitti_tracking_0000"]

    pf = orch.process_rgb(np.zeros((375, 1242, 3), dtype=np.uint8), stream_id="oom_test", frame_id=0, timestamp=0.0)
    assert pf.degraded_mode_status == DegradedModeStatus.FAILED
    scene, _ = fuser.fuse(pf, prof)
    assert scene.degraded_mode_status == DegradedModeStatus.FAILED
    assert scene.spatial_objects == []

    # Corrupted video input cleanly rejected by demo_phase03.open_validated_video()
    from tools.demo_phase03 import open_validated_video
    from tools.temporal_consistency import _warp_mask_with_flow, compute_lane_flicker_rate

    bad_mp4 = tmp_path / "corrupt.mp4"
    bad_mp4.write_bytes(b"not a valid mp4 stream")
    with pytest.raises(RuntimeError):
        open_validated_video(bad_mp4)

    # R-302 #5 regression check: curr->prev flow yields 0.0 flicker under _warp_mask_with_flow backward remap
    prev_mask = np.zeros((64, 64), dtype=np.uint8)
    curr_mask = np.zeros((64, 64), dtype=np.uint8)
    prev_mask[20:44, 24:28] = 1
    curr_mask[20:44, 29:33] = 1  # translated +5 px right in curr -> curr-to-prev flow is (-5, 0)
    flow_curr_to_prev = np.zeros((64, 64, 2), dtype=np.float32)
    flow_curr_to_prev[..., 0] = -5.0
    warped_prev, valid_w = _warp_mask_with_flow(prev_mask, flow_curr_to_prev)
    assert compute_lane_flicker_rate(curr_mask, warped_prev, valid_w, lane_class_id=1) == pytest.approx(0.0, abs=1e-9)


def test_calibration_sidecar_if_generated_and_leakage_guard() -> None:
    with pytest.raises(ValueError):
        validate_disjoint_split_ids(["route_A", "route_B"], ["route_B", "route_C"])

    sidecar = REPO_ROOT / "configs/phase03_segmentation_calibration.json"
    if sidecar.is_file():
        art = CalibrationArtifact.load_json(sidecar)
        assert art.temperature > 0.0
        assert art.argmax_preservation_verified is True
        assert art.checkpoint_sha256 == "b3f3aa45a38063a01b77d1a6dff90c6eabc793c3b65ed7fb41aa20a47621016f"
        rng = np.random.default_rng(7)
        logits = rng.normal(size=(5, 16, 16)).astype(np.float32)
        assert TemperatureScaler.verify_argmax_preserved(logits, art.temperature, class_axis=0) is True
