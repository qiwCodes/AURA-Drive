"""AURA Drive — Phase 03 Reconciliation Gate Regression Tests (Findings A–F, T-405)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.contracts import (
    BEVSceneFrame,
    BoundingBoxXYXY,
    ComponentFreshness,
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
from src.fusion import SpatialFusionConfig, SpatialSceneFuser
from src.geometry import BEVGridSpec, load_camera_registry
from tools.demo_phase03 import _draw_camera_overlay
from tools.temporal_consistency import _warp_mask_with_flow, compute_lane_flicker_rate
from inference.visualizer_v2 import PerceptionVisualizerV2
from visualization.bev_2d import ScientificBEVRenderer

REPO_ROOT = Path(__file__).resolve().parents[1]
CAMERAS_YAML = REPO_ROOT / "configs/phase03_cameras.yaml"


def test_reconciliation_ledger_findings_a_through_f() -> None:
    """Verify authoritative Phase 03 reconciliation ledger consistency against raw JSONs."""
    ledger_path = REPO_ROOT / "reports/assets/phase04/reconciliation_ledger.json"
    assert ledger_path.is_file()
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))

    # Baseline preservation
    assert ledger["baseline_verification"]["phase01_checkpoint_match"] is True
    assert ledger["baseline_verification"]["phase01_checkpoint_sha256"] == (
        "b3f3aa45a38063a01b77d1a6dff90c6eabc793c3b65ed7fb41aa20a47621016f"
    )

    # Finding A: Exact authoritative Mahalanobis numerators/denominators & z=1.96
    fa = ledger["finding_A_spatial_uncertainty_reconciliation"]
    assert fa["is_calibrated_probability_interval"] is False
    assert fa["axis_aligned_bound_z_score"] == 1.96
    seq_a = fa["verified_by_sequence"]
    assert seq_a["0000"]["e2e_rt_detr_v2"]["coverage_mahalanobis_ellipse"]["numerator"] == 129
    assert seq_a["0000"]["e2e_rt_detr_v2"]["coverage_mahalanobis_ellipse"]["denominator"] == 284
    assert seq_a["0012"]["e2e_rt_detr_v2"]["coverage_mahalanobis_ellipse"]["numerator"] == 23
    assert seq_a["0012"]["e2e_rt_detr_v2"]["coverage_mahalanobis_ellipse"]["denominator"] == 24
    assert seq_a["0002"]["e2e_rt_detr_v2"]["coverage_mahalanobis_ellipse"]["numerator"] == 157
    assert seq_a["0002"]["e2e_rt_detr_v2"]["coverage_mahalanobis_ellipse"]["denominator"] == 219

    # Finding B: Separate full-scene vs conditional localization coverage denominators
    fb = ledger["finding_B_metric_localization_coverage"]["sequences"]
    assert fb["0012"]["denominators"]["all_eligible_gt_objects"] == 222
    assert fb["0012"]["denominators"]["e2e_localized_objects"] == 24
    assert fb["0012"]["rates_pct"]["e2e_full_scene_localization_coverage_of_eligible_gt"] == 10.81
    assert fb["0002"]["denominators"]["all_eligible_gt_objects"] == 835
    assert fb["0002"]["denominators"]["e2e_localized_objects"] == 219
    assert fb["0002"]["rates_pct"]["e2e_full_scene_localization_coverage_of_eligible_gt"] == 26.23

    # Finding C: Object reliability cutoff is ~25-26m, distinct from 40m ground IPM cap
    fc = ledger["finding_C_reliable_range_visualization"]["per_profile_cutoffs"]["kitti_tracking_0002"]
    assert fc["ground_ipm_projection_cap_m"] == 40.0
    assert 24.0 <= fc["centerline_object_reliability_cutoffs"]["conf_1.00_stale_0.00s"]["max_object_reliable_x_m"] <= 27.0

    # Finding E & F
    assert ledger["finding_E_raw_vs_corrected_ego_masks"]["kitti_0002_frame_157"]["verified_no_free_space_fabrication"] is True
    assert ledger["finding_F_scientific_corrections"]["non_metric_lane_invariants"]["all_comma2k19_lanes_is_metric_false"] is True
    assert ledger["finding_F_scientific_corrections"]["uncertainty_ellipse_epistemic_audit"][
        "all_exported_bev_frames_is_calibrated_probability_interval_false"
    ] is True


def test_finding_c_bev_renderer_distinguishes_ground_ipm_cap_from_object_range() -> None:
    """Ensure visualization/bev_2d.py no longer prints misleading universal 'RELIABLE LIMIT ~40m'."""
    src_text = (REPO_ROOT / "visualization/bev_2d.py").read_text(encoding="utf-8")
    assert "RELIABLE LIMIT ~" not in src_text
    assert "GROUND IPM CAP" in src_text

    renderer = ScientificBEVRenderer(bev_size_wh=(460, 620))
    scene = {
        "schema_version": "3.0.0",
        "stream_id": "test",
        "frame_id": 1,
        "source_timestamp": 0.1,
        "camera_profile_id": "kitti_tracking_0002",
        "calibration_status": "verified",
        "spatial_mode": "metric_estimated",
        "ego_motion_source": "unavailable",
        "lane_topology_status": "unknown",
        "valid_projection_region": {
            "available": True,
            "is_metric": True,
            "max_reliable_x_m": 40.0,
            "object_reliable_x_m": 25.7,
            "fov_polygon_xy": [[2.0, -3.0], [45.0, -11.0], [45.0, 11.0], [2.0, 3.0]],
        },
        "spatial_objects": [],
        "image_plane_only_objects": [],
        "unknown_regions": [],
        "lane_boundaries": [],
        "suppressed_ego_detections": [],
    }
    img_with_obj_line = renderer.render_bev(scene, stamp=False)
    scene_no_obj_line = dict(scene, valid_projection_region={**scene["valid_projection_region"], "object_reliable_x_m": None})
    img_no_obj_line = renderer.render_bev(scene_no_obj_line, stamp=False)
    assert img_with_obj_line.shape == (620, 460, 3)
    assert not np.array_equal(img_with_obj_line, img_no_obj_line)


def test_finding_e_neutralized_my_car_never_becomes_free_space_and_overlay_distinguishes() -> None:
    """Verify false KITTI my_car pixels are neutralized (not road) and visually distinguishable."""
    registry = load_camera_registry(CAMERAS_YAML)
    prof_kitti = registry["kitti_tracking_0002"]
    fuser = SpatialSceneFuser(SpatialFusionConfig(), grid_spec=BEVGridSpec())

    h, w = 375, 1242
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    # Bottom road hallucinated as my_car (class 4), mid road as class 0
    mask = np.full((h, w), 2, dtype=np.uint8)
    mask[220:290, 200:1040] = 0
    mask[290:375, 100:1140] = 4  # false my_car hallucination on KITTI

    pkt = FramePacket("kitti_test", 0, 0.0, (h, w, 3), image_rgb=rgb)
    seg = SegmentationResult(0, 0.0, mask, {}, "mock_seg", ValidityStatus.VALID)
    pf = PerceptionFrame(
        frame_packet=pkt,
        segmentation=seg,
        detection=DetectionResult(0, 0.0, [], "mock_det", ValidityStatus.VALID),
        tracking=TrackingResult(0, 0.0, "kitti_test", [], "mock_trk", ValidityStatus.VALID),
        freshness={
            "segmentation": ComponentFreshness("segmentation", 0, 0.0, 0, 0.0, False, ValidityStatus.VALID),
            "detection": ComponentFreshness("detection", 0, 0.0, 0, 0.0, False, ValidityStatus.VALID),
            "tracking": ComponentFreshness("tracking", 0, 0.0, 0, 0.0, False, ValidityStatus.VALID),
            "depth": ComponentFreshness("depth", None, None, None, None, False, ValidityStatus.MISSING),
        },
    )
    scene, payload = fuser.fuse(pf, prof_kitti)
    assert payload.verified_ego_mask is not None and not np.any(payload.verified_ego_mask)
    assert payload.bev_road_mask is not None
    # Project raw my_car pixels to BEV and confirm ZERO were fabricated into bev_road_mask
    ipm = fuser._projection.ipm
    raw_my_car_bev, valid_bev = ipm.warp_mask_to_bev((mask == 4).astype(np.uint8))
    assert np.count_nonzero((raw_my_car_bev == 1) & valid_bev & payload.bev_road_mask) == 0

    # Camera overlay distinguishes raw diagnostic purple my_car vs corrected neutralized overlay
    viz_v2 = PerceptionVisualizerV2()
    raw_ov = _draw_camera_overlay(viz_v2, rgb, pf, neutralize_false_my_car_in_overlay=False)
    corr_ov = _draw_camera_overlay(
        viz_v2, rgb, pf, verified_ego_mask=payload.verified_ego_mask, neutralize_false_my_car_in_overlay=True
    )
    assert not np.array_equal(raw_ov[320:360, 400:800], corr_ov[320:360, 400:800])
    # Neutralized region must NOT be colored with road tint (must remain near neutral slate)
    patch_corr = corr_ov[320:360, 400:800]
    assert abs(float(patch_corr[..., 0].mean()) - float(patch_corr[..., 1].mean())) < 8.0


def test_finding_f_optical_flow_backward_remap_exact_zero_flicker() -> None:
    prev_m = np.zeros((48, 48), dtype=np.uint8)
    curr_m = np.zeros((48, 48), dtype=np.uint8)
    prev_m[12:36, 16:20] = 1
    curr_m[12:36, 20:24] = 1  # +4 px shift -> backward flow curr->prev is (-4, 0)
    flow_bwd = np.zeros((48, 48, 2), dtype=np.float32)
    flow_bwd[..., 0] = -4.0
    warped, valid = _warp_mask_with_flow(prev_m, flow_bwd)
    assert compute_lane_flicker_rate(curr_m, warped, valid, lane_class_id=1) == 0.0


def test_reconciliation_enforces_mandatory_checks_and_explicit_object_range_arg() -> None:
    """P2-3: Mandatory ledger checks fail cleanly and BEV renderer accepts explicit object_reliable_x_m."""
    from tools.reconcile_phase03 import validate_mandatory_reconciliation_checks

    ledger = json.loads((REPO_ROOT / "reports/assets/phase04/reconciliation_ledger.json").read_text(encoding="utf-8"))
    ok, failed = validate_mandatory_reconciliation_checks(ledger)
    assert ok is True and failed == []

    broken = json.loads(json.dumps(ledger))
    broken["finding_E_raw_vs_corrected_ego_masks"]["kitti_0002_frame_157"]["verified_no_free_space_fabrication"] = False
    ok_bad, failed_bad = validate_mandatory_reconciliation_checks(broken)
    assert ok_bad is False and "finding_E_kitti_ego_mask_free_space_fabrication" in failed_bad

    broken_c2k = json.loads(json.dumps(ledger))
    broken_c2k["finding_E_raw_vs_corrected_ego_masks"]["comma2k19_day_frame_80"]["depth_viz_exclusion_matches_verified_ego"] = False
    ok_c2k, failed_c2k = validate_mandatory_reconciliation_checks(broken_c2k)
    assert ok_c2k is False and "finding_E_comma2k19_depth_exclusion_mismatch" in failed_c2k

    # Explicit renderer parameter wires object reliability cutoff without modifying BEVSceneFrame v3.0.0 schema
    renderer = ScientificBEVRenderer(bev_size_wh=(460, 620))
    scene = {
        "schema_version": "3.0.0",
        "stream_id": "test",
        "frame_id": 1,
        "source_timestamp": 0.1,
        "camera_profile_id": "kitti_tracking_0002",
        "calibration_status": "verified",
        "spatial_mode": "metric_estimated",
        "ego_motion_source": "unavailable",
        "lane_topology_status": "unknown",
        "valid_projection_region": {
            "available": True,
            "is_metric": True,
            "max_reliable_x_m": 40.0,
            "fov_polygon_xy": [[2.0, -3.0], [45.0, -11.0], [45.0, 11.0], [2.0, 3.0]],
        },
        "spatial_objects": [],
        "image_plane_only_objects": [],
        "unknown_regions": [],
        "lane_boundaries": [],
        "suppressed_ego_detections": [],
    }
    img_default = renderer.render_bev(scene, stamp=False)
    img_explicit = renderer.render_bev(scene, object_reliable_x_m=25.5, stamp=False)
    assert not np.array_equal(img_default, img_explicit)


def test_demo_phase03_dynamic_object_reliable_range_helper_matches_ledger() -> None:
    """R-405 P2-3: Ensure tools/demo_phase03.py derives object_reliable_x_m cleanly via real src.geometry exports."""
    from tools.demo_phase03 import _load_spatial_cfg, compute_profile_object_reliable_x_m

    registry = load_camera_registry(CAMERAS_YAML)
    spatial_cfg = _load_spatial_cfg()
    kitti_0002_cutoff = compute_profile_object_reliable_x_m(
        registry["kitti_tracking_0002"], spatial_cfg, detection_confidence=0.85
    )
    kitti_0000_cutoff = compute_profile_object_reliable_x_m(
        registry["kitti_tracking_0000"], spatial_cfg, detection_confidence=0.85
    )
    ledger = json.loads((REPO_ROOT / "reports/assets/phase04/reconciliation_ledger.json").read_text(encoding="utf-8"))
    expected_0002 = ledger["finding_C_reliable_range_visualization"]["per_profile_cutoffs"]["kitti_tracking_0002"][
        "centerline_object_reliability_cutoffs"
    ]["conf_0.85_stale_0.00s"]["max_object_reliable_x_m"]
    expected_0000 = ledger["finding_C_reliable_range_visualization"]["per_profile_cutoffs"]["kitti_tracking_0000"][
        "centerline_object_reliability_cutoffs"
    ]["conf_0.85_stale_0.00s"]["max_object_reliable_x_m"]
    assert kitti_0002_cutoff == expected_0002
    assert kitti_0000_cutoff == expected_0000
    assert kitti_0002_cutoff is not None and 24.5 <= kitti_0002_cutoff <= 27.0
