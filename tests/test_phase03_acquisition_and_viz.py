"""AURA Drive — Phase 03 Acquisition, Provenance & Visualization Regression Tests (T-305 / T-306)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools.acquire_phase03_assets import (
    DOWNLOAD_BUDGET_BYTES,
    PHASE01_CHECKPOINT_REL,
    PHASE01_EXPECTED_SHA256,
    BudgetTracker,
    safe_extract_zip,
    safe_phase03_dest,
    safe_subpath,
    sha256_file,
    verify_only_offline,
)
from visualization.bev_2d import BEVOverlayToggles, ScientificBEVRenderer
from visualization.spatial_2p5d import Spatial2p5DCamera, Spatial2p5DRenderer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_scene(spatial_mode: str = "metric_estimated", calib_status: str = "verified") -> dict:
    is_metric = spatial_mode == "metric_estimated" and calib_status == "verified"
    return {
        "schema_version": "3.0.0",
        "stream_id": "unit_test_stream",
        "frame_id": 12,
        "source_timestamp": 1.2,
        "camera_profile_id": "kitti_tracking_0000" if is_metric else "comma2k19_eon_nominal",
        "coordinate_frame": "vehicle_x_forward_y_left_z_up",
        "calibration_status": calib_status,
        "spatial_mode": spatial_mode,
        "ego_motion_source": "recorded_pose_kitti_oxts" if is_metric else "recorded_pose_comma2k19",
        "lane_topology_status": "structured",
        "degraded_mode_status": "nominal",
        "observed_road_region": {
            "available": True,
            "is_metric": is_metric,
            "polygon_xy": [[4.0, -4.0], [35.0, -4.5], [35.0, 4.5], [4.0, 4.0]],
        },
        "valid_projection_region": {
            "available": calib_status not in ("missing", "invalid"),
            "is_metric": is_metric,
            "max_reliable_x_m": 40.0,
            "fov_polygon_xy": [[2.0, -2.5], [45.0, -11.5], [45.0, 11.5], [2.0, 2.5]],
        },
        "unknown_regions": [
            {"region_type": "beyond_reliable_range", "polygon_xy": [[40.0, -12.0], [50.0, -12.0], [50.0, 12.0], [40.0, 12.0]]}
        ],
        "lane_boundaries": [
            {
                "lane_id": "left_1",
                "side": "left",
                "evidence_status": "fitted_boundary",
                "is_metric": is_metric,
                "is_dashed": False,
                "sampled_points_xy": [[5.0, 1.8], [15.0, 1.85], [25.0, 1.9], [35.0, 2.0]],
                "observed_segment_points_xy": [[6.0, 1.78], [14.0, 1.86], [24.0, 1.92]],
            },
            {
                "lane_id": "right_1",
                "side": "right",
                "evidence_status": "temporally_predicted",
                "is_metric": is_metric,
                "is_dashed": True,
                "sampled_points_xy": [[5.0, -1.8], [15.0, -1.82], [25.0, -1.85]],
                "observed_segment_points_xy": [],
            },
        ],
        "spatial_objects": [
            {
                "object_id": "trk_1",
                "source_track_id": 1,
                "canonical_class": "car",
                "observation_status": "observed",
                "position_x_forward_m": 18.5 if is_metric else None,
                "position_y_lateral_m": -0.4 if is_metric else None,
                "non_metric_bev_x": None if is_metric else 18.5,
                "non_metric_bev_y": None if is_metric else -0.4,
                "estimated_footprint_lwh_m": [4.4, 1.85, 1.5],
                "covariance_or_error_bounds": {"sigma_x_m": 0.9, "sigma_y_m": 0.25, "bound_x_m": 1.76, "bound_y_m": 0.49},
                "history_xy": [[22.0, -0.5], [20.2, -0.45], [18.5, -0.4]],
            },
            {
                "object_id": "trk_2",
                "source_track_id": 2,
                "canonical_class": "cyclist",
                "observation_status": "predicted",
                "position_x_forward_m": 12.0 if is_metric else None,
                "position_y_lateral_m": 3.2 if is_metric else None,
                "non_metric_bev_x": None if is_metric else 12.0,
                "non_metric_bev_y": None if is_metric else 3.2,
                "estimated_footprint_lwh_m": [1.8, 0.75, 1.65],
                "covariance_or_error_bounds": {"sigma_x_m": 0.7, "sigma_y_m": 0.2, "bound_x_m": 1.37, "bound_y_m": 0.39},
                "history_xy": [[13.2, 3.1], [12.0, 3.2]],
            },
        ],
        "image_plane_only_objects": [
            {"object_id": "tl_1", "canonical_class": "traffic_light", "position_x_forward_m": None, "position_y_lateral_m": None}
        ],
        "suppressed_ego_detections": [{"item_id": "det_0", "suppressed": True, "reason_code": "suppressed_ego_hood_roi_and_my_car"}],
    }


def test_budget_tracker_and_safe_subpath(tmp_path: Path) -> None:
    import zipfile

    with pytest.raises(ValueError):
        BudgetTracker(max_bytes=DOWNLOAD_BUDGET_BYTES + 1)
    bt = BudgetTracker(max_bytes=1000)
    bt.reserve(600)
    assert bt.remaining_bytes() == 400
    with pytest.raises(RuntimeError):
        bt.reserve(500)
    bt.release(600)
    bt.commit_downloaded(400)
    bt.commit_reused(300)
    s = bt.summary()
    assert s["within_budget"] is True
    assert s["combined_phase03_bytes"] == 700
    assert safe_subpath(tmp_path, "sub/file.txt") == (tmp_path / "sub/file.txt").resolve()
    with pytest.raises(ValueError):
        safe_subpath(tmp_path, "../escape.txt")
    with pytest.raises(ValueError):
        safe_phase03_dest(tmp_path / "outside.zip")

    # Empty manifest must fail offline verification
    empty_m = tmp_path / "empty_manifest.json"
    empty_m.write_text(json.dumps({"artifacts": []}), encoding="utf-8")
    with pytest.raises(RuntimeError):
        verify_only_offline(empty_m)

    # Zip extraction expansion-byte limit enforcement
    zpath = tmp_path / "test.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("a.txt", b"x" * 200)
    with pytest.raises(RuntimeError):
        safe_extract_zip(zpath, tmp_path / "out", max_bytes=100)


def test_phase03_offline_verify_and_frozen_checkpoint() -> None:
    ckpt = REPO_ROOT / PHASE01_CHECKPOINT_REL
    assert ckpt.is_file()
    assert sha256_file(ckpt) == PHASE01_EXPECTED_SHA256

    manifest_path = REPO_ROOT / "reports/assets/phase03/data_provenance_manifest.json"
    if manifest_path.is_file():
        res = verify_only_offline(manifest_path)
        assert res["mode"] == "read_only_offline_verify"
        assert res["phase01_checkpoint_verified"] is True
        assert res["within_budget"] is True
        assert res["verified_bytes"] <= DOWNLOAD_BUDGET_BYTES
        assert res["manifests_modified"] is False

    lic_path = REPO_ROOT / "reports/assets/phase03/license_inventory.json"
    if lic_path.is_file():
        lic = json.loads(lic_path.read_text(encoding="utf-8"))
        assert lic["code_licenses"]["gpl_agpl_dependencies_detected"] == 0
        assert "NON_COMMERCIAL_RESEARCH_ONLY" in lic["dataset_and_media_licenses"]["kitti_tracking_and_raw_calib_labels_oxts_and_sequences"]["restriction"]


def test_bev_2d_modes_toggles_and_side_by_side() -> None:
    renderer = ScientificBEVRenderer(bev_size_wh=(420, 560))
    # Verify coordinate orientation: +x forward -> smaller pixel y; +y left -> smaller pixel x
    p_near = renderer.xy_to_px(5.0, 0.0)
    p_far = renderer.xy_to_px(30.0, 0.0)
    p_left = renderer.xy_to_px(15.0, 5.0)
    p_right = renderer.xy_to_px(15.0, -5.0)
    assert p_far[1] < p_near[1]
    assert p_left[0] < p_right[0]

    gt = [{"x_forward_m": 18.0, "y_lateral_m": -0.3}]
    road_mask = np.zeros((250, 120), dtype=bool)
    road_mask[40:220, 40:80] = True

    img_metric = renderer.render_bev(_sample_scene("metric_estimated", "verified"), bev_road_mask=road_mask, ground_truth_objects=gt, stamp=True)
    img_nonmetric = renderer.render_bev(_sample_scene("non_metric", "estimated"), stamp=False)
    img_missing = renderer.render_bev(_sample_scene("image_plane_only", "missing"), stamp=False)
    img_minimal = renderer.render_bev(
        _sample_scene("metric_estimated", "verified"),
        toggles=BEVOverlayToggles(show_grid=False, show_fov=False, show_road_region=False, show_uncertainty=False, show_labels=False),
        stamp=False,
    )

    assert img_metric.dtype == np.uint8 and img_metric.shape[1] == 420 and img_metric.shape[0] > 560
    assert img_nonmetric.shape == (560, 420, 3)
    assert img_missing.shape == (560, 420, 3)
    assert not np.array_equal(img_nonmetric, img_missing)
    assert not np.array_equal(img_minimal, renderer.render_bev(_sample_scene("metric_estimated", "verified"), stamp=False))

    cam_rgb = np.full((375, 1242, 3), 64, dtype=np.uint8)
    sbs = renderer.render_side_by_side(cam_rgb, _sample_scene("metric_estimated", "verified"), bev_road_mask=road_mask, stamp=True)
    assert sbs.dtype == np.uint8 and sbs.ndim == 3 and sbs.shape[1] > 420 and sbs.shape[0] > 560


def test_spatial_2p5d_modes_and_html_viewer() -> None:
    r_persp = Spatial2p5DRenderer(size_wh=(800, 460), camera=Spatial2p5DCamera(mode="perspective"))
    r_ortho = Spatial2p5DRenderer(size_wh=(800, 460), camera=Spatial2p5DCamera(mode="orthographic"))
    with pytest.raises(ValueError):
        Spatial2p5DCamera(mode="fisheye")

    sc_m = _sample_scene("metric_estimated", "verified")
    sc_nm = _sample_scene("non_metric", "estimated")
    sc_miss = _sample_scene("image_plane_only", "missing")

    f_persp = r_persp.render(sc_m, ground_truth_objects=[{"x_forward_m": 18.0, "y_lateral_m": -0.3}], stamp=True)
    f_ortho = r_ortho.render(sc_m, stamp=False)
    f_nm = r_persp.render(sc_nm, stamp=False)
    f_miss = r_persp.render(sc_miss, stamp=False)

    assert f_persp.dtype == np.uint8 and f_persp.shape[1] == 800 and f_persp.shape[0] > 460
    assert f_ortho.shape == (460, 800, 3)
    assert f_nm.shape == (460, 800, 3)
    assert f_miss.shape == (460, 800, 3)
    assert not np.array_equal(f_ortho, f_nm)
    assert not np.array_equal(f_nm, f_miss)

    viewer_html = REPO_ROOT / "visualization/viewer_2p5d.html"
    assert viewer_html.is_file()
    html_text = viewer_html.read_text(encoding="utf-8")
    assert "EXPERIMENTAL OFFLINE PERCEPTION" in html_text
    assert "BEVSceneFrame" in html_text
    # R-302 #1/#4/#17 regression guards: zero innerHTML XSS sinks, UI cleared on fallback, contradictory modes blocked
    assert "innerHTML" not in html_text
    assert "replaceChildren" in html_text
    assert "textContent" in html_text

    # Contradictory (metric_estimated + estimated) raw mapping must downgrade to IMAGE_PLANE_ONLY in both renderers
    contradictory = _sample_scene("metric_estimated", "estimated")
    assert np.array_equal(
        r_persp.render(contradictory, stamp=False),
        r_persp.render(_sample_scene("image_plane_only", "estimated"), stamp=False),
    )
    bev_r = ScientificBEVRenderer(bev_size_wh=(420, 560))
    assert np.array_equal(
        bev_r.render_bev(contradictory, stamp=False),
        bev_r.render_bev(_sample_scene("image_plane_only", "estimated"), stamp=False),
    )
