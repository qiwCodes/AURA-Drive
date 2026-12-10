"""Fast CPU-only acceptance tests for Phase 07 workstreams D, E and F."""

from dataclasses import replace
from math import cos, hypot, sin, tan

import numpy as np
import pytest

from simulation.sensors.virtual_camera import GroundTruthObjectAnnotation, VirtualCameraConfig
from src.contracts.perception import BoundingBoxXYXY, Detection, ObservationStatus, TrackLifecycleState, TrackState
from src.contracts.planning import RouteIntent, SimEgoState, SimObstacleObservation, SpatialEvidenceState, STATE_TO_CODE
from src.fusion.ego_motion import EgoMotionDelta, EgoMotionSource
from src.fusion.localization import SpatialLocalizer
from src.fusion.localization_v7 import (
    LocalizationV7Config, LocalizationV7Method, SpatialLocalizerV7, TemporalObjectLocalizerV7,
    evaluate_localization_errors,
)
from src.fusion.temporal_road_memory import (
    MemoryEgoMotionProvenance, TemporalRoadCellState as Cell, TemporalRoadMemoryConfig, TemporalRoadMemoryMap,
    evaluate_memory_against_gt_masks, extract_conservative_road_polygon_xy,
)
from src.geometry import RigidTransform, project_vehicle_to_image
from src.perception.robustness_v7 import (
    PerceptionRobustnessConfig, RobustDetectionFilterV7, preprocess_rgb_for_robust_detection,
    recover_hallucinated_my_car_segmentation,
)
from src.planning.occupancy import OccupancyGrid2D
from src.planning.scene_adapter import Phase03SceneAdapter, SyntheticBEVSimulatorSession


_HW = (480, 640)


def _motion(dx=0.0, dy=0.0, yaw=0.0, dt=0.1, source=EgoMotionSource.VISUAL_ODOMETRY_ESTIMATED):
    c, s = cos(yaw), sin(yaw)
    rotation = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    return EgoMotionDelta(
        source, False, True, True, dt_sec=dt, dx_forward_m=dx, dy_lateral_m=dy, dyaw_rad=yaw,
        T_curr_from_prev_vehicle=RigidTransform(rotation, -(rotation @ [dx, dy, 0.0])),
    )


def _area(cfg, x_min, x_max, y_min=-2.0, y_max=2.0):
    xs = cfg.x_centers()[:, None]
    ys = cfg.y_max_m - (np.arange(cfg.shape[1]) + 0.5) * cfg.resolution_m
    return (xs >= x_min) & (xs <= x_max) & (ys >= y_min) & (ys <= y_max)


def _planner_raster(snapshot, **options):
    polygon = extract_conservative_road_polygon_xy(snapshot, **options)
    grid = OccupancyGrid2D()
    grid.fill_polygon(polygon, SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD)
    assert not np.any(grid.grid == STATE_TO_CODE[SpatialEvidenceState.KNOWN_FREE_SIMULATION])
    return grid.grid == STATE_TO_CODE[SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD]


def test_memory_warps_camera_road_into_blind_zone_as_historical_only():
    memory = TemporalRoadMemoryMap()
    cfg = memory.config
    assert cfg.shape == OccupancyGrid2D().grid.shape
    assert [state.name for state in Cell] == [
        "UNKNOWN", "CURRENT_OBSERVED_ROAD", "HISTORICAL_OBSERVED_ROAD", "OCCLUDED", "OCCUPIED", "STALE", "CONTRADICTED",
    ]
    assert [state.value for state in Cell] == list(range(7))

    initial = _area(cfg, 6, 12, -1.9, 1.9)
    visible = _area(cfg, 4.5, 20, -14, 14)
    first = memory.update(
        0, 0.0, current_road_polygon_xy=[(6, -1.9), (12, -1.9), (12, 1.9), (6, 1.9)],
        current_visible_fov_mask_bev=visible,
    )
    assert np.array_equal(first.state_grid == Cell.CURRENT_OBSERVED_ROAD, initial)
    assert np.all(first.state_grid[~initial] == Cell.UNKNOWN)
    assert first.state_grid.flags.writeable is False
    assert np.all(first.observation_count_grid[initial] == 1)

    ideal = _motion(dx=4.0, source=EgoMotionSource.SYNTHETIC_GROUND_TRUTH)
    second = memory.update(1, 0.1, current_road_mask_bev=initial, ego_motion=ideal)
    historical = _area(cfg, 2, 8, -1.9, 1.9) & ~initial
    assert np.array_equal(second.state_grid == Cell.HISTORICAL_OBSERVED_ROAD, historical)
    assert np.all(second.obs_timestamp_grid[historical] == 0)
    assert np.all(second.age_sec_grid[historical] == 0.1)
    assert np.all(second.spatial_sigma_m_grid[historical] == first.spatial_sigma_m_grid[initial][0])
    assert np.all(second.observation_count_grid[initial & _area(cfg, 2, 8, -1.9, 1.9)] == 2)
    assert second.ego_motion_provenance == MemoryEgoMotionProvenance.IDEAL_POSE_ASSISTED
    assert "Autonomous neural localization is outside" in second.ego_motion_provenance_label

    eligible = initial | historical
    planner_mask = _planner_raster(second)
    blind = historical & (cfg.x_centers()[:, None] < 4.5)
    assert blind.any() and planner_mask[blind].all()
    assert not (planner_mask & ~eligible).any()
    assert not _planner_raster(second, include_historical_near_field=False)[historical].any()
    scores = evaluate_memory_against_gt_masks(second, eligible, np.zeros(cfg.shape, dtype=bool))
    assert scores["near_field_coverage_ratio"] == 1
    assert scores["mean_historical_age_sec"] == pytest.approx(0.1)
    assert scores["false_free_rate"] == 0
    assert np.array_equal(first.state_grid == Cell.CURRENT_OBSERVED_ROAD, initial)

    sealed = SyntheticBEVSimulatorSession("test", "memory", "sim-bev").emit_synthetic_scene(
        frame_id=1, timestamp_sec=0.1, road_polygon_xy=memory.extract_conservative_road_polygon_xy(second),
    )
    context = Phase03SceneAdapter().adapt_simulated_bev_scene(
        sealed, ego_state=SimEgoState(4, 0, 0, 0, 0, 0, 0.1),
        route_intent=RouteIntent("straight", ((0, 0), (55, 0)), 5.0, 2.0),
    )
    states = context.occupancy_evidence.state_grid
    assert np.all(states[blind] == STATE_TO_CODE[SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD])
    assert not np.any(states == STATE_TO_CODE[SpatialEvidenceState.KNOWN_FREE_SIMULATION])
    assert not context.provenance["contains_ground_truth"]
    assert second.summary()["state_counts"]["HISTORICAL_OBSERVED_ROAD"] == int(historical.sum())


def test_memory_contradiction_and_turning_obstacle_exclude_road_and_holes():
    memory = TemporalRoadMemoryMap()
    cfg = memory.config
    road = _area(cfg, 2, 8, -4, 4)
    visible = _area(cfg, 4.5, 20, -14, 14)
    contradiction = _area(cfg, 5, 6, 2.5, 3.5)
    out_of_fov = _area(cfg, 2.5, 3.5, 2.5, 3.5)
    previous_obstacle = SimObstacleObservation("moving", "car", 4.0, -7.0, 1.4, 1.0, 0.0)
    memory.update(0, 0.0, current_road_mask_bev=road, obstacles_ego_local=[previous_obstacle])
    obstacle = replace(previous_obstacle, y_m=0.0, yaw_rad=0.25, bound_x_m=0.3, sigma_y_m=0.15)
    direct_road = _area(cfg, 7, 8, -4, 4) | contradiction
    result = memory.update(
        1, 0.1, ego_motion=_motion(), current_road_mask_bev=direct_road,
        current_visible_fov_mask_bev=visible, current_non_road_mask_bev=contradiction | out_of_fov,
        obstacles_ego_local=[obstacle],
    )
    occupied = result.state_grid == Cell.OCCUPIED
    occluded = result.state_grid == Cell.OCCLUDED
    assert np.all(result.state_grid[contradiction] == Cell.CONTRADICTED)
    assert np.all(result.state_grid[out_of_fov] == Cell.HISTORICAL_OBSERVED_ROAD)
    assert occupied[_area(cfg, 3.9, 4.1, -0.3, 0.3)].all()
    assert occluded[_area(cfg, 6.3, 7.7, -0.3, 0.3)].all()
    assert result.contradiction_invalidations == int(contradiction.sum())
    assert result.occlusion_invalidations > 0
    pred = _planner_raster(result)
    assert pred.any()
    assert not np.any(pred & (~road | occupied | occluded | contradiction))
    assert not np.any(pred & (result.state_grid == Cell.UNKNOWN))
    scores = evaluate_memory_against_gt_masks(result, road & ~(occupied | occluded | contradiction), occupied)
    assert scores["false_free_rate"] == scores["false_free_on_occupied_cells"] == scores["occupancy_error_cells"] == 0
    later = memory.update(2, 0.2, ego_motion=_motion())
    assert np.all(later.state_grid[contradiction | occupied] == Cell.UNKNOWN)


def test_memory_accumulates_pose_error_and_expires_road():
    cfg = TemporalRoadMemoryConfig(max_memory_age_sec=0.25, ego_motion_provenance=MemoryEgoMotionProvenance.NOISY_ODOMETRY)
    memory = TemporalRoadMemoryMap(cfg)
    road = _area(cfg, 5, 8)
    memory.update(0, 0.0, current_road_mask_bev=road)
    for frame in (1, 2, 3):
        result = memory.update(frame, frame / 10, ego_motion=_motion(), pose_sigma_xy_step_m=0.06)
    assert np.all(result.state_grid[road] == Cell.STALE)
    assert np.allclose(result.age_sec_grid[road], 0.3)
    assert np.allclose(result.spatial_sigma_m_grid[road], hypot(0.1, 0.06, 0.06, 0.06))
    assert result.ego_motion_provenance == MemoryEgoMotionProvenance.NOISY_ODOMETRY
    assert result.pose_sigma_xy_step_m == 0.06
    assert extract_conservative_road_polygon_xy(result) == []

    memory.update(4, 0.4, current_road_mask_bev=road, ego_motion=_motion())
    uncertain = memory.update(5, 0.5, ego_motion=_motion(), pose_sigma_xy_step_m=0.61)
    assert np.all(uncertain.state_grid[road] == Cell.STALE)
    assert "pose_uncertainty_exceeded" in uncertain.warnings
    assert not _planner_raster(uncertain).any()


def test_memory_yaw_error_grows_with_range_and_expires_when_accumulated():
    memory = TemporalRoadMemoryMap(TemporalRoadMemoryConfig(max_pose_sigma_xy_m=4.0))
    cfg = memory.config
    road = _area(cfg, 2, 12)
    memory.update(0, 0.0, current_road_mask_bev=road)
    first = memory.update(1, 0.1, ego_motion=_motion(), pose_sigma_yaw_step_rad=0.06)
    radius = np.hypot(cfg.x_centers()[:, None], cfg.y_max_m - (np.arange(cfg.shape[1]) + 0.5) * cfg.resolution_m)
    np.testing.assert_allclose(first.spatial_sigma_m_grid[road], np.hypot(0.1, radius[road] * 0.06))
    second = memory.update(2, 0.2, ego_motion=_motion(), pose_sigma_yaw_step_rad=0.06)
    assert np.all(second.state_grid[road] == Cell.STALE)


@pytest.mark.parametrize(("time", "motion", "pose_age", "warning", "discontinuity"), [
    (0.1, _motion(dx=15), 0.0, "ego_motion_jump_discontinuity", True),
    (0.1, _motion(yaw=0.6), 0.0, "ego_motion_jump_discontinuity", True),
    (0.1, _motion(), 0.30, "stale_ego_pose", False),
    (0.0, _motion(), 0.0, "timestamp_discontinuity", True),
    (0.8, _motion(dt=0.8), 0.0, "timestamp_discontinuity", True),
    (0.1, None, 0.0, "ego_motion_unavailable_or_non_metric", False),
    (0.1, EgoMotionDelta(EgoMotionSource.IMAGE_OPTICAL_FLOW_NON_METRIC, False, False, True,
                         scale_ambiguous=True), 0.0, "ego_motion_unavailable_or_non_metric", False),
])
def test_memory_fail_closed_on_invalid_pose(time, motion, pose_age, warning, discontinuity):
    memory = TemporalRoadMemoryMap()
    road = _area(memory.config, 5, 8)
    memory.update(0, 0.0, current_road_mask_bev=road)
    current = _area(memory.config, 9, 11)
    cleared = memory.update(1, time, ego_motion=motion, pose_age_sec=pose_age, current_road_mask_bev=current)
    assert np.all(cleared.state_grid[road] == Cell.UNKNOWN)
    assert np.all(cleared.state_grid[current] == Cell.CURRENT_OBSERVED_ROAD)
    assert cleared.warnings == (warning,)
    assert cleared.discontinuity is discontinuity
    assert memory.history[-1].warnings == cleared.warnings


def test_memory_history_is_bounded_and_rejects_oracle_obstacle_geometry():
    cfg = TemporalRoadMemoryConfig(max_history_frames=7, ego_motion_provenance=MemoryEgoMotionProvenance.UNAVAILABLE)
    memory = TemporalRoadMemoryMap(cfg)
    road = _area(cfg, 6, 8)
    memory.update(0, 0.0, current_road_mask_bev=road)
    for frame in range(1, 201):
        sample = memory.update(frame, frame / 10, ego_motion=_motion())
        assert not np.any(sample.state_grid == Cell.HISTORICAL_OBSERVED_ROAD)
    assert memory.history.maxlen == len(memory.history) == 7
    assert [entry.frame_id for entry in memory.history] == list(range(194, 201))
    oracle = SimObstacleObservation("oracle", "car", 5.0, 0.0, 2.0, 1.0, 0.0,
                                    provenance={"geometry_source": "simulator_oracle"})
    with pytest.raises(ValueError, match="perception-sourced"):
        memory.update(201, 20.1, obstacles_ego_local=[oracle])
    assert memory.history[-1].frame_id == 200
    memory.reset("stream_switched")
    assert not memory.history
    assert memory.update(0, 0.0).warnings == ("stream_switched",)


def test_hood_recovery_uses_top_two_ids_without_changing_raw_or_real_hood():
    profile = VirtualCameraConfig().to_camera_profile()
    cfg = PerceptionRobustnessConfig()
    raw = np.full((4, 4), 4, dtype=np.uint8)
    raw[0, 0] = 3
    ids = np.array([[[4, 4], [4, 4]], [[0, 1], [4, 3]]], dtype=np.uint8)
    top2 = ids, np.full(ids.shape, 0.5, dtype=np.float32)

    preserved, stats = recover_hallucinated_my_car_segmentation(raw, top2, replace(profile, has_visible_ego_hood=True), cfg)
    assert np.array_equal(raw, preserved) and not np.shares_memory(raw, preserved)
    assert stats["raw_my_car_ratio"] == stats["corrected_my_car_ratio"] == 15 / 16
    corrected, stats = recover_hallucinated_my_car_segmentation(raw, top2, profile, cfg)
    np.testing.assert_array_equal(corrected, [[3, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]])
    assert stats == {
        "raw_my_car_ratio": 15 / 16, "corrected_my_car_ratio": 0, "recovered_to_road_ratio": 3 / 16,
        "recovered_to_lane_ratio": 4 / 16, "recovered_to_undrivable_ratio": 4 / 16,
        "recovered_to_movable_ratio": 4 / 16,
    }
    fallback, stats = recover_hallucinated_my_car_segmentation(raw, None, profile, cfg)
    assert np.all(fallback[raw == 4] == 2)
    assert stats["recovered_to_road_ratio"] == 0 and np.count_nonzero(raw == 4) == 15


def test_dusk_gate_uses_lower_half_rgb_and_preserves_daylight_and_glare():
    dark = np.full((64, 96, 3), 39, dtype=np.uint8)
    dark[:32] = 240
    cfg = PerceptionRobustnessConfig()
    enhanced, metadata = preprocess_rgb_for_robust_detection(dark, cfg)
    assert metadata["applied"] and metadata["reason"] == "low_light_dusk_enhancement"
    assert metadata["mean_luma_after"] > metadata["mean_luma_before"] == 39
    assert enhanced.dtype == np.uint8 and not np.shares_memory(enhanced, dark)
    assert np.all(dark[32:] == 39)
    for brightness in (78, 190):
        bright = np.full(dark.shape, brightness, dtype=np.uint8)
        if brightness == 190:
            bright[32:50, :30] = 255
        same, stats = preprocess_rgb_for_robust_detection(bright, cfg)
        assert same is bright and not stats["applied"]
        assert stats["mean_luma_before"] == stats["mean_luma_after"]
    assert stats["lower_highlight_fraction"] > 0


def _det(class_name, coords, confidence=0.9, frame=0):
    return Detection(frame, frame / 10, BoundingBoxXYXY(*coords), class_name, 0, class_name, confidence, "cpu_fixture")


def test_calibrated_horizon_filters_only_ground_classes_above_entire_box():
    config = VirtualCameraConfig()
    profile = config.to_camera_profile()
    horizon = config.cy_px - config.fy_px * tan(config.pitch_rad)
    same_sky_box = (20, 60, 60, 100)
    raw = [
        _det("car", same_sky_box), _det("traffic_light", same_sky_box, 0.1),
        _det("stop_sign", same_sky_box, 0.1), _det("car", (220, 230, 280, 290)),
        _det("person", (300, 150, 320, horizon - 4)),
    ]
    result = RobustDetectionFilterV7().filter_detections(raw, profile, _HW, frame_id=0, timestamp=0.0)
    far_uv, valid, _ = project_vehicle_to_image([1e4, 0, 0], profile)
    assert valid and result.horizon_row_px == pytest.approx(far_uv[1], abs=0.1)
    assert result.horizon_row_px == pytest.approx(horizon)
    assert [record.reason_code for record in result.suppressed_records] == ["above_calibrated_horizon_sky_fp"]
    assert [det.canonical_class for det in result.kept_detections] == ["traffic_light", "stop_sign", "car", "person"]
    assert all(before is after for before, after in zip(raw, result.raw_detections, strict=True))
    assert result.suppressed_records[0].confidence == raw[0].confidence == 0.9
    assert 0.5 < result.suppressed_records[0].calibrated_confidence < 0.9
    assert result.summary()["suppressed_records"][0]["reason_code"] == "above_calibrated_horizon_sky_fp"


def test_cross_class_vehicle_nms_keeps_adjacent_and_same_class_boxes():
    profile = VirtualCameraConfig().to_camera_profile()
    raw = [
        _det("car", (100, 230, 160, 290), 0.85), _det("truck", (103, 232, 159, 291), 0.65),
        _det("truck", (165, 232, 225, 291), 0.75), _det("car", (99, 230, 157, 289), 0.7),
    ]
    result = RobustDetectionFilterV7().filter_detections(raw, profile, _HW, frame_id=0, timestamp=0.0)
    assert [obj.bbox for obj in result.kept_detections] == [raw[i].bbox for i in (0, 2, 3)]
    assert [obj.confidence for obj in result.kept_detections] == [0.85, 0.75, 0.7]
    assert result.suppressed_records[0].raw_index == 1
    assert result.suppressed_records[0].reason_code == "cross_class_vehicle_nms_duplicate"
    assert result.summary_counts == {"raw": 4, "kept": 3, "suppressed": 1, "cross_class_vehicle_nms_duplicate": 1}


def test_temporal_confirmation_counts_distinct_frames_and_resets_per_stream():
    profile = VirtualCameraConfig().to_camera_profile()
    filter_v7 = RobustDetectionFilterV7()
    filter_v7.reset("stream-a")
    candidate = _det("car", (100, 235, 145, 280), 0.26)
    raw = [
        candidate, _det("person", (160, 225, 180, 290), 0.2), _det("car", (220, 240, 247, 285), 0.58),
        _det("bus", (290, 290, 360, 355), 0.21), _det("truck", (390, 230, 445, 270), 0.22),
    ]
    first = filter_v7.filter_detections(raw, profile, _HW, frame_id=0, timestamp=0.0)
    assert [obj.bbox for obj in first.kept_detections] == [raw[i].bbox for i in (1, 2, 3)]
    assert {record.reason_code for record in first.suppressed_records} == {"unconfirmed_single_frame_low_conf"}
    next_detection = replace(candidate, frame_id=1, timestamp=0.1)
    second = filter_v7.filter_detections(
        [next_detection, next_detection], profile, _HW, frame_id=1, timestamp=0.1,
    )
    assert len(second.kept_detections) == len(second.suppressed_records) == 1
    assert second.kept_detections[0].confidence == candidate.confidence
    assert not hasattr(candidate, "calibrated_confidence")
    gap = filter_v7.filter_detections([candidate], profile, _HW, frame_id=4, timestamp=0.4)
    assert not gap.kept_detections
    filter_v7.reset("stream-b")
    restarted = filter_v7.filter_detections([candidate], profile, _HW, frame_id=5, timestamp=0.5)
    assert not restarted.kept_detections


def _car_detection(profile, contact_x=22.75, contact_y=0.0, frame=0):
    (u, v), valid, _ = project_vehicle_to_image([contact_x, contact_y, 0.0], profile)
    (_, top), top_valid, _ = project_vehicle_to_image([contact_x, contact_y, 1.5], profile)
    assert valid and top_valid
    return _det("car", (u - 20, top, u + 20, v), frame=frame)


def _gt_for(detection, x, y):
    return GroundTruthObjectAnnotation("actor", detection.canonical_class, detection.bbox.as_tuple(), x, y, x, y,
                                       0.0, x, 1, 1, 1.0)


def test_localization_pinhole_parity_rear_face_offset_and_evaluation_coverage():
    profile = VirtualCameraConfig().to_camera_profile()
    detection = _car_detection(profile)
    old_uv, _, _ = SpatialLocalizer().estimate_contact_point(detection.bbox, _HW)
    results = {}
    for method in (LocalizationV7Method.BASELINE_ROBUST_LOWER, LocalizationV7Method.EXACT_BOTTOM_CONTACT,
                   LocalizationV7Method.REAR_FACE_CENTER_COMPENSATED):
        results[method] = SpatialLocalizerV7(LocalizationV7Config(method=method)).localize_object(
            detection, profile, _HW, relative_depth=0.83,
        )
    baseline, bottom, compensated = results.values()
    assert baseline.contact_uv == old_uv
    assert baseline.position_x_forward_m == pytest.approx(23.1910211)
    assert baseline.center_offset_applied_m == bottom.center_offset_applied_m == 0.0
    assert bottom.contact_x_m == bottom.position_x_forward_m == pytest.approx(22.75)
    assert compensated.contact_x_m == pytest.approx(22.75)
    assert compensated.center_offset_applied_m == 2.25
    assert abs(compensated.position_x_forward_m - 25) < 0.35
    assert compensated.assumption == "class_prior_half_length_along_ray"
    assert compensated.sigma_x_prior_m == pytest.approx(2.25 * 0.25)
    assert compensated.sigma_x_m > bottom.sigma_x_m
    assert compensated.bound_x_95_m == pytest.approx(1.96 * compensated.sigma_x_m)
    assert compensated.bound_y_95_m == pytest.approx(1.96 * compensated.sigma_y_m)
    assert compensated.pitch_sensitivity_m_per_deg > 0
    assert all(result.relative_depth_non_metric_cue == 0.83 and not result.depth_is_metric for result in results.values())

    sky = _det("car", (20, 50, 70, 95))
    unresolved = SpatialLocalizerV7().localize_object(sky, profile, _HW)
    assert unresolved.position_validity == "above_horizon" and unresolved.is_unresolved
    assert unresolved.position_x_forward_m is None and not unresolved.depth_is_metric
    scores = evaluate_localization_errors([baseline, unresolved], [_gt_for(detection, 25, 0), _gt_for(sky, 52, 1)])
    assert scores["total_matched_gt"] == 2 and scores["resolved_count"] == scores["unresolved_count"] == 1
    assert scores["coverage_ratio"] == 0.5
    assert scores["signed_longitudinal_bias_m"] == pytest.approx(-1.8089789)
    assert scores["mean_abs_longitudinal_error_m"] == scores["mean_euclidean_error_m"]
    assert scores["signed_lateral_bias_m"] == scores["mean_abs_lateral_error_m"] == pytest.approx(0)
    assert scores["distance_binned_errors"]["15-30m"]["resolved_count"] == 1
    assert scores["distance_binned_errors"][">50m"]["unresolved_count"] == 1

    centered = evaluate_localization_errors([compensated], [_gt_for(detection, 25, -0.1)])
    assert centered["coverage_ratio"] == centered["calibration_within_1sigma_rate"] == 1
    assert centered["calibration_within_95pct_rate"] == 1
    assert centered["signed_lateral_bias_m"] == pytest.approx(0.1)
    assert centered["signed_longitudinal_bias_m"] == pytest.approx(0)


def test_localization_seg_contact_requires_road_and_nonmetric_depth_never_resolves():
    profile = VirtualCameraConfig().to_camera_profile()
    detection = _car_detection(profile, contact_y=-2)
    localizer = SpatialLocalizerV7(LocalizationV7Config(method=LocalizationV7Method.SEG_CONTACT_CENTER_COMPENSATED))
    seg = np.full(_HW, 2, dtype=np.uint8)
    row, col = int(detection.bbox.y2) - 1, int(detection.bbox.center[0])
    seg[row - 3:row + 1, col - 2:col + 3] = 3
    unsupported = localizer.localize_object(detection, profile, _HW, seg_mask=seg)
    assert unsupported.method == LocalizationV7Method.REAR_FACE_CENTER_COMPENSATED
    seg[row + 1, col - 2:col + 3] = 0
    supported = localizer.localize_object(detection, profile, _HW, seg_mask=seg)
    assert supported.method == LocalizationV7Method.SEG_CONTACT_CENTER_COMPENSATED
    assert supported.contact_uv == (col, row)
    assert not supported.is_unresolved and supported.position_y_lateral_m < supported.contact_y_m
    without_metric_camera = localizer.localize_object(
        detection, replace(profile, spatial_mode_capability="non_metric"), _HW, relative_depth=100.0,
    )
    assert without_metric_camera.is_unresolved and not without_metric_camera.depth_is_metric
    assert without_metric_camera.relative_depth_non_metric_cue == 100.0
    occluded = localizer.localize_object(detection, profile, _HW, contact_occluded=True)
    assert occluded.is_unresolved and occluded.position_validity == "occluded_ground_contact"
    clipped = replace(detection, bbox=BoundingBoxXYXY(40, 430, 90, 480))
    assert localizer.localize_object(clipped, profile, _HW).is_unresolved


def _track(detection, stream="route-a", track_id=11):
    return TrackState(
        track_id, stream, detection.canonical_class, detection.bbox, detection.confidence, 0.0, detection.timestamp,
        0, detection.frame_id, detection.frame_id + 1, detection.frame_id + 1, 0,
        TrackLifecycleState.CONFIRMED, ObservationStatus.OBSERVED,
    )


def test_temporal_localization_reduces_jitter_with_ego_motion_and_resets():
    profile = VirtualCameraConfig().to_camera_profile()
    localizer = SpatialLocalizerV7()
    raw_errors, smoothed_errors = [], []
    for frame in range(30):
        expected = 25 - 0.2 * frame
        jitter = (-1) ** frame * 0.8
        item = _track(_car_detection(profile, expected - 2.25 + jitter, frame=frame))
        raw = localizer.localize_object(item, profile, _HW)
        [smoothed] = localizer.localize_batch(
            [item], profile, _HW, stream_id=item.stream_id, timestamp=frame / 10, ego_motion=_motion(dx=0.2),
        )
        raw_errors.append(raw.position_x_forward_m - expected)
        smoothed_errors.append(smoothed.position_x_forward_m - expected)
        assert smoothed.temporal_smoothing_applied == (frame > 0)
        assert not smoothed.depth_is_metric
    assert np.std(smoothed_errors[2:]) < 0.5 * np.std(raw_errors[2:])
    assert abs(np.mean(smoothed_errors[2:])) < 0.05

    temporal = TemporalObjectLocalizerV7()
    temporal.reset("one")
    before = localizer.localize(_track(_car_detection(profile)), profile, _HW, frame_id=0, timestamp=0.0)
    assert before.object_id == "track:11" and before.estimated_footprint_lwh_m[0] == 4.5
    after = replace(before, position_x_forward_m=30.0)
    temporal.smooth([before], timestamp=0.0)
    temporal.update([], stream_id="one", timestamp=0.1, ego_motion=_motion(dx=1))
    [continued] = temporal.update([after], stream_id="one", timestamp=0.2, ego_motion=_motion(dx=1))
    assert continued.position_x_forward_m == pytest.approx(0.45 * 30 + 0.55 * 23)
    [gap] = temporal.update([after], stream_id="one", timestamp=1.0, ego_motion=_motion(dt=0.8))
    assert gap is after
    [switched] = temporal.update([before], stream_id="two", timestamp=1.1, ego_motion=_motion())
    assert switched is before
    ideal = _motion(source=EgoMotionSource.SYNTHETIC_GROUND_TRUTH)
    [gt_refused] = temporal.update([after], stream_id="two", timestamp=1.2, ego_motion=ideal)
    assert gt_refused is after
    prediction_only = replace(_track(_car_detection(profile)), observation_status=ObservationStatus.PREDICTED)
    assert localizer.localize_object(prediction_only, profile, _HW).is_unresolved
