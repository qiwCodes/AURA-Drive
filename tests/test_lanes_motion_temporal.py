import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pytest

from src.contracts.perception import FramePacket, SegmentationResult, ValidityStatus
from src.fusion.ego_motion import (
    EgoMotionSource,
    EgoPoseRecord,
    OpticalFlowEgoMotionProvider,
    RecordedPoseEgoMotionProvider,
    UnavailableEgoMotionProvider,
    load_comma2k19_global_poses,
    load_kitti_oxts_poses,
    warp_bev_points_2d,
)
from src.fusion.lane_geometry import (
    LaneBoundaryEstimate,
    LaneEvidenceStatus,
    LaneReconstructionConfig,
    LaneReconstructionResult,
    LaneReconstructor,
    LaneTopologyStatus,
)
from src.fusion.temporal_bev import (
    TemporalBEVConfig,
    TemporalBEVStabilizer,
    non_causal_offline_smooth_lane_series,
)
from src.geometry import (
    BEVGridSpec,
    CalibrationStatus,
    CameraIntrinsics,
    CameraProfile,
    IPMTransformer,
    RectificationStatus,
    RigidTransform,
    camera_extrinsics_from_mount,
    project_vehicle_to_image,
    quaternion_wxyz_from_rotation,
    rotation_from_euler_zyx,
)


POSE_ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "phase03"
SYNTHETIC = EgoMotionSource.SYNTHETIC_GROUND_TRUTH
DEVICE_FROM_VEHICLE = np.diag([1, -1, -1])


@pytest.fixture
def pose_dir():
    with TemporaryDirectory(prefix="aura-test-poses-") as directory:
        yield Path(directory)


def _pose(frame_id, time, position, rotation=None):
    transform = RigidTransform(np.eye(3) if rotation is None else rotation, position)
    return EgoPoseRecord(frame_id, time, SYNTHETIC, tuple(position), 0.0, 0.0, 0.0, 0.0, transform)


def _motion(position=(0.0, 0.0, 0.0), *, yaw=0.0, dt=0.1):
    poses = [_pose(0, 0.0, (0, 0, 0)), _pose(1, dt, position, rotation_from_euler_zyx(0, 0, yaw))]
    return RecordedPoseEgoMotionProvider(poses, SYNTHETIC).get_delta(0, 1)


def test_static_ground_landmarks_during_forward_motion_and_constant_yaw():
    landmarks = np.array([[19., 1.2, 0.], [8., -4., 0.], [32., 0.1, 0.]])
    forward = _motion((1.0, 0, 0))
    np.testing.assert_allclose(warp_bev_points_2d(landmarks[:, :2], forward), landmarks[:, :2] - [1, 0], atol=1e-6)
    assert forward.dx_forward_m == 1.0
    assert not forward.is_external_dataset_pose
    serialized = forward.to_dict()
    assert serialized["source"] == "synthetic_ground_truth"
    assert serialized["T_curr_from_prev_vehicle"][0][3] == -1.0
    json.dumps(serialized, allow_nan=False)

    yaw_step, radius = 0.12, 12.0
    poses = []
    for i in range(5):
        heading = i * yaw_step
        position = [radius * np.sin(heading), radius * (1 - np.cos(heading)), 0]
        poses.append(_pose(i, i * 0.1, position, rotation_from_euler_zyx(0, 0, heading)))
    provider = RecordedPoseEgoMotionProvider(poses, SYNTHETIC)
    xy = landmarks[:, :2]
    for i in range(1, len(poses)):
        delta = provider.get_delta(i - 1, i)
        xy = warp_bev_points_2d(xy, delta)
        pose = poses[i].T_world_from_vehicle
        expected = (landmarks - pose.translation) @ pose.rotation
        np.testing.assert_allclose(xy, expected[:, :2], atol=1e-6)
        assert delta.dyaw_rad == pytest.approx(yaw_step)
        assert delta.dx_forward_m == pytest.approx(radius * np.sin(yaw_step))
        assert delta.dy_lateral_m == pytest.approx(radius * (1 - np.cos(yaw_step)))
        assert delta.yaw_rate_rad_s == pytest.approx(yaw_step / 0.1)


def test_full_se3_projection_uses_previous_vehicle_axes_and_lifts_points_to_ground():
    prev_rotation = rotation_from_euler_zyx(0.12, -0.06, 0.75)
    relative_rotation = rotation_from_euler_zyx(-0.08, 0.10, -0.20)
    prev_position = np.array([31.0, -7.0, 10.0])
    displacement = np.array([1.4, -0.25, 0.4])
    curr_position = prev_position + prev_rotation @ displacement
    curr_rotation = prev_rotation @ relative_rotation
    poses = [_pose(4, 1.0, prev_position, prev_rotation), _pose(5, 1.2, curr_position, curr_rotation)]
    delta = RecordedPoseEgoMotionProvider(poses, SYNTHETIC).get_delta(4, 5)
    assert delta.valid and delta.is_metric
    np.testing.assert_allclose([delta.dx_forward_m, delta.dy_lateral_m, delta.dz_up_m], displacement, atol=1e-12)
    np.testing.assert_allclose([delta.droll_rad, delta.dpitch_rad, delta.dyaw_rad], [-0.08, 0.10, -0.20], atol=1e-12)
    prev = np.array([[6.5, -1.2, 0.0], [31.4, 3.0, 0.0]])
    world = prev @ prev_rotation.T + prev_position
    expected = (world - curr_position) @ curr_rotation
    np.testing.assert_allclose(warp_bev_points_2d(prev[:, :2], delta), expected[:, :2], atol=1e-6)


@pytest.mark.parametrize("yaw", [0.0, np.pi / 2], ids=["east", "north"])
def test_synthetic_kitti_oxts_forward_displacement(pose_dir, yaw):
    path = pose_dir / "oxts.txt"
    initial_lat, initial_lon = np.deg2rad([49.0, 8.0])
    radius = 6378137.0 * np.cos(initial_lat)
    fps, vf = 10.0, 8.0
    steps = np.arange(4) * vf / fps
    oxts = np.zeros((4, 30))
    north_m = radius * np.log(np.tan(np.pi / 4 + initial_lat / 2)) + steps * np.sin(yaw)
    oxts[:, 0] = np.rad2deg(2 * np.arctan(np.exp(north_m / radius)) - np.pi / 2)
    oxts[:, 1] = np.rad2deg(initial_lon + steps * np.cos(yaw) / radius)
    oxts[:, 2:9] = [140.0, 0.0, 0.0, yaw, vf * np.sin(yaw), vf * np.cos(yaw), vf]
    np.savetxt(path, oxts)

    poses = load_kitti_oxts_poses(path, fps=fps)
    assert poses[0].position_local_m == (0.0, 0.0, 0.0)
    assert poses[0].speed_mps == vf
    source = EgoMotionSource.RECORDED_POSE_KITTI_OXTS
    delta = RecordedPoseEgoMotionProvider(poses, source).get_delta(1, 2)
    assert delta.source == source and delta.is_external_dataset_pose and delta.valid
    assert delta.dx_forward_m == pytest.approx(vf / fps, abs=1e-8)
    assert delta.dy_lateral_m == pytest.approx(0.0, abs=1e-8)
    assert delta.T_curr_from_prev_vehicle.translation[0] == pytest.approx(-vf / fps, abs=1e-8)


def _comma_arrays():
    first_rotation = rotation_from_euler_zyx(0.2, -0.15, 0.6)
    second_rotation = first_rotation @ rotation_from_euler_zyx(0, 0, 0.12)
    first_position = np.array([-2700000.0, -4300000.0, 3900000.0])
    velocity = first_rotation @ [9.0, -0.6, 0.3]
    positions = np.stack((first_position, first_position + 0.05 * velocity))
    orientations = np.stack([quaternion_wxyz_from_rotation(r @ DEVICE_FROM_VEHICLE) for r in (first_rotation, second_rotation)])
    return {"frame_positions": positions, "frame_orientations": orientations,
            "frame_velocities": np.stack((velocity, velocity)), "frame_times": np.array([100.0, 100.05])}


def _save_comma_arrays(directory, arrays):
    for name, array in arrays.items():
        with (directory / name).open("wb") as handle:
            np.save(handle, array, allow_pickle=False)


def test_synthetic_comma_ecef_and_hamilton_conventions(pose_dir):
    _save_comma_arrays(pose_dir, _comma_arrays())
    poses = load_comma2k19_global_poses(pose_dir)
    source = EgoMotionSource.RECORDED_POSE_COMMA2K19
    np.testing.assert_allclose(poses[0].T_world_from_vehicle.rotation, rotation_from_euler_zyx(0.2, -0.15, 0.6), atol=1e-12)
    delta = RecordedPoseEgoMotionProvider(poses, source).get_delta(0, 1)
    assert delta.source == source and delta.is_metric and delta.is_external_dataset_pose and delta.valid
    assert delta.dx_forward_m == pytest.approx(9.0 * delta.dt_sec, abs=1e-8)
    assert delta.dy_lateral_m == pytest.approx(-0.6 * delta.dt_sec, abs=1e-8)
    assert delta.dz_up_m == pytest.approx(0.3 * delta.dt_sec, abs=1e-8)
    assert delta.dyaw_rad == pytest.approx(0.12, abs=1e-12)


@pytest.mark.parametrize(("name", "bad_values", "message"), [
    ("frame_times", [100.0, 100.0], "strictly increasing"),
    ("frame_times", [100.0, 99.0], "strictly increasing"),
    ("frame_positions", [[0.0, np.nan, 0.0], [0.0, 0.0, 0.0]], "finite"),
    ("frame_orientations", [[2.0, 0.0, 0.0, 0.0]] * 2, "unit Hamilton"),
    ("frame_velocities", [[0.0, 0.0, 0.0]], "matching lengths"),
    ("frame_orientations", [[1.0, 0.0, 0.0]] * 2, "shape"),
])
def test_comma_pose_rejects_invalid_arrays(pose_dir, name, bad_values, message):
    arrays = _comma_arrays()
    arrays[name] = np.asarray(bad_values)
    _save_comma_arrays(pose_dir, arrays)
    with pytest.raises(ValueError, match=message):
        load_comma2k19_global_poses(pose_dir)


def test_kitti_oxts_rejects_bad_rows_and_fps(pose_dir):
    path = pose_dir / "oxts.txt"
    path.write_text("1 2 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="30 values"):
        load_kitti_oxts_poses(path)
    with pytest.raises(ValueError, match="fps"):
        load_kitti_oxts_poses(path, fps=0)
    path.write_text(" ".join(["nan"] + ["0"] * 29), encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        load_kitti_oxts_poses(path)


def test_local_kitti_0014_forward_matches_oxts_velocity_when_available():
    path = POSE_ROOT / "kitti_official" / "oxts" / "training" / "oxts" / "0014.txt"
    if not path.is_file():
        pytest.skip("local KITTI Tracking 0014 OXTS poses unavailable")
    poses = load_kitti_oxts_poses(path)
    oxts = np.loadtxt(path, ndmin=2)
    provider = RecordedPoseEgoMotionProvider(poses, EgoMotionSource.RECORDED_POSE_KITTI_OXTS)
    actual, expected = [], []
    for i in np.flatnonzero(oxts[:-1, 8] >= 3.0):
        delta = provider.get_delta(i, i + 1)
        assert delta.valid and delta.is_metric and delta.is_external_dataset_pose
        actual.append(delta.dx_forward_m)
        expected.append(oxts[i, 8] * delta.dt_sec)
    assert len(poses) == len(oxts) and actual and min(actual) > 0.0
    np.testing.assert_allclose(actual, expected, atol=0.12, rtol=0)
    assert np.median(np.abs(np.asarray(actual) - expected)) < 0.02


def test_local_comma_forward_matches_projected_ecef_velocity_when_available():
    directory = POSE_ROOT / "comma2k19_pose" / "comma2k19_day_highway"
    if not all((directory / file).is_file() for file in _comma_arrays()):
        pytest.skip("local comma2k19 global poses unavailable")
    poses = load_comma2k19_global_poses(directory)
    velocities = np.load(directory / "frame_velocities", allow_pickle=False)
    provider = RecordedPoseEgoMotionProvider(poses, EgoMotionSource.RECORDED_POSE_COMMA2K19)
    assert len(poses) == len(velocities) > 1
    for i in range(len(poses) - 1):
        delta = provider.get_delta(i, i + 1)
        forward = poses[i].T_world_from_vehicle.rotation[:, 0] @ velocities[i]
        assert delta.valid and delta.is_metric and delta.is_external_dataset_pose and delta.dx_forward_m > 0
        assert delta.dx_forward_m == pytest.approx(forward * delta.dt_sec, abs=0.01)


def test_bad_pose_transitions_use_unavailable_and_dont_bridge_intermediate_resets():
    poses = [_pose(0, 0.0, (0, 0, 0)), _pose(1, 0.10, (1, 0, 0)), _pose(2, 0.05, (1.5, 0, 0)),
             _pose(3, 0.20, (2, 0, 0)), _pose(4, 0.30, (300, 0, 0)), _pose(5, 1.50, (300, 0, 0))]
    provider = RecordedPoseEgoMotionProvider(poses, SYNTHETIC)
    assert provider.get_delta(0, 1).valid
    assert provider.get_delta(2, 3).valid
    for pair, reason in [((0, 9), "missing"), ((1, 0), "frame IDs"), ((1, 2), "timestamps"),
                         ((0, 3), "timestamps"), ((3, 4), "jump"), ((4, 5), "gap")]:
        delta = provider.get_delta(*pair)
        assert delta.source == EgoMotionSource.UNAVAILABLE and not delta.valid and not delta.is_metric
        assert reason in delta.reason
        assert delta.dx_forward_m is None and delta.T_curr_from_prev_vehicle is None


def test_unavailable_motion_serializes_missing_scalars_and_holds_bev():
    delta = UnavailableEgoMotionProvider().get_delta()
    payload = delta.to_dict()
    assert payload["source"] == "unavailable"
    assert not delta.valid and not delta.is_metric and not delta.is_external_dataset_pose
    for name in ("dt_sec", "dx_forward_m", "dy_lateral_m", "dz_up_m", "dyaw_rad", "dpitch_rad", "droll_rad",
                 "speed_mps", "yaw_rate_rad_s", "T_curr_from_prev_vehicle", "image_flow_median_dx_px", "image_flow_median_dy_px"):
        assert payload[name] is None
    points = np.array([[4., 2.], [8., -1.]])
    held = warp_bev_points_2d(points, delta)
    np.testing.assert_array_equal(held, points)
    assert not np.shares_memory(held, points)


def test_motion_contract_enforces_dataset_provenance_and_scale():
    motion = _motion((1, 0, 0))
    assert motion.can_warp_bev
    with pytest.raises(ValueError, match="dataset pose provenance"):
        replace(motion, source=EgoMotionSource.RECORDED_POSE_COMMA2K19)
    with pytest.raises(ValueError, match="known scale"):
        replace(motion, source=EgoMotionSource.IMAGE_OPTICAL_FLOW_NON_METRIC)
    with pytest.raises(ValueError, match="physical translation"):
        replace(motion, source=EgoMotionSource.VISUAL_ODOMETRY_ESTIMATED, is_metric=False, scale_ambiguous=True)


def test_optical_flow_excludes_dynamic_and_hood_regions_and_reports_pixels_only():
    rng = np.random.default_rng(43)
    texture = rng.integers(0, 256, (140, 220), dtype=np.uint8)
    curr = cv2.warpAffine(texture, np.float32([[1, 0, 3], [0, 1, -2]]), (220, 140))
    moving = cv2.warpAffine(texture, np.float32([[1, 0, -8], [0, 1, 6]]), (220, 140))
    curr[:, 99:] = moving[:, 99:]
    curr[106:, :] = moving[106:, :]
    classes = np.zeros_like(texture)
    classes[:, 96:] = 3
    hood = np.zeros_like(texture, dtype=bool)
    hood[102:, :] = True
    prev_frame = FramePacket("video", 3, 0.10, (140, 220, 3), image_rgb=cv2.cvtColor(texture, cv2.COLOR_GRAY2RGB))
    curr_frame = FramePacket("video", 4, 0.15, (140, 220, 3), image_rgb=cv2.cvtColor(curr, cv2.COLOR_GRAY2RGB))
    provider = OpticalFlowEgoMotionProvider()
    delta = provider.estimate(prev_frame, curr_frame, prev_class_mask=classes, curr_class_mask=classes,
                              prev_ego_mask=hood, curr_ego_mask=hood)
    assert delta.source == EgoMotionSource.IMAGE_OPTICAL_FLOW_NON_METRIC and delta.valid
    assert delta.dynamic_object_masked and delta.scale_ambiguous
    assert not delta.is_metric and not delta.is_external_dataset_pose
    assert delta.dt_sec == pytest.approx(0.05)
    assert delta.dx_forward_m is None and delta.dy_lateral_m is None and delta.speed_mps is None
    assert delta.T_curr_from_prev_vehicle is None
    assert delta.image_flow_median_dx_px == pytest.approx(3.0, abs=0.15)
    assert delta.image_flow_median_dy_px == pytest.approx(-2.0, abs=0.15)
    blocked = provider.estimate(texture, curr, curr_class_mask=np.full_like(classes, 3))
    assert not blocked.valid and blocked.dynamic_object_masked and blocked.image_flow_median_dx_px is None
    reset = provider.estimate(prev_frame, replace(curr_frame, stream_id="other"))
    assert reset.source == EgoMotionSource.UNAVAILABLE


@pytest.fixture
def grid():
    return BEVGridSpec(0, 40, -8, 8, 0.10)


def _paint(grid, coefficients, x_min=3.0, x_max=33.0, *, dash_phase=None):
    rows, cols = np.indices((grid.height_px, grid.width_px))
    x, y = grid.bev_rc_to_vehicle_xy(rows, cols)
    mask = (x >= x_min) & (x <= x_max) & (np.abs(y - np.polyval(coefficients, x)) <= 0.15)
    if dash_phase is not None:
        mask &= (x - dash_phase) % 9 <= 3.2
    return mask


def test_straight_bev_lanes_reject_connected_outliers_and_disconnected_speckles(grid):
    truth = [0.03, 2.0]
    mask = _paint(grid, truth) | _paint(grid, [0.03, -2.0])
    rows, cols = np.indices(mask.shape)
    x, y = grid.bev_rc_to_vehicle_xy(rows, cols)
    lateral_offset = y - np.polyval(truth, x)
    spur = (x >= 13) & (x <= 14.9) & (lateral_offset >= 0) & (lateral_offset <= 1.15)
    mask |= spur
    mask[::29, :8:3] = True
    result = LaneReconstructor().reconstruct_bev(mask, grid)
    assert result.topology_status == LaneTopologyStatus.STRUCTURED
    assert len(result.boundaries) == 2
    left, = [boundary for boundary in result.boundaries if boundary.side == "left"]
    assert left.evidence_status == LaneEvidenceStatus.FITTED_BOUNDARY and left.poly_degree == 1
    np.testing.assert_allclose(left.poly_coeffs_y_of_x, truth, atol=0.02)
    assert 0.8 < left.inlier_ratio < 1.0
    direct = np.asarray(left.observed_segment_points_xy)
    errors = np.polyval(left.poly_coeffs_y_of_x, direct[:, 0]) - direct[:, 1]
    inliers = np.abs(errors) <= LaneReconstructionConfig().ransac_inlier_threshold_m
    assert left.fit_residual_rmse_m == pytest.approx(np.sqrt(np.mean(errors[inliers] ** 2)), abs=1e-10)
    assert left.point_count == len(direct) and left.visible_range_m == pytest.approx(left.x_max_m - left.x_min_m)
    assert not result.bev_lane_mask.flags.writeable and not result.bev_road_mask.flags.writeable
    assert result.observed_marking_pixel_count == mask.sum()
    assert result.to_dict()["bev_lane_mask"] == {"shape": list(mask.shape), "dtype": "bool"}
    json.dumps(result.to_dict(), allow_nan=False)


def test_metric_curvature_needs_long_support_and_line_degree_survives_zero_coefficients(grid):
    truth = [0.012, -0.12, 1.3]
    reconstructor = LaneReconstructor()
    curved, = reconstructor.reconstruct_bev(_paint(grid, truth, 3, 25), grid).boundaries
    assert curved.poly_degree == 2 and curved.fit_residual_rmse_m < 0.04
    for actual, expected, tolerance in zip(curved.poly_coeffs_y_of_x, truth, [0.0002, 0.004, 0.035], strict=True):
        assert actual == pytest.approx(expected, abs=tolerance)
    short = reconstructor.reconstruct_bev(_paint(grid, truth, 6, 12), grid)
    assert short.topology_status == LaneTopologyStatus.LOW_CONFIDENCE
    line, = short.boundaries
    assert line.poly_degree == 1 and line.x_min_m == pytest.approx(6) and line.x_max_m == pytest.approx(12)
    center, = reconstructor.reconstruct_bev(_paint(grid, [0, 0]), grid).boundaries
    assert center.poly_degree == 1 and len(center.poly_coeffs_y_of_x) == 2
    assert center.side == "center"


def test_dashes_connect_within_their_own_curved_boundary(grid):
    left, right = [0.004, -0.07, 1.8], [0.004, -0.07, -1.8]
    labels = _paint(grid, left, 3, 38, dash_phase=3) | _paint(grid, right, 3, 38, dash_phase=7)
    result = LaneReconstructor().reconstruct_bev(labels, grid)
    assert result.topology_status == LaneTopologyStatus.STRUCTURED
    assert len(result.boundaries) == 2
    for boundary in result.boundaries:
        truth = left if boundary.side == "left" else right
        assert boundary.is_dashed and boundary.visible_range_m > 25
        points = np.asarray(boundary.sampled_points_xy)
        np.testing.assert_allclose(points[:, 1], np.polyval(truth, points[:, 0]), atol=0.04)


def test_empty_faded_and_nonmetric_projected_masks_add_no_boundaries(grid):
    labels = np.zeros((grid.height_px, grid.width_px), dtype=np.uint8)
    reconstructor = LaneReconstructor()
    assert reconstructor.reconstruct_bev(labels, grid).topology_status == LaneTopologyStatus.UNKNOWN
    labels[::15, 50] = 1
    faded = reconstructor.reconstruct_bev(labels, grid)
    assert faded.topology_status == LaneTopologyStatus.UNKNOWN and faded.boundaries == []
    assert faded.observed_marking_pixel_count == faded.bev_lane_mask.sum() > 0
    unscaled = reconstructor.reconstruct_bev(_paint(grid, [0, 2]), grid, is_metric=False)
    assert unscaled.topology_status == LaneTopologyStatus.UNKNOWN and unscaled.boundaries == []
    assert not unscaled.is_metric and unscaled.bev_lane_mask.any()
    missing_projection = reconstructor.reconstruct(labels)
    assert missing_projection.topology_status == LaneTopologyStatus.UNKNOWN
    assert not missing_projection.is_metric and missing_projection.bev_lane_mask is None


@pytest.mark.parametrize("pattern", ["crossing", "diverging", "parking"])
def test_crossing_diverging_and_close_parking_markings_are_ambiguous(grid, pattern):
    coeffs = {"crossing": ([0.15, -2], [-0.15, 2]), "diverging": ([-0.07, -2], [0.08, 1]),
              "parking": ([0, 2], [0, 2.9], [0, 3.8])}[pattern]
    mask = np.logical_or.reduce([_paint(grid, lane) for lane in coeffs])
    result = LaneReconstructor().reconstruct_bev(mask, grid)
    assert result.topology_status == LaneTopologyStatus.AMBIGUOUS and result.boundaries
    if pattern == "parking":
        assert len(result.boundaries) == 3 and all(not lane.is_dashed for lane in result.boundaries)


def test_staggered_parallel_short_stripes_are_not_joined(grid):
    mask = _paint(grid, [0, 2.0], 3, 8) | _paint(grid, [0, 2.9], 17, 23)
    result = LaneReconstructor().reconstruct_bev(mask, grid)
    assert len(result.boundaries) == 2
    assert all(lane.poly_degree == 1 and lane.visible_range_m <= 6 and not lane.is_dashed for lane in result.boundaries)


def test_lane_reconstruction_uses_ipm_validity_and_frame_ego_exclusions(grid):
    camera_from_vehicle, vehicle_from_camera = camera_extrinsics_from_mount((0, 0, 1.6), 0, 0.06, 0)
    profile = CameraProfile(
        camera_id="synthetic", calibration_status=CalibrationStatus.VERIFIED,
        intrinsics=CameraIntrinsics(400, 410, 320, 200, 640, 400, rectification_status=RectificationStatus.IDEAL_SYNTHETIC),
        extrinsics_cam_from_vehicle=camera_from_vehicle, extrinsics_vehicle_from_cam=vehicle_from_camera,
        camera_height_m=1.6, pitch_rad=0.06, ground_plane_vehicle_normal=(0, 0, 1), ground_plane_vehicle_d=0,
        spatial_mode_capability="metric_estimated",
    )
    ipm = IPMTransformer(profile, grid)
    labels = np.zeros((400, 640), dtype=np.uint8)
    for y in (-1.7, 1.7):
        polygon = [[4, y - 0.14, 0], [24, y - 0.14, 0], [24, y + 0.14, 0], [4, y + 0.14, 0]]
        pixels, valid, _ = project_vehicle_to_image(polygon, profile)
        assert valid.all()
        cv2.fillConvexPoly(labels, np.rint(pixels).astype(np.int32), 1)
    ego_mask = np.zeros_like(labels, dtype=bool)
    ego_mask[315:, :] = True
    allowed = np.ones_like(ego_mask)
    allowed[240:248, 170:200] = False
    seg = SegmentationResult(0, 0.0, labels, {}, "fixture", ValidityStatus.VALID)
    projected, valid = ipm.warp_mask_to_bev(labels, ignore_value=255, valid_image_mask=allowed & ~ego_mask)
    reconstructor = LaneReconstructor(ipm)
    result = reconstructor.reconstruct(seg, ego_mask=ego_mask, valid_image_mask=allowed)
    np.testing.assert_array_equal(result.bev_lane_mask, valid & (projected == 1))
    np.testing.assert_array_equal(result.bev_road_mask, valid & (projected == 0))
    assert result.is_metric and len(result.boundaries) == 2
    stale = reconstructor.reconstruct(replace(seg, validity_status=ValidityStatus.STALE))
    assert stale.topology_status == LaneTopologyStatus.UNKNOWN and stale.bev_lane_mask is None


def _lane(y, *, slope=0.0, x_min=4.0, x_max=28.0, lane_id="left_1", confidence=0.95):
    xs = np.linspace(x_min, x_max, 25)
    points = list(zip(xs.tolist(), (slope * xs + y).tolist(), strict=True))
    return LaneBoundaryEstimate(lane_id, "left", LaneEvidenceStatus.FITTED_BOUNDARY, True, [slope, y], 1,
                                x_min, x_max, x_max - x_min, points, points.copy(), 0.0, 1.0, len(xs), False, confidence)


def _lanes(*boundaries, topology=None):
    if topology is None:
        topology = LaneTopologyStatus.STRUCTURED if boundaries else LaneTopologyStatus.UNKNOWN
    return LaneReconstructionResult(topology, True, list(boundaries), 0, None, None)


def _lateral(lane, x=12.0):
    return float(np.polyval(lane.poly_coeffs_y_of_x, x))


def test_non_metric_nominal_lane_fitting_is_explicitly_opt_in(grid):
    mask = _paint(grid, [0.03, 2.0])
    strict = LaneReconstructor().reconstruct_bev(mask, grid, is_metric=False)
    assert strict.boundaries == [] and strict.warnings
    nominal = LaneReconstructor(config=LaneReconstructionConfig(allow_non_metric_fitting=True))
    result = nominal.reconstruct_bev(mask, grid, is_metric=False)
    lane, = result.boundaries
    assert not result.is_metric and lane.to_dict()["is_metric"] is False
    assert lane.evidence_status == LaneEvidenceStatus.FITTED_BOUNDARY
    np.testing.assert_allclose(lane.poly_coeffs_y_of_x, [0.03, 2.0], atol=0.02)
    warning = "Non-metric nominal BEV lane fitting (unmeasured extrinsics; not calibrated meters)."
    assert warning in result.warnings and warning in lane.warnings


@pytest.mark.parametrize("with_pose", [True, False])
def test_opt_in_temporal_stabilization_preserves_nominal_coordinates(grid, with_pose):
    nominal = replace(_lanes(replace(_lane(1.8), is_metric=False)), is_metric=False)
    assert TemporalBEVStabilizer().update("nominal", 0, 0.0, nominal).stabilized_lanes == []

    stabilizer = TemporalBEVStabilizer(TemporalBEVConfig(allow_non_metric_stabilization=True))
    first = stabilizer.update("nominal", 0, 0.0, nominal, grid_spec=grid)
    fitted, = first.stabilized_lanes
    pose = replace(_motion((1.0, 0.3, 0.0)), source=EgoMotionSource.RECORDED_POSE_COMMA2K19,
                   is_external_dataset_pose=True) if with_pose else None
    coast = stabilizer.update("nominal", 1, 0.1, replace(nominal, boundaries=[]), pose, grid)
    predicted, = coast.stabilized_lanes
    assert not fitted.is_metric and not predicted.is_metric
    assert predicted.lane_id == fitted.lane_id and coast.predicted_lane_count == 1
    assert predicted.evidence_status == LaneEvidenceStatus.TEMPORALLY_PREDICTED
    assert coast.stabilized_bev_lane_mask.any()
    assert coast.motion_compensated is with_pose
    assert _lateral(predicted) == pytest.approx(1.5 if with_pose else 1.8)
    assert predicted.x_min_m == pytest.approx(fitted.x_min_m - (1.0 if with_pose else 0.0))
    assert predicted.confidence < fitted.confidence
    assert any("non-metric nominal" in warning for warning in coast.warnings)
    assert any("non-metric nominal" in warning for warning in predicted.warnings)
    verified = stabilizer.update("nominal", 2, 0.2, _lanes(_lane(1.8)), grid_spec=grid)
    metric, = verified.stabilized_lanes
    assert metric.is_metric and metric.lane_id != fitted.lane_id


def test_causal_filter_reduces_jitter_and_raster_flicker_and_responds_to_step(grid):
    raw = TemporalBEVStabilizer(TemporalBEVConfig(filter_mode="raw_passthrough"))
    stable = TemporalBEVStabilizer()
    stationary = _motion(dt=0.05)
    offsets = np.random.default_rng(44).normal(0, 0.15, 48).clip(-0.25, 0.25)
    raw_ys, filtered_ys, raw_masks, filtered_masks = [], [], [], []
    for frame_id, noise in enumerate(offsets):
        observation = _lanes(_lane(2 + noise))
        baseline = raw.update("s", frame_id, frame_id * 0.05, observation, stationary, grid)
        fused = stable.update("s", frame_id, frame_id * 0.05, observation, stationary, grid)
        raw_ys.append(_lateral(baseline.stabilized_lanes[0]))
        filtered_ys.append(_lateral(fused.stabilized_lanes[0]))
        raw_masks.append(baseline.stabilized_bev_lane_mask)
        filtered_masks.append(fused.stabilized_bev_lane_mask)
        assert fused.predicted_lane_count == 0 and fused.observed_lane_count == 1
        assert fused.stabilized_lanes[0].observed_segment_points_xy == observation.boundaries[0].observed_segment_points_xy
        assert not fused.stabilized_bev_lane_mask.flags.writeable

    def flicker(masks):
        return np.mean([np.count_nonzero(before ^ after) for before, after in zip(masks[:-1], masks[1:], strict=True)])

    assert np.std(filtered_ys[3:]) < 0.7 * np.std(raw_ys[3:])
    assert flicker(filtered_masks[3:]) < 0.65 * flicker(raw_masks[3:])
    step_lane = _lanes(_lane(2.9))
    i = len(offsets)
    step = stable.update("s", i, i * 0.05, step_lane, stationary, grid)
    assert step.effective_alpha_used == pytest.approx(0.78)
    assert abs(_lateral(step.stabilized_lanes[0]) - 2.9) < 0.24
    after = stable.update("s", i + 1, (i + 1) * 0.05, step_lane, stationary, grid)
    assert abs(_lateral(after.stabilized_lanes[0]) - 2.9) < 0.15


def test_sharp_yaw_warps_old_lane_and_raises_gain_on_small_innovation(grid):
    turn_angle = 0.20
    stable = TemporalBEVStabilizer()
    ordinary = TemporalBEVStabilizer()
    for stabilizer in (stable, ordinary):
        stabilizer.update("s", 0, 0.0, _lanes(_lane(2)), grid_spec=grid)
    observation = _lane(2 / np.cos(turn_angle) + 0.18, slope=-np.tan(turn_angle), x_min=5, x_max=26)
    turned = stable.update("s", 1, 0.10, _lanes(observation), _motion(yaw=turn_angle), grid)
    regular = ordinary.update("s", 1, 0.10, _lanes(_lane(2.18, x_min=5, x_max=26)), _motion(), grid)
    assert turned.motion_compensated and turned.observed_lane_count == 1 and turned.predicted_lane_count == 0
    assert turned.effective_alpha_used == pytest.approx(0.78)
    assert turned.effective_alpha_used > regular.effective_alpha_used + 0.15
    assert _lateral(turned.stabilized_lanes[0]) == pytest.approx(_lateral(observation) - 0.18 * (1 - 0.78), abs=1e-8)


def test_hungarian_matching_preserves_two_tracks_when_greedy_would_drop_one():
    stable = TemporalBEVStabilizer()
    initial = stable.update("s", 0, 0.0, _lanes(_lane(0), _lane(1)))
    initial_ids = [lane.lane_id for lane in initial.stabilized_lanes]
    next_frame = stable.update("s", 1, 0.1, _lanes(_lane(0.3), _lane(-0.85)), _motion())
    assert next_frame.predicted_lane_count == 0
    assert [lane.lane_id for lane in next_frame.stabilized_lanes] == initial_ids[::-1]


def test_coasting_is_warped_has_no_observations_and_recovers_after_occlusion(grid):
    stable = TemporalBEVStabilizer()
    initial = stable.update("s", 0, 0.0, _lanes(_lane(2.0)), grid_spec=grid)
    first = initial.stabilized_lanes[0]
    predicted = stable.update("s", 1, 0.1, _lanes(), _motion((1, 0, 0)), grid)
    coast, = predicted.stabilized_lanes
    assert predicted.motion_compensated and predicted.predicted_lane_count == 1 and predicted.observed_lane_count == 0
    assert coast.evidence_status == LaneEvidenceStatus.TEMPORALLY_PREDICTED
    assert predicted.topology_status == LaneTopologyStatus.UNKNOWN
    assert coast.age_frames == 1 and coast.staleness_sec == 0.1 and coast.confidence < first.confidence
    assert coast.x_min_m == pytest.approx(first.x_min_m - 1) and coast.x_max_m == pytest.approx(first.x_max_m - 1)
    assert coast.observed_segment_points_xy == [] and coast.point_count == 0 and coast.fit_residual_rmse_m is None
    missing = stable.update("s", 2, 0.2, _lanes(coast), UnavailableEgoMotionProvider().get_delta(), grid)
    assert not missing.motion_compensated and missing.observed_lane_count == 0 and missing.predicted_lane_count == 1
    assert missing.stabilized_lanes[0].age_frames == 2 and missing.stabilized_lanes[0].confidence < coast.confidence
    fresh = _lane(2.08)
    recovered = stable.update("s", 3, 0.3, _lanes(fresh), _motion(), grid)
    lane, = recovered.stabilized_lanes
    assert lane.lane_id == first.lane_id and lane.evidence_status == LaneEvidenceStatus.FITTED_BOUNDARY
    assert lane.age_frames == 0 and lane.staleness_sec == 0
    assert lane.observed_segment_points_xy == fresh.observed_segment_points_xy


def test_temporal_lane_hard_expires_after_frame_limit_and_clears_mask(grid):
    stable = TemporalBEVStabilizer()
    stable.update("s", 0, 0.0, _lanes(_lane(2.0)), grid_spec=grid)
    for i in range(1, 1 + stable.config.max_missing_frames):
        coast = stable.update("s", i, i * 0.05, _lanes(), grid_spec=grid)
        assert coast.predicted_lane_count == 1 and coast.stabilized_bev_lane_mask.any()
    end = stable.update("s", i + 1, (i + 1) * 0.05, _lanes(), grid_spec=grid)
    assert end.expired_lane_count == 1 and end.stabilized_lanes == []
    assert not end.stabilized_bev_lane_mask.any()
    assert stable.update("s", i + 2, (i + 2) * 0.05, _lanes()).expired_lane_count == 0


def test_lateral_ego_motion_updates_the_side_of_a_coasted_boundary(grid):
    stable = TemporalBEVStabilizer()
    initial = stable.update("s", 0, 0.0, _lanes(_lane(1)), grid_spec=grid)
    shifted = stable.update("s", 1, 0.1, _lanes(), _motion((0, 1.5, 0)), grid)
    coast, = shifted.stabilized_lanes
    assert coast.lane_id == initial.stabilized_lanes[0].lane_id
    assert coast.evidence_status == LaneEvidenceStatus.TEMPORALLY_PREDICTED and coast.side == "right"
    assert _lateral(coast) == pytest.approx(-0.5)


def test_temporal_expiry_enforces_stale_seconds_and_counts_skipped_frames():
    stable = TemporalBEVStabilizer(TemporalBEVConfig(max_missing_frames=12))
    stable.update("s", 0, 4.0, _lanes(_lane(2)))
    assert stable.update("s", 2, 4.45, _lanes()).stabilized_lanes[0].age_frames == 2
    assert stable.update("s", 3, 4.451, _lanes()).expired_lane_count == 1
    stable.reset("s")
    stable.update("s", 3, 4.46, _lanes(_lane(2)))
    skipped = stable.update("s", 18, 4.55, _lanes())
    assert skipped.expired_lane_count == 1 and skipped.predicted_lane_count == 0


@pytest.mark.parametrize(("stream_id", "frame_id", "timestamp"), [
    ("other", 5, 1.05), ("main", 5, 0.8), ("main", 5, 2.1), ("main", 3, 1.05),
], ids=["stream", "backward-time", "large-gap", "backward-frame"])
def test_temporal_discontinuities_do_not_smooth_through_resets(stream_id, frame_id, timestamp):
    stable = TemporalBEVStabilizer()
    stable.update("main", 4, 1.0, _lanes(_lane(2), _lane(-2)))
    result = stable.update(stream_id, frame_id, timestamp, _lanes(_lane(2.4)), _motion())
    assert result.predicted_lane_count == 0 and not result.motion_compensated
    assert result.effective_alpha_used == 1.0
    assert _lateral(result.stabilized_lanes[0]) == pytest.approx(2.4)
    assert any("reset" in warning for warning in result.warnings)


def test_ambiguous_topology_drops_unmatched_lanes_and_tightens_association():
    stable = TemporalBEVStabilizer()
    initial = stable.update("s", 0, 0.0, _lanes(_lane(2)))
    result = stable.update("s", 1, 0.1, _lanes(_lane(2.95), topology=LaneTopologyStatus.AMBIGUOUS), _motion())
    assert result.topology_status == LaneTopologyStatus.AMBIGUOUS and result.expired_lane_count == 1
    assert result.predicted_lane_count == 0 and result.observed_lane_count == 1
    assert result.stabilized_lanes[0].lane_id != initial.stabilized_lanes[0].lane_id


@pytest.mark.parametrize("mode", ["raw_passthrough", "confidence_ema", "kalman"])
def test_temporal_filter_ablations(mode, grid):
    stable = TemporalBEVStabilizer(TemporalBEVConfig(filter_mode=mode))
    stable.update("s", 0, 0.0, _lanes(_lane(2)), _motion(), grid)
    result = stable.update("s", 1, 0.1, _lanes(_lane(2.3)), _motion(), grid)
    assert result.stabilized_bev_lane_mask.shape == (grid.height_px, grid.width_px)
    if mode == "raw_passthrough":
        assert _lateral(result.stabilized_lanes[0]) == pytest.approx(2.3)
        assert result.effective_alpha_used == 1 and not result.motion_compensated
        assert stable.update("s", 2, 0.2, _lanes()).predicted_lane_count == 0
    else:
        assert 2 < _lateral(result.stabilized_lanes[0]) < 2.3
        assert 0 < result.effective_alpha_used < 1 and result.motion_compensated


def test_offline_reference_uses_future_samples_but_causal_update_does_not():
    values = [[0.0, 1.0], [0.0, 1.0], [0.0, 4.0], [0.0, 4.0]]
    smoothed = non_causal_offline_smooth_lane_series(values, window=3)
    np.testing.assert_allclose(smoothed[:, 1], [1.0, 2.0, 3.0, 4.0])
    stable = TemporalBEVStabilizer()
    stable.update("s", 0, 0.0, _lanes(_lane(1)), _motion())
    earlier = stable.update("s", 1, 0.1, _lanes(_lane(1)), _motion())
    stable.update("s", 2, 0.2, _lanes(_lane(4)), _motion())
    assert _lateral(earlier.stabilized_lanes[0]) == pytest.approx(1.0)
