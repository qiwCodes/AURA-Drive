import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pytest
import yaml

from src.geometry import (
    BEVGridSpec,
    CalibrationStatus,
    CameraIntrinsics,
    CameraProfile,
    CoordinateFrame,
    GroundPlane,
    IPMTransformer,
    RectificationStatus,
    RigidTransform,
    R_CAMERA_FROM_COMMA_DEVICE,
    R_CAMERA_FROM_VEHICLE_NOMINAL,
    R_VEHICLE_FROM_CAMERA_NOMINAL,
    R_VEHICLE_FROM_COMMA_DEVICE,
    UncertaintyConfig,
    camera_extrinsics_from_mount,
    camera_ray_to_vehicle_ray,
    compute_empirical_coverage,
    compute_valid_projection_mask,
    euler_zyx_from_rotation,
    horizon_row_for_column,
    kitti_cam_to_vehicle,
    kitti_velo_to_vehicle,
    load_camera_registry,
    make_missing_camera_profile,
    normalize_quaternion_wxyz,
    parse_kitti_raw_calib,
    parse_kitti_tracking_calib,
    pixel_to_camera_ray,
    project_pixel_to_ground,
    project_pixels_to_ground_batch,
    project_vehicle_to_image,
    propagate_ground_projection_uncertainty,
    quaternion_wxyz_from_rotation,
    rotation_from_euler_zyx,
    rotation_from_quaternion_wxyz,
    validate_rotation_matrix,
    vehicle_to_kitti_cam,
)


def _make_profile(*, position=(0.0, 0.0, 1.6), roll=0.0, pitch=0.0, yaw=0.0, intrinsics=None):
    if intrinsics is None:
        intrinsics = CameraIntrinsics(350, 360, 320, 200, 640, 400,
                                      rectification_status=RectificationStatus.IDEAL_SYNTHETIC)
    forward, backward = camera_extrinsics_from_mount(position, roll, pitch, yaw)
    return CameraProfile(
        camera_id="analytical", calibration_status=CalibrationStatus.VERIFIED,
        intrinsics=intrinsics, extrinsics_cam_from_vehicle=forward,
        extrinsics_vehicle_from_cam=backward, camera_height_m=position[2],
        roll_rad=roll, pitch_rad=pitch, yaw_rad=yaw,
        ground_plane_vehicle_normal=(0, 0, 1), ground_plane_vehicle_d=0.0,
        calibration_source="analytical test fixture", spatial_mode_capability="metric_estimated",
    )


@pytest.fixture
def camera():
    return _make_profile()


@pytest.fixture
def calibration_dir():
    with TemporaryDirectory(prefix="aura-test-geometry-") as folder:
        yield Path(folder)


def test_frame_rotations_and_round_trips(camera):
    assert CoordinateFrame.CAMERA_OPENCV.value == "camera_opencv"
    assert CoordinateFrame.VEHICLE_EGO.value == "vehicle_ego"
    for rotation in (R_VEHICLE_FROM_CAMERA_NOMINAL, R_CAMERA_FROM_VEHICLE_NOMINAL,
                     R_VEHICLE_FROM_COMMA_DEVICE, R_CAMERA_FROM_COMMA_DEVICE):
        validate_rotation_matrix(rotation)
        np.testing.assert_array_equal(rotation.T @ rotation, np.eye(3))
        assert np.linalg.det(rotation) == 1
        assert not rotation.flags.writeable

    device = np.array([7.0, 3.0, -2.0])
    vehicle = R_VEHICLE_FROM_COMMA_DEVICE @ device
    camera_axes = R_CAMERA_FROM_COMMA_DEVICE @ device
    np.testing.assert_array_equal(vehicle, [7, -3, 2])
    np.testing.assert_array_equal(camera_axes, [3, -2, 7])
    np.testing.assert_array_equal(R_CAMERA_FROM_VEHICLE_NOMINAL @ vehicle, camera_axes)
    np.testing.assert_array_equal(R_VEHICLE_FROM_CAMERA_NOMINAL @ camera_axes, vehicle)
    np.testing.assert_array_equal(R_CAMERA_FROM_COMMA_DEVICE.T @ camera_axes, device)

    velo = np.array([[12, -3, -2], [2, 0, 0]])
    veh = kitti_velo_to_vehicle(velo, velo_height_m=2.0)
    np.testing.assert_array_equal(veh, [[12, -3, 0], [2, 0, 2]])
    kitti = vehicle_to_kitti_cam(veh, camera.extrinsics_cam_from_vehicle)
    np.testing.assert_allclose(kitti, [[3, 1.6, 12], [0, -0.4, 2]], atol=1e-12)
    np.testing.assert_allclose(kitti_cam_to_vehicle(kitti, camera.extrinsics_vehicle_from_cam), veh)
    with pytest.raises(TypeError):
        kitti_velo_to_vehicle(velo)
    with pytest.raises(ValueError, match="height"):
        kitti_velo_to_vehicle(velo, 0.0)


def test_rigid_transform_composition_points_and_vectors():
    translation = np.array([3.0, 4.0, 1.0])
    outer = RigidTransform(rotation_from_euler_zyx(0.1, 0.2, 0.3), translation)
    inner = RigidTransform(rotation_from_euler_zyx(-0.1, 0.4, -0.2), [1, -2, 0])
    translation[:] = 0
    assert outer.as_matrix().dtype == np.float64
    assert not outer.translation.flags.writeable
    points = np.array([[1, 2, 3], [-2, 0, 4]])
    combined = outer @ inner
    transformed = combined.transform_points(points)
    np.testing.assert_allclose(transformed, outer.transform_points(inner.transform_points(points)), atol=1e-12)
    np.testing.assert_allclose(transformed, combined.transform_vectors(points) + combined.translation)
    np.testing.assert_allclose(combined.inverse().transform_points(transformed), points, atol=1e-12)
    np.testing.assert_allclose((combined.inverse() @ combined).as_matrix(), np.eye(4), atol=1e-12)
    np.testing.assert_allclose(RigidTransform.from_matrix(combined.as_matrix()).as_matrix(), combined.as_matrix())


@pytest.mark.parametrize("rotation", [np.zeros((3, 3)), np.diag([1, 1, -1]), np.eye(4),
                                      np.diag([1.1, 1, 1]), np.diag([1, np.nan, 1])])
def test_rigid_rejects_non_rotation(rotation):
    with pytest.raises(ValueError, match="rotation"):
        RigidTransform(rotation, [0, 0, 0])


def test_rigid_rejects_bad_translation_and_homogeneous_row():
    with pytest.raises(ValueError, match="translation"):
        RigidTransform(np.eye(3), [0, 0, np.inf])
    matrix = np.eye(4)
    matrix[3, 2] = 1
    with pytest.raises(ValueError, match="last row"):
        RigidTransform.from_matrix(matrix)


@pytest.mark.parametrize("pitch", [0.27, np.pi / 2, -np.pi / 2])
def test_euler_reconstructs_rotation_at_and_away_from_gimbal_lock(pitch):
    matrix = rotation_from_euler_zyx(0.34, pitch, -0.72)
    np.testing.assert_allclose(rotation_from_euler_zyx(*euler_zyx_from_rotation(matrix)), matrix, atol=1e-12)


def test_comma_hamilton_quaternion_matches_active_rotation():
    raw = np.array([2.0, 3, -4, 5])
    w, x, y, z = raw / np.linalg.norm(raw)
    expected = [
        [w*w + x*x - y*y - z*z, 2*(x*y - w*z), 2*(w*y + x*z)],
        [2*(w*z + x*y), w*w - x*x + y*y - z*z, 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(w*x + y*z), w*w - x*x - y*y + z*z],
    ]
    np.testing.assert_allclose(rotation_from_quaternion_wxyz(raw), expected, atol=1e-12)
    np.testing.assert_allclose(quaternion_wxyz_from_rotation(expected), [w, x, y, z], atol=1e-12)
    np.testing.assert_allclose(normalize_quaternion_wxyz(1e300 * raw), [w, x, y, z], atol=1e-12)
    np.testing.assert_allclose(rotation_from_euler_zyx(0, 0, np.pi / 2) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(rotation_from_euler_zyx(np.pi / 2, 0, 0) @ [0, -1, 0], [0, 0, -1], atol=1e-12)
    with pytest.raises(ValueError, match="nonzero"):
        normalize_quaternion_wxyz(np.zeros(4))


def test_intrinsics_resize_crop_letterbox_and_skew():
    intrinsics = CameraIntrinsics(350, 360, 315, 195, 640, 360, skew=4)
    np.testing.assert_allclose(intrinsics.K @ intrinsics.K_inv, np.eye(3), atol=1e-12)
    scaled = intrinsics.scale_for_resize(320, 270)
    np.testing.assert_allclose(scaled.K, np.diag([0.5, 0.75, 1]) @ intrinsics.K)
    crop = intrinsics.adjust_for_crop(25, 15, 500, 300)
    assert (crop.width, crop.height, crop.cx, crop.cy, crop.skew) == (500, 300, 290, 180, 4)
    letterboxed, scale, pad_x, pad_y = intrinsics.adjust_for_letterbox(640, 641)
    assert (scale, pad_x, pad_y) == (1, 0, 140.5)
    assert (letterboxed.cx, letterboxed.cy) == (315, 335.5)
    _, scale, pad_x, pad_y = intrinsics.adjust_for_letterbox(640, 180)
    assert (scale, pad_x, pad_y) == (0.5, 160, 0)
    with pytest.raises(ValueError, match="crop"):
        intrinsics.adjust_for_crop(200, 0, 500, 300)


@pytest.mark.parametrize("invalid", [{"fx": -1}, {"fy": 0}, {"width": 100.0}, {"height": True},
                                      {"height": 0}, {"cx": np.nan}, {"skew": np.inf},
                                      {"distortion_model": "fisheye"},
                                      {"distortion_model": "radtan", "distortion_coeffs": (0, 0, 0)},
                                      {"distortion_coeffs": (0.01,)},
                                      {"distortion_model": "radtan", "distortion_coeffs": (np.nan, 0, 0, 0)}])
def test_intrinsics_invalid_parameters(camera, invalid):
    with pytest.raises(ValueError):
        replace(camera.intrinsics, **invalid)


def test_positive_mount_pitch_lowers_optical_axis_and_raises_horizon(camera):
    pitch = 0.15
    pitched = _make_profile(pitch=pitch)
    axis = camera_ray_to_vehicle_ray([0, 0, 1], pitched.extrinsics_vehicle_from_cam)
    np.testing.assert_allclose(axis, [np.cos(pitch), 0, -np.sin(pitch)], atol=1e-12)
    ground = GroundPlane.from_vehicle_plane()
    intrinsics = pitched.intrinsics
    v = horizon_row_for_column(intrinsics.cx, intrinsics, pitched.extrinsics_cam_from_vehicle, ground)
    assert v == pytest.approx(intrinsics.cy - intrinsics.fy * np.tan(pitch), abs=1e-12)
    nominal_uv, _, _ = project_vehicle_to_image([20, 0, 0], camera)
    pitched_uv, _, _ = project_vehicle_to_image([20, 0, 0], pitched)
    assert v < pitched_uv[1] < nominal_uv[1]


def test_ground_plane_transform_and_sloped_intersection():
    camera = _make_profile(position=(0.4, -0.2, 1.6), pitch=0.08, roll=0.12)
    flat = GroundPlane.from_vehicle_plane()
    derived = flat.to_camera_frame(camera.extrinsics_cam_from_vehicle)
    by_mount = GroundPlane.from_height_and_slope(1.6, 0.08, 0.12)
    np.testing.assert_allclose(derived.normal, by_mount.normal, atol=1e-12)
    assert derived.offset_d == pytest.approx(1.6)
    plane = flat.perturb_slope(-0.05, 0.03, height_delta_m=0.2)
    x, y = 15.0, 1.5
    z = -(plane.offset_d + plane.normal[:2] @ [x, y]) / plane.normal[2]
    assert z > 0
    assert plane.signed_distance([x, y, z]) == pytest.approx(0.0, abs=1e-12)
    plane_cam = plane.to_camera_frame(camera.extrinsics_cam_from_vehicle)
    ground_point_cam = camera.extrinsics_cam_from_vehicle.transform_points([x, y, z])
    assert plane_cam.signed_distance(ground_point_cam) == pytest.approx(0.0, abs=1e-12)
    uv, valid, _ = project_vehicle_to_image([x, y, z], camera)
    assert valid
    result = project_pixel_to_ground(*uv, camera, plane)
    assert result.valid
    np.testing.assert_allclose([result.x_forward_m, result.y_lateral_m, result.z_up_m], [x, y, z], atol=1e-9)

    scaled = GroundPlane.from_vehicle_plane([0, 0, 2], -4)
    assert scaled.signed_distance([0, 0, 2]) == 0
    assert scaled.offset_d == -2
    with pytest.raises(ValueError, match="nonzero"):
        GroundPlane.from_vehicle_plane([0, 0, 0])


def test_rolled_horizon_and_vertical_horizon():
    ground = GroundPlane.from_vehicle_plane()
    camera = _make_profile(pitch=0.05, roll=0.15)
    rows = []
    for u in (100, 480):
        row = horizon_row_for_column(u, camera.intrinsics, camera.extrinsics_cam_from_vehicle, ground)
        rows.append(row)
        ray = camera_ray_to_vehicle_ray(pixel_to_camera_ray([u, row], camera.intrinsics), camera.extrinsics_vehicle_from_cam)
        assert ground.normal @ ray == pytest.approx(0, abs=1e-12)
    assert abs(rows[0] - rows[1]) > 10
    side = _make_profile(roll=np.pi / 2)
    assert horizon_row_for_column(100, side.intrinsics, side.extrinsics_cam_from_vehicle, ground) is None


def test_analytical_level_camera_pixels_and_round_trip(camera):
    points = np.array([[5, 1.25, 0], [16, -2.5, 0], [38, 4.2, 0], [70, -7.1, 0]])
    x, y, _ = points.T
    intrinsics = camera.intrinsics
    expected = np.column_stack((intrinsics.cx - intrinsics.fx * y / x,
                                intrinsics.cy + intrinsics.fy * camera.camera_height_m / x))
    pixels, valid, depth = project_vehicle_to_image(points, camera)
    assert valid.all()
    np.testing.assert_allclose(depth, x)
    assert np.max(np.abs(pixels - expected)) < 1e-6
    xyz, valid, reasons = project_pixels_to_ground_batch(expected, camera)
    assert valid.all() and (reasons == "ok").all()
    assert np.max(np.linalg.norm(xyz - points, axis=1)) < 1e-6
    pixels_back, _, _ = project_vehicle_to_image(xyz, camera)
    assert np.max(np.linalg.norm(pixels_back - expected, axis=1)) < 1e-6
    norm = np.linalg.norm(pixel_to_camera_ray(expected, intrinsics), axis=1)
    np.testing.assert_allclose(norm, 1)


@pytest.mark.parametrize("u,v,kwargs,reason", [
    (320, 199, {}, "above_horizon"), (320, 200, {}, "parallel_to_ground"),
    (320, 207, {}, "near_horizon"), (320, 210, {"max_x_m": 20}, "out_of_range"),
    (200, 230, {"max_abs_y_m": 1}, "out_of_range"), (np.nan, 230, {}, "non_finite_input"),
    (320, np.inf, {}, "non_finite_input"),
    (320, 230, {"ground_plane_vehicle": GroundPlane.from_vehicle_plane(offset_d=-3)},
     "behind_camera_or_negative_depth"),
    (320, 230, {"ground_plane_vehicle": GroundPlane.from_height_and_slope(1.6)}, "invalid_ground_plane"),
])
def test_ground_projection_failure_returns_empty_coordinates(camera, u, v, kwargs, reason):
    result = project_pixel_to_ground(u, v, camera, **kwargs)
    assert not result.valid and result.reason == reason
    assert (result.x_forward_m, result.y_lateral_m, result.z_up_m, result.range_m) == (None, None, None, None)


def test_projection_calibration_and_singular_transform_failures(camera):
    invalid = replace(camera, calibration_status=CalibrationStatus.INVALID)
    unsupported = replace(camera, distortion_model="fisheye")
    singular_transform = RigidTransform(np.eye(3), np.zeros(3))
    object.__setattr__(singular_transform, "rotation", np.zeros((3, 3)))
    singular = replace(camera, extrinsics_cam_from_vehicle=singular_transform)
    for profile, reason in [
        (make_missing_camera_profile(), "missing_calibration"), (invalid, "invalid_calibration"),
        (unsupported, "unsupported_distortion"), (singular, "singular_transform"),
        (replace(camera, ground_plane_vehicle_normal=(0, 0, 0)), "invalid_ground_plane"),
        (replace(camera, ground_plane_vehicle_d=None), "invalid_ground_plane"),
        (replace(camera, extrinsics_cam_from_vehicle=RigidTransform(np.eye(3), [0, 0, 0])), "invalid_calibration"),
    ]:
        result = project_pixel_to_ground(320, 230, profile)
        assert not result.valid and result.reason == reason
        assert result.x_forward_m is None and result.y_lateral_m is None


def test_invalid_camera_height_disables_metric_validity(camera):
    assert camera.is_metric_valid
    for invalid in (None, -0.5, np.inf, np.nan, "unknown"):
        profile = replace(camera, camera_height_m=invalid)
        assert not profile.is_metric_valid
        assert profile.is_projectable
    with pytest.raises(ValueError, match="ground plane normal and offset"):
        IPMTransformer(replace(camera, ground_plane_vehicle_d=None))


def test_batch_causes_match_scalar_and_preserve_invalid_rows(camera):
    pixels = np.array([[320, 250], [300, 199], [320, 207], [np.nan, 320], [310, 290], [320, 200]])
    xyz, valid, reasons = project_pixels_to_ground_batch(pixels, camera)
    np.testing.assert_array_equal(valid, [True, False, False, False, True, False])
    for i, pixel in enumerate(pixels):
        scalar = project_pixel_to_ground(*pixel, camera)
        assert (valid[i], reasons[i]) == (scalar.valid, scalar.reason)
        if valid[i]:
            np.testing.assert_allclose(xyz[i], [scalar.x_forward_m, scalar.y_lateral_m, scalar.z_up_m])
    assert np.isnan(xyz[~valid]).all()
    assert project_pixels_to_ground_batch(np.empty((0, 2)), camera)[0].shape == (0, 3)
    with pytest.raises(ValueError, match="finite"):
        pixel_to_camera_ray([np.inf, 200], camera.intrinsics)


def test_forward_projection_preserves_signed_depth_for_behind_points(camera):
    points = [[-1, 0, 0], [0, 0, 0], [1e-7, 0, 0], [np.nan, 0, 0], [10, 0, 0]]
    pixels, valid, depth = project_vehicle_to_image(points, camera)
    np.testing.assert_array_equal(valid, [False, False, False, False, True])
    np.testing.assert_allclose(depth, [-1, 0, 1e-7, np.nan, 10], equal_nan=True)
    assert np.isnan(pixels[~valid]).all()
    missing = project_vehicle_to_image([10, 0, 0], make_missing_camera_profile())
    assert missing[1] is False and np.isnan(missing[0]).all() and np.isnan(missing[2])


@pytest.mark.parametrize("model,coeffs", [
    ("radtan", (0.06, -0.02, 0.001, -0.001)),
    ("plumb_bob", (0.06, -0.02, 0.001, -0.001, 0.005)),
    ("radtan", (0.06, -0.02, 0.001, -0.001, 0.005, 0.01, -0.006, 0.001)),
])
def test_lens_distortion_matches_opencv_and_round_trips(camera, model, coeffs):
    intrinsics = replace(camera.intrinsics, skew=6, distortion_model=model, distortion_coeffs=coeffs,
                         rectification_status=RectificationStatus.UNRECTIFIED)
    camera = _make_profile(pitch=0.06, roll=0.12, intrinsics=intrinsics)
    points = np.array([[7.0, -2.2, 0.0], [15, 3.3, 0], [22, -4.0, 0]])
    camera_points = camera.extrinsics_cam_from_vehicle.transform_points(points)
    k_no_skew = intrinsics.K
    k_no_skew[0, 1] = 0
    reference = cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), k_no_skew, np.asarray(coeffs))[0].reshape(-1, 2)
    reference[:, 0] += intrinsics.skew * (reference[:, 1] - intrinsics.cy) / intrinsics.fy
    uv, valid, _ = project_vehicle_to_image(points, camera)
    assert valid.all()
    np.testing.assert_allclose(uv, reference, rtol=0, atol=1e-6)
    xyz, valid, _ = project_pixels_to_ground_batch(reference, camera)
    assert valid.all()
    np.testing.assert_allclose(xyz, points, rtol=0, atol=1e-6)
    horizon = horizon_row_for_column(70, intrinsics, camera.extrinsics_cam_from_vehicle, GroundPlane.from_vehicle_plane())
    ray = camera_ray_to_vehicle_ray(pixel_to_camera_ray([70, horizon], intrinsics), camera.extrinsics_vehicle_from_cam)
    assert abs(ray[2]) < 1e-9


def test_projection_mask_excludes_sky_and_applies_asymmetric_bev_bounds(camera):
    x_min, x_max, y_min, y_max = 3.12, 24.31, -1.52, 3.14
    margin = 12.7
    mask = compute_valid_projection_mask(camera, min_horizon_margin_px=margin, x_min_m=x_min,
                                         x_max_m=x_max, y_min_m=y_min, y_max_m=y_max)
    intrinsics = camera.intrinsics
    rows, cols = np.indices(mask.shape)
    low = rows - intrinsics.cy
    x = np.divide(camera.camera_height_m * intrinsics.fy, low, out=np.full(mask.shape, np.nan), where=low > 0)
    y = (intrinsics.cx - cols) * x / intrinsics.fx
    expected = (low >= margin) & (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
    assert mask.any() and mask.dtype == bool
    np.testing.assert_array_equal(mask, expected)
    assert not mask[:201].any()
    assert not compute_valid_projection_mask(make_missing_camera_profile(), image_hw=(20, 40)).any()
    smaller = compute_valid_projection_mask(camera, image_hw=(120, 320))
    assert smaller.shape == (120, 320) and smaller.any() and not smaller[:61].any()


def test_projection_mask_matches_batch_for_sloped_distorted_ground(camera):
    intrinsics = replace(camera.intrinsics.scale_for_resize(160, 100),
                         distortion_model="plumb_bob", distortion_coeffs=(0.05, -0.02, 0.001, 0.002),
                         rectification_status=RectificationStatus.UNRECTIFIED)
    plane = GroundPlane.from_vehicle_plane().perturb_slope(0.02, -0.03)
    profile = replace(_make_profile(intrinsics=intrinsics, roll=0.08), ground_plane_vehicle_normal=plane.normal,
                      ground_plane_vehicle_d=plane.offset_d)
    mask = compute_valid_projection_mask(profile, min_horizon_margin_px=4.0, x_min_m=3.0, x_max_m=24.0,
                                         y_min_m=-4.0, y_max_m=4.0)
    rows, cols = np.indices(mask.shape)
    _, valid, _ = project_pixels_to_ground_batch(np.column_stack((cols.ravel(), rows.ravel())), profile,
                                                min_horizon_margin_px=4.0, min_x_m=3, max_x_m=24, max_abs_y_m=4)
    assert mask.any() and not mask.all()
    np.testing.assert_array_equal(mask.ravel(), valid)


def test_bev_grid_axes_and_discrete_edges():
    grid = BEVGridSpec()
    assert (grid.height_px, grid.width_px) == (250, 120)
    np.testing.assert_allclose(grid.vehicle_xy_to_bev_rc(50, 12), [0, 0])
    np.testing.assert_allclose(grid.vehicle_xy_to_bev_rc(0, -12), [250, 120])
    np.testing.assert_allclose(grid.bev_rc_to_vehicle_xy(249, 119), [0.2, -11.8])
    x, y = np.array([4.2, 30.7]), np.array([1.4, -5.5])
    np.testing.assert_allclose(grid.bev_rc_to_vehicle_xy(*grid.vehicle_xy_to_bev_rc(x, y)), [x, y])
    with pytest.raises(ValueError, match="BEV"):
        BEVGridSpec(x_min_m=60)
    with pytest.raises(ValueError, match="cell counts"):
        BEVGridSpec(x_max_m=1e308, resolution_m_per_cell=1e-300)


def test_ipm_homography_and_analytical_checkerboard(camera):
    grid = BEVGridSpec(4, 20, -5, 5, 0.25)
    ipm = IPMTransformer(camera, grid)
    rows, cols = np.indices(ipm.valid_bev_mask.shape)
    x, y = grid.bev_rc_to_vehicle_xy(rows, cols)
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    uv, _, _ = project_vehicle_to_image(points, camera)
    homo = np.stack((cols, rows, np.ones_like(rows)), axis=-1) @ ipm.H_image_from_bev.T
    np.testing.assert_allclose(homo[..., :2].reshape(-1, 2) / homo[..., 2].reshape(-1, 1), uv, atol=1e-9)
    valid = ipm.valid_bev_mask
    assert valid.any() and not valid.all()
    np.testing.assert_allclose(np.stack((ipm.map_u, ipm.map_v), axis=-1)[valid], uv[valid.ravel()], atol=4e-5)

    def checker(x, y):
        return (np.floor((x + 0.1) / 4) + np.floor((y + 0.1) / 1.5)) % 2

    v, u = np.indices((camera.intrinsics.height, camera.intrinsics.width))
    delta = v - camera.intrinsics.cy
    source_x = np.divide(1.6 * camera.intrinsics.fy, delta, out=np.zeros_like(v, dtype=float), where=delta > 0)
    source_y = (camera.intrinsics.cx - u) * source_x / camera.intrinsics.fx
    rgb = np.stack((checker(source_x, source_y) * 200, u * 0.5, v * 0.25), axis=-1).astype(np.float32)
    warped, usable = ipm.warp_image_to_bev(rgb)
    np.testing.assert_array_equal(usable, valid)
    np.testing.assert_allclose(warped[valid, 1], ipm.map_u[valid] * 0.5, atol=0.009)
    np.testing.assert_allclose(warped[valid, 2], ipm.map_v[valid] * 0.25, atol=0.005)
    interior = valid & (np.abs((x + 0.1) % 4 - 2) < 1) & (np.abs((y + 0.1) % 1.5 - 0.75) < 0.4)
    assert interior.sum() > 100
    np.testing.assert_array_equal(warped[interior, 0], checker(x[interior], y[interior]) * 200)


def test_ipm_nearest_labels_ignore_and_source_exclusions(camera):
    grid = BEVGridSpec(2, 20, -5, 5, 0.2)
    ipm = IPMTransformer(camera, grid)
    height, width = camera.intrinsics.height, camera.intrinsics.width
    rows, cols = np.indices((height, width))
    labels = np.array([7, 19, 2**62 + 101], dtype=np.int64)[(rows + cols) % 3]
    # Reference lookup uses exact integer-coordinate sampling of the precomputed maps.
    output, valid = ipm.warp_mask_to_bev(labels)
    expected = labels[np.rint(ipm.map_v[valid]).astype(int), np.rint(ipm.map_u[valid]).astype(int)]
    np.testing.assert_array_equal(output[valid], expected)
    assert set(np.unique(output)) == {7, 19, 2**62 + 101, 255}
    assert (output[~valid] == 255).all()

    src_valid = np.ones_like(labels, dtype=bool)
    eligible = valid & (ipm.map_u % 1 > 0.2) & (ipm.map_u % 1 < 0.8) & (ipm.map_v % 1 > 0.2)
    i, j = np.argwhere(eligible)[0]
    src_valid[int(ipm.map_v[i, j]), int(ipm.map_u[i, j])] = False
    rgb = np.ones((height, width, 3), dtype=np.uint8) * 200
    masked_rgb, usable = ipm.warp_image_to_bev(rgb, valid_image_mask=src_valid)
    assert not usable[i, j] and (masked_rgb[i, j] == 0).all()
    for key in ("ego_exclusion_mask", "elevated_pixel_mask"):
        masked = IPMTransformer(camera, grid, **{key: ~src_valid})
        assert not masked.valid_bev_mask[i, j]
    missing_labels, missing_valid = ipm.warp_mask_to_bev(labels, ignore_value=-1, valid_image_mask=np.zeros_like(src_valid))
    assert not missing_valid.any() and (missing_labels == -1).all()


def test_ipm_sloped_distorted_and_non_metric_profiles(camera):
    ground = GroundPlane.from_vehicle_plane().perturb_slope(-0.018, 0.01)
    intrinsics = replace(camera.intrinsics, distortion_model="radtan", distortion_coeffs=(0.06, -0.02, 0.001, 0.002),
                         rectification_status=RectificationStatus.UNRECTIFIED)
    camera = replace(_make_profile(intrinsics=intrinsics, pitch=0.09), calibration_status=CalibrationStatus.ESTIMATED,
                     spatial_mode_capability="non_metric")
    assert camera.is_projectable and not camera.is_metric_valid
    ipm = IPMTransformer(camera, BEVGridSpec(4, 25, -3, 3, 0.5), ground_plane_vehicle=ground)
    r, c = np.nonzero(ipm.valid_bev_mask)
    assert len(r) > 100
    x, y = ipm.grid_spec.bev_rc_to_vehicle_xy(r, c)
    z = -(ground.normal[0] * x + ground.normal[1] * y + ground.offset_d) / ground.normal[2]
    uv, valid, _ = project_vehicle_to_image(np.column_stack((x, y, z)), camera)
    assert valid.all()
    np.testing.assert_allclose(np.column_stack((ipm.map_u[r, c], ipm.map_v[r, c])), uv, atol=4e-5)
    polygon = ipm.compute_bev_fov_polygon(max_range_m=12)
    assert len(polygon) >= 3 and all(np.hypot(x, y) <= 12 for x, y in polygon)
    assert ipm.compute_bev_fov_polygon(max_range_m=1) == []
    with pytest.raises(ValueError, match="missing_calibration"):
        IPMTransformer(make_missing_camera_profile())


def test_jacobian_agrees_with_seeded_monte_carlo(camera):
    # Compare the methods where the range response is locally linear.
    uv, _, _ = project_vehicle_to_image([7.5, 1.1, 0], camera)
    jacobian = propagate_ground_projection_uncertainty(*uv, camera)
    mc = propagate_ground_projection_uncertainty(*uv, camera, method="monte_carlo", mc_samples=6000, seed=42)
    np.testing.assert_allclose(jacobian.cov_xy_m2, mc.cov_xy_m2, rtol=0.12, atol=0.025)
    assert jacobian.reliability_status == mc.reliability_status == "reliable"
    assert jacobian.bound_x_m == pytest.approx(1.96 * jacobian.sigma_x_m)
    assert not jacobian.is_calibrated_probability_interval and not mc.is_calibrated_probability_interval
    assert mc.assumed_distributions["mc_valid_samples"] == 6000


def _isolated_uncertainty(**kwargs):
    return replace(UncertaintyConfig(pixel_sigma_u=0, pixel_sigma_v=0, camera_height_sigma_m=0,
                                     pitch_sigma_rad=0, roll_sigma_rad=0, ground_slope_sigma_rad=0), **kwargs)


def test_longitudinal_pixel_uncertainty_grows_quadratically_with_range(camera):
    config = _isolated_uncertainty(pixel_sigma_v=3.5)
    estimates = []
    for x in [12, 24, 40]:
        uv, _, _ = project_vehicle_to_image([x, 0, 0], camera)
        estimate = propagate_ground_projection_uncertainty(*uv, camera, config)
        assert estimate.sigma_x_m == pytest.approx(3.5 * x*x / (1.6 * camera.intrinsics.fy), rel=1e-7)
        estimates.append(estimate.sigma_x_m)
    assert estimates[1] / estimates[0] == pytest.approx(4.0, rel=1e-7)
    assert estimates[2] > estimates[1]


def test_pitch_and_slope_uncertainty_match_external_perturbations():
    position = (0.5, 0.3, 1.6)
    camera = _make_profile(position=position, pitch=0.07, roll=0.025, yaw=0.02)
    uv, _, _ = project_vehicle_to_image([16, 1.6, 0], camera)
    pitch_config = _isolated_uncertainty(pitch_sigma_rad=0.006)
    slope_config = _isolated_uncertainty(ground_slope_sigma_rad=0.012)
    delta = 1e-5
    pitches = [_make_profile(position=position, pitch=0.07 + d, roll=0.025, yaw=0.02) for d in (delta, -delta)]
    pitch_samples = [project_pixel_to_ground(*uv, p).x_forward_m for p in pitches]
    plane = GroundPlane.from_vehicle_plane()
    slope_samples = [project_pixel_to_ground(*uv, camera, plane.perturb_slope(d, 0)).x_forward_m for d in (delta, -delta)]
    for config, samples, sigma in [(pitch_config, pitch_samples, 0.006), (slope_config, slope_samples, 0.012)]:
        estimate = propagate_ground_projection_uncertainty(*uv, camera, config)
        expected = abs(samples[0] - samples[1]) * sigma / (2 * delta)
        assert estimate.sigma_x_m == pytest.approx(expected, rel=1e-6)


def test_uncertainty_reliability_flags_and_staleness_covariance(camera):
    uv, _, _ = project_vehicle_to_image([12, -2, 0], camera)
    config = UncertaintyConfig()
    nominal = propagate_ground_projection_uncertainty(*uv, camera, config)
    stale = propagate_ground_projection_uncertainty(*uv, camera, config, staleness_sec=0.5, pose_available=False)
    assert stale.sigma_x_m**2 == pytest.approx(nominal.sigma_x_m**2 + 0.25 * (3.5**2 + 0.15**2))
    assert stale.sigma_y_m**2 == pytest.approx(nominal.sigma_y_m**2 + 0.25 * (0.8**2 + 0.10**2))
    assert stale.reliability_status == "degraded" and {"stale_input", "pose_unavailable"} <= set(stale.uncertainty_reasons)
    occluded = propagate_ground_projection_uncertainty(*uv, camera, occluded_contact=True, ground_plane_consistent=False)
    assert occluded.reliability_status == "unreliable"
    assert {"occluded_ground_contact", "inconsistent_ground_plane"} <= set(occluded.uncertainty_reasons)
    weak = propagate_ground_projection_uncertainty(*uv, camera, detection_confidence=0.3)
    assert weak.sigma_x_m > nominal.sigma_x_m and weak.sigma_y_m > nominal.sigma_y_m
    estimated = replace(camera, calibration_status=CalibrationStatus.ESTIMATED, spatial_mode_capability="non_metric")
    unreliable = propagate_ground_projection_uncertainty(*uv, estimated, replace(config, max_reliable_sigma_x_m=0.01))
    assert unreliable.reliability_status == "unreliable"
    assert {"estimated_calibration", "uncertainty_exceeds_threshold"} <= set(unreliable.uncertainty_reasons)
    assert propagate_ground_projection_uncertainty(*uv, estimated).reliability_status == "degraded"
    missing = propagate_ground_projection_uncertainty(*uv, make_missing_camera_profile())
    assert missing.reliability_status == "unknown" and missing.uncertainty_reasons == ["missing_calibration"]
    assert missing.sigma_x_m is None and missing.cov_xy_m2 is None
    assert not missing.is_calibrated_probability_interval


def test_uncertainty_rejects_near_horizon_and_crossing_monte_carlo_samples(camera):
    estimate = propagate_ground_projection_uncertainty(320, 205, camera)
    assert estimate.reliability_status == "unreliable" and estimate.uncertainty_reasons == ["near_horizon"]
    assert estimate.bound_x_m is None and estimate.bound_y_m is None
    estimate = propagate_ground_projection_uncertainty(
        320, 230, camera, _isolated_uncertainty(pitch_sigma_rad=0.3), method="monte_carlo", seed=42,
    )
    assert estimate.reliability_status == "unreliable" and estimate.cov_xy_m2 is None
    assert "monte_carlo_samples_outside_projection" in estimate.uncertainty_reasons
    with pytest.raises(ValueError, match="confidence"):
        propagate_ground_projection_uncertainty(320, 230, camera, detection_confidence=1.1)
    with pytest.raises(ValueError, match="two samples"):
        propagate_ground_projection_uncertainty(320, 230, camera, method="monte_carlo", mc_samples=1)


def test_empirical_box_and_mahalanobis_coverage():
    points = np.array([[0, 0], [2, 0], [0, 2], [2, 2], [1, 1]])
    coverage = compute_empirical_coverage(points, np.zeros_like(points), 1.0, np.ones(5), np.eye(2))
    assert coverage == {"coverage_x": 3/5, "coverage_y": 3/5, "coverage_joint_box": 2/5,
                        "coverage_mahalanobis_ellipse": 4/5}
    singular = np.broadcast_to(np.diag([1, 0]), (5, 2, 2))
    assert compute_empirical_coverage(points, np.zeros_like(points), 1, 1, singular)["coverage_mahalanobis_ellipse"] == 2/5
    with pytest.raises(ValueError, match="semidefinite"):
        compute_empirical_coverage(points, np.zeros_like(points), 1, 1, np.diag([1, -1]))


@pytest.mark.parametrize("suffix", [".yaml", ".json"])
def test_registry_serialization_and_extrinsics_as_authoritative_pose(calibration_dir, suffix):
    profile = _make_profile(position=(0.2, -0.4, 1.6), pitch=-0.05, roll=0.1)
    entry = profile.to_dict()
    entry["pitch_rad"] = 0.05
    entry["calibration_uncertainty"] = {"pitch_sigma_rad": 0.01, "notes": "synthetic"}
    missing = make_missing_camera_profile()
    registry = {"profiles": {profile.camera_id: entry, missing.camera_id: missing.to_dict()}}
    path = calibration_dir / ("cameras" + suffix)
    path.write_text(json.dumps(registry) if suffix == ".json" else yaml.safe_dump(registry), encoding="utf-8")
    loaded = load_camera_registry(path)
    analytical = loaded[profile.camera_id]
    assert analytical.is_metric_valid and analytical.pitch_rad == pytest.approx(-0.05)
    serialized = analytical.to_dict()
    assert serialized["calibration_uncertainty"] == entry["calibration_uncertainty"]
    path.write_text(json.dumps({"profiles": {analytical.camera_id: serialized}}), encoding="utf-8")
    assert load_camera_registry(path)[analytical.camera_id].to_dict() == serialized
    assert loaded[missing.camera_id].to_dict() == missing.to_dict()
    resized = analytical.for_image_resolution(320, 300)
    np.testing.assert_allclose(resized.intrinsics.K, np.diag([0.5, 0.75, 1]) @ analytical.intrinsics.K)
    assert resized.native_resolution_wh == (320, 300)


def test_phase03_generated_registry_when_available(calibration_dir, camera):
    path = Path(__file__).resolve().parents[1] / "configs" / "phase03_cameras.yaml"
    fallback = not path.is_file()
    if fallback:
        path = calibration_dir / "cameras.yaml"
        camera = replace(camera, camera_id="synthetic_pinhole_benchmark")
        missing = make_missing_camera_profile("uncalibrated_missing_fallback")
        path.write_text(yaml.safe_dump({"profiles": {p.camera_id: p.to_dict() for p in (camera, missing)}}), encoding="utf-8")
    profiles = load_camera_registry(path)
    synthetic = profiles["synthetic_pinhole_benchmark"]
    assert synthetic.is_metric_valid
    uv, valid, _ = project_vehicle_to_image([18, 2, 0], synthetic)
    assert valid
    projected = project_pixel_to_ground(*uv, synthetic)
    assert projected.valid
    np.testing.assert_allclose([projected.x_forward_m, projected.y_lateral_m], [18, 2], atol=1e-6)
    assert not profiles["uncalibrated_missing_fallback"].is_projectable
    if not fallback:
        nominal = profiles["comma2k19_eon_nominal"]
        assert nominal.calibration_status is CalibrationStatus.ESTIMATED
        assert nominal.is_projectable and not nominal.is_metric_valid and nominal.has_visible_ego_hood
        if "kitti_tracking_0014" in profiles:
            assert profiles["kitti_tracking_0014"].is_metric_valid
        assert not replace(nominal, calibration_status=CalibrationStatus.VERIFIED,
                           spatial_mode_capability="metric_estimated").is_metric_valid


def test_registry_rejects_unsupported_distortion(calibration_dir, camera):
    invalid = camera.to_dict()
    invalid["distortion_model"] = "fisheye"
    path = calibration_dir / "bad.yaml"
    path.write_text(yaml.safe_dump({"profiles": {camera.camera_id: invalid}}), encoding="utf-8")
    with pytest.raises(ValueError, match="analytical.*unsupported distortion"):
        load_camera_registry(path)


@pytest.mark.parametrize("layout", ["tracking", "raw"])
def test_kitti_parsers_compose_rectification_baseline_and_sensor_height(calibration_dir, layout):
    k = np.array([[650, 0, 620], [0, 660, 180], [0, 0, 1]])
    baseline = np.array([-0.05, 0.01, 0.004])
    projection = np.column_stack((k, k @ baseline))
    rectification = rotation_from_euler_zyx(0.012, -0.023, 0.031)
    velo_rotation = R_CAMERA_FROM_VEHICLE_NOMINAL
    velo_translation = np.array([0.018, -0.07, -0.31])
    imu = np.column_stack((np.eye(3), [0.001, 0.002, 0.003]))
    height = 1.91

    def line(key, values):
        return f"{key} " + " ".join(str(value) for value in np.ravel(values)) + "\n"

    if layout == "tracking":
        file = calibration_dir / "0000.txt"
        file.write_text(line("P2:", projection) + line("R_rect", rectification)
                        + line("Tr_velo_cam", np.column_stack((velo_rotation, velo_translation)))
                        + line("Tr_imu_velo", imu), encoding="utf-8")
        profile = parse_kitti_tracking_calib(file, "tracking", (1242, 375), height)
    else:
        (calibration_dir / "calib_cam_to_cam.txt").write_text(
            "calib_time: 09-Jan-2012 13:50:38\n" + line("S_rect_02:", [1242, 375])
            + line("P_rect_02:", projection) + line("R_rect_00:", rectification), encoding="utf-8",
        )
        (calibration_dir / "calib_velo_to_cam.txt").write_text(line("R:", velo_rotation) + line("T:", velo_translation), encoding="utf-8")
        assert parse_kitti_raw_calib(calibration_dir, "raw", height).tr_imu_to_velo is None
        (calibration_dir / "calib_imu_to_velo.txt").write_text(line("R:", imu[:, :3]) + line("T:", imu[:, 3]), encoding="utf-8")
        profile = parse_kitti_raw_calib(calibration_dir, "raw", height)

    assert profile.calibration_status is CalibrationStatus.VERIFIED and profile.is_metric_valid
    assert profile.rectification_status is RectificationStatus.RECTIFIED
    assert profile.native_resolution_wh == (1242, 375)
    assert "assumed Velodyne height 1.91 m" in profile.calibration_source
    np.testing.assert_allclose(profile.tr_imu_to_velo, imu)
    np.testing.assert_allclose(profile.projection_matrix_P2, projection)
    point = np.array([17.0, 1.4, 0.0])
    velo = point - [0, 0, height]
    rect0 = rectification @ (velo_rotation @ velo + velo_translation)
    expected_cam = rect0 + baseline
    actual_cam = vehicle_to_kitti_cam(point, profile.extrinsics_cam_from_vehicle)
    np.testing.assert_allclose(actual_cam, expected_cam, atol=1e-12)
    np.testing.assert_allclose(kitti_cam_to_vehicle(actual_cam, profile.extrinsics_vehicle_from_cam), point, atol=1e-12)
    expected_uvz = projection @ np.append(rect0, 1)
    actual_uv, _, _ = project_vehicle_to_image(point, profile)
    np.testing.assert_allclose(actual_uv, expected_uvz[:2] / expected_uvz[2], atol=1e-9)
    resized = profile.for_image_resolution(621, 300)
    np.testing.assert_allclose(resized.projection_matrix_P2, np.diag([0.5, 0.8, 1]) @ projection)


def test_kitti_rejects_missing_required_calibration(calibration_dir):
    bad_file = calibration_dir / "partial.txt"
    bad_file.write_text("P2: 1 0 0 0 0 1 0 0 0 0 1 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="R_rect"):
        parse_kitti_tracking_calib(bad_file, "partial", (1242, 375))
