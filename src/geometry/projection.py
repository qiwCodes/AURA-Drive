"""Pinhole and plumb-bob projection for offline ground-plane geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .camera_model import CameraIntrinsics, CameraProfile, _image_dimensions
from .ground_plane import GroundPlane, _horizon_rows_for_columns
from .transforms import RigidTransform

_PARALLEL_EPS = 1e-10
_MIN_CAMERA_DEPTH = 1e-6


@dataclass
class ProjectionResult:
    """Vehicle intersection with planar range measured from the ego origin."""

    x_forward_m: float | None
    y_lateral_m: float | None
    z_up_m: float | None
    valid: bool
    reason: str
    ray_ground_angle_rad: float | None
    horizon_margin_px: float | None
    range_m: float | None


def _normalize_rows(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    scale = np.max(np.abs(vectors), axis=1, keepdims=True)
    scaled = np.divide(vectors, scale, out=np.full_like(vectors, np.nan), where=np.isfinite(scale) & (scale > 0))
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def _unit_camera_rays(uv: NDArray[np.float64], intrinsics: CameraIntrinsics) -> NDArray[np.float64]:
    xy = intrinsics._normalized_from_pixels(uv)
    return _normalize_rows(np.column_stack((xy, np.ones(len(xy)))))


def pixel_to_camera_ray(uv: ArrayLike, intrinsics: CameraIntrinsics) -> NDArray[np.float64]:
    """Convert a pixel (2,) or array (N, 2) to unit OpenCV camera rays."""
    pixels = np.asarray(uv, dtype=np.float64)
    if pixels.ndim not in (1, 2) or pixels.shape[-1] != 2 or not np.isfinite(pixels).all():
        raise ValueError("pixels must be finite with shape (2,) or (N, 2)")
    rays = _unit_camera_rays(np.atleast_2d(pixels), intrinsics)
    if not np.isfinite(rays).all():
        raise ValueError("cannot resolve a finite ray from the supplied pixels and intrinsics")
    return rays[0] if pixels.ndim == 1 else rays


def camera_ray_to_vehicle_ray(rays_cam: ArrayLike, T_vehicle_from_cam: RigidTransform) -> NDArray[np.float64]:
    """Rotate unit directions into vehicle axes, preserving scalar/batch shape."""
    rays = np.asarray(rays_cam, dtype=np.float64)
    if rays.ndim not in (1, 2) or rays.shape[-1] != 3:
        raise ValueError("rays must have shape (3,) or (N, 3)")
    normalized = _normalize_rows(np.atleast_2d(rays))
    if not np.isfinite(normalized).all():
        raise ValueError("rays must be finite and nonzero")
    rotated = T_vehicle_from_cam.transform_vectors(normalized)
    return rotated[0] if rays.ndim == 1 else rotated


def _resolve_ground_plane(profile: CameraProfile, plane: GroundPlane | None = None) -> GroundPlane:
    if plane is None:
        normal, offset = profile.ground_plane_vehicle_normal, profile.ground_plane_vehicle_d
        if normal is None or offset is None:
            raise ValueError("profile must supply a ground plane normal and offset")
        plane = GroundPlane.from_vehicle_plane(normal, offset)
    if not isinstance(plane, GroundPlane) or plane.frame != "vehicle" or abs(plane.normal[2]) < _PARALLEL_EPS:
        raise ValueError("projection requires a nonvertical ground plane in vehicle coordinates")
    if plane.normal[2] < 0:
        return GroundPlane.from_vehicle_plane(-plane.normal, -plane.offset_d)
    return plane


def _ray_plane_parameters(
    rays: NDArray[np.float64], origins: NDArray[np.float64],
    normals: NDArray[np.float64], offset: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the signed directional derivative and distance along each unit ray."""
    incidence = np.sum(rays * normals, axis=-1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        distance = np.sum(origins * normals, axis=-1) + offset
        along = np.divide(-distance, incidence, out=np.full_like(incidence, np.nan),
                          where=np.abs(incidence) > _PARALLEL_EPS)
    return incidence, along


def _horizon_margins(
    uv: NDArray[np.float64], intrinsics: CameraIntrinsics, normal_cam: NDArray[np.float64],
    incidence: NDArray[np.float64],
) -> NDArray[np.float64]:
    line = intrinsics.K_inv.T @ normal_cam
    if np.all(np.abs(normal_cam[:2]) < 1e-12):
        # A camera pointing straight at (or away from) the plane has no finite horizon.
        return np.full(len(uv), np.inf)
    line_norm = np.hypot(line[0], line[1])
    if not intrinsics.has_distortion:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            # Use horizontal clearance if the image line is vertical.
            denominator = abs(line[1]) if abs(line[1]) > 1e-12 * line_norm else line_norm
            return -(uv @ line[:2] + line[2]) / denominator
    columns, inverse = np.unique(uv[:, 0], return_inverse=True)
    rows = _horizon_rows_for_columns(columns, intrinsics, normal_cam)[inverse]
    with np.errstate(over="ignore", invalid="ignore"):
        return np.copysign(np.abs(uv[:, 1] - rows), -incidence)


class _GroundProjection(NamedTuple):
    xyz: NDArray[np.float64]
    valid: NDArray[np.bool_]
    reasons: NDArray[np.object_]
    angles: NDArray[np.float64]
    margins: NDArray[np.float64]


def _validate_projection_limits(
    min_margin: float, x_bounds: tuple[float, float], y_bounds: tuple[float, float],
) -> None:
    if (not np.isfinite([min_margin, *x_bounds, *y_bounds]).all() or min_margin < 0
            or x_bounds[0] > x_bounds[1] or y_bounds[0] > y_bounds[1]):
        raise ValueError("projection requires finite ordered bounds and a nonnegative horizon margin")


def _ground_intersections(
    pixels: NDArray[np.float64], intrinsics: CameraIntrinsics,
    vehicle_from_cam: RigidTransform, plane: GroundPlane,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    rays_cam = _unit_camera_rays(pixels, intrinsics)
    rays = rays_cam @ vehicle_from_cam.rotation.T
    origin = vehicle_from_cam.translation
    incidence, along = _ray_plane_parameters(rays, origin, plane.normal, plane.offset_d)
    with np.errstate(over="ignore", invalid="ignore"):
        return origin + along[:, None] * rays, incidence, along * rays_cam[:, 2]


def _inside_bounds(
    points: NDArray[np.float64], x_bounds: tuple[float, float], y_bounds: tuple[float, float],
) -> NDArray[np.bool_]:
    x, y, z = points.T
    return (np.isfinite(z) & (x >= x_bounds[0]) & (x <= x_bounds[1])
            & (y >= y_bounds[0]) & (y <= y_bounds[1]))


def _project_ground(
    uv: NDArray[np.float64], profile: CameraProfile, plane: GroundPlane | None,
    min_margin: float, x_bounds: tuple[float, float], y_bounds: tuple[float, float],
) -> _GroundProjection:
    xyz = np.full((len(uv), 3), np.nan)
    angles = np.full(len(uv), np.nan)
    margins = np.full(len(uv), np.nan)
    reasons = np.full(len(uv), "non_finite_input", dtype=object)
    finite = np.isfinite(uv).all(axis=1)
    calibration_error = profile._projection_error()
    if calibration_error is not None:
        reasons[finite] = calibration_error
        return _GroundProjection(xyz, reasons == "ok", reasons, angles, margins)
    try:
        plane = _resolve_ground_plane(profile, plane)
    except (TypeError, ValueError):
        reasons[finite] = "invalid_ground_plane"
        return _GroundProjection(xyz, reasons == "ok", reasons, angles, margins)

    intrinsics = profile.intrinsics
    vehicle_from_cam = profile.extrinsics_vehicle_from_cam
    pixels = uv[finite]
    points, incidence, depth = _ground_intersections(pixels, intrinsics, vehicle_from_cam, plane)
    angles[finite] = np.arcsin(np.clip(-incidence, -1, 1))
    normal_cam = plane.normal @ vehicle_from_cam.rotation
    clearance = _horizon_margins(pixels, intrinsics, normal_cam, incidence)
    margins[finite] = clearance

    row_reasons = np.full(len(pixels), "ok", dtype=object)

    def reject(condition: NDArray[np.bool_], reason: str) -> None:
        row_reasons[condition & (row_reasons == "ok")] = reason

    reject(~np.isfinite(incidence), "distortion_inversion_failed" if intrinsics.has_distortion else "out_of_range")
    reject(np.abs(incidence) <= _PARALLEL_EPS, "parallel_to_ground")
    reject(incidence > 0, "above_horizon")
    reject(depth <= _MIN_CAMERA_DEPTH, "behind_camera_or_negative_depth")
    if min_margin > 0:
        reject(~(clearance >= min_margin), "near_horizon")
    reject(~_inside_bounds(points, x_bounds, y_bounds), "out_of_range")
    reasons[finite] = row_reasons
    valid = reasons == "ok"
    xyz[valid] = points[row_reasons == "ok"]
    return _GroundProjection(xyz, valid, reasons, angles, margins)


def project_pixel_to_ground(
    u: float, v: float, profile: CameraProfile, ground_plane_vehicle: GroundPlane | None = None, *,
    min_horizon_margin_px: float = 8.0, min_x_m: float = 0.5, max_x_m: float = 150.0,
    max_abs_y_m: float = 80.0,
) -> ProjectionResult:
    """Intersect a pixel with the ground. Angle and clearance are positive groundward."""
    x_bounds, y_bounds = (min_x_m, max_x_m), (-max_abs_y_m, max_abs_y_m)
    _validate_projection_limits(min_horizon_margin_px, x_bounds, y_bounds)
    result = _project_ground(np.array([[u, v]], dtype=np.float64), profile,
                             ground_plane_vehicle, min_horizon_margin_px, x_bounds, y_bounds)
    valid = bool(result.valid[0])
    x, y, z = (None, None, None)
    distance = None
    if valid:
        x, y, z = map(float, result.xyz[0])
        distance = float(np.hypot(x, y))
    angle, margin = result.angles[0], result.margins[0]
    return ProjectionResult(x, y, z, valid, result.reasons[0],
                            float(angle) if np.isfinite(angle) else None,
                            float(margin) if np.isfinite(margin) else None, distance)


def project_pixels_to_ground_batch(
    uv_nx2: ArrayLike, profile: CameraProfile, ground_plane_vehicle: GroundPlane | None = None, *,
    min_horizon_margin_px: float = 8.0, min_x_m: float = 0.5, max_x_m: float = 150.0,
    max_abs_y_m: float = 80.0,
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.object_]]:
    """Project an (N, 2) array. Invalid rows contain NaNs and a reason code."""
    uv = np.asarray(uv_nx2, dtype=np.float64)
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("pixel batch must have shape (N, 2)")
    x_bounds, y_bounds = (min_x_m, max_x_m), (-max_abs_y_m, max_abs_y_m)
    _validate_projection_limits(min_horizon_margin_px, x_bounds, y_bounds)
    result = _project_ground(uv, profile, ground_plane_vehicle, min_horizon_margin_px, x_bounds, y_bounds)
    return result.xyz, result.valid, result.reasons


def project_vehicle_to_image(
    xyz_veh: ArrayLike, profile: CameraProfile,
) -> tuple[NDArray[np.float64], NDArray[np.bool_] | bool, NDArray[np.float64] | float]:
    """Return pixels, a validity mask, and signed camera depth. Pixels may lie off-image."""
    points = np.asarray(xyz_veh, dtype=np.float64)
    if points.ndim not in (1, 2) or points.shape[-1] != 3:
        raise ValueError("vehicle points must have shape (3,) or (N, 3)")
    batch = np.atleast_2d(points)
    uv = np.full((len(batch), 2), np.nan)
    depth = np.full(len(batch), np.nan)
    valid = np.zeros(len(batch), dtype=bool)
    if profile.is_projectable:
        finite = np.isfinite(batch).all(axis=1)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            camera_points = profile.extrinsics_cam_from_vehicle.transform_points(batch[finite])
            depths = camera_points[:, 2]
            visible = np.isfinite(camera_points).all(axis=1) & (depths > _MIN_CAMERA_DEPTH)
            pixels = profile.intrinsics._pixels_from_normalized(camera_points[visible, :2] / depths[visible, None])
        depth[finite] = np.where(np.isfinite(depths), depths, np.nan)
        indices = np.flatnonzero(finite)[visible]
        usable = np.isfinite(pixels).all(axis=1)
        uv[indices[usable]] = pixels[usable]
        valid[indices[usable]] = True
    if points.ndim == 1:
        return uv[0], bool(valid[0]), float(depth[0])
    return uv, valid, depth


def compute_valid_projection_mask(
    profile: CameraProfile, image_hw: tuple[int, int] | None = None, *,
    min_horizon_margin_px: float = 12.0, x_min_m: float = 0.0, x_max_m: float = 50.0,
    y_min_m: float = -12.0, y_max_m: float = 12.0,
) -> NDArray[np.bool_]:
    """Flag pixels with forward ray intersections inside the configured BEV rectangle."""
    if image_hw is None:
        if profile.native_resolution_wh is None:
            raise ValueError("image_hw is required when the profile has no image dimensions")
        width, height = _image_dimensions(*profile.native_resolution_wh)
    else:
        height, width = image_hw
        width, height = _image_dimensions(width, height)
        if (width, height) != profile.native_resolution_wh:
            profile = profile.for_image_resolution(width, height)
    x_bounds, y_bounds = (x_min_m, x_max_m), (y_min_m, y_max_m)
    _validate_projection_limits(min_horizon_margin_px, x_bounds, y_bounds)
    mask = np.zeros((height, width), dtype=bool)
    if not profile.is_projectable:
        return mask
    try:
        plane = _resolve_ground_plane(profile)
    except (TypeError, ValueError):
        return mask
    intrinsics = profile.intrinsics
    vehicle_from_cam = profile.extrinsics_vehicle_from_cam
    normal_cam = plane.normal @ vehicle_from_cam.rotation
    # Process row blocks to limit dense image intermediates.
    columns = np.arange(width, dtype=np.float64)
    rows_per_block = max(1, 131_072 // width)
    for start in range(0, height, rows_per_block):
        stop = min(start + rows_per_block, height)
        pixels = np.empty((stop - start, width, 2), dtype=np.float64)
        pixels[..., 0] = columns
        pixels[..., 1] = np.arange(start, stop)[:, None]
        uv = pixels.reshape(-1, 2)
        points, incidence, depth = _ground_intersections(uv, intrinsics, vehicle_from_cam, plane)
        valid = (incidence < -_PARALLEL_EPS) & (depth > _MIN_CAMERA_DEPTH) & _inside_bounds(points, x_bounds, y_bounds)
        if min_horizon_margin_px > 0:
            clearance = _horizon_margins(uv[valid], intrinsics, normal_cam, incidence[valid])
            valid[valid] = clearance >= min_horizon_margin_px
        mask[start:stop] = valid.reshape(stop - start, width)
    return mask
