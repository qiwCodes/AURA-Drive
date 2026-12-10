"""Ground planes and the vanishing line in an offline camera image."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .camera_model import CameraIntrinsics
from .coordinate_frames import R_CAMERA_FROM_VEHICLE_NOMINAL, R_VEHICLE_FROM_CAMERA_NOMINAL
from .transforms import RigidTransform, camera_extrinsics_from_mount, rotation_from_euler_zyx


@dataclass(frozen=True, eq=False)
class GroundPlane:
    """Plane with unit normal and equation normal @ point + offset_d = 0."""

    normal: NDArray[np.float64]
    offset_d: float
    frame: str

    def __post_init__(self) -> None:
        normal = np.asarray(self.normal, dtype=np.float64)
        offset = float(self.offset_d)
        if self.frame not in {"vehicle", "camera"}:
            raise ValueError("ground plane frame must be 'vehicle' or 'camera'")
        if normal.shape != (3,) or not np.isfinite(normal).all() or not np.isfinite(offset):
            raise ValueError("ground plane needs a finite (3,) normal and finite offset")
        scale = float(np.max(np.abs(normal)))
        if scale == 0:
            raise ValueError("ground plane normal must be nonzero")
        normal = normal / scale
        length = float(np.linalg.norm(normal))
        offset = (offset / length) / scale
        if not np.isfinite(offset):
            raise ValueError("normalized ground plane offset must be finite")
        normal /= length
        normal.setflags(write=False)
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "offset_d", offset)

    @classmethod
    def from_vehicle_plane(cls, normal: ArrayLike = (0, 0, 1), offset_d: float = 0.0) -> GroundPlane:
        return cls(normal, offset_d, "vehicle")

    @classmethod
    def from_height_and_slope(
        cls, camera_height_m: float, pitch_rad: float = 0.0, roll_rad: float = 0.0
    ) -> GroundPlane:
        """Express flat vehicle ground in a camera with the given height and tilt."""
        if not np.isfinite(camera_height_m) or camera_height_m <= 0:
            raise ValueError("camera height must be finite and positive")
        cam_from_vehicle, _ = camera_extrinsics_from_mount(
            [0, 0, camera_height_m], roll_rad, pitch_rad, 0.0
        )
        return cls.from_vehicle_plane().to_camera_frame(cam_from_vehicle)

    def to_camera_frame(self, T_cam_from_vehicle: RigidTransform) -> GroundPlane:
        if self.frame != "vehicle":
            raise ValueError("expected a ground plane in the vehicle frame")
        normal = T_cam_from_vehicle.transform_vectors(self.normal)
        offset = self.offset_d - float(normal @ T_cam_from_vehicle.translation)
        return GroundPlane(normal, offset, "camera")

    def signed_distance(self, points: ArrayLike) -> NDArray[np.float64] | float:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim not in (1, 2) or points.shape[-1] != 3 or not np.isfinite(points).all():
            raise ValueError("points must be finite with shape (3,) or (N, 3)")
        distance = points @ self.normal + self.offset_d
        return float(distance) if points.ndim == 1 else distance

    def perturb_slope(
        self, pitch_delta_rad: float, roll_delta_rad: float, height_delta_m: float = 0.0
    ) -> GroundPlane:
        """Rotate about the frame origin, then shift the plane along its new normal.

        Pitch and roll use vehicle axes (nominal vehicle axes in a camera frame).
        Positive height moves the surface in the direction of its normal.
        """
        rotation = rotation_from_euler_zyx(roll_delta_rad, pitch_delta_rad, 0.0)
        if self.frame == "camera":
            rotation = R_CAMERA_FROM_VEHICLE_NOMINAL @ rotation @ R_VEHICLE_FROM_CAMERA_NOMINAL
        return GroundPlane(rotation @ self.normal, self.offset_d - height_delta_m, self.frame)


def _horizon_rows_for_columns(
    columns: NDArray[np.float64], intrinsics: CameraIntrinsics, normal_cam: NDArray[np.float64]
) -> NDArray[np.float64]:
    # n_cam @ K^-1 @ [u, v, 1] == 0 when the ray is parallel to the plane.
    line = intrinsics.K_inv.T @ normal_cam
    if abs(line[1]) <= 1e-12 * np.hypot(line[0], line[1]):
        return np.full(columns.shape, np.nan)

    def ideal_rows(u: NDArray[np.float64]) -> NDArray[np.float64]:
        return -(line[0] * u + line[2]) / line[1]

    if not intrinsics.has_distortion:
        with np.errstate(over="ignore", invalid="ignore"):
            return ideal_rows(columns)

    # Parameterize the ideal vanishing line by ideal u and solve for the
    # point whose distorted u equals the supplied raw image column.
    linear_inverse = intrinsics.K_inv[:2, :2].T
    center = np.array([intrinsics.cx, intrinsics.cy])

    def distorted_horizon(ideal_u: NDArray[np.float64]) -> NDArray[np.float64]:
        uv = np.column_stack((ideal_u, ideal_rows(ideal_u)))
        return intrinsics._pixels_from_normalized((uv - center) @ linear_inverse)

    estimate = columns.copy()
    step_px = 0.01
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(20):
            residual = distorted_horizon(estimate)[:, 0] - columns
            active = np.isfinite(residual) & (np.abs(residual) > 1e-9)
            if not active.any():
                break
            u = estimate[active]
            derivative = (distorted_horizon(u + step_px)[:, 0] - distorted_horizon(u - step_px)[:, 0]) / (2 * step_px)
            delta = np.divide(residual[active], derivative, out=np.full(u.shape, np.nan), where=np.abs(derivative) > 1e-12)
            limit = max(intrinsics.width, intrinsics.height)
            estimate[active] -= np.clip(delta, -limit, limit)
        solution = distorted_horizon(estimate)
        xy = intrinsics._normalized_from_pixels(solution)
        residual = xy @ normal_cam[:2] + normal_cam[2]
        agrees = (np.abs(solution[:, 0] - columns) < 1e-6) & (np.abs(residual) < 1e-8)
    return np.where(agrees, solution[:, 1], np.nan)


def horizon_row_for_column(
    u: float, intrinsics: CameraIntrinsics, T_cam_from_vehicle: RigidTransform,
    ground_plane_vehicle: GroundPlane,
) -> float | None:
    """Return the horizon row, or None if no unique finite row can be resolved."""
    if not np.isfinite(u):
        return None
    normal = ground_plane_vehicle.to_camera_frame(T_cam_from_vehicle).normal
    row = _horizon_rows_for_columns(np.array([u], dtype=np.float64), intrinsics, normal)[0]
    return float(row) if np.isfinite(row) else None
