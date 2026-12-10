"""Canonical image, camera, vehicle, and dataset coordinate frames."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from .transforms import RigidTransform


class CoordinateFrame(str, Enum):
    """Canonical and dataset-native frame identifiers.

    Image pixels have a top-left origin, with u right and v down. OpenCV,
    KITTI rectified cameras, and comma2k19 view share right/down/forward axes.
    Vehicle and KITTI Velodyne share forward/left/up axes. The vehicle origin
    is on the ground (z = 0); the Velodyne origin is at the sensor. The comma
    device uses forward/right/down axes. The comma global poses use ECEF.
    """

    IMAGE_PIXEL = "image_pixel"
    CAMERA_OPENCV = "camera_opencv"
    VEHICLE_EGO = "vehicle_ego"
    COMMA2K19_DEVICE = "comma2k19_device"
    COMMA2K19_VIEW = "comma2k19_view"
    COMMA2K19_GLOBAL_ECEF = "comma2k19_global_ecef"
    KITTI_RECTIFIED_CAMERA = "kitti_rectified_camera"
    KITTI_VELODYNE = "kitti_velodyne"


_ROTATION_TOLERANCE = 1e-5


def validate_rotation_matrix(rotation: ArrayLike) -> NDArray[np.float64]:
    """Return a finite 3×3 rotation or raise for a matrix outside SO(3)."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("rotation must be a finite (3, 3) matrix")
    with np.errstate(over="ignore", invalid="ignore"):
        orthogonality_error = np.linalg.norm(matrix.T @ matrix - np.eye(3))
    if not orthogonality_error < _ROTATION_TOLERANCE or np.linalg.det(matrix) <= 0:
        raise ValueError("rotation must be orthogonal with determinant +1 (SO(3))")
    return matrix


def _constant_rotation(rows: ArrayLike) -> NDArray[np.float64]:
    matrix = validate_rotation_matrix(rows)
    matrix.setflags(write=False)
    return matrix


R_VEHICLE_FROM_CAMERA_NOMINAL = _constant_rotation([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
R_CAMERA_FROM_VEHICLE_NOMINAL = _constant_rotation(R_VEHICLE_FROM_CAMERA_NOMINAL.T)
R_VEHICLE_FROM_COMMA_DEVICE = _constant_rotation(np.diag([1, -1, -1]))
R_CAMERA_FROM_COMMA_DEVICE = _constant_rotation([[0, 1, 0], [0, 0, 1], [1, 0, 0]])


def kitti_cam_to_vehicle(
    points: ArrayLike, T_vehicle_from_cam: RigidTransform
) -> NDArray[np.float64]:
    """Convert rectified camera points with the supplied camera-to-vehicle pose."""
    return T_vehicle_from_cam.transform_points(points)


def vehicle_to_kitti_cam(
    points: ArrayLike, T_cam_from_vehicle: RigidTransform
) -> NDArray[np.float64]:
    """Convert vehicle points with the supplied vehicle-to-rectified-camera pose."""
    return T_cam_from_vehicle.transform_points(points)


def kitti_velo_to_vehicle(points: ArrayLike, velo_height_m: float) -> NDArray[np.float64]:
    """Shift aligned Velodyne axes to the origin under the sensor on the ground."""
    from .transforms import RigidTransform

    height = float(velo_height_m)
    if not np.isfinite(height) or height <= 0:
        raise ValueError("Velodyne height must be finite and positive")
    return RigidTransform(np.eye(3), [0, 0, height]).transform_points(points)
