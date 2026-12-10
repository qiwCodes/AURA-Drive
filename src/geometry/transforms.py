"""Rigid transforms and right-handed rotation conventions for offline geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

from .coordinate_frames import R_VEHICLE_FROM_CAMERA_NOMINAL, validate_rotation_matrix


@dataclass(frozen=True, eq=False)
class RigidTransform:
    """Active transform p_target = rotation @ p_source + translation."""

    rotation: NDArray[np.float64]
    translation: NDArray[np.float64]

    def __post_init__(self) -> None:
        rotation = validate_rotation_matrix(self.rotation).copy()
        translation = np.array(self.translation, dtype=np.float64, copy=True)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError("translation must be a finite (3,) vector")
        # Remove rounding from serialized calibration before using R.T as R^-1.
        if np.linalg.norm(rotation.T @ rotation - np.eye(3)) > 1e-12:
            u, _, vh = np.linalg.svd(rotation)
            rotation = u @ vh
        rotation.setflags(write=False)
        translation.setflags(write=False)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)

    def as_matrix(self) -> NDArray[np.float64]:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = self.rotation
        matrix[:3, 3] = self.translation
        return matrix

    @classmethod
    def from_matrix(cls, matrix: ArrayLike) -> RigidTransform:
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("homogeneous transform must be a finite (4, 4) matrix")
        if not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-12):
            raise ValueError("homogeneous transform last row must be [0, 0, 0, 1]")
        return cls(matrix[:3, :3], matrix[:3, 3])

    def inverse(self) -> RigidTransform:
        rotation = self.rotation.T
        return RigidTransform(rotation, -(rotation @ self.translation))

    def compose(self, other: RigidTransform) -> RigidTransform:
        """Apply other first, then this transform."""
        return RigidTransform(
            self.rotation @ other.rotation, self.transform_points(other.translation)
        )

    __matmul__ = compose

    def transform_vectors(self, vecs: ArrayLike) -> NDArray[np.float64]:
        vectors = np.asarray(vecs, dtype=np.float64)
        if vectors.ndim not in (1, 2) or vectors.shape[-1] != 3:
            raise ValueError("vectors must have shape (3,) or (N, 3)")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors must be finite")
        return vectors @ self.rotation.T

    def transform_points(self, pts: ArrayLike) -> NDArray[np.float64]:
        return self.transform_vectors(pts) + self.translation


def rotation_from_euler_zyx(
    roll: float, pitch: float, yaw: float
) -> NDArray[np.float64]:
    """Return Rz(yaw) @ Ry(pitch) @ Rx(roll) for intrinsic ZYX radians.

    In vehicle axes, positive yaw turns left, positive pitch tips the nose
    down, and positive roll tips the right side down.
    """
    angles = np.asarray([yaw, pitch, roll], dtype=np.float64)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("roll, pitch, and yaw must be finite scalars")
    return Rotation.from_euler("ZYX", angles).as_matrix()


def euler_zyx_from_rotation(rotation: ArrayLike) -> tuple[float, float, float]:
    """Return (roll, pitch, yaw), choosing zero roll at gimbal lock."""
    matrix = validate_rotation_matrix(rotation)
    cos_pitch = np.hypot(matrix[0, 0], matrix[1, 0])
    pitch = np.arctan2(-matrix[2, 0], cos_pitch)
    if cos_pitch < 1e-12:
        return 0.0, float(pitch), float(np.arctan2(-matrix[0, 1], matrix[1, 1]))
    roll = np.arctan2(matrix[2, 1], matrix[2, 2])
    yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
    return float(roll), float(pitch), float(yaw)


def normalize_quaternion_wxyz(quaternion: ArrayLike) -> NDArray[np.float64]:
    """Normalize a finite nonzero Hamilton quaternion in scalar-first order."""
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("quaternion must be a finite (4,) vector in wxyz order")
    magnitude = np.max(np.abs(quaternion))
    if magnitude == 0:
        raise ValueError("quaternion must be nonzero")
    scaled = quaternion / magnitude
    return scaled / np.linalg.norm(scaled)


def rotation_from_quaternion_wxyz(quaternion: ArrayLike) -> NDArray[np.float64]:
    """Apply the active Hamilton rotation used by comma2k19 quat2rot."""
    return Rotation.from_quat(normalize_quaternion_wxyz(quaternion), scalar_first=True).as_matrix()


def quaternion_wxyz_from_rotation(rotation: ArrayLike) -> NDArray[np.float64]:
    """Return a unit Hamilton quaternion with SciPy's canonical sign."""
    return Rotation.from_matrix(validate_rotation_matrix(rotation)).as_quat(
        canonical=True, scalar_first=True
    )


def camera_extrinsics_from_mount(
    position_in_vehicle_m: ArrayLike,
    roll_rad: float,
    pitch_rad: float,
    yaw_rad: float,
) -> tuple[RigidTransform, RigidTransform]:
    """Return (camera from vehicle, vehicle from camera) for the supplied mount."""
    mount_rotation = rotation_from_euler_zyx(roll_rad, pitch_rad, yaw_rad)
    vehicle_from_cam = RigidTransform(
        mount_rotation @ R_VEHICLE_FROM_CAMERA_NOMINAL, position_in_vehicle_m
    )
    return vehicle_from_cam.inverse(), vehicle_from_cam
