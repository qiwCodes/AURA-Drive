"""Ego-motion inputs for offline perception and simulation.

Vehicle axes are forward, left, and up. A pose delta describes ego motion in
the previous vehicle frame. Its point transform goes in the opposite direction
and maps static scene geometry from the previous frame into the current one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from math import isfinite
from numbers import Integral
from pathlib import Path

import cv2
import numpy as np

from src.contracts.perception import FramePacket
from src.geometry import (
    R_VEHICLE_FROM_COMMA_DEVICE,
    RigidTransform,
    euler_zyx_from_rotation,
    rotation_from_euler_zyx,
    rotation_from_quaternion_wxyz,
)


class EgoMotionSource(str, Enum):
    RECORDED_POSE_KITTI_OXTS = "recorded_pose_kitti_oxts"
    RECORDED_POSE_COMMA2K19 = "recorded_pose_comma2k19"
    SYNTHETIC_GROUND_TRUTH = "synthetic_ground_truth"
    VISUAL_ODOMETRY_ESTIMATED = "visual_odometry_estimated"
    IMAGE_OPTICAL_FLOW_NON_METRIC = "image_optical_flow_non_metric"
    UNAVAILABLE = "unavailable"


_DATASET_SOURCES = {
    EgoMotionSource.RECORDED_POSE_KITTI_OXTS,
    EgoMotionSource.RECORDED_POSE_COMMA2K19,
}


@dataclass(frozen=True)
class EgoMotionDelta:
    """Ego displacement and the corresponding static-point transform.

    Displacement and Euler angles use the previous vehicle axes. Left yaw is
    positive. Metric speed is the translation magnitude divided by the time
    interval. Optical flow fields are median feature displacements in pixels.
    """

    source: EgoMotionSource
    is_external_dataset_pose: bool
    is_metric: bool
    valid: bool
    dt_sec: float | None = None
    dx_forward_m: float | None = None
    dy_lateral_m: float | None = None
    dz_up_m: float | None = None
    dyaw_rad: float | None = None
    dpitch_rad: float | None = None
    droll_rad: float | None = None
    speed_mps: float | None = None
    yaw_rate_rad_s: float | None = None
    T_curr_from_prev_vehicle: RigidTransform | None = None
    image_flow_median_dx_px: float | None = None
    image_flow_median_dy_px: float | None = None
    scale_ambiguous: bool = False
    dynamic_object_masked: bool = False
    warnings: list[str] = field(default_factory=list)
    reason: str = ""

    def __post_init__(self) -> None:
        source = EgoMotionSource(self.source)
        object.__setattr__(self, "source", source)
        if self.is_external_dataset_pose != (source in _DATASET_SOURCES):
            raise ValueError("dataset pose provenance must match the ego motion source")
        if self.is_metric and (self.scale_ambiguous or source in {
            EgoMotionSource.UNAVAILABLE, EgoMotionSource.IMAGE_OPTICAL_FLOW_NON_METRIC,
        }):
            raise ValueError("metric ego motion requires a source with known scale")
        translation = (self.dx_forward_m, self.dy_lateral_m, self.dz_up_m, self.speed_mps, self.T_curr_from_prev_vehicle)
        if not self.is_metric and any(value is not None for value in translation):
            raise ValueError("physical translation, speed, and transforms require metric ego motion")
        flow = (self.image_flow_median_dx_px, self.image_flow_median_dy_px)
        if source == EgoMotionSource.IMAGE_OPTICAL_FLOW_NON_METRIC:
            if not self.scale_ambiguous:
                raise ValueError("image optical flow has ambiguous scale")
        elif any(value is not None for value in flow):
            raise ValueError("pixel flow requires the image optical flow source")
        if source == EgoMotionSource.UNAVAILABLE and (self.valid or any(value is not None for value in (
            self.dt_sec, self.dyaw_rad, self.dpitch_rad, self.droll_rad, self.yaw_rate_rad_s,
        ))):
            raise ValueError("unavailable ego motion must have empty motion fields")

    @property
    def can_warp_bev(self) -> bool:
        """Whether a verified point transform is available for BEV warping."""
        return self.valid and self.is_metric and self.T_curr_from_prev_vehicle is not None

    def to_dict(self) -> dict[str, object]:
        """Serialize the point transform as a 4×4 homogeneous matrix."""
        result = asdict(self)
        result["source"] = self.source.value
        transform = self.T_curr_from_prev_vehicle
        result["T_curr_from_prev_vehicle"] = None if transform is None else transform.as_matrix().tolist()
        return result


@dataclass(frozen=True)
class EgoPoseRecord:
    """Metric pose with translation relative to the first sample's world origin."""

    frame_id: int
    timestamp_sec: float
    source: EgoMotionSource
    position_local_m: tuple[float, float, float]
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    speed_mps: float
    T_world_from_vehicle: RigidTransform


def load_kitti_oxts_poses(oxts_path: Path, *, fps: float = 10.0) -> list[EgoPoseRecord]:
    """Read KITTI Tracking OXTS poses in local east, north, and up axes.

    Tracking timestamps are derived from the supplied frame rate. OXTS yaw
    zero faces east and positive yaw rotates toward north. Translation uses
    the Mercator positions, independently of the instantaneous velocity fields.
    """
    if not isfinite(fps) or fps <= 0:
        raise ValueError("KITTI pose fps must be finite and positive")
    rows = []
    with Path(oxts_path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            columns = line.split()
            if not columns:
                continue
            if len(columns) != 30:
                raise ValueError(f"KITTI OXTS line {line_number} requires 30 values")
            try:
                rows.append([float(value) for value in columns])
            except ValueError as exc:
                raise ValueError(f"KITTI OXTS line {line_number} contains an invalid number") from exc
    data = np.asarray(rows, dtype=np.float64)
    if not rows or not np.isfinite(data).all():
        raise ValueError("KITTI OXTS requires at least one row of finite values")
    if (np.abs(data[:, 0]) >= 90).any() or (np.abs(data[:, 1]) > 180).any():
        raise ValueError("KITTI OXTS latitude or longitude lies outside the Mercator domain")

    lat, lon = np.deg2rad(data[:, :2]).T
    scaled_radius = np.cos(lat[0]) * 6378137.0
    positions = np.column_stack((scaled_radius * lon, scaled_radius * np.log(np.tan(np.pi / 4 + lat / 2)), data[:, 2]))
    positions = positions - positions[0]
    records = []
    for frame_id, (row, position) in enumerate(zip(data, positions, strict=True)):
        roll, pitch, yaw = map(float, row[3:6])
        records.append(EgoPoseRecord(
            frame_id, frame_id / fps, EgoMotionSource.RECORDED_POSE_KITTI_OXTS,
            tuple(position.tolist()), roll, pitch, yaw,
            float(np.hypot(np.hypot(row[8], row[9]), row[10])),
            RigidTransform(rotation_from_euler_zyx(roll, pitch, yaw), position),
        ))
    return records


def _load_comma_array(pose_dir: Path, name: str, shape_tail: tuple[int, ...]) -> np.ndarray:
    path = pose_dir / name
    if not path.is_file() and path.with_suffix(".npy").is_file():
        path = path.with_suffix(".npy")
    with path.open("rb") as handle:
        data = np.load(handle, allow_pickle=False)
    if (not isinstance(data, np.ndarray) or data.ndim != len(shape_tail) + 1
            or data.shape[1:] != shape_tail or data.dtype.kind not in "fiu"):
        raise ValueError(f"comma2k19 {name} must be a real array with shape (N{''.join(f', {n}' for n in shape_tail)})")
    data = data.astype(np.float64, copy=False)
    if not len(data) or not np.isfinite(data).all():
        raise ValueError(f"comma2k19 {name} must contain finite samples")
    return data


def load_comma2k19_global_poses(pose_dir: Path) -> list[EgoPoseRecord]:
    """Read recorded comma2k19 poses with ECEF axes and a first-frame origin.

    The Hamilton quaternions rotate device axes into ECEF. Right and down are
    flipped to express the pose in forward/left/up vehicle axes. Centering the
    ECEF positions leaves the relative point transforms unchanged.
    """
    pose_dir = Path(pose_dir)
    positions = _load_comma_array(pose_dir, "frame_positions", (3,))
    quaternions = _load_comma_array(pose_dir, "frame_orientations", (4,))
    velocities = _load_comma_array(pose_dir, "frame_velocities", (3,))
    times = _load_comma_array(pose_dir, "frame_times", ())
    if len({len(positions), len(quaternions), len(velocities), len(times)}) != 1:
        raise ValueError("comma2k19 pose arrays must have matching lengths")
    if not (times[1:] > times[:-1]).all():
        raise ValueError("comma2k19 frame_times must be strictly increasing")
    norm_tolerance = 1e-5
    if ((np.abs(quaternions) > 1 + norm_tolerance).any()
            or not np.allclose(np.linalg.norm(quaternions, axis=1), 1.0, rtol=0, atol=norm_tolerance)):
        raise ValueError("comma2k19 frame_orientations must contain unit Hamilton quaternions")

    records = []
    for frame_id, (position, quaternion, velocity, timestamp) in enumerate(
        zip(positions - positions[0], quaternions, velocities, times, strict=True)
    ):
        rotation = rotation_from_quaternion_wxyz(quaternion) @ R_VEHICLE_FROM_COMMA_DEVICE
        roll, pitch, yaw = euler_zyx_from_rotation(rotation)
        records.append(EgoPoseRecord(
            frame_id, float(timestamp), EgoMotionSource.RECORDED_POSE_COMMA2K19,
            tuple(position.tolist()), roll, pitch, yaw,
            float(np.hypot.reduce(velocity)), RigidTransform(rotation, position),
        ))
    return records


class UnavailableEgoMotionProvider:
    """Supply an explicit missing-motion result at any frame pair."""

    def get_delta(
        self, prev_frame_id: int | None = None, curr_frame_id: int | None = None, *,
        reason: str = "ego motion unavailable",
    ) -> EgoMotionDelta:
        return EgoMotionDelta(EgoMotionSource.UNAVAILABLE, False, False, False, reason=reason)


class RecordedPoseEgoMotionProvider:
    """Compute exact pose deltas within one recorded or synthetic sequence.

    Frame IDs are unique within the instance. Time gaps, non-increasing
    timestamps, and jumps above the configured physical bounds break continuity.
    """

    def __init__(
        self, poses: Sequence[EgoPoseRecord], source: EgoMotionSource, *,
        max_gap_sec: float = 1.0, max_speed_mps: float = 120.0, max_rotation_rate_rad_s: float = 8.0,
    ) -> None:
        if source not in _DATASET_SOURCES | {EgoMotionSource.SYNTHETIC_GROUND_TRUTH}:
            raise ValueError("pose provider requires a recorded or synthetic metric source")
        if any(not isfinite(limit) or limit <= 0 for limit in (max_gap_sec, max_speed_mps, max_rotation_rate_rad_s)):
            raise ValueError("pose discontinuity limits must be finite and positive")
        self.source = EgoMotionSource(source)
        self.max_gap_sec = max_gap_sec
        self.max_speed_mps = max_speed_mps
        self.max_rotation_rate_rad_s = max_rotation_rate_rad_s
        self._positions: dict[int, int] = {}
        self._ordered_poses = sorted(poses, key=lambda pose: pose.frame_id)
        for index, pose in enumerate(self._ordered_poses):
            if (not isinstance(pose.frame_id, Integral) or isinstance(pose.frame_id, bool)
                    or pose.frame_id < 0 or pose.frame_id in self._positions or pose.source != self.source):
                raise ValueError("poses must have unique nonnegative frame IDs and match the provider source")
            self._positions[pose.frame_id] = index
        self._unavailable = UnavailableEgoMotionProvider()

    def _discontinuity(
        self, dt: float, displacement: np.ndarray, relative_rotation: np.ndarray,
    ) -> str:
        if not isfinite(dt) or dt <= 0:
            return "pose timestamps must increase across the requested frames"
        if dt > self.max_gap_sec:
            return "recorded pose timestamp gap exceeds the continuity limit"
        angle = np.arccos(np.clip((np.trace(relative_rotation) - 1) / 2, -1, 1))
        if np.hypot.reduce(displacement) > self.max_speed_mps * dt or angle > self.max_rotation_rate_rad_s * dt:
            return "recorded pose jump exceeds the continuity limits"
        return ""

    def get_delta(self, prev_frame_id: int, curr_frame_id: int) -> EgoMotionDelta:
        start = self._positions.get(prev_frame_id)
        stop = self._positions.get(curr_frame_id)
        if start is None or stop is None:
            return self._unavailable.get_delta(reason="recorded pose is missing for the requested frame pair")
        if stop <= start:
            return self._unavailable.get_delta(reason="frame IDs must increase across the requested poses")

        previous, current = self._ordered_poses[start], self._ordered_poses[stop]
        prev_pose, curr_pose = previous.T_world_from_vehicle, current.T_world_from_vehicle
        dt = float(current.timestamp_sec) - float(previous.timestamp_sec)
        world_displacement = curr_pose.translation - prev_pose.translation
        prev_from_curr_rotation = prev_pose.rotation.T @ curr_pose.rotation
        issue = self._discontinuity(dt, world_displacement, prev_from_curr_rotation)
        if issue:
            return self._unavailable.get_delta(reason=issue)

        # A skipped interval can straddle a reset even when its endpoints agree.
        if stop > start + 1:
            for index in range(start, stop):
                before, after = self._ordered_poses[index:index + 2]
                pose_a, pose_b = before.T_world_from_vehicle, after.T_world_from_vehicle
                issue = self._discontinuity(
                    float(after.timestamp_sec) - float(before.timestamp_sec),
                    pose_b.translation - pose_a.translation, pose_a.rotation.T @ pose_b.rotation,
                )
                if issue:
                    return self._unavailable.get_delta(reason=issue)

        dx, dy, dz = map(float, prev_pose.rotation.T @ world_displacement)
        roll, pitch, yaw = euler_zyx_from_rotation(prev_from_curr_rotation)
        curr_from_prev = RigidTransform(prev_from_curr_rotation.T, -(curr_pose.rotation.T @ world_displacement))
        return EgoMotionDelta(
            source=self.source, is_external_dataset_pose=self.source in _DATASET_SOURCES,
            is_metric=True, valid=True, dt_sec=dt,
            dx_forward_m=dx, dy_lateral_m=dy, dz_up_m=dz,
            dyaw_rad=yaw, dpitch_rad=pitch, droll_rad=roll,
            speed_mps=float(np.hypot.reduce(world_displacement)) / dt, yaw_rate_rad_s=yaw / dt,
            T_curr_from_prev_vehicle=curr_from_prev,
            reason="relative transform from metric poses",
        )


def _grayscale(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim not in (2, 3) or min(image.shape[:2]) == 0:
        raise ValueError("optical flow requires nonempty uint8 RGB or grayscale images")
    if image.ndim == 2:
        return np.ascontiguousarray(image)
    if image.shape[2] != 3:
        raise ValueError("optical flow RGB images require three channels")
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _static_mask(
    shape: tuple[int, int], class_mask: np.ndarray | None, ego_mask: np.ndarray | None,
) -> np.ndarray:
    allowed = np.ones(shape, dtype=np.uint8)
    for mask in (class_mask, ego_mask):
        if mask is not None and (np.shape(mask) != shape or np.asarray(mask).dtype.kind not in "bui"):
            raise ValueError("optical flow masks must be integer or boolean images matching the input shape")
    if class_mask is not None:
        labels = np.asarray(class_mask)
        allowed &= (labels == 0) | (labels == 1) | (labels == 2)  # road, markings, and background
    if ego_mask is not None:
        allowed &= ~np.asarray(ego_mask, dtype=bool)
    # Leave a margin around excluded objects where corner patches sample neighbors.
    return cv2.erode(allowed, np.ones((5, 5), dtype=np.uint8))


class OpticalFlowEgoMotionProvider:
    """Estimate median image-plane pixel displacement using sparse Lucas-Kanade.

    Pass RGB/grayscale images or a pair of FramePackets from the same stream.
    Source features and tracked endpoints are checked against their respective
    static and hood masks. The output has ambiguous scale and pixel units.
    """

    def estimate(
        self, prev_image: np.ndarray | FramePacket, curr_image: np.ndarray | FramePacket, *,
        dt_sec: float | None = None, prev_class_mask: np.ndarray | None = None,
        curr_class_mask: np.ndarray | None = None, prev_ego_mask: np.ndarray | None = None,
        curr_ego_mask: np.ndarray | None = None,
    ) -> EgoMotionDelta:
        if isinstance(prev_image, FramePacket) and isinstance(curr_image, FramePacket):
            if (prev_image.stream_id != curr_image.stream_id or curr_image.frame_id <= prev_image.frame_id
                    or curr_image.source_timestamp <= prev_image.source_timestamp):
                return UnavailableEgoMotionProvider().get_delta(reason="optical flow frame stream reset")
            if dt_sec is None:
                dt_sec = float(curr_image.source_timestamp - prev_image.source_timestamp)
        if dt_sec is not None and (not isfinite(dt_sec) or dt_sec <= 0):
            return UnavailableEgoMotionProvider().get_delta(reason="optical flow requires a positive time interval")

        prev_rgb = prev_image.image_rgb if isinstance(prev_image, FramePacket) else prev_image
        curr_rgb = curr_image.image_rgb if isinstance(curr_image, FramePacket) else curr_image
        if prev_rgb is None or curr_rgb is None:
            return UnavailableEgoMotionProvider().get_delta(reason="optical flow frame image is missing")
        prev_gray, curr_gray = _grayscale(prev_rgb), _grayscale(curr_rgb)
        if prev_gray.shape != curr_gray.shape:
            raise ValueError("optical flow images must have matching dimensions")
        prev_allowed = _static_mask(prev_gray.shape, prev_class_mask, prev_ego_mask)
        curr_allowed = _static_mask(curr_gray.shape, curr_class_mask, curr_ego_mask)
        displacements = self._track(prev_gray, curr_gray, prev_allowed, curr_allowed)
        valid = len(displacements) >= 6
        dx, dy = map(float, np.median(displacements, axis=0)) if valid else (None, None)
        return EgoMotionDelta(
            source=EgoMotionSource.IMAGE_OPTICAL_FLOW_NON_METRIC,
            is_external_dataset_pose=False, is_metric=False, valid=valid,
            dt_sec=None if dt_sec is None else float(dt_sec),
            image_flow_median_dx_px=dx, image_flow_median_dy_px=dy, scale_ambiguous=True,
            dynamic_object_masked=prev_class_mask is not None or curr_class_mask is not None,
            warnings=["Image-plane flow has ambiguous scale."] if valid else ["Insufficient static features for optical flow."],
            reason="median static feature displacement in pixels" if valid else "fewer than six consistent static tracks",
        )

    @staticmethod
    def _track(prev_gray: np.ndarray, curr_gray: np.ndarray, prev_allowed: np.ndarray, curr_allowed: np.ndarray) -> np.ndarray:
        start = cv2.goodFeaturesToTrack(prev_gray, 400, 0.01, 6, mask=prev_allowed)
        if start is None:
            return np.empty((0, 2))
        end, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, start, None, winSize=(21, 21), maxLevel=3)
        if end is None or status is None:
            return np.empty((0, 2))
        start, end = start.reshape(-1, 2), end.reshape(-1, 2)
        height, width = curr_gray.shape
        keep = (status.ravel() == 1) & np.isfinite(end).all(axis=1) & (end >= 0).all(axis=1)
        keep &= (end[:, 0] <= width - 1) & (end[:, 1] <= height - 1)
        start, end = start[keep], end[keep]
        cols, rows = np.rint(end).astype(np.intp).T
        static = curr_allowed[rows, cols] != 0
        start, end = start[static], end[static]
        if not len(end):
            return np.empty((0, 2))
        back, status, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, end, None, winSize=(21, 21), maxLevel=3)
        if back is None or status is None:
            return np.empty((0, 2))
        keep = (status.ravel() == 1) & (np.linalg.norm(back.reshape(-1, 2) - start, axis=1) <= 1.0)
        return end[keep] - start[keep]


def warp_bev_points_2d(points_xy_nx2: np.ndarray, motion: EgoMotionDelta) -> np.ndarray:
    """Transform static ground points by lifting to z=0 and keeping current x/y.

    With unavailable or scale-ambiguous motion, return a stationary copy.
    """
    points = np.asarray(points_xy_nx2, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("BEV points must be a finite (N, 2) array")
    transform = motion.T_curr_from_prev_vehicle
    if not motion.can_warp_bev or transform is None:
        return points.copy()
    return points @ transform.rotation[:2, :2].T + transform.translation[:2]
