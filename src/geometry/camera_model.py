"""Camera intrinsics, calibration provenance, and offline profile loaders."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from enum import Enum
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray

from .coordinate_frames import R_CAMERA_FROM_VEHICLE_NOMINAL, validate_rotation_matrix
from .transforms import RigidTransform, euler_zyx_from_rotation


class CalibrationStatus(str, Enum):
    VERIFIED = "verified"
    ESTIMATED = "estimated"
    MISSING = "missing"
    INVALID = "invalid"


class RectificationStatus(str, Enum):
    RECTIFIED = "rectified"
    UNRECTIFIED = "unrectified"
    NOMINAL_UNVERIFIED = "nominal_unverified"
    IDEAL_SYNTHETIC = "ideal_synthetic"
    UNKNOWN = "unknown"


_NOMINAL_DISTORTION_LABEL = "unknown_unrectified_nominal_pinhole"
_PINHOLE_MODELS = {
    "none", "pinhole", "rectified_pinhole", "ideal_pinhole_zero_distortion",
    "rectified_pinhole_zero_distortion", _NOMINAL_DISTORTION_LABEL,
}


def _image_dimensions(width: int, height: int) -> tuple[int, int]:
    dimensions = (width, height)
    if any(isinstance(d, bool) or not isinstance(d, Integral) or d <= 0 for d in dimensions):
        raise ValueError("image width and height must be positive integers")
    return int(width), int(height)


def _distortion_kind(model: str, coefficients: tuple[float, ...]) -> str:
    if not isinstance(model, str) or not np.isfinite(coefficients).all():
        raise ValueError("distortion requires a model name and finite coefficients")
    if model.lower() in _PINHOLE_MODELS and not any(coefficients):
        return "pinhole"
    if model.lower() in {"radtan", "plumb_bob"} and len(coefficients) in (4, 5, 8):
        return "radtan"
    raise ValueError(f"unsupported distortion model or coefficients: {model!r}")


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    skew: float = 0.0
    distortion_model: str = "none"
    distortion_coeffs: tuple[float, ...] = ()
    rectification_status: RectificationStatus = RectificationStatus.UNKNOWN

    def __post_init__(self) -> None:
        _image_dimensions(self.width, self.height)
        for name in ("fx", "fy", "cx", "cy", "skew"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("focal lengths fx and fy must be positive")
        if not np.isfinite(self.K_inv).all():
            raise ValueError("intrinsic matrix must have a finite inverse")
        coeffs = tuple(float(value) for value in self.distortion_coeffs)
        _distortion_kind(self.distortion_model, coeffs)
        object.__setattr__(self, "distortion_coeffs", coeffs)
        object.__setattr__(self, "rectification_status", RectificationStatus(self.rectification_status))

    @property
    def K(self) -> NDArray[np.float64]:
        return np.array([[self.fx, self.skew, self.cx], [0, self.fy, self.cy], [0, 0, 1]])

    @property
    def K_inv(self) -> NDArray[np.float64]:
        inv_skew = -(self.skew / self.fx) / self.fy
        return np.array([
            [1 / self.fx, inv_skew, -(self.cx / self.fx) - inv_skew * self.cy],
            [0, 1 / self.fy, -self.cy / self.fy],
            [0, 0, 1],
        ])

    @property
    def has_distortion(self) -> bool:
        return any(self.distortion_coeffs)

    def scale_for_resize(self, new_width: int, new_height: int) -> CameraIntrinsics:
        width, height = _image_dimensions(new_width, new_height)
        sx, sy = width / self.width, height / self.height
        return replace(self, fx=self.fx * sx, fy=self.fy * sy, cx=self.cx * sx,
                       cy=self.cy * sy, skew=self.skew * sx, width=width, height=height)

    def adjust_for_crop(
        self, crop_x: float, crop_y: float, new_width: int, new_height: int
    ) -> CameraIntrinsics:
        width, height = _image_dimensions(new_width, new_height)
        if (not np.isfinite([crop_x, crop_y]).all() or min(crop_x, crop_y) < 0
                or crop_x + width > self.width or crop_y + height > self.height):
            raise ValueError("crop must lie inside the source image")
        return replace(self, cx=self.cx - crop_x, cy=self.cy - crop_y, width=width, height=height)

    def adjust_for_letterbox(
        self, target_width: int, target_height: int
    ) -> tuple[CameraIntrinsics, float, float, float]:
        """Adjust for a centered, uniform scale with possibly fractional padding."""
        width, height = _image_dimensions(target_width, target_height)
        scale = min(width / self.width, height / self.height)
        pad_x = (width - self.width * scale) / 2
        pad_y = (height - self.height * scale) / 2
        adjusted = replace(self, fx=self.fx * scale, fy=self.fy * scale,
                           cx=self.cx * scale + pad_x, cy=self.cy * scale + pad_y,
                           skew=self.skew * scale, width=width, height=height)
        return adjusted, scale, pad_x, pad_y

    def _normalized_from_pixels(self, uv: NDArray[np.float64]) -> NDArray[np.float64]:
        """Invert intrinsics and lens distortion for an (N, 2) array."""
        with np.errstate(over="ignore", invalid="ignore"):
            normalized = (uv - [self.cx, self.cy]) @ self.K_inv[:2, :2].T
        if self.has_distortion:
            eligible = np.isfinite(normalized).all(axis=1)
            observed = normalized[eligible]
            if len(observed):
                solved = cv2.undistortPointsIter(
                    observed.reshape(-1, 1, 2), np.eye(3), np.asarray(self.distortion_coeffs),
                    None, None, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12),
                ).reshape(-1, 2)
                # OpenCV returns its last iterate even when inversion fails.
                redistorted = self._distort_normalized(solved)
                agrees = np.isclose(redistorted, observed, rtol=1e-9, atol=1e-10).all(axis=1)
                normalized[eligible] = np.where(agrees[:, None], solved, np.nan)
        return normalized

    def _distort_normalized(self, xy: NDArray[np.float64]) -> NDArray[np.float64]:
        if not self.has_distortion:
            return xy
        k1, k2, p1, p2, k3, k4, k5, k6 = self.distortion_coeffs + (0.0,) * (8 - len(self.distortion_coeffs))
        x, y = xy.T
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            r2 = x * x + y * y
            radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
            cross = 2 * x * y
            return np.column_stack((
                x * radial + p1 * cross + p2 * (r2 + 2 * x * x),
                y * radial + p1 * (r2 + 2 * y * y) + p2 * cross,
            ))

    def _pixels_from_normalized(self, xy: NDArray[np.float64]) -> NDArray[np.float64]:
        with np.errstate(over="ignore", invalid="ignore"):
            return self._distort_normalized(xy) @ self.K[:2, :2].T + [self.cx, self.cy]


@dataclass
class CameraProfile:
    camera_id: str
    calibration_status: CalibrationStatus = CalibrationStatus.MISSING
    native_resolution_wh: tuple[int, int] | None = None
    intrinsics: CameraIntrinsics | None = None
    distortion_model: str | None = None
    distortion_coefficients: tuple[float, ...] | None = None
    rectification_status: RectificationStatus | None = None
    extrinsics_cam_from_vehicle: RigidTransform | None = None
    extrinsics_vehicle_from_cam: RigidTransform | None = None
    camera_height_m: float | None = None
    pitch_rad: float | None = None
    roll_rad: float | None = None
    yaw_rad: float | None = None
    vehicle_coordinate_convention: str = "x_forward_y_left_z_up"
    ground_plane_vehicle_normal: tuple[float, float, float] | None = None
    ground_plane_vehicle_d: float | None = None
    calibration_source: str = "unspecified"
    calibration_uncertainty: dict[str, Any] = field(default_factory=dict)
    validity_range_m: dict[str, float] | None = None
    spatial_mode_capability: str = "image_plane_only"
    has_visible_ego_hood: bool = False
    ego_hood_roi_norm: dict[str, Any] | None = None
    projection_matrix_P2: NDArray[np.float64] | None = None
    tr_velo_to_cam: NDArray[np.float64] | None = None
    tr_imu_to_velo: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        self.calibration_status = CalibrationStatus(self.calibration_status)
        if self.spatial_mode_capability not in {"metric_estimated", "non_metric", "image_plane_only"}:
            raise ValueError(f"unknown spatial mode: {self.spatial_mode_capability!r}")
        if self.native_resolution_wh is not None:
            self.native_resolution_wh = _image_dimensions(*self.native_resolution_wh)
        intrinsics = self.intrinsics
        if self.distortion_model is None:
            self.distortion_model = intrinsics.distortion_model if intrinsics else "unknown"
        if self.distortion_coefficients is None and intrinsics is not None:
            self.distortion_coefficients = intrinsics.distortion_coeffs
        elif self.distortion_coefficients is not None:
            self.distortion_coefficients = tuple(float(value) for value in self.distortion_coefficients)
        if self.rectification_status is None:
            self.rectification_status = intrinsics.rectification_status if intrinsics else RectificationStatus.UNKNOWN
        self.rectification_status = RectificationStatus(self.rectification_status)
        if self.native_resolution_wh is None and intrinsics is not None:
            self.native_resolution_wh = (intrinsics.width, intrinsics.height)
        for name in ("projection_matrix_P2", "tr_velo_to_cam", "tr_imu_to_velo"):
            value = getattr(self, name)
            if value is not None:
                matrix = np.array(value, dtype=np.float64, copy=True)
                allowed_shapes = {(3, 4)} if name == "projection_matrix_P2" else {(3, 4), (4, 4)}
                if matrix.shape not in allowed_shapes or not np.isfinite(matrix).all():
                    raise ValueError(f"{name} must be a finite matrix with shape in {allowed_shapes}")
                matrix.setflags(write=False)
                setattr(self, name, matrix)

    def _projection_error(self) -> str | None:
        if self.calibration_status == CalibrationStatus.MISSING:
            return "missing_calibration"
        if self.calibration_status not in {CalibrationStatus.VERIFIED, CalibrationStatus.ESTIMATED}:
            return "invalid_calibration"
        intrinsics = self.intrinsics
        if not isinstance(intrinsics, CameraIntrinsics) or self.spatial_mode_capability == "image_plane_only":
            return "invalid_calibration"
        if self.native_resolution_wh != (intrinsics.width, intrinsics.height):
            return "invalid_calibration"
        try:
            _distortion_kind(self.distortion_model, self.distortion_coefficients or ())
        except (TypeError, ValueError):
            return "unsupported_distortion"
        if (intrinsics.has_distortion or any(self.distortion_coefficients or ())) and (
            self.distortion_coefficients != intrinsics.distortion_coeffs
        ):
            return "invalid_calibration"
        forward = self.extrinsics_cam_from_vehicle
        backward = self.extrinsics_vehicle_from_cam
        for transform in (forward, backward):
            if not isinstance(transform, RigidTransform):
                return "invalid_calibration"
            matrix = transform.rotation
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                return "invalid_calibration"
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                determinant = np.linalg.det(matrix)
            if abs(determinant) <= 1e-12:
                return "singular_transform"
            try:
                validate_rotation_matrix(matrix)
            except ValueError:
                return "invalid_calibration"
            if transform.translation.shape != (3,) or not np.isfinite(transform.translation).all():
                return "invalid_calibration"
        with np.errstate(over="ignore", invalid="ignore"):
            consistent = np.allclose(forward.as_matrix() @ backward.as_matrix(), np.eye(4), rtol=0, atol=1e-5)
        return None if consistent else "invalid_calibration"

    @property
    def is_projectable(self) -> bool:
        return self._projection_error() is None

    @property
    def is_metric_valid(self) -> bool:
        height = self.camera_height_m
        return (
            self.calibration_status == CalibrationStatus.VERIFIED
            and self.spatial_mode_capability == "metric_estimated"
            and isinstance(height, Real) and not isinstance(height, bool)
            and np.isfinite(height) and height > 0
            and self.is_projectable
            and RectificationStatus.NOMINAL_UNVERIFIED not in {
                self.rectification_status, self.intrinsics.rectification_status,
            }
            and _NOMINAL_DISTORTION_LABEL not in {
                self.distortion_model.lower(), self.intrinsics.distortion_model.lower(),
            }
        )

    def for_image_resolution(self, width: int, height: int) -> CameraProfile:
        """Rescale this profile for a resize with independent horizontal and vertical scales."""
        size = _image_dimensions(width, height)
        if self.intrinsics is None:
            return replace(self, native_resolution_wh=size)
        intrinsics = self.intrinsics.scale_for_resize(*size)
        projection = self.projection_matrix_P2
        if projection is not None:
            projection = np.diag([width / self.intrinsics.width, height / self.intrinsics.height, 1]) @ projection
        return replace(self, native_resolution_wh=size, intrinsics=intrinsics, projection_matrix_P2=projection)

    def to_dict(self) -> dict[str, Any]:
        """Serialize using registry keys, JSON primitives, and stable key order."""
        forward, backward = self.extrinsics_cam_from_vehicle, self.extrinsics_vehicle_from_cam
        plane = None
        if self.ground_plane_vehicle_normal is not None or self.ground_plane_vehicle_d is not None:
            plane = {"normal": self.ground_plane_vehicle_normal, "offset_d": self.ground_plane_vehicle_d}
        data = {
            "camera_id": self.camera_id,
            "calibration_status": self.calibration_status.value,
            "native_resolution_wh": self.native_resolution_wh,
            "intrinsic_matrix_K": None if self.intrinsics is None else self.intrinsics.K,
            "distortion_model": self.distortion_model,
            "distortion_coefficients": self.distortion_coefficients,
            "rectification_status": self.rectification_status.value,
            "extrinsics_cam_from_vehicle_4x4": None if forward is None else forward.as_matrix(),
            "extrinsics_vehicle_from_cam_4x4": None if backward is None else backward.as_matrix(),
            "camera_height_m": self.camera_height_m,
            "pitch_rad": self.pitch_rad,
            "roll_rad": self.roll_rad,
            "yaw_rad": self.yaw_rad,
            "vehicle_coordinate_convention": self.vehicle_coordinate_convention,
            "ground_plane_vehicle": plane,
            "calibration_source": self.calibration_source,
            "calibration_uncertainty": self.calibration_uncertainty,
            "validity_range_m": self.validity_range_m,
            "spatial_mode_capability": self.spatial_mode_capability,
            "has_visible_ego_hood": self.has_visible_ego_hood,
            "ego_hood_roi_norm": self.ego_hood_roi_norm,
            "projection_matrix_P2": self.projection_matrix_P2,
            "tr_velo_to_cam": self.tr_velo_to_cam,
            "tr_imu_to_velo": self.tr_imu_to_velo,
        }
        return json.loads(json.dumps(data, default=_numpy_to_json, sort_keys=True, allow_nan=False))


def _numpy_to_json(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _intrinsics_from_matrix(matrix: ArrayLike, size: tuple[int, int], **options: Any) -> CameraIntrinsics:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("intrinsic_matrix_K must be finite and have shape (3, 3)")
    if not np.allclose(matrix[2], [0, 0, 1], rtol=0, atol=1e-12) or abs(matrix[1, 0]) > 1e-12:
        raise ValueError("intrinsic_matrix_K must be a canonical upper-triangular camera matrix")
    return CameraIntrinsics(matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2],
                            *size, skew=matrix[0, 1], **options)


def _mount_angles(vehicle_from_cam: RigidTransform) -> tuple[float, float, float]:
    return euler_zyx_from_rotation(vehicle_from_cam.rotation @ R_CAMERA_FROM_VEHICLE_NOMINAL)


def _profile_from_registry(camera_id: str, entry: dict[str, Any]) -> CameraProfile:
    if entry.get("camera_id", camera_id) != camera_id:
        raise ValueError("camera_id does not match its registry key")
    size = entry.get("native_resolution_wh")
    matrix = entry.get("intrinsic_matrix_K")
    model = entry.get("distortion_model")
    coeffs = entry.get("distortion_coefficients")
    status = RectificationStatus(entry.get("rectification_status", "unknown"))
    intrinsics = None
    if matrix is not None:
        if size is None or model is None:
            raise ValueError("intrinsic_matrix_K requires native_resolution_wh and distortion_model")
        intrinsics = _intrinsics_from_matrix(matrix, _image_dimensions(*size),
                                            distortion_model=model, distortion_coeffs=coeffs or (),
                                            rectification_status=status)

    cam_matrix = entry.get("extrinsics_cam_from_vehicle_4x4")
    vehicle_matrix = entry.get("extrinsics_vehicle_from_cam_4x4")
    forward = None if cam_matrix is None else RigidTransform.from_matrix(cam_matrix)
    backward = None if vehicle_matrix is None else RigidTransform.from_matrix(vehicle_matrix)
    roll, pitch, yaw = entry.get("roll_rad"), entry.get("pitch_rad"), entry.get("yaw_rad")
    if forward is not None and backward is not None:
        if not np.allclose(forward.as_matrix() @ backward.as_matrix(), np.eye(4), atol=1e-5, rtol=0):
            raise ValueError("camera extrinsic matrices must be mutual inverses")
        # The rotation is authoritative when redundant Euler metadata disagrees.
        forward = backward.inverse()
        roll, pitch, yaw = _mount_angles(backward)

    plane = entry.get("ground_plane_vehicle") or {}
    normal = plane.get("normal")
    return CameraProfile(
        camera_id=camera_id, calibration_status=entry["calibration_status"], native_resolution_wh=size,
        intrinsics=intrinsics, distortion_model=model, distortion_coefficients=coeffs, rectification_status=status,
        extrinsics_cam_from_vehicle=forward, extrinsics_vehicle_from_cam=backward,
        camera_height_m=entry.get("camera_height_m"), pitch_rad=pitch, roll_rad=roll, yaw_rad=yaw,
        vehicle_coordinate_convention=entry["vehicle_coordinate_convention"],
        ground_plane_vehicle_normal=None if normal is None else tuple(normal),
        ground_plane_vehicle_d=plane.get("offset_d"), calibration_source=entry["calibration_source"],
        calibration_uncertainty=entry.get("calibration_uncertainty") or {}, validity_range_m=entry.get("validity_range_m"),
        spatial_mode_capability=entry["spatial_mode_capability"], has_visible_ego_hood=entry.get("has_visible_ego_hood", False),
        ego_hood_roi_norm=entry.get("ego_hood_roi_norm"), projection_matrix_P2=entry.get("projection_matrix_P2"),
        tr_velo_to_cam=entry.get("tr_velo_to_cam"), tr_imu_to_velo=entry.get("tr_imu_to_velo"),
    )


def load_camera_registry(path: Path) -> dict[str, CameraProfile]:
    """Read the Phase 03 registry mapping in YAML or JSON."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        raise ValueError(f"{path} must contain a profiles mapping")
    profiles = {}
    for camera_id, entry in data["profiles"].items():
        if not isinstance(camera_id, str) or not camera_id or not isinstance(entry, dict):
            raise ValueError(f"{path} has an invalid camera profile key or entry: {camera_id!r}")
        try:
            profiles[camera_id] = _profile_from_registry(camera_id, entry)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: invalid camera profile {camera_id!r}: {error}") from error
    return profiles


def make_missing_camera_profile(camera_id: str = "missing") -> CameraProfile:
    return CameraProfile(camera_id, calibration_source="none (calibration unavailable)")


def _read_kitti_fields(path: Path) -> dict[str, str]:
    fields = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            key, *values = line.replace(":", " ", 1).split(maxsplit=1)
            if values:
                fields[key] = values[0]
    return fields


def _kitti_values(fields: dict[str, str], shape: tuple[int, ...], *keys: str) -> NDArray[np.float64]:
    for key in keys:
        if key in fields:
            values = np.asarray(fields[key].split(), dtype=np.float64)
            if values.size != np.prod(shape) or not np.isfinite(values).all():
                raise ValueError(f"KITTI field {key} must contain finite values with shape {shape}")
            return values.reshape(shape)
    raise ValueError(f"KITTI calibration is missing {', '.join(keys)}")


def _kitti_profile(
    camera_id: str, image_wh: tuple[int, int], velo_height_m: float, source: Path,
    projection: NDArray[np.float64], rectification: NDArray[np.float64],
    velo_to_cam: NDArray[np.float64], imu_to_velo: NDArray[np.float64] | None,
) -> CameraProfile:
    height = float(velo_height_m)
    if not np.isfinite(height) or height <= 0:
        raise ValueError("Velodyne height must be finite and positive")
    intrinsics = _intrinsics_from_matrix(
        projection[:, :3], image_wh, distortion_model="rectified_pinhole_zero_distortion",
        rectification_status=RectificationStatus.RECTIFIED,
    )
    # P2 projects rectified camera-0 points. Move its final column into the
    # camera-2 extrinsic before applying the intrinsics to camera-2 points.
    cam2_from_rect0 = RigidTransform(np.eye(3), np.linalg.solve(intrinsics.K, projection[:, 3]))
    rect0_from_cam0 = RigidTransform(rectification, [0, 0, 0])
    cam0_from_velo = RigidTransform(velo_to_cam[:, :3], velo_to_cam[:, 3])
    velo_from_vehicle = RigidTransform(np.eye(3), [0, 0, -height])
    cam_from_vehicle = cam2_from_rect0 @ rect0_from_cam0 @ cam0_from_velo @ velo_from_vehicle
    vehicle_from_cam = cam_from_vehicle.inverse()
    camera_height = float(vehicle_from_cam.translation[2])
    if camera_height <= 0:
        raise ValueError("KITTI camera must be above the modeled ground plane")
    roll, pitch, yaw = _mount_angles(vehicle_from_cam)
    return CameraProfile(
        camera_id=camera_id, calibration_status=CalibrationStatus.VERIFIED, intrinsics=intrinsics,
        extrinsics_cam_from_vehicle=cam_from_vehicle, extrinsics_vehicle_from_cam=vehicle_from_cam,
        camera_height_m=camera_height, pitch_rad=pitch, roll_rad=roll, yaw_rad=yaw,
        vehicle_coordinate_convention="x_forward_y_left_z_up_ground_below_velodyne",
        ground_plane_vehicle_normal=(0.0, 0.0, 1.0), ground_plane_vehicle_d=0.0,
        calibration_source=f"KITTI calibration parameters from {source}; assumed Velodyne height {height:g} m",
        calibration_uncertainty={"notes": "Ground geometry uses a flat plane and the supplied sensor height."},
        spatial_mode_capability="metric_estimated", projection_matrix_P2=projection,
        tr_velo_to_cam=velo_to_cam, tr_imu_to_velo=imu_to_velo,
    )


def parse_kitti_tracking_calib(
    calib_path: Path, camera_id: str, image_wh: tuple[int, int], velo_height_m: float = 1.73
) -> CameraProfile:
    calib_path = Path(calib_path)
    fields = _read_kitti_fields(calib_path)
    imu_keys = ("Tr_imu_velo", "Tr_imu_to_velo")
    imu = _kitti_values(fields, (3, 4), *imu_keys) if any(key in fields for key in imu_keys) else None
    return _kitti_profile(
        camera_id, _image_dimensions(*image_wh), velo_height_m, calib_path,
        _kitti_values(fields, (3, 4), "P2"),
        _kitti_values(fields, (3, 3), "R_rect", "R0_rect", "R_rect_00"),
        _kitti_values(fields, (3, 4), "Tr_velo_cam", "Tr_velo_to_cam"), imu,
    )


def parse_kitti_raw_calib(
    calib_dir: Path, camera_id: str, velo_height_m: float = 1.73
) -> CameraProfile:
    calib_dir = Path(calib_dir)
    camera = _read_kitti_fields(calib_dir / "calib_cam_to_cam.txt")
    size = _kitti_values(camera, (2,), "S_rect_02")
    if not np.equal(size, np.floor(size)).all():
        raise ValueError("KITTI S_rect_02 must contain integer image dimensions")

    def read_rt(path: Path) -> NDArray[np.float64]:
        fields = _read_kitti_fields(path)
        return np.column_stack((_kitti_values(fields, (3, 3), "R"), _kitti_values(fields, (3,), "T")))

    imu_path = calib_dir / "calib_imu_to_velo.txt"
    return _kitti_profile(
        camera_id, _image_dimensions(*map(int, size)), velo_height_m, calib_dir,
        _kitti_values(camera, (3, 4), "P_rect_02"), _kitti_values(camera, (3, 3), "R_rect_00"),
        read_rt(calib_dir / "calib_velo_to_cam.txt"), read_rt(imu_path) if imu_path.is_file() else None,
    )
