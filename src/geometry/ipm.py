"""Analytical inverse perspective mapping and reusable BEV lookup tables."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

from .camera_model import CameraProfile
from .ground_plane import GroundPlane
from .projection import _MIN_CAMERA_DEPTH, _horizon_margins, _resolve_ground_plane


@dataclass(frozen=True)
class BEVGridSpec:
    x_min_m: float = 0.0
    x_max_m: float = 50.0
    y_min_m: float = -12.0
    y_max_m: float = 12.0
    resolution_m_per_cell: float = 0.20

    def __post_init__(self) -> None:
        if not np.isfinite([self.x_min_m, self.x_max_m, self.y_min_m, self.y_max_m,
                            self.resolution_m_per_cell]).all() or self.resolution_m_per_cell <= 0:
            raise ValueError("BEV bounds and resolution must be finite with positive resolution")
        resolution = float(self.resolution_m_per_cell)
        spans = (float(self.x_max_m) - float(self.x_min_m), float(self.y_max_m) - float(self.y_min_m))
        if not np.isfinite([span / resolution for span in spans]).all():
            raise ValueError("BEV cell counts must be finite")
        if self.height_px < 1 or self.width_px < 1:
            raise ValueError("BEV bounds must span at least one row and column")

    @property
    def width_px(self) -> int:
        return int(round((self.y_max_m - self.y_min_m) / self.resolution_m_per_cell))

    @property
    def height_px(self) -> int:
        return int(round((self.x_max_m - self.x_min_m) / self.resolution_m_per_cell))

    def vehicle_xy_to_bev_rc(
        self, x_fwd: ArrayLike, y_left: ArrayLike,
    ) -> tuple[NDArray[np.float64] | np.float64, NDArray[np.float64] | np.float64]:
        """Map x forward to decreasing row and y left to decreasing column.

        On an integral grid span, the lower x/y bounds are outer edges at
        row H and column W. Integer samples start at the upper bounds.
        """
        resolution = self.resolution_m_per_cell
        return ((self.x_max_m - np.asarray(x_fwd, dtype=np.float64)) / resolution,
                (self.y_max_m - np.asarray(y_left, dtype=np.float64)) / resolution)

    def bev_rc_to_vehicle_xy(
        self, row: ArrayLike, col: ArrayLike,
    ) -> tuple[NDArray[np.float64] | np.float64, NDArray[np.float64] | np.float64]:
        """Return the vehicle point corresponding to a continuous BEV sample."""
        resolution = self.resolution_m_per_cell
        return (self.x_max_m - np.asarray(row, dtype=np.float64) * resolution,
                self.y_max_m - np.asarray(col, dtype=np.float64) * resolution)


class IPMTransformer:
    """Warp a camera's modeled ground plane into an ego-facing-up BEV grid.

    H_image_from_bev yields ideal pinhole coordinates. With active lens
    distortion, the lookup tables apply the lens model to obtain raw pixels.
    """

    def __init__(
        self, profile: CameraProfile, grid_spec: BEVGridSpec | None = None, *,
        ground_plane_vehicle: GroundPlane | None = None, min_horizon_margin_px: float = 12.0,
        ego_exclusion_mask: ArrayLike | None = None, elevated_pixel_mask: ArrayLike | None = None,
    ) -> None:
        error = profile._projection_error()
        if error is not None:
            raise ValueError(f"IPM requires projectable calibration: {error}")
        if not np.isfinite(min_horizon_margin_px) or min_horizon_margin_px < 0:
            raise ValueError("min_horizon_margin_px must be finite and nonnegative")
        plane = _resolve_ground_plane(profile, ground_plane_vehicle)
        vehicle_from_camera = profile.extrinsics_vehicle_from_cam
        if plane.signed_distance(vehicle_from_camera.translation) <= 0:
            raise ValueError("IPM requires a camera above the modeled ground plane")

        grid = BEVGridSpec() if grid_spec is None else grid_spec
        self.grid_spec = grid
        self.profile = profile
        intrinsics = profile.intrinsics
        self._image_hw = (intrinsics.height, intrinsics.width)
        grid_hw = (grid.height_px, grid.width_px)
        if max(*grid_hw, *self._image_hw) >= 32767:
            raise ValueError("OpenCV remapping requires image and BEV dimensions below 32767 pixels")

        resolution = grid.resolution_m_per_cell
        xy_from_bev = np.array([[0, -resolution, grid.x_max_m], [-resolution, 0, grid.y_max_m]])
        origin_row = np.array([0, 0, 1], dtype=np.float64)
        z_from_bev = -(plane.normal[:2] @ xy_from_bev + plane.offset_d * origin_row) / plane.normal[2]
        xyz_from_bev = np.vstack((xy_from_bev, z_from_bev))
        camera_from_vehicle = profile.extrinsics_cam_from_vehicle
        homography = intrinsics.K @ (
            camera_from_vehicle.rotation @ xyz_from_bev + np.outer(camera_from_vehicle.translation, origin_row)
        )
        if (not np.isfinite(homography).all() or abs(np.linalg.det(homography)) <= 1e-12
                or not np.isfinite(np.linalg.cond(homography))):
            raise ValueError("IPM homography is singular")
        self.H_image_from_bev = homography

        row, col = np.indices(grid_hw, dtype=np.float64)
        bev = np.column_stack((col.ravel(), row.ravel(), np.ones(row.size)))
        image_homogeneous = bev @ homography.T
        depth = image_homogeneous[:, 2]
        front = np.isfinite(image_homogeneous).all(axis=1) & (depth > _MIN_CAMERA_DEPTH)
        uv = np.full((len(bev), 2), np.nan)
        uv[front] = image_homogeneous[front, :2] / depth[front, None]
        if intrinsics.has_distortion:
            center = [intrinsics.cx, intrinsics.cy]
            normalized = (uv[front] - center) @ intrinsics.K_inv[:2, :2].T
            uv[front] = intrinsics._pixels_from_normalized(normalized)
            solved = intrinsics._normalized_from_pixels(uv[front])
            front[front] = np.isclose(solved, normalized, rtol=1e-9, atol=1e-10).all(axis=1)
        u, v = uv.T
        valid = front & (u >= 0) & (u <= intrinsics.width - 1) & (v >= 0) & (v <= intrinsics.height - 1)
        if min_horizon_margin_px > 0:
            normal_cam = plane.normal @ vehicle_from_camera.rotation
            valid[valid] = _horizon_margins(uv[valid], intrinsics, normal_cam, -np.ones(valid.sum())) >= min_horizon_margin_px

        self.map_u = np.where(valid, u, -1).reshape(grid_hw).astype(np.float32)
        self.map_v = np.where(valid, v, -1).reshape(grid_hw).astype(np.float32)
        self.valid_bev_mask = valid.reshape(grid_hw)
        for excluded in (ego_exclusion_mask, elevated_pixel_mask):
            if excluded is not None:
                self.valid_bev_mask &= self._allowed_samples(~self._source_mask(excluded), cv2.INTER_LINEAR)
        self.map_u[~self.valid_bev_mask] = -1
        self.map_v[~self.valid_bev_mask] = -1
        for array in (self.H_image_from_bev, self.map_u, self.map_v, self.valid_bev_mask):
            array.setflags(write=False)

    def _source_mask(self, mask: ArrayLike) -> NDArray[np.bool_]:
        mask = np.asarray(mask)
        if mask.shape != self._image_hw or mask.dtype.kind not in "bui":
            raise ValueError(f"source mask must be boolean or integer with shape {self._image_hw}")
        return mask.astype(bool, copy=False)

    def _remap(self, source: NDArray, interpolation: int) -> NDArray:
        return cv2.remap(source, self.map_u, self.map_v, interpolation, borderMode=cv2.BORDER_CONSTANT)

    def _allowed_samples(self, allowed: NDArray[np.bool_], interpolation: int) -> NDArray[np.bool_]:
        # Require full support so bilinear interpolation cannot blend an excluded pixel.
        return self._remap(allowed.astype(np.float32), interpolation) == 1

    def _warp_validity(self, valid_image_mask: ArrayLike | None, interpolation: int) -> NDArray[np.bool_]:
        valid = self.valid_bev_mask.copy()
        if valid_image_mask is not None:
            valid &= self._allowed_samples(self._source_mask(valid_image_mask), interpolation)
        return valid

    def warp_image_to_bev(
        self, image_rgb: ArrayLike, *, valid_image_mask: ArrayLike | None = None,
    ) -> tuple[NDArray, NDArray[np.bool_]]:
        image = np.asarray(image_rgb)
        supported_types = (np.uint8, np.uint16, np.int16, np.float32, np.float64)
        if image.shape != (*self._image_hw, 3) or image.dtype.type not in supported_types:
            raise ValueError(f"RGB image must have shape {(*self._image_hw, 3)} and an OpenCV remappable dtype")
        valid = self._warp_validity(valid_image_mask, cv2.INTER_LINEAR)
        warped = self._remap(image, cv2.INTER_LINEAR)
        warped[~valid] = 0
        return warped, valid

    def warp_mask_to_bev(
        self, class_mask: ArrayLike, *, ignore_value: int = 255, valid_image_mask: ArrayLike | None = None,
    ) -> tuple[NDArray, NDArray[np.bool_]]:
        mask = np.asarray(class_mask)
        if mask.shape != self._image_hw or mask.dtype.kind not in "bui":
            raise ValueError(f"class mask must contain integer or boolean labels with shape {self._image_hw}")
        if not isinstance(ignore_value, Integral):
            raise ValueError("ignore_value must be an integer label")
        dtype = np.promote_types(mask.dtype, np.min_scalar_type(int(ignore_value)))
        if dtype.kind not in "iu":
            raise ValueError("class labels and ignore_value require a common integer dtype")
        valid = self._warp_validity(valid_image_mask, cv2.INTER_NEAREST)
        # Remap each label's bytes together so OpenCV can preserve even 64-bit IDs.
        mask_bytes = np.ascontiguousarray(mask, dtype=dtype).view(np.uint8).reshape(*self._image_hw, dtype.itemsize)
        warped = self._remap(mask_bytes, cv2.INTER_NEAREST).view(dtype).reshape(valid.shape)
        warped[~valid] = ignore_value
        return warped, valid

    def compute_bev_fov_polygon(self, max_range_m: float | None = None) -> list[tuple[float, float]]:
        """Return the convex hull of visible grid samples in vehicle (x, y) meters.

        The raster validity mask resolves holes and per-cell source exclusions.
        The optional range is radial distance in the vehicle ground coordinates.
        """
        row, col = np.nonzero(self.valid_bev_mask)
        x, y = self.grid_spec.bev_rc_to_vehicle_xy(row, col)
        if max_range_m is not None:
            if not np.isfinite(max_range_m) or max_range_m <= 0:
                raise ValueError("max_range_m must be finite and positive")
            keep = np.hypot(x, y) <= max_range_m
            row, col, x, y = row[keep], col[keep], x[keep], y[keep]
        if len(row) < 3:
            return []
        indices = cv2.convexHull(np.column_stack((col, row)).astype(np.int32), returnPoints=False).ravel()
        if len(indices) < 3:
            return []
        return [(float(x[i]), float(y[i])) for i in indices]
