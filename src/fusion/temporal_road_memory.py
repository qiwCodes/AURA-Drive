"""Experimental ego-local semantic road memory for simulation research."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from math import atan2, hypot, isfinite
from numbers import Integral
from typing import Any

import cv2
import numpy as np

from src.contracts.planning import SimObstacleObservation, VelocityProvenance

from .ego_motion import EgoMotionDelta, EgoMotionSource


class TemporalRoadCellState(int, Enum):
    UNKNOWN = 0
    CURRENT_OBSERVED_ROAD = 1
    HISTORICAL_OBSERVED_ROAD = 2
    OCCLUDED = 3
    OCCUPIED = 4
    STALE = 5
    CONTRADICTED = 6


class MemoryEgoMotionProvenance(str, Enum):
    IDEAL_POSE_ASSISTED = "ideal_pose_assisted"
    NOISY_ODOMETRY = "noisy_odometry"
    RECORDED_DATASET_POSE = "recorded_dataset_pose"
    UNAVAILABLE = "unavailable"


_State = TemporalRoadCellState
_BASE_SENSOR_SIGMA_M = 0.10
_NEAR_FIELD_MIN_X_M = -1.5
_NEAR_FIELD_BLIND_ZONE_MAX_X_M = 4.5


@dataclass(frozen=True)
class TemporalRoadMemoryConfig:
    x_min_m: float = -5.0
    x_max_m: float = 55.0
    y_min_m: float = -14.0
    y_max_m: float = 14.0
    resolution_m: float = 0.40
    max_memory_age_sec: float = 2.0
    max_pose_sigma_xy_m: float = 0.60
    max_pose_sigma_yaw_rad: float = 0.08
    max_step_jump_m: float = 4.0
    max_yaw_jump_rad: float = 0.50
    max_dt_sec: float = 0.60
    near_field_bridge_max_x_m: float = 8.5
    max_history_frames: int = 30
    ego_motion_provenance: MemoryEgoMotionProvenance = MemoryEgoMotionProvenance.IDEAL_POSE_ASSISTED

    def __post_init__(self) -> None:
        object.__setattr__(self, "ego_motion_provenance", MemoryEgoMotionProvenance(self.ego_motion_provenance))
        if not all(isfinite(value) for value in (
            self.x_min_m, self.x_max_m, self.y_min_m, self.y_max_m, self.near_field_bridge_max_x_m,
        )):
            raise ValueError("grid bounds and the bridge range must be finite")
        for name in ("resolution_m", "max_memory_age_sec", "max_pose_sigma_xy_m", "max_pose_sigma_yaw_rad",
                     "max_step_jump_m", "max_yaw_jump_rad", "max_dt_sec"):
            if not isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for span in (self.x_max_m - self.x_min_m, self.y_max_m - self.y_min_m):
            cells = span / self.resolution_m
            if not isfinite(cells) or round(cells) < 1 or abs(cells - round(cells)) > 1e-8:
                raise ValueError("grid bounds must span a positive whole number of cells")
        if (isinstance(self.max_history_frames, bool) or not isinstance(self.max_history_frames, Integral)
                or self.max_history_frames < 1):
            raise ValueError("max_history_frames must be a positive integer")

    @property
    def shape(self) -> tuple[int, int]:
        return (round((self.x_max_m - self.x_min_m) / self.resolution_m),
                round((self.y_max_m - self.y_min_m) / self.resolution_m))

    def x_centers(self) -> np.ndarray:
        return self.x_max_m - (np.arange(self.shape[0]) + 0.5) * self.resolution_m


@dataclass(frozen=True)
class TemporalRoadMemoryFrame:
    frame_id: int
    timestamp_sec: float
    warnings: tuple[str, ...]
    discontinuity: bool
    contradiction_invalidations: int
    occlusion_invalidations: int
    pose_sigma_xy_step_m: float
    pose_sigma_yaw_step_rad: float
    pose_age_sec: float


@dataclass(frozen=True)
class TemporalRoadMemorySnapshot(TemporalRoadMemoryFrame):
    config: TemporalRoadMemoryConfig
    state_grid: np.ndarray
    obs_timestamp_grid: np.ndarray
    age_sec_grid: np.ndarray
    spatial_sigma_m_grid: np.ndarray
    observation_count_grid: np.ndarray

    @property
    def ego_motion_provenance(self) -> MemoryEgoMotionProvenance:
        return self.config.ego_motion_provenance

    @property
    def ego_motion_provenance_label(self) -> str:
        if self.ego_motion_provenance == MemoryEgoMotionProvenance.IDEAL_POSE_ASSISTED:
            return "Ideal-pose-assisted research. Autonomous neural localization is outside this experiment's scope."
        return self.ego_motion_provenance.value

    def summary(self) -> dict[str, Any]:
        return {
            "ego_motion_provenance": self.ego_motion_provenance.value,
            "ego_motion_provenance_label": self.ego_motion_provenance_label,
            "state_counts": {state.name: int((self.state_grid == state).sum()) for state in _State},
            "warnings": list(self.warnings),
            "discontinuity": self.discontinuity,
            "contradiction_invalidations": self.contradiction_invalidations,
            "occlusion_invalidations": self.occlusion_invalidations,
            "pose_sigma_xy_step_m": self.pose_sigma_xy_step_m,
            "pose_sigma_yaw_step_rad": self.pose_sigma_yaw_step_rad,
            "pose_age_sec": self.pose_age_sec,
        }


def _mask(mask: np.ndarray, shape: tuple[int, int], name: str) -> np.ndarray:
    if mask.shape != shape or mask.dtype.kind not in "biu" or (
        mask.dtype != np.bool_ and not np.isin(mask, [0, 1, 255]).all()
    ):
        raise ValueError(f"{name} must be a binary BEV mask of shape {shape}")
    return mask.astype(bool, copy=False)


def _readonly_copy(array: np.ndarray) -> np.ndarray:
    copy = array.copy()
    copy.setflags(write=False)
    return copy


class TemporalRoadMemoryMap:
    """Fixed-size raster in OccupancyConfig row/column order with separate state codes."""

    def __init__(self, config: TemporalRoadMemoryConfig = TemporalRoadMemoryConfig()) -> None:
        self.config = config
        rows, cols = np.indices(config.shape)
        x = config.x_max_m - (rows + 0.5) * config.resolution_m
        y = config.y_max_m - (cols + 0.5) * config.resolution_m
        self._xy = np.stack((x, y), axis=-1)
        self._xyz = np.column_stack((self._xy.reshape(-1, 2), np.zeros(x.size)))
        self._radius = np.hypot(x, y)
        self.state_grid = np.zeros(config.shape, dtype=np.uint8)
        self.obs_timestamp_grid = np.empty(config.shape)
        self.age_sec_grid = np.empty(config.shape)
        self.spatial_sigma_m_grid = np.empty(config.shape)
        self.observation_count_grid = np.empty(config.shape, dtype=np.uint32)
        self._yaw_sigma_grid = np.empty(config.shape)
        self.history: deque[TemporalRoadMemoryFrame] = deque(maxlen=config.max_history_frames)
        self.reset()
        self._pending_reset = None

    def _clear_raster(self) -> None:
        self.state_grid.fill(_State.UNKNOWN)
        self.obs_timestamp_grid.fill(np.nan)
        self.age_sec_grid.fill(np.inf)
        self.spatial_sigma_m_grid.fill(np.inf)
        self.observation_count_grid.fill(0)
        self._yaw_sigma_grid.fill(0)

    def reset(self, reason: str = "explicit_reset") -> None:
        self._clear_raster()
        self.history.clear()
        self._pending_reset: str | None = reason

    @staticmethod
    def extract_conservative_road_polygon_xy(
        snapshot: TemporalRoadMemorySnapshot, *, include_historical_near_field: bool = True,
    ) -> list[tuple[float, float]]:
        return extract_conservative_road_polygon_xy(snapshot, include_historical_near_field=include_historical_near_field)

    def _road_polygon_mask(self, polygon_xy: Sequence[tuple[float, float]]) -> np.ndarray:
        mask = np.zeros(self.config.shape, dtype=bool)
        if len(polygon_xy) == 0:
            return mask
        polygon = np.asarray(polygon_xy, dtype=np.float32)
        if polygon.shape != (len(polygon_xy), 2) or len(polygon) < 3 or not np.isfinite(polygon).all():
            raise ValueError("current_road_polygon_xy requires at least three finite XY vertices")
        xy = self._xy.reshape(-1, 2)
        indices = np.flatnonzero(((xy >= polygon.min(axis=0)) & (xy <= polygon.max(axis=0))).all(axis=1))
        mask.flat[indices] = [cv2.pointPolygonTest(polygon, tuple(xy[index]), False) >= 0 for index in indices]
        return mask

    def _obstacle_masks(self, obstacles: Sequence[SimObstacleObservation]) -> tuple[np.ndarray, np.ndarray, int]:
        occupied = np.zeros(self.config.shape, dtype=bool)
        shadow = np.zeros_like(occupied)
        unresolved = 0
        for obs in obstacles:
            if (obs.velocity_provenance == VelocityProvenance.SIMULATOR_GROUND_TRUTH
                    or obs.provenance.get("contains_ground_truth") or obs.provenance.get("is_ground_truth")
                    or obs.provenance.get("geometry_source") in {
                        "simulator_oracle", "simulator_oracle_geometry", "mode_b_perfect_geometry_control",
                    }):
                raise ValueError("temporal road memory requires perception-sourced obstacle observations")
            if not obs.is_metric or obs.is_unresolved_image_plane:
                unresolved += 1
                continue

            if obs.polygon_xy is None:
                half_size = np.array([obs.length_m, obs.width_m]) / 2
                c, s = np.cos(obs.yaw_rad), np.sin(obs.yaw_rad)
                footprint = (_BOX_SIGNS * half_size) @ np.array([[c, s], [-s, c]]) + [obs.x_m, obs.y_m]
            else:
                footprint = np.asarray(obs.polygon_xy)
            margin = np.maximum([obs.bound_x_m, obs.bound_y_m], 1.96 * np.array([obs.sigma_x_m, obs.sigma_y_m]))
            # Include every cell the footprint can intersect, including subcell obstacles.
            expanded = footprint[:, None, :] + _BOX_SIGNS * (margin + self.config.resolution_m / 2)
            hull = cv2.convexHull(expanded.reshape(-1, 2).astype(np.float32))[:, 0].astype(np.float64)
            if not np.isfinite(hull).all() or len(hull) < 3:
                raise ValueError("obstacle geometry must yield a finite footprint with positive area")

            inside = np.ones_like(occupied)
            enters = np.zeros(self.config.shape)
            exits = np.ones(self.config.shape)
            for start, end in zip(hull, np.roll(hull, -1, axis=0), strict=True):
                edge_x, edge_y = end - start
                # Intersect the sightline t * XY with every convex hull half-plane.
                slope = edge_x * self._xy[..., 1] - edge_y * self._xy[..., 0]
                rhs = edge_x * start[1] - edge_y * start[0]
                inside &= slope >= rhs
                crossing = np.divide(rhs, slope, out=np.zeros_like(slope), where=slope != 0)
                enters = np.maximum(enters, np.where(slope > 0, crossing, 0))
                exits = np.minimum(exits, np.where(slope < 0, crossing, np.where((slope == 0) & (rhs > 0), -1, 1)))
            occupied |= inside
            shadow |= (enters <= exits) & (enters < 1)
        return occupied, shadow & ~occupied, unresolved

    def _motion_issue(
        self, timestamp_sec: float, motion: EgoMotionDelta | None, pose_age: float, max_pose_age: float,
    ) -> tuple[str | None, bool]:
        dt = timestamp_sec - self.history[-1].timestamp_sec
        cfg = self.config
        if dt <= 0 or dt > cfg.max_dt_sec:
            return "timestamp_discontinuity", True
        if (cfg.ego_motion_provenance == MemoryEgoMotionProvenance.UNAVAILABLE
                or motion is None or not motion.can_warp_bev):
            return "ego_motion_unavailable_or_non_metric", False
        if (motion.source == EgoMotionSource.SYNTHETIC_GROUND_TRUTH
                and cfg.ego_motion_provenance != MemoryEgoMotionProvenance.IDEAL_POSE_ASSISTED):
            return "ideal_pose_requires_explicit_provenance", False
        if (cfg.ego_motion_provenance == MemoryEgoMotionProvenance.RECORDED_DATASET_POSE
                and not motion.is_external_dataset_pose):
            return "recorded_pose_provenance_mismatch", False
        if motion.dt_sec is not None and (
            not 0 < motion.dt_sec <= cfg.max_dt_sec or abs(motion.dt_sec - dt) > 1e-3
        ):
            return "ego_motion_timestamp_discontinuity", True
        transform = motion.T_curr_from_prev_vehicle
        derived_dx, derived_dy, _ = transform.rotation.T @ transform.translation
        derived_yaw = atan2(transform.rotation[1, 0], transform.rotation[0, 0])
        dx = derived_dx if motion.dx_forward_m is None else motion.dx_forward_m
        dy = derived_dy if motion.dy_lateral_m is None else motion.dy_lateral_m
        yaw = derived_yaw if motion.dyaw_rad is None else motion.dyaw_rad
        if (not all(isfinite(value) for value in (dx, dy, yaw))
                or max(hypot(dx, dy), hypot(derived_dx, derived_dy)) > cfg.max_step_jump_m
                or max(abs(yaw), abs(derived_yaw)) > cfg.max_yaw_jump_rad):
            return "ego_motion_jump_discontinuity", True
        if pose_age > max_pose_age:
            return "stale_ego_pose", False
        return None, False

    def _warp(self, motion: EgoMotionDelta, timestamp: float, sigma_xy: float, sigma_yaw: float) -> bool:
        cfg = self.config
        previous = motion.T_curr_from_prev_vehicle.inverse().transform_points(self._xyz)
        # Pixel-center inverse sampling on a uniform lattice. No categorical interpolation.
        row = np.floor((cfg.x_max_m - previous[:, 0]) / cfg.resolution_m)
        col = np.floor((cfg.y_max_m - previous[:, 1]) / cfg.resolution_m)
        in_bounds = (row >= 0) & (row < cfg.shape[0]) & (col >= 0) & (col < cfg.shape[1])
        source = (row[in_bounds].astype(np.intp), col[in_bounds].astype(np.intp))
        prior = self.state_grid[source]
        viable = (prior == _State.CURRENT_OBSERVED_ROAD) | (prior == _State.HISTORICAL_OBSERVED_ROAD)
        source = (source[0][viable], source[1][viable])
        target = np.flatnonzero(in_bounds)[viable]
        timestamps = self.obs_timestamp_grid[source]
        age = timestamp - timestamps
        uncertainty = np.hypot(np.hypot(self.spatial_sigma_m_grid[source], sigma_xy), self._radius.flat[target] * sigma_yaw)
        yaw = np.hypot(self._yaw_sigma_grid[source], sigma_yaw)
        counts = self.observation_count_grid[source]
        too_uncertain = (uncertainty > cfg.max_pose_sigma_xy_m) | (yaw > cfg.max_pose_sigma_yaw_rad)
        expired = (age > cfg.max_memory_age_sec) | too_uncertain
        self._clear_raster()
        self.state_grid.flat[target] = np.where(expired, _State.STALE, _State.HISTORICAL_OBSERVED_ROAD)
        self.obs_timestamp_grid.flat[target] = timestamps
        self.age_sec_grid.flat[target] = age
        self.spatial_sigma_m_grid.flat[target] = uncertainty
        self._yaw_sigma_grid.flat[target] = yaw
        self.observation_count_grid.flat[target] = counts
        return bool(too_uncertain.any())

    def update(
        self, frame_id: int, timestamp_sec: float, *,
        current_road_polygon_xy: Sequence[tuple[float, float]] | None = None,
        current_road_mask_bev: np.ndarray | None = None,
        current_visible_fov_mask_bev: np.ndarray | None = None,
        current_non_road_mask_bev: np.ndarray | None = None,
        obstacles_ego_local: Sequence[SimObstacleObservation] = (),
        ego_motion: EgoMotionDelta | None = None,
        pose_sigma_xy_step_m: float = 0.0,
        pose_sigma_yaw_step_rad: float = 0.0,
        pose_age_sec: float = 0.0,
        max_pose_age_sec: float = 0.25,
    ) -> TemporalRoadMemorySnapshot:
        """Update using camera-derived masks, already FOV-clipped when no FOV mask is supplied."""
        if (isinstance(frame_id, bool) or not isinstance(frame_id, Integral) or frame_id < 0
                or not all(isfinite(value) and value >= 0 for value in (
                    timestamp_sec, pose_sigma_xy_step_m, pose_sigma_yaw_step_rad, pose_age_sec, max_pose_age_sec,
                ))):
            raise ValueError("frame ID, timestamps, pose ages and pose uncertainties must be finite and nonnegative")
        if current_road_polygon_xy is not None and current_road_mask_bev is not None:
            raise ValueError("supply one current semantic road representation")
        shape = self.config.shape
        road = (_mask(current_road_mask_bev, shape, "current_road_mask_bev").copy()
                if current_road_mask_bev is not None else
                self._road_polygon_mask(current_road_polygon_xy if current_road_polygon_xy is not None else ()))
        non_road = (np.zeros(shape, dtype=bool) if current_non_road_mask_bev is None else
                    _mask(current_non_road_mask_bev, shape, "current_non_road_mask_bev").copy())
        if current_visible_fov_mask_bev is not None:
            visible = _mask(current_visible_fov_mask_bev, shape, "current_visible_fov_mask_bev")
            road &= visible
            non_road &= visible
        occupied, shadow, unresolved_count = self._obstacle_masks(obstacles_ego_local)

        warnings = [self._pending_reset] if self._pending_reset is not None else []
        self._pending_reset = None
        discontinuity = bool(warnings)
        if self.history:
            issue, jump = self._motion_issue(timestamp_sec, ego_motion, pose_age_sec, max_pose_age_sec)
            discontinuity |= jump
            if issue is not None:
                warnings.append(issue)
                self._clear_raster()
            elif self._warp(ego_motion, timestamp_sec, pose_sigma_xy_step_m, pose_sigma_yaw_step_rad):
                warnings.append("pose_uncertainty_exceeded")

        historical = self.state_grid == _State.HISTORICAL_OBSERVED_ROAD
        contradicted = historical & non_road & ~occupied
        occluded_history = historical & shadow & ~contradicted
        if unresolved_count:
            self.state_grid[historical] = _State.STALE
            warnings.append("historical_memory_invalidated_by_unresolved_obstacle")
        road &= ~(non_road | occupied | shadow)
        self.state_grid[road] = _State.CURRENT_OBSERVED_ROAD
        self.obs_timestamp_grid[road] = timestamp_sec
        self.age_sec_grid[road] = 0
        self.spatial_sigma_m_grid[road] = _BASE_SENSOR_SIGMA_M
        self._yaw_sigma_grid[road] = 0
        counts = self.observation_count_grid[road]
        self.observation_count_grid[road] = np.minimum(counts, np.iinfo(counts.dtype).max - 1) + 1
        self.state_grid[contradicted] = _State.CONTRADICTED
        self.state_grid[shadow & ~contradicted] = _State.OCCLUDED
        self.state_grid[occupied] = _State.OCCUPIED

        metadata = TemporalRoadMemoryFrame(
            frame_id, timestamp_sec, tuple(warnings), discontinuity, int(contradicted.sum()),
            int(occluded_history.sum()), pose_sigma_xy_step_m, pose_sigma_yaw_step_rad, pose_age_sec,
        )
        self.history.append(metadata)
        return TemporalRoadMemorySnapshot(
            **vars(metadata), config=self.config, state_grid=_readonly_copy(self.state_grid),
            obs_timestamp_grid=_readonly_copy(self.obs_timestamp_grid), age_sec_grid=_readonly_copy(self.age_sec_grid),
            spatial_sigma_m_grid=_readonly_copy(self.spatial_sigma_m_grid),
            observation_count_grid=_readonly_copy(self.observation_count_grid),
        )


_BOX_SIGNS = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])


def _eligible_road(snapshot: TemporalRoadMemorySnapshot, include_historical: bool) -> np.ndarray:
    state, cfg = snapshot.state_grid, snapshot.config
    eligible = state == _State.CURRENT_OBSERVED_ROAD
    if include_historical:
        x = cfg.x_centers()[:, None]
        eligible |= (
            (state == _State.HISTORICAL_OBSERVED_ROAD) & (x >= _NEAR_FIELD_MIN_X_M)
            & (x <= cfg.near_field_bridge_max_x_m) & (snapshot.age_sec_grid <= cfg.max_memory_age_sec)
            & (snapshot.spatial_sigma_m_grid <= cfg.max_pose_sigma_xy_m)
        )
    return eligible


@dataclass(frozen=True)
class _RoadSpan:
    row: int
    start: int
    stop: int
    area: int
    previous: _RoadSpan | None


def extract_conservative_road_polygon_xy(
    snapshot: TemporalRoadMemorySnapshot, *, include_historical_near_field: bool = True,
) -> list[tuple[float, float]]:
    """Extract a single hole-free semantic road corridor, without spanning excluded cells.

    shortcut: one contiguous span per row can drop valid side branches, return multiple rings if the downstream interface supports them.
    """
    eligible = _eligible_road(snapshot, include_historical_near_field)
    best = None
    previous_row: list[_RoadSpan] = []
    for row, cells in enumerate(eligible):
        edges = np.flatnonzero(np.diff(cells, prepend=False, append=False))
        spans = []
        for start, stop in edges.reshape(-1, 2):
            parent = max((span for span in previous_row if span.start < stop and start < span.stop),
                         key=lambda span: span.area, default=None)
            span = _RoadSpan(row, int(start), int(stop), int(stop - start) + (parent.area if parent else 0), parent)
            spans.append(span)
            if best is None or span.area > best.area:
                best = span
        previous_row = spans
    if best is None:
        return []

    selected = []
    while best is not None:
        selected.append(best)
        best = best.previous
    selected.reverse()
    left, right = [], []
    for index, span in enumerate(selected):
        # Join adjacent spans inside their intersection; the inset also keeps rasterization in bounds.
        top = selected[index - 1] if index else span
        bottom = selected[index + 1] if index + 1 < len(selected) else span
        r1, r2 = span.row + 0.05, span.row + 0.95
        c1, c2 = span.start + 0.05, span.stop - 0.05
        left.extend(((r1, max(c1, top.start + 0.05)), (r1, c1),
                     (r2, c1), (r2, max(c1, bottom.start + 0.05))))
        right.extend(((r1, min(c2, top.stop - 0.05)), (r1, c2),
                      (r2, c2), (r2, min(c2, bottom.stop - 0.05))))
    cfg = snapshot.config
    points = np.asarray(left + right[::-1], dtype=np.float64)
    points = points[np.any(points != np.roll(points, 1, axis=0), axis=1)]
    # All vertices lie on parallel edges, so only exact collinear runs can be simplified.
    incoming = points - np.roll(points, 1, axis=0)
    outgoing = np.roll(points, -1, axis=0) - points
    corners = points[incoming[:, 0] * outgoing[:, 1] != incoming[:, 1] * outgoing[:, 0]]
    return [(float(cfg.x_max_m - r * cfg.resolution_m), float(cfg.y_max_m - c * cfg.resolution_m))
            for r, c in corners]


def evaluate_memory_against_gt_masks(
    snapshot: TemporalRoadMemorySnapshot, gt_free_road_mask_bev: np.ndarray, gt_occupied_mask_bev: np.ndarray,
) -> dict[str, Any]:
    """Offline diagnostics for the eligible road raster before single-polygon extraction."""
    shape = snapshot.state_grid.shape
    gt_occupied = _mask(gt_occupied_mask_bev, shape, "gt_occupied_mask_bev")
    gt_free = _mask(gt_free_road_mask_bev, shape, "gt_free_road_mask_bev") & ~gt_occupied
    eligible = _eligible_road(snapshot, include_historical=True)
    historical = snapshot.state_grid == _State.HISTORICAL_OBSERVED_ROAD
    x = snapshot.config.x_centers()[:, None]
    near_free = gt_free & (x >= _NEAR_FIELD_MIN_X_M) & (x < _NEAR_FIELD_BLIND_ZONE_MAX_X_M)
    return {
        "false_free_rate": int((eligible & ~gt_free).sum()) / max(1, int(eligible.sum())),
        "false_free_on_occupied_cells": int((eligible & gt_occupied).sum()),
        "occupancy_error_cells": int(((snapshot.state_grid == _State.OCCUPIED) ^ gt_occupied).sum()),
        "near_field_coverage_ratio": int((eligible & near_free).sum()) / max(1, int(near_free.sum())),
        "mean_historical_age_sec": float(snapshot.age_sec_grid[historical].mean()) if historical.any() else None,
        "mean_spatial_sigma_m": float(snapshot.spatial_sigma_m_grid[historical].mean()) if historical.any() else None,
        "contradiction_invalidations": snapshot.contradiction_invalidations,
        "occlusion_invalidations": snapshot.occlusion_invalidations,
    }
