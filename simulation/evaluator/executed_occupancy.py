"""Timestamped, read-only occupancy checks for executed simulated physics."""

from dataclasses import asdict, dataclass
from math import cos, hypot, pi, sin

import cv2
import numpy as np

from src.contracts.planning import STATE_TO_CODE, VEHICLE_COORDINATE_FRAME, SpatialEvidenceState
from src.contracts.simulation import SimVehicleState
from src.planning.occupancy import OccupancyGrid2D, oriented_box_corners

MAX_OBSERVATION_AGE_SEC = 0.45
_UNKNOWN = STATE_TO_CODE[SpatialEvidenceState.UNKNOWN]
_OCCLUDED = STATE_TO_CODE[SpatialEvidenceState.OCCLUDED]
_OUTSIDE = STATE_TO_CODE[SpatialEvidenceState.OUTSIDE_VALID_RANGE]


@dataclass(frozen=True)
class ExecutedOccupancySample:
    status: str
    timestamp_sec: float | None = None
    frame_id: int | None = None
    unknown: bool | None = None
    occluded: bool | None = None
    initial_unknown: bool | None = None
    initial_occluded: bool | None = None
    entered_unknown: bool | None = None
    entered_occluded: bool | None = None
    swept_unknown: bool | None = None
    swept_occluded: bool | None = None
    interval_frame_id: int | None = None
    interval_timestamp_sec: float | None = None
    interval_status: str = "unavailable"

    def to_dict(self) -> dict:
        return {"schema_version": "7.1.0-executed-occupancy", **asdict(self)}


@dataclass(frozen=True)
class ObservedOccupancy:
    grid: OccupancyGrid2D
    origin: tuple[float, float, float]
    timestamp_sec: float
    frame_id: int
    coordinate_frame: str = VEHICLE_COORDINATE_FRAME
    stale_source: bool = False


def _usable(observation: ObservedOccupancy | None, now: float) -> str:
    if observation is None:
        return "unavailable"
    if observation.coordinate_frame != VEHICLE_COORDINATE_FRAME:
        return "coordinate_frame_mismatch"
    if observation.stale_source:
        return "stale"
    age = round(now - observation.timestamp_sec, 9)
    if not 0 <= age <= MAX_OBSERVATION_AGE_SEC:
        return "stale" if age > MAX_OBSERVATION_AGE_SEC else "future_observation"
    return "measured"


def _corners(ego: SimVehicleState, observation: ObservedOccupancy, length: float, width: float) -> np.ndarray:
    x, y, yaw = observation.origin
    dx, dy = ego.x_m - x, ego.y_m - y
    c, s = cos(yaw), sin(yaw)
    return oriented_box_corners(dx * c + dy * s, -dx * s + dy * c, length, width, ego.yaw_rad - yaw)


def _cell_overlap(grid: OccupancyGrid2D, hull: np.ndarray, expansion: float = 0.) -> tuple[bool, bool, bool]:
    """Closed cell squares vs. convex polygon via separating axes."""
    cfg = grid.config
    low = hull.min(axis=0) - expansion
    high = hull.max(axis=0) + expansion
    row_lo, col_lo = grid.xy_to_rc(*high)
    row_hi, col_hi = grid.xy_to_rc(*low)
    range_x = min(cfg.x_max_m, grid.reliable_range_x_m if grid.reliable_range_x_m is not None else cfg.x_max_m)
    outside = low[0] < cfg.x_min_m or high[0] > range_x or low[1] < cfg.y_min_m or high[1] > cfg.y_max_m
    # Include contact at the lower edge of the preceding cell.
    r0, r1 = max(0, row_lo - 1), min(grid.height, row_hi + 1)
    c0, c1 = max(0, col_lo - 1), min(grid.width, col_hi + 1)
    x = cfg.x_max_m - (np.arange(r0, r1)[:, None] + .5) * cfg.resolution_m
    y = cfg.y_max_m - (np.arange(c0, c1)[None, :] + .5) * cfg.resolution_m
    if r0 >= r1 or c0 >= c1:
        return False, False, True
    edges = np.roll(hull, -1, axis=0) - hull
    axes = np.vstack((np.eye(2), np.column_stack((edges[:, 1], -edges[:, 0]))))
    mask = np.ones((r1 - r0, c1 - c0), dtype=bool)
    for axis in axes:
        projection = hull @ axis
        support = .5 * cfg.resolution_m * np.abs(axis).sum() + expansion * np.linalg.norm(axis)
        centers = x * axis[0] + y * axis[1]
        mask &= (centers >= projection.min() - support - 1e-9) & (centers <= projection.max() + support + 1e-9)
    codes = grid.grid[r0:r1, c0:c1][mask]
    return bool(np.any(codes == _UNKNOWN)), bool(np.any(codes == _OCCLUDED)), outside or bool(np.any(codes == _OUTSIDE))


def _result(hit: bool, outside: bool) -> bool | None:
    return True if hit else None if outside else False


def evaluate_executed_occupancy(
    now: float, ego: SimVehicleState, observation: ObservedOccupancy | None,
    *, length: float, width: float, previous: tuple[float, SimVehicleState, ObservedOccupancy | None] | None,
) -> ExecutedOccupancySample:
    """Sample current evidence and sweep the prior interval without looking ahead."""
    status = _usable(observation, now)
    point_unknown = point_occluded = None
    if status == "measured" and observation is not None:
        u, o, outside = _cell_overlap(observation.grid, _corners(ego, observation, length, width))
        point_unknown, point_occluded = _result(u, outside), _result(o, outside)
        status = "partially_outside_evidence" if outside else status
    interval_unknown = interval_occluded = entered_unknown = entered_occluded = None
    interval_status = "initial" if previous is None else "unavailable"
    interval = None
    if previous is not None:
        interval_start, prior_ego, interval = previous
        interval_status = _usable(interval, interval_start)
        if interval_status == "measured":
            interval_status = _usable(interval, now)
        if interval_status == "measured" and interval is not None:
            start = _corners(prior_ego, interval, length, width)
            stop = _corners(ego, interval, length, width)
            yaw_delta = abs((ego.yaw_rad - prior_ego.yaw_rad + pi) % (2 * pi) - pi)
            moved = hypot(ego.x_m - prior_ego.x_m, ego.y_m - prior_ego.y_m) > 1e-9 or yaw_delta > 1e-9
            # Arc sagitta bounds deviations from each interpolated corner chord.
            inflation = .5 * hypot(length, width) * (1 - cos(yaw_delta / 2))
            hull = cv2.convexHull(np.vstack((start, stop)).astype(np.float32)).reshape(-1, 2)
            u, o, outside = _cell_overlap(interval.grid, hull, inflation)
            start_u, start_o, start_outside = _cell_overlap(interval.grid, start)
            interval_unknown, interval_occluded = _result(u, outside), _result(o, outside)
            entered_unknown = None if start_outside or interval_unknown is None else moved and not start_u and u
            entered_occluded = None if start_outside or interval_occluded is None else moved and not start_o and o
            interval_status = "partially_outside_evidence" if outside else interval_status
    return ExecutedOccupancySample(
        status=status, frame_id=observation.frame_id if observation else None,
        timestamp_sec=observation.timestamp_sec if observation else None,
        unknown=point_unknown, occluded=point_occluded,
        initial_unknown=point_unknown if previous is None else None,
        initial_occluded=point_occluded if previous is None else None,
        entered_unknown=entered_unknown, entered_occluded=entered_occluded,
        swept_unknown=interval_unknown, swept_occluded=interval_occluded,
        interval_status=interval_status, interval_frame_id=interval.frame_id if interval else None,
        interval_timestamp_sec=interval.timestamp_sec if interval else None,
    )
