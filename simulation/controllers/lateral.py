"""Lateral trajectory tracking for the center-referenced software simulator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import atan2, copysign, cos, hypot, isfinite, remainder, sin, sqrt, tan, tau
from time import perf_counter_ns

from src.contracts.planning import TrajectoryPoint
from src.contracts.simulation import ObservedEgoState, SimVehicleState, VehicleParameters, _finite, _finite_fields


@dataclass(frozen=True, slots=True)
class ReferenceWaypoint:
    """World-frame center-path position and tangent, with yaw CCW from +x."""

    x_m: float
    y_m: float
    yaw_rad: float
    speed_mps: float = 0.0
    curvature_rad_per_m: float = 0.0
    t_sec: float = 0.0

    def __post_init__(self) -> None:
        _finite_fields(self, "x_m", "y_m", "yaw_rad", "curvature_rad_per_m")
        _finite_fields(self, "speed_mps", "t_sec", min_val=0.0)


ReferenceTrajectory = Sequence[ReferenceWaypoint] | Sequence[TrajectoryPoint]


def extract_reference_waypoints(trajectory: ReferenceTrajectory) -> tuple[ReferenceWaypoint, ...]:
    """Adapt Phase 04 trajectory points, preserving their order and tangent data."""
    if not isinstance(trajectory, Sequence) or not trajectory:
        raise ValueError("reference trajectory must contain at least one waypoint")
    waypoints = []
    for point in trajectory:
        if isinstance(point, ReferenceWaypoint):
            waypoints.append(point)
        elif isinstance(point, TrajectoryPoint):
            waypoints.append(ReferenceWaypoint(
                point.x_m, point.y_m, point.yaw_rad, max(0.0, point.speed_mps),
                point.curvature_rad_per_m, point.t_sec,
            ))
        else:
            raise ValueError("reference trajectory requires ReferenceWaypoint or TrajectoryPoint records")
    return tuple(waypoints)


@dataclass(frozen=True, slots=True)
class LateralControlOutput:
    steering_rad: float
    cross_track_error_m: float
    heading_error_rad: float
    lookahead_m: float
    nearest_index: int
    target_index: int
    saturated: bool
    compute_latency_ms: float


class LateralController(ABC):
    name: str

    def __init__(self, vehicle_params: VehicleParameters | None = None) -> None:
        if vehicle_params is not None and not isinstance(vehicle_params, VehicleParameters):
            raise ValueError("vehicle_params must be a simulation VehicleParameters record")
        self.vehicle_params = vehicle_params if vehicle_params is not None else VehicleParameters()

    def reset(self) -> None:
        """The lateral controllers are stateless between simulation steps."""

    @abstractmethod
    def compute(
        self, ego_state: SimVehicleState | ObservedEgoState, reference: ReferenceTrajectory, dt_sec: float,
    ) -> LateralControlOutput:
        """Return a simulated steering target in radians."""


@dataclass(frozen=True, slots=True)
class PurePursuitConfig:
    lookahead_min_m: float = 4.0
    lookahead_gain_s: float = 0.55
    lookahead_max_m: float = 18.0

    def __post_init__(self) -> None:
        _finite_fields(self, "lookahead_min_m", positive=True)
        _finite_fields(self, "lookahead_gain_s", min_val=0.0)
        _finite_fields(self, "lookahead_max_m", min_val=self.lookahead_min_m)


@dataclass(frozen=True, slots=True)
class StanleyConfig:
    k_cte: float = 1.8
    k_soft_mps: float = 1.5
    k_heading: float = 1.0
    k_yaw_damp: float = 0.15

    def __post_init__(self) -> None:
        _finite_fields(self, "k_soft_mps", positive=True)
        _finite_fields(self, "k_cte", "k_heading", "k_yaw_damp", min_val=0.0)


@dataclass(frozen=True, slots=True)
class SimpleReferenceLateralConfig:
    k_y: float = 0.35
    k_yaw: float = 1.1

    def __post_init__(self) -> None:
        _finite_fields(self, "k_y", "k_yaw", min_val=0.0)


@dataclass(frozen=True, slots=True)
class _Projection:
    cross_track_error_m: float
    yaw_rad: float
    curvature_rad_per_m: float
    segment_index: int
    fraction: float


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _validate_ego_state(ego_state: SimVehicleState | ObservedEgoState) -> None:
    if not isinstance(ego_state, (SimVehicleState, ObservedEgoState)):
        raise ValueError("ego_state must be a SimVehicleState or ObservedEgoState")


def _validate_step(ego_state: SimVehicleState | ObservedEgoState, dt_sec: float) -> float:
    _validate_ego_state(ego_state)
    return _finite("dt_sec", dt_sec, min_val=0.0)


def _project_reference(x_m: float, y_m: float, reference: ReferenceTrajectory) -> _Projection:
    segment_index, fraction = 0, 0.0
    closest_x, closest_y = reference[0].x_m, reference[0].y_m
    closest_distance = hypot(x_m - closest_x, y_m - closest_y)
    for index, (start, end) in enumerate(pairwise(reference)):
        dx, dy = end.x_m - start.x_m, end.y_m - start.y_m
        length = hypot(dx, dy)
        if not isfinite(length):
            raise ValueError("reference segment length must be finite")
        if length == 0.0:
            continue
        along = (x_m - start.x_m) * (dx / length) + (y_m - start.y_m) * (dy / length)
        if not isfinite(along):
            raise ValueError("reference projection must be finite")
        weight = _clamp(along / length, 0.0, 1.0)
        px, py = start.x_m + weight * dx, start.y_m + weight * dy
        distance = hypot(x_m - px, y_m - py)
        if distance < closest_distance:
            segment_index, fraction = index, weight
            closest_x, closest_y, closest_distance = px, py, distance

    start = reference[segment_index]
    end = reference[min(segment_index + 1, len(reference) - 1)]
    start_yaw = remainder(start.yaw_rad, tau)
    yaw = start_yaw + fraction * remainder(remainder(end.yaw_rad, tau) - start_yaw, tau)
    curvature = (1.0 - fraction) * start.curvature_rad_per_m + fraction * end.curvature_rad_per_m
    # Positive is to the right of the path: the correction points toward world-left on a +x path.
    cte = cos(yaw) * (closest_y - y_m) - sin(yaw) * (closest_x - x_m)
    return _Projection(_finite("cross_track_error_m", cte), yaw, curvature, segment_index, fraction)


def _advance_reference(
    reference: tuple[ReferenceWaypoint, ...], projection: _Projection, distance_m: float,
) -> tuple[float, float, int]:
    fraction = projection.fraction
    for index in range(projection.segment_index, len(reference) - 1):
        start, end = reference[index], reference[index + 1]
        dx, dy = end.x_m - start.x_m, end.y_m - start.y_m
        length = hypot(dx, dy)
        remaining = (1.0 - fraction) * length
        if length > 0.0 and distance_m <= remaining:
            weight = fraction + distance_m / length
            return start.x_m + weight * dx, start.y_m + weight * dy, index + 1
        distance_m -= remaining
        fraction = 0.0
    return reference[-1].x_m, reference[-1].y_m, len(reference) - 1


def _steering_from_center_curvature(curvature_rad_per_m: float, wheelbase_m: float) -> float:
    # k*L = tan(delta) / hypot(1, 0.5*tan(delta)). atan2 also covers the unreachable |k*L| >= 2 limit.
    scaled = _clamp(curvature_rad_per_m * wheelbase_m, -2.0, 2.0)
    return atan2(scaled, sqrt(1.0 - (0.5 * scaled) ** 2))


def _output(
    raw_steering: float, limit: float, projection: _Projection, heading_error: float, started_ns: int,
    *, lookahead_m: float = 0.0, target_index: int | None = None, smooth: bool = False,
) -> LateralControlOutput:
    raw_steering = _finite("steering_rad", raw_steering)
    knee = 0.9 * limit if smooth else limit
    magnitude = abs(raw_steering)
    if magnitude > knee and knee < limit:
        # Match slope 1 at the knee and slope 0 where the hard limit begins.
        weight = min(1.0, (magnitude - knee) / (2.0 * (limit - knee)))
        steering = copysign(knee + (limit - knee) * weight * (2.0 - weight), raw_steering)
    else:
        steering = _clamp(raw_steering, -limit, limit)
    nearest_index = projection.segment_index + int(projection.fraction > 0.5)
    return LateralControlOutput(
        steering, projection.cross_track_error_m, heading_error, lookahead_m, nearest_index,
        nearest_index if target_index is None else target_index, magnitude > knee,
        (perf_counter_ns() - started_ns) / 1_000_000.0,
    )


class PurePursuitController(LateralController):
    name = "pure_pursuit"

    def __init__(self, config: PurePursuitConfig | None = None, vehicle_params: VehicleParameters | None = None) -> None:
        super().__init__(vehicle_params)
        self.config = config if config is not None else PurePursuitConfig()

    def compute(
        self, ego_state: SimVehicleState | ObservedEgoState, reference: ReferenceTrajectory, dt_sec: float,
    ) -> LateralControlOutput:
        started = perf_counter_ns()
        _validate_step(ego_state, dt_sec)
        points = extract_reference_waypoints(reference)
        x_m, y_m, yaw = ego_state.x_m, ego_state.y_m, remainder(ego_state.yaw_rad, tau)
        projection = _project_reference(x_m, y_m, points)
        cfg, params = self.config, self.vehicle_params
        lookahead = min(cfg.lookahead_max_m, cfg.lookahead_min_m + cfg.lookahead_gain_s * ego_state.speed_mps)
        x_target, y_target, target_index = _advance_reference(points, projection, lookahead)
        dx, dy = x_target - x_m, y_target - y_m
        distance = _finite("lookahead chord distance", hypot(dx, dy))
        alpha = remainder(atan2(dy, dx) - yaw, tau)
        curvature = 2.0 * sin(alpha) / distance if distance > 1e-9 else 0.0
        steer = _steering_from_center_curvature(curvature, params.wheelbase_m)
        return _output(
            steer, params.max_steer_rad, projection, remainder(projection.yaw_rad - yaw, tau), started,
            lookahead_m=lookahead, target_index=target_index,
        )


class StanleyController(LateralController):
    name = "stanley"

    def __init__(self, config: StanleyConfig | None = None, vehicle_params: VehicleParameters | None = None) -> None:
        super().__init__(vehicle_params)
        self.config = config if config is not None else StanleyConfig()

    def compute(
        self, ego_state: SimVehicleState | ObservedEgoState, reference: ReferenceTrajectory, dt_sec: float,
    ) -> LateralControlOutput:
        started = perf_counter_ns()
        _validate_step(ego_state, dt_sec)
        points = extract_reference_waypoints(reference)
        cfg, params = self.config, self.vehicle_params
        yaw = remainder(ego_state.yaw_rad, tau)
        half_base = 0.5 * params.wheelbase_m
        projection = _project_reference(
            ego_state.x_m + half_base * cos(yaw), ego_state.y_m + half_base * sin(yaw), points,
        )
        heading_error = remainder(projection.yaw_rad - yaw, tau)
        curvature = projection.curvature_rad_per_m
        ff_steer = _clamp(_steering_from_center_curvature(curvature, params.wheelbase_m),
                          -params.max_steer_rad, params.max_steer_rad)
        beta = atan2(0.5 * tan(ff_steer), 1.0)
        q = sin(beta)
        speed = ego_state.speed_mps
        denominator = speed + cfg.k_soft_mps

        # A center on a circular path has a nominal front axle offset and tangent lead on that same path.
        nominal_cte = half_base * (3.0 * q / (hypot(1.0, sqrt(3.0) * q) + 1.0))
        tangent_lead = atan2(q * cos(beta), 1.0 + q * q)
        feedforward = ff_steer - cfg.k_heading * (beta + tangent_lead) - atan2(cfg.k_cte * nominal_cte, denominator)
        steer = (cfg.k_heading * heading_error + atan2(cfg.k_cte * projection.cross_track_error_m, denominator)
                 + feedforward - cfg.k_yaw_damp * (ego_state.yaw_rate_rad_s - speed * curvature))
        return _output(steer, params.max_steer_rad, projection, heading_error, started, smooth=True)


class SimpleReferenceLateralController(LateralController):
    name = "simple_reference"

    def __init__(
        self, config: SimpleReferenceLateralConfig | None = None, vehicle_params: VehicleParameters | None = None,
    ) -> None:
        super().__init__(vehicle_params)
        self.config = config if config is not None else SimpleReferenceLateralConfig()

    def compute(
        self, ego_state: SimVehicleState | ObservedEgoState, reference: ReferenceTrajectory, dt_sec: float,
    ) -> LateralControlOutput:
        started = perf_counter_ns()
        _validate_step(ego_state, dt_sec)
        projection = _project_reference(ego_state.x_m, ego_state.y_m, extract_reference_waypoints(reference))
        heading_error = remainder(projection.yaw_rad - remainder(ego_state.yaw_rad, tau), tau)
        steer = self.config.k_y * projection.cross_track_error_m + self.config.k_yaw * heading_error
        return _output(steer, self.vehicle_params.max_steer_rad, projection, heading_error, started)
