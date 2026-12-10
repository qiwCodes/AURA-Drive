"""Versioned planning contracts (v4.0.0) for strictly simulation-only AURA Drive planning.

Preserves Phase 02 PerceptionFrame (v2.0.0) and Phase 03 BEVSceneFrame (v3.0.0) untouched.
Enforces SI units, finite-value invariants, explicit unknown/missing separation (never silently
substituting 0.0 for missing physical quantities), and hard API-level simulation containment
prohibiting actionable trajectory outputs on real-world recorded footage.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field, replace
from enum import Enum
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

import numpy as np

from .perception import ComponentFreshness, DegradedModeStatus, _JsonContract
from .spatial import VEHICLE_COORDINATE_FRAME, SpatialMode

PLANNING_SCHEMA_VERSION = "4.0.0"
PLANNING_PROVENANCE_STAMP = "SIMULATION_ONLY_EXPERIMENTAL_PLANNING"
REAL_REPLAY_PROVENANCE_STAMP = "OFFLINE_REAL_REPLAY_PASSIVE_DIAGNOSTIC_ONLY"
_SYNTHETIC_BEV_TOKEN = object()


def _require_finite(name: str, value: object, *, min_val: float | None = None, max_val: float | None = None, positive: bool = False) -> float:
    t = type(value)
    if t is float:
        f = value
    elif t is int:
        f = float(value)
    elif isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    else:
        f = float(value)
    if not isfinite(f):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    if positive and f <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {f}")
    if min_val is not None and f < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {f}")
    if max_val is not None and f > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {f}")
    return f


def _require_nonempty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_nonneg_int(name: str, value: object) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


class OperatingMode(str, Enum):
    SIM_ORACLE = "sim_oracle"
    SIM_PERCEPTION = "sim_perception"
    OFFLINE_REAL_REPLAY = "offline_real_replay"


class BehaviorState(str, Enum):
    INITIALIZING = "initializing"
    FOLLOW_REFERENCE = "follow_reference"
    FOLLOW_SIMULATED_LEAD = "follow_simulated_lead"
    SLOWDOWN_CANDIDATE = "slowdown_candidate"
    STOP_CANDIDATE = "stop_candidate"
    HOLD = "hold"
    NO_VALID_PLAN = "no_valid_plan"
    NO_METRIC_PLANNING = "no_metric_planning"
    DEGRADED = "degraded"
    RECOVERY = "recovery"


class SpatialEvidenceState(str, Enum):
    OCCUPIED = "occupied"
    KNOWN_FREE_SIMULATION = "known_free_simulation"
    OBSERVED_SEMANTIC_ROAD = "observed_semantic_road"
    UNKNOWN = "unknown"
    OCCLUDED = "occluded"
    OUTSIDE_VALID_RANGE = "outside_valid_range"


STATE_TO_CODE: dict[SpatialEvidenceState, int] = {
    SpatialEvidenceState.UNKNOWN: 0,
    SpatialEvidenceState.KNOWN_FREE_SIMULATION: 1,
    SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD: 2,
    SpatialEvidenceState.OCCLUDED: 3,
    SpatialEvidenceState.OUTSIDE_VALID_RANGE: 4,
    SpatialEvidenceState.OCCUPIED: 5,
}


class VelocityProvenance(str, Enum):
    SIMULATOR_GROUND_TRUTH = "simulator_ground_truth"
    ESTIMATED_METRIC_TRACK = "estimated_metric_track"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class VehicleDimensions(_JsonContract):
    length_m: float = 4.50
    width_m: float = 1.85
    wheelbase_m: float = 2.70
    front_overhang_m: float = 0.90
    rear_overhang_m: float = 0.90
    max_steer_rad: float = 0.55
    max_curvature_rad_per_m: float = 0.22

    def __post_init__(self) -> None:
        object.__setattr__(self, "length_m", _require_finite("length_m", self.length_m, positive=True))
        object.__setattr__(self, "width_m", _require_finite("width_m", self.width_m, positive=True))
        object.__setattr__(self, "wheelbase_m", _require_finite("wheelbase_m", self.wheelbase_m, positive=True))
        object.__setattr__(self, "front_overhang_m", _require_finite("front_overhang_m", self.front_overhang_m, min_val=0.0))
        object.__setattr__(self, "rear_overhang_m", _require_finite("rear_overhang_m", self.rear_overhang_m, min_val=0.0))
        object.__setattr__(self, "max_steer_rad", _require_finite("max_steer_rad", self.max_steer_rad, positive=True, max_val=1.4))
        object.__setattr__(self, "max_curvature_rad_per_m", _require_finite("max_curvature_rad_per_m", self.max_curvature_rad_per_m, positive=True))
        if self.wheelbase_m > self.length_m + 1e-6:
            raise ValueError("wheelbase_m cannot exceed length_m")


@dataclass(frozen=True)
class SimEgoState(_JsonContract):
    """Explicit SI simulated vehicle state — missing fields must NOT default to zero."""

    x_m: float
    y_m: float
    yaw_rad: float
    speed_mps: float
    accel_mps2: float
    yaw_rate_rad_s: float
    timestamp_sec: float
    coordinate_frame: str = VEHICLE_COORDINATE_FRAME

    def __post_init__(self) -> None:
        object.__setattr__(self, "x_m", _require_finite("x_m", self.x_m))
        object.__setattr__(self, "y_m", _require_finite("y_m", self.y_m))
        object.__setattr__(self, "yaw_rad", _require_finite("yaw_rad", self.yaw_rad))
        object.__setattr__(self, "speed_mps", _require_finite("speed_mps", self.speed_mps, min_val=-2.0, max_val=60.0))
        object.__setattr__(self, "accel_mps2", _require_finite("accel_mps2", self.accel_mps2, min_val=-15.0, max_val=15.0))
        object.__setattr__(self, "yaw_rate_rad_s", _require_finite("yaw_rate_rad_s", self.yaw_rate_rad_s, min_val=-5.0, max_val=5.0))
        object.__setattr__(self, "timestamp_sec", _require_finite("timestamp_sec", self.timestamp_sec, min_val=0.0))
        _require_nonempty_str("coordinate_frame", self.coordinate_frame)


@dataclass(frozen=True)
class RouteIntent(_JsonContract):
    route_id: str
    reference_path_xy: tuple[tuple[float, float], ...]
    target_speed_mps: float
    corridor_half_width_m: float
    supported_maneuver: str = "lane_follow"
    stop_line_s_m: float | None = None
    synthetic_traffic_control: str | None = None  # "green", "yellow", "red", or None (synthetic only!)

    def __post_init__(self) -> None:
        _require_nonempty_str("route_id", self.route_id)
        _require_nonempty_str("supported_maneuver", self.supported_maneuver)
        pts = tuple((_require_finite("path_x", p[0]), _require_finite("path_y", p[1])) for p in self.reference_path_xy)
        if len(pts) < 2:
            raise ValueError("reference_path_xy must contain at least 2 finite (x, y) waypoints")
        object.__setattr__(self, "reference_path_xy", pts)
        object.__setattr__(self, "target_speed_mps", _require_finite("target_speed_mps", self.target_speed_mps, min_val=0.0, max_val=45.0))
        object.__setattr__(self, "corridor_half_width_m", _require_finite("corridor_half_width_m", self.corridor_half_width_m, positive=True))
        if self.stop_line_s_m is not None:
            object.__setattr__(self, "stop_line_s_m", _require_finite("stop_line_s_m", self.stop_line_s_m, min_val=0.0))
        if self.synthetic_traffic_control is not None and self.synthetic_traffic_control not in {"green", "yellow", "red"}:
            raise ValueError(f"Unsupported synthetic_traffic_control state: {self.synthetic_traffic_control!r}")


@dataclass(frozen=True)
class SimObstacleObservation(_JsonContract):
    """Single obstacle observation with explicit uncertainty and velocity provenance."""

    object_id: str
    canonical_class: str
    x_m: float | None
    y_m: float | None
    length_m: float
    width_m: float
    yaw_rad: float
    vx_mps: float | None = None
    vy_mps: float | None = None
    velocity_provenance: VelocityProvenance = VelocityProvenance.UNKNOWN
    observation_status: str = "observed"  # "observed" or "predicted"
    sigma_x_m: float = 0.0
    sigma_y_m: float = 0.0
    bound_x_m: float = 0.0
    bound_y_m: float = 0.0
    age_sec: float = 0.0
    is_stale: bool = False
    is_metric: bool = True
    is_unresolved_image_plane: bool = False
    is_calibrated_probability_interval: bool = False
    polygon_xy: tuple[tuple[float, float], ...] | None = None
    uncertainty_reasons: tuple[str, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str("object_id", self.object_id)
        _require_nonempty_str("canonical_class", self.canonical_class)
        object.__setattr__(self, "uncertainty_reasons", tuple(self.uncertainty_reasons))
        prov = VelocityProvenance(self.velocity_provenance)
        object.__setattr__(self, "velocity_provenance", prov)
        if self.observation_status not in {"observed", "predicted"}:
            raise ValueError(f"observation_status must be 'observed' or 'predicted', got {self.observation_status!r}")
        object.__setattr__(self, "length_m", _require_finite("length_m", self.length_m, positive=True))
        object.__setattr__(self, "width_m", _require_finite("width_m", self.width_m, positive=True))
        object.__setattr__(self, "yaw_rad", _require_finite("yaw_rad", self.yaw_rad))
        object.__setattr__(self, "sigma_x_m", _require_finite("sigma_x_m", self.sigma_x_m, min_val=0.0))
        object.__setattr__(self, "sigma_y_m", _require_finite("sigma_y_m", self.sigma_y_m, min_val=0.0))
        object.__setattr__(self, "bound_x_m", _require_finite("bound_x_m", self.bound_x_m, min_val=0.0))
        object.__setattr__(self, "bound_y_m", _require_finite("bound_y_m", self.bound_y_m, min_val=0.0))
        object.__setattr__(self, "age_sec", _require_finite("age_sec", self.age_sec, min_val=0.0))

        if self.is_unresolved_image_plane:
            if self.x_m is not None or self.y_m is not None:
                raise ValueError("Unresolved image-plane objects cannot carry metric XY coordinates")
        elif self.is_metric:
            if self.x_m is None or self.y_m is None:
                raise ValueError("Metric obstacle observations require finite x_m and y_m")
            object.__setattr__(self, "x_m", _require_finite("x_m", self.x_m))
            object.__setattr__(self, "y_m", _require_finite("y_m", self.y_m))
        else:
            if self.x_m is not None or self.y_m is not None:
                raise ValueError("Non-metric obstacle observations must not populate metric x_m/y_m")

        # Velocity provenance consistency: UNKNOWN must keep vx/vy as None; known must provide finite values
        if prov == VelocityProvenance.UNKNOWN:
            if self.vx_mps is not None or self.vy_mps is not None:
                raise ValueError("VelocityProvenance.UNKNOWN requires vx_mps=None and vy_mps=None")
        else:
            if self.vx_mps is None or self.vy_mps is None:
                raise ValueError(f"Velocity provenance {prov.value} requires finite vx_mps and vy_mps")
            object.__setattr__(self, "vx_mps", _require_finite("vx_mps", self.vx_mps))
            object.__setattr__(self, "vy_mps", _require_finite("vy_mps", self.vy_mps))

        if self.polygon_xy is not None:
            poly = tuple((_require_finite("poly_x", p[0]), _require_finite("poly_y", p[1])) for p in self.polygon_xy)
            if len(poly) < 3:
                raise ValueError("polygon_xy requires at least 3 vertices")
            object.__setattr__(self, "polygon_xy", poly)


@dataclass
class OccupancyEvidence(_JsonContract):
    """Explicit spatial evidence separating known-free, semantic road, unknown, occluded, outside-range."""

    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float
    resolution_m: float
    state_grid: np.ndarray | None = None  # read-only uint8 encoded grid
    known_free_polygons_xy: list[list[list[float]]] = field(default_factory=list)
    observed_semantic_road_polygons_xy: list[list[list[float]]] = field(default_factory=list)
    unknown_regions_xy: list[list[list[float]]] = field(default_factory=list)
    occluded_regions_xy: list[list[list[float]]] = field(default_factory=list)
    outside_valid_range_x_m: float | None = None
    unresolved_image_plane_count: int = 0
    semantic_road_is_not_verified_free_space: bool = True
    state_counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.x_min_m = _require_finite("x_min_m", self.x_min_m)
        self.x_max_m = _require_finite("x_max_m", self.x_max_m)
        self.y_min_m = _require_finite("y_min_m", self.y_min_m)
        self.y_max_m = _require_finite("y_max_m", self.y_max_m)
        self.resolution_m = _require_finite("resolution_m", self.resolution_m, positive=True)
        if self.x_max_m <= self.x_min_m or self.y_max_m <= self.y_min_m:
            raise ValueError("Occupancy grid bounds must satisfy x_max_m > x_min_m and y_max_m > y_min_m")
        if self.outside_valid_range_x_m is not None:
            self.outside_valid_range_x_m = _require_finite("outside_valid_range_x_m", self.outside_valid_range_x_m, min_val=0.0)
        self.unresolved_image_plane_count = _require_nonneg_int("unresolved_image_plane_count", self.unresolved_image_plane_count)
        if not self.semantic_road_is_not_verified_free_space:
            raise ValueError("Phase 03 semantic road masks cannot be declared verified free space")
        self.validate_state_grid()
        if self.state_grid is not None:
            # Take an immutable snapshot so caller-owned arrays cannot alter established evidence.
            self.state_grid = np.frombuffer(self.state_grid.tobytes(), dtype=np.uint8).reshape(self.state_grid.shape)
        self._builder_static_occupancy: tuple[np.ndarray, np.ndarray] | None = None

    def validate_state_grid(self) -> None:
        grid = self.state_grid
        if grid is None:
            return
        expected = (
            round((self.x_max_m - self.x_min_m) / self.resolution_m),
            round((self.y_max_m - self.y_min_m) / self.resolution_m),
        )
        if not isinstance(grid, np.ndarray) or grid.ndim != 2 or grid.dtype != np.uint8:
            raise ValueError("state_grid must be a 2D NumPy array with dtype uint8")
        if grid.shape != expected or min(expected) < 1:
            raise ValueError(f"state_grid shape {grid.shape} does not match grid geometry {expected}")
        if np.any(grid > 5):
            raise ValueError("state_grid contains invalid occupancy codes (expected 0 through 5)")


@dataclass(frozen=True, slots=True, kw_only=True)
class SimulatedBEVSceneInput:
    """Ego-local geometry sealed by the synthetic simulator for one tick."""

    simulation_run_id: str
    scenario_id: str
    source_stream_id: str
    frame_id: int
    timestamp_sec: float
    obstacles_ego_local: tuple[SimObstacleObservation, ...]
    road_polygon_xy: tuple[tuple[float, float], ...]
    reliable_range_x_m: float
    _token: InitVar[object | None] = None
    _seal: object = field(init=False, repr=False, compare=False)

    def __post_init__(self, _token: object | None) -> None:
        if _token is not _SYNTHETIC_BEV_TOKEN:
            raise ValueError("Use SyntheticBEVSimulatorSession.emit_synthetic_scene to produce synthetic BEV input")
        _require_nonempty_str("simulation_run_id", self.simulation_run_id)
        _require_nonempty_str("scenario_id", self.scenario_id)
        _require_nonempty_str("source_stream_id", self.source_stream_id)
        object.__setattr__(self, "frame_id", _require_nonneg_int("frame_id", self.frame_id))
        object.__setattr__(self, "timestamp_sec", _require_finite("timestamp_sec", self.timestamp_sec, min_val=0.0))
        object.__setattr__(self, "reliable_range_x_m", _require_finite("reliable_range_x_m", self.reliable_range_x_m, positive=True))
        polygon = tuple((_require_finite("road_x", x), _require_finite("road_y", y)) for x, y in self.road_polygon_xy)
        if polygon and len(polygon) < 3:
            raise ValueError("Synthetic road geometry requires at least three vertices")
        object.__setattr__(self, "road_polygon_xy", polygon)
        object.__setattr__(self, "_seal", _token)

    def _is_sealed(self) -> bool:
        return getattr(self, "_seal", None) is _SYNTHETIC_BEV_TOKEN


@dataclass(kw_only=True)
class PlanningSceneContext(_JsonContract):
    """Versioned v4.0.0 input contract consumed by the AURA Drive Planning Engine."""

    schema_version: str = PLANNING_SCHEMA_VERSION
    simulation_run_id: str
    scenario_id: str
    frame_id: int
    simulation_timestamp_sec: float
    operating_mode: OperatingMode
    spatial_mode: SpatialMode
    calibration_status: str
    coordinate_frame: str = VEHICLE_COORDINATE_FRAME
    source_bev_schema_version: str | None = None
    source_bev_stream_id: str | None = None
    source_bev_frame_id: int | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    ego_state: SimEgoState | None = None
    vehicle_dimensions: VehicleDimensions = field(default_factory=VehicleDimensions)
    route_intent: RouteIntent | None = None
    map_constraints: dict[str, Any] = field(default_factory=dict)
    obstacles: list[SimObstacleObservation] = field(default_factory=list)
    unresolved_image_plane_objects: list[dict[str, Any]] = field(default_factory=list)
    occupancy_evidence: OccupancyEvidence | None = None
    component_freshness: dict[str, ComponentFreshness] = field(default_factory=dict)
    degraded_mode_status: DegradedModeStatus = DegradedModeStatus.NOMINAL
    lane_topology_status: str = "structured"
    uncertainty_assumptions: dict[str, Any] = field(
        default_factory=lambda: {"is_calibrated_probability_interval": False, "model": "analytical_sensitivity_envelope"}
    )
    motion_evidence: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.schema_version != PLANNING_SCHEMA_VERSION:
            raise ValueError(f"Unsupported planning schema version {self.schema_version!r}, expected {PLANNING_SCHEMA_VERSION!r}")
        _require_nonempty_str("simulation_run_id", self.simulation_run_id)
        _require_nonempty_str("scenario_id", self.scenario_id)
        self.frame_id = _require_nonneg_int("frame_id", self.frame_id)
        self.simulation_timestamp_sec = _require_finite("simulation_timestamp_sec", self.simulation_timestamp_sec, min_val=0.0)
        self.operating_mode = OperatingMode(self.operating_mode)
        self.spatial_mode = SpatialMode(self.spatial_mode)
        self.degraded_mode_status = DegradedModeStatus(self.degraded_mode_status)
        if self.calibration_status not in {"verified", "estimated", "missing", "invalid"}:
            raise ValueError(f"Unknown calibration_status: {self.calibration_status!r}")
        _require_nonempty_str("coordinate_frame", self.coordinate_frame)

        # Hard containment: real-world footage cannot masquerade as SIM_ORACLE or SIM_PERCEPTION
        is_real = bool(self.provenance.get("is_real_world_footage", False))
        if is_real and self.operating_mode != OperatingMode.OFFLINE_REAL_REPLAY:
            raise ValueError("Real-world recorded footage MUST use OperatingMode.OFFLINE_REAL_REPLAY")
        if self.operating_mode == OperatingMode.SIM_PERCEPTION and bool(self.provenance.get("contains_ground_truth", False)):
            raise ValueError("SIM_PERCEPTION context MUST NOT carry simulator ground truth")


@dataclass(frozen=True, slots=True)
class TrajectoryPoint(_JsonContract):
    t_sec: float
    s_m: float
    d_m: float
    x_m: float
    y_m: float
    yaw_rad: float
    curvature_rad_per_m: float
    speed_mps: float
    accel_mps2: float
    jerk_mps3: float

    def __post_init__(self) -> None:
        if (
            type(self.t_sec) is float
            and type(self.s_m) is float
            and type(self.d_m) is float
            and type(self.x_m) is float
            and type(self.y_m) is float
            and type(self.yaw_rad) is float
            and type(self.curvature_rad_per_m) is float
            and type(self.speed_mps) is float
            and type(self.accel_mps2) is float
            and type(self.jerk_mps3) is float
        ):
            if not (
                isfinite(self.t_sec)
                and isfinite(self.s_m)
                and isfinite(self.d_m)
                and isfinite(self.x_m)
                and isfinite(self.y_m)
                and isfinite(self.yaw_rad)
                and isfinite(self.curvature_rad_per_m)
                and isfinite(self.speed_mps)
                and isfinite(self.accel_mps2)
                and isfinite(self.jerk_mps3)
            ):
                raise ValueError("TrajectoryPoint fields must all be finite")
        else:
            for fname in ("t_sec", "s_m", "d_m", "x_m", "y_m", "yaw_rad", "curvature_rad_per_m", "speed_mps", "accel_mps2", "jerk_mps3"):
                _require_finite(fname, getattr(self, fname))
        if self.t_sec < 0.0:
            raise ValueError("TrajectoryPoint t_sec must be non-negative")
        if self.speed_mps < -1e-6:
            raise ValueError("TrajectoryPoint speed_mps must be non-negative")


@dataclass(frozen=True)
class CandidateCostBreakdown(_JsonContract):
    reference_deviation: float
    progress: float
    smoothness: float
    clearance: float
    accel_jerk: float
    behavior_consistency: float
    unknown_space_proximity: float
    total_cost: float

    def __post_init__(self) -> None:
        for fname in (
            "reference_deviation",
            "progress",
            "smoothness",
            "clearance",
            "accel_jerk",
            "behavior_consistency",
            "unknown_space_proximity",
            "total_cost",
        ):
            _require_finite(fname, getattr(self, fname), min_val=0.0)


@dataclass(frozen=True)
class CollisionCheckResult(_JsonContract):
    collision_free: bool
    min_clearance_m: float
    first_collision_t_sec: float | None
    colliding_object_ids: tuple[str, ...]
    swept_samples_checked: int
    unknown_space_violation: bool = False
    outside_valid_range_violation: bool = False
    ttc_sec: float | None = None
    ttc_status: str = "unavailable_missing_metric_motion"

    def __post_init__(self) -> None:
        object.__setattr__(self, "colliding_object_ids", tuple(self.colliding_object_ids))
        _require_finite("min_clearance_m", self.min_clearance_m)
        if self.first_collision_t_sec is not None:
            _require_finite("first_collision_t_sec", self.first_collision_t_sec, min_val=0.0)
        _require_nonneg_int("swept_samples_checked", self.swept_samples_checked)
        if self.ttc_sec is not None:
            _require_finite("ttc_sec", self.ttc_sec, min_val=0.0)


@dataclass(frozen=True)
class TrajectoryCandidate(_JsonContract):
    candidate_id: str
    family: str
    target_lateral_offset_m: float
    target_speed_mps: float
    points: tuple[TrajectoryPoint, ...]
    speed_profile_mps: tuple[float, ...]
    geometric_valid: bool
    dynamic_feasible: bool
    constraint_violations: tuple[str, ...]
    collision_eval: CollisionCheckResult
    unknown_space_interaction: Mapping[str, Any]
    cost_breakdown: CandidateCostBreakdown | None
    rejection_reasons: tuple[str, ...]
    is_feasible: bool
    is_fallback: bool = False
    assumptions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str("candidate_id", self.candidate_id)
        _require_finite("target_lateral_offset_m", self.target_lateral_offset_m)
        _require_finite("target_speed_mps", self.target_speed_mps, min_val=0.0)
        for name in ("points", "speed_profile_mps", "constraint_violations", "rejection_reasons"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if len(self.points) != len(self.speed_profile_mps):
            raise ValueError("points and speed_profile_mps must have equal length")
        if self.is_feasible and (self.rejection_reasons or self.constraint_violations or not self.collision_eval.collision_free):
            raise ValueError("A feasible candidate cannot carry rejection_reasons, violations, or collisions")


@dataclass(frozen=True)
class CandidateSummary(_JsonContract):
    candidate_id: str
    family: str
    target_lateral_offset_m: float
    target_speed_mps: float
    is_feasible: bool
    is_fallback: bool
    min_clearance_m: float
    total_cost: float | None
    rejection_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "rejection_reasons", tuple(self.rejection_reasons))


def _freeze_metadata(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_metadata(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_metadata(item) for item in value)
    if isinstance(value, np.ndarray):
        # Array metadata serializes as shape and dtype in the public JSON contract.
        return MappingProxyType({"shape": value.shape, "dtype": str(value.dtype)})
    return value


@dataclass(frozen=True, kw_only=True)
class PlanningResult(_JsonContract):
    """Versioned v4.0.0 Planning Engine output with mandatory simulation containment."""

    schema_version: str = PLANNING_SCHEMA_VERSION
    simulation_run_id: str
    scenario_id: str
    source_frame_id: int
    source_timestamp_sec: float
    operating_mode: OperatingMode
    planner_state: BehaviorState
    selected_candidate: TrajectoryCandidate | None
    candidate_summaries: Sequence[CandidateSummary] = ()
    rejected_candidates_count: int = 0
    feasible_candidates_count: int = 0
    fallback_active: bool = False
    fallback_reason: str | None = None
    missing_required_info: Sequence[str] = ()
    eligibility_reasons: Sequence[str] = ()
    behavior_transition_reason: str = ""
    planning_latency_ms: float = 0.0
    stage_timings_ms: Mapping[str, float] = field(default_factory=dict)
    config_version: str = "phase04-frozen-v1.0"
    research_provenance: str = PLANNING_PROVENANCE_STAMP
    warnings: Sequence[str] = ()

    def __post_init__(self) -> None:
        if self.schema_version != PLANNING_SCHEMA_VERSION:
            raise ValueError(f"Unsupported planning schema version {self.schema_version!r}")
        _require_nonempty_str("simulation_run_id", self.simulation_run_id)
        _require_nonempty_str("scenario_id", self.scenario_id)
        object.__setattr__(self, "source_frame_id", _require_nonneg_int("source_frame_id", self.source_frame_id))
        object.__setattr__(self, "source_timestamp_sec", _require_finite("source_timestamp_sec", self.source_timestamp_sec, min_val=0.0))
        object.__setattr__(self, "operating_mode", OperatingMode(self.operating_mode))
        object.__setattr__(self, "planner_state", BehaviorState(self.planner_state))
        object.__setattr__(self, "planning_latency_ms", _require_finite("planning_latency_ms", self.planning_latency_ms, min_val=0.0))
        for name in ("rejected_candidates_count", "feasible_candidates_count"):
            object.__setattr__(self, name, _require_nonneg_int(name, getattr(self, name)))
        for name in ("candidate_summaries", "missing_required_info", "eligibility_reasons", "warnings"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "stage_timings_ms", MappingProxyType(dict(self.stage_timings_ms)))
        self._check_selection()
        if self.selected_candidate is not None:
            candidate = self.selected_candidate
            object.__setattr__(self, "selected_candidate", replace(
                candidate,
                assumptions=_freeze_metadata(candidate.assumptions),
                unknown_space_interaction=_freeze_metadata(candidate.unknown_space_interaction),
            ))

    def _check_selection(self) -> None:
        # HARD CONTAINMENT INVARIANT: Real-world replay can NEVER emit an actionable trajectory
        if self.operating_mode == OperatingMode.OFFLINE_REAL_REPLAY:
            if self.selected_candidate is not None:
                raise ValueError("OFFLINE_REAL_REPLAY MUST NOT emit a selected_candidate trajectory")
            if self.planner_state != BehaviorState.NO_METRIC_PLANNING:
                raise ValueError("OFFLINE_REAL_REPLAY MUST remain in BehaviorState.NO_METRIC_PLANNING")

        # Hard invariant: NO_VALID_PLAN and NO_METRIC_PLANNING must never return a normal trajectory
        if self.planner_state in {BehaviorState.NO_VALID_PLAN, BehaviorState.NO_METRIC_PLANNING}:
            if self.selected_candidate is not None:
                raise ValueError(f"PlannerState {self.planner_state.value} must have selected_candidate=None")

        # Hard invariant: selected_candidate MUST be feasible
        if self.selected_candidate is not None and not self.selected_candidate.is_feasible:
            raise ValueError("PlanningResult cannot select an infeasible TrajectoryCandidate")

    def to_dict(self) -> dict[str, Any]:
        self._check_selection()
        return super().to_dict()

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False)


@dataclass(frozen=True)
class RealReplayEligibilityReport(_JsonContract):
    """Read-only diagnostic report for real-world recorded footage (zero trajectories emitted)."""

    schema_version: str = PLANNING_SCHEMA_VERSION
    stream_id: str = ""
    frame_id: int = 0
    source_timestamp_sec: float = 0.0
    camera_profile_id: str = ""
    spatial_mode: str = ""
    calibration_status: str = ""
    degraded_mode_status: str = ""
    lane_topology_status: str = ""
    spatial_object_count: int = 0
    image_plane_only_object_count: int = 0
    non_metric_lane_count: int = 0
    metric_lane_count: int = 0
    stale_components: tuple[str, ...] = ()
    failed_or_missing_components: tuple[str, ...] = ()
    is_calibrated_probability_interval: bool = False
    planning_eligible_for_simulation_if_synthetic: bool = False
    planning_blocked_real_footage: bool = True
    eligibility_failure_reasons: tuple[str, ...] = ()
    emitted_trajectory: None = None
    provenance: str = REAL_REPLAY_PROVENANCE_STAMP


__all__ = [
    "PLANNING_SCHEMA_VERSION",
    "PLANNING_PROVENANCE_STAMP",
    "REAL_REPLAY_PROVENANCE_STAMP",
    "OperatingMode",
    "SimulatedBEVSceneInput",
    "BehaviorState",
    "SpatialEvidenceState",
    "VelocityProvenance",
    "VehicleDimensions",
    "SimEgoState",
    "RouteIntent",
    "SimObstacleObservation",
    "OccupancyEvidence",
    "PlanningSceneContext",
    "TrajectoryPoint",
    "CandidateCostBreakdown",
    "CollisionCheckResult",
    "TrajectoryCandidate",
    "CandidateSummary",
    "PlanningResult",
    "RealReplayEligibilityReport",
]
