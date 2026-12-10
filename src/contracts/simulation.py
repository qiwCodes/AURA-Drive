"""Phase 05 contracts for synthetic software simulation, in SI units."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from math import atan, cos, pi, tan
from typing import Any

from .perception import _JsonContract
from .planning import (
    SimEgoState,
    VehicleDimensions,
    _require_finite as _require_planning_finite,
    _require_nonempty_str,
    _require_nonneg_int,
)
from .spatial import VEHICLE_COORDINATE_FRAME

SIMULATION_SCHEMA_VERSION = "5.0.0"
SIMULATION_ONLY_STAMP = "SIMULATION_ONLY_EXPERIMENTAL_RESEARCH"


class ExecutionPolicy(str, Enum):
    DETERMINISTIC_SIM_TIME = "deterministic_sim_time"
    WALL_CLOCK_PACED = "wall_clock_paced"


class SimulationMode(str, Enum):
    SIM_ORACLE = "sim_oracle"
    SIM_PERCEPTION_SYNTHETIC = "sim_perception_synthetic"
    SIM_NEURAL_CAMERA = "sim_neural_camera"


class SimulationOutcomeCategory(str, Enum):
    RUNNING = "running"
    COMPLETED_COLLISION_FREE = "completed_collision_free"
    PHYSICAL_STANDSTILL = "physical_standstill"
    SIMULATOR_PAUSED = "simulator_paused"
    NO_VALID_PLAN_TERMINATION = "no_valid_plan_termination"
    DEADLINE_TERMINATION = "deadline_termination"
    COLLISION = "collision"
    ROUTE_COMPLETION_FAILURE = "route_completion_failure"


def _finite(name: str, value: object, **bounds: Any) -> float:
    try:
        return _require_planning_finite(name, value, **bounds)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite real number") from exc


def _finite_fields(record: object, *names: str, optional: bool = False, **bounds: Any) -> None:
    for name in names:
        value = getattr(record, name)
        if value is not None or not optional:
            object.__setattr__(record, name, _finite(name, value, **bounds))


def _require_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")


class _SimulationContract(_JsonContract):
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False)


@dataclass(frozen=True)
class VehicleParameters(_SimulationContract):
    length_m: float = 4.50
    width_m: float = 1.85
    wheelbase_m: float = 2.70
    front_overhang_m: float = 0.90
    rear_overhang_m: float = 0.90
    max_steer_rad: float = 0.55
    max_steer_rate_rad_s: float = 0.80
    max_accel_mps2: float = 3.0
    max_decel_mps2: float = 6.0
    max_speed_mps: float = 25.0
    steering_tau_sec: float = 0.08
    accel_tau_sec: float = 0.10
    steering_delay_sec: float = 0.0
    accel_delay_sec: float = 0.0
    is_synthetic_simulator_parameter: bool = True

    def __post_init__(self) -> None:
        if self.is_synthetic_simulator_parameter is not True:
            raise ValueError("is_synthetic_simulator_parameter must be True")
        _finite_fields(
            self, "length_m", "width_m", "wheelbase_m", "front_overhang_m", "rear_overhang_m",
            "max_steer_rad", "max_steer_rate_rad_s", "max_accel_mps2", "max_decel_mps2",
            "max_speed_mps", positive=True,
        )
        _finite_fields(self, "steering_tau_sec", "accel_tau_sec", "steering_delay_sec", "accel_delay_sec", min_val=0.0)
        if self.wheelbase_m > self.length_m:
            raise ValueError("wheelbase_m cannot exceed length_m")
        if self.max_steer_rad >= pi / 2:
            raise ValueError("max_steer_rad must be less than pi/2 for the bicycle geometry")

    def to_vehicle_dimensions(self) -> VehicleDimensions:
        """Convert to the planning contract, which applies its own supported ranges."""
        steer_tangent = tan(self.max_steer_rad)
        return VehicleDimensions(
            length_m=self.length_m,
            width_m=self.width_m,
            wheelbase_m=self.wheelbase_m,
            front_overhang_m=self.front_overhang_m,
            rear_overhang_m=self.rear_overhang_m,
            max_steer_rad=self.max_steer_rad,
            max_curvature_rad_per_m=steer_tangent * cos(atan(0.5 * steer_tangent)) / self.wheelbase_m,
        )


@dataclass(frozen=True)
class SimVehicleState(_SimulationContract):
    """Geometric-center pose and realized motion in the simulator's world frame."""

    x_m: float
    y_m: float
    yaw_rad: float
    speed_mps: float
    accel_mps2: float
    steering_angle_rad: float
    steering_rate_rad_s: float
    yaw_rate_rad_s: float
    timestamp_sec: float
    coordinate_frame: str = VEHICLE_COORDINATE_FRAME

    def __post_init__(self) -> None:
        _finite_fields(self, "x_m", "y_m", "yaw_rad", "accel_mps2", "steering_angle_rad", "steering_rate_rad_s", "yaw_rate_rad_s")
        _finite_fields(self, "speed_mps", "timestamp_sec", min_val=0.0)
        if self.coordinate_frame != VEHICLE_COORDINATE_FRAME:
            raise ValueError(f"coordinate_frame must be {VEHICLE_COORDINATE_FRAME!r}")

    def to_sim_ego_state(self) -> SimEgoState:
        return SimEgoState(self.x_m, self.y_m, self.yaw_rad, self.speed_mps, self.accel_mps2,
                           self.yaw_rate_rad_s, self.timestamp_sec, self.coordinate_frame)


@dataclass(frozen=True)
class ObservedEgoState(_SimulationContract):
    x_m: float
    y_m: float
    yaw_rad: float
    speed_mps: float
    accel_mps2: float
    yaw_rate_rad_s: float
    timestamp_sec: float
    source_timestamp_sec: float
    is_ground_truth: bool
    position_noise_std_m: float = 0.0
    heading_noise_std_rad: float = 0.0
    speed_noise_std_mps: float = 0.0
    coordinate_frame: str = VEHICLE_COORDINATE_FRAME

    def __post_init__(self) -> None:
        _finite_fields(self, "x_m", "y_m", "yaw_rad", "accel_mps2", "yaw_rate_rad_s")
        _finite_fields(
            self, "speed_mps", "timestamp_sec", "source_timestamp_sec", "position_noise_std_m",
            "heading_noise_std_rad", "speed_noise_std_mps", min_val=0.0,
        )
        _require_bool("is_ground_truth", self.is_ground_truth)
        if self.source_timestamp_sec > self.timestamp_sec:
            raise ValueError("source_timestamp_sec cannot exceed timestamp_sec")
        if self.coordinate_frame != VEHICLE_COORDINATE_FRAME:
            raise ValueError(f"coordinate_frame must be {VEHICLE_COORDINATE_FRAME!r}")

    def to_sim_ego_state(self) -> SimEgoState:
        return SimEgoState(self.x_m, self.y_m, self.yaw_rad, self.speed_mps, self.accel_mps2,
                           self.yaw_rate_rad_s, self.timestamp_sec, self.coordinate_frame)


@dataclass(frozen=True)
class SimControlCommand(_SimulationContract):
    """Finite SI targets. The simulator applies the selected model's limits."""

    target_accel_mps2: float
    target_steering_rad: float
    timestamp_sec: float
    source_plan_timestamp_sec: float | None
    controller_name: str
    simulation_run_id: str
    scenario_id: str
    is_fallback_control: bool = False
    simulation_only: bool = True

    def __post_init__(self) -> None:
        if self.simulation_only is not True:
            raise ValueError("simulation_only must be True")
        _finite_fields(self, "target_accel_mps2", "target_steering_rad")
        _finite_fields(self, "timestamp_sec", min_val=0.0)
        _finite_fields(self, "source_plan_timestamp_sec", optional=True, min_val=0.0, max_val=self.timestamp_sec)
        _require_bool("is_fallback_control", self.is_fallback_control)
        for name in ("controller_name", "simulation_run_id", "scenario_id"):
            _require_nonempty_str(name, getattr(self, name))


@dataclass(frozen=True)
class SimActorSnapshot(_SimulationContract):
    actor_id: str
    canonical_class: str
    x_m: float
    y_m: float
    yaw_rad: float
    vx_mps: float
    vy_mps: float
    length_m: float
    width_m: float
    height_m: float
    timestamp_sec: float
    is_static: bool = False

    def __post_init__(self) -> None:
        _require_nonempty_str("actor_id", self.actor_id)
        _require_nonempty_str("canonical_class", self.canonical_class)
        _finite_fields(self, "x_m", "y_m", "yaw_rad", "vx_mps", "vy_mps")
        _finite_fields(self, "length_m", "width_m", "height_m", positive=True)
        _finite_fields(self, "timestamp_sec", min_val=0.0)
        _require_bool("is_static", self.is_static)


@dataclass(frozen=True)
class ComponentTimestampRecord(_SimulationContract):
    physics_t_sec: float
    sensor_t_sec: float | None = None
    perception_t_sec: float | None = None
    planner_t_sec: float | None = None
    controller_t_sec: float | None = None
    render_t_sec: float | None = None
    wall_clock_elapsed_sec: float = 0.0

    def __post_init__(self) -> None:
        _finite_fields(self, "physics_t_sec", "wall_clock_elapsed_sec", min_val=0.0)
        _finite_fields(
            self, "sensor_t_sec", "perception_t_sec", "planner_t_sec", "controller_t_sec", "render_t_sec",
            optional=True, min_val=0.0,
        )


@dataclass(frozen=True)
class WorldSnapshot(_SimulationContract):
    schema_version: str = field(default=SIMULATION_SCHEMA_VERSION, kw_only=True)
    simulation_run_id: str
    scenario_id: str
    step_index: int
    sim_time_sec: float
    wall_time_sec: float
    seed: int
    execution_policy: ExecutionPolicy
    simulation_mode: SimulationMode
    ego_true: SimVehicleState
    ego_observed: ObservedEgoState
    actors: tuple[SimActorSnapshot, ...]
    traffic_light_state: str | None
    stop_line_s_m: float | None
    timestamps: ComponentTimestampRecord
    paused: bool
    outcome: SimulationOutcomeCategory
    provenance: str = SIMULATION_ONLY_STAMP

    def __post_init__(self) -> None:
        if self.schema_version != SIMULATION_SCHEMA_VERSION or self.provenance != SIMULATION_ONLY_STAMP:
            raise ValueError("WorldSnapshot requires the Phase 05 schema and simulation-only provenance")
        _require_nonempty_str("simulation_run_id", self.simulation_run_id)
        _require_nonempty_str("scenario_id", self.scenario_id)
        object.__setattr__(self, "step_index", _require_nonneg_int("step_index", self.step_index))
        object.__setattr__(self, "seed", _require_nonneg_int("seed", self.seed))
        _finite_fields(self, "sim_time_sec", "wall_time_sec", min_val=0.0)
        _finite_fields(self, "stop_line_s_m", optional=True, min_val=0.0)
        if self.traffic_light_state is not None:
            _require_nonempty_str("traffic_light_state", self.traffic_light_state)
        _require_bool("paused", self.paused)
        object.__setattr__(self, "execution_policy", ExecutionPolicy(self.execution_policy))
        object.__setattr__(self, "simulation_mode", SimulationMode(self.simulation_mode))
        object.__setattr__(self, "outcome", SimulationOutcomeCategory(self.outcome))
        if not isinstance(self.ego_true, SimVehicleState) or not isinstance(self.ego_observed, ObservedEgoState):
            raise ValueError("ego_true and ego_observed require their respective phase 05 contracts")
        if not isinstance(self.timestamps, ComponentTimestampRecord):
            raise ValueError("timestamps must be a ComponentTimestampRecord")
        try:
            actors = tuple(self.actors)
        except TypeError as exc:
            raise ValueError("actors must be a sequence of SimActorSnapshot records") from exc
        if not all(isinstance(actor, SimActorSnapshot) for actor in actors):
            raise ValueError("actors must contain only SimActorSnapshot records")
        object.__setattr__(self, "actors", actors)
