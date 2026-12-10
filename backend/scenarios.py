"""Frozen catalog presentation and validation of experimental manifests."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import dist
from typing import Annotated, Literal

from pydantic import Field, ValidationError, model_validator

from simulation.actors.traffic import TrafficActorSpec
from simulation.core.closed_loop import _validated_fault
from simulation.scenarios.phase05_catalog import ALL_PHASE05_SCENARIOS, Phase05FaultInjection, Phase05ScenarioSpec
from simulation.world.road import RoadSpec, TrafficLightSpec
from src.contracts.simulation import SimulationMode
from src.simulation_adapters import SimulatorFaultPolicy

from .config import DEFAULT_SCENARIO
from .contracts import Contract, CreateSessionRequest, Duration, JsonObject, Lighting, Number, ScenarioCatalogResponse
from .security import ApiError

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")]
Coordinate = Annotated[Number, Field(ge=-10000, le=10000)]
Positive = Annotated[Number, Field(gt=0, le=10000)]
NonNegative = Annotated[Number, Field(ge=0, le=10000)]
Velocity = Annotated[Number, Field(ge=-80, le=80)]
EgoSpeed = Annotated[Number, Field(ge=0, le=80)]
XY = tuple[Coordinate, Coordinate]
ColorChannel = Annotated[int, Field(strict=True, ge=0, le=255)]
LightState = Literal["green", "yellow", "red"]
SCENARIOS = {spec.scenario_id: spec for spec in ALL_PHASE05_SCENARIOS}
DEFAULT_SCENARIO_BASE = "p5_dev_01_straight_offset_recovery"


class ManifestLight(Contract):
    stop_line_s_m: NonNegative
    initial_state: LightState = "green"
    change_at_sec: NonNegative | None = None
    state_after_change: LightState | None = None
    pole_lateral_offset_m: Coordinate = -4.2
    height_m: Positive = 4.6

    @model_validator(mode="after")
    def validate_transition(self):
        if (self.change_at_sec is None) != (self.state_after_change is None):
            raise ValueError("A traffic light transition requires a time and a state.")
        return self


class ManifestRoad(Contract):
    road_id: Identifier
    geometry_type: Literal["straight", "curve", "s_curve", "polyline"] = "straight"
    length_m: Positive = 200.0
    sample_step_m: Positive = 1.0
    lane_width_m: Positive = 3.6
    lanes_left: Annotated[int, Field(strict=True, ge=0, le=8)] = 1
    lanes_right: Annotated[int, Field(strict=True, ge=0, le=8)] = 1
    shoulder_width_m: NonNegative = 1.6
    corridor_half_width_m: Positive = 3.2
    curve_radius_m: Positive = 75.0
    curve_sign: Literal[-1, 1] = 1
    scurve_amplitude_m: Coordinate = 4.0
    scurve_wavelength_m: Positive = 140.0
    scurve_ramp_m: Positive = 25.0
    custom_waypoints_xy: Annotated[tuple[XY, ...], Field(max_length=2048)] = ()
    traffic_light: ManifestLight | None = None
    unknown_regions_xy: Annotated[tuple[Annotated[tuple[XY, ...], Field(min_length=3, max_length=256)], ...], Field(max_length=64)] = ()

    @model_validator(mode="after")
    def validate_geometry(self):
        if self.geometry_type == "polyline":
            length = sum(dist(a, b) for a, b in zip(self.custom_waypoints_xy, self.custom_waypoints_xy[1:]))
            if not 0.5 <= length <= 10000:
                raise ValueError("A polyline must have at least two distinct waypoints and length in [0.5, 10000] m.")
        else:
            samples = self.length_m / self.sample_step_m
            if not 1 <= samples <= 10000:
                raise ValueError("Road length and spacing must produce between 2 and 10001 samples.")
            length = self.length_m
        if self.traffic_light is not None and self.traffic_light.stop_line_s_m > length:
            raise ValueError("The stop line must be on the road.")
        return self

    def to_spec(self) -> RoadSpec:
        values = self.model_dump(exclude={"traffic_light"})
        return RoadSpec(**values, traffic_light=TrafficLightSpec(**self.traffic_light.model_dump()) if self.traffic_light else None)


class ManifestActor(Contract):
    actor_id: Identifier
    canonical_class: Literal["car", "truck", "bus", "pedestrian", "cyclist", "barrier"]
    x0_m: Coordinate = 30.0
    y0_m: Coordinate = 0.0
    yaw0_rad: Coordinate = 0.0
    vx0_mps: Velocity = 0.0
    vy0_mps: Velocity = 0.0
    follow_road_frenet: bool = False
    s0_m: NonNegative | None = None
    d0_m: Coordinate = 0.0
    vs0_mps: Velocity = 0.0
    length_m: Positive = 4.5
    width_m: Positive = 1.9
    height_m: Positive | None = None
    color_rgb: tuple[ColorChannel, ColorChannel, ColorChannel] | None = None
    decel_start_sec: NonNegative | None = None
    decel_mps2: NonNegative = 0.0
    cutin_start_sec: NonNegative | None = None
    cutin_end_sec: NonNegative | None = None
    cutin_target_lateral_m: Coordinate | None = None
    track_id_switch_sec: NonNegative | None = None
    switched_actor_id: Identifier | None = None
    hide_velocity_even_in_oracle: bool = False
    drop_frames: tuple[Annotated[int, Field(strict=True, ge=0)], ...] = ()

    @model_validator(mode="after")
    def validate_schedule(self):
        if self.follow_road_frenet and self.s0_m is None:
            raise ValueError("A road-following actor requires s0_m.")
        cutin = (self.cutin_start_sec, self.cutin_end_sec, self.cutin_target_lateral_m)
        if any(value is not None for value in cutin) and (
            None in cutin or self.cutin_end_sec <= self.cutin_start_sec
        ):
            raise ValueError("A cut-in requires a start time, a later end time, and a target lateral position.")
        return self


class ManifestFault(Contract):
    fault_type: Identifier
    start_sec: NonNegative = 0.0
    end_sec: NonNegative = 999.0
    params: JsonObject = Field(default_factory=dict)

    def to_spec(self) -> Phase05FaultInjection:
        return _validated_fault(Phase05FaultInjection(**self.model_dump()))


class CustomManifest(Contract):
    scenario_id: Identifier
    suite: Identifier = "experimental"
    category: Identifier = "experimental"
    description: Annotated[str, Field(max_length=2048)] = "Custom research scenario"
    road: ManifestRoad
    duration_sec: Duration
    target_speed_mps: EgoSpeed
    ego_s0_m: NonNegative = 2.0
    ego_d0_m: Coordinate = 0.0
    ego_yaw_offset_rad: Coordinate = 0.0
    ego_v0_mps: EgoSpeed = 8.0
    actors: Annotated[tuple[ManifestActor, ...], Field(max_length=64)] = ()
    faults: Annotated[tuple[ManifestFault, ...], Field(max_length=100)] = ()
    default_mode: SimulationMode = SimulationMode.SIM_ORACLE
    lighting_preset: Lighting = "daylight"
    expected_outcome: Identifier = "completed_collision_free"
    min_expected_progress_m: NonNegative = 0.0
    expect_collision_unavoidable: bool = False
    reconciliation_note: Annotated[str, Field(max_length=2048)] = ""

    def to_spec(self) -> Phase05ScenarioSpec:
        ids = {actor.actor_id for actor in self.actors}
        if len(ids) != len(self.actors):
            raise ValueError("Actor IDs must be unique.")
        values = self.model_dump(mode="json", exclude={"road", "actors", "faults"})
        return Phase05ScenarioSpec(
            **values, road=self.road.to_spec(),
            actors=tuple(TrafficActorSpec(**actor.model_dump()) for actor in self.actors),
            faults=tuple(fault.to_spec() for fault in self.faults),
        )


@dataclass(frozen=True)
class ResolvedScenario:
    spec: Phase05ScenarioSpec
    fault_policy: SimulatorFaultPolicy
    experimental_id: str | None = None


def get_scenario(scenario_id: str) -> Phase05ScenarioSpec:
    if scenario_id == DEFAULT_SCENARIO and scenario_id not in SCENARIOS:
        return replace(SCENARIOS[DEFAULT_SCENARIO_BASE], scenario_id=scenario_id)
    try:
        return SCENARIOS[scenario_id]
    except KeyError as exc:
        raise ApiError(404, "SCENARIO_NOT_FOUND", "No catalog scenario has that ID.") from exc


def scenario_catalog() -> ScenarioCatalogResponse:
    rows = [dict(
        scenario_id=s.scenario_id, suite=s.suite, category=s.category, description=s.description,
        duration_sec=s.duration_sec, target_speed_mps=s.target_speed_mps, default_mode=s.default_mode,
        lighting_preset=s.lighting_preset, expected_outcome=s.expected_outcome,
        expect_collision_unavoidable=s.expect_collision_unavoidable, actor_count=len(s.actors),
        fault_count=len(s.faults), road_geometry_type=s.road.geometry_type, road_length_m=s.road.length_m,
        has_traffic_light=s.road.traffic_light is not None, reconciliation_note=s.reconciliation_note,
    ) for s in SCENARIOS.values()]
    return ScenarioCatalogResponse(total=len(rows), suites=dict(Counter(s.suite for s in SCENARIOS.values())), scenarios=rows)


def resolve_scenario(request: CreateSessionRequest) -> ResolvedScenario:
    policy = SimulatorFaultPolicy()
    overrides: JsonObject = request.parameter_overrides.model_dump(exclude_none=True) if request.parameter_overrides else {}
    if request.custom_manifest is not None:
        try:
            spec = CustomManifest.model_validate(request.custom_manifest).to_spec()
        except ValidationError as exc:
            details = [{"field": list(e["loc"]), "message": e["msg"]} for e in exc.errors(include_input=False)]
            raise ApiError(422, "INVALID_MANIFEST", "The custom scenario manifest is invalid.", details) from exc
        except ValueError as exc:
            raise ApiError(422, "INVALID_MANIFEST", str(exc)) from exc
    else:
        spec = get_scenario(request.scenario_id if request.scenario_id is not None else DEFAULT_SCENARIO)
        if not overrides:
            return ResolvedScenario(spec, policy)

    policy_fields = {key: overrides.pop(key) for key in ("enforce_planner_deadline", "planner_deadline_ms") if key in overrides}
    spec, policy = replace(spec, **overrides), replace(policy, **policy_fields)
    canonical = json.dumps({"manifest": spec.to_manifest_dict(), "planner_policy": asdict(policy)},
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = sha256(canonical.encode()).hexdigest()[:8]
    return ResolvedScenario(spec, policy, f"exp_{spec.scenario_id}_{digest}")
