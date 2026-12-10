"""Public Research Studio API and telemetry contracts."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from .config import NEURAL_VRAM_BUDGET_MB, PROVENANCE, SCHEMA_VERSION
from .security import finite_float

JsonObject = dict[str, Any]
Number = Annotated[float, BeforeValidator(finite_float)]
Seed = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]
Speed = Annotated[Number, Field(ge=0.25, le=4.0)]
Duration = Annotated[Number, Field(gt=0, le=600)]
Lighting = Literal["daylight", "overcast", "dusk", "glare"]
StreamKind = Literal["live_simulation", "recorded_simulation_replay", "passive_real_world_replay"]
FrameKind = Literal["camera", "overlay", "detection", "segmentation", "depth"]
InspectionMode = Literal["lightweight", "full_research"]
Validity = Literal[
    "VALID", "DEGRADED", "STALE", "FALLBACK", "NO_VALID_PLAN", "NO_METRIC_PLANNING", "COLLISION",
    "READ_ONLY_REPLAY", "INITIALIZING",
]
Point = tuple[float, float]


class Contract(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")


class Versioned(Contract):
    schema_version: Literal["6.0.0"] = SCHEMA_VERSION


class Provenanced(Versioned):
    provenance: Literal["SIMULATION_ONLY_EXPERIMENTAL_RESEARCH"] = PROVENANCE


class ErrorDetail(Provenanced):
    code: str
    message: str
    details: Any = None


class ErrorEnvelope(Contract):
    error: ErrorDetail


class HealthResponse(Provenanced):
    status: Literal["ok"] = "ok"
    uptime_sec: float
    server_pid: int


class FrozenHash(Contract):
    expected: str
    actual: str | None
    match: bool


class ReadinessChecks(Contract):
    frozen_hashes_ok: bool
    scenarios_loaded: int
    experiment_db_ok: bool
    hardware_probe_ok: bool


class NeuralBridgeStatus(Contract):
    loaded: bool
    load_count: int
    device: str


class ReadinessResponse(Provenanced):
    ready: bool
    checks: ReadinessChecks
    frozen_hashes: dict[str, FrozenHash]
    neural_bridge: NeuralBridgeStatus


class HardwareHost(Contract):
    os: str
    python_version: str
    cpu_count_logical: int
    cpu_percent: float | None
    ram_used_gb: float
    ram_total_gb: float
    process_rss_mb: float


class HardwareGpu(Contract):
    available: bool
    name: str | None
    cuda_version: str | None
    device_total_mb: float | None
    torch_allocated_mb: float | None
    torch_reserved_mb: float | None
    torch_peak_allocated_mb: float | None
    driver_utilization_pct: float | None
    driver_vram_used_mb: float | None
    driver_vram_total_mb: float | None
    neural_vram_budget_mb: Literal[3584.0] = NEURAL_VRAM_BUDGET_MB
    availability_note: str


class HardwareResponse(Provenanced):
    timestamp_utc: str
    host: HardwareHost
    gpu: HardwareGpu


class ModelRegistryEntry(Contract):
    model_id: str
    name: str
    phase: str
    role: str
    checkpoint_or_source: str
    sha256: str | None
    verified: bool
    non_metric_warning: str | None = None
    status: str


class FrozenConfig(Contract):
    name: str
    path: str
    sha256: str
    verified: bool


class ModelRegistryResponse(Provenanced):
    models: list[ModelRegistryEntry]
    frozen_configs: list[FrozenConfig]
    detection_metric_definitions: JsonObject
    known_limitations: list[JsonObject]
    reconciliation_summary: JsonObject


class ScenarioSummary(Contract):
    scenario_id: str
    suite: str
    category: str
    description: str
    duration_sec: float
    target_speed_mps: float
    default_mode: str
    lighting_preset: str
    expected_outcome: str
    expect_collision_unavoidable: bool
    actor_count: int
    fault_count: int
    road_geometry_type: str
    road_length_m: float
    has_traffic_light: bool
    reconciliation_note: str


class ScenarioCatalogResponse(Versioned):
    total: int
    suites: dict[str, int]
    scenarios: list[ScenarioSummary]


class ScenarioDetailResponse(Versioned):
    scenario_id: str
    manifest: JsonObject


class ParameterOverrides(Contract):
    duration_sec: Duration | None = None
    target_speed_mps: Annotated[Number, Field(ge=0, le=80)] | None = None
    ego_v0_mps: Annotated[Number, Field(ge=0, le=80)] | None = None
    lighting_preset: Lighting | None = None
    enforce_planner_deadline: bool | None = None
    planner_deadline_ms: Annotated[Number, Field(gt=0)] | None = None


class CreateSessionRequest(Contract):
    scenario_id: str | None = None
    custom_manifest: JsonObject | None = None
    simulation_mode: str = "sim_oracle"
    execution_policy: str = "deterministic_sim_time"
    seed: Seed = 42
    lateral_controller: str = "stanley"
    longitudinal_controller: str = "pid"
    auto_start: bool = False
    parameter_overrides: ParameterOverrides | None = None
    inspection_mode: InspectionMode = "full_research"
    phase07r_evaluation: Annotated[bool, Field(strict=True)] = False

    @model_validator(mode="after")
    def validate_manifest_source(self):
        if self.custom_manifest is not None and (self.scenario_id is not None or self.parameter_overrides is not None):
            raise ValueError("Supply a custom manifest or a catalog scenario with optional overrides.")
        return self


class SessionControlRequest(Contract):
    action: Literal["start", "pause", "resume", "reset", "single_step", "set_speed", "set_policy", "set_mode",
                    "set_controllers", "set_inspection_mode"]
    speed_multiplier: Speed | None = None
    seed: Seed | None = None
    execution_policy: str | None = None
    simulation_mode: str | None = None
    lateral_controller: str | None = None
    longitudinal_controller: str | None = None
    inspection_mode: InspectionMode | None = None

    @model_validator(mode="after")
    def validate_inspection_mode(self):
        if self.action == "set_inspection_mode" and self.inspection_mode is None:
            raise ValueError("set_inspection_mode requires inspection_mode.")
        return self


class InjectFaultRequest(Contract):
    fault_type: str
    duration_sec: Duration = 2.0
    params: JsonObject = Field(default_factory=dict)


class ReplaySaveRequest(Contract):
    session_id: str
    filename: str | None = None
    include_phase07_metadata: Annotated[bool, Field(strict=True)] = False


class ReplayLoadRequest(Contract):
    replay_id: str


class ReplayControlRequest(Contract):
    action: Literal["play", "pause", "seek", "step_forward", "step_backward", "set_speed"]
    step_index: Annotated[int, Field(strict=True, ge=0)] | None = None
    time_sec: Annotated[Number, Field(ge=0)] | None = None
    speed_multiplier: Speed | None = None

    @model_validator(mode="after")
    def validate_action_parameters(self):
        if self.action == "seek" and (self.step_index is None) == (self.time_sec is None):
            raise ValueError("Seek requires exactly one of step_index or time_sec.")
        if self.action == "set_speed" and self.speed_multiplier is None:
            raise ValueError("set_speed requires speed_multiplier.")
        return self


class Backpressure(Contract):
    queue_depth: int = 0
    queue_capacity: int
    dropped_messages: int = 0
    delivered_messages: int = 0
    send_hz: float = 0.0


class GroundTruth(Contract):
    provenance: Literal["SIMULATION_GROUND_TRUTH_EVALUATION_ONLY"] = "SIMULATION_GROUND_TRUTH_EVALUATION_ONLY"
    ego_true: JsonObject
    actors_true: list[JsonObject]


class PerceptionTelemetry(Contract):
    contains_ground_truth: bool
    observation_age_sec: float | None
    visible_actor_count: int
    neural_metrics: JsonObject | None
    available_frame_kinds: list[FrameKind]
    camera_frame_step: int
    relative_depth_non_metric_warning: str


class PlanningStatus(Contract):
    planner_state: str
    behavior_state: str
    acceptance_status: str | None
    selected_candidate_id: str | None
    is_fallback: bool
    is_no_valid_plan: bool
    is_no_metric_planning: bool
    is_retained_plan: bool
    is_plan_expired: bool
    late_plan_discarded: bool
    plan_age_sec: float | None
    deadline_ms: float
    deadline_missed: bool
    compute_latency_ms: float | None
    measured_latency_ms: float | None
    reason: str | None
    candidate_count: int
    feasible_candidate_count: int


class PlanningTelemetry(PlanningStatus):
    selected_trajectory_xy: list[Point]
    candidate_paths_xy: list[list[Point]]


class ControlTelemetry(Contract):
    status: str
    steering_rad: float
    throttle: float
    brake: float
    target_speed_mps: float | None
    cross_track_error_m: float | None
    heading_error_rad: float | None
    speed_error_mps: float | None
    compute_latency_ms: float | None
    lateral_controller: str
    longitudinal_controller: str
    reason: str | None


class SafetyTelemetry(Contract):
    min_clearance_m: float | None
    collision_count: int
    deadline_misses: int
    active_faults: list[JsonObject]
    planner_deadline_misses: int = 0
    controller_deadline_misses: int = 0
    late_plan_rejections: int = 0
    valid_plan_availability_pct: float | None = None
    data_freshness_status: Literal["FRESH", "STALE", "UNAVAILABLE"] = "FRESH"


class TelemetryPayload(Contract):
    scenario_id: str
    scenario_suite: str
    scenario_category: str
    is_experimental_manifest: bool
    experimental_manifest_id: str | None
    seed: int
    execution_policy: str
    running: bool
    paused: bool
    is_finished: bool
    is_standstill: bool
    speed_multiplier: float
    outcome: str
    termination_reason: str | None
    duration_sec: float
    step_index: int
    total_recorded_frames: int
    real_time_factor: float
    lighting_preset: str
    traffic_light_state: str | None
    stop_line_s_m: float | None
    vehicle_parameters: JsonObject
    ego_observed: JsonObject
    observed_actors: list[JsonObject]
    unresolved_image_plane_objects: list[JsonObject]
    ground_truth: GroundTruth | None = None
    ego_trail_xy: list[Point]
    road_geometry_version: int
    perception: PerceptionTelemetry
    planning: PlanningTelemetry
    control: ControlTelemetry
    safety: SafetyTelemetry
    recent_events: list[JsonObject]
    inspection_mode: InspectionMode = "full_research"
    phase07r: JsonObject | None = None


class TelemetryMessageV6(Provenanced):
    session_id: str
    seq: int
    reset_generation: int
    sim_timestamp_sec: float
    source_timestamp_sec: float | None
    wall_timestamp_sec: float
    operating_mode: str
    stream_kind: StreamKind
    frame_id: int
    data_age_sec: float | None
    validity_state: Validity
    stale: bool
    backpressure: Backpressure
    payload: TelemetryPayload


class SessionStateResponse(Provenanced):
    session_id: str
    read_only: bool
    stream_kind: StreamKind
    road_preview: JsonObject
    telemetry: TelemetryMessageV6
    replay_info: JsonObject | None


class SessionSummary(Contract):
    session_id: str
    scenario_id: str
    operating_mode: str
    stream_kind: StreamKind
    read_only: bool
    running: bool
    paused: bool
    is_finished: bool
    step_index: int
    sim_time_sec: float
    outcome: str
    is_experimental_manifest: bool
    experimental_manifest_id: str | None
    inspection_mode: InspectionMode = "full_research"


class SessionCatalogResponse(Versioned):
    sessions: list[SessionSummary]


class PerceptionInspectionResponse(Provenanced):
    session_id: str
    step_index: int
    sim_time_sec: float
    operating_mode: str
    stream_kind: StreamKind
    contains_ground_truth: bool
    observation_age_sec: float | None
    source_timestamp_sec: float | None
    available_frame_kinds: list[FrameKind]
    unavailable_frame_reasons: dict[str, str]
    relative_depth_non_metric_warning: str
    detections_2d: list[JsonObject]
    bev_objects: list[JsonObject]
    unresolved_image_plane_objects: list[JsonObject]
    neural_lane_count: int
    neural_road_available: bool
    neural_metrics: JsonObject | None
    warnings: list[str]
    supported_mode_matrix: list[JsonObject]
    ground_truth_comparison: JsonObject | None
    active_known_limitations: list[JsonObject]


class PlanningCandidate(Contract):
    candidate_id: str
    is_selected: bool
    is_feasible: bool
    is_fallback: bool
    collision_free: bool
    target_lateral_offset_m: float
    target_speed_mps: float
    min_clearance_m: float | None
    total_cost: float | None
    cost_breakdown: dict[str, float]
    rejection_reasons: list[str]
    constraint_violations: list[str]
    points_xy: list[Point]


class PlanningInspectionResponse(Provenanced, PlanningStatus):
    session_id: str
    step_index: int
    sim_time_sec: float
    stream_kind: StreamKind
    eligibility_reasons: list[str]
    behavior_reasons: list[str]
    candidates_available: bool
    unavailable_reason: str | None
    candidates: list[PlanningCandidate]
    predictions: list[JsonObject]
    occupancy_summary: JsonObject | None


class ReplayCatalogItem(Contract):
    replay_id: str
    filename: str
    directory: str
    size_bytes: int
    modified_utc: str
    scenario_id: str | None = None
    simulation_mode: str | None = None
    stream_kind: StreamKind | None = None
    outcome: str | None = None
    frame_count: int | None = None
    sha256_verified: bool = False
    error: str | None = None


class ReplayCatalogResponse(Versioned):
    replays: list[ReplayCatalogItem]


class ExperimentRequest(Contract):
    session_id: str
    notes: Annotated[str, Field(max_length=4096)] | None = None


class ExperimentRecord(Contract):
    experiment_id: str
    created_utc: str | None
    source: str
    scenario_id: str
    suite: str | None = None
    category: str | None = None
    simulation_mode: str
    execution_policy: str | None = None
    seed: int | None = None
    lateral_controller: str | None = None
    longitudinal_controller: str | None = None
    is_experimental_manifest: bool = False
    experimental_manifest_id: str | None = None
    config_sha256: str | None = None
    phase04_config_sha256: str | None = None
    hardware_profile: str | None = None
    git_commit: str | None = None
    outcome: str
    termination_reason: str | None = None
    collision_count: int | None = None
    min_clearance_m: float | None = None
    progress_m: float | None = None
    cte_rmse_m: float | None = None
    speed_rmse_mps: float | None = None
    planner_p95_ms: float | None = None
    deadline_misses: int | None = None
    rtf: float | None = None
    maneuver_acceptance_v6_passed: bool | None = None
    maneuver_acceptance_v6_verdict: str | None = None
    replay_id: str | None = None
    artifact_path: str | None = None
    notes: str | None = None
    metrics_json: JsonObject = Field(default_factory=dict)


class ExperimentCatalogResponse(Versioned):
    total: int
    experiments: list[ExperimentRecord]


class ExperimentCompareRequest(Contract):
    experiment_ids: Annotated[list[str], Field(min_length=2, max_length=6)]


class CompatibilityDifference(Contract):
    field: str
    severity: str
    values: list[Any]
    explanation: str


class Compatibility(Contract):
    is_directly_comparable: bool
    warning_count: int
    differences: list[CompatibilityDifference]


class ExperimentCompareResponse(Versioned):
    experiments: list[ExperimentRecord]
    compatibility: Compatibility


class TimingStats(Contract):
    p50: float | None
    p95: float | None
    p99: float | None


class WebSocketDiagnostics(Contract):
    active_connections: int
    total_delivered_messages: int
    total_dropped_messages: int
    max_queue_depth: int
    queue_capacity: int
    send_latency_ms: TimingStats


class SessionTimings(Contract):
    session_id: str | None
    sensor_ms: TimingStats
    perception_ms: TimingStats
    planner_ms: TimingStats
    controller_ms: TimingStats
    rtf: float | None
    deadline_misses: int
    observation_age_sec: float | None
    physics_steps_per_sec: float | None = None
    inspection_mode: InspectionMode = "full_research"


class DiagnosticsResponse(Provenanced):
    timestamp_utc: str
    uptime_sec: float
    hardware: HardwareResponse
    neural_bridge: JsonObject
    websocket: WebSocketDiagnostics
    active_session_timings: SessionTimings
    memory_stability_v6: JsonObject
