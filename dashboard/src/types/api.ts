export const SCHEMA_VERSION = "6.0.0";
export const SIMULATION_ONLY_STAMP = "SIMULATION_ONLY_EXPERIMENTAL_RESEARCH";

export type SimulationMode =
  | "sim_oracle"
  | "sim_perception_synthetic"
  | "sim_neural_camera";

export type ExecutionPolicy = "deterministic_sim_time" | "wall_clock_paced";
export type InspectionMode = "full_research" | "lightweight";

export type StreamKind =
  | "live_simulation"
  | "recorded_simulation_replay"
  | "passive_real_world_replay";

export type ValidityState =
  | "VALID"
  | "DEGRADED"
  | "STALE"
  | "FALLBACK"
  | "NO_VALID_PLAN"
  | "NO_METRIC_PLANNING"
  | "COLLISION"
  | "READ_ONLY_REPLAY"
  | "INITIALIZING";

export type ViewMode = "automotive" | "research";

export type WorkspaceTab =
  | "command"
  | "world3d"
  | "perception"
  | "planning"
  | "simulation"
  | "replay"
  | "experiments"
  | "diagnostics";

export type CameraPreset =
  | "chase"
  | "birds_eye"
  | "top_down"
  | "ego"
  | "orbit";

export type FrameKind =
  | "camera"
  | "overlay"
  | "detection"
  | "segmentation"
  | "depth";

export interface ApiErrorEnvelope {
  error: {
    code: string;
    message: string;
    details?: unknown;
    schema_version?: string;
    provenance?: string;
  };
}

export interface HealthResponse {
  status: string;
  schema_version: string;
  provenance: string;
  uptime_sec: number;
  server_pid: number;
}

export interface ReadinessResponse {
  ready: boolean;
  schema_version: string;
  provenance: string;
  checks: {
    frozen_hashes_ok: boolean;
    scenarios_loaded: number;
    experiment_db_ok: boolean;
    hardware_probe_ok: boolean;
  };
  frozen_hashes: Record<
    string,
    { expected: string; actual: string | null; match: boolean }
  >;
  neural_bridge: {
    loaded: boolean;
    load_count: number;
    device: string;
  };
}

export interface HardwareResponse {
  schema_version: string;
  provenance: string;
  timestamp_utc: string;
  host: {
    os: string;
    python_version: string;
    cpu_count_logical: number;
    cpu_percent: number | null;
    ram_used_gb: number;
    ram_total_gb: number;
    process_rss_mb: number;
  };
  gpu: {
    available: boolean;
    name: string | null;
    cuda_version: string | null;
    device_total_mb: number | null;
    torch_allocated_mb: number | null;
    torch_reserved_mb: number | null;
    torch_peak_allocated_mb: number | null;
    driver_utilization_pct: number | null;
    driver_vram_used_mb: number | null;
    driver_vram_total_mb: number | null;
    neural_vram_budget_mb: number;
    availability_note: string;
  };
}

export interface ModelRegistryEntry {
  model_id: string;
  name: string;
  phase: string;
  role: string;
  checkpoint_or_source: string;
  sha256: string | null;
  verified: boolean;
  non_metric_warning: string | null;
  status: string;
}

export interface KnownLimitationEntry {
  id?: string;
  limitation_id?: string;
  title: string;
  category?: string;
  severity: string;
  subsystem?: string;
  affected_components?: string[];
  summary?: string;
  frozen_policy?: string;
  representative_scenarios?: string[];
  evidence?: Record<string, unknown>;
  safety_handling?: string;
}

export interface ModelRegistryResponse {
  schema_version: string;
  provenance: string;
  models: ModelRegistryEntry[];
  frozen_configs: Array<{
    name: string;
    path: string;
    sha256: string;
    verified: boolean;
  }>;
  detection_metric_definitions: Record<string, unknown>;
  known_limitations: KnownLimitationEntry[];
  reconciliation_summary: Record<string, unknown>;
}

export interface ScenarioSummary {
  scenario_id: string;
  suite: string;
  category: string;
  description: string;
  duration_sec: number;
  target_speed_mps: number;
  default_mode: string;
  lighting_preset: string;
  expected_outcome: string;
  expect_collision_unavoidable: boolean;
  actor_count: number;
  fault_count: number;
  road_geometry_type: string;
  road_length_m: number;
  has_traffic_light: boolean;
  reconciliation_note: string;
}

export interface ScenarioCatalogResponse {
  schema_version: string;
  total: number;
  suites: Record<string, number>;
  scenarios: ScenarioSummary[];
}

export interface EgoState {
  x_m: number;
  y_m: number;
  yaw_rad: number;
  v_mps: number;
  a_mps2?: number;
  steering_rad?: number;
  yaw_rate_radps?: number;
}

export interface ObservedActor {
  object_id: string;
  canonical_class: string;
  x_m: number;
  y_m: number;
  yaw_rad?: number;
  vx_mps?: number | null;
  vy_mps?: number | null;
  length_m?: number;
  width_m?: number;
  height_m?: number;
  pos_uncertainty_m?: number;
  sigma_x_m?: number;
  sigma_y_m?: number;
  bound_x_m?: number;
  bound_y_m?: number;
  velocity_provenance?: string;
  observation_status?: string;
  is_stale?: boolean;
}

export interface GroundTruthActor {
  actor_id: string;
  canonical_class: string;
  x_m: number;
  y_m: number;
  yaw_rad: number;
  vx_mps: number;
  vy_mps: number;
  length_m: number;
  width_m: number;
  height_m: number;
  is_static?: boolean;
}

export interface RoadPreview {
  road_id?: string;
  geometry_type?: string;
  length_m?: number;
  lane_width_m?: number;
  lanes_left?: number;
  lanes_right?: number;
  shoulder_width_m?: number;
  corridor_half_width_m?: number;
  centerline_xy: number[][];
  left_boundary_xy: number[][];
  right_boundary_xy: number[][];
  unknown_regions_xy?: number[][][];
  traffic_light?: {
    stop_line_s_m: number;
    initial_state: string;
    pole_lateral_offset_m?: number;
    height_m?: number;
  } | null;
  stop_line_s_m?: number | null;
}

export interface SimEvent {
  sim_time_sec?: number;
  step_index?: number;
  event_type?: string;
  severity?: string;
  message?: string;
  details?: Record<string, unknown>;
}

export interface Phase07rRouteMetrics {
  progress_ratio: number;
  phase07_progress_criterion_met: boolean;
  absolute_progress_criterion_met: boolean;
  speed_rmse_criterion_met: boolean | null;
  frozen_evaluator_passed: boolean;
  unknown_space_evaluation_status: string;
}

interface SemanticScore {
  tp: number;
  fp: number;
  fn: number;
  precision: number | null;
  recall: number | null;
}

export interface Phase07rSemantic {
  class_agnostic: SemanticScore;
  class_aware: SemanticScore;
  protected_class_recall: Record<string, number | null>;
  confusion: Record<string, Record<string, number>>;
}

export interface Phase07rTelemetry {
  executed_occupancy?: {
    status: string;
    interval_status: string;
    unknown: boolean | null;
    occluded: boolean | null;
    entered_unknown: boolean | null;
    swept_unknown: boolean | null;
  } | null;
  publication_attempt?: {
    budget_ms: number;
    wallclock_enforced: boolean;
    publication_rejected: boolean;
    adapter_status: string;
  } | null;
  semantic_evaluation?: Phase07rSemantic | null;
  route_metrics?: Phase07rRouteMetrics | null;
}

export interface TelemetryPayload {
  phase07r?: Phase07rTelemetry | null;
  inspection_mode?: InspectionMode;
  scenario_id: string;
  scenario_suite: string;
  scenario_category: string;
  is_experimental_manifest: boolean;
  experimental_manifest_id: string | null;
  seed: number;
  execution_policy: string;
  running: boolean;
  paused: boolean;
  is_finished: boolean;
  is_standstill: boolean;
  speed_multiplier: number;
  outcome: string;
  termination_reason: string | null;
  duration_sec: number;
  step_index: number;
  total_recorded_frames: number;
  real_time_factor: number;
  lighting_preset: string;
  traffic_light_state: string | null;
  stop_line_s_m: number | null;
  vehicle_parameters: {
    length_m?: number;
    width_m?: number;
    wheelbase_m?: number;
    [k: string]: unknown;
  };
  ego_observed: EgoState;
  observed_actors: ObservedActor[];
  unresolved_image_plane_objects: Array<Record<string, unknown>>;
  ground_truth: {
    provenance: string;
    ego_true: EgoState;
    actors_true: GroundTruthActor[];
  } | null;
  ego_trail_xy: number[][];
  road_geometry_version: number;
  perception: {
    contains_ground_truth: boolean;
    observation_age_sec: number | null;
    visible_actor_count: number;
    neural_metrics: Record<string, unknown> | null;
    available_frame_kinds: FrameKind[];
    camera_frame_step: number;
    relative_depth_non_metric_warning: string;
  };
  planning: {
    planner_state: string;
    behavior_state: string;
    acceptance_status: string | null;
    selected_candidate_id: string | null;
    selected_trajectory_xy: number[][];
    candidate_paths_xy: number[][][];
    candidate_count: number;
    feasible_candidate_count: number;
    is_fallback: boolean;
    is_no_valid_plan: boolean;
    is_no_metric_planning: boolean;
    is_retained_plan: boolean;
    is_plan_expired: boolean;
    late_plan_discarded: boolean;
    plan_age_sec: number | null;
    compute_latency_ms: number | null;
    measured_latency_ms: number | null;
    deadline_ms: number;
    deadline_missed: boolean;
    reason: string | null;
  };
  control: {
    status: string;
    steering_rad: number;
    throttle: number;
    brake: number;
    target_speed_mps: number | null;
    cross_track_error_m: number | null;
    heading_error_rad: number | null;
    speed_error_mps: number | null;
    compute_latency_ms: number | null;
    lateral_controller: string;
    longitudinal_controller: string;
    reason: string | null;
  };
  safety: {
    min_clearance_m: number | null;
    collision_count: number;
    deadline_misses: number;
    planner_deadline_misses?: number;
    controller_deadline_misses?: number;
    late_plan_rejections?: number;
    valid_plan_availability_pct?: number | null;
    data_freshness_status?: "FRESH" | "STALE" | "UNAVAILABLE";
    active_faults: Array<{
      fault_type: string;
      start_sec?: number;
      end_sec?: number;
      params?: Record<string, unknown>;
    }>;
  };
  recent_events: SimEvent[];
}

export interface TelemetryMessageV6 {
  schema_version: string;
  session_id: string;
  seq: number;
  reset_generation: number;
  sim_timestamp_sec: number;
  source_timestamp_sec: number | null;
  wall_timestamp_sec: number;
  operating_mode: string;
  stream_kind: StreamKind;
  frame_id: number;
  provenance: string;
  data_age_sec: number | null;
  validity_state: ValidityState;
  stale: boolean;
  backpressure: {
    queue_depth: number;
    queue_capacity: number;
    dropped_messages: number;
    delivered_messages: number;
    send_hz: number;
  };
  payload: TelemetryPayload;
}

export interface ReplayInfo {
  replay_id: string;
  integrity_sha256: string;
  frame_count: number;
  duration_sec: number;
  outcome: string;
  termination_reason: string;
  evaluation_summary: Record<string, unknown>;
  event_markers: Array<{
    step_index: number;
    sim_time_sec: number;
    event_type: string;
    severity?: string;
    message?: string;
  }>;
  unavailable_layers: string[];
  phase07?: { schema_version: "7.0.0"; inspection_profile_at_export: InspectionMode };
}

export interface SessionStateResponse {
  schema_version: string;
  provenance: string;
  session_id: string;
  read_only: boolean;
  stream_kind: StreamKind;
  road_preview: RoadPreview;
  telemetry: TelemetryMessageV6;
  replay_info: ReplayInfo | null;
}

export interface SessionListItem {
  session_id: string;
  scenario_id: string;
  operating_mode: string;
  stream_kind: StreamKind;
  read_only: boolean;
  running: boolean;
  paused: boolean;
  is_finished: boolean;
  step_index: number;
  sim_time_sec: number;
  outcome: string;
  is_experimental_manifest: boolean;
  experimental_manifest_id: string | null;
}

export interface PerceptionInspectionResponse {
  schema_version: string;
  provenance: string;
  session_id: string;
  step_index: number;
  sim_time_sec: number;
  operating_mode: string;
  stream_kind: StreamKind;
  contains_ground_truth: boolean;
  observation_age_sec: number | null;
  source_timestamp_sec: number | null;
  available_frame_kinds: FrameKind[];
  unavailable_frame_reasons: Record<string, string>;
  relative_depth_non_metric_warning: string;
  detections_2d: Array<{
    detection_id?: string;
    track_id?: number | string | null;
    canonical_class: string;
    confidence?: number;
    bbox_xyxy?: number[];
    source?: string;
  }>;
  bev_objects: ObservedActor[];
  unresolved_image_plane_objects: Array<Record<string, unknown>>;
  neural_lane_count: number;
  neural_road_available: boolean;
  neural_metrics: Record<string, unknown> | null;
  warnings: string[];
  supported_mode_matrix: Array<{
    mode: string;
    supported_layers: string[];
    unsupported_layers: string[];
    notes: string;
  }>;
  ground_truth_comparison: Record<string, unknown> | null;
  active_known_limitations: KnownLimitationEntry[];
}

export interface PlanningCandidateDetail {
  candidate_id: string;
  is_selected: boolean;
  is_feasible: boolean;
  is_fallback: boolean;
  collision_free: boolean;
  target_lateral_offset_m: number;
  target_speed_mps: number;
  min_clearance_m: number | null;
  total_cost: number | null;
  cost_breakdown: Record<string, number>;
  rejection_reasons: string[];
  constraint_violations: string[];
  points_xy: number[][];
}

export interface PlanningInspectionResponse {
  schema_version: string;
  provenance: string;
  session_id: string;
  step_index: number;
  sim_time_sec: number;
  stream_kind: StreamKind;
  planner_state: string;
  behavior_state: string;
  acceptance_status: string | null;
  selected_candidate_id: string | null;
  is_fallback: boolean;
  is_no_valid_plan: boolean;
  is_no_metric_planning: boolean;
  is_retained_plan: boolean;
  is_plan_expired: boolean;
  late_plan_discarded: boolean;
  plan_age_sec: number | null;
  deadline_ms: number;
  deadline_missed: boolean;
  compute_latency_ms: number | null;
  measured_latency_ms: number | null;
  reason: string | null;
  eligibility_reasons: string[];
  behavior_reasons: string[];
  candidates_available: boolean;
  unavailable_reason: string | null;
  candidate_count: number;
  feasible_candidate_count: number;
  candidates: PlanningCandidateDetail[];
  predictions: Array<Record<string, unknown>>;
  occupancy_summary: {
    x_min_m?: number;
    x_max_m?: number;
    y_min_m?: number;
    y_max_m?: number;
    resolution_m?: number;
    state_counts?: Record<string, number>;
    [k: string]: unknown;
  } | null;
}

export interface ReplayCatalogItem {
  replay_id: string;
  filename: string;
  directory: string;
  size_bytes: number;
  modified_utc: string;
  scenario_id: string | null;
  simulation_mode: string | null;
  stream_kind: string | null;
  outcome: string | null;
  frame_count: number | null;
  sha256_verified: boolean;
  error: string | null;
}

export interface ExperimentRecord {
  metrics_json?: Record<string, unknown>;
  experiment_id: string;
  created_utc: string | null;
  source: string;
  scenario_id: string;
  suite: string | null;
  category: string | null;
  simulation_mode: string;
  execution_policy: string | null;
  seed: number | null;
  lateral_controller: string | null;
  longitudinal_controller: string | null;
  is_experimental_manifest: boolean;
  experimental_manifest_id: string | null;
  config_sha256: string | null;
  phase04_config_sha256: string | null;
  hardware_profile: string | null;
  git_commit: string | null;
  outcome: string;
  termination_reason: string | null;
  collision_count: number | null;
  min_clearance_m: number | null;
  progress_m: number | null;
  cte_rmse_m: number | null;
  speed_rmse_mps: number | null;
  planner_p95_ms: number | null;
  deadline_misses: number | null;
  rtf: number | null;
  maneuver_acceptance_v6_passed: boolean | null;
  maneuver_acceptance_v6_verdict: string | null;
  replay_id: string | null;
  artifact_path: string | null;
  notes: string | null;
}

export interface ExperimentCompareResponse {
  schema_version: string;
  experiments: ExperimentRecord[];
  compatibility: {
    is_directly_comparable: boolean;
    warning_count: number;
    differences: Array<{
      field: string;
      severity: string;
      values: unknown[];
      explanation: string;
    }>;
  };
}

export interface TimingStats {
  p50: number | null;
  p95: number | null;
  p99: number | null;
  samples?: number;
}

export interface DiagnosticsResponse {
  schema_version: string;
  provenance: string;
  timestamp_utc: string;
  uptime_sec: number;
  hardware: HardwareResponse;
  neural_bridge: {
    loaded: boolean;
    load_count: number;
    device: string;
    cold_start_ms: number | null;
    warm_inference_p50_ms: number | null;
    warm_inference_p95_ms: number | null;
    warm_inference_p99_ms: number | null;
    neural_fps: number | null;
    peak_cuda_mb: number | null;
    sample_count?: number;
  };
  websocket: {
    active_connections: number;
    total_delivered_messages: number;
    total_dropped_messages: number;
    max_queue_depth: number;
    queue_capacity: number;
    send_latency_ms: TimingStats;
  };
  active_session_timings: {
    session_id: string | null;
    sensor_ms: TimingStats;
    perception_ms: TimingStats;
    planner_ms: TimingStats;
    controller_ms: TimingStats;
    rtf: number | null;
    deadline_misses: number;
    observation_age_sec: number | null;
    physics_steps_per_sec?: number | null;
  };
  memory_stability_v6: {
    schema_version?: string;
    status?: string;
    proven_stable?: boolean;
    net_drift_mb?: number | null;
    peak_above_start_mb?: number | null;
    post_trough_rebound_mb?: number | null;
    sample_count?: number;
    explanation?: string;
    [k: string]: unknown;
  };
}
