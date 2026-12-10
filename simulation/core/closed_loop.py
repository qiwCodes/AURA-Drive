"""Fixed-step Phase 05 research simulator over the frozen Phase 04 planner."""

from __future__ import annotations

import hashlib
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path
from statistics import fmean
from time import perf_counter, perf_counter_ns
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import cv2
import numpy as np
import yaml

from simulation.actors.traffic import ActorKinematics
from simulation.controllers import (
    PIDSpeedController,
    ProportionalSpeedController,
    PurePursuitController,
    SimpleReferenceLateralController,
    StanleyController,
)
from simulation.dynamics.vehicle_models import KinematicBicycleModel
from simulation.evaluator.executed_occupancy import ObservedOccupancy, evaluate_executed_occupancy
from simulation.evaluator.phase07r import route_metrics, summarize_occupancy
from simulation.evaluator.independent_evaluator import (
    ExecutedTickRecord,
    IndependentEvaluationReport,
    IndependentGroundTruthEvaluator,
    compute_polygon_distance_m,
    oriented_box_corners,
)
from simulation.replay.recorder import (
    ReplayFrameRecord,
    ReplayPlaybackSession,
    ReplayStreamKind,
    SimulationReplayMetadata,
    SimulationReplayRecord,
    SimulationReplayRecorder,
)
from simulation.scenarios.phase05_catalog import Phase05FaultInjection, Phase05ScenarioSpec, get_phase05_scenario
from simulation.sensors.virtual_camera import PerspectiveVirtualCamera
from simulation.world.road import SyntheticRoadWorld
from src.contracts.planning import BehaviorState, PlanningResult, PlanningSceneContext, SimObstacleObservation, _require_nonneg_int
from src.contracts.simulation import (
    ExecutionPolicy,
    SimActorSnapshot,
    SimulationMode,
    SimulationOutcomeCategory,
    SimVehicleState,
    VehicleParameters,
    WorldSnapshot,
    _finite,
)
from src.planning.engine import PlanningArtifacts, PlanningEngine, PlanningEngineConfig
from src.prediction.motion_models import SimulatedMetricTrackEstimator
from src.simulation_adapters import (
    AdapterControlStep,
    PerceptionObservation,
    PerceptionObservationGenerator,
    PlanAcceptanceStatus,
    PlannerControlAdapter,
    PlanValidationError,
    RealWorldReplayContainmentError,
    SimulatorFaultPolicy,
)
from src.simulation_adapters.perception_modes import PERCEPTION_FAULT_TYPES

from .backend import LightweightKinematicBackend
from .clock import ClockTickEvents, SimulationClockConfig

if TYPE_CHECKING:
    from simulation.sensors.neural_bridge import NeuralCameraPerceptionBridge

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
_PHASE04_CONFIG = _CONFIG_DIR / "phase04_planning.yaml"
_PHASE05_CONFIG = _CONFIG_DIR / "phase05_simulator.yaml"
_LATERAL = {cls.name: cls for cls in (StanleyController, PurePursuitController, SimpleReferenceLateralController)}
_LONGITUDINAL = {cls.name: cls for cls in (PIDSpeedController, ProportionalSpeedController)}
_DEADLINE_FAULTS = ("planner_deadline_overrun", "latency_spike")
_FAULT_PARAMETER_DEFAULTS = {
    "actuator_delay": {"delay_sec": 0.12},
    "sensor_delay": {"delay_sec": 0.25},
    "controller_delay": {"hold_steps": 5},
    "false_positive_obstacle": {"dx_m": 22.0, "dy_m": 0.0},
    "perception_noise_burst": {"scale": 2.0},
    "actor_occlusion": {"distance_m": 18.0},
    "planner_deadline_overrun": {"latency_ms": 70.0},
    "latency_spike": {"latency_ms": 70.0},
}
_FAULT_TYPES = PERCEPTION_FAULT_TYPES | {
    *_DEADLINE_FAULTS, "actuator_delay", "controller_delay", "controller_exception",
    "drop_planner_output", "planner_no_valid_plan",
}
_ACCEPTED = {PlanAcceptanceStatus.ACCEPTED_NEW_PLAN, PlanAcceptanceStatus.ACCEPTED_FALLBACK_STOP_PLAN}


@dataclass(frozen=True)
class ClosedLoopStepResult:
    snapshot: WorldSnapshot
    tick: ClockTickEvents
    observation: PerceptionObservation | None
    planning_result: PlanningResult | None
    control_step: AdapterControlStep
    executed_tick: ExecutedTickRecord | None
    replay_frame: ReplayFrameRecord | None
    done: bool


@dataclass(frozen=True)
class ClosedLoopRunResult:
    evaluation: IndependentEvaluationReport
    replay: SimulationReplayRecord | None
    ticks: tuple[ExecutedTickRecord, ...]
    component_timings_ms: dict[str, list[float]]


@dataclass(frozen=True)
class _PlanAttempt:
    status: PlanAcceptanceStatus
    state: BehaviorState
    reason: str
    measured_ms: float | None = None
    effective_ms: float | None = None
    deadline_missed: bool = False
    publication: dict[str, Any] | None = None


class _SensorTrackEstimator(SimulatedMetricTrackEstimator):
    def __init__(self, mode: SimulationMode) -> None:
        super().__init__()
        self.analytic_sensor = mode is not SimulationMode.SIM_NEURAL_CAMERA

    def update(
        self, stream_key: str | tuple[str, ...], timestamp_sec: float, observations: Sequence[SimObstacleObservation],
    ) -> list[SimObstacleObservation]:
        # The analytic sensor owns velocity evidence, including deliberately UNKNOWN velocities.
        if self.analytic_sensor or any("force_unknown_velocity" in obs.uncertainty_reasons for obs in observations):
            return list(observations)
        return super().update(stream_key, timestamp_sec, observations)


class _PreviewPlanningEngine(PlanningEngine):
    """Capture candidate paths from the same planning call used for control."""

    artifacts: PlanningArtifacts | None = None

    def plan_with_artifacts(self, context: PlanningSceneContext) -> tuple[PlanningResult, PlanningArtifacts]:
        result, self.artifacts = super().plan_with_artifacts(context)
        return result, self.artifacts


def _validated_fault(fault: Phase05FaultInjection) -> Phase05FaultInjection:
    if fault.fault_type not in _FAULT_TYPES:
        raise ValueError(f"unknown simulation fault {fault.fault_type!r}")
    start = _finite("fault start_sec", fault.start_sec, min_val=0.0)
    end = _finite("fault end_sec", fault.end_sec, min_val=start)
    defaults = _FAULT_PARAMETER_DEFAULTS.get(fault.fault_type, {})
    if not isinstance(fault.params, Mapping) or fault.params.keys() - defaults.keys():
        raise ValueError(f"unsupported parameters for {fault.fault_type!r}")
    params = {**defaults, **fault.params}
    for name, value in params.items():
        if name == "hold_steps":
            params[name] = _require_nonneg_int(name, value)
        else:
            params[name] = _finite(name, value, min_val=None if name in ("dx_m", "dy_m") else 0.0)
    return Phase05FaultInjection(fault.fault_type, start, end, params)


class ClosedLoopSimulator:
    """Own a single simulation timeline, including execution, replay and live presentation."""

    def __init__(
        self,
        scenario: Phase05ScenarioSpec,
        *,
        simulation_mode: SimulationMode | str = SimulationMode.SIM_ORACLE,
        execution_policy: ExecutionPolicy | str = ExecutionPolicy.DETERMINISTIC_SIM_TIME,
        clock_config: SimulationClockConfig | None = None,
        vehicle_params: VehicleParameters | None = None,
        lateral_controller_name: str = "stanley",
        longitudinal_controller_name: str = "pid",
        planner_config: PlanningEngineConfig | None = None,
        fault_policy: SimulatorFaultPolicy | None = None,
        neural_bridge: NeuralCameraPerceptionBridge | None = None,
        virtual_camera: PerspectiveVirtualCamera | None = None,
        seed: int = 42,
        simulation_run_id: str | None = None,
        phase07r_evaluation: bool = False,
    ) -> None:
        if not isinstance(scenario, Phase05ScenarioSpec):
            raise ValueError("scenario must be a Phase05ScenarioSpec")
        self.scenario = scenario
        self.phase07r_evaluation = phase07r_evaluation
        self.duration_sec = _finite("scenario.duration_sec", scenario.duration_sec, positive=True)
        self.seed = _require_nonneg_int("seed", seed)
        self.simulation_run_id = simulation_run_id if simulation_run_id is not None else uuid4().hex
        self.simulation_mode = SimulationMode(simulation_mode)
        self.execution_policy = ExecutionPolicy(execution_policy)
        self.fault_policy = fault_policy or SimulatorFaultPolicy()
        self._scenario_faults = tuple(_validated_fault(fault) for fault in scenario.faults)
        self.road = SyntheticRoadWorld(scenario.road)
        clock = replace(clock_config or SimulationClockConfig(), execution_policy=self.execution_policy, seed=self.seed)
        if clock.physics_dt_sec != 0.02:
            raise ValueError("Phase 05 closed-loop physics requires a fixed 0.02 s timestep")
        self._base_vehicle_params = vehicle_params or VehicleParameters()
        self.backend = LightweightKinematicBackend(clock, self._base_vehicle_params)
        try:
            lateral_cls = _LATERAL[lateral_controller_name]
            longitudinal_cls = _LONGITUDINAL[longitudinal_controller_name]
        except KeyError as exc:
            raise ValueError(f"unknown simulation controller {exc.args[0]!r}") from exc
        self.adapter = PlannerControlAdapter(
            lateral_cls(vehicle_params=self._base_vehicle_params),
            longitudinal_cls(vehicle_params=self._base_vehicle_params),
            vehicle_params=self._base_vehicle_params, policy=self.fault_policy,
        )
        frozen = planner_config or PlanningEngineConfig.from_yaml(_PHASE04_CONFIG)
        # Publication policy belongs to the simulator. Real compute overruns stay observable in deterministic runs.
        runtime_planner = replace(frozen, fallback=replace(frozen.fallback, enforce_wallclock_deadline=False))
        self.planner = _PreviewPlanningEngine(runtime_planner)
        self.planner.track_estimator = _SensorTrackEstimator(self.simulation_mode)
        self.perception = PerceptionObservationGenerator(
            scenario, self.road, simulation_mode=self.simulation_mode, vehicle_params=self._base_vehicle_params,
            occupancy_config=self.planner.config.occupancy, fault_policy=self.fault_policy, neural_bridge=neural_bridge,
            virtual_camera=virtual_camera, sensor_hz=clock.sensor_hz, phase07r_evaluation=phase07r_evaluation,
        )
        self._evaluator = IndependentGroundTruthEvaluator(self._base_vehicle_params)
        phase05_bytes = _PHASE05_CONFIG.read_bytes()
        phase05_cfg = yaml.safe_load(phase05_bytes)
        self._phase05_version = phase05_cfg["config_version"]
        self._phase05_sha = hashlib.sha256(phase05_bytes).hexdigest()
        self._phase04_sha = hashlib.sha256(_PHASE04_CONFIG.read_bytes()).hexdigest()
        self._thresholds = phase05_cfg["acceptance_thresholds"]
        self._road_preview = self._make_road_preview()
        self.reset()

    @property
    def step_index(self) -> int:
        return self.backend.clock.step_index

    @property
    def sim_time_sec(self) -> float:
        return self.backend.clock.sim_time_sec

    @property
    def is_finished(self) -> bool:
        return self._evaluation is not None

    @property
    def vehicle_parameters(self) -> VehicleParameters:
        return self.backend.vehicle_model.params

    @property
    def virtual_camera(self) -> PerspectiveVirtualCamera:
        return self.perception.camera

    def _make_road_preview(self) -> dict[str, Any]:
        width = self.road.spec.corridor_half_width_m
        ribbon = self.road.ribbon_polygon_world(-width, width)
        mid = len(ribbon) // 2
        return {
            **self.road.to_metadata_dict(),
            "centerline_xy": self.road.centerline_xy.tolist(),
            "left_boundary_xy": ribbon[:mid], "right_boundary_xy": ribbon[mid:][::-1],
            "unknown_regions_xy": self.road.spec.unknown_regions_xy,
        }

    def _actor_states(self, now: float) -> tuple[ActorKinematics, ...]:
        return tuple(spec.state_at(now, self.road) for spec in self.scenario.actors)

    @staticmethod
    def _actor_snapshots(actors: Sequence[ActorKinematics]) -> tuple[SimActorSnapshot, ...]:
        return tuple(
            SimActorSnapshot(actor.actor_id, actor.canonical_class, actor.x_m, actor.y_m, actor.yaw_rad,
                             actor.vx_mps, actor.vy_mps, actor.length_m, actor.width_m, actor.height_m,
                             actor.timestamp_sec, actor.is_static)
            for actor in actors
        )

    def _faults_at(self, now: float) -> dict[str, Phase05FaultInjection]:
        return {f.fault_type: f for f in (*self._scenario_faults, *self._live_faults) if f.start_sec <= now <= f.end_sec}

    def _sync_actuator_delay(self, faults: Mapping[str, Phase05FaultInjection]) -> None:
        event = faults.get("actuator_delay")
        params = self._base_vehicle_params
        if event is not None:
            delay = event.params["delay_sec"]
            params = replace(params, steering_delay_sec=delay, accel_delay_sec=delay)
        if params != self.vehicle_parameters:
            # A changed transport delay starts a new queue from the realized actuator state.
            self.backend.vehicle_model = KinematicBicycleModel(params)

    def reset(self, seed: int | None = None) -> WorldSnapshot:
        if seed is not None:
            self.seed = _require_nonneg_int("seed", seed)
        self._live_faults: list[Phase05FaultInjection] = []
        self._last_faults: set[str] = set()
        self._events: deque[dict[str, Any]] = deque(maxlen=60)
        self._tick_events: list[dict[str, Any]] = []
        self._ticks: list[ExecutedTickRecord] = []
        self._timings: dict[str, list[float]] = {"sensor": [], "perception": [], "planner": [], "controller": []}
        self._velocity_error_sq: list[float] = []
        self._min_clearance = math.inf
        self._collision_count = 0
        self._contact_actors: set[str] = set()
        self._deadline_misses = 0
        self._pending_termination: str | None = None
        self._standstill_sec = 0.0
        self._evaluation: IndependentEvaluationReport | None = None
        self._observation: PerceptionObservation | None = None
        self._occupancy_source: PerceptionObservation | None = None
        self._diagnostic_occupancy: ObservedOccupancy | None = None
        self._previous_occupancy_tick = None
        self._last_plan_attempt: _PlanAttempt | None = None
        self._candidate_paths: list[list[list[float]]] = []
        self._preview_cache: tuple[int, np.ndarray, np.ndarray] | None = None
        self._perception_summary: dict[str, Any] = {}
        self._planning_summary: dict[str, Any] = {}
        self._control_summary: dict[str, Any] = {}
        self.planner.reset()
        self.planner.artifacts = None
        self.adapter.reset()
        self.perception.reset(self.seed)
        sid = self.scenario.scenario_id
        if self.simulation_mode is SimulationMode.SIM_NEURAL_CAMERA:
            assert self.perception.neural_bridge is not None
            self.perception.neural_bridge.reset(simulation_run_id=self.simulation_run_id, scenario_id=sid)
        faults = self._faults_at(0.0)
        self._sync_actuator_delay(faults)
        x, y, yaw = self.road.frenet_to_world(self.scenario.ego_s0_m, self.scenario.ego_d0_m)
        ego = SimVehicleState(x, y, yaw + self.scenario.ego_yaw_offset_rad, self.scenario.ego_v0_mps, 0, 0, 0, 0, 0)
        actors = self._actor_states(0.0)
        self.backend.reset(
            simulation_run_id=self.simulation_run_id, scenario_id=sid, seed=self.seed, simulation_mode=self.simulation_mode,
            initial_ego_state=ego, actors=self._actor_snapshots(actors), traffic_light_state=self.road.traffic_light_state_at(0.0),
            stop_line_s_m=self.road.stop_line_s_m,
        )
        self._recorder = SimulationReplayRecorder(SimulationReplayMetadata(
            simulation_run_id=self.simulation_run_id, scenario_id=sid, scenario_suite=self.scenario.suite,
            scenario_category=self.scenario.category, scenario_manifest=self.scenario.to_manifest_dict(), seed=self.seed,
            execution_policy=self.execution_policy.value, simulation_mode=self.simulation_mode.value,
            config_version=self._phase05_version, config_sha256=self._phase05_sha, phase04_config_sha256=self._phase04_sha,
            model_revisions={"planner_config": self.planner.config.config_version},
            vehicle_parameters=self.vehicle_parameters.to_dict(), primary_lateral_controller=self.adapter.lateral_controller.name,
            primary_longitudinal_controller=self.adapter.longitudinal_controller.name, created_utc=ReplayPlaybackSession.utc_now_iso(),
        ))
        cfg = self.backend.clock.config
        tick = ClockTickEvents(0, 0.0, 0.0, 0.0, False, cfg.modeled_sensor_delay_sec == 0.0,
                               cfg.modeled_planner_delay_sec == 0.0, True, True, 0.0)
        return self._process_tick(tick, actors, faults).snapshot

    def pause(self) -> None:
        self.backend.pause()

    def resume(self) -> None:
        self.backend.resume()

    def set_speed_multiplier(self, mult: float) -> None:
        clock = self.backend.clock
        clock.config = replace(clock.config, speed_multiplier=mult)
        if self.execution_policy is ExecutionPolicy.WALL_CLOCK_PACED and not clock.is_paused:
            self.backend.pause()
            self.backend.resume()

    def inject_live_fault(self, fault_type: str, duration_sec: float = 2.0, params: dict[str, Any] | None = None) -> None:
        now = self.sim_time_sec
        duration = _finite("duration_sec", duration_sec, positive=True)
        fault = _validated_fault(Phase05FaultInjection(
            fault_type, now, round(now + duration, 9), {} if params is None else params,
        ))
        self._live_faults = [f for f in self._live_faults if f.end_sec >= now]
        self._live_faults.append(fault)

    def clear_live_faults(self) -> None:
        self._live_faults.clear()

    def _event(self, source: str, severity: str, event_type: str, message: str) -> None:
        event = {"sim_time_sec": self.sim_time_sec, "source": source, "severity": severity,
                 "event_type": event_type, "message": escape(message)}
        self._events.append(event)
        self._tick_events.append(event)

    def _run_sensor(self, snapshot: WorldSnapshot, actors: Sequence[ActorKinematics],
                    faults: Mapping[str, Phase05FaultInjection]) -> dict[str, Any] | None:
        self.backend.world.record_component_timestamp("sensor")
        start = perf_counter()
        previous = self._observation
        try:
            self._observation = self.perception.observe(snapshot, actors, faults=tuple(faults.values()))
        except Exception as exc:
            self._observation = None
            self._event("perception", "error", "sensor_error", f"{type(exc).__name__}: {exc}")
        latency = (perf_counter() - start) * 1000.0
        self._timings["sensor"].append(latency)
        observation = self._observation
        if observation is None or observation is previous:
            return None
        if previous is not None and previous.stream_generation != observation.stream_generation:
            self.planner.reset()
        self.backend.world.record_component_timestamp("perception")
        telemetry = observation.telemetry
        self._velocity_error_sq.extend(dx * dx + dy * dy for dx, dy in telemetry.get("velocity_errors_mps", {}).values())
        neural_metrics = telemetry.get("neural_metrics")
        self._timings["perception"].append(neural_metrics["latency_ms"] if neural_metrics is not None else latency)
        return neural_metrics

    def _no_publication(self, reason: str, snapshot: WorldSnapshot) -> _PlanAttempt:
        status, _ = self.adapter.note_missing_plan(
            sim_time_sec=snapshot.sim_time_sec, simulation_run_id=snapshot.simulation_run_id,
            scenario_id=snapshot.scenario_id, reason=reason,
        )
        return _PlanAttempt(status, BehaviorState.NO_VALID_PLAN, reason)

    def _run_planner(self, snapshot: WorldSnapshot, faults: Mapping[str, Phase05FaultInjection]) -> _PlanAttempt:
        started_ns = perf_counter_ns()
        self.backend.world.record_component_timestamp("planner")
        policy = self.adapter.policy
        deadline_faults = [faults[name] for name in _DEADLINE_FAULTS if name in faults]
        enforced = policy.enforce_planner_deadline or bool(deadline_faults)

        def with_publication(attempt: _PlanAttempt, result=None, checked_ns=None) -> _PlanAttempt:
            if not self.phase07r_evaluation:
                return attempt
            accepted = attempt.status in _ACCEPTED
            return replace(attempt, publication={
                "schema_version": "7.1.0-publication",
                "attempt_id": f"{snapshot.simulation_run_id}:{snapshot.step_index}",
                "start_monotonic_ns": started_ns,
                "internal_compute_ms": result.planning_latency_ms if result else None,
                "caller_duration_ms": attempt.measured_ms,
                "handoff_checked_monotonic_ns": checked_ns,
                "publication_monotonic_ns": checked_ns if accepted else None,
                "budget_ms": policy.planner_deadline_ms,
                "wallclock_enforced": enforced,
                "internal_rejected": result is not None and result.fallback_reason == "deadline_overrun_fail_closed",
                "publication_rejected": attempt.status is PlanAcceptanceStatus.REJECTED_LATE_PLAN,
                "adapter_status": attempt.status.value,
                "controller_status": None,
                "fallback_plan_accepted": attempt.status is PlanAcceptanceStatus.ACCEPTED_FALLBACK_STOP_PLAN,
                "rejection_reason": None if accepted else attempt.reason,
            })

        for name in ("drop_planner_output", "planner_no_valid_plan"):
            if name in faults:
                return with_publication(self._no_publication(name, snapshot))
        if self._pending_termination or self._observation is None:
            return with_publication(self._no_publication(self._pending_termination or "awaiting_sensor_observation", snapshot))
        self.planner.artifacts = None
        start = perf_counter()
        try:
            result = self.planner.plan(self._observation.context)
        except Exception as exc:
            elapsed = (perf_counter() - start) * 1000.0
            self._timings["planner"].append(elapsed)
            return with_publication(replace(self._no_publication(f"planner_exception:{type(exc).__name__}", snapshot),
                           measured_ms=elapsed, effective_ms=elapsed, deadline_missed=elapsed > policy.planner_deadline_ms))
        elapsed = (perf_counter() - start) * 1000.0
        artifacts, self.planner.artifacts = self.planner.artifacts, None
        self._timings["planner"].append(elapsed)
        effective = elapsed
        if deadline_faults:
            effective = max(elapsed, policy.planner_deadline_ms + 1.0, *(f.params["latency_ms"] for f in deadline_faults))
            self.adapter.policy = replace(policy, enforce_planner_deadline=True)
        try:
            status, reason = self.adapter.validate_and_ingest_plan(
                result, sim_time_sec=snapshot.sim_time_sec, simulation_run_id=snapshot.simulation_run_id,
                scenario_id=snapshot.scenario_id, compute_latency_ms=effective, attempt_started_ns=started_ns,
            )
        except (PlanValidationError, RealWorldReplayContainmentError) as exc:
            return with_publication(replace(self._no_publication(f"plan_rejected: {exc}", snapshot),
                           measured_ms=elapsed, effective_ms=effective), result)
        finally:
            self.adapter.policy = policy
        checked_ns = self.adapter.last_publication_check_ns
        handoff_ms = (checked_ns - started_ns) / 1e6 if checked_ns is not None else elapsed
        missed = status is PlanAcceptanceStatus.REJECTED_LATE_PLAN or max(effective, handoff_ms) > policy.planner_deadline_ms
        state = result.planner_state
        if status in _ACCEPTED:
            candidates = artifacts.evaluated_candidates if artifacts is not None else ()
            self._candidate_paths = [[[p.x_m, p.y_m] for p in candidate.points] for candidate in candidates[:12]]
        elif state is not BehaviorState.NO_METRIC_PLANNING and status in (
            PlanAcceptanceStatus.REJECTED_LATE_PLAN, PlanAcceptanceStatus.REJECTED_EXPIRED_PLAN,
        ):
            state = BehaviorState.NO_VALID_PLAN
        return with_publication(_PlanAttempt(status, state, reason, elapsed, effective, missed), result, checked_ns)

    def _measure_occupancy(self, snapshot: WorldSnapshot) -> dict[str, Any]:
        observation = self._observation
        if observation is not self._occupancy_source:
            context = observation.context if observation else None
            self._occupancy_source = observation
            self._diagnostic_occupancy = None
            if context is not None and context.occupancy_evidence is not None and context.ego_state is not None:
                ego = context.ego_state
                segmentation = context.component_freshness.get("segmentation")
                self._diagnostic_occupancy = ObservedOccupancy(
                    self.planner._build_occupancy(context), (ego.x_m, ego.y_m, ego.yaw_rad),
                    observation.source_timestamp_sec, context.frame_id, context.coordinate_frame,
                    stale_source=segmentation.is_stale if segmentation is not None else False,
                )
        vp = self.vehicle_parameters
        result = evaluate_executed_occupancy(
            snapshot.sim_time_sec, snapshot.ego_true, self._diagnostic_occupancy,
            length=vp.length_m, width=vp.width_m, previous=self._previous_occupancy_tick,
        )
        self._previous_occupancy_tick = snapshot.sim_time_sec, snapshot.ego_true, self._diagnostic_occupancy
        return result.to_dict()

    def _run_controller(self, snapshot: WorldSnapshot, faults: Mapping[str, Phase05FaultInjection]) -> None:
        delay = faults.get("controller_delay")
        hold = False
        dt = self.backend.clock.config.physics_dt_sec
        previous = snapshot.timestamps.controller_t_sec
        if previous is not None:
            dt = round(snapshot.sim_time_sec - previous, 9)
        if delay is not None:
            period = delay.params["hold_steps"] + 1
            start_step = math.ceil(round(delay.start_sec / self.backend.clock.config.physics_dt_sec, 9))
            hold = (snapshot.step_index - start_step) % period < period - 1
        self._control = self.adapter.compute_control(
            snapshot.ego_observed, sim_time_sec=snapshot.sim_time_sec, dt_sec=dt,
            simulation_run_id=snapshot.simulation_run_id, scenario_id=snapshot.scenario_id,
            force_controller_exception="controller_exception" in faults, hold_previous_command=hold,
        )
        self.backend.set_control_command(self._control.command)
        self.backend.world.record_component_timestamp("controller")
        self._timings["controller"].append(self._control.compute_latency_ms)
        self._deadline_misses += int(self._control.controller_deadline_missed)

    def _update_clearance(self, snapshot: WorldSnapshot) -> None:
        ego, vp = snapshot.ego_true, self.vehicle_parameters
        contacts: set[str] = set()
        if snapshot.actors:
            footprint = oriented_box_corners(ego.x_m, ego.y_m, ego.yaw_rad, vp.length_m, vp.width_m)
            for actor in snapshot.actors:
                corners = oriented_box_corners(actor.x_m, actor.y_m, actor.yaw_rad, actor.length_m, actor.width_m)
                distance = compute_polygon_distance_m(footprint, corners)
                self._min_clearance = min(self._min_clearance, distance)
                if distance <= 1e-9:
                    contacts.add(actor.actor_id)
                    if actor.actor_id not in self._contact_actors:
                        self._collision_count += 1
                        self._event("evaluator", "error", "collision", f"Collision with {actor.actor_id}")
        self._contact_actors = contacts
        if self._collision_count:
            self.backend.world.set_outcome(SimulationOutcomeCategory.COLLISION)

    def _maybe_finish(self, tick: ClockTickEvents, snapshot: WorldSnapshot) -> None:
        if self._pending_termination and self._control.command.source_plan_timestamp_sec is None and snapshot.ego_true.speed_mps <= 0.1:
            self._standstill_sec += tick.dt_sec
        else:
            self._standstill_sec = 0.0
        if snapshot.sim_time_sec < self.duration_sec and (self._standstill_sec < 0.20 or self.scenario.expect_collision_unavoidable):
            return
        self._evaluation = self._evaluate(self._thresholds, terminal_reason=self._pending_termination)
        self.backend.world.set_outcome(self._evaluation.outcome)
        self._min_clearance = self._evaluation.min_clearance_m
        self._collision_count = self._evaluation.collision_count

    def _process_tick(self, tick: ClockTickEvents, actors: Sequence[ActorKinematics],
                      faults: Mapping[str, Phase05FaultInjection]) -> ClosedLoopStepResult:
        self._tick_events = []
        fault_names = set(faults)
        for name in sorted(fault_names - self._last_faults):
            self._event("fault", "warn", "fault_started", name)
        for name in sorted(self._last_faults - fault_names):
            self._event("fault", "info", "fault_ended", name)
        self._last_faults = fault_names

        snapshot = self.backend.get_world_snapshot()
        metrics = self._run_sensor(snapshot, actors, faults) if tick.run_sensor else None
        attempt = self._run_planner(snapshot, faults) if tick.run_planner else None
        if attempt is not None:
            if self._last_plan_attempt is None or attempt.status != self._last_plan_attempt.status:
                severity = "info" if attempt.status in _ACCEPTED else "warn"
                self._event("planner", severity, attempt.status.value, attempt.reason)
            self._last_plan_attempt = attempt
            self._deadline_misses += int(attempt.deadline_missed)
            if self.fault_policy.terminate_on_deadline and attempt.status is PlanAcceptanceStatus.REJECTED_LATE_PLAN:
                self._pending_termination = self._pending_termination or "deadline_termination"
            elif self.fault_policy.terminate_on_no_plan and attempt.state in (
                BehaviorState.NO_VALID_PLAN, BehaviorState.NO_METRIC_PLANNING,
            ):
                self._pending_termination = self._pending_termination or "no_valid_plan_termination"
        if tick.run_controller:
            previous = self._control if snapshot.step_index else None
            self._run_controller(snapshot, faults)
            if (self._control.status is PlanAcceptanceStatus.CONTROLLER_FAULT_FALLBACK
                    and (previous is None or previous.status != self._control.status)):
                self._event("controller", "error", self._control.status.value, self._control.reason)
            elif (self._control.reason == "retained_plan_expired"
                  and (previous is None or previous.reason != self._control.reason)):
                self._event("controller", "warn", self._control.status.value, self._control.reason)
        if tick.run_render:
            self.backend.world.record_component_timestamp("render")

        self._update_clearance(snapshot)
        control = self._control
        occupancy = self._measure_occupancy(snapshot) if self.phase07r_evaluation else None
        publication = attempt.publication if attempt is not None else None
        if publication is not None and tick.run_controller:
            publication.update(controller_status=control.status.value, controller_fallback=control.command.is_fallback_control,
                               controller_plan_source_timestamp_sec=control.command.source_plan_timestamp_sec)
        source = control.command.source_plan_timestamp_sec
        obs_age = self._observation.age_at(snapshot.sim_time_sec) if self._observation is not None else None
        executed = ExecutedTickRecord(
            snapshot.step_index, snapshot.sim_time_sec, tick.dt_sec, snapshot.ego_true, snapshot.actors,
            traffic_light_state=snapshot.traffic_light_state, stop_line_s_m=snapshot.stop_line_s_m,
            ref_speed_mps=control.target_speed_mps, planner_ran=tick.run_planner,
            planner_valid=attempt is not None and attempt.status is PlanAcceptanceStatus.ACCEPTED_NEW_PLAN,
            planner_fallback=attempt is not None and attempt.status is PlanAcceptanceStatus.ACCEPTED_FALLBACK_STOP_PLAN,
            planner_null=attempt is not None and attempt.status not in _ACCEPTED,
            planner_latency_ms=attempt.effective_ms if attempt is not None else None,
            planner_deadline_missed=attempt.deadline_missed if attempt is not None else False,
            planner_late_discarded=attempt is not None and attempt.status is PlanAcceptanceStatus.REJECTED_LATE_PLAN,
            controller_ran=tick.run_controller, controller_latency_ms=control.compute_latency_ms if tick.run_controller else None,
            controller_deadline_missed=tick.run_controller and control.controller_deadline_missed,
            fallback_control_active=control.command.is_fallback_control, observation_age_sec=obs_age,
            trajectory_age_sec=round(snapshot.sim_time_sec - source, 9) if source is not None else None,
            neural_metrics=metrics, fault_active=bool(faults),
            unknown_space_entered=occupancy["entered_unknown"] if occupancy else None,
            executed_occupancy=occupancy, publication_attempt=publication,
        )
        self._ticks.append(executed)
        self._maybe_finish(tick, snapshot)
        snapshot = self.backend.get_world_snapshot()
        self._update_summaries(obs_age)
        if occupancy is not None:
            self._perception_summary["executed_occupancy"] = occupancy
        if self.phase07r_evaluation:
            self._planning_summary["publication_attempt"] = (
                self._last_plan_attempt.publication if self._last_plan_attempt is not None else None
            )
        replay_frame = self._recorder.record_frame(
            snapshot, dt_sec=tick.dt_sec, perception_summary=self._perception_summary,
            planning_summary=self._planning_summary, control_summary=self._control_summary, events=self._tick_events,
        )
        return ClosedLoopStepResult(snapshot, tick, self._observation, self.adapter.active_plan, control,
                                    executed, replay_frame, self.is_finished)

    def step(self, allow_when_paused: bool = False) -> ClosedLoopStepResult:
        if not self.is_finished and (allow_when_paused or not self.backend.clock.is_paused):
            self._sync_actuator_delay(self._faults_at(self.sim_time_sec))
            tick = self.backend.single_step() if allow_when_paused else self.backend.step_physics()
            actors = self._actor_states(tick.sim_time_sec)
            self.backend.world.update_scene(
                self._actor_snapshots(actors), traffic_light_state=self.road.traffic_light_state_at(tick.sim_time_sec),
                stop_line_s_m=self.road.stop_line_s_m,
            )
            return self._process_tick(tick, actors, self._faults_at(tick.sim_time_sec))
        snapshot = self.backend.get_world_snapshot()
        tick = ClockTickEvents(snapshot.step_index, snapshot.sim_time_sec, snapshot.wall_time_sec, 0.0,
                               False, False, False, False, False, self._rtf(snapshot))
        return ClosedLoopStepResult(snapshot, tick, self._observation, self.adapter.active_plan, self._control,
                                    None, None, self.is_finished)

    def single_step(self) -> ClosedLoopStepResult:
        return self.step(allow_when_paused=True)

    def _evaluate(self, thresholds: Mapping[str, Any] | None, *, terminal_reason: str | None = None) -> IndependentEvaluationReport:
        return self._evaluator.evaluate(
            scenario=self.scenario, road=self.road, ticks=self._ticks, simulation_mode=self.simulation_mode,
            seed=self.seed, frozen_thresholds=thresholds, terminal_reason_override=terminal_reason,
        )

    def run_until_complete(
        self, *, record_replay: bool = False, frozen_thresholds: Mapping[str, Any] | None = None,
    ) -> ClosedLoopRunResult:
        self.resume()
        while not self.is_finished:
            self.step()
        report = self._evaluation
        assert report is not None
        if frozen_thresholds is not None:
            report = replace(report, threshold_check=self._evaluator.check_thresholds(report, self.scenario, frozen_thresholds))
        replay = self.export_replay_record(evaluation=report) if record_replay else None
        return ClosedLoopRunResult(report, replay, tuple(self._ticks), {key: list(values) for key, values in self._timings.items()})

    def export_replay_record(
        self, *, config_sha256: str | None = None, phase04_config_sha256: str | None = None,
        model_revisions: Mapping[str, str] | None = None, evaluation: IndependentEvaluationReport | None = None,
        frozen_thresholds: Mapping[str, Any] | None = None,
    ) -> SimulationReplayRecord:
        report = evaluation or self._evaluation
        snapshot = self.backend.get_world_snapshot()
        if report is None:
            reason = "simulator_paused" if snapshot.paused else "snapshot_export"
            report = self._evaluate(self._thresholds if frozen_thresholds is None else frozen_thresholds, terminal_reason=reason)
        elif frozen_thresholds is not None:
            report = replace(report, threshold_check=self._evaluator.check_thresholds(report, self.scenario, frozen_thresholds))
        outcome = report.outcome if self.is_finished or report.collision_count else snapshot.outcome
        metadata = self._recorder.metadata
        self._recorder.metadata = replace(
            metadata, config_sha256=config_sha256 or metadata.config_sha256,
            phase04_config_sha256=phase04_config_sha256 or metadata.phase04_config_sha256,
            model_revisions={**metadata.model_revisions, **(model_revisions or {})},
        )
        try:
            evaluation_summary = report.to_dict()
            if self.phase07r_evaluation:
                occupancy = summarize_occupancy(self._ticks)
                evaluation_summary["phase07r"] = {
                    "executed_occupancy": occupancy,
                    "route_metrics": route_metrics(report, self.scenario, self._thresholds, occupancy),
                }
            return self._recorder.finalize(
                outcome=outcome.value, termination_reason=report.termination_reason, evaluation_summary=evaluation_summary,
                performance_summary={name: {"samples": len(values), "mean_ms": fmean(values) if values else None}
                                     for name, values in self._timings.items()},
            )
        finally:
            self._recorder.metadata = metadata

    def _update_summaries(self, obs_age: float | None) -> None:
        observation, attempt, control = self._observation, self._last_plan_attempt, self._control
        context = observation.context if observation is not None else None
        observed = [] if context is None else [
            {"object_id": obs.object_id, "canonical_class": obs.canonical_class, "x_m": obs.x_m, "y_m": obs.y_m,
             "yaw_rad": obs.yaw_rad, "length_m": obs.length_m, "width_m": obs.width_m,
             "pos_uncertainty_m": max(obs.bound_x_m, obs.bound_y_m), "velocity_provenance": obs.velocity_provenance.value}
            for obs in context.obstacles if obs.x_m is not None and obs.y_m is not None
        ]
        self._perception_summary = {
            "observation_age_sec": obs_age, "source_timestamp_sec": observation.source_timestamp_sec if observation else None,
            "visible_actor_count": len(observed), "observed_actors": observed,
            "contains_ground_truth": context.provenance.get("contains_ground_truth", False) if context else False,
            "neural_metrics": observation.telemetry.get("neural_metrics") if observation else None,
        }
        plan = self.adapter.active_plan
        candidate = plan.selected_candidate if plan else None
        reported_state = attempt.state if attempt else BehaviorState.INITIALIZING
        self._planning_summary = {
            "planner_state": reported_state.value, "behavior_state": plan.planner_state.value if plan else reported_state.value,
            "acceptance_status": attempt.status.value if attempt else None,
            "selected_candidate_id": candidate.candidate_id if candidate else None,
            "selected_trajectory_xy": [[p.x_m, p.y_m] for p in candidate.points] if candidate else [],
            "candidate_paths_xy": self._candidate_paths if candidate else [],
            "is_fallback": candidate.is_fallback if candidate else True,
            "compute_latency_ms": attempt.effective_ms if attempt else None, "measured_latency_ms": attempt.measured_ms if attempt else None,
            "deadline_missed": attempt.deadline_missed if attempt else False,
            "reason": attempt.reason if attempt else None,
        }
        command = control.command
        self._control_summary = {
            **command.to_dict(), "status": control.status.value, "plan_age_sec": control.plan_age_sec,
            "target_speed_mps": control.target_speed_mps, "cross_track_error_m": control.cross_track_error_m,
            "heading_error_rad": control.heading_error_rad, "speed_error_mps": control.speed_error_mps,
            "compute_latency_ms": control.compute_latency_ms, "controller_deadline_missed": control.controller_deadline_missed,
            "late_plan_discarded": control.late_plan_discarded, "reason": control.reason,
        }

    @staticmethod
    def _rtf(snapshot: WorldSnapshot) -> float:
        return snapshot.sim_time_sec / snapshot.wall_time_sec if snapshot.wall_time_sec else 0.0

    def get_ui_state_payload(self) -> dict[str, Any]:
        snapshot = self.backend.get_world_snapshot()
        return {
            **snapshot.to_dict(),
            "stream_kind": ReplayStreamKind.LIVE_SIMULATION.value, "real_time_factor": self._rtf(snapshot),
            "lighting_preset": self.scenario.lighting_preset, "vehicle_parameters": self.vehicle_parameters.to_dict(),
            "road_preview": self._road_preview, "ego_trail_xy": [[t.ego_true.x_m, t.ego_true.y_m] for t in self._ticks[-500:]],
            "perception_summary": self._perception_summary, "planning_summary": self._planning_summary,
            "control_summary": self._control_summary, "min_clearance_m": self._min_clearance if math.isfinite(self._min_clearance) else None,
            "deadline_misses": self._deadline_misses, "collision_count": self._collision_count,
            "recent_events": list(self._events), "total_recorded_frames": len(self._ticks),
        }

    def render_front_camera_rgb(self) -> tuple[np.ndarray, np.ndarray]:
        observation, camera = self._observation, self.perception.camera
        render_step = observation.physics_step_index if observation is not None else self.step_index
        if self._preview_cache is None or self._preview_cache[0] != render_step:
            if observation is not None and observation.camera_frame is not None:
                rgb = observation.camera_frame.rgb_image
                assert observation.overlay_rgb is not None
                overlay = observation.overlay_rgb
                label = "NEURAL PREDICTIONS"
            else:
                tick = self._ticks[render_step]
                ego = tick.ego_true
                frame, _ = camera.render(
                    frame_id=render_step, timestamp_sec=tick.sim_time_sec,
                    ego_x_m=ego.x_m, ego_y_m=ego.y_m, ego_yaw_rad=ego.yaw_rad,
                    road=self.road, actors=self._actor_states(tick.sim_time_sec), lighting_override=self.scenario.lighting_preset,
                )
                rgb, overlay = frame.rgb_image, frame.rgb_image.copy()
                label = "AWAITING SENSOR OBSERVATION"
                if observation is not None:
                    label = ("ORACLE OBSERVATIONS" if self.simulation_mode is SimulationMode.SIM_ORACLE
                             else "SYNTHETIC PERCEPTION ESTIMATES")
                    self._draw_observations(overlay, ego, observation.context.obstacles)
            rgb, overlay = camera.label_display_copy(rgb), camera.label_display_copy(overlay, label)
            if rgb.shape != (480, 640, 3):
                rgb, overlay = (cv2.resize(img, (640, 480), interpolation=cv2.INTER_LINEAR) for img in (rgb, overlay))
            self._preview_cache = (render_step, rgb, overlay)
        return self._preview_cache[1].copy(), self._preview_cache[2].copy()

    def _draw_observations(
        self, image: np.ndarray, ego: SimVehicleState, obstacles: Sequence[SimObstacleObservation],
    ) -> None:
        camera = self.perception.camera
        c, s = math.cos(ego.yaw_rad), math.sin(ego.yaw_rad)
        height, width = image.shape[:2]
        for obs in obstacles:
            if obs.x_m is None or obs.y_m is None:
                continue
            dx, dy = obs.x_m - ego.x_m, obs.y_m - ego.y_m
            points = np.array([[dx * c + dy * s, -dx * s + dy * c, 1.0]])
            uv, depth = camera.project_ego_points(points)
            if depth[0] <= 0.0 or not np.isfinite(uv[0]).all():
                continue
            u, v = map(int, uv[0])
            if 0 <= u < width and 24 < v < height:
                color = (248, 113, 113) if obs.is_stale else (56, 220, 210)
                cv2.circle(image, (u, v), 5, color, 2, cv2.LINE_AA)
                cv2.putText(image, obs.canonical_class, (u + 8, v), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def run_fault08_warmup_ablation_study(*, seed: int = 42) -> dict[str, Any]:
    """Compare estimator variants on fault_08. A recovery must sustain three primary publications."""
    scenario = get_phase05_scenario("p5_pf_03_noisy_object_position")
    frozen = PlanningEngineConfig.from_yaml(_PHASE04_CONFIG)
    regression = SimulatorFaultPolicy(velocity_estimator_mode="noise_aware_regression")
    variants = (
        ("baseline_frozen_phase04", frozen, SimulatorFaultPolicy()),
        ("startup_observation_warmup", replace(frozen, config_version="phase05-exp-startup-warmup-v1"),
         SimulatorFaultPolicy(velocity_estimator_mode="startup_warmup", startup_warmup_frames=3)),
        ("noise_aware_velocity_estimator", replace(frozen, config_version="phase05-exp-noise-aware-velocity-v1"), regression),
        ("shorter_horizon_2p5s_experimental", replace(
            frozen, config_version="phase05-exp-horizon-2p5s-v1",
            lattice=replace(frozen.lattice, horizon_sec=2.5), prediction=replace(frozen.prediction, horizon_sec=2.5),
        ), regression),
    )
    comparison = {}
    for name, cfg, policy in variants:
        sim = ClosedLoopSimulator(scenario, simulation_mode=SimulationMode.SIM_PERCEPTION_SYNTHETIC,
                                  planner_config=cfg, fault_policy=policy, seed=seed)
        run = sim.run_until_complete()
        evaluation = run.evaluation
        recovering = False
        streak = false_recoveries = 0
        first_recovery = None
        for tick in run.ticks:
            if tick.planner_null or tick.planner_fallback:
                false_recoveries += int(streak > 0)
                recovering, streak = True, 0
            elif recovering and tick.planner_valid:
                streak += 1
                if streak >= cfg.behavior.recovery_clean_frames_required:
                    first_recovery = first_recovery or tick
                    recovering, streak = False, 0
        recovery_progress = 0.0
        if first_recovery is not None:
            ego = first_recovery.ego_true
            recovery_s, _, _, _ = sim.road.world_to_frenet(ego.x_m, ego.y_m)
            recovery_progress = max(0.0, evaluation.final_s_m - recovery_s)
        errors = sim._velocity_error_sq
        comparison[name] = {
            "config_version": cfg.config_version, "horizon_sec": cfg.lattice.horizon_sec,
            "nominal_trajectory_horizon_sec": round(round(cfg.lattice.horizon_sec / cfg.lattice.dt_sec) * cfg.lattice.dt_sec, 9),
            "time_to_first_valid_plan_sec": next((t.sim_time_sec for t in run.ticks if t.planner_valid), None),
            "observation_freshness_mean_sec": evaluation.mean_observation_age_sec,
            "velocity_rmse_mps": math.sqrt(fmean(errors)) if errors else None, "velocity_estimate_count": len(errors),
            "false_recovery_count": false_recoveries,
            "unnecessary_termination": evaluation.outcome in (
                SimulationOutcomeCategory.NO_VALID_PLAN_TERMINATION, SimulationOutcomeCategory.DEADLINE_TERMINATION,
            ),
            "collision_count": evaluation.collision_count, "outcome": evaluation.outcome.value,
            "progress_m": evaluation.progress_m, "progress_after_recovery_m": recovery_progress,
            "min_clearance_m": evaluation.min_clearance_m if math.isfinite(evaluation.min_clearance_m) else None,
            "evaluation": evaluation.to_dict(),
        }
    return comparison
