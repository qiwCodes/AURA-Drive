"""Authoritative live sessions, isolated replay sessions, and observer fan-out."""

import asyncio
from dataclasses import asdict, replace
import json
import logging
import sqlite3
from threading import Condition, Lock, RLock, Thread
from time import perf_counter, sleep, time
from uuid import uuid4

from simulation.controllers import PIDSpeedController, ProportionalSpeedController, PurePursuitController, SimpleReferenceLateralController, StanleyController
from simulation.replay.recorder import ReplayStreamKind
from src.contracts.simulation import ExecutionPolicy, SimulationMode

from backend.adapters.neural_singleton import NeuralSingleton
from backend.adapters.simulator_adapter import ResearchSimulatorAdapter, SUPPORTED_MODE_MATRIX
from backend.config import DEFAULT_SCENARIO
from backend.contracts import (
    Backpressure, CreateSessionRequest, GroundTruth, InjectFaultRequest, InspectionMode, PerceptionInspectionResponse, PlanningInspectionResponse,
    ReplayControlRequest, SessionControlRequest, SessionStateResponse, SessionSummary, SessionTimings, TelemetryMessageV6,
    TelemetryPayload,
)
from backend.presentation import (
    DEPTH_WARNING, FRAME_KINDS, REPLAY_CANDIDATES_UNAVAILABLE, control_telemetry, ego_payload, planning_telemetry, timings,
)
from backend.scenarios import ResolvedScenario, resolve_scenario
from backend.security import ApiError
from .diagnostics import Diagnostics
from .experiment_registry import ExperimentRegistry
from .replay_service import ReplayService, ReplayTimeline
from .telemetry import Subscriber, TelemetryHub

_LOG = logging.getLogger(__name__)
_LATERAL = {cls.name for cls in (StanleyController, PurePursuitController, SimpleReferenceLateralController)}
_LONGITUDINAL = {cls.name for cls in (PIDSpeedController, ProportionalSpeedController)}
_ACCEPTED_PLANS = {"accepted_new_plan", "accepted_fallback_stop_plan"}


def _evaluation_telemetry(frame, evaluation=None, sim=None, *, recorded=None):
    occupancy = frame.perception_summary.get("executed_occupancy")
    publication = frame.planning_summary.get("publication_attempt")
    native = (frame.perception_summary.get("neural_metrics") or {}).get("semantic_evaluation")
    if occupancy is None and publication is None and recorded is None:
        return None
    final = recorded or {}
    if evaluation is not None and sim is not None:
        from simulation.evaluator.phase07r import route_metrics, summarize_occupancy

        final = {"route_metrics": route_metrics(evaluation, sim.scenario, sim._thresholds, summarize_occupancy(sim._ticks))}
    return {"executed_occupancy": occupancy, "publication_attempt": publication,
            "semantic_evaluation": native, "route_metrics": final.get("route_metrics")}


def _require_writable(session: "_Session") -> "SimulationSession":
    if not isinstance(session, SimulationSession):
        raise ApiError(409, "REPLAY_READ_ONLY", "Replay sessions allow playback and inspection only.")
    return session


def _simulation_mode(mode: str) -> SimulationMode:
    if mode.lower() in ("passive_real_world_replay", "recorded_simulation_replay", "offline_real_replay"):
        raise ApiError(409, "REPLAY_READ_ONLY", "Replay streams cannot be used for live simulation.")
    try:
        return SimulationMode(mode)
    except ValueError as exc:
        raise ApiError(422, "INVALID_SIMULATION_MODE", "Choose a supported live simulation mode.") from exc


def _execution_policy(policy: str) -> ExecutionPolicy:
    try:
        return ExecutionPolicy(policy)
    except ValueError as exc:
        raise ApiError(422, "INVALID_EXECUTION_POLICY", "Choose deterministic_sim_time or wall_clock_paced.") from exc


class _Session:
    read_only: bool
    stream_kind: str

    def __init__(self, session_id: str, hub: TelemetryHub) -> None:
        self.session_id, self.hub = session_id, hub
        self.lock = RLock()
        self._condition = Condition(self.lock)
        self.subscribers: set[Subscriber] = set()
        self.reset_generation = 0
        self._worker: Thread | None = None
        self._next_step = 0.0
        self.closed = False

    def _wake(self) -> None:
        self._next_step = perf_counter() + self.interval()
        if self.running and self._worker is None:
            self._worker = Thread(target=self._loop, name=f"aura-session-{self.session_id}", daemon=True)
            self._worker.start()
        self._condition.notify_all()

    def _loop(self) -> None:
        while True:
            with self._condition:
                if self.closed:
                    return
                if not self.running:
                    self._condition.wait()
                    continue
                wait = self._next_step - perf_counter()
                if wait > 0:
                    self._condition.wait(wait)
                    continue
                start = perf_counter()
                try:
                    self.advance()
                    self._next_step = start + self.interval()
                    self.publish(force=not self.running)
                except Exception:
                    _LOG.exception("Session worker stopped advancing %s", self.session_id)
                    self.pause_after_error()
                    self.publish(force=True)
            # Yield for controls even when this session is behind its next step deadline.
            sleep(0)

    def publish(self, *, force: bool = False) -> None:
        now = perf_counter()
        listeners = [subscriber for subscriber in self.subscribers if force or subscriber.due(now)]
        if listeners:
            message = self.telemetry()
            for subscriber in listeners:
                subscriber.offer(message, now)

    def subscribe(self, loop: asyncio.AbstractEventLoop, max_hz: float, ground_truth: bool) -> Subscriber:
        with self.lock:
            self.require_open()
            initial = self.telemetry()
            subscriber = Subscriber(self.hub, loop, max_hz, ground_truth)
            self.subscribers.add(subscriber)
            self.hub.connection(1)
            subscriber.offer(initial, perf_counter())
            return subscriber

    def unsubscribe(self, subscriber: Subscriber) -> None:
        with self.lock:
            if subscriber in self.subscribers:
                self.subscribers.remove(subscriber)
                self.hub.connection(-1)
                subscriber.close()

    def close(self) -> None:
        with self._condition:
            self.closed = True
            for subscriber in tuple(self.subscribers):
                self.unsubscribe(subscriber)
            self._condition.notify_all()
        if self._worker is not None:
            self._worker.join()

    def require_open(self) -> None:
        if self.closed:
            raise ApiError(404, "SESSION_NOT_FOUND", "No session has that ID.")

    def envelope(self, payload: TelemetryPayload, *, source_timestamp_sec: float | None,
                 sim_time_sec: float, operating_mode: str, stale: bool, validity: str) -> TelemetryMessageV6:
        return TelemetryMessageV6(
            session_id=self.session_id, seq=0, reset_generation=self.reset_generation, sim_timestamp_sec=sim_time_sec,
            source_timestamp_sec=source_timestamp_sec, wall_timestamp_sec=time(), operating_mode=operating_mode,
            stream_kind=self.stream_kind, frame_id=payload.step_index, data_age_sec=payload.perception.observation_age_sec,
            validity_state=validity, stale=stale, backpressure=Backpressure(queue_capacity=self.hub.capacity), payload=payload,
        )

    def state(self) -> SessionStateResponse:
        return SessionStateResponse(session_id=self.session_id, read_only=self.read_only, stream_kind=self.stream_kind,
                                    road_preview=self.road_preview, telemetry=self.telemetry(), replay_info=self.replay_info)

    def summary(self) -> SessionSummary:
        message = self.telemetry()
        p = message.payload
        return SessionSummary(session_id=self.session_id, scenario_id=p.scenario_id, operating_mode=message.operating_mode,
                              stream_kind=message.stream_kind, read_only=self.read_only, running=p.running, paused=p.paused,
                              is_finished=p.is_finished, step_index=p.step_index, sim_time_sec=message.sim_timestamp_sec,
                              outcome=p.outcome, is_experimental_manifest=p.is_experimental_manifest,
                              experimental_manifest_id=p.experimental_manifest_id, inspection_mode=p.inspection_mode)


class SimulationSession(_Session):
    read_only = False
    stream_kind = ReplayStreamKind.LIVE_SIMULATION.value
    replay_info = None

    def __init__(self, session_id: str, hub: TelemetryHub, request: CreateSessionRequest, resolved: ResolvedScenario,
                 registry: ExperimentRegistry, diagnostics: Diagnostics, neural: NeuralSingleton) -> None:
        super().__init__(session_id, hub)
        self.resolved, self.registry, self.diagnostics, self.neural = resolved, registry, diagnostics, neural
        self._phase07r_evaluation = request.phase07r_evaluation
        self.adapter = self._build(request.simulation_mode, request.execution_policy, request.seed,
                                   request.lateral_controller, request.longitudinal_controller, request.inspection_mode)
        self.speed_multiplier = 1.0
        self._recorded = False
        self._worker_failed = False
        if not request.auto_start:
            self.sim.pause()

    def _build(self, mode: str, policy: str, seed: int, lateral: str, longitudinal: str,
               inspection_mode: InspectionMode) -> ResearchSimulatorAdapter:
        mode, policy = _simulation_mode(mode), _execution_policy(policy)
        if lateral not in _LATERAL or longitudinal not in _LONGITUDINAL:
            raise ApiError(422, "INVALID_CONTROLLER", "Choose supported simulation controllers.")
        try:
            return ResearchSimulatorAdapter(
                self.resolved.spec, simulation_mode=mode, execution_policy=policy, seed=seed, lateral_controller_name=lateral,
                longitudinal_controller_name=longitudinal, fault_policy=self.resolved.fault_policy, neural=self.neural,
                experimental_manifest_id=self.resolved.experimental_id, inspection_mode=inspection_mode,
                phase07r_evaluation=self._phase07r_evaluation,
            )
        except (ValueError, TypeError, IndexError, OverflowError) as exc:
            raise ApiError(422, "INVALID_MANIFEST", "The simulator rejected the scenario settings.", str(exc)) from exc

    @property
    def sim(self):
        return self.adapter.sim

    @property
    def road_preview(self) -> dict:
        return self.sim._road_preview

    @property
    def running(self) -> bool:
        return not self.sim.backend.clock.is_paused and not self.sim.is_finished

    def interval(self) -> float:
        if self.sim.execution_policy is ExecutionPolicy.WALL_CLOCK_PACED:
            return 0.0
        return self.sim.backend.clock.config.physics_dt_sec / self.speed_multiplier

    def advance(self, *, single: bool = False) -> None:
        self.adapter.step(allow_when_paused=single)
        if self.sim.is_finished:
            self.sim.pause()
            if not self._recorded:
                try:
                    self.record_experiment()
                except (sqlite3.Error, ApiError):
                    _LOG.exception("Could not auto-record completed run %s", self.session_id)

    def pause_after_error(self) -> None:
        self.sim.pause()
        self._worker_failed = True

    def close(self) -> None:
        super().close()
        with self.lock:
            self.adapter.close()

    def _new_timeline(self) -> None:
        self._recorded = self._worker_failed = False
        self.reset_generation += 1
        self.sim.pause()
        self.sim.set_speed_multiplier(self.speed_multiplier)

    def control(self, command: SessionControlRequest) -> None:
        sim = self.sim
        action = command.action
        if action in ("start", "resume", "single_step") and sim.is_finished:
            raise ApiError(409, "SESSION_FINISHED", "Reset the session before advancing a finished timeline.")
        if action in ("start", "resume"):
            sim.resume()
            self._worker_failed = False
        elif action == "pause":
            sim.pause()
        elif action == "single_step":
            sim.pause()
            self.advance(single=True)
        elif action == "set_speed":
            if command.speed_multiplier is None:
                raise ApiError(422, "VALIDATION_ERROR", "set_speed requires speed_multiplier.")
            sim.set_speed_multiplier(command.speed_multiplier)
            self.speed_multiplier = command.speed_multiplier
        elif action == "set_inspection_mode":
            assert command.inspection_mode is not None
            self.adapter.set_inspection_mode(command.inspection_mode)
            self.publish(force=True)
            return
        elif action == "reset":
            sim.simulation_run_id = uuid4().hex
            self.adapter.reset(command.seed)
            self._new_timeline()
        else:
            values = {
                "set_mode": command.simulation_mode, "set_policy": command.execution_policy,
                "set_controllers": command.lateral_controller or command.longitudinal_controller,
            }
            if not values[action]:
                raise ApiError(422, "VALIDATION_ERROR", "The control action requires its corresponding settings.")
            mode = command.simulation_mode if action == "set_mode" else sim.simulation_mode.value
            policy = command.execution_policy if action == "set_policy" else sim.execution_policy.value
            lateral = command.lateral_controller if action == "set_controllers" and command.lateral_controller is not None else sim.adapter.lateral_controller.name
            longitudinal = command.longitudinal_controller if action == "set_controllers" and command.longitudinal_controller is not None else sim.adapter.longitudinal_controller.name
            new_adapter = self._build(mode, policy, sim.seed, lateral, longitudinal, self.adapter.inspection_mode)
            self.adapter.close()
            self.adapter = new_adapter
            self._new_timeline()
        self._wake()
        self.publish(force=True)

    def active_faults(self) -> list[dict]:
        return [asdict(fault) for fault in self.sim._faults_at(self.sim.sim_time_sec).values()]

    def inject_fault(self, command: InjectFaultRequest) -> dict:
        try:
            self.sim.inject_live_fault(command.fault_type, command.duration_sec, command.params)
        except ValueError as exc:
            raise ApiError(422, "INVALID_FAULT", str(exc)) from exc
        fault = asdict(self.sim._live_faults[-1])
        self.publish(force=True)
        return {"injected": True, "fault": fault, "active_faults": self.active_faults(), "session_id": self.session_id}

    def record_experiment(self, **kwargs):
        record = self.registry.record_live(self.adapter, self.diagnostics.hardware_profile(), **kwargs)
        if self.sim.is_finished:
            self._recorded = True
        return record

    def _planning(self, frame):
        capture = frame.planning
        return planning_telemetry(frame.record.planning_summary, frame.record.control_summary, self.sim.fault_policy.planner_deadline_ms,
                                  capture.candidate_count if capture else 0, capture.feasible_count if capture else 0)

    def telemetry(self) -> TelemetryMessageV6:
        sim, frame = self.sim, self.adapter.frame()
        record = frame.record
        summary = record.perception_summary
        plan = self._planning(frame)
        params = sim.vehicle_parameters.to_dict()
        age = summary.get("observation_age_sec")
        stale = (age is not None and age > 0.45) or frame.stale_observation
        paused = sim.backend.clock.is_paused and not sim.is_finished
        outcome = "simulator_paused" if paused and record.outcome == "running" else record.outcome
        standstill = outcome == "physical_standstill" or (self.running and outcome == "running" and abs(record.ego_true["speed_mps"]) < 0.15)
        payload = TelemetryPayload(
            scenario_id=sim.scenario.scenario_id, scenario_suite=sim.scenario.suite, scenario_category=sim.scenario.category,
            is_experimental_manifest=self.resolved.experimental_id is not None, experimental_manifest_id=self.resolved.experimental_id,
            seed=sim.seed, execution_policy=sim.execution_policy.value, running=self.running, paused=paused, is_finished=sim.is_finished,
            is_standstill=standstill, speed_multiplier=self.speed_multiplier, outcome=outcome,
            phase07r=_evaluation_telemetry(record, sim._evaluation, sim),
            termination_reason=sim._evaluation.termination_reason if sim._evaluation else ("session_worker_error" if self._worker_failed else sim._pending_termination),
            duration_sec=sim.duration_sec, step_index=record.step_index, total_recorded_frames=len(sim._ticks),
            inspection_mode=self.adapter.inspection_mode,
            real_time_factor=record.sim_time_sec / record.wall_time_sec if record.wall_time_sec else 0.0,
            lighting_preset=sim.scenario.lighting_preset, traffic_light_state=record.traffic_light_state, stop_line_s_m=record.stop_line_s_m,
            vehicle_parameters=params, ego_observed=ego_payload(record.ego_observed), observed_actors=summary.get("observed_actors", []),
            unresolved_image_plane_objects=frame.observation.context.unresolved_image_plane_objects if frame.observation else [],
            ground_truth=GroundTruth(ego_true=ego_payload(record.ego_true), actors_true=list(record.actors)),
            ego_trail_xy=[(f.ego_observed["x_m"], f.ego_observed["y_m"]) for f in sim._recorder._frames[-120:]],
            road_geometry_version=self.reset_generation + 1,
            perception={"contains_ground_truth": summary.get("contains_ground_truth", False), "observation_age_sec": age,
                        "visible_actor_count": summary.get("visible_actor_count", 0), "neural_metrics": summary.get("neural_metrics"),
                        "available_frame_kinds": frame.available_layers, "camera_frame_step": frame.camera_step,
                        "relative_depth_non_metric_warning": DEPTH_WARNING},
            planning=plan, control=control_telemetry(record.control_summary, params, sim.adapter.lateral_controller.name,
                                                     sim.adapter.longitudinal_controller.name),
            safety={"min_clearance_m": sim._min_clearance if sim._min_clearance < float("inf") else None,
                    "collision_count": sim._collision_count, "deadline_misses": sim._deadline_misses,
                    "planner_deadline_misses": self.adapter.planner_deadline_misses,
                    "controller_deadline_misses": self.adapter.controller_deadline_misses,
                    "late_plan_rejections": self.adapter.late_plan_rejections,
                    "valid_plan_availability_pct": self.adapter.valid_plan_availability_pct,
                    "data_freshness_status": "UNAVAILABLE" if age is None else ("STALE" if stale else "FRESH"),
                    "active_faults": self.active_faults()}, recent_events=list(sim._events)[-24:],
        )
        if outcome == "collision":
            validity = "COLLISION"
        elif plan.is_no_metric_planning:
            validity = "NO_METRIC_PLANNING"
        elif plan.is_no_valid_plan:
            validity = "NO_VALID_PLAN"
        elif stale:
            validity = "STALE"
        elif plan.planner_state == "initializing":
            validity = "INITIALIZING"
        elif plan.is_fallback or record.control_summary.get("is_fallback_control"):
            validity = "FALLBACK"
        elif plan.planner_state == "degraded" or (frame.neural and frame.neural.perception_frame.degraded_mode_status.value != "nominal"):
            validity = "DEGRADED"
        else:
            validity = "VALID"
        return self.envelope(payload, source_timestamp_sec=summary.get("source_timestamp_sec"), sim_time_sec=record.sim_time_sec,
                             operating_mode=sim.simulation_mode.value, stale=stale, validity=validity)

    def perception(self, step: int | None, limitations: list[dict]) -> PerceptionInspectionResponse:
        frame = self.adapter.frame(step)
        record, neural = frame.record, frame.neural
        summary = record.perception_summary
        context = frame.observation.context if frame.observation else None
        mode = self.sim.simulation_mode.value
        warnings = list(context.warnings) if context else []
        if neural:
            warnings = list(dict.fromkeys([*warnings, *neural.warnings, *neural.perception_frame.warnings]))
        metrics = summary.get("neural_metrics")
        return PerceptionInspectionResponse(
            session_id=self.session_id, step_index=record.step_index, sim_time_sec=record.sim_time_sec, operating_mode=mode,
            stream_kind=self.stream_kind, contains_ground_truth=summary.get("contains_ground_truth", False),
            observation_age_sec=summary.get("observation_age_sec"), source_timestamp_sec=summary.get("source_timestamp_sec"),
            available_frame_kinds=frame.available_layers,
            unavailable_frame_reasons={kind: self.adapter.unavailable_layer_reason(kind) for kind in FRAME_KINDS if kind not in frame.available_layers},
            relative_depth_non_metric_warning=DEPTH_WARNING, detections_2d=self.adapter.detections(frame),
            bev_objects=summary.get("observed_actors", []), unresolved_image_plane_objects=context.unresolved_image_plane_objects if context else [],
            neural_lane_count=neural.neural_lane_count if neural else 0, neural_road_available=bool(neural and neural.neural_road_available),
            neural_metrics=metrics, warnings=warnings, supported_mode_matrix=SUPPORTED_MODE_MATRIX,
            ground_truth_comparison={"provenance": "SIMULATION_GROUND_TRUTH_EVALUATION_ONLY", "metrics": metrics} if metrics is not None else None,
            active_known_limitations=[entry for entry in limitations if mode in entry.get("affected_modes", [])],
        )

    def planning(self, step: int | None) -> PlanningInspectionResponse:
        frame = self.adapter.frame(step)
        status = self._planning(frame).model_dump(exclude={"selected_trajectory_xy", "candidate_paths_xy"})
        capture = self.adapter.planning_snapshot(frame)
        available = capture is not None and not capture.is_lightweight_summary
        artifacts = json.loads(capture.artifacts) if available else {}
        result = json.loads(capture.result) if available else {}
        unavailable_reason = None
        if capture is None:
            unavailable_reason = "The simulator did not publish a planner artifact for this attempt."
        elif not available:
            unavailable_reason = "Lightweight inspection retained summary counts only for this historical step."
        candidates = artifacts.get("candidates", [])
        for candidate in candidates:
            candidate["is_selected"] = (status["acceptance_status"] in _ACCEPTED_PLANS and
                                        status["selected_candidate_id"] == candidate["candidate_id"])
        decision = artifacts.get("behavior_decision") or {}
        behavior_reasons = list(dict.fromkeys(filter(None, (result.get("behavior_transition_reason"), decision.get("transition_reason")))))
        return PlanningInspectionResponse(
            session_id=self.session_id, step_index=frame.record.step_index, stream_kind=self.stream_kind,
            sim_time_sec=frame.record.sim_time_sec, **status, eligibility_reasons=result.get("eligibility_reasons", []),
            behavior_reasons=behavior_reasons, candidates_available=available, unavailable_reason=unavailable_reason,
            candidates=candidates, predictions=artifacts.get("predictions", []), occupancy_summary=artifacts.get("occupancy_summary"),
        )


class ReplaySession(_Session):
    read_only = True

    def __init__(self, session_id: str, hub: TelemetryHub, timeline: ReplayTimeline) -> None:
        super().__init__(session_id, hub)
        self.timeline = timeline
        self.stream_kind = timeline.playback.stream_kind.value
        self.road_preview = timeline.road_preview

    @property
    def replay_info(self) -> dict:
        return self.timeline.info

    @property
    def running(self) -> bool:
        return self.timeline.playback.is_playing

    def interval(self) -> float:
        playback = self.timeline.playback
        i = playback.cursor
        if i >= playback.frame_count - 1:
            return 0.0
        frames = self.timeline.record.frames
        return (frames[i + 1].sim_time_sec - frames[i].sim_time_sec) / playback.speed_multiplier

    def advance(self) -> None:
        playback = self.timeline.playback
        playback.step_forward()
        if playback.cursor == playback.frame_count - 1:
            playback.pause()

    def pause_after_error(self) -> None:
        self.timeline.playback.pause()

    def close(self) -> None:
        super().close()
        with self.lock:
            self.timeline.close()

    def control(self, command: ReplayControlRequest) -> None:
        self.timeline.control(command)
        self._wake()
        self.publish(force=True)

    def _planning(self, frame):
        deadline = self.timeline.record.metadata.model_revisions.get("phase06_planner_deadline_ms", "40")
        if self.stream_kind == ReplayStreamKind.PASSIVE_REAL_WORLD_REPLAY.value:
            return planning_telemetry({"planner_state": "no_metric_planning"}, {}, float(deadline), 0, 0)
        return planning_telemetry(frame.planning_summary, frame.control_summary, float(deadline),
                                  len(frame.planning_summary.get("candidate_paths_xy", [])), 0)

    def telemetry(self) -> TelemetryMessageV6:
        timeline, playback = self.timeline, self.timeline.playback
        index = playback.cursor
        frame, meta = playback.current_frame(), timeline.record.metadata
        passive = playback.stream_kind is ReplayStreamKind.PASSIVE_REAL_WORLD_REPLAY
        summary = frame.perception_summary
        age = summary.get("observation_age_sec")
        finished = index == playback.frame_count - 1
        outcome = timeline.record.outcome if finished else frame.outcome
        experimental_id = meta.model_revisions.get("phase06_experimental_manifest_id")
        collision_count, deadline_misses, faults = timeline.counters(index)
        payload = TelemetryPayload(
            scenario_id=meta.scenario_id, scenario_suite=meta.scenario_suite, scenario_category=meta.scenario_category,
            is_experimental_manifest=experimental_id is not None, experimental_manifest_id=experimental_id,
            seed=meta.seed, execution_policy=meta.execution_policy, running=self.running, paused=not self.running, is_finished=finished,
            is_standstill=not passive and (outcome == "physical_standstill" or (self.running and outcome == "running" and abs(frame.ego_true["speed_mps"]) < 0.15)),
            speed_multiplier=playback.speed_multiplier, outcome=outcome,
            phase07r=None if passive else _evaluation_telemetry(frame, recorded=timeline.record.evaluation_summary.get("phase07r")),
            termination_reason=timeline.record.termination_reason if finished else None,
            duration_sec=timeline.record.frames[-1].sim_time_sec - timeline.record.frames[0].sim_time_sec,
            step_index=frame.step_index, total_recorded_frames=playback.frame_count,
            real_time_factor=frame.sim_time_sec / frame.wall_time_sec if frame.wall_time_sec else 0.0,
            lighting_preset=meta.scenario_manifest.get("lighting_preset", "unknown"), traffic_light_state=frame.traffic_light_state,
            stop_line_s_m=frame.stop_line_s_m, vehicle_parameters=meta.vehicle_parameters, ego_observed=ego_payload(frame.ego_observed),
            observed_actors=summary.get("observed_actors", []), unresolved_image_plane_objects=summary.get("unresolved_image_plane_objects", []),
            ground_truth=None if passive else GroundTruth(ego_true=ego_payload(frame.ego_true), actors_true=list(frame.actors)),
            ego_trail_xy=[(f.ego_observed["x_m"], f.ego_observed["y_m"]) for f in timeline.record.frames[max(0, index - 119):index + 1]],
            road_geometry_version=1,
            perception={"contains_ground_truth": bool(summary.get("contains_ground_truth")) and not passive, "observation_age_sec": age,
                        "visible_actor_count": summary.get("visible_actor_count", 0), "neural_metrics": summary.get("neural_metrics"),
                        "available_frame_kinds": timeline.available_layers, "camera_frame_step": frame.step_index,
                        "relative_depth_non_metric_warning": DEPTH_WARNING},
            planning=self._planning(frame), control=control_telemetry({} if passive else frame.control_summary,
                        meta.vehicle_parameters, meta.primary_lateral_controller, meta.primary_longitudinal_controller),
            safety={"min_clearance_m": timeline.record.evaluation_summary.get("min_clearance_m") if finished else None,
                    "collision_count": collision_count, "deadline_misses": deadline_misses, "active_faults": faults,
                    "data_freshness_status": "UNAVAILABLE" if age is None else ("STALE" if age > 0.45 else "FRESH")},
            recent_events=timeline.recent_events(index),
        )
        return self.envelope(payload, source_timestamp_sec=summary.get("source_timestamp_sec"), sim_time_sec=frame.sim_time_sec,
                             operating_mode=meta.simulation_mode, stale=age is not None and age > 0.45, validity="READ_ONLY_REPLAY")

    def perception(self, step: int | None, limitations: list[dict]) -> PerceptionInspectionResponse:
        timeline = self.timeline
        frame = timeline.record.frames[timeline.index(step)]
        summary = frame.perception_summary
        mode = timeline.record.metadata.simulation_mode
        return PerceptionInspectionResponse(
            session_id=self.session_id, step_index=frame.step_index, sim_time_sec=frame.sim_time_sec, operating_mode=mode,
            stream_kind=self.stream_kind, contains_ground_truth=bool(summary.get("contains_ground_truth")) and
            self.stream_kind != ReplayStreamKind.PASSIVE_REAL_WORLD_REPLAY.value,
            observation_age_sec=summary.get("observation_age_sec"), source_timestamp_sec=summary.get("source_timestamp_sec"),
            available_frame_kinds=timeline.available_layers, unavailable_frame_reasons={kind: timeline.unavailable_reason(kind)
                         for kind in FRAME_KINDS if kind not in timeline.available_layers}, relative_depth_non_metric_warning=DEPTH_WARNING,
            detections_2d=[], bev_objects=summary.get("observed_actors", []),
            unresolved_image_plane_objects=summary.get("unresolved_image_plane_objects", []),
            neural_lane_count=0, neural_road_available=False, neural_metrics=summary.get("neural_metrics"),
            warnings=["Replay v5.0.0 did not store per-frame neural inspection layers."], supported_mode_matrix=SUPPORTED_MODE_MATRIX,
            ground_truth_comparison=None, active_known_limitations=[entry for entry in limitations if mode in entry.get("affected_modes", [])],
        )

    def planning(self, step: int | None) -> PlanningInspectionResponse:
        frame = self.timeline.record.frames[self.timeline.index(step)]
        plan = self._planning(frame).model_dump(exclude={"selected_trajectory_xy", "candidate_paths_xy"})
        return PlanningInspectionResponse(session_id=self.session_id, step_index=frame.step_index, sim_time_sec=frame.sim_time_sec,
                                          stream_kind=self.stream_kind, **plan, eligibility_reasons=[], behavior_reasons=[],
                                          candidates_available=False, unavailable_reason=REPLAY_CANDIDATES_UNAVAILABLE,
                                          candidates=[], predictions=[], occupancy_summary=None)


class SessionManager:
    def __init__(self, registry: ExperimentRegistry, replays: ReplayService, diagnostics: Diagnostics,
                 neural: NeuralSingleton, *, queue_capacity: int = 16) -> None:
        self.registry, self.replays, self.diagnostics, self.neural = registry, replays, diagnostics, neural
        self.hub = TelemetryHub(queue_capacity)
        self._lock = Lock()
        self._sessions: dict[str, SimulationSession | ReplaySession] = {}

    def get(self, session_id: str) -> SimulationSession | ReplaySession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise ApiError(404, "SESSION_NOT_FOUND", "No session has that ID.")
        return session

    def _put(self, session: SimulationSession | ReplaySession) -> SessionStateResponse:
        state = session.state()
        with self._lock:
            self._sessions[session.session_id] = session
        return state

    def create(self, request: CreateSessionRequest, *, session_id: str | None = None) -> SessionStateResponse:
        session = SimulationSession(session_id or uuid4().hex, self.hub, request, resolve_scenario(request),
                                    self.registry, self.diagnostics, self.neural)
        with session.lock:
            result = self._put(session)
            session._wake()
        return result

    def bootstrap(self) -> None:
        self.create(CreateSessionRequest(scenario_id=DEFAULT_SCENARIO), session_id="default")

    def list(self) -> list[SessionSummary]:
        with self._lock:
            sessions = list(self._sessions.values())
        rows = []
        for session in sessions:
            with session.lock:
                if not session.closed:
                    rows.append(session.summary())
        return rows

    def delete(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            raise ApiError(404, "SESSION_NOT_FOUND", "No session has that ID.")
        session.close()

    def close(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.close()

    def control(self, session_id: str, command: SessionControlRequest) -> SessionStateResponse:
        session = _require_writable(self.get(session_id))
        with session.lock:
            session.require_open()
            session.control(command)
            return session.state()

    def inject_fault(self, session_id: str, command: InjectFaultRequest) -> dict:
        session = _require_writable(self.get(session_id))
        with session.lock:
            session.require_open()
            return session.inject_fault(command)

    def clear_faults(self, session_id: str) -> None:
        session = _require_writable(self.get(session_id))
        with session.lock:
            session.require_open()
            session.sim.clear_live_faults()
            session.publish(force=True)

    def save_replay_from_session(self, session_id: str, filename: str | None, *,
                                 include_phase07_metadata: bool = False) -> dict:
        session = _require_writable(self.get(session_id))
        self.replays.validate_filename(filename)
        with session.lock:
            session.require_open()
            record = session.adapter.export_replay()
            if include_phase07_metadata:
                record = replace(record, performance_summary={**record.performance_summary, "phase07": {
                    "schema_version": "7.0.0",
                    "inspection_profile_at_export": session.adapter.inspection_mode,
                }}, integrity_sha256="")
                record = replace(record, integrity_sha256=record.compute_integrity_sha256())
            replay_id = self.replays.save(filename, record)
            experiment_id = None
            try:
                experiment_id = session.record_experiment(replay_id=replay_id, record=record).experiment_id
            except (sqlite3.Error, ApiError):
                _LOG.exception("Replay %s was stored without an experiment link", replay_id)
        return {"saved": True, "replay_id": replay_id, "integrity_sha256": record.integrity_sha256,
                "frame_count": len(record.frames), "experiment_id": experiment_id}

    def load_replay_session(self, replay_id: str) -> SessionStateResponse:
        timeline = self.replays.load(replay_id)
        try:
            return self._put(ReplaySession(uuid4().hex, self.hub, timeline))
        except (ValueError, TypeError, KeyError) as exc:
            raise ApiError(422, "REPLAY_INTEGRITY_FAILED", "The replay summaries failed schema verification.") from exc

    def replay_control(self, session_id: str, command: ReplayControlRequest) -> SessionStateResponse:
        session = self.get(session_id)
        if not isinstance(session, ReplaySession):
            raise ApiError(409, "LIVE_SESSION", "Playback controls require a replay session.")
        with session.lock:
            session.require_open()
            session.control(command)
            return session.state()

    def record_experiment(self, session_id: str, notes: str | None):
        session = _require_writable(self.get(session_id))
        with session.lock:
            session.require_open()
            return session.record_experiment(notes=notes)

    def session_timings(self) -> SessionTimings:
        with self._lock:
            sessions = list(self._sessions.values())
        paused_timings = None
        for session in reversed(sessions):
            if not isinstance(session, SimulationSession):
                continue
            with session.lock:
                if session.closed:
                    continue
                running = session.running
                if not running and paused_timings is not None:
                    continue
                sim = session.sim
                snapshot = session.adapter.frame().record
                stats = {name + "_ms": timings(values[-600:]) for name, values in sim._timings.items()}
                current = SessionTimings(session_id=session.session_id, **stats, deadline_misses=sim._deadline_misses,
                                         observation_age_sec=snapshot.perception_summary.get("observation_age_sec"),
                                         inspection_mode=session.adapter.inspection_mode,
                                         physics_steps_per_sec=snapshot.step_index / snapshot.wall_time_sec if snapshot.wall_time_sec else None,
                                         rtf=snapshot.sim_time_sec / snapshot.wall_time_sec if snapshot.wall_time_sec else None)
                if running:
                    return current
                paused_timings = current
        if paused_timings is not None:
            return paused_timings
        return SessionTimings(session_id=None, sensor_ms=timings([]), perception_ms=timings([]), planner_ms=timings([]),
                              controller_ms=timings([]), rtf=None, deadline_misses=0, observation_age_sec=None)
