"""Validate Phase 04 plans before issuing bounded simulation-only commands."""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields, replace
from decimal import Decimal
from enum import Enum
from math import inf, nextafter
from time import perf_counter, perf_counter_ns

from simulation.controllers import (
    LateralController,
    LongitudinalController,
    PIDSpeedController,
    StanleyController,
    extract_target_speed_and_stop,
)
from src.contracts.planning import (
    PLANNING_PROVENANCE_STAMP,
    PLANNING_SCHEMA_VERSION,
    BehaviorState,
    CollisionCheckResult,
    OperatingMode,
    PlanningResult,
    TrajectoryCandidate,
    TrajectoryPoint,
    _require_nonneg_int,
)
from src.contracts.simulation import (
    ObservedEgoState,
    SimControlCommand,
    SimVehicleState,
    VehicleParameters,
    _finite,
    _finite_fields,
    _require_bool,
)
from src.contracts.spatial import VEHICLE_COORDINATE_FRAME

_LOG = logging.getLogger(__name__)
_POINT_FIELDS = tuple(field.name for field in fields(TrajectoryPoint))
_STANLEY_PREVIEW_KNOTS = 2


class RealWorldReplayContainmentError(ValueError):
    """The plan did not originate in the simulation planning contract."""


class PlanValidationError(ValueError):
    """The plan is inconsistent or cannot be used by this simulation."""


class PlanAcceptanceStatus(str, Enum):
    ACCEPTED_NEW_PLAN = "accepted_new_plan"
    ACCEPTED_FALLBACK_STOP_PLAN = "accepted_fallback_stop_plan"
    RETAINED_PREVIOUS_PLAN = "retained_previous_plan"
    REJECTED_EXPIRED_PLAN = "rejected_expired_plan"
    REJECTED_LATE_PLAN = "rejected_late_plan"
    NO_VALID_PLAN_FALLBACK_BRAKE = "no_valid_plan_fallback_brake"
    NO_METRIC_PLANNING_FALLBACK_BRAKE = "no_metric_planning_fallback_brake"
    CONTROLLER_FAULT_FALLBACK = "controller_fault_fallback"


@dataclass(frozen=True)
class SimulatorFaultPolicy:
    max_plan_age_sec: float = 0.60
    fallback_brake_decel_mps2: float = -4.0
    emergency_brake_decel_mps2: float = -5.5
    enforce_planner_deadline: bool = False
    planner_deadline_ms: float = 40.0
    controller_deadline_ms: float = 5.0
    controller_exception_action: str = "emergency_brake"
    terminate_on_no_plan: bool = False
    terminate_on_deadline: bool = False
    velocity_estimator_mode: str = "raw_finite_diff"
    startup_warmup_frames: int = 0
    noise_aware_min_samples: int = 3
    noise_aware_max_vel_std_mps: float = 1.5

    def __post_init__(self) -> None:
        _finite_fields(self, "max_plan_age_sec", "noise_aware_max_vel_std_mps", min_val=0.0)
        _finite_fields(self, "planner_deadline_ms", "controller_deadline_ms", positive=True)
        _finite_fields(self, "fallback_brake_decel_mps2", "emergency_brake_decel_mps2", max_val=0.0)
        for name in ("enforce_planner_deadline", "terminate_on_no_plan", "terminate_on_deadline"):
            _require_bool(name, getattr(self, name))
        if self.controller_exception_action not in ("emergency_brake", "coast"):
            raise ValueError("controller_exception_action must be emergency_brake or coast")
        if self.velocity_estimator_mode not in ("raw_finite_diff", "startup_warmup", "noise_aware_regression"):
            raise ValueError("unsupported velocity_estimator_mode")
        _require_nonneg_int("startup_warmup_frames", self.startup_warmup_frames)
        if not 3 <= _require_nonneg_int("noise_aware_min_samples", self.noise_aware_min_samples) <= 6:
            raise ValueError("noise_aware_min_samples must be between 3 and 6")


@dataclass(frozen=True)
class AdapterControlStep:
    command: SimControlCommand
    status: PlanAcceptanceStatus
    plan_age_sec: float | None
    target_speed_mps: float
    cross_track_error_m: float
    heading_error_rad: float
    speed_error_mps: float
    compute_latency_ms: float
    controller_deadline_missed: bool
    late_plan_discarded: bool
    reason: str


class PlannerControlAdapter:
    """Own the last executable plan and enforce its run scope and simulated lifetime."""

    def __init__(
        self,
        lateral_controller: LateralController | None = None,
        longitudinal_controller: LongitudinalController | None = None,
        *,
        vehicle_params: VehicleParameters | None = None,
        policy: SimulatorFaultPolicy | None = None,
    ) -> None:
        self.vehicle_params = vehicle_params or (lateral_controller.vehicle_params if lateral_controller else VehicleParameters())
        self.lateral_controller = lateral_controller or StanleyController(vehicle_params=self.vehicle_params)
        self.longitudinal_controller = longitudinal_controller or PIDSpeedController(vehicle_params=self.vehicle_params)
        self.policy = policy or SimulatorFaultPolicy()
        self.reset()

    @property
    def active_plan(self) -> PlanningResult | None:
        return self._active_plan

    def reset(self) -> None:
        self.lateral_controller.reset()
        self.longitudinal_controller.reset()
        self._run_key: tuple[str, str] | None = None
        self._active_plan: PlanningResult | None = None
        self._previous_step: AdapterControlStep | None = None
        self._previous_command_expires_sec: Decimal | None = None
        self._decision_time: float | None = None
        self._status = PlanAcceptanceStatus.NO_VALID_PLAN_FALLBACK_BRAKE
        self._reason = "awaiting_first_plan"
        self.last_publication_check_ns: int | None = None

    def _use_run(self, simulation_run_id: str, scenario_id: str) -> None:
        run_key = (simulation_run_id, scenario_id)
        if self._run_key != run_key:
            if self._run_key is not None:
                self.reset()
            self._run_key = run_key

    def _record_decision(
        self, status: PlanAcceptanceStatus, reason: str, sim_time_sec: float,
    ) -> tuple[PlanAcceptanceStatus, str]:
        self._status, self._reason, self._decision_time = status, reason, sim_time_sec
        return status, reason

    def _plan_expiry(self, plan: PlanningResult) -> Decimal:
        assert plan.selected_candidate is not None
        lifetime = min(self.policy.max_plan_age_sec, plan.selected_candidate.points[-1].t_sec)
        return Decimal(str(plan.source_timestamp_sec)) + Decimal(str(lifetime))

    def _usable_at(self, plan: PlanningResult, now: float) -> bool:
        return plan.source_timestamp_sec <= now and Decimal(str(now)) <= self._plan_expiry(plan)

    def note_missing_plan(
        self, *, sim_time_sec: float, simulation_run_id: str, scenario_id: str, reason: str,
    ) -> tuple[PlanAcceptanceStatus, str]:
        """Handle a dropped or null publication without refreshing the retained plan."""
        now = _finite("sim_time_sec", sim_time_sec, min_val=0.0)
        self._use_run(simulation_run_id, scenario_id)
        retained = self._active_plan is not None and self._usable_at(self._active_plan, now)
        status = PlanAcceptanceStatus.RETAINED_PREVIOUS_PLAN if retained else PlanAcceptanceStatus.NO_VALID_PLAN_FALLBACK_BRAKE
        if not retained:
            self._active_plan = None
        return self._record_decision(status, reason, now)

    def validate_and_ingest_plan(
        self, result: PlanningResult, *, sim_time_sec: float, simulation_run_id: str, scenario_id: str,
        compute_latency_ms: float | None = None,
        attempt_started_ns: int | None = None,
    ) -> tuple[PlanAcceptanceStatus, str]:
        if not isinstance(result, PlanningResult):
            raise PlanValidationError("expected a Phase 04 PlanningResult")
        if (
            result.operating_mode not in (OperatingMode.SIM_ORACLE, OperatingMode.SIM_PERCEPTION)
            or result.research_provenance != PLANNING_PROVENANCE_STAMP
            or getattr(result, "provenance", PLANNING_PROVENANCE_STAMP) != PLANNING_PROVENANCE_STAMP
            or getattr(result, "is_real_world_footage", False)
            or getattr(result, "simulation_only", True) is not True
            or result.schema_version != PLANNING_SCHEMA_VERSION
        ):
            raise RealWorldReplayContainmentError("only simulation-origin Phase 04 plans may reach control")
        if (result.simulation_run_id, result.scenario_id) != (simulation_run_id, scenario_id):
            raise PlanValidationError("plan belongs to a different simulation run or scenario")
        # Phase 04 results have an implicit frame, enforced on the input by the planner gate.
        if getattr(result, "coordinate_frame", VEHICLE_COORDINATE_FRAME) != VEHICLE_COORDINATE_FRAME:
            raise PlanValidationError("unexpected plan coordinate frame")

        candidate = result.selected_candidate
        null_state = result.planner_state in (BehaviorState.NO_VALID_PLAN, BehaviorState.NO_METRIC_PLANNING)
        if not isinstance(result.planner_state, BehaviorState) or null_state != (candidate is None):
            raise PlanValidationError("planner state and selected trajectory disagree")
        try:
            now = _finite("sim_time_sec", sim_time_sec, min_val=0.0)
            _finite("plan source timestamp", result.source_timestamp_sec, min_val=0.0, max_val=now)
            latency = _finite("planning_latency_ms", result.planning_latency_ms, min_val=0.0)
            if compute_latency_ms is not None:
                latency = max(latency, _finite("compute_latency_ms", compute_latency_ms, min_val=0.0))
            if candidate is not None:
                if (not isinstance(candidate, TrajectoryCandidate) or not candidate.points
                        or candidate.is_feasible is not True or candidate.geometric_valid is not True
                        or candidate.dynamic_feasible is not True or candidate.constraint_violations
                        or candidate.rejection_reasons or not isinstance(candidate.collision_eval, CollisionCheckResult)
                        or candidate.collision_eval.collision_free is not True):
                    raise ValueError("selected trajectory must be feasible and collision-free")
                previous_time = -1.0
                for point in candidate.points:
                    if not isinstance(point, TrajectoryPoint):
                        raise ValueError("invalid trajectory point type")
                    for name in _POINT_FIELDS:
                        _finite(name, getattr(point, name))
                    if point.t_sec <= previous_time or point.t_sec < 0.0 or point.speed_mps < -1e-6:
                        raise ValueError("trajectory requires increasing times and nonnegative speed")
                    previous_time = point.t_sec
        except ValueError as exc:
            raise PlanValidationError(str(exc)) from exc

        self._use_run(simulation_run_id, scenario_id)
        no_metric = result.planner_state == BehaviorState.NO_METRIC_PLANNING
        if no_metric:
            # Revoked metric eligibility invalidates even previously checked trajectories.
            self._active_plan = None
        deadline_warning = any(
            isinstance(warning, str) and warning.partition(":")[0] == "deadline_exceeded" for warning in result.warnings
        )
        self.last_publication_check_ns = None
        if result.fallback_reason == "deadline_overrun_fail_closed" or self._publication_late(
            attempt_started_ns, latency, deadline_warning,
        ):
            return self._record_decision(PlanAcceptanceStatus.REJECTED_LATE_PLAN, "planner_deadline_exceeded", now)
        if no_metric:
            return self._record_decision(
                PlanAcceptanceStatus.NO_METRIC_PLANNING_FALLBACK_BRAKE, result.fallback_reason or "no_metric_planning", now,
            )
        if result.planner_state == BehaviorState.NO_VALID_PLAN:
            return self.note_missing_plan(
                sim_time_sec=now, simulation_run_id=simulation_run_id, scenario_id=scenario_id,
                reason=result.fallback_reason or "no_valid_plan",
            )
        if not self._usable_at(result, now):
            return self._record_decision(PlanAcceptanceStatus.REJECTED_EXPIRED_PLAN, "incoming_plan_expired", now)
        if self._active_plan is not None and result.source_timestamp_sec < self._active_plan.source_timestamp_sec:
            raise PlanValidationError("incoming plan predates the active plan")

        assert candidate is not None
        if self._publication_late(attempt_started_ns, latency):
            return self._record_decision(PlanAcceptanceStatus.REJECTED_LATE_PLAN, "planner_publication_deadline_exceeded", now)
        self._active_plan = result
        status = PlanAcceptanceStatus.ACCEPTED_FALLBACK_STOP_PLAN if candidate.is_fallback else PlanAcceptanceStatus.ACCEPTED_NEW_PLAN
        return self._record_decision(status, result.fallback_reason or status.value, now)

    def _publication_late(self, started_ns: int | None, latency_ms: float, deadline_warning: bool = False) -> bool:
        if started_ns is not None:
            self.last_publication_check_ns = perf_counter_ns()
        if not self.policy.enforce_planner_deadline:
            return False
        over_budget = started_ns is not None and (
            self.last_publication_check_ns - started_ns > round(self.policy.planner_deadline_ms * 1_000_000)
        )
        return bool(over_budget or latency_ms > self.policy.planner_deadline_ms or deadline_warning)

    def compute_control(
        self, ego_state: ObservedEgoState | SimVehicleState, *, sim_time_sec: float, dt_sec: float,
        simulation_run_id: str, scenario_id: str, force_controller_exception: bool = False,
        hold_previous_command: bool = False,
    ) -> AdapterControlStep:
        now = _finite("sim_time_sec", sim_time_sec, min_val=0.0)
        dt = _finite("dt_sec", dt_sec, positive=True)
        started = perf_counter()
        self._use_run(simulation_run_id, scenario_id)
        plan = self._active_plan
        age = round(now - plan.source_timestamp_sec, 9) if plan is not None else None
        status, reason = self._status, self._reason
        decision_on_tick = self._decision_time == now
        late = decision_on_tick and status == PlanAcceptanceStatus.REJECTED_LATE_PLAN
        if plan is not None and not self._usable_at(plan, now):
            self._active_plan = plan = None
            if not decision_on_tick:
                status, reason = self._record_decision(
                    PlanAcceptanceStatus.NO_VALID_PLAN_FALLBACK_BRAKE, "retained_plan_expired", now,
                )

        previous = self._previous_step
        target_speed, accel, steer, cte, heading = 0.0, 0.0, 0.0, 0.0, 0.0
        speed_error = -ego_state.speed_mps
        fallback, source, expires = True, None, None
        name = "fallback_emergency_brake"
        try:
            if force_controller_exception:
                raise RuntimeError("injected controller exception")
            if plan is None:
                accel = self.policy.fallback_brake_decel_mps2 if ego_state.speed_mps > 0.0 else 0.0
                if not decision_on_tick and status not in (
                    PlanAcceptanceStatus.NO_METRIC_PLANNING_FALLBACK_BRAKE,
                    PlanAcceptanceStatus.NO_VALID_PLAN_FALLBACK_BRAKE,
                ):
                    status = PlanAcceptanceStatus.NO_VALID_PLAN_FALLBACK_BRAKE
            elif (
                hold_previous_command and previous is not None
                and (self._previous_command_expires_sec is None or Decimal(str(now)) <= self._previous_command_expires_sec)
                and (not plan.selected_candidate.is_fallback or previous.command.is_fallback_control)
            ):
                held = previous.command
                target_speed, accel, steer = previous.target_speed_mps, held.target_accel_mps2, held.target_steering_rad
                cte, heading = previous.cross_track_error_m, previous.heading_error_rad
                speed_error = target_speed - ego_state.speed_mps
                name, fallback, source = held.controller_name, held.is_fallback_control, held.source_plan_timestamp_sec
                expires = self._previous_command_expires_sec
                reason = "controller_delay_held_previous_command"
            else:
                assert plan.selected_candidate is not None and age is not None
                if previous is not None and previous.command.source_plan_timestamp_sec is None:
                    self.lateral_controller.reset()
                    self.longitudinal_controller.reset()
                candidate = plan.selected_candidate
                points = candidate.points
                lateral_reference = points
                if (isinstance(self.lateral_controller, StanleyController) and not candidate.is_fallback
                        and len(points) > _STANLEY_PREVIEW_KNOTS + 1 and points[_STANLEY_PREVIEW_KNOTS].speed_mps > 0.15):
                    # The ego-anchored knots mask the lane correction at each replan.
                    lateral_reference = points[_STANLEY_PREVIEW_KNOTS:]
                lateral = self.lateral_controller.compute(ego_state, lateral_reference, dt)
                target_speed, feedforward_accel, stop_distance = extract_target_speed_and_stop(ego_state, points, age)
                hold_speed = getattr(getattr(self.longitudinal_controller, "config", None), "stop_hold_speed_mps", 0.0)
                launching = (
                    not candidate.is_fallback and stop_distance is None and len(points) > 1
                    and max(ego_state.speed_mps, target_speed) <= hold_speed
                    and points[1].speed_mps > points[0].speed_mps and feedforward_accel >= 0.0
                )
                if launching:
                    # Let a validated departure leave the hold deadband while keeping its acceleration envelope.
                    target_speed = nextafter(hold_speed, inf)
                longitudinal = self.longitudinal_controller.compute(
                    ego_state, target_speed, dt, stop_distance_m=stop_distance, reference_accel_mps2=feedforward_accel,
                )
                accel = _finite("controller acceleration", longitudinal.accel_mps2)
                if launching:
                    accel = min(accel, feedforward_accel)
                steer = _finite("controller steering", lateral.steering_rad)
                target_speed = _finite("target_speed_mps", longitudinal.target_speed_mps, min_val=0.0)
                cte = _finite("cross_track_error_m", lateral.cross_track_error_m)
                heading = _finite("heading_error_rad", lateral.heading_error_rad)
                speed_error = _finite("speed_error_mps", longitudinal.speed_error_mps)
                fallback, source = candidate.is_fallback, plan.source_timestamp_sec
                expires = self._plan_expiry(plan)
                name = f"{self.lateral_controller.name}+{self.longitudinal_controller.name}"
        except Exception as exc:
            status, reason = PlanAcceptanceStatus.CONTROLLER_FAULT_FALLBACK, f"{type(exc).__name__}: {exc}"
            if previous is None or previous.status != status:
                _LOG.warning("Simulated controller fault: %s", reason)
            target_speed, steer, cte, heading, speed_error = 0.0, 0.0, 0.0, 0.0, -ego_state.speed_mps
            source, expires, fallback = None, None, True
            if self.policy.controller_exception_action == "emergency_brake":
                accel = self.policy.emergency_brake_decel_mps2 if ego_state.speed_mps > 0.0 else 0.0
            else:
                accel, name = 0.0, "fallback_coast"

        params = self.vehicle_params
        command = SimControlCommand(
            target_accel_mps2=min(params.max_accel_mps2, max(-params.max_decel_mps2, accel)),
            target_steering_rad=min(params.max_steer_rad, max(-params.max_steer_rad, steer)),
            timestamp_sec=now, source_plan_timestamp_sec=source, controller_name=name,
            simulation_run_id=simulation_run_id, scenario_id=scenario_id, is_fallback_control=fallback,
            simulation_only=True,
        )
        latency = (perf_counter() - started) * 1000.0
        step = AdapterControlStep(command, status, age, target_speed, cte, heading, speed_error, latency,
                                  latency > self.policy.controller_deadline_ms, late, reason)
        self._previous_step, self._previous_command_expires_sec = step, expires
        return step
