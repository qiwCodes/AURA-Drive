"""Explicit fallback & recovery management (Workstream H)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.contracts.planning import (
    BehaviorState,
    RouteIntent,
    SimEgoState,
    TrajectoryCandidate,
    VehicleDimensions,
)
from src.planning.behavior import BehaviorDecision
from src.planning.feasibility_and_collision import CandidateEvaluator, DeadlineBudget
from src.planning.occupancy import OccupancyGrid2D
from src.planning.reference_path import ReferencePath
from src.planning.trajectory_generator import LatticeTrajectoryGenerator
from src.prediction.motion_models import PredictedObjectTrajectory


@dataclass(frozen=True)
class FallbackConfig:
    deadline_ms: float = 40.0
    fallback_decel_mps2: float = 4.0
    min_fallback_clearance_m: float = 0.10
    terminate_if_fallback_infeasible: bool = True
    enforce_wallclock_deadline: bool = True


@dataclass(frozen=True)
class FallbackOutcome:
    planner_state: BehaviorState
    selected_candidate: TrajectoryCandidate | None
    fallback_active: bool
    fallback_reason: str
    terminate_scenario_recommended: bool
    evaluated_fallback_candidate: TrajectoryCandidate | None = None


class FallbackManager:
    """Evaluates fallback stop/hold candidates and exposes infeasible-fallback termination cleanly."""

    def __init__(self, config: FallbackConfig | None = None) -> None:
        self.config = config or FallbackConfig()
        self.history: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.history.clear()

    def record(self, frame_id: int, timestamp_sec: float, reason: str, state: BehaviorState, feasible: bool) -> None:
        self.history.append(
            {
                "frame_id": frame_id,
                "timestamp_sec": round(float(timestamp_sec), 3),
                "fallback_reason": reason,
                "resulting_state": state.value,
                "fallback_candidate_feasible": feasible,
            }
        )

    def resolve_fallback(
        self,
        *,
        frame_id: int,
        timestamp_sec: float,
        reason: str,
        ego: SimEgoState | None,
        route: RouteIntent | None,
        ref_path: ReferencePath | None,
        vehicle: VehicleDimensions,
        occupancy_grid: OccupancyGrid2D | None,
        predictions: Sequence[PredictedObjectTrajectory],
        behavior: BehaviorDecision,
        generator: LatticeTrajectoryGenerator,
        evaluator: CandidateEvaluator,
        ttc_pair: tuple[float | None, str] | None = None,
        deadline_budget: DeadlineBudget | None = None,
    ) -> FallbackOutcome:
        if occupancy_grid is None and ego is not None and ego.speed_mps > 0.35:
            reason = f"{reason};missing_occupancy_for_moving_fallback"
        if ego is None or route is None or ref_path is None or (occupancy_grid is None and ego.speed_mps > 0.35):
            self.record(frame_id, timestamp_sec, reason, BehaviorState.NO_VALID_PLAN, False)
            return FallbackOutcome(
                planner_state=BehaviorState.NO_VALID_PLAN,
                selected_candidate=None,
                fallback_active=True,
                fallback_reason=reason,
                terminate_scenario_recommended=True,
            )

        raw_fb = generator.generate_fallback_stop(ego, ref_path, decel_mps2=self.config.fallback_decel_mps2)
        eval_fb = evaluator.evaluate_candidate(
            raw_fb,
            ego=ego,
            route=route,
            vehicle=vehicle,
            occupancy_grid=occupancy_grid,
            predictions=predictions,
            behavior=behavior,
            ttc_pair=ttc_pair,
            raster_clearance_margin_m=self.config.min_fallback_clearance_m,
            deadline_budget=deadline_budget,
        )

        reasons = list(eval_fb.rejection_reasons)
        if not eval_fb.points or eval_fb.points[-1].speed_mps > 0.15:
            reasons.append("terminal_stop_not_reached")
        if eval_fb.collision_eval.min_clearance_m < self.config.min_fallback_clearance_m:
            reasons.append("insufficient_fallback_clearance")
        if occupancy_grid is None and any(point.speed_mps > 1e-6 for point in eval_fb.points):
            reasons.append("missing_occupancy_for_moving_fallback")
        if eval_fb.is_feasible and not reasons:
            st = BehaviorState.HOLD if ego.speed_mps <= 0.35 else BehaviorState.STOP_CANDIDATE
            self.record(frame_id, timestamp_sec, reason, st, True)
            return FallbackOutcome(
                planner_state=st,
                selected_candidate=eval_fb,
                fallback_active=True,
                fallback_reason=reason,
                terminate_scenario_recommended=False,
                evaluated_fallback_candidate=eval_fb,
            )

        # Fallback itself is infeasible -> expose NO_VALID_PLAN and recommend pausing/terminating scenario!
        full_reason = f"{reason};fallback_candidate_infeasible:{','.join(reasons)}"
        self.record(frame_id, timestamp_sec, full_reason, BehaviorState.NO_VALID_PLAN, False)
        return FallbackOutcome(
            planner_state=BehaviorState.NO_VALID_PLAN,
            selected_candidate=None,
            fallback_active=True,
            fallback_reason=full_reason,
            terminate_scenario_recommended=True,
            evaluated_fallback_candidate=eval_fb,
        )
