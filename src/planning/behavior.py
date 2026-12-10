"""Deterministic explainable 10-state behavior planner with hysteresis & recovery (Workstream E)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.contracts.perception import _JsonContract
from src.contracts.planning import (
    BehaviorState,
    PlanningSceneContext,
    SimObstacleObservation,
    SpatialEvidenceState,
)
from src.planning.occupancy import OccupancyGrid2D
from src.planning.reference_path import ReferencePath
from src.safety.eligibility import _MOTION_COMPONENTS, EligibilityDecision


@dataclass(frozen=True)
class BehaviorConfig:
    min_state_dwell_steps: int = 2
    recovery_clean_frames_required: int = 3
    lead_follow_range_m: float = 34.0
    lead_lateral_band_m: float = 1.9
    desired_time_headway_sec: float = 1.8
    min_standstill_gap_m: float = 5.0
    slowdown_clearance_m: float = 14.0
    stop_trigger_gap_m: float = 7.5
    hold_speed_threshold_mps: float = 0.35
    unknown_ahead_slowdown_margin_m: float = 8.0
    recovery_speed_cap_mps: float = 6.0
    comfort_decel_mps2: float = 2.5


@dataclass(frozen=True)
class BehaviorDecision(_JsonContract):
    state: BehaviorState
    previous_state: BehaviorState
    target_speed_mps: float
    desired_gap_m: float
    lead_object_id: str | None
    lead_distance_m: float | None
    lead_speed_mps: float | None
    stop_distance_s_m: float | None
    transition_reason: str
    required_evidence: dict[str, Any] = field(default_factory=dict)
    recovery_clean_streak: int = 0
    dwell_steps: int = 0
    oscillation_flag: bool = False


_FAULT_OR_RESTRICTED_STATES = frozenset(
    {
        BehaviorState.NO_VALID_PLAN,
        BehaviorState.NO_METRIC_PLANNING,
        BehaviorState.DEGRADED,
    }
)

_SourceFrame = tuple[int | None, float | None]
_BehaviorSnapshot = tuple[BehaviorState, int, int, bool, tuple[int, float] | None, dict[str, _SourceFrame], list[BehaviorState]]


def _source_advanced(current: _SourceFrame, previous: _SourceFrame | None) -> bool:
    frame, timestamp = current
    if previous is None:
        return frame is not None or timestamp is not None
    prev_frame, prev_ts = previous
    if frame is not None and prev_frame is not None:
        return frame > prev_frame
    return timestamp is not None and prev_ts is not None and timestamp > prev_ts


class BehaviorPlanner:
    """Deterministic behavior state machine with explicit persistence, hysteresis & recovery."""

    def __init__(self, config: BehaviorConfig | None = None, *, horizon_sec: float = 4.0,
                 semantic_road_speed_cap_mps: float = 5.0) -> None:
        self.config = config or BehaviorConfig()
        self.horizon_sec = horizon_sec
        self.semantic_road_speed_cap_mps = semantic_road_speed_cap_mps
        self.reset()

    def reset(self) -> None:
        self._state: BehaviorState = BehaviorState.INITIALIZING
        self._dwell_steps: int = 0
        self._recovery_streak: int = 0
        self._recovery_required = False
        self._last_clean_frame: tuple[int, float] | None = None
        self._last_clean_sources: dict[str, _SourceFrame] = {}
        self._recent_states: list[BehaviorState] = []

    @property
    def current_state(self) -> BehaviorState:
        return self._state

    def _snapshot(self) -> _BehaviorSnapshot:
        return (self._state, self._dwell_steps, self._recovery_streak, self._recovery_required,
                self._last_clean_frame, self._last_clean_sources.copy(), self._recent_states.copy())

    def _restore(self, state: _BehaviorSnapshot) -> None:
        (self._state, self._dwell_steps, self._recovery_streak, self._recovery_required,
         self._last_clean_frame, self._last_clean_sources, self._recent_states) = state

    def sync_outcome_state(self, final_state: BehaviorState) -> None:
        """Use the published outcome as the starting point for the next decision."""
        if final_state != self._state:
            self._state = final_state
            self._dwell_steps = 1
            if self._recent_states:
                self._recent_states[-1] = final_state
        if final_state in _FAULT_OR_RESTRICTED_STATES or final_state in {BehaviorState.STOP_CANDIDATE, BehaviorState.HOLD}:
            self._recovery_streak = 0
            self._recovery_required = True

    def _find_corridor_lead(
        self,
        ref_path: ReferencePath,
        ego_s: float,
        obstacles: Sequence[SimObstacleObservation],
        half_width_m: float,
        ego_width_m: float = 1.9,
    ) -> tuple[SimObstacleObservation | None, float | None, float | None, bool]:
        """Find nearest corridor-blocking lead obstacle, distinguishing bypassable stationary shoulder hazards."""
        best_obs: SimObstacleObservation | None = None
        best_gap: float | None = None
        best_speed: float | None = None
        has_shoulder_hazard = False
        lat_band = min(self.config.lead_lateral_band_m, half_width_m + 0.35)

        for obs in obstacles:
            if obs.is_unresolved_image_plane or not obs.is_metric or obs.x_m is None or obs.y_m is None:
                continue
            obs_s, obs_d, obs_ref_yaw, _ = ref_path.project_xy_to_frenet(obs.x_m, obs.y_m)
            # Clear longitudinal gap from ego front (~2.25 m) to obstacle rear (~0.5*length + bound)
            gap = (obs_s - ego_s) - 2.25 - 0.5 * obs.length_m - min(obs.bound_x_m, 2.0)
            if obs_s <= ego_s + 1.0 or gap > self.config.lead_follow_range_m:
                continue
            by = min(obs.bound_y_m, 1.0)
            lat_clear = abs(obs_d) - 0.5 * obs.width_m - by
            if lat_clear > lat_band:
                continue
            obs_v: float | None = None
            obs_speed_mag: float | None = None
            if obs.vx_mps is not None and obs.vy_mps is not None:
                obs_v = obs.vx_mps * math.cos(obs_ref_yaw) + obs.vy_mps * math.sin(obs_ref_yaw)
                obs_speed_mag = math.hypot(obs.vx_mps, obs.vy_mps)
            # Check if a stationary shoulder-offset obstacle leaves >= ego_width + 0.70 m clear room inside corridor
            left_room = half_width_m - (obs_d + 0.5 * obs.width_m + by)
            right_room = (obs_d - 0.5 * obs.width_m - by) - (-half_width_m)
            if (
                obs_speed_mag is not None
                and obs_speed_mag < 0.5
                and abs(obs_d) >= 1.15
                and max(left_room, right_room) >= ego_width_m + 0.70
            ):
                has_shoulder_hazard = True
                continue
            if best_gap is None or gap < best_gap:
                best_gap = max(0.0, gap)
                best_obs = obs
                best_speed = obs_v
        return best_obs, best_gap, best_speed, has_shoulder_hazard

    def decide(
        self,
        context: PlanningSceneContext,
        eligibility: EligibilityDecision,
        ref_path: ReferencePath | None,
        occupancy_grid: OccupancyGrid2D | None = None,
    ) -> BehaviorDecision:
        cfg = self.config
        prev = self._state

        # 1. Hard gate states bypass hysteresis immediately (fail-closed)
        if not eligibility.eligible_for_metric_planning:
            next_state = eligibility.recommended_gate_state or BehaviorState.NO_VALID_PLAN
            self._recovery_streak = 0
            return self._commit(
                next_state,
                prev,
                target_speed_mps=0.0,
                desired_gap_m=cfg.min_standstill_gap_m,
                lead_id=None,
                lead_dist=None,
                lead_speed=None,
                stop_s=None,
                reason=";".join(eligibility.failure_reasons) or "eligibility_gate_blocked",
                evidence={
                    "eligibility_failures": list(eligibility.failure_reasons),
                    "missing_required_info": list(eligibility.missing_required_info),
                },
            )

        assert context.ego_state is not None and context.route_intent is not None and ref_path is not None
        ego_v = max(0.0, context.ego_state.speed_mps)
        ego_s, _, _, _ = ref_path.project_xy_to_frenet(context.ego_state.x_m, context.ego_state.y_m)
        base_target_v = context.route_intent.target_speed_mps
        if eligibility.effective_speed_cap_mps is not None:
            base_target_v = min(base_target_v, eligibility.effective_speed_cap_mps)

        occupancy = context.occupancy_evidence
        sight = occupancy.outside_valid_range_x_m if occupancy is not None else None
        v_sight_cap = None
        if sight is not None:
            usable = max(0.0, sight - 0.5 * context.vehicle_dimensions.length_m)
            braking_room = max(0.0, usable - cfg.unknown_ahead_slowdown_margin_m)
            v_sight_cap = min(usable / self.horizon_sec, math.sqrt(2.0 * cfg.comfort_decel_mps2 * braking_room))
            base_target_v = min(base_target_v, v_sight_cap)
        if occupancy_grid is not None and any(
            occupancy_grid.query_state_at(x, 0.0) == SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD
            for x in (0.0, 2.0, 4.0, 8.0, 12.0)
        ):
            base_target_v = min(base_target_v, self.semantic_road_speed_cap_mps)

        # 2. Check Recovery requirement after DEGRADED / NO_VALID_PLAN / NO_METRIC_PLANNING
        in_degraded = eligibility.degraded_cautious_only
        if in_degraded:
            self._recovery_streak = 0
            # Still compute conservative lead/stop speed cap while in DEGRADED
            lead, lead_gap, lead_v, _ = self._find_corridor_lead(
                ref_path, ego_s, context.obstacles, context.route_intent.corridor_half_width_m, context.vehicle_dimensions.width_m
            )
            eff_v = base_target_v
            if lead is not None and lead_gap is not None:
                if lead_gap <= cfg.stop_trigger_gap_m:
                    eff_v = 0.0
                elif lead_v is not None:
                    eff_v = min(eff_v, max(0.0, lead_v))
                else:
                    eff_v = min(eff_v, 3.5)
            return self._commit(
                BehaviorState.DEGRADED,
                prev,
                target_speed_mps=eff_v,
                desired_gap_m=cfg.min_standstill_gap_m + ego_v * cfg.desired_time_headway_sec,
                lead_id=lead.object_id if lead else None,
                lead_dist=lead_gap,
                lead_speed=lead_v,
                stop_s=None,
                reason="degraded_perception:" + ";".join(eligibility.degraded_reasons),
                evidence={"degraded_reasons": list(eligibility.degraded_reasons), "speed_cap_mps": eff_v},
            )

        frame = (context.frame_id, context.simulation_timestamp_sec)
        prev_frame = self._last_clean_frame
        sources = {name: (freshness.source_frame_id, freshness.source_timestamp)
                   for name, freshness in context.component_freshness.items() if name in _MOTION_COMPONENTS}
        advancing = ((prev_frame is None or (frame[0] > prev_frame[0] and frame[1] >= prev_frame[1]))
                     and all(_source_advanced(source, self._last_clean_sources.get(name)) for name, source in sources.items()))
        if advancing:
            self._last_clean_frame = frame
            self._last_clean_sources.update(sources)
        recovering = self._recovery_required or prev in _FAULT_OR_RESTRICTED_STATES or prev == BehaviorState.RECOVERY
        if recovering and advancing:
            self._recovery_streak += 1
        self._recovery_required = recovering and self._recovery_streak < cfg.recovery_clean_frames_required

        # 3. Evaluate synthetic traffic control, unknown-ahead range, and corridor obstacles
        lead, lead_gap, lead_v, has_shoulder_hazard = self._find_corridor_lead(
            ref_path, ego_s, context.obstacles, context.route_intent.corridor_half_width_m, context.vehicle_dimensions.width_m
        )
        desired_gap = cfg.min_standstill_gap_m + ego_v * cfg.desired_time_headway_sec
        stop_s: float | None = None
        target_v = min(base_target_v, 7.5) if has_shoulder_hazard else base_target_v
        desired_state = BehaviorState.FOLLOW_REFERENCE
        reason = "cautious_shoulder_hazard_offset_corridor" if has_shoulder_hazard else "nominal_clear_reference_corridor"
        evidence: dict[str, Any] = {"ego_speed_mps": round(ego_v, 3), "base_target_speed_mps": round(base_target_v, 3)}

        # Check synthetic traffic control (red/yellow stop line)
        tc = context.route_intent.synthetic_traffic_control
        if tc in {"red", "yellow"} and context.route_intent.stop_line_s_m is not None:
            dist_to_line = context.route_intent.stop_line_s_m - ego_s - 0.5 * context.vehicle_dimensions.length_m
            if dist_to_line <= 22.0 and dist_to_line >= -1.0:
                stop_s = context.route_intent.stop_line_s_m
                if dist_to_line <= 1.5 and ego_v <= cfg.hold_speed_threshold_mps:
                    desired_state = BehaviorState.HOLD
                    target_v = 0.0
                    reason = f"synthetic_traffic_control_{tc}_hold"
                else:
                    desired_state = BehaviorState.STOP_CANDIDATE if tc == "red" else BehaviorState.SLOWDOWN_CANDIDATE
                    target_v = 0.0 if tc == "red" else min(target_v, math.sqrt(max(0.0, 2.0 * 2.0 * max(0.0, dist_to_line))))
                    reason = f"synthetic_traffic_control_{tc}_stop_line"
                evidence["synthetic_traffic_control"] = tc
                evidence["dist_to_stop_line_m"] = round(dist_to_line, 2)

        # Check unknown / occluded / outside-valid-range forward sight limit
        nearest_unknown_x: float | None = None
        if occupancy_grid is not None:
            # Scan forward along ego centerline corridor for UNKNOWN or OCCLUDED cells
            for probe_x in (4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 25.0):
                st_c = occupancy_grid.query_state_at(probe_x, 0.0)
                if st_c in {SpatialEvidenceState.UNKNOWN, SpatialEvidenceState.OCCLUDED}:
                    nearest_unknown_x = probe_x
                    break
        if nearest_unknown_x is not None:
            usable_unk = max(0.0, nearest_unknown_x - 3.5)
            v_unk_cap = math.sqrt(max(0.0, 2.0 * cfg.comfort_decel_mps2 * usable_unk))
            evidence["nearest_unknown_corridor_x_m"] = nearest_unknown_x
            if usable_unk <= 5.5:
                desired_state = BehaviorState.HOLD if ego_v <= cfg.hold_speed_threshold_mps else BehaviorState.STOP_CANDIDATE
                target_v = 0.0
                reason = "unknown_or_occluded_corridor_ahead_stop"
            elif v_unk_cap < target_v - 0.5:
                target_v = min(target_v, v_unk_cap)
                if desired_state == BehaviorState.FOLLOW_REFERENCE:
                    desired_state = BehaviorState.SLOWDOWN_CANDIDATE
                    reason = "unknown_or_occluded_corridor_ahead_slowdown"
        if v_sight_cap is not None:
            evidence["outside_valid_range_x_m"] = sight
            evidence["sight_speed_cap_mps"] = round(v_sight_cap, 2)
            if v_sight_cap <= cfg.hold_speed_threshold_mps:
                desired_state = BehaviorState.HOLD if ego_v <= cfg.hold_speed_threshold_mps else BehaviorState.STOP_CANDIDATE
                target_v = 0.0
                reason = "unknown_or_outside_valid_range_ahead_stop"

        # Check corridor lead / stationary / crossing obstacles (highest priority escalation!)
        if lead is not None and lead_gap is not None:
            evidence["lead_object_id"] = lead.object_id
            evidence["lead_gap_m"] = round(lead_gap, 2)
            evidence["lead_speed_mps"] = round(lead_v, 2) if lead_v is not None else None
            is_stationary_or_slow = lead_v is None or lead_v < 1.2
            braking_distance = ego_v**2 / (2.0 * cfg.comfort_decel_mps2)
            stop_dist = braking_distance + cfg.min_standstill_gap_m
            if lead_gap <= cfg.stop_trigger_gap_m + braking_distance and is_stationary_or_slow:
                if ego_v <= cfg.hold_speed_threshold_mps:
                    desired_state = BehaviorState.HOLD
                    target_v = 0.0
                    reason = f"hold_behind_stopped_{lead.canonical_class}"
                else:
                    desired_state = BehaviorState.STOP_CANDIDATE
                    target_v = 0.0
                    reason = f"stop_for_near_{lead.canonical_class}"
            elif is_stationary_or_slow and lead_gap <= max(stop_dist + 4.0, cfg.slowdown_clearance_m):
                v_approach = math.sqrt(max(0.0, 2.0 * cfg.comfort_decel_mps2 * max(0.0, lead_gap - cfg.min_standstill_gap_m)))
                target_v = min(target_v, v_approach)
                desired_state = BehaviorState.STOP_CANDIDATE if target_v < 0.8 else BehaviorState.SLOWDOWN_CANDIDATE
                reason = f"approach_stationary_or_unknown_vel_{lead.canonical_class}"
            elif lead_v is not None and lead_gap <= cfg.lead_follow_range_m:
                # Smooth proportional headway speed tracking
                gap_err = lead_gap - desired_gap
                follow_v = max(0.0, min(target_v, lead_v + 0.35 * gap_err))
                target_v = min(target_v, follow_v)
                if lead_gap < cfg.stop_trigger_gap_m and lead_v < ego_v - 1.5:
                    desired_state = BehaviorState.STOP_CANDIDATE
                    reason = "abrupt_lead_deceleration_stop"
                elif target_v < ego_v - 1.5 or gap_err < -2.0:
                    desired_state = BehaviorState.SLOWDOWN_CANDIDATE
                    reason = "closing_on_simulated_lead"
                elif desired_state == BehaviorState.FOLLOW_REFERENCE:
                    desired_state = BehaviorState.FOLLOW_SIMULATED_LEAD
                    reason = "following_simulated_lead"

        if self._recovery_required and desired_state not in {BehaviorState.STOP_CANDIDATE, BehaviorState.HOLD}:
            target_v = min(target_v, cfg.recovery_speed_cap_mps)
            desired_state = BehaviorState.RECOVERY
            reason = f"recovery_validation_streak_{self._recovery_streak}_of_{cfg.recovery_clean_frames_required}"
            evidence.update(clean_streak=self._recovery_streak, required=cfg.recovery_clean_frames_required)

        # 4. Hysteresis: prevent rapid non-safety de-escalation oscillation
        is_escalation = self._severity(desired_state) > self._severity(prev)
        if (
            prev not in {BehaviorState.INITIALIZING, BehaviorState.RECOVERY}
            and prev not in _FAULT_OR_RESTRICTED_STATES
            and not self._recovery_required
            and desired_state != prev
            and not is_escalation
            and self._dwell_steps < cfg.min_state_dwell_steps
        ):
            # Hold previous more conservative state until dwell satisfied
            reason = f"hysteresis_dwell_hold_{prev.value}_before_{desired_state.value}"
            desired_state = prev

        return self._commit(
            desired_state,
            prev,
            target_speed_mps=max(0.0, target_v),
            desired_gap_m=desired_gap,
            lead_id=lead.object_id if lead else None,
            lead_dist=lead_gap,
            lead_speed=lead_v,
            stop_s=stop_s,
            reason=reason,
            evidence=evidence,
        )

    @staticmethod
    def _severity(state: BehaviorState) -> int:
        return {
            BehaviorState.INITIALIZING: 0,
            BehaviorState.FOLLOW_REFERENCE: 1,
            BehaviorState.FOLLOW_SIMULATED_LEAD: 2,
            BehaviorState.RECOVERY: 3,
            BehaviorState.SLOWDOWN_CANDIDATE: 4,
            BehaviorState.STOP_CANDIDATE: 5,
            BehaviorState.HOLD: 6,
            BehaviorState.DEGRADED: 7,
            BehaviorState.NO_VALID_PLAN: 8,
            BehaviorState.NO_METRIC_PLANNING: 9,
        }[state]

    def _commit(
        self,
        new_state: BehaviorState,
        prev_state: BehaviorState,
        *,
        target_speed_mps: float,
        desired_gap_m: float,
        lead_id: str | None,
        lead_dist: float | None,
        lead_speed: float | None,
        stop_s: float | None,
        reason: str,
        evidence: dict[str, Any],
    ) -> BehaviorDecision:
        if new_state == prev_state:
            self._dwell_steps += 1
        else:
            self._dwell_steps = 1
        self._state = new_state
        self._recent_states.append(new_state)
        if len(self._recent_states) > 6:
            self._recent_states.pop(0)
        # Detect A -> B -> A oscillation over last 3 steps
        osc = len(self._recent_states) >= 3 and self._recent_states[-1] == self._recent_states[-3] and self._recent_states[-1] != self._recent_states[-2]
        return BehaviorDecision(
            state=new_state,
            previous_state=prev_state,
            target_speed_mps=float(target_speed_mps),
            desired_gap_m=float(desired_gap_m),
            lead_object_id=lead_id,
            lead_distance_m=lead_dist,
            lead_speed_mps=lead_speed,
            stop_distance_s_m=stop_s,
            transition_reason=reason,
            required_evidence=evidence,
            recovery_clean_streak=self._recovery_streak,
            dwell_steps=self._dwell_steps,
            oscillation_flag=osc,
        )
