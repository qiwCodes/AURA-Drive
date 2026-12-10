"""Metric planning eligibility gate (Workstream B)."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real

from src.contracts.perception import DegradedModeStatus, ValidityStatus
from src.contracts.planning import (
    BehaviorState,
    OperatingMode,
    PlanningSceneContext,
)
from src.contracts.spatial import VEHICLE_COORDINATE_FRAME, SpatialMode


@dataclass(frozen=True)
class EligibilityConfig:
    required_coordinate_frame: str = VEHICLE_COORDINATE_FRAME
    max_component_age_sec: float = 0.45
    max_component_frame_lag: int = 5
    max_object_age_sec: float = 0.45
    min_corridor_half_width_m: float = 1.25
    supported_maneuvers: tuple[str, ...] = ("lane_follow",)
    allow_degraded_cautious_planning: bool = True
    degraded_speed_cap_mps: float = 6.0
    unresolved_object_speed_cap_mps: float = 5.5


@dataclass(frozen=True)
class EligibilityDecision:
    eligible_for_metric_planning: bool
    degraded_cautious_only: bool
    recommended_gate_state: BehaviorState | None
    effective_speed_cap_mps: float | None
    missing_required_info: tuple[str, ...]
    failure_reasons: tuple[str, ...]
    degraded_reasons: tuple[str, ...]
    motion_component_age_sec: float = 0.0
    motion_component_stale: bool = False


_MOTION_COMPONENTS = frozenset({"detection", "detections", "tracking", "tracker"})


def _valid_freshness_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) and value >= 0


class PlanningEligibilityGate:
    """Validates all spatial, calibration, state, freshness, and route prerequisites."""

    def __init__(self, config: EligibilityConfig | None = None) -> None:
        self.config = config or EligibilityConfig()

    def evaluate(
        self, context: PlanningSceneContext, *, last_timestamp_sec: float | None = None, last_frame_id: int | None = None,
    ) -> EligibilityDecision:
        cfg = self.config
        missing: list[str] = []
        failures: list[str] = []
        degraded: list[str] = []

        # 1. Spatial mode & calibration status
        if context.spatial_mode != SpatialMode.METRIC_ESTIMATED:
            failures.append(f"non_metric_spatial_mode:{context.spatial_mode.value}")
        if context.calibration_status != "verified":
            failures.append(f"unverified_calibration:{context.calibration_status}")

        # 2. Coordinate system compatibility
        if context.coordinate_frame != cfg.required_coordinate_frame:
            failures.append(f"incompatible_coordinate_frame:{context.coordinate_frame}")

        # 3. Valid simulation ego state
        if context.ego_state is None:
            missing.append("ego_state")
            failures.append("missing_ego_state")
        else:
            ego = context.ego_state
            if ego.coordinate_frame != cfg.required_coordinate_frame:
                failures.append(f"incompatible_ego_frame:{ego.coordinate_frame}")
            if not _valid_freshness_number(ego.timestamp_sec):
                failures.append("invalid_ego_timestamp")
            elif ego.timestamp_sec > context.simulation_timestamp_sec + 1e-6:
                failures.append("future_ego_timestamp")
            elif context.simulation_timestamp_sec - ego.timestamp_sec > cfg.max_component_age_sec:
                failures.append("stale_ego_timestamp")

        # 4. Valid route intent & supported maneuver
        if context.route_intent is None:
            missing.append("route_intent")
            failures.append("missing_route_intent")
        else:
            if context.route_intent.supported_maneuver not in cfg.supported_maneuvers:
                failures.append(f"unsupported_maneuver:{context.route_intent.supported_maneuver}")
            if context.route_intent.corridor_half_width_m < cfg.min_corridor_half_width_m:
                failures.append(f"corridor_too_narrow:{context.route_intent.corridor_half_width_m:.2f}m")

        # 5. Timestamp monotonicity & staleness validation
        if last_timestamp_sec is not None and context.simulation_timestamp_sec < last_timestamp_sec:
            failures.append("non_monotonic_timestamp_regression")
        if last_frame_id is not None and context.frame_id < last_frame_id:
            failures.append("non_monotonic_frame_id_regression")

        # 6. Explicit occupancy / spatial evidence required for perception planning
        if context.occupancy_evidence is None:
            missing.append("occupancy_evidence")
            failures.append("missing_occupancy_evidence")

        # 7. Component freshness & degraded perception checks (never silently become free space)
        motion_age = 0.0
        motion_stale = False
        if context.operating_mode == OperatingMode.SIM_PERCEPTION:
            for cname in ("detection", "tracking"):
                if cname not in context.component_freshness:
                    failures.append(f"missing_critical_freshness_record:{cname}")
                    missing.append(f"component_freshness.{cname}")
            if "segmentation" not in context.component_freshness:
                degraded.append("missing_freshness_record:segmentation")
        for comp_name, fr in context.component_freshness.items():
            is_core = comp_name in _MOTION_COMPONENTS
            bad_fields = [
                name for name in ("source_timestamp", "age_sec", "frame_lag", "source_frame_id")
                if (value := getattr(fr, name)) is not None and not _valid_freshness_number(value)
            ]
            if bad_fields:
                failures.append(f"invalid_component_freshness:{comp_name}:{','.join(bad_fields)}")
                continue
            if ((fr.source_timestamp is None and fr.age_sec is None)
                or (fr.source_frame_id is None and fr.frame_lag is None)):
                failures.append(f"missing_component_freshness_metadata:{comp_name}")
            if fr.source_timestamp is not None and fr.source_timestamp > context.simulation_timestamp_sec + 1e-6:
                failures.append(f"future_component_source_timestamp:{comp_name}")
            if fr.source_frame_id is not None and fr.source_frame_id > context.frame_id:
                failures.append(f"future_component_source_frame_id:{comp_name}")

            eff_age = fr.age_sec or 0.0
            eff_lag = fr.frame_lag or 0
            if fr.source_timestamp is not None:
                eff_age = max(eff_age, context.simulation_timestamp_sec - fr.source_timestamp)
            if fr.source_frame_id is not None:
                eff_lag = max(eff_lag, context.frame_id - fr.source_frame_id)
            over_grace = eff_age > cfg.max_component_age_sec or eff_lag > cfg.max_component_frame_lag
            stale = over_grace or fr.validity_status == ValidityStatus.STALE or fr.is_stale
            if is_core and stale:
                motion_age = max(motion_age, eff_age)
                motion_stale = True

            if fr.validity_status in {ValidityStatus.ERROR, ValidityStatus.INVALID, ValidityStatus.MISSING}:
                if is_core:
                    failures.append(f"critical_component_unavailable:{comp_name}:{fr.validity_status.value}")
                else:
                    degraded.append(f"component_unavailable:{comp_name}:{fr.validity_status.value}")
            if over_grace:
                failures.append(f"stale_component_exceeded:{comp_name}:age={eff_age:.6g}:lag={eff_lag}")
            elif stale:
                degraded.append(f"stale_component_within_grace:{comp_name}")

        if context.degraded_mode_status == DegradedModeStatus.FAILED:
            failures.append("scene_degraded_mode_failed")
        elif context.degraded_mode_status in {DegradedModeStatus.DEGRADED, DegradedModeStatus.PARTIAL}:
            degraded.append(f"scene_degraded_mode:{context.degraded_mode_status.value}")

        if context.lane_topology_status in {"ambiguous", "unknown"} and context.operating_mode == OperatingMode.SIM_PERCEPTION:
            degraded.append(f"lane_topology_{context.lane_topology_status}")

        # 8. Unresolved image-plane objects & stale obstacles
        non_elevated_unresolved = [
            o for o in context.unresolved_image_plane_objects
            if str(o.get("canonical_class", "")).lower() not in {"traffic_light", "stop_sign"}
        ]
        if non_elevated_unresolved:
            degraded.append(f"unresolved_image_plane_objects:{len(non_elevated_unresolved)}")

        stale_obs_count = sum(1 for o in context.obstacles if o.is_stale or o.age_sec > cfg.max_object_age_sec)
        if stale_obs_count > 0:
            degraded.append(f"stale_obstacles:{stale_obs_count}")

        # Determine final gate verdict
        if any(r.startswith("non_metric_spatial_mode") or r.startswith("unverified_calibration") for r in failures):
            return EligibilityDecision(
                eligible_for_metric_planning=False,
                degraded_cautious_only=False,
                recommended_gate_state=BehaviorState.NO_METRIC_PLANNING,
                effective_speed_cap_mps=0.0,
                missing_required_info=tuple(missing),
                failure_reasons=tuple(failures),
                degraded_reasons=tuple(degraded),
            )

        if failures:
            stale_only = all(reason.startswith("stale_component_exceeded:") for reason in failures)
            return EligibilityDecision(
                eligible_for_metric_planning=False,
                degraded_cautious_only=False,
                recommended_gate_state=BehaviorState.DEGRADED if stale_only else BehaviorState.NO_VALID_PLAN,
                effective_speed_cap_mps=0.0,
                missing_required_info=tuple(missing),
                failure_reasons=tuple(failures),
                degraded_reasons=tuple(degraded),
                motion_component_age_sec=motion_age,
                motion_component_stale=motion_stale,
            )

        degraded_only = bool(degraded)
        speed_cap: float | None = None
        if degraded_only:
            if not cfg.allow_degraded_cautious_planning:
                return EligibilityDecision(
                    eligible_for_metric_planning=False,
                    degraded_cautious_only=False,
                    recommended_gate_state=BehaviorState.NO_VALID_PLAN,
                    effective_speed_cap_mps=0.0,
                    missing_required_info=tuple(missing),
                    failure_reasons=("degraded_planning_disabled",),
                    degraded_reasons=tuple(degraded),
                )
            speed_cap = cfg.degraded_speed_cap_mps
            if non_elevated_unresolved:
                speed_cap = min(speed_cap, cfg.unresolved_object_speed_cap_mps)

        return EligibilityDecision(
            eligible_for_metric_planning=True,
            degraded_cautious_only=degraded_only,
            recommended_gate_state=BehaviorState.DEGRADED if degraded_only else None,
            effective_speed_cap_mps=speed_cap,
            missing_required_info=tuple(missing),
            failure_reasons=(),
            degraded_reasons=tuple(degraded),
            motion_component_age_sec=motion_age,
            motion_component_stale=motion_stale,
        )
