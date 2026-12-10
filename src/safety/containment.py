"""Hard API-boundary simulation containment guard (Workstream B)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from src.contracts.planning import (
    STATE_TO_CODE,
    OperatingMode,
    PlanningSceneContext,
    SimulatedBEVSceneInput,
    SpatialEvidenceState,
    VelocityProvenance,
)

__all__ = ["ContainmentVerdict", "SimulationContainmentGuard"]


def _recorded_bev_source(stream_id: object, camera_profile_id: object, ego_motion_source: object) -> bool:
    def label(value: object) -> str:
        value = getattr(value, "value", value)
        return value.strip().casefold() if isinstance(value, str) else ""

    stream, camera, motion = label(stream_id), label(camera_profile_id), label(ego_motion_source)
    return (any(marker in stream for marker in ("kitti", "comma2k19", "diag"))
            or any(marker in camera for marker in ("kitti", "comma2k19"))
            or motion in {"recorded_pose_kitti_oxts", "recorded_pose_comma2k19", "visual_odometry_proxy"})


def _indicates_oracle(value: object) -> bool:
    if isinstance(value, str):
        marker = value.lower().replace("-", "_").replace(" ", "_")
        return any(part in marker for part in ("oracle", "ground_truth", "simulator_truth", "hidden_gt"))
    if isinstance(value, Mapping):
        return any((item is not None and item is not False and _indicates_oracle(key)) or _indicates_oracle(item)
                   for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(_indicates_oracle(item) for item in value)
    return False

_FORBIDDEN_GT_KEYS = frozenset(
    {
        "ground_truth",
        "gt_obstacles",
        "hidden_gt",
        "simulator_truth",
        "oracle_state",
        "true_obstacles",
    }
)


@dataclass(frozen=True)
class ContainmentVerdict:
    allowed_to_plan: bool
    is_real_replay_blocked: bool
    is_gt_leakage_detected: bool
    reasons: tuple[str, ...]


class SimulationContainmentGuard:
    """Enforces strict isolation between software simulation and real-world recorded footage.

    Also verifies that hidden simulator ground truth cannot leak into SIM_PERCEPTION inputs.
    """

    @staticmethod
    def check(context: PlanningSceneContext) -> ContainmentVerdict:
        reasons: list[str] = []
        real_blocked = False
        gt_leak = False

        if context.operating_mode == OperatingMode.OFFLINE_REAL_REPLAY:
            real_blocked = True
            reasons.append("containment_offline_real_replay_passive_only")

        if bool(context.provenance.get("is_real_world_footage", False)):
            real_blocked = True
            reasons.append("containment_real_world_footage_prohibited_from_planning")

        if context.operating_mode != OperatingMode.OFFLINE_REAL_REPLAY and context.provenance.get("simulation_only") is False:
            reasons.append("containment_simulation_only_flag_false")
        provenance = context.provenance
        is_bev = provenance.get("source_kind") == "bev_scene_frame" or context.source_bev_schema_version is not None
        if is_bev or context.source_bev_stream_id is not None:
            if (_recorded_bev_source(context.source_bev_stream_id, provenance.get("camera_profile_id"),
                                     context.motion_evidence.get("ego_motion_source"))
                or _recorded_bev_source(provenance.get("source_bev_stream_id") or provenance.get("stream_id"),
                                        None, provenance.get("ego_motion_source"))):
                real_blocked = True
                reasons.append("containment_recorded_bev_prohibited_from_planning")
            if is_bev and context.operating_mode != OperatingMode.OFFLINE_REAL_REPLAY:
                sim_input = getattr(context, "_simulated_bev_input", None)
                if (
                    context.operating_mode != OperatingMode.SIM_PERCEPTION
                    or type(sim_input) is not SimulatedBEVSceneInput or not sim_input._is_sealed()
                    or sim_input.simulation_run_id != context.simulation_run_id
                    or sim_input.scenario_id != context.scenario_id or sim_input.source_stream_id != context.source_bev_stream_id
                    or sim_input.frame_id != context.frame_id or sim_input.frame_id != context.source_bev_frame_id
                    or sim_input.timestamp_sec != context.simulation_timestamp_sec
                ):
                    reasons.append("containment_bev_simulator_authorization_required")

        if context.operating_mode == OperatingMode.SIM_PERCEPTION:
            if bool(context.provenance.get("contains_ground_truth", False)):
                gt_leak = True
                reasons.append("containment_ground_truth_leak_in_sim_perception_provenance")
            if _indicates_oracle(context.provenance.get("free_space_source")):
                gt_leak = True
                reasons.append("containment_gt_free_space_leak_in_sim_perception")
            occupancy = context.occupancy_evidence
            if occupancy is not None and (occupancy.known_free_polygons_xy or (
                occupancy.state_grid is not None
                and (occupancy.state_grid == STATE_TO_CODE[SpatialEvidenceState.KNOWN_FREE_SIMULATION]).any()
            )):
                gt_leak = True
                reasons.append("containment_unverified_known_free_in_sim_perception")
            for k in sorted(_FORBIDDEN_GT_KEYS):
                if k in context.provenance or k in context.map_constraints or k in context.motion_evidence:
                    gt_leak = True
                    reasons.append(f"containment_forbidden_gt_key_{k}_in_sim_perception")
            for obs in context.obstacles:
                if obs.velocity_provenance == VelocityProvenance.SIMULATOR_GROUND_TRUTH:
                    gt_leak = True
                    reasons.append(f"containment_gt_velocity_leak_on_{obs.object_id}")
                if _indicates_oracle(obs.provenance) or _indicates_oracle(obs.uncertainty_reasons):
                    gt_leak = True
                    reasons.append(f"containment_gt_geometry_leak_on_{obs.object_id}")

        return ContainmentVerdict(
            allowed_to_plan=not reasons,
            is_real_replay_blocked=real_blocked,
            is_gt_leakage_detected=gt_leak,
            reasons=tuple(reasons),
        )
