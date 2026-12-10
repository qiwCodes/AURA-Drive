"""Read-only Phase 03 BEVSceneFrame v3.0.0 adapter & real-data eligibility auditor (Workstream K).

Strict epistemic & safety boundary:
- Real-world recorded footage (comma2k19, KITTI) is audited ONLY via `audit_real_replay()` or
  adapted strictly into `OperatingMode.OFFLINE_REAL_REPLAY` — ZERO driving trajectories emitted.
- The synthetic simulator supplies sealed ego-local geometry for `OperatingMode.SIM_PERCEPTION`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Sequence

from src.contracts.perception import ComponentFreshness, DegradedModeStatus, ValidityStatus
from src.contracts.planning import (
    _SYNTHETIC_BEV_TOKEN,
    OperatingMode,
    PlanningSceneContext,
    RealReplayEligibilityReport,
    RouteIntent,
    SimEgoState,
    SimObstacleObservation,
    SimulatedBEVSceneInput,
    VehicleDimensions,
    VelocityProvenance,
)
from src.contracts.spatial import (
    SPATIAL_SCHEMA_VERSION,
    BEVSceneFrame,
    BEVScenePayload,
    ObservedRoadRegion,
    SceneUncertaintySummary,
    SpatialMode,
    SpatialObjectContract,
    UnknownRegion,
    ValidProjectionRegion,
)
from src.planning.occupancy import OccupancyBuilder, OccupancyConfig

__all__ = ["Phase03SceneAdapter", "SimulatedBEVSceneInput", "SyntheticBEVSimulatorSession", "bev_scene_frame_from_dict"]


def bev_scene_frame_from_dict(data: dict[str, Any]) -> BEVSceneFrame:
    """Hydrate a serialized Phase 03 BEVSceneFrame v3.0.0 JSON dictionary without modifying v3.0.0 contracts."""

    def _obj(o: dict[str, Any]) -> SpatialObjectContract:
        fp = o.get("estimated_footprint_lwh_m")
        return SpatialObjectContract(
            object_id=o["object_id"],
            source_track_id=o.get("source_track_id"),
            canonical_class=o["canonical_class"],
            observation_status=o["observation_status"],
            source_frame_id=int(o["source_frame_id"]),
            source_timestamp=float(o["source_timestamp"]),
            bbox_xyxy=tuple(float(v) for v in o["bbox_xyxy"]),
            detection_confidence=float(o["detection_confidence"]),
            position_x_forward_m=o.get("position_x_forward_m"),
            position_y_lateral_m=o.get("position_y_lateral_m"),
            non_metric_bev_x=o.get("non_metric_bev_x"),
            non_metric_bev_y=o.get("non_metric_bev_y"),
            position_validity=o["position_validity"],
            projection_method=o["projection_method"],
            covariance_or_error_bounds=o.get("covariance_or_error_bounds"),
            relative_depth=o.get("relative_depth"),
            uncertainty_reasons=list(o.get("uncertainty_reasons", [])),
            freshness=dict(o.get("freshness", {})),
            footprint_type=o["footprint_type"],
            estimated_footprint_lwh_m=tuple(float(v) for v in fp) if fp is not None else None,
            is_image_plane_only=bool(o["is_image_plane_only"]),
            history_xy=list(o.get("history_xy", [])),
            composite_member_track_ids=list(o.get("composite_member_track_ids", [])),
        )

    orr = data["observed_road_region"]
    vpr = data["valid_projection_region"]
    unc = data["uncertainty"]
    freshness = {
        k: ComponentFreshness(
            component=v["component"],
            source_frame_id=v.get("source_frame_id"),
            source_timestamp=v.get("source_timestamp"),
            age_sec=v.get("age_sec"),
            frame_lag=v.get("frame_lag"),
            is_stale=bool(v.get("is_stale", False)),
            validity_status=ValidityStatus(v["validity_status"]),
        )
        for k, v in data.get("component_freshness", {}).items()
    }
    return BEVSceneFrame(
        schema_version=data.get("schema_version", "3.0.0"),
        stream_id=data["stream_id"],
        frame_id=int(data["frame_id"]),
        source_timestamp=float(data["source_timestamp"]),
        camera_profile_id=data["camera_profile_id"],
        coordinate_frame=data.get("coordinate_frame", "vehicle_x_forward_y_left_z_up"),
        calibration_status=data["calibration_status"],
        spatial_mode=SpatialMode(data["spatial_mode"]),
        ego_pose=dict(data.get("ego_pose", {})),
        ego_motion_source=data.get("ego_motion_source", "unavailable"),
        observed_road_region=ObservedRoadRegion(**orr),
        lane_boundaries=list(data.get("lane_boundaries", [])),
        lane_topology_status=data.get("lane_topology_status", "unknown"),
        spatial_objects=[_obj(o) for o in data.get("spatial_objects", [])],
        image_plane_only_objects=[_obj(o) for o in data.get("image_plane_only_objects", [])],
        suppressed_ego_detections=list(data.get("suppressed_ego_detections", [])),
        unknown_regions=[UnknownRegion(**u) for u in data.get("unknown_regions", [])],
        valid_projection_region=ValidProjectionRegion(**vpr),
        uncertainty=SceneUncertaintySummary(**unc),
        component_freshness=freshness,
        model_versions=dict(data.get("model_versions", {})),
        timing=dict(data.get("timing", {})),
        warnings=list(data.get("warnings", [])),
        degraded_mode_status=DegradedModeStatus(data["degraded_mode_status"]),
        source_perception_schema_version=data.get("source_perception_schema_version", "2.0.0"),
    )


@dataclass(frozen=True, slots=True)
class SyntheticBEVSimulatorSession:
    """Produce sealed simulation input from ego-local road and obstacle geometry."""

    simulation_run_id: str
    scenario_id: str
    source_stream_id: str

    def emit_synthetic_scene(
        self, *, frame_id: int, timestamp_sec: float,
        road_polygon_xy: Sequence[tuple[float, float]],
        obstacles_ego_local: Sequence[SimObstacleObservation] = (), reliable_range_x_m: float = 26.0,
    ) -> SimulatedBEVSceneInput:
        obstacles = []
        for obs in obstacles_ego_local:
            if type(obs) is not SimObstacleObservation or not obs.is_metric or obs.is_unresolved_image_plane:
                raise ValueError("Synthetic BEV obstacles require metric simulator geometry")
            obstacles.append(SimObstacleObservation(
                obs.object_id, obs.canonical_class, obs.x_m, obs.y_m, obs.length_m, obs.width_m, obs.yaw_rad,
                sigma_x_m=obs.sigma_x_m, sigma_y_m=obs.sigma_y_m, bound_x_m=obs.bound_x_m, bound_y_m=obs.bound_y_m,
            ))
        return SimulatedBEVSceneInput(
            simulation_run_id=self.simulation_run_id, scenario_id=self.scenario_id, source_stream_id=self.source_stream_id,
            frame_id=frame_id, timestamp_sec=timestamp_sec, obstacles_ego_local=tuple(obstacles),
            road_polygon_xy=tuple(road_polygon_xy), reliable_range_x_m=reliable_range_x_m, _token=_SYNTHETIC_BEV_TOKEN,
        )


def _obstacles_in_world(obstacles: Sequence[SimObstacleObservation], ego: SimEgoState | None) -> list[SimObstacleObservation]:
    if ego is None:
        return list(obstacles)
    c, s = math.cos(ego.yaw_rad), math.sin(ego.yaw_rad)
    return [
        replace(obs, x_m=ego.x_m + obs.x_m * c - obs.y_m * s,
                y_m=ego.y_m + obs.x_m * s + obs.y_m * c,
                yaw_rad=math.atan2(math.sin(ego.yaw_rad + obs.yaw_rad), math.cos(ego.yaw_rad + obs.yaw_rad)))
        if obs.x_m is not None and obs.y_m is not None else obs
        for obs in obstacles
    ]


class Phase03SceneAdapter:
    """Adapts BEVSceneFrame v3.0.0 to read-only real diagnostics or simulated PlanningSceneContext v4.0.0."""

    def __init__(self, occupancy_config: OccupancyConfig | None = None) -> None:
        self.occ_builder = OccupancyBuilder(occupancy_config or OccupancyConfig())

    def audit_real_replay(
        self,
        scene: BEVSceneFrame,
        *,
        max_age_sec: float = 0.45,
        max_frame_lag: int = 5,
    ) -> RealReplayEligibilityReport:
        """Passively audit a Phase 03 BEVSceneFrame from recorded real-road data (zero trajectories)."""
        reasons: list[str] = ["real_world_recorded_footage_planning_prohibited"]

        if scene.spatial_mode != SpatialMode.METRIC_ESTIMATED:
            reasons.append(f"spatial_mode_not_metric:{scene.spatial_mode.value}")
        if scene.calibration_status != "verified":
            reasons.append(f"calibration_not_verified:{scene.calibration_status}")
        if scene.degraded_mode_status in {DegradedModeStatus.DEGRADED, DegradedModeStatus.FAILED}:
            reasons.append(f"degraded_mode:{scene.degraded_mode_status.value}")

        non_metric_lanes = sum(1 for ln in scene.lane_boundaries if ln.get("is_metric") is False)
        metric_lanes = sum(1 for ln in scene.lane_boundaries if ln.get("is_metric") is True)
        if non_metric_lanes > 0:
            reasons.append(f"non_metric_lanes_present:{non_metric_lanes}")
        if scene.lane_topology_status in {"unknown", "ambiguous"}:
            reasons.append(f"lane_topology_{scene.lane_topology_status}")

        stale_comps: list[str] = []
        failed_comps: list[str] = []
        for cname, fr in scene.component_freshness.items():
            if fr.validity_status in {ValidityStatus.ERROR, ValidityStatus.INVALID, ValidityStatus.MISSING}:
                failed_comps.append(f"{cname}:{fr.validity_status.value}")
            elif fr.is_stale or fr.validity_status == ValidityStatus.STALE:
                stale_comps.append(cname)
                if (fr.age_sec is not None and fr.age_sec > max_age_sec) or (fr.frame_lag is not None and fr.frame_lag > max_frame_lag):
                    reasons.append(f"stale_component_exceeded:{cname}")
        if failed_comps:
            reasons.append("missing_or_failed_components:" + ",".join(failed_comps))

        non_elev_unresolved = [
            o for o in scene.image_plane_only_objects
            if o.canonical_class not in {"traffic_light", "stop_sign"}
        ]
        if non_elev_unresolved:
            reasons.append(f"unresolved_road_objects_present:{len(non_elev_unresolved)}")

        # Would this scene satisfy purely spatial prerequisites IF it were synthetic simulation?
        sim_spatial_ok = (
            scene.spatial_mode == SpatialMode.METRIC_ESTIMATED
            and scene.calibration_status == "verified"
            and scene.degraded_mode_status != DegradedModeStatus.FAILED
            and non_metric_lanes == 0
            and not any(r.startswith("stale_component_exceeded") for r in reasons)
        )

        return RealReplayEligibilityReport(
            stream_id=scene.stream_id,
            frame_id=scene.frame_id,
            source_timestamp_sec=float(scene.source_timestamp),
            camera_profile_id=scene.camera_profile_id,
            spatial_mode=scene.spatial_mode.value,
            calibration_status=scene.calibration_status,
            degraded_mode_status=scene.degraded_mode_status.value,
            lane_topology_status=scene.lane_topology_status,
            spatial_object_count=len(scene.spatial_objects),
            image_plane_only_object_count=len(scene.image_plane_only_objects),
            non_metric_lane_count=non_metric_lanes,
            metric_lane_count=metric_lanes,
            stale_components=tuple(stale_comps),
            failed_or_missing_components=tuple(failed_comps),
            is_calibrated_probability_interval=bool(scene.uncertainty.is_calibrated_probability_interval),
            planning_eligible_for_simulation_if_synthetic=sim_spatial_ok,
            planning_blocked_real_footage=True,
            eligibility_failure_reasons=tuple(reasons),
            emitted_trajectory=None,
        )

    def adapt_bev_scene(
        self,
        scene: BEVSceneFrame,
        payload: BEVScenePayload | None = None,
        *,
        simulation_run_id: str,
        scenario_id: str,
        ego_state: SimEgoState | None,
        route_intent: RouteIntent | None,
        vehicle_dimensions: VehicleDimensions | None = None,
        is_real_world_footage: bool = True,
        simulator_authorization: object | None = None,
        reliable_object_range_m: float = 26.0,
        known_free_polygons_xy: list[list[list[float]]] | None = None,
    ) -> PlanningSceneContext:
        """Convert external BEV frames to passive replay, including callers using legacy ingress flags."""

        # Convert spatial objects — strictly preserving uncertainty & metric vs non-metric separation
        obstacles: list[SimObstacleObservation] = []
        for obj in scene.spatial_objects:
            is_metric = scene.spatial_mode == SpatialMode.METRIC_ESTIMATED and obj.position_x_forward_m is not None
            fp = obj.estimated_footprint_lwh_m or (4.4, 1.85, 1.5)
            unc = obj.covariance_or_error_bounds or {}
            age = float(obj.freshness.get("age_sec") or 0.0)
            is_stale = bool(obj.freshness.get("is_stale", False))
            obstacles.append(
                SimObstacleObservation(
                    object_id=obj.object_id,
                    canonical_class=obj.canonical_class,
                    x_m=obj.position_x_forward_m if is_metric else None,
                    y_m=obj.position_y_lateral_m if is_metric else None,
                    length_m=float(fp[0]),
                    width_m=float(fp[1]),
                    yaw_rad=0.0,
                    vx_mps=None,
                    vy_mps=None,
                    velocity_provenance=VelocityProvenance.UNKNOWN,
                    observation_status=obj.observation_status,
                    sigma_x_m=float(unc.get("sigma_x_m") or 0.5),
                    sigma_y_m=float(unc.get("sigma_y_m") or 0.25),
                    bound_x_m=float(unc.get("bound_x_m") or 1.0),
                    bound_y_m=float(unc.get("bound_y_m") or 0.5),
                    age_sec=age,
                    is_stale=is_stale,
                    is_metric=is_metric,
                    is_unresolved_image_plane=False,
                    is_calibrated_probability_interval=False,
                    uncertainty_reasons=tuple(obj.uncertainty_reasons),
                    provenance={"projection_method": obj.projection_method},
                )
            )

        unresolved = [
            {
                "object_id": o.object_id,
                "canonical_class": o.canonical_class,
                "position_validity": o.position_validity,
                "uncertainty_reasons": list(o.uncertainty_reasons),
            }
            for o in scene.image_plane_only_objects
        ]

        # Build explicit occupancy: Phase 03 observed_road_region -> OBSERVED_SEMANTIC_ROAD (NEVER KNOWN_FREE!)
        sem_road_polys: list[list[list[float]]] = []
        if scene.observed_road_region.available and scene.observed_road_region.polygon_xy:
            sem_road_polys.append(scene.observed_road_region.polygon_xy)
        occlusion_types = {"occlusion", "occluded"}
        unk_polys = [u.polygon_xy for u in scene.unknown_regions if u.polygon_xy and u.region_type not in occlusion_types]
        occluded_polys = [u.polygon_xy for u in scene.unknown_regions if u.polygon_xy and u.region_type in occlusion_types]

        max_ipm = scene.valid_projection_region.max_reliable_x_m
        eff_range = min(float(max_ipm), reliable_object_range_m) if max_ipm is not None else reliable_object_range_m

        _, occ_evidence = self.occ_builder.build(
            observed_semantic_road_polygons_xy=sem_road_polys,
            unknown_regions_xy=unk_polys,
            occluded_regions_xy=occluded_polys,
            obstacles=obstacles,
            reliable_range_x_m=eff_range,
            unresolved_image_plane_count=len(unresolved),
        )

        # Verify non-metric lanes stay flagged non-metric in warnings & metadata
        warnings = list(scene.warnings)
        non_metric_lanes = [ln for ln in scene.lane_boundaries if ln.get("is_metric") is False]
        if non_metric_lanes:
            warnings.append(f"non_metric_lanes_rejected_for_metric_planning:{len(non_metric_lanes)}")

        return PlanningSceneContext(
            simulation_run_id=simulation_run_id,
            scenario_id=scenario_id,
            frame_id=scene.frame_id,
            simulation_timestamp_sec=float(scene.source_timestamp),
            operating_mode=OperatingMode.OFFLINE_REAL_REPLAY,
            spatial_mode=scene.spatial_mode,
            calibration_status=scene.calibration_status,
            coordinate_frame=scene.coordinate_frame,
            source_bev_schema_version=scene.schema_version,
            source_bev_stream_id=scene.stream_id,
            source_bev_frame_id=scene.frame_id,
            provenance={
                "source_kind": "bev_scene_frame",
                "simulator_authorized": False,
                "simulator_authorization_verified": False,
                "simulation_only": False,
                "is_real_world_footage": True,
                "contains_ground_truth": False,
                "polygons_in_ego_frame": True,
                "camera_profile_id": scene.camera_profile_id,
                "adapted_from_bev_schema": scene.schema_version,
            },
            ego_state=ego_state,
            vehicle_dimensions=vehicle_dimensions or VehicleDimensions(),
            route_intent=route_intent,
            map_constraints={
                "non_metric_lane_count": len(non_metric_lanes),
                "metric_lane_count": len(scene.lane_boundaries) - len(non_metric_lanes),
            },
            obstacles=_obstacles_in_world(obstacles, ego_state),
            unresolved_image_plane_objects=unresolved,
            occupancy_evidence=occ_evidence,
            component_freshness=dict(scene.component_freshness),
            degraded_mode_status=scene.degraded_mode_status,
            lane_topology_status=scene.lane_topology_status,
            uncertainty_assumptions={
                "is_calibrated_probability_interval": False,
                "source_reliability": scene.uncertainty.overall_reliability,
                "calibration_uncertainty_summary": dict(scene.uncertainty.calibration_uncertainty_summary),
            },
            motion_evidence={"ego_motion_source": scene.ego_motion_source},
            warnings=warnings,
        )

    def adapt_simulated_bev_scene(
        self, sim_input: SimulatedBEVSceneInput, *, ego_state: SimEgoState, route_intent: RouteIntent,
        vehicle_dimensions: VehicleDimensions | None = None,
    ) -> PlanningSceneContext:
        """Adapt a simulator-produced observation while keeping its occupancy raster ego-local."""
        if type(sim_input) is not SimulatedBEVSceneInput or not sim_input._is_sealed():
            raise ValueError("Synthetic BEV input must come from SyntheticBEVSimulatorSession")
        _, occupancy = self.occ_builder.build(
            observed_semantic_road_polygons_xy=[sim_input.road_polygon_xy] if sim_input.road_polygon_xy else [],
            obstacles=sim_input.obstacles_ego_local,
            reliable_range_x_m=sim_input.reliable_range_x_m,
        )
        context = PlanningSceneContext(
            simulation_run_id=sim_input.simulation_run_id, scenario_id=sim_input.scenario_id,
            frame_id=sim_input.frame_id, simulation_timestamp_sec=sim_input.timestamp_sec,
            operating_mode=OperatingMode.SIM_PERCEPTION, spatial_mode=SpatialMode.METRIC_ESTIMATED,
            calibration_status="verified", source_bev_schema_version=SPATIAL_SCHEMA_VERSION,
            source_bev_stream_id=sim_input.source_stream_id, source_bev_frame_id=sim_input.frame_id,
            provenance={"source_kind": "bev_scene_frame", "simulator_authorized": True,
                        "simulator_authorization_verified": True, "simulation_only": True, "is_real_world_footage": False,
                        "contains_ground_truth": False, "polygons_in_ego_frame": True},
            ego_state=ego_state, route_intent=route_intent, vehicle_dimensions=vehicle_dimensions or VehicleDimensions(),
            obstacles=_obstacles_in_world(sim_input.obstacles_ego_local, ego_state), occupancy_evidence=occupancy,
            component_freshness={
                name: ComponentFreshness(name, sim_input.frame_id, sim_input.timestamp_sec, 0, 0.0, False, ValidityStatus.VALID)
                for name in ("detection", "tracking", "segmentation")
            },
            motion_evidence={"ego_motion_source": "simulation"},
        )
        # Keep the in-process seal outside the serialized context.
        context._simulated_bev_input = sim_input
        return context
