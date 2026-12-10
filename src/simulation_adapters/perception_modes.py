"""Phase 05 sensor observations with evaluator telemetry outside the planning context."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from math import cos, hypot, sin, sqrt
from typing import TYPE_CHECKING, Any

import numpy as np

from simulation.actors.occlusion import OcclusionAnalyzer
from simulation.actors.traffic import ActorKinematics
from simulation.scenarios.phase05_catalog import Phase05FaultInjection, Phase05ScenarioSpec
from simulation.sensors.virtual_camera import PerspectiveVirtualCamera, VirtualCameraFrame
from simulation.world.road import SyntheticRoadWorld
from src.contracts.perception import ComponentFreshness, ValidityStatus
from src.contracts.planning import (
    OccupancyEvidence,
    OperatingMode,
    PlanningSceneContext,
    RouteIntent,
    SimEgoState,
    SimObstacleObservation,
    VelocityProvenance,
)
from src.contracts.simulation import SimulationMode, VehicleParameters, WorldSnapshot, _finite
from src.contracts.spatial import SpatialMode
from src.planning.occupancy import OccupancyBuilder, OccupancyConfig
from src.safety.containment import SimulationContainmentGuard

from .planner_control_adapter import SimulatorFaultPolicy

if TYPE_CHECKING:
    from simulation.sensors.neural_bridge import NeuralCameraPerceptionBridge

_NOISE_FAULTS = ("phase03_localization_noise", "perception_noise_burst")
_MOTION_FREEZE_FAULTS = ("stale_detection", "perception_dropout", "sensor_freeze")
PERCEPTION_FAULT_TYPES = frozenset({
    *_NOISE_FAULTS, *_MOTION_FREEZE_FAULTS, "stale_segmentation", "false_positive_obstacle",
    "force_unknown_velocity", "missing_calibration", "stream_reset", "sensor_delay", "actor_occlusion",
})
_CONTEXT_FAULTS = PERCEPTION_FAULT_TYPES - {"sensor_delay"}
_COMPONENTS = ("segmentation", "detection", "tracking")
_TRACK_WINDOW_SIZE = 6

@dataclass(frozen=True)
class PerceptionObservation:
    context: PlanningSceneContext
    physics_step_index: int
    stream_generation: int
    telemetry: dict[str, Any]
    camera_frame: VirtualCameraFrame | None = None
    overlay_rgb: np.ndarray | None = None

    @property
    def source_timestamp_sec(self) -> float:
        return self.context.simulation_timestamp_sec

    def age_at(self, now: float) -> float:
        return round(now - self.source_timestamp_sec, 9)


@dataclass
class _Track:
    samples: deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=_TRACK_WINDOW_SIZE))
    count: int = 0


def _world_to_ego(x: float, y: float, ego: SimEgoState) -> tuple[float, float]:
    c, s = cos(ego.yaw_rad), sin(ego.yaw_rad)
    dx, dy = x - ego.x_m, y - ego.y_m
    return dx * c + dy * s, -dx * s + dy * c


def _ego_to_world(x: float, y: float, ego: SimEgoState) -> tuple[float, float]:
    c, s = cos(ego.yaw_rad), sin(ego.yaw_rad)
    return ego.x_m + x * c - y * s, ego.y_m + x * s + y * c


def _retarget_polygons(poly_list: list[list[list[float]]], source: SimEgoState, target: SimEgoState) -> list[list[list[float]]]:
    return [[list(_world_to_ego(*_ego_to_world(x, y, source), target)) for x, y in poly] for poly in poly_list]


class PerceptionObservationGenerator:
    """Generate sensor-rate observations and deliver them by simulation timestamp."""

    def __init__(
        self,
        scenario: Phase05ScenarioSpec,
        road: SyntheticRoadWorld,
        *,
        simulation_mode: SimulationMode = SimulationMode.SIM_ORACLE,
        vehicle_params: VehicleParameters | None = None,
        occupancy_config: OccupancyConfig | None = None,
        fault_policy: SimulatorFaultPolicy | None = None,
        neural_bridge: NeuralCameraPerceptionBridge | None = None,
        virtual_camera: PerspectiveVirtualCamera | None = None,
        sensor_hz: float = 10.0,
        seed: int = 42,
        phase07r_evaluation: bool = False,
    ) -> None:
        self.mode = SimulationMode(simulation_mode)
        self.scenario, self.road = scenario, road
        self.policy = fault_policy or SimulatorFaultPolicy()
        self.camera = virtual_camera or getattr(neural_bridge, "virtual_camera", None) or PerspectiveVirtualCamera()
        self.neural_bridge = neural_bridge
        self.phase07r_evaluation = phase07r_evaluation
        if self.mode is SimulationMode.SIM_NEURAL_CAMERA and neural_bridge is None:
            from simulation.sensors.neural_bridge import NeuralCameraPerceptionBridge

            self.neural_bridge = NeuralCameraPerceptionBridge(self.camera, fps=sensor_hz)
        self._dimensions = (vehicle_params or VehicleParameters()).to_vehicle_dimensions()
        occ = occupancy_config or OccupancyConfig()
        self._occupancy = OccupancyBuilder(replace(occ, enable_occlusion_shadows=False))
        self._occlusion = OcclusionAnalyzer(max_range_m=occ.x_max_m)
        self._actor_specs = {actor.actor_id: actor for actor in scenario.actors}
        self._route = RouteIntent(
            route_id=road.spec.road_id, reference_path_xy=road.planner_waypoints_xy(),
            target_speed_mps=scenario.target_speed_mps, corridor_half_width_m=road.spec.corridor_half_width_m,
        )
        self._corridor = road.corridor_polygon_world(extra_margin_m=0.0)
        self.reset(seed)

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._frame_id = 0
        self._stream_generation = 0
        self._reset_active = False
        self._tracks: dict[str, _Track] = {}
        self._pending: deque[PerceptionObservation] = deque()
        self._previous_context: PlanningSceneContext | None = None
        self.latest_observation: PerceptionObservation | None = None
        self.latest_camera_frame: VirtualCameraFrame | None = None
        self.latest_overlay_rgb: np.ndarray | None = None

    def _estimate_velocity(self, object_id: str, now: float, x: float, y: float) -> tuple[float | None, float | None]:
        track = self._tracks.setdefault(object_id, _Track())
        if track.samples and now - track.samples[-1][0] > 0.65:
            track = self._tracks[object_id] = _Track()
        track.samples.append((now, x, y))
        track.count += 1
        mode = self.policy.velocity_estimator_mode
        if mode == "raw_finite_diff" or (mode == "startup_warmup" and self.policy.startup_warmup_frames == 0):
            if len(track.samples) < 2:
                return None, None
            last_t, last_x, last_y = track.samples[-2]
            return (x - last_x) / (now - last_t), (y - last_y) / (now - last_t)
        min_samples = self.policy.noise_aware_min_samples if mode == "noise_aware_regression" else 2
        if len(track.samples) < min_samples or (mode == "startup_warmup" and track.count <= self.policy.startup_warmup_frames):
            return None, None

        samples = np.asarray(track.samples)
        t = samples[:, 0] - samples[:, 0].mean()
        xy = samples[:, 1:] - samples[:, 1:].mean(axis=0)
        time_ss = float(t @ t)
        vx, vy = velocity = t @ xy / time_ss
        if mode == "noise_aware_regression":
            residual = xy - t[:, None] * velocity
            sigma_v = sqrt(float(np.sum(residual**2)) / ((len(samples) - 2) * time_ss))
            if sigma_v > self.policy.noise_aware_max_vel_std_mps:
                return None, None
        return float(vx), float(vy)

    def _noisy_obstacle(
        self, obs: SimObstacleObservation, ego: SimEgoState, scale: float,
    ) -> SimObstacleObservation:
        assert obs.x_m is not None and obs.y_m is not None
        x, y = _world_to_ego(obs.x_m, obs.y_m, ego)
        sigma_x, sigma_y = scale * (0.25 + 0.03 * max(0.0, x)), scale * (0.12 + 0.015 * max(0.0, x))
        bound_x, bound_y = 1.96 * sigma_x, 1.96 * sigma_y
        nx, ny = self._rng.normal(scale=(sigma_x, sigma_y))
        nx, ny = float(np.clip(nx, -bound_x, bound_x)), float(np.clip(ny, -bound_y, bound_y))
        wx, wy = _ego_to_world(x + nx, y + ny, ego)
        return replace(
            obs, x_m=wx, y_m=wy, sigma_x_m=sigma_x, sigma_y_m=sigma_y,
            bound_x_m=bound_x, bound_y_m=bound_y, polygon_xy=None,
            uncertainty_reasons=(*obs.uncertainty_reasons, "phase03_position_noise_envelope"),
            is_calibrated_probability_interval=False,
        )

    def _analytic_context(
        self, snapshot: WorldSnapshot, actors: Sequence[ActorKinematics], ego: SimEgoState, frame_id: int,
        faults: Mapping[str, Mapping[str, Any]], freeze_motion: bool,
    ) -> tuple[PlanningSceneContext, dict[str, Any]]:
        oracle = self.mode is SimulationMode.SIM_ORACLE
        now = snapshot.sim_time_sec
        noise = faults.get("perception_noise_burst")
        scale = noise.get("scale", 2.0) if noise is not None else (
            1.0 if "phase03_localization_noise" in faults else (0.0 if oracle else 0.20)
        )
        reports, shadows = {}, []
        if not oracle and not freeze_motion:
            reports, shadows = self._occlusion.analyze(
                sensor_x_m=ego.x_m, sensor_y_m=ego.y_m, sensor_yaw_rad=ego.yaw_rad, actors=actors,
            )
        observations, velocity_errors = [], {}
        for actor in (() if freeze_motion else actors):
            spec = self._actor_specs[actor.actor_id]
            visibility = reports.get(actor.actor_id)
            if frame_id in spec.drop_frames or (visibility is not None and visibility.visibility_ratio < 0.20):
                continue
            if "actor_occlusion" in faults:
                max_visible_x = faults["actor_occlusion"].get("distance_m", 18.0)
                if _world_to_ego(actor.x_m, actor.y_m, ego)[0] >= max_visible_x:
                    continue
            switched = spec.track_id_switch_sec is not None and now >= spec.track_id_switch_sec
            oid = (spec.switched_actor_id or actor.actor_id) if switched else actor.actor_id
            observation = SimObstacleObservation(
                oid, actor.canonical_class, actor.x_m, actor.y_m, actor.length_m, actor.width_m, actor.yaw_rad,
                provenance={"geometry_source": "simulator_oracle" if oracle else "synthetic_sensor_estimate"},
            )
            if scale > 0.0:
                observation = self._noisy_obstacle(observation, ego, scale)
            vx, vy = None, None
            forced_unknown = spec.hide_velocity_even_in_oracle or "force_unknown_velocity" in faults
            if not forced_unknown:
                if oracle:
                    vx, vy = actor.vx_mps, actor.vy_mps
                else:
                    assert observation.x_m is not None and observation.y_m is not None
                    vx, vy = self._estimate_velocity(oid, now, observation.x_m, observation.y_m)
            if vx is not None and vy is not None:
                observation = replace(
                    observation, vx_mps=vx, vy_mps=vy, velocity_provenance=(
                        VelocityProvenance.SIMULATOR_GROUND_TRUTH if oracle else VelocityProvenance.ESTIMATED_METRIC_TRACK
                    ),
                )
                if not oracle:
                    velocity_errors[oid] = (vx - actor.vx_mps, vy - actor.vy_mps)
            observations.append(observation)

        occ = self._occupancy.config
        corridor = [[list(_world_to_ego(x, y, ego)) for x, y in self._corridor]]
        evidence = OccupancyEvidence(
            occ.x_min_m, occ.x_max_m, occ.y_min_m, occ.y_max_m, occ.resolution_m,
            known_free_polygons_xy=corridor if oracle else [],
            observed_semantic_road_polygons_xy=[] if oracle else corridor,
            unknown_regions_xy=[[list(_world_to_ego(x, y, ego)) for x, y in poly] for poly in self.road.spec.unknown_regions_xy],
            occluded_regions_xy=[[list(_world_to_ego(x, y, ego)) for x, y in poly] for poly in shadows],
            outside_valid_range_x_m=occ.x_max_m if oracle else occ.default_reliable_range_m,
        )
        light = snapshot.traffic_light_state
        context = PlanningSceneContext(
            simulation_run_id=snapshot.simulation_run_id, scenario_id=snapshot.scenario_id,
            frame_id=frame_id, simulation_timestamp_sec=now,
            operating_mode=OperatingMode.SIM_ORACLE if oracle else OperatingMode.SIM_PERCEPTION,
            spatial_mode=SpatialMode.METRIC_ESTIMATED, calibration_status="verified",
            source_bev_stream_id=f"phase05_sensor_{self._stream_generation}",
            provenance={"contains_ground_truth": oracle, "simulation_only": True, "polygons_in_ego_frame": True,
                        "is_real_world_footage": False},
            ego_state=ego, vehicle_dimensions=self._dimensions,
            route_intent=replace(self._route, synthetic_traffic_control=light,
                                 stop_line_s_m=snapshot.stop_line_s_m if light in {"red", "yellow"} else None),
            obstacles=observations, occupancy_evidence=evidence,
            component_freshness={
                name: ComponentFreshness(name, frame_id, now, 0, 0.0, False, ValidityStatus.VALID) for name in _COMPONENTS
            },
        )
        return context, {"velocity_errors_mps": velocity_errors}

    def _neural_context(
        self, snapshot: WorldSnapshot, actors: Sequence[ActorKinematics], ego: SimEgoState, frame_id: int,
    ) -> tuple[PlanningSceneContext, dict[str, Any], VirtualCameraFrame, np.ndarray]:
        from inference.visualizer import render_segmentation_overlay
        from inference.visualizer_v2 import draw_detections
        from simulation.sensors.neural_bridge import evaluate_neural_frame_against_gt

        assert self.neural_bridge is not None
        true_ego = snapshot.ego_true
        frame, gt = self.camera.render(
            frame_id=frame_id, timestamp_sec=snapshot.sim_time_sec,
            ego_x_m=true_ego.x_m, ego_y_m=true_ego.y_m, ego_yaw_rad=true_ego.yaw_rad,
            road=self.road, actors=actors, lighting_override=self.scenario.lighting_preset,
        )
        output = self.neural_bridge.process_frame(
            frame, ego_observed=ego, route_intent=self._route, vehicle_dimensions=self._dimensions,
            simulation_run_id=snapshot.simulation_run_id, scenario_id=snapshot.scenario_id,
        )
        context = output.planning_context
        if context.operating_mode is not OperatingMode.SIM_PERCEPTION or not SimulationContainmentGuard.check(context).allowed_to_plan:
            raise ValueError("neural bridge must supply contained simulated perception evidence")
        metrics = evaluate_neural_frame_against_gt(output, gt)
        ious = metrics.get("seg_class_ious", {})
        metrics = {
            **metrics, "road_iou": ious.get("road"), "lane_iou": ious.get("lane_markings"),
            "movable_iou": ious.get("movable"), "bev_obj_pos_err_m": metrics.get("metric_localization_error_m"),
            "latency_ms": output.perception_latency_ms + output.fusion_latency_ms,
        }
        pf = output.perception_frame
        if self.phase07r_evaluation:
            from src.contracts.perception import BoundingBoxXYXY
            from src.evaluation.semantic_metrics import LabeledBox, detection_summary

            predictions = [LabeledBox(d.canonical_class, d.bbox) for d in pf.detection.detections] if pf.detection else []
            annotations = [LabeledBox(g.canonical_class, BoundingBoxXYXY(*g.bbox_xyxy), hypot(g.ground_x_ego_m, g.ground_y_ego_m),
                                      g.visibility_ratio) for g in gt.object_annotations
                           if g.visibility_ratio >= .20 and g.canonical_class != "barrier"]
            metrics["semantic_evaluation"] = detection_summary([(predictions, annotations)])
        overlay = frame.rgb_image.copy()
        if pf.segmentation is not None and pf.segmentation.class_mask.shape == overlay.shape[:2]:
            overlay = render_segmentation_overlay(overlay, pf.segmentation.class_mask)
        if pf.detection is not None:
            overlay = draw_detections(overlay, pf.detection.detections)
        self.latest_camera_frame, self.latest_overlay_rgb = frame, overlay
        return context, {"neural_metrics": metrics}, frame, overlay

    def _apply_faults(
        self, context: PlanningSceneContext, faults: Mapping[str, Mapping[str, Any]],
        freeze_motion: bool, neural: bool,
    ) -> PlanningSceneContext:
        # Copy the bridge output with its in-process seal when explicitly perturbing predictions.
        if neural:
            context = copy(context)
        ego = context.ego_state
        assert ego is not None
        previous = self._previous_context
        prev_evidence = previous.occupancy_evidence if previous is not None else None
        evidence = context.occupancy_evidence
        if evidence is not None:
            evidence = replace(evidence, state_grid=None)
        context.warnings = [*context.warnings, *(name for name in faults if name in _CONTEXT_FAULTS)]
        context.component_freshness = dict(context.component_freshness)
        context.obstacles = list(context.obstacles)

        for name in _COMPONENTS:
            frozen = ("stale_segmentation" in faults or "sensor_freeze" in faults) if name == "segmentation" else freeze_motion
            if not frozen:
                continue
            last = previous.component_freshness.get(name) if previous is not None else None
            frame_id, t_sec = context.frame_id, context.simulation_timestamp_sec
            if last is None:
                last = ComponentFreshness(name, frame_id, t_sec, 0, 0.0, True, ValidityStatus.MISSING)
            context.component_freshness[name] = replace(
                last, frame_lag=frame_id - last.source_frame_id if last.source_frame_id is not None else last.frame_lag,
                age_sec=round(t_sec - last.source_timestamp, 9) if last.source_timestamp is not None else last.age_sec,
                is_stale=True, validity_status=(ValidityStatus.MISSING if last.validity_status is ValidityStatus.MISSING
                                                else ValidityStatus.STALE),
            )
            if name == "segmentation" and evidence is not None:
                for field_name in ("known_free_polygons_xy", "observed_semantic_road_polygons_xy", "unknown_regions_xy"):
                    polygons = (_retarget_polygons(getattr(prev_evidence, field_name), previous.ego_state, ego)
                                if prev_evidence is not None and previous is not None and previous.ego_state is not None else [])
                    setattr(evidence, field_name, polygons)

        if freeze_motion:
            age = context.component_freshness["detection"].age_sec or 0.0
            old_obstacles = previous.obstacles if previous is not None else []
            context.obstacles = [replace(obs, is_stale=True, age_sec=max(age, obs.age_sec)) for obs in old_obstacles]
            context.unresolved_image_plane_objects = list(previous.unresolved_image_plane_objects) if previous else []
            if evidence is not None:
                evidence.occluded_regions_xy = (
                    _retarget_polygons(prev_evidence.occluded_regions_xy, previous.ego_state, ego)
                    if prev_evidence is not None and previous is not None and previous.ego_state is not None else []
                )
        elif neural and any(fault in faults for fault in _NOISE_FAULTS):
            scale = faults.get("perception_noise_burst", {}).get("scale", 2.0 if "perception_noise_burst" in faults else 1.0)
            context.obstacles = [
                self._noisy_obstacle(obs, ego, scale) if obs.is_metric else obs for obs in context.obstacles
            ]

        if "actor_occlusion" in faults and evidence is not None:
            params = faults["actor_occlusion"]
            distance = params.get("distance_m", 18.0)
            context.obstacles = [
                obs for obs in context.obstacles
                if obs.x_m is None or obs.y_m is None or _world_to_ego(obs.x_m, obs.y_m, ego)[0] < distance
            ]
            if distance < evidence.x_max_m:
                evidence.occluded_regions_xy = [
                    *evidence.occluded_regions_xy, [[distance, -2.0], [distance, 2.0],
                                                    [evidence.x_max_m, 8.0], [evidence.x_max_m, -8.0]],
                ]
        if "false_positive_obstacle" in faults and not freeze_motion:
            params = faults["false_positive_obstacle"]
            x, y = _ego_to_world(params.get("dx_m", 22.0), params.get("dy_m", 0.0), ego)
            context.obstacles.append(
                SimObstacleObservation("phase05_phantom", "car", x, y, 4.5, 1.9, ego.yaw_rad,
                                       bound_x_m=0.5, bound_y_m=0.25, provenance={"geometry_source": "injected_phantom"})
            )
        if "force_unknown_velocity" in faults:
            context.obstacles = [
                replace(obs, vx_mps=None, vy_mps=None, velocity_provenance=VelocityProvenance.UNKNOWN,
                        uncertainty_reasons=(*obs.uncertainty_reasons, "force_unknown_velocity"))
                for obs in context.obstacles
            ]
        if "missing_calibration" in faults:
            context.calibration_status = "missing"
            context.spatial_mode = SpatialMode.IMAGE_PLANE_ONLY
            context.obstacles = []
            evidence = None
        context.occupancy_evidence = evidence
        return context

    def observe(
        self, snapshot: WorldSnapshot, actors: Sequence[ActorKinematics], *, faults: Sequence[Phase05FaultInjection] = (),
    ) -> PerceptionObservation | None:
        active = {fault.fault_type: fault.params for fault in faults if fault.fault_type in PERCEPTION_FAULT_TYPES}
        neural = self.mode is SimulationMode.SIM_NEURAL_CAMERA
        reset_active = "stream_reset" in active
        if reset_active and not self._reset_active:
            self._stream_generation += 1
            self._tracks.clear()
            self._pending.clear()
            self._previous_context = self.latest_observation = None
            if neural:
                assert self.neural_bridge is not None
                self.neural_bridge.reset(simulation_run_id=snapshot.simulation_run_id, scenario_id=snapshot.scenario_id)
        self._reset_active = reset_active

        frame_id = self._frame_id
        self._frame_id += 1
        now = snapshot.sim_time_sec
        ego = snapshot.ego_observed.to_sim_ego_state()
        freeze_motion = any(fault in active for fault in _MOTION_FREEZE_FAULTS)
        frame = overlay = None
        if neural:
            context, telemetry, frame, overlay = self._neural_context(snapshot, actors, ego, frame_id)
        else:
            context, telemetry = self._analytic_context(snapshot, actors, ego, frame_id, active, freeze_motion)
        perturbation = bool(_CONTEXT_FAULTS.intersection(active))
        if perturbation:
            context = self._apply_faults(context, active, freeze_motion, neural)
        if not neural or perturbation:
            evidence = context.occupancy_evidence
            if evidence is not None:
                cfg = replace(
                    self._occupancy.config, x_min_m=evidence.x_min_m, x_max_m=evidence.x_max_m,
                    y_min_m=evidence.y_min_m, y_max_m=evidence.y_max_m, resolution_m=evidence.resolution_m,
                )
                builder = self._occupancy if cfg == self._occupancy.config else OccupancyBuilder(cfg)
                _, context.occupancy_evidence = builder.build(
                    known_free_polygons_xy=evidence.known_free_polygons_xy,
                    observed_semantic_road_polygons_xy=evidence.observed_semantic_road_polygons_xy,
                    unknown_regions_xy=evidence.unknown_regions_xy, occluded_regions_xy=evidence.occluded_regions_xy,
                    obstacles=context.obstacles, reliable_range_x_m=evidence.outside_valid_range_x_m,
                    unresolved_image_plane_count=len(context.unresolved_image_plane_objects),
                    ego_pose=(ego.x_m, ego.y_m, ego.yaw_rad), polygons_in_ego_frame=True,
                )
        self._previous_context = context
        self._pending.append(PerceptionObservation(context, snapshot.step_index, self._stream_generation, telemetry, frame, overlay))
        delay = _finite("sensor delay_sec", active.get("sensor_delay", {}).get("delay_sec", 0.0), min_val=0.0)
        while self._pending and self._pending[0].age_at(now) >= delay:
            self.latest_observation = self._pending.popleft()
        return self.latest_observation
