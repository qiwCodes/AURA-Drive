"""Phase 07 Separately Versioned Neural Camera Perception Bridge (`NeuralCameraPerceptionBridgeV7`).

Preserves the frozen Phase 05 `simulation/sensors/neural_bridge.py` untouched while enabling
selectable, explicitly versioned Phase 07 inference backends, scheduling profiles, and opt-in
experimental research modules (Temporal Road Memory, Perception Robustness V7, Localization V7).

STRICT SAFETY & EPISTEMIC GUARANTEES:
- NEVER consumes hidden simulator Ground Truth (`CameraGroundTruthBundle`) inside perception,
  fusion, temporal memory, planning, or control.
- NEVER silently substitutes CPU execution when GPU acceleration is requested without explicit fallback.
- NEVER counts cached/reused frames as fresh neural inferences.
- NEVER converts historical road observations or unknown space into `known_free_simulation`.
- Always labels simulator-pose-assisted temporal road memory explicitly as `ideal_pose_assisted`.
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from simulation.sensors.neural_bridge import NeuralCameraStepOutput
from simulation.sensors.virtual_camera import PerspectiveVirtualCamera, VirtualCameraFrame
from src.contracts.perception import PerceptionFrame, ValidityStatus
from src.contracts.planning import (
    PlanningSceneContext,
    RouteIntent,
    SimEgoState,
    SimObstacleObservation,
    VehicleDimensions,
    VelocityProvenance,
)
from src.contracts.spatial import BEVSceneFrame, BEVScenePayload, SpatialMode
from src.fusion import (
    LaneReconstructionConfig,
    SpatialFusionConfig,
    SpatialSceneFuser,
    TemporalBEVConfig,
    UnavailableEgoMotionProvider,
)
from src.fusion.ego_motion import EgoMotionDelta, EgoMotionSource
from src.geometry import BEVGridSpec, RigidTransform, rotation_from_euler_zyx
from src.inference_backends import (
    FrameTimingBreakdown,
    InferenceBackendKind,
    Phase07PerceptionPipeline,
    SchedulingProfile,
    build_model_backend,
)
from src.inference_backends.exporters import DEFAULT_EXPORT_DIR
from src.planning.scene_adapter import Phase03SceneAdapter, SyntheticBEVSimulatorSession
from tools.demo_phase03 import _load_spatial_cfg


@dataclass(frozen=True)
class NeuralProfileV7Config:
    """Explicitly versioned configuration for Phase 07 neural camera execution."""

    profile_id: str = "phase07_pytorch_reference"
    seg_backend: InferenceBackendKind = InferenceBackendKind.PYTORCH_FROZEN_BASELINE
    det_backend: InferenceBackendKind = InferenceBackendKind.PYTORCH_FROZEN_BASELINE
    depth_backend: InferenceBackendKind = InferenceBackendKind.PYTORCH_FROZEN_BASELINE
    scheduling_profile: SchedulingProfile = SchedulingProfile.EVERY_FRAME
    export_dir: Path = DEFAULT_EXPORT_DIR
    device: str = "cuda"
    allow_cpu_fallback: bool = False
    sensor_fps: float = 10.0
    # Experimental research toggles (all strictly opt-in; default False for pure Workstream C parity!)
    enable_robustness_v7: bool = False
    enable_localization_v7: bool = False
    enable_temporal_road_memory: bool = False
    temporal_memory_pose_mode: str = "ideal_pose_assisted"  # "ideal_pose_assisted" | "noisy_odometry" | "unavailable"
    noisy_odom_sigma_xy_m: float = 0.08
    noisy_odom_sigma_yaw_rad: float = 0.008
    noisy_odom_seed: int = 707
    diagnostic_robustness_config: Any = None

    def __post_init__(self) -> None:
        if self.temporal_memory_pose_mode not in {"ideal_pose_assisted", "noisy_odometry", "unavailable"}:
            raise ValueError("Unknown temporal memory pose mode")


@dataclass(frozen=True)
class NeuralCameraStepOutputV7(NeuralCameraStepOutput):
    """Extended Phase 07 neural output preserving full NeuralCameraStepOutput contract."""

    profile_id: str = "phase07_pytorch_reference"
    timing_breakdown: FrameTimingBreakdown | None = None
    scene_adapt_latency_ms: float = 0.0
    provenance_summary: dict[str, Any] = field(default_factory=dict)
    raw_perception_frame: PerceptionFrame | None = None
    robustness_report: dict[str, Any] | None = None
    localization_v7_report: dict[str, Any] | None = None
    temporal_memory_summary: dict[str, Any] | None = None


def _ego_motion_from_states(
    prev_state: SimEgoState,
    curr_state: SimEgoState,
    dt_sec: float,
    *,
    noisy: bool = False,
    rng: np.random.Generator | None = None,
    sigma_xy_m: float = 0.08,
    sigma_yaw_rad: float = 0.008,
) -> tuple[EgoMotionDelta, float, float]:
    """Compute ego-local displacement from observed ego state (strictly labeled ideal-pose-assisted or noisy)."""
    if dt_sec <= 0.0 or not math.isfinite(dt_sec):
        return (
            EgoMotionDelta(
                source=EgoMotionSource.UNAVAILABLE,
                is_external_dataset_pose=False,
                is_metric=False,
                valid=False,
                reason="non_positive_dt",
            ),
            0.0,
            0.0,
        )
    dx_w = float(curr_state.x_m - prev_state.x_m)
    dy_w = float(curr_state.y_m - prev_state.y_m)
    c, s = math.cos(prev_state.yaw_rad), math.sin(prev_state.yaw_rad)
    dx_prev = dx_w * c + dy_w * s
    dy_prev = -dx_w * s + dy_w * c
    dyaw = math.atan2(
        math.sin(curr_state.yaw_rad - prev_state.yaw_rad),
        math.cos(curr_state.yaw_rad - prev_state.yaw_rad),
    )
    step_sigma_xy = 0.0
    step_sigma_yaw = 0.0
    if noisy and rng is not None:
        dx_prev += float(rng.normal(0.0, sigma_xy_m))
        dy_prev += float(rng.normal(0.0, sigma_xy_m))
        dyaw += float(rng.normal(0.0, sigma_yaw_rad))
        step_sigma_xy = sigma_xy_m
        step_sigma_yaw = sigma_yaw_rad

    # T_curr_from_prev maps static points from previous vehicle frame to current vehicle frame
    R_prev_from_curr = rotation_from_euler_zyx(0.0, 0.0, dyaw)
    t_prev = np.array([dx_prev, dy_prev, 0.0], dtype=np.float64)
    R_curr_from_prev = R_prev_from_curr.T
    t_curr_from_prev = -R_curr_from_prev @ t_prev
    T_curr_from_prev = RigidTransform(R_curr_from_prev, t_curr_from_prev)
    speed = math.hypot(dx_prev, dy_prev) / dt_sec
    delta = EgoMotionDelta(
        source=EgoMotionSource.SYNTHETIC_GROUND_TRUTH if not noisy else EgoMotionSource.VISUAL_ODOMETRY_ESTIMATED,
        is_external_dataset_pose=False,
        is_metric=True,
        valid=True,
        dt_sec=dt_sec,
        dx_forward_m=dx_prev,
        dy_lateral_m=dy_prev,
        dz_up_m=0.0,
        dyaw_rad=dyaw,
        dpitch_rad=0.0,
        droll_rad=0.0,
        speed_mps=speed,
        yaw_rate_rad_s=dyaw / dt_sec,
        T_curr_from_prev_vehicle=T_curr_from_prev,
        warnings=[
            "ideal_pose_assisted: simulator observed ego pose used for isolated temporal-memory research (NOT autonomous neural localization)."
            if not noisy
            else "noisy_odometry: perturbed simulator ego motion used for robustness testing."
        ],
    )
    return delta, step_sigma_xy, step_sigma_yaw


class NeuralCameraPerceptionBridgeV7:
    """Versioned Phase 07 neural camera perception & spatial fusion bridge."""

    def __init__(
        self,
        virtual_camera: PerspectiveVirtualCamera,
        config: NeuralProfileV7Config | None = None,
    ) -> None:
        self.virtual_camera = virtual_camera
        self.camera_profile = virtual_camera.profile
        self.config = config or NeuralProfileV7Config()
        self.device = self.config.device

        spatial_cfg = _load_spatial_cfg()
        bg, lc, tc = spatial_cfg["bev_grid"], spatial_cfg["lane_reconstruction"], spatial_cfg["temporal_bev"]
        self.grid_spec = BEVGridSpec(
            float(bg["x_min_m"]),
            float(bg["x_max_m"]),
            float(bg["y_min_m"]),
            float(bg["y_max_m"]),
            float(bg["resolution_m_per_cell"]),
        )

        seg = build_model_backend(
            "segmentation",
            self.config.seg_backend,
            export_dir=self.config.export_dir,
            device=self.config.device,
            allow_cpu_fallback=self.config.allow_cpu_fallback,
        )
        det = build_model_backend(
            "detection",
            self.config.det_backend,
            export_dir=self.config.export_dir,
            device=self.config.device,
            allow_cpu_fallback=self.config.allow_cpu_fallback,
        )
        dep = build_model_backend(
            "depth",
            self.config.depth_backend,
            export_dir=self.config.export_dir,
            device=self.config.device,
            allow_cpu_fallback=self.config.allow_cpu_fallback,
        )
        self.pipeline = Phase07PerceptionPipeline(
            seg,
            det,
            dep,
            scheduling_profile=self.config.scheduling_profile,
            sensor_fps=self.config.sensor_fps,
            compute_seg_top2=bool(self.config.enable_robustness_v7),
        )
        self.fuser = SpatialSceneFuser(
            SpatialFusionConfig(
                allow_non_metric_fitting=False,
                allow_non_metric_stabilization=False,
                lane_reconstruction=LaneReconstructionConfig(
                    min_component_area_px=int(lc["min_component_area_px"]),
                    min_bev_points=int(lc["min_bev_points"]),
                    min_x_span_m=float(lc["min_x_span_m"]),
                ),
                temporal_bev=TemporalBEVConfig(
                    filter_mode=str(tc.get("filter_mode", "adaptive_kalman_ema")),
                    base_ema_alpha=float(tc["base_ema_alpha"]),
                    min_ema_alpha=float(tc["min_ema_alpha"]),
                    max_ema_alpha=float(tc["max_ema_alpha"]),
                    max_missing_frames=int(tc["max_missing_frames"]),
                    max_stale_seconds=float(tc["max_stale_seconds"]),
                ),
            ),
            grid_spec=self.grid_spec,
        )
        self.scene_adapter = Phase03SceneAdapter()
        self._active_stream_id: str | None = None
        self._episode = 0
        self._session: SyntheticBEVSimulatorSession | None = None
        self._prev_ego_state: SimEgoState | None = None
        self._prev_timestamp: float | None = None
        self._rng = np.random.default_rng(self.config.noisy_odom_seed)

        # Optional Phase 07 research modules (loaded only when explicitly toggled!)
        self._robustness_cfg: Any = None
        self._robust_det_filter: Any = None
        self._robust_tracker: Any = None
        self._localizer_v7: Any = None
        self._temporal_memory: Any = None
        self._init_experimental_modules()

    def _init_experimental_modules(self) -> None:
        if self.config.enable_robustness_v7:
            from src.perception.robustness_v7 import PerceptionRobustnessConfig, RobustDetectionFilterV7
            from src.tracking.bytetrack import ByteTrackTracker

            self._robustness_cfg = self.config.diagnostic_robustness_config or PerceptionRobustnessConfig()
            self._robust_det_filter = RobustDetectionFilterV7(self._robustness_cfg)
            self._robust_tracker = ByteTrackTracker(default_fps=self.config.sensor_fps)
        if self.config.enable_localization_v7:
            from src.fusion.localization_v7 import LocalizationV7Config, SpatialLocalizerV7

            lcfg = LocalizationV7Config()
            self._localizer_v7 = SpatialLocalizerV7(lcfg)
        if self.config.enable_temporal_road_memory:
            from src.fusion.temporal_road_memory import (
                MemoryEgoMotionProvenance,
                TemporalRoadMemoryConfig,
                TemporalRoadMemoryMap,
            )

            prov_map = {
                "ideal_pose_assisted": MemoryEgoMotionProvenance.IDEAL_POSE_ASSISTED,
                "noisy_odometry": MemoryEgoMotionProvenance.NOISY_ODOMETRY,
                "unavailable": MemoryEgoMotionProvenance.UNAVAILABLE,
            }
            mcfg = TemporalRoadMemoryConfig(
                ego_motion_provenance=prov_map[self.config.temporal_memory_pose_mode]
            )
            self._temporal_memory = TemporalRoadMemoryMap(mcfg)

    def provenance_summary(self) -> dict[str, Any]:
        return {
            "profile_id": self.config.profile_id,
            "scheduling_profile": self.config.scheduling_profile.value,
            "models": self.pipeline.provenance_summary(),
            "experimental_toggles": {
                "enable_robustness_v7": self.config.enable_robustness_v7,
                "enable_localization_v7": self.config.enable_localization_v7,
                "enable_temporal_road_memory": self.config.enable_temporal_road_memory,
                "temporal_memory_pose_mode": self.config.temporal_memory_pose_mode if self.config.enable_temporal_road_memory else None,
            },
        }

    def reset(self, *, simulation_run_id: str, scenario_id: str) -> None:
        self._episode += 1
        stream_id = f"sim_neural_v7_{self.config.profile_id}_{simulation_run_id}_{scenario_id}_{self._episode}"
        self._active_stream_id = stream_id
        self.fuser.reset_stream(stream_id)
        self._prev_ego_state = None
        self._prev_timestamp = None
        self._rng = np.random.default_rng(self.config.noisy_odom_seed)
        if self._robust_det_filter is not None:
            self._robust_det_filter.reset(stream_id)
            self._robust_tracker.reset(stream_id)
        if self._temporal_memory is not None:
            self._temporal_memory.reset(reason=f"scenario_reset:{scenario_id}")
        self._session = SyntheticBEVSimulatorSession(
            simulation_run_id=simulation_run_id,
            scenario_id=scenario_id,
            source_stream_id=stream_id,
        )

    def process_frame(
        self,
        cam_frame: VirtualCameraFrame,
        *,
        ego_observed: SimEgoState,
        route_intent: RouteIntent,
        vehicle_dimensions: VehicleDimensions,
        simulation_run_id: str,
        scenario_id: str,
    ) -> NeuralCameraStepOutputV7:
        """Execute Phase 07 neural inference -> spatial fusion -> sealed simulated BEV context."""
        if (
            self._session is None
            or self._session.simulation_run_id != simulation_run_id
            or self._session.scenario_id != scenario_id
        ):
            self.reset(simulation_run_id=simulation_run_id, scenario_id=scenario_id)
        assert self._active_stream_id is not None and self._session is not None

        rgb_for_det = None
        robustness_report: dict[str, Any] | None = None
        if self.config.enable_robustness_v7 and self._robustness_cfg is not None:
            from src.perception.robustness_v7 import preprocess_rgb_for_robust_detection

            rgb_for_det, photo_meta = preprocess_rgb_for_robust_detection(cam_frame.rgb_image, self._robustness_cfg)
            robustness_report = {"photometric": photo_meta}

        t0 = time.perf_counter()
        raw_pf, timing = self.pipeline.process_rgb(
            cam_frame.rgb_image,
            stream_id=self._active_stream_id,
            frame_id=cam_frame.frame_id,
            timestamp=cam_frame.timestamp_sec,
            detection_rgb=rgb_for_det if rgb_for_det is not cam_frame.rgb_image else None,
        )
        perc_ms = (time.perf_counter() - t0) * 1000.0

        pf_for_fusion = raw_pf
        if self.config.enable_robustness_v7 and self._robustness_cfg is not None and self._robust_det_filter is not None:
            from src.perception.robustness_v7 import recover_hallucinated_my_car_segmentation

            seg_res = raw_pf.segmentation
            corr_seg = seg_res
            if seg_res is not None and seg_res.class_mask is not None:
                fixed_mask, hood_stats = recover_hallucinated_my_car_segmentation(
                    seg_res.class_mask,
                    self.pipeline.last_seg_top2,
                    self.camera_profile,
                    self._robustness_cfg,
                )
                corr_seg = replace(seg_res, class_mask=fixed_mask)
                assert robustness_report is not None
                robustness_report["ego_hood_recovery"] = hood_stats

            det_res = raw_pf.detection
            corr_det = det_res
            corr_trk = raw_pf.tracking
            if det_res is not None and det_res.validity_status == ValidityStatus.VALID:
                filt = self._robust_det_filter.filter_detections(
                    det_res.detections,
                    self.camera_profile,
                    cam_frame.rgb_image.shape[:2],
                    frame_id=cam_frame.frame_id,
                    timestamp=cam_frame.timestamp_sec,
                    seg_mask=corr_seg.class_mask if corr_seg is not None else None,
                )
                corr_det = replace(det_res, detections=list(filt.kept_detections))
                # Update tracker stream on filtered detections cleanly
                corr_trk = self._robust_tracker.update(
                    corr_det.detections,
                    cam_frame.frame_id,
                    cam_frame.timestamp_sec,
                    self._active_stream_id,
                    cam_frame.rgb_image.shape[:2],
                )
                assert robustness_report is not None
                robustness_report["detection_filter"] = filt.summary()
            else:
                corr_trk = self._robust_tracker.predict_only(
                    cam_frame.frame_id, cam_frame.timestamp_sec, self._active_stream_id, cam_frame.rgb_image.shape[:2],
                )
            pf_for_fusion = replace(raw_pf, segmentation=corr_seg, detection=corr_det, tracking=corr_trk)

        # Compute ego-motion delta ONLY when explicitly enabled for temporal-memory research
        unavailable_motion = UnavailableEgoMotionProvider().get_delta()
        ego_motion = unavailable_motion
        step_sigma_xy = 0.0
        step_sigma_yaw = 0.0
        if self.config.enable_temporal_road_memory and self._prev_ego_state is not None and self._prev_timestamp is not None:
            if self.config.temporal_memory_pose_mode != "unavailable":
                ego_motion, step_sigma_xy, step_sigma_yaw = _ego_motion_from_states(
                    self._prev_ego_state,
                    ego_observed,
                    cam_frame.timestamp_sec - self._prev_timestamp,
                    noisy=(self.config.temporal_memory_pose_mode == "noisy_odometry"),
                    rng=self._rng,
                    sigma_xy_m=self.config.noisy_odom_sigma_xy_m,
                    sigma_yaw_rad=self.config.noisy_odom_sigma_yaw_rad,
                )
        self._prev_ego_state = ego_observed
        self._prev_timestamp = cam_frame.timestamp_sec

        t1 = time.perf_counter()
        bev_scene, bev_payload = self.fuser.fuse(pf_for_fusion, self.camera_profile, unavailable_motion)
        fusion_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        neural_obs: list[SimObstacleObservation] = []
        loc_v7_report: dict[str, Any] | None = None
        if self.config.enable_localization_v7 and self._localizer_v7 is not None:
            dets_or_tracks = (
                list(pf_for_fusion.tracking.active_tracks)
                if pf_for_fusion.tracking is not None and pf_for_fusion.tracking.active_tracks
                else (list(pf_for_fusion.detection.detections) if pf_for_fusion.detection is not None else [])
            )
            seg_m = pf_for_fusion.segmentation.class_mask if pf_for_fusion.segmentation is not None else None
            loc_objs = [
                self._localizer_v7.localize_object(
                    item,
                    self.camera_profile,
                    cam_frame.rgb_image.shape[:2],
                    seg_mask=seg_m,
                    frame_id=cam_frame.frame_id,
                    timestamp=cam_frame.timestamp_sec,
                )
                for item in dets_or_tracks
            ]
            loc_v7_report = {
                "method": self._localizer_v7.config.method.value,
                "total_inputs": len(loc_objs),
                "resolved_count": sum(1 for o in loc_objs if not o.is_unresolved),
                "unresolved_count": sum(1 for o in loc_objs if o.is_unresolved),
            }
            for obj in loc_objs:
                if obj.is_unresolved or obj.position_x_forward_m is None or obj.position_y_lateral_m is None:
                    continue
                fp = obj.estimated_footprint_lwh_m or (4.4, 1.85, 1.5)
                neural_obs.append(
                    SimObstacleObservation(
                        object_id=obj.object_id,
                        canonical_class=obj.canonical_class,
                        x_m=float(obj.position_x_forward_m),
                        y_m=float(obj.position_y_lateral_m),
                        length_m=float(fp[0]),
                        width_m=float(fp[1]),
                        yaw_rad=0.0,
                        vx_mps=None,
                        vy_mps=None,
                        velocity_provenance=VelocityProvenance.UNKNOWN,
                        observation_status=obj.observation_status,
                        sigma_x_m=float(obj.sigma_x_m),
                        sigma_y_m=float(obj.sigma_y_m),
                        bound_x_m=float(obj.bound_x_95_m),
                        bound_y_m=float(obj.bound_y_95_m),
                        is_metric=True,
                        is_unresolved_image_plane=False,
                        is_calibrated_probability_interval=False,
                    )
                )
        else:
            for obj in bev_scene.spatial_objects:
                if bev_scene.spatial_mode != SpatialMode.METRIC_ESTIMATED:
                    continue
                if obj.position_x_forward_m is None or obj.position_y_lateral_m is None:
                    continue
                fp = obj.estimated_footprint_lwh_m or (4.4, 1.85, 1.5)
                unc = obj.covariance_or_error_bounds or {}
                sig_x = float(unc.get("sigma_x_m") or 0.8)
                sig_y = float(unc.get("sigma_y_m") or 0.35)
                bnd_x = float(unc.get("bound_x_m") or min(3.2, 1.96 * sig_x))
                bnd_y = float(unc.get("bound_y_m") or min(1.5, 1.96 * sig_y))
                neural_obs.append(
                    SimObstacleObservation(
                        object_id=obj.object_id,
                        canonical_class=obj.canonical_class,
                        x_m=float(obj.position_x_forward_m),
                        y_m=float(obj.position_y_lateral_m),
                        length_m=float(fp[0]),
                        width_m=float(fp[1]),
                        yaw_rad=0.0,
                        vx_mps=None,
                        vy_mps=None,
                        velocity_provenance=VelocityProvenance.UNKNOWN,
                        observation_status=obj.observation_status,
                        sigma_x_m=sig_x,
                        sigma_y_m=sig_y,
                        bound_x_m=bnd_x,
                        bound_y_m=bnd_y,
                        is_metric=True,
                        is_unresolved_image_plane=False,
                        is_calibrated_probability_interval=False,
                    )
                )

        road_poly: list[tuple[float, float]] = []
        if bev_scene.observed_road_region.available and bev_scene.observed_road_region.polygon_xy:
            road_poly = [(float(p[0]), float(p[1])) for p in bev_scene.observed_road_region.polygon_xy]

        temporal_mem_summary: dict[str, Any] | None = None
        extra_warnings: list[str] = []
        if self.config.enable_temporal_road_memory and self._temporal_memory is not None:
            mem_snap = self._temporal_memory.update(
                frame_id=cam_frame.frame_id,
                timestamp_sec=cam_frame.timestamp_sec,
                current_road_polygon_xy=road_poly,
                obstacles_ego_local=neural_obs,
                ego_motion=ego_motion,
                pose_sigma_xy_step_m=step_sigma_xy,
                pose_sigma_yaw_step_rad=step_sigma_yaw,
            )
            road_poly = self._temporal_memory.extract_conservative_road_polygon_xy(
                mem_snap, include_historical_near_field=(not bev_scene.image_plane_only_objects and
                                                         not (loc_v7_report and loc_v7_report["unresolved_count"]))
            )
            temporal_mem_summary = mem_snap.summary()
            extra_warnings.append(
                f"experimental_temporal_road_memory:{self.config.temporal_memory_pose_mode}"
            )

        max_ipm = bev_scene.valid_projection_region.max_reliable_x_m
        rel_range = min(float(max_ipm), 26.0) if max_ipm is not None else 26.0

        sealed_sim_input = self._session.emit_synthetic_scene(
            frame_id=cam_frame.frame_id,
            timestamp_sec=cam_frame.timestamp_sec,
            road_polygon_xy=road_poly,
            obstacles_ego_local=neural_obs,
            reliable_range_x_m=rel_range,
        )
        ctx = self.scene_adapter.adapt_simulated_bev_scene(
            sealed_sim_input,
            ego_state=ego_observed,
            route_intent=route_intent,
            vehicle_dimensions=vehicle_dimensions,
        )
        unresolved = [
            {
                "object_id": o.object_id,
                "canonical_class": o.canonical_class,
                "position_validity": o.position_validity,
                "uncertainty_reasons": list(o.uncertainty_reasons),
            }
            for o in bev_scene.image_plane_only_objects
        ]
        ctx.unresolved_image_plane_objects = unresolved
        ctx.lane_topology_status = bev_scene.lane_topology_status
        ctx.degraded_mode_status = bev_scene.degraded_mode_status
        ctx.warnings = list(ctx.warnings) + list(bev_scene.warnings) + extra_warnings
        scene_adapt_ms = (time.perf_counter() - t2) * 1000.0

        return NeuralCameraStepOutputV7(
            frame_id=cam_frame.frame_id,
            timestamp_sec=cam_frame.timestamp_sec,
            perception_frame=pf_for_fusion,
            bev_scene_frame=bev_scene,
            bev_payload=bev_payload,
            planning_context=ctx,
            perception_latency_ms=round(perc_ms, 3),
            fusion_latency_ms=round(fusion_ms, 3),
            neural_spatial_object_count=len(neural_obs),
            neural_image_plane_only_count=len(bev_scene.image_plane_only_objects),
            neural_lane_count=len(bev_scene.lane_boundaries),
            neural_road_available=bool(len(road_poly) >= 3),
            warnings=tuple(list(bev_scene.warnings) + extra_warnings),
            profile_id=self.config.profile_id,
            timing_breakdown=timing,
            scene_adapt_latency_ms=round(scene_adapt_ms, 3),
            provenance_summary=self.provenance_summary(),
            raw_perception_frame=raw_pf,
            robustness_report=robustness_report,
            localization_v7_report=loc_v7_report,
            temporal_memory_summary=temporal_mem_summary,
        )

    def close(self) -> None:
        self.pipeline.close()
        gc.collect()
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
