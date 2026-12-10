"""Frozen Phase 01-03 Neural Perception & Spatial Fusion Bridge for SIM_NEURAL_CAMERA (Workstream I).

Processes ACTUAL synthetic perspective RGB frames (`VirtualCameraFrame`) through the untouched
frozen Phase 01-03 AI stack:
  - Phase 01: MobileNetV3-Large U-Net (`best.pt`, SHA-256 b3f3aa45...)
  - Phase 02: RT-DETRv2-R18 + Clean-Room MIT ByteTrack + Depth Anything V2 Small
  - Phase 03: SpatialSceneFuser using verified synthetic pinhole camera calibration

STRICT EPISTEMIC & CONTAINMENT GUARANTEES:
- NEVER replaces wrong neural predictions with synthetic ground truth.
- NEVER retrains or modifies frozen weights.
- Routes actual neural BEV outputs strictly through simulator-owned `SyntheticBEVSimulatorSession`
  -> sealed `SimulatedBEVSceneInput` -> `Phase03SceneAdapter.adapt_simulated_bev_scene(...)`.
- Evaluates neural outputs independently against `CameraGroundTruthBundle` ONLY inside the
  separate evaluation helper `evaluate_neural_frame_against_gt()`.
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.contracts.perception import PerceptionFrame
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
from src.geometry import BEVGridSpec
from src.perception.orchestrator import SchedulePolicy
from src.planning.scene_adapter import Phase03SceneAdapter, SyntheticBEVSimulatorSession
from simulation.sensors.virtual_camera import (
    CameraGroundTruthBundle,
    PerspectiveVirtualCamera,
    VirtualCameraFrame,
)
from tools.demo_phase03 import _build_orchestrator, _load_spatial_cfg


@dataclass(frozen=True)
class NeuralCameraStepOutput:
    """Actual neural perception & spatial fusion outputs for one synthetic camera frame."""

    frame_id: int
    timestamp_sec: float
    perception_frame: PerceptionFrame
    bev_scene_frame: BEVSceneFrame
    bev_payload: BEVScenePayload
    planning_context: PlanningSceneContext
    perception_latency_ms: float
    fusion_latency_ms: float
    neural_spatial_object_count: int
    neural_image_plane_only_count: int
    neural_lane_count: int
    neural_road_available: bool
    warnings: tuple[str, ...]


class NeuralCameraPerceptionBridge:
    """Executes the frozen Phase 01-03 perception + spatial fusion pipeline on VirtualCameraFrame."""

    def __init__(
        self,
        virtual_camera: PerspectiveVirtualCamera,
        *,
        device: str = "cuda",
        schedule_policy: SchedulePolicy = SchedulePolicy.EVERY_FRAME,
        strides: tuple[int, int, int] = (1, 1, 2),
        fps: float = 10.0,
    ) -> None:
        self.virtual_camera = virtual_camera
        self.camera_profile = virtual_camera.profile
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.schedule_policy = schedule_policy

        spatial_cfg = _load_spatial_cfg()
        bg, lc, tc = spatial_cfg["bev_grid"], spatial_cfg["lane_reconstruction"], spatial_cfg["temporal_bev"]
        self.grid_spec = BEVGridSpec(
            float(bg["x_min_m"]),
            float(bg["x_max_m"]),
            float(bg["y_min_m"]),
            float(bg["y_max_m"]),
            float(bg["resolution_m_per_cell"]),
        )
        self.orchestrator = _build_orchestrator(self.device, schedule_policy, fps=fps, strides=strides)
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
        self._session: SyntheticBEVSimulatorSession | None = None

    def reset(self, *, simulation_run_id: str, scenario_id: str) -> None:
        stream_id = f"sim_neural_{simulation_run_id}_{scenario_id}"
        self._active_stream_id = stream_id
        self.orchestrator.reset_stream(stream_id)
        self.fuser.reset_stream(stream_id)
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
    ) -> NeuralCameraStepOutput:
        """Run frozen neural inference + spatial fusion -> sealed simulated BEV PlanningSceneContext.

        NEVER uses hidden ground truth. If neural models miss road/lanes/objects, the resulting
        degraded or empty neural predictions flow honestly downstream to the planner.
        """
        if self._session is None or self._session.simulation_run_id != simulation_run_id or self._session.scenario_id != scenario_id:
            self.reset(simulation_run_id=simulation_run_id, scenario_id=scenario_id)
        assert self._active_stream_id is not None and self._session is not None

        t0 = time.perf_counter()
        pf = self.orchestrator.process_rgb(
            cam_frame.rgb_image,
            stream_id=self._active_stream_id,
            frame_id=cam_frame.frame_id,
            timestamp=cam_frame.timestamp_sec,
        )
        if self.device == "cuda":
            torch.cuda.synchronize()
        perc_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        bev_scene, bev_payload = self.fuser.fuse(
            pf,
            self.camera_profile,
            UnavailableEgoMotionProvider().get_delta(),
        )
        fusion_ms = (time.perf_counter() - t1) * 1000.0

        # Convert actual neural SpatialObjectContracts (ego-local metric) into SimObstacleObservation
        # WITHOUT ever consulting hidden simulator ground truth!
        neural_obs: list[SimObstacleObservation] = []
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
        # Attach honest unresolved neural image-plane objects & lane status without breaking seal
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
        ctx.warnings = list(ctx.warnings) + list(bev_scene.warnings)

        return NeuralCameraStepOutput(
            frame_id=cam_frame.frame_id,
            timestamp_sec=cam_frame.timestamp_sec,
            perception_frame=pf,
            bev_scene_frame=bev_scene,
            bev_payload=bev_payload,
            planning_context=ctx,
            perception_latency_ms=round(perc_ms, 3),
            fusion_latency_ms=round(fusion_ms, 3),
            neural_spatial_object_count=len(bev_scene.spatial_objects),
            neural_image_plane_only_count=len(bev_scene.image_plane_only_objects),
            neural_lane_count=len(bev_scene.lane_boundaries),
            neural_road_available=bool(bev_scene.observed_road_region.available and len(road_poly) >= 3),
            warnings=tuple(bev_scene.warnings),
        )

    def close(self) -> None:
        self.orchestrator.close()
        gc.collect()
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def evaluate_neural_frame_against_gt(
    neural_out: NeuralCameraStepOutput,
    gt: CameraGroundTruthBundle,
    *,
    iou_threshold: float = 0.30,
) -> dict[str, Any]:
    """Independently score neural segmentation, 2D detection, metric localization, and lanes vs GT."""
    # 1. 5-class segmentation IoU (over classes present in GT or prediction; class 4 my_car excluded when absent in both)
    seg_ious: dict[str, float | None] = {}
    class_names = {0: "road", 1: "lane_markings", 2: "undrivable", 3: "movable", 4: "my_car"}
    pred_seg = neural_out.perception_frame.segmentation.class_mask if neural_out.perception_frame.segmentation is not None else None
    gt_seg = gt.semantic_mask_5class
    present_ious: list[float] = []
    if pred_seg is not None and pred_seg.shape == gt_seg.shape:
        for cid, cname in class_names.items():
            gt_m = gt_seg == cid
            pr_m = pred_seg == cid
            union = int(np.count_nonzero(gt_m | pr_m))
            if union == 0:
                seg_ious[cname] = None
            else:
                inter = int(np.count_nonzero(gt_m & pr_m))
                iou = inter / float(union)
                seg_ious[cname] = round(iou, 4)
                present_ious.append(iou)
    seg_miou = round(float(np.mean(present_ious)), 4) if present_ious else 0.0

    # 2. 2D detection precision / recall vs visible GT annotations (visibility >= 0.20, non-barrier road agents)
    visible_gt = [a for a in gt.object_annotations if a.visibility_ratio >= 0.20 and a.canonical_class != "barrier"]
    dets = neural_out.perception_frame.detection.detections if neural_out.perception_frame.detection is not None else []
    matched_gt: set[int] = set()
    tp = 0
    for d in dets:
        dbox = (float(d.bbox.x1), float(d.bbox.y1), float(d.bbox.x2), float(d.bbox.y2))
        best_iou = 0.0
        best_j = -1
        for j, g in enumerate(visible_gt):
            if j in matched_gt:
                continue
            iou = _box_iou_xyxy(dbox, g.bbox_xyxy)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            matched_gt.add(best_j)
            tp += 1
    fp = len(dets) - tp
    fn = len(visible_gt) - tp
    det_prec = round(tp / float(tp + fp), 4) if (tp + fp) > 0 else (1.0 if len(visible_gt) == 0 else 0.0)
    det_rec = round(tp / float(tp + fn), 4) if (tp + fn) > 0 else 1.0

    # 3. Metric localization error & coverage (spatial_objects matched by nearest ego-frame distance <= 8.0 m)
    loc_errors: list[float] = []
    matched_loc_gt: set[int] = set()
    for sobj in neural_out.bev_scene_frame.spatial_objects:
        if sobj.position_x_forward_m is None or sobj.position_y_lateral_m is None:
            continue
        best_dist = 1e9
        best_j = -1
        for j, g in enumerate(visible_gt):
            if j in matched_loc_gt:
                continue
            dist = math.hypot(sobj.position_x_forward_m - g.ground_x_ego_m, sobj.position_y_lateral_m - g.ground_y_ego_m)
            if dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j >= 0 and best_dist <= 8.0:
            matched_loc_gt.add(best_j)
            loc_errors.append(best_dist)

    loc_cov = round(len(matched_loc_gt) / float(len(visible_gt)), 4) if visible_gt else 1.0
    loc_mae = round(float(np.mean(loc_errors)), 4) if loc_errors else None

    return {
        "frame_id": gt.frame_id,
        "seg_miou": seg_miou,
        "seg_class_ious": seg_ious,
        "visible_gt_objects": len(visible_gt),
        "neural_detections": len(dets),
        "det_tp": tp,
        "det_fp": fp,
        "det_fn": fn,
        "det_precision": det_prec,
        "det_recall": det_rec,
        "neural_spatial_objects": neural_out.neural_spatial_object_count,
        "neural_image_plane_only": neural_out.neural_image_plane_only_count,
        "metric_localization_coverage": loc_cov,
        "metric_localization_error_m": loc_mae,
        "lane_available": neural_out.neural_lane_count > 0,
        "neural_lane_count": neural_out.neural_lane_count,
        "neural_road_available": neural_out.neural_road_available,
    }
