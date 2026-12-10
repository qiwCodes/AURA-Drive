"""Read-only live inspection around the frozen Phase 05 simulator."""

from collections import OrderedDict, deque
from copy import copy
from dataclasses import asdict, dataclass
import json
from typing import TYPE_CHECKING
from weakref import WeakMethod, ref

import cv2
import numpy as np

from simulation.actors.traffic import ActorKinematics, TrafficActorSpec
from simulation.core.closed_loop import ClosedLoopSimulator, ClosedLoopStepResult
from simulation.evaluator.independent_evaluator import ExecutedTickRecord
from simulation.replay.recorder import ReplayFrameRecord
from simulation.scenarios.phase05_catalog import Phase05ScenarioSpec
from src.contracts.perception import ObservationStatus, ValidityStatus
from src.contracts.planning import PlanningResult
from src.contracts.simulation import SimulationMode
from src.planning.engine import PlanningArtifacts
from src.planning.occupancy import CODE_TO_STATE

from backend.contracts import InspectionMode
from backend.presentation import DEPTH_WARNING, FRAME_KINDS, OBSERVED_ACTORS, encode_png, finite_or_none, label_image, unavailable_frame
from backend.security import ApiError
from .neural_singleton import NeuralSingleton, NeuralStream, neural_singleton

if TYPE_CHECKING:
    from simulation.sensors.neural_bridge import NeuralCameraStepOutput
    from src.simulation_adapters import PerceptionObservation

HISTORY_CAPACITY = 600
PNG_CACHE_CAPACITY = 16
HEAVY_NEURAL_FRAME_CAPACITY = 16
LIVE_BASE_LAYERS = ("camera", "overlay", "detection")
SUPPORTED_MODE_MATRIX = [
    {"mode": "sim_oracle", "supported_layers": list(LIVE_BASE_LAYERS), "unsupported_layers": ["segmentation", "depth"],
     "notes": "Projection of simulated observations with oracle ground-truth provenance."},
    {"mode": "sim_perception_synthetic", "supported_layers": list(LIVE_BASE_LAYERS), "unsupported_layers": ["segmentation", "depth"],
     "notes": "Projection of perturbed simulation observations."},
    {"mode": "sim_neural_camera", "supported_layers": list(FRAME_KINDS), "unsupported_layers": [],
     "notes": "Layers depend on actual neural output. Monocular relative depth is non-metric."},
    {"mode": "recorded_simulation_replay", "supported_layers": ["camera"], "unsupported_layers": list(FRAME_KINDS[1:]),
     "notes": "Camera reconstructed from recorded state when its road geometry is available."},
    {"mode": "passive_real_world_replay", "supported_layers": [], "unsupported_layers": list(FRAME_KINDS),
     "notes": "Passive replay inspection without synthetic camera reconstruction."},
]


@dataclass(frozen=True)
class PlannerSnapshot:
    step_index: int
    sim_time_sec: float
    result: bytes
    artifacts: bytes
    occupancy_grid: bytes | None
    candidate_count: int
    feasible_count: int
    is_lightweight_summary: bool = False


@dataclass
class InspectionFrame:
    record: ReplayFrameRecord
    planning: PlannerSnapshot | None
    observation: "PerceptionObservation | None"
    neural: "NeuralCameraStepOutput | None"
    neural_mode: bool
    evicted_camera_step: int | None = None
    _evicted_stale_observation: bool = False

    @property
    def camera_key(self) -> tuple[int, float] | None:
        camera = self.observation.camera_frame if self.observation else None
        return (camera.frame_id, camera.timestamp_sec) if camera is not None else None

    @property
    def camera_step(self) -> int:
        if self.evicted_camera_step is not None:
            return self.evicted_camera_step
        return self.observation.physics_step_index if self.observation else self.record.step_index

    @property
    def available_layers(self) -> list[str]:
        kinds = ["camera", "overlay"] if self.neural_mode or self.evicted_camera_step is not None else list(LIVE_BASE_LAYERS)
        if self.neural:
            pf = self.neural.perception_frame
            if any(result is not None and result.validity_status in (ValidityStatus.VALID, ValidityStatus.STALE)
                   for result in (pf.detection, pf.tracking)):
                kinds.append("detection")
            if pf.segmentation is not None and pf.segmentation.class_mask is not None:
                kinds.append("segmentation")
            if pf.depth is not None and pf.depth.relative_depth_map is not None:
                kinds.append("depth")
        return kinds

    @property
    def stale_observation(self) -> bool:
        if self.observation is None:
            return self._evicted_stale_observation
        context = self.observation.context
        return any(item.is_stale for item in context.component_freshness.values()) or any(o.is_stale for o in context.obstacles)

    def evict_neural_arrays(self) -> None:
        self.evicted_camera_step = self.camera_step
        self._evicted_stale_observation = self.stale_observation
        self.observation = self.neural = None


class _ObservedLoop(ClosedLoopSimulator):
    def __init__(self, scenario, observer: "ResearchSimulatorAdapter", **kwargs) -> None:
        self._observe_plan = ref(observer)
        self._hook_installed = False
        super().__init__(scenario, **kwargs)

    def reset(self, seed=None):
        # The frozen constructor executes step zero through reset.
        if self._observe_plan is not None and not self._hook_installed:
            original_plan = WeakMethod(self.planner.plan_with_artifacts)
            loop_ref = ref(self)

            def observed_plan(context):
                result, artifacts = original_plan()(context)
                loop = loop_ref()
                if loop is not None and (observer := loop._observe_plan) is not None:
                    if (observe := observer()) is not None:
                        observe._capture_plan(result, artifacts, loop.step_index, loop.sim_time_sec)
                return result, artifacts

            self.planner.plan_with_artifacts = observed_plan
            self._hook_installed = True
        return super().reset(seed)

    def _run_planner(self, snapshot, faults):
        # Release the previous raw plan before the timed simulator call, including dropped ticks.
        if self._observe_plan is not None and (observer := self._observe_plan()) is not None:
            observer._latest_plan = None
        return super()._run_planner(snapshot, faults)

    def detach_plan_observer(self) -> None:
        if self._hook_installed:
            del self.planner.plan_with_artifacts
            self._hook_installed = False
        self._observe_plan = None


class ResearchSimulatorAdapter:
    def __init__(self, scenario: Phase05ScenarioSpec, *, neural: NeuralSingleton = neural_singleton,
                 experimental_manifest_id: str | None = None, inspection_mode: InspectionMode = "full_research",
                 **simulator_options) -> None:
        self.experimental_manifest_id = experimental_manifest_id
        self.set_inspection_mode(inspection_mode)
        self.history: deque[InspectionFrame] = deque(maxlen=HISTORY_CAPACITY)
        self._by_step: dict[int, InspectionFrame] = {}
        self._pngs: OrderedDict[tuple[int, str], bytes] = OrderedDict()
        self._neural_outputs: OrderedDict[tuple[int, float], NeuralCameraStepOutput] = OrderedDict()
        self._heavy_frames: dict[tuple[int, float], deque[InspectionFrame]] = {}
        self._pending_plan: tuple[PlanningResult, PlanningArtifacts, int, float] | None = None
        self._latest_plan: tuple[PlanningResult, PlanningArtifacts, int, float] | None = None
        self._last_planning = None
        mode = SimulationMode(simulator_options.get("simulation_mode", SimulationMode.SIM_ORACLE))
        if mode is SimulationMode.SIM_NEURAL_CAMERA:
            capture_neural = WeakMethod(self._capture_neural)

            def observe_neural(output):
                if (capture := capture_neural()) is not None:
                    capture(output)

            stream = neural.new_stream(observe_neural)
            simulator_options["neural_bridge"] = stream
            simulator_options.pop("virtual_camera", None)
        self.sim = _ObservedLoop(scenario, self, **simulator_options)
        self._reset_metrics()
        self._record(self.sim._recorder._frames[-1], planner_due=True)

    def set_inspection_mode(self, mode: InspectionMode) -> None:
        if mode not in ("lightweight", "full_research"):
            raise ValueError(f"Unsupported inspection mode: {mode!r}")
        self.inspection_mode = mode

    def _capture_plan(self, result: PlanningResult, artifacts: PlanningArtifacts, step_index: int, sim_time_sec: float) -> None:
        # Both profiles take the same path inside the simulator's timed planning call.
        self._pending_plan = (result, artifacts, step_index, sim_time_sec)

    def _capture_neural(self, output: "NeuralCameraStepOutput") -> None:
        self._neural_outputs[(output.frame_id, output.timestamp_sec)] = output
        if len(self._neural_outputs) > HEAVY_NEURAL_FRAME_CAPACITY:
            self._neural_outputs.popitem(last=False)

    def _freeze_plan(self) -> PlannerSnapshot | None:
        pending, self._pending_plan = self._pending_plan, None
        return self._serialize_plan(*pending) if pending is not None else None

    @staticmethod
    def _serialize_plan(result: PlanningResult, artifacts: PlanningArtifacts,
                        step_index: int, sim_time_sec: float) -> PlannerSnapshot:
        grid = artifacts.occupancy_grid
        occupancy = None
        if grid is not None:
            counts = np.bincount(grid.grid.ravel(), minlength=max(CODE_TO_STATE) + 1)
            cfg = grid.config
            occupancy = {"x_min_m": cfg.x_min_m, "x_max_m": cfg.x_max_m, "y_min_m": cfg.y_min_m,
                         "y_max_m": cfg.y_max_m, "resolution_m": cfg.resolution_m, "grid_shape": grid.grid.shape,
                         "reliable_range_x_m": grid.reliable_range_x_m,
                         "state_counts": {state.value: int(counts[code]) for code, state in CODE_TO_STATE.items()}}
        candidates = artifacts.evaluated_candidates
        details = {
            "behavior_decision": artifacts.behavior_decision.to_dict() if artifacts.behavior_decision else None,
            "predictions": [pred.to_dict() for pred in artifacts.predictions],
            "candidates": [_candidate_view(candidate) for candidate in candidates],
            "occupancy_summary": occupancy,
            "terminate_scenario_recommended": artifacts.terminate_scenario_recommended,
        }
        return PlannerSnapshot(step_index, sim_time_sec, json.dumps(result.to_dict()).encode(), json.dumps(details).encode(),
                               grid.grid.tobytes() if grid is not None else None, len(candidates),
                               sum(candidate.is_feasible for candidate in candidates))

    def _record(self, record: ReplayFrameRecord, *, planner_due: bool) -> None:
        if planner_due:
            if self.inspection_mode == "lightweight":
                self._latest_plan, self._pending_plan = self._pending_plan, None
                self._last_planning = None
                if self._latest_plan is not None:
                    result, artifacts, step_index, sim_time_sec = self._latest_plan
                    self._last_planning = PlannerSnapshot(
                        step_index, sim_time_sec, b"", b"", None, len(artifacts.evaluated_candidates),
                        result.feasible_candidates_count, is_lightweight_summary=True,
                    )
            else:
                self._last_planning = self._freeze_plan()
        inspected = InspectionFrame(record, self._last_planning, self.sim._observation, None,
                                    self.sim.simulation_mode is SimulationMode.SIM_NEURAL_CAMERA)
        key = inspected.camera_key
        if key is not None:
            inspected.neural = self._neural_outputs.get(key)
            # Older delivered outputs remain reachable only through the rolling frames that reference them.
            while self._neural_outputs and next(iter(self._neural_outputs)) < key:
                self._neural_outputs.popitem(last=False)
        if len(self.history) == self.history.maxlen:
            oldest = self.history.popleft()
            del self._by_step[oldest.record.step_index]
            if (oldest_key := oldest.camera_key) is not None:
                group = self._heavy_frames[oldest_key]
                group.popleft()
                if not group:
                    del self._heavy_frames[oldest_key]
        self.history.append(inspected)
        self._by_step[record.step_index] = inspected
        if key is not None:
            # Several physics steps can share one sensor frame.
            self._heavy_frames.setdefault(key, deque()).append(inspected)
            if len(self._heavy_frames) > HEAVY_NEURAL_FRAME_CAPACITY:
                oldest_key = next(iter(self._heavy_frames))
                for frame in self._heavy_frames.pop(oldest_key):
                    frame.evict_neural_arrays()
                    for kind in FRAME_KINDS:
                        self._pngs.pop((frame.record.step_index, kind), None)

    def _clear_inspection(self) -> None:
        self.history.clear()
        self._by_step.clear()
        self._pngs.clear()
        self._neural_outputs.clear()
        self._heavy_frames.clear()
        self._pending_plan = self._latest_plan = None
        self._last_planning = None

    def _reset_metrics(self) -> None:
        self.planner_deadline_misses = self.controller_deadline_misses = self.late_plan_rejections = 0
        self.valid_plan_attempts = self.total_plan_attempts = 0
        self._count_tick(self.sim._ticks[0])

    def _count_tick(self, tick: ExecutedTickRecord) -> None:
        self.controller_deadline_misses += tick.controller_deadline_missed
        if tick.planner_ran:
            self.total_plan_attempts += 1
            self.valid_plan_attempts += tick.planner_valid or tick.planner_fallback
            self.planner_deadline_misses += tick.planner_deadline_missed or tick.planner_late_discarded
            self.late_plan_rejections += tick.planner_late_discarded

    @property
    def valid_plan_availability_pct(self) -> float | None:
        if self.total_plan_attempts:
            return 100.0 * self.valid_plan_attempts / self.total_plan_attempts
        return None

    def close(self) -> None:
        if self.sim is None:
            return
        self.sim.detach_plan_observer()
        stream = self.sim.perception.neural_bridge
        if isinstance(stream, NeuralStream):
            stream.close()
        self._clear_inspection()
        self.sim = None

    def reset(self, seed: int | None = None) -> None:
        self._clear_inspection()
        self.sim.reset(seed)
        self._reset_metrics()
        self._record(self.sim._recorder._frames[-1], planner_due=True)

    def step(self, allow_when_paused: bool = False) -> ClosedLoopStepResult:
        result = self.sim.step(allow_when_paused=allow_when_paused)
        if result.executed_tick is not None:
            self._count_tick(result.executed_tick)
        if result.replay_frame is not None:
            self._record(result.replay_frame, planner_due=result.tick.run_planner)
        return result

    def planning_snapshot(self, frame: InspectionFrame) -> PlannerSnapshot | None:
        capture, latest = frame.planning, self._latest_plan
        if (capture is not None and capture.is_lightweight_summary and latest is not None
                and latest[2] == capture.step_index
                and (frame is self.history[-1] or frame.record.step_index == capture.step_index)):
            return self._serialize_plan(*latest)
        return capture

    def frame(self, step: int | None = None) -> InspectionFrame:
        if step is None:
            return self.history[-1]
        try:
            return self._by_step[step]
        except KeyError as exc:
            raise ApiError(404, "FRAME_NOT_FOUND", "The step is outside the live inspection history.", {"step": step}) from exc

    def export_replay(self):
        revisions = {"phase06_planner_deadline_ms": str(self.sim.fault_policy.planner_deadline_ms)}
        if self.experimental_manifest_id is not None:
            revisions["phase06_experimental_manifest_id"] = self.experimental_manifest_id
        return self.sim.export_replay_record(model_revisions=revisions)

    def _front_camera(self, frame: InspectionFrame) -> tuple[np.ndarray, np.ndarray]:
        if frame.observation is not None:
            # The renderer uses the observation's source step. Its preview cache belongs to this copy.
            view = copy(self.sim)
            view._observation = frame.observation
            view._preview_cache = None
            return view.render_front_camera_rgb()
        camera = self.sim.virtual_camera
        record = frame.record
        ego = record.ego_true
        image, _ = camera.render(frame_id=record.step_index, timestamp_sec=record.sim_time_sec,
                                 ego_x_m=ego["x_m"], ego_y_m=ego["y_m"], ego_yaw_rad=ego["yaw_rad"],
                                 road=self.sim.road, actors=self.sim._actor_states(record.sim_time_sec),
                                 lighting_override=self.sim.scenario.lighting_preset)
        label = "NEURAL ARRAYS EVICTED" if frame.evicted_camera_step is not None else "AWAITING SENSOR OBSERVATION"
        return label_image(image.rgb_image), label_image(image.rgb_image, label)

    def detections(self, frame: InspectionFrame) -> list[dict]:
        if self.sim.simulation_mode is SimulationMode.SIM_NEURAL_CAMERA:
            return _neural_detections(frame.neural) if frame.neural else []
        if frame.observation is None:
            return []
        camera = self.sim.virtual_camera
        ego = self.sim._ticks[frame.camera_step].ego_true
        boxes = []
        for obs in frame.observation.context.obstacles:
            if obs.x_m is None or obs.y_m is None:
                continue
            spec = TrafficActorSpec(obs.object_id, obs.canonical_class, length_m=obs.length_m, width_m=obs.width_m)
            pose = ActorKinematics(obs.object_id, obs.canonical_class, obs.x_m, obs.y_m, obs.yaw_rad, 0.0, 0.0,
                                   obs.length_m, obs.width_m, spec.resolved_height_m, frame.record.sim_time_sec,
                                   False, spec.resolved_color_rgb)
            corners = camera._world_to_ego_points(camera._actor_3d_box_world(pose), ego.x_m, ego.y_m, ego.yaw_rad)
            xy, depth = camera.project_ego_points(corners)
            front = xy[(depth > 0.05) & np.isfinite(xy).all(axis=1)]
            if front.size == 0:
                continue
            lo = np.maximum(front.min(axis=0), 0)
            hi = np.minimum(front.max(axis=0), [camera.config.width_px - 1, camera.config.height_px - 1])
            if np.all(lo < hi):
                boxes.append({"track_id": obs.object_id, "canonical_class": obs.canonical_class,
                              "bbox_xyxy": [*lo.tolist(), *hi.tolist()], "confidence": None, "source": OBSERVED_ACTORS})
        return boxes

    def render_png(self, kind: str, step: int | None = None) -> tuple[int, bytes]:
        frame = self.frame(step)
        if kind not in frame.available_layers:
            reason = self.unavailable_layer_reason(kind, frame=frame)
            if frame.evicted_camera_step is not None and kind in FRAME_KINDS[2:]:
                raise ApiError(409, "FRAME_LAYER_UNAVAILABLE", reason, {"kind": kind})
            raise unavailable_frame(kind, reason)
        key = (frame.record.step_index, kind)
        png = self._pngs.get(key)
        if png is None:
            png = encode_png(self._render(frame, kind))
            self._pngs[key] = png
            if len(self._pngs) > PNG_CACHE_CAPACITY:
                self._pngs.popitem(last=False)
        self._pngs.move_to_end(key)
        return frame.record.step_index, png

    def unavailable_layer_reason(self, kind: str, frame: InspectionFrame | None = None) -> str:
        if kind in FRAME_KINDS[2:] and frame is not None and frame.evicted_camera_step is not None:
            return f"Heavy neural arrays are retained only for the most recent {HEAVY_NEURAL_FRAME_CAPACITY} neural frames."
        if kind in ("segmentation", "depth"):
            if self.sim.simulation_mode is SimulationMode.SIM_NEURAL_CAMERA:
                return f"The requested neural frame has no retained {kind} output."
            return f"The current simulation mode does not produce neural {kind} output."
        if kind == "detection" and self.sim.simulation_mode is SimulationMode.SIM_NEURAL_CAMERA:
            return "The requested neural frame has no retained usable detection or tracking output."
        return "This frame layer is unavailable."

    def _render(self, frame: InspectionFrame, kind: str) -> np.ndarray:
        rgb, overlay = self._front_camera(frame)
        if kind == "camera":
            return rgb
        if kind == "overlay":
            return overlay
        raw_camera = frame.observation.camera_frame if frame.observation else None
        if kind == "detection":
            camera = self.sim.virtual_camera.config
            input_rgb = raw_camera.rgb_image if raw_camera is not None else cv2.resize(rgb, (camera.width_px, camera.height_px))
            label = "NEURAL DETECTIONS AND TRACKS" if self.sim.simulation_mode is SimulationMode.SIM_NEURAL_CAMERA else OBSERVED_ACTORS
            img = input_rgb.copy()
            for entry in self.detections(frame):
                x1, y1, x2, y2 = map(round, entry["bbox_xyxy"])
                caption = entry["canonical_class"]
                if entry["track_id"] is not None:
                    caption += f" #{entry['track_id']}"
                if entry["confidence"] is not None:
                    caption += f" {entry['confidence']:.2f}"
                color = (56, 220, 210)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, caption, (max(0, x1), max(61, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
            return label_image(img, label, own_line=True)

        assert frame.neural is not None and raw_camera is not None
        pf = frame.neural.perception_frame
        if kind == "segmentation":
            from inference.visualizer import render_segmentation_overlay

            mask = pf.segmentation.class_mask
            if mask.shape != raw_camera.rgb_image.shape[:2]:
                mask = cv2.resize(mask, raw_camera.rgb_image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            return label_image(render_segmentation_overlay(raw_camera.rgb_image, mask), "NEURAL SEMANTIC SEGMENTATION", own_line=True)

        depth = pf.depth.relative_depth_map
        valid = np.isfinite(depth)
        normalized = np.zeros(depth.shape, dtype=np.uint8)
        if valid.any():
            lo, hi = depth[valid].min(), depth[valid].max()
            if hi > lo:
                normalized[valid] = ((depth[valid] - lo) / (hi - lo) * 255).astype(np.uint8)
        colored = cv2.cvtColor(cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        colored[~valid] = 0
        return label_image(colored, DEPTH_WARNING, own_line=True)


def _candidate_view(candidate) -> dict:
    cost = candidate.cost_breakdown
    return {
        "candidate_id": candidate.candidate_id, "is_selected": False, "is_feasible": candidate.is_feasible,
        "is_fallback": candidate.is_fallback, "collision_free": candidate.collision_eval.collision_free,
        "target_lateral_offset_m": candidate.target_lateral_offset_m, "target_speed_mps": candidate.target_speed_mps,
        "min_clearance_m": finite_or_none(candidate.collision_eval.min_clearance_m),
        "total_cost": cost.total_cost if cost else None, "cost_breakdown": asdict(cost) if cost else {},
        "rejection_reasons": candidate.rejection_reasons, "constraint_violations": candidate.constraint_violations,
        "points_xy": [(point.x_m, point.y_m) for point in candidate.points],
    }


def _neural_detections(output: "NeuralCameraStepOutput") -> list[dict]:
    pf = output.perception_frame
    tracks = list(pf.tracking.active_tracks) if pf.tracking else []
    boxes = []
    for index, detection in enumerate(pf.detection.detections if pf.detection else []):
        matched = max((track for track in tracks if track.observation_status is ObservationStatus.OBSERVED
                       and track.canonical_class == detection.canonical_class),
                      key=lambda track: track.bbox.iou(detection.bbox), default=None)
        if matched is not None and matched.bbox.iou(detection.bbox) < 0.3:
            matched = None
        if matched is not None:
            tracks.remove(matched)
        boxes.append({"detection_id": f"{detection.frame_id}:{index}", "track_id": matched.track_id if matched else None,
                      "bbox_xyxy": detection.bbox.as_tuple(), "confidence": detection.confidence,
                      "canonical_class": detection.canonical_class, "source": "neural_detection"})
    boxes.extend({"track_id": track.track_id, "bbox_xyxy": track.bbox.as_tuple(), "confidence": track.detection_confidence,
                  "canonical_class": track.canonical_class, "observation_status": track.observation_status.value,
                  "source": "neural_track"} for track in tracks)
    return boxes
