"""Coordinate offline and simulated perception on one stream at a time."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from math import isfinite
from numbers import Integral, Real
from threading import Lock
from time import perf_counter
from typing import Any, Literal, Protocol, TypeVar

import numpy as np
import torch

from src.contracts import (
    DEPTH_SEMANTICS_RELATIVE_INVERSE,
    ComponentFreshness,
    DegradedModeStatus,
    DepthResult,
    Detection,
    DetectionResult,
    FramePacket,
    ObjectRelativeDepth,
    PerceptionFrame,
    SegmentationResult,
    TrackingResult,
    TrackState,
    ValidityStatus,
)
from src.depth.object_depth import summarize_object_relative_depth
from src.detection.base import validate_rgb_frame

_LOGGER = logging.getLogger(__name__)
_Component = Literal["segmentation", "detection", "tracking", "depth"]
_COMPONENTS: tuple[_Component, ...] = ("segmentation", "detection", "tracking", "depth")
_DropPolicy = Literal["drop_oldest", "drop_newest"]
_Result = SegmentationResult | DetectionResult | TrackingResult | DepthResult
_Adapter = TypeVar("_Adapter")
_USABLE = {ValidityStatus.VALID, ValidityStatus.STALE}
_FAILURES = {ValidityStatus.ERROR, ValidityStatus.INVALID}
_RESULT_TYPES = {
    "segmentation": SegmentationResult, "detection": DetectionResult,
    "tracking": TrackingResult, "depth": DepthResult,
}


class PerceptionMode(str, Enum):
    SEGMENTATION_ONLY = "segmentation_only"
    DETECTION_ONLY = "detection_only"
    DETECTION_TRACKING = "detection_tracking"
    DEPTH_ONLY = "depth_only"
    FULL = "full"


class SchedulePolicy(str, Enum):
    EVERY_FRAME = "every_frame"
    SCHEDULED = "scheduled"


_MODE_COMPONENTS = {
    PerceptionMode.SEGMENTATION_ONLY: {"segmentation"},
    PerceptionMode.DETECTION_ONLY: {"detection"},
    PerceptionMode.DETECTION_TRACKING: {"detection", "tracking"},
    PerceptionMode.DEPTH_ONLY: {"depth"},
    PerceptionMode.FULL: set(_COMPONENTS),
}


def _validate_queue_options(max_size: int, drop_policy: _DropPolicy) -> None:
    if not isinstance(max_size, Integral) or isinstance(max_size, bool) or max_size < 1:
        raise ValueError("queue max_size must be a positive integer")
    if drop_policy not in ("drop_oldest", "drop_newest"):
        raise ValueError("queue drop_policy must be 'drop_oldest' or 'drop_newest'")


@dataclass(frozen=True)
class OrchestratorConfig:
    """Select components and the reuse budget for valid results.

    SCHEDULED runs a model on zero-based valid input indices divisible by its
    stride, or once the source clock reaches 1 / hz seconds since its previous
    attempt. Indices restart per stream. Both triggers apply when hz is set.
    Cache age and frame lag use source timestamps and IDs, including gaps in
    queued input. Tracking advances on every valid input when enabled.
    """

    mode: PerceptionMode = PerceptionMode.FULL
    schedule_policy: SchedulePolicy = SchedulePolicy.EVERY_FRAME
    enable_segmentation: bool | None = None
    enable_detection: bool | None = None
    enable_tracking: bool | None = None
    enable_depth: bool | None = None
    seg_stride: int = 1
    det_stride: int = 2
    depth_stride: int = 4
    seg_hz: float | None = None
    det_hz: float | None = None
    depth_hz: float | None = None
    max_stale_frames: int = 10
    max_stale_seconds: float = 0.75
    queue_max_size: int = 8
    queue_drop_policy: _DropPolicy = "drop_oldest"
    movable_class_id: int = 3
    compute_seg_confidence: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", PerceptionMode(self.mode))
        object.__setattr__(self, "schedule_policy", SchedulePolicy(self.schedule_policy))
        for component in _COMPONENTS:
            name = f"enable_{component}"
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be a bool or None")
        if not isinstance(self.compute_seg_confidence, bool):
            raise ValueError("compute_seg_confidence must be a bool")
        for name, minimum in (("seg_stride", 1), ("det_stride", 1), ("depth_stride", 1),
                              ("max_stale_frames", 0), ("movable_class_id", 0)):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("seg_hz", "det_hz", "depth_hz"):
            rate = getattr(self, name)
            if rate is not None and (not isinstance(rate, Real) or isinstance(rate, bool)
                                     or not isfinite(rate) or rate <= 0 or not isfinite(1.0 / float(rate))):
                raise ValueError(f"{name} must be a positive finite rate with a finite period, or None")
        seconds = self.max_stale_seconds
        if not isinstance(seconds, Real) or isinstance(seconds, bool) or not isfinite(seconds) or seconds < 0:
            raise ValueError("max_stale_seconds must be finite and non-negative")
        _validate_queue_options(self.queue_max_size, self.queue_drop_policy)


class BoundedFrameQueue:
    """A thread-safe FIFO. Drop counters include packets discarded by clear()."""

    def __init__(self, max_size: int = 8, drop_policy: _DropPolicy = "drop_oldest") -> None:
        _validate_queue_options(max_size, drop_policy)
        self._max_size = max_size
        self._drop_policy = drop_policy
        self._frames: deque[FramePacket] = deque()
        self._lock = Lock()
        self._dropped_frames = 0
        self._total_enqueued = 0

    def push(self, packet: FramePacket) -> bool:
        """Return whether the packet was enqueued."""
        with self._lock:
            if len(self._frames) >= self._max_size:
                self._dropped_frames += 1
                if self._drop_policy == "drop_newest":
                    return False
                self._frames.popleft()
            self._frames.append(packet)
            self._total_enqueued += 1
            return True

    def pop(self) -> FramePacket | None:
        with self._lock:
            return self._frames.popleft() if self._frames else None

    def clear(self) -> None:
        with self._lock:
            self._dropped_frames += len(self._frames)
            self._frames.clear()

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._frames)

    @property
    def max_size(self) -> int:
        return self._max_size

    @property
    def dropped_frames(self) -> int:
        with self._lock:
            return self._dropped_frames

    @property
    def total_enqueued(self) -> int:
        with self._lock:
            return self._total_enqueued

    def _snapshot(self) -> tuple[int, int, int]:
        with self._lock:
            return len(self._frames), self._dropped_frames, self._total_enqueued


class _Segmenter(Protocol):
    def predict_frame(
        self, image_rgb: np.ndarray, frame_id: int, timestamp: float, compute_confidence: bool | None = None,
    ) -> SegmentationResult: ...


class _Detector(Protocol):
    def detect(self, image_rgb: np.ndarray, frame_id: int, timestamp: float) -> DetectionResult: ...


class _Tracker(Protocol):
    def reset(self, stream_id: str | None = None) -> None: ...

    def update(
        self, detections: Sequence[Detection], frame_id: int, timestamp: float, stream_id: str,
        image_hw: tuple[int, int],
    ) -> TrackingResult: ...

    def predict_only(
        self, frame_id: int, timestamp: float, stream_id: str, image_hw: tuple[int, int],
    ) -> TrackingResult: ...


class _DepthEstimator(Protocol):
    def estimate(self, image_rgb: np.ndarray, frame_id: int, timestamp: float) -> DepthResult: ...


def _clear_cuda_cache() -> None:
    try:
        torch.cuda.empty_cache()
    except Exception:
        _LOGGER.exception("Could not clear the perception CUDA cache")


class PerceptionOrchestrator:
    """Serialize model and tracker calls while permitting concurrent frame input.

    Enabled, healthy components yield NOMINAL, including cache hits within the
    staleness limits. Missing or unavailable enabled components yield PARTIAL
    in the absence of errors. An ERROR or INVALID result yields DEGRADED if
    another component is usable and FAILED otherwise. Invalid input always
    yields FAILED. Deliberately disabled components are excluded from health.

    The orchestrator calls optional adapter close methods on shutdown. Callers
    retain ownership of submitted image buffers and must keep them unchanged.
    """

    def __init__(
        self,
        config: OrchestratorConfig,
        segmentation: _Segmenter | None = None,
        detector: _Detector | None = None,
        tracker: _Tracker | None = None,
        depth_estimator: _DepthEstimator | None = None,
    ) -> None:
        self.config = config
        self._segmentation = segmentation
        self._detector = detector
        self._tracker = tracker
        self._depth_estimator = depth_estimator
        self._enabled = {}
        for name in _COMPONENTS:
            override = getattr(config, f"enable_{name}")
            self._enabled[name] = name in _MODE_COMPONENTS[config.mode] if override is None else override
        self._intervals = {
            "segmentation": (config.seg_stride, config.seg_hz),
            "detection": (config.det_stride, config.det_hz),
            "depth": (config.depth_stride, config.depth_hz),
        }
        self._queue = BoundedFrameQueue(config.queue_max_size, config.queue_drop_policy)
        self._processing_lock = Lock()
        self._admission_lock = Lock()
        self._closed = False

        self._stream_id: str | None = None
        self._frame_index = 0
        self._last_runs: dict[_Component, float] = {}
        self._cache: dict[_Component, tuple[_Result, tuple[int, int]]] = {}
        self._tracker_needs_reset = tracker is not None
        self._processed_frames = 0
        self._run_counts = dict.fromkeys(_COMPONENTS, 0)
        self._stale_counts = dict.fromkeys(_COMPONENTS, 0)
        self._error_counts = dict.fromkeys(_COMPONENTS, 0)
        self._status = DegradedModeStatus.PARTIAL

    def submit_frame(self, packet: FramePacket) -> bool:
        with self._admission_lock:
            return not self._closed and self._queue.push(packet)

    def process_next_queued(self) -> PerceptionFrame | None:
        with self._processing_lock:
            packet = self._queue.pop()
            return None if packet is None else self._process_frame(packet)

    def process_frame(self, packet: FramePacket) -> PerceptionFrame:
        with self._processing_lock:
            return self._process_frame(packet)

    def process_rgb(
        self, image_rgb: np.ndarray, *, stream_id: str, frame_id: int, timestamp: float,
        source_metadata: dict | None = None,
    ) -> PerceptionFrame:
        image_error = None
        try:
            image = validate_rgb_frame(image_rgb)
        except ValueError as exc:
            image, image_error = None, str(exc)

        # The contract requires positive geometry even when pixel data is unavailable.
        shape = image.shape if image is not None else (1, 1, 3)
        packet = FramePacket(stream_id, frame_id, timestamp, shape, source_metadata or {}, image_rgb=image)
        with self._processing_lock:
            return self._process_frame(packet, image_error)

    def _process_frame(self, packet: FramePacket, image_error: str | None = None) -> PerceptionFrame:
        if self._closed:
            raise RuntimeError("PerceptionOrchestrator is closed")
        started = perf_counter()
        self._processed_frames += 1
        frame = PerceptionFrame(frame_packet=packet)
        try:
            if not isinstance(packet.stream_id, str) or not packet.stream_id:
                raise ValueError("stream_id must be a non-empty string")
            if packet.stream_id != self._stream_id:
                # Establishing the initial stream preserves its already queued frames.
                self._reset_stream_state(packet.stream_id, clear_queue=self._stream_id is not None)
            if image_error is not None:
                raise ValueError(image_error)
            if packet.image_rgb is None:
                raise ValueError("image_rgb is missing")
            image = validate_rgb_frame(packet.image_rgb)
            if image.shape != packet.original_image_shape:
                raise ValueError("image_rgb shape does not match original_image_shape")
        except ValueError as exc:
            frame.warnings.append(f"Invalid input frame: {exc}")
            for name in _COMPONENTS:
                status = ValidityStatus.INVALID if self._enabled[name] else ValidityStatus.DISABLED
                frame.freshness[name] = ComponentFreshness(name, None, None, None, None, False, status)
            frame.degraded_mode_status = DegradedModeStatus.FAILED
        else:
            frame_id, timestamp = packet.frame_id, packet.source_timestamp
            self._run_component(frame, "segmentation", self._segmentation, lambda adapter: adapter.predict_frame(
                image, frame_id, timestamp, compute_confidence=self.config.compute_seg_confidence,
            ))
            self._run_component(frame, "detection", self._detector, lambda adapter: adapter.detect(
                image, frame_id, timestamp,
            ))
            self._run_component(frame, "tracking", self._tracker, lambda adapter: self._track(adapter, frame))
            self._run_component(frame, "depth", self._depth_estimator, lambda adapter: adapter.estimate(
                image, frame_id, timestamp,
            ))
            try:
                self._attach_object_depths(frame)
            except Exception as exc:
                frame.warnings.append(f"Object depth fusion failed: {type(exc).__name__}: {exc}")
            frame.degraded_mode_status = self._health(frame)
            self._frame_index += 1

        frame.timing_ms["total_ms"] = (perf_counter() - started) * 1000
        self._status = frame.degraded_mode_status
        return frame

    def _should_run(self, name: _Component, timestamp: float) -> bool:
        if self.config.schedule_policy == SchedulePolicy.EVERY_FRAME or name == "tracking":
            return True
        stride, hz = self._intervals[name]
        previous = self._last_runs.get(name)
        return (self._frame_index % stride == 0 or previous is None
                or (hz is not None and timestamp - previous >= 1.0 / hz))

    def _run_component(
        self,
        frame: PerceptionFrame,
        name: _Component,
        adapter: _Adapter | None,
        predict: Callable[[_Adapter], _Result],
    ) -> None:
        if not self._enabled[name]:
            frame.freshness[name] = ComponentFreshness(name, None, None, None, None, False, ValidityStatus.DISABLED)
            return
        if adapter is None:
            frame.freshness[name] = ComponentFreshness(name, None, None, None, None, False, ValidityStatus.MISSING)
            frame.warnings.append(f"{name}: no adapter configured")
            return

        packet = frame.frame_packet
        timestamp = float(packet.source_timestamp)
        if not self._should_run(name, timestamp):
            self._serve_cache(frame, name)
            return

        self._last_runs[name] = timestamp
        self._run_counts[name] += 1
        started = perf_counter()
        error = None
        try:
            result = self._validate_result(name, predict(adapter), packet)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                error = f"CUDA out of memory ({error})"

        elapsed = (perf_counter() - started) * 1000
        if error is not None:
            _clear_cuda_cache()
            result = self._error_result(name, packet, adapter, error, elapsed)

        status = result.validity_status
        if status in _FAILURES:
            self._error_counts[name] += 1
            frame.warnings.append(f"{name}: {result.error_message or status.value}")
        if status == ValidityStatus.VALID and name != "tracking":
            self._cache[name] = replace(result), packet.original_image_shape[:2]
        frame.timing_ms[f"{name}_ms"] = elapsed
        frame.freshness[name] = ComponentFreshness(
            name, result.source_frame_id, result.source_timestamp, 0, 0.0, False, status,
        )
        self._publish(frame, name, result)

    @staticmethod
    def _validate_result(name: _Component, result: _Result, packet: FramePacket) -> _Result:
        if not isinstance(result, _RESULT_TYPES[name]) or not isinstance(result.validity_status, ValidityStatus):
            raise TypeError(f"{name} adapter must return a {_RESULT_TYPES[name].__name__} with explicit validity")
        if (result.source_frame_id != packet.frame_id or result.source_timestamp != packet.source_timestamp
                or result.validity_status == ValidityStatus.STALE):
            raise ValueError(f"{name} adapter must return a result for the current source frame")
        if isinstance(result, TrackingResult) and result.stream_id != packet.stream_id:
            raise ValueError("tracking adapter must return tracks for the current stream")
        if result.validity_status != ValidityStatus.VALID:
            return result
        image_hw = packet.original_image_shape[:2]
        if isinstance(result, SegmentationResult):
            mask = result.class_mask
            if mask is None or mask.shape != image_hw or mask.dtype.kind not in "iu":
                return replace(result, class_mask=None, confidence_map=None, confidence_summary={},
                               validity_status=ValidityStatus.INVALID, error_message="Invalid segmentation class mask")
        if isinstance(result, DetectionResult) and any(
            det.frame_id != packet.frame_id or det.timestamp != packet.source_timestamp for det in result.detections
        ):
            return replace(result, detections=[], validity_status=ValidityStatus.INVALID,
                           error_message="Detections must belong to the current source frame")
        if isinstance(result, DepthResult):
            depth = result.relative_depth_map
            if (depth is None or depth.shape != image_hw or depth.dtype.kind not in "fiu"
                    or result.representation_type != DEPTH_SEMANTICS_RELATIVE_INVERSE
                    or not np.isfinite(depth).all()):
                return replace(result, relative_depth_map=None, normalization_metadata={},
                               validity_status=ValidityStatus.INVALID, error_message="Invalid or non-finite relative depth map")
        return result

    @staticmethod
    def _error_result(name: _Component, packet: FramePacket, adapter: object, error: str, elapsed: float) -> _Result:
        source = packet.frame_id, packet.source_timestamp
        status = ValidityStatus.ERROR
        if name == "tracking":
            tracker_id = getattr(adapter, "tracker_id", name)
            return TrackingResult(*source, packet.stream_id, [], tracker_id, status, elapsed, error)
        model_id = getattr(adapter, "model_id", name)
        if name == "segmentation":
            return SegmentationResult(*source, None, {}, model_id, status, inference_ms=elapsed, error_message=error)
        if name == "detection":
            return DetectionResult(*source, [], model_id, status, elapsed, error)
        return DepthResult(*source, None, DEPTH_SEMANTICS_RELATIVE_INVERSE, {}, model_id, status, elapsed, error)

    @staticmethod
    def _publish(frame: PerceptionFrame, name: _Component, result: _Result) -> None:
        setattr(frame, name, result)
        frame.model_versions[name] = result.tracker_id if isinstance(result, TrackingResult) else result.model_id

    def _serve_cache(self, frame: PerceptionFrame, name: _Component) -> None:
        entry = self._cache.get(name)
        if entry is None:
            frame.freshness[name] = ComponentFreshness(name, None, None, None, None, True, ValidityStatus.MISSING)
            return

        cached, image_hw = entry
        packet = frame.frame_packet
        lag = int(packet.frame_id) - int(cached.source_frame_id)
        age = float(packet.source_timestamp) - float(cached.source_timestamp)
        status = ValidityStatus.MISSING
        if (0 <= lag <= self.config.max_stale_frames and 0 <= age <= self.config.max_stale_seconds
                and image_hw == packet.original_image_shape[:2]):
            status = ValidityStatus.STALE
            self._stale_counts[name] += 1
            self._publish(frame, name, replace(cached, validity_status=status))
        frame.freshness[name] = ComponentFreshness(name, cached.source_frame_id, cached.source_timestamp,
                                                   lag, age, True, status)

    def _track(self, tracker: _Tracker, frame: PerceptionFrame) -> TrackingResult:
        self._reset_tracker_if_needed(tracker)
        packet = frame.frame_packet
        frame_info = packet.frame_id, packet.source_timestamp, packet.stream_id, packet.original_image_shape[:2]
        detection = frame.detection
        if detection is not None and detection.validity_status == ValidityStatus.VALID:
            return tracker.update(detection.detections, *frame_info)
        return tracker.predict_only(*frame_info)

    def _attach_object_depths(self, frame: PerceptionFrame) -> None:
        depth, tracking = frame.depth, frame.tracking
        if depth is None or depth.validity_status not in _USABLE:
            if tracking is not None and any(track.relative_depth is not None for track in tracking.active_tracks):
                frame.tracking = replace(tracking, active_tracks=[replace(track, relative_depth=None)
                                                                  for track in tracking.active_tracks])
            return

        stale_depth = depth.validity_status == ValidityStatus.STALE
        depth_view = replace(depth, validity_status=ValidityStatus.VALID) if stale_depth else depth
        seg = frame.segmentation
        mask = seg.class_mask if seg is not None and seg.validity_status in _USABLE else None
        stale_mask = seg is not None and seg.validity_status == ValidityStatus.STALE

        def summarize(item: Detection | TrackState, stale_box: bool = False) -> ObjectRelativeDepth:
            summary = summarize_object_relative_depth(
                item.bbox, depth_view, mask, movable_class_id=self.config.movable_class_id,
                canonical_class=item.canonical_class,
            )
            used_stale_mask = stale_mask and summary.sampling_method == "seg_movable_intersection"
            if summary.validity_status == ValidityStatus.VALID and (stale_depth or stale_box or used_stale_mask):
                summary.validity_status = ValidityStatus.STALE
            return summary

        summaries = {}
        detection = frame.detection
        if detection is not None and detection.validity_status in _USABLE:
            stale_detections = detection.validity_status == ValidityStatus.STALE
            for idx, det in enumerate(detection.detections):
                summaries[f"det:{idx}"] = summarize(det, stale_box=stale_detections)
        if tracking is not None and tracking.validity_status == ValidityStatus.VALID:
            tracks = []
            for track in tracking.active_tracks:
                summary = summarize(track)
                summaries[f"track:{track.track_id}"] = summary
                tracks.append(replace(track, relative_depth=summary))
            frame.tracking = replace(tracking, active_tracks=tracks)
        frame.object_depths = summaries

    def _health(self, frame: PerceptionFrame) -> DegradedModeStatus:
        statuses = {frame.freshness[name].validity_status for name in _COMPONENTS if self._enabled[name]}
        if statuses & _FAILURES:
            return DegradedModeStatus.DEGRADED if statuses & _USABLE else DegradedModeStatus.FAILED
        if not statuses or statuses - _USABLE:
            return DegradedModeStatus.PARTIAL
        return DegradedModeStatus.NOMINAL

    def reset_stream(self, stream_id: str | None = None) -> None:
        """Discard pending frames and reset scheduling, cache and track IDs."""
        if stream_id is not None and (not isinstance(stream_id, str) or not stream_id):
            raise ValueError("stream_id must be a non-empty string or None")
        with self._processing_lock:
            if self._closed:
                raise RuntimeError("PerceptionOrchestrator is closed")
            self._reset_stream_state(stream_id)
            if self._tracker is not None:
                self._reset_tracker_if_needed(self._tracker)

    def _reset_stream_state(self, stream_id: str | None, *, clear_queue: bool = True) -> None:
        if clear_queue:
            self._queue.clear()
        self._stream_id = stream_id
        self._frame_index = 0
        self._last_runs.clear()
        self._cache.clear()
        self._tracker_needs_reset = self._tracker is not None
        self._status = DegradedModeStatus.PARTIAL

    def _reset_tracker_if_needed(self, tracker: _Tracker) -> None:
        if self._tracker_needs_reset:
            tracker.reset(self._stream_id)
            self._tracker_needs_reset = False

    def get_telemetry_snapshot(self) -> dict[str, Any]:
        """Return lifetime counters and health for the latest frame or reset."""
        with self._processing_lock:
            size, dropped, enqueued = self._queue._snapshot()
            return {
                "processed_frames": self._processed_frames,
                "dropped_frames": dropped,
                "queue_size": size,
                "total_enqueued": enqueued,
                "run_counts": self._run_counts.copy(),
                "stale_counts": self._stale_counts.copy(),
                "error_counts": self._error_counts.copy(),
                "degraded_mode_status": self._status.value,
            }

    def close(self) -> None:
        """Stop accepting frames and release adapter resources. Safe to repeat."""
        with self._processing_lock:
            with self._admission_lock:
                if self._closed:
                    return
                self._closed = True
                self._queue.clear()
            self._cache.clear()
            self._close_adapters()
            self._segmentation = self._detector = self._tracker = self._depth_estimator = None
            _clear_cuda_cache()

    def _close_adapters(self) -> None:
        closed_ids = set()
        for adapter in (self._segmentation, self._detector, self._tracker, self._depth_estimator):
            if adapter is None or id(adapter) in closed_ids:
                continue
            closed_ids.add(id(adapter))
            try:
                close = getattr(adapter, "close", None)
                if callable(close):
                    close()
            except Exception:
                _LOGGER.exception("Could not close perception adapter %s", type(adapter).__name__)

    def __enter__(self) -> PerceptionOrchestrator:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: Any) -> None:
        self.close()
