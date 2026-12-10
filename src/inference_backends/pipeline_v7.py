"""Phase 07 per-stream perception and bounded asynchronous evaluation."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, replace
from math import isfinite
from threading import Condition, Lock, Thread, current_thread
from time import perf_counter
from typing import Any

import numpy as np
import torch

from src.contracts import ComponentFreshness, DegradedModeStatus, FramePacket, PerceptionFrame, ValidityStatus
from src.detection.base import validate_rgb_frame
from src.tracking.bytetrack import ByteTrackTracker

from .backends import upload_rgb
from .contracts import FrameTimingBreakdown, SchedulingProfile

_MODEL_METHODS = {"segmentation": "predict_frame", "detection": "detect", "depth": "estimate"}
_TIMING_PREFIXES = {"segmentation": "seg", "detection": "det", "depth": "depth"}


class Phase07PerceptionPipeline:
    """Process one RGB stream at a time with an optional display-depth stride.

    Depth runs for frame IDs divisible by the stride, even when the worker
    drops frames. A skipped frame without compatible cached depth is missing.
    """

    def __init__(
        self,
        segmentation,
        detection,
        depth,
        *,
        tracker: ByteTrackTracker | None = None,
        scheduling_profile: SchedulingProfile | str = SchedulingProfile.EVERY_FRAME,
        sensor_fps: float = 10.0,
        compute_seg_top2: bool = False,
    ) -> None:
        if not isfinite(sensor_fps) or sensor_fps <= 0:
            raise ValueError("sensor_fps must be finite and positive")
        self.backends = {"segmentation": segmentation, "detection": detection, "depth": depth}
        self.scheduling_profile = SchedulingProfile(scheduling_profile)
        self.sensor_fps = sensor_fps
        self.compute_seg_top2 = compute_seg_top2
        self.tracker = tracker if tracker is not None else ByteTrackTracker(default_fps=sensor_fps)
        self.last_seg_top2: tuple[np.ndarray, np.ndarray] | None = None
        devices = {torch.device(backend.provenance.device) for backend in self.backends.values()
                   if backend.provenance.is_gpu_accelerated}
        if len(devices) > 1:
            raise ValueError("All accelerated backends must use the same CUDA device")
        self._device = next(iter(devices), None)
        self._lock = Lock()
        self._closed = False
        self._stream: str | None = None
        self._last_frame_id = -1
        self._last_timestamp = 0.0
        self._depth_cache = None

    def provenance_summary(self) -> dict[str, dict[str, Any]]:
        summary = {}
        for role, backend in self.backends.items():
            stride = self.scheduling_profile.depth_stride if role == "depth" else 1
            summary[role] = backend.provenance.to_dict() | {
                "stride": stride, "target_update_hz": self.sensor_fps / stride,
            }
        return summary

    def process_rgb(
        self,
        image_rgb: np.ndarray,
        *,
        stream_id: str,
        frame_id: int,
        timestamp: float,
        source_metadata: dict[str, Any] | None = None,
        detection_rgb: np.ndarray | None = None,
    ) -> tuple[PerceptionFrame, FrameTimingBreakdown]:
        packet = FramePacket(stream_id, frame_id, timestamp, validate_rgb_frame(image_rgb).shape,
                             source_metadata or {}, image_rgb)
        return self.process_frame(packet, detection_rgb=detection_rgb)

    def process_frame(self, packet: FramePacket, *, detection_rgb: np.ndarray | None = None) -> tuple[PerceptionFrame, FrameTimingBreakdown]:
        if not isinstance(packet.stream_id, str) or not packet.stream_id:
            raise ValueError("stream_id must be a non-empty string")
        rgb = validate_rgb_frame(packet.image_rgb)
        if detection_rgb is not None:
            detection_rgb = validate_rgb_frame(detection_rgb)
            if detection_rgb.shape != rgb.shape:
                raise ValueError("detection_rgb must match the original RGB frame shape")
        with self._lock:
            if self._closed:
                raise RuntimeError("Phase07PerceptionPipeline is closed")
            if packet.stream_id == self._stream:
                if packet.frame_id <= self._last_frame_id or packet.source_timestamp < self._last_timestamp:
                    raise ValueError("Frame IDs must increase and timestamps must be nondecreasing within a stream")
            else:
                self.tracker.reset(packet.stream_id)
                self._depth_cache = None
                self._stream = packet.stream_id
                self._last_frame_id, self._last_timestamp = -1, 0.0
            return self._process(packet, rgb, detection_rgb)

    def _process(self, packet: FramePacket, rgb: np.ndarray, detection_rgb: np.ndarray | None) -> tuple[PerceptionFrame, FrameTimingBreakdown]:
        started = perf_counter()
        frame = PerceptionFrame(frame_packet=packet)
        fid, timestamp = packet.frame_id, packet.source_timestamp
        original_hw = rgb.shape[:2]
        run_depth = fid % self.scheduling_profile.depth_stride == 0
        self.last_seg_top2 = None
        gpu_rgb = upload_start = upload_end = None
        if self._device is not None:
            active_roles = _MODEL_METHODS if run_depth else ("segmentation", "detection")
            if any(self.backends[role].provenance.is_gpu_accelerated for role in active_roles):
                stream = torch.cuda.current_stream(self._device)
                upload_start = torch.cuda.Event(enable_timing=True)
                upload_end = torch.cuda.Event(enable_timing=True)
                upload_start.record(stream)
                gpu_rgb = upload_rgb(rgb, self._device)
                upload_end.record(stream)

        timings = {}
        for role, method in _MODEL_METHODS.items():
            backend = self.backends[role]
            measured = {}
            if role == "depth" and not run_depth:
                cached = self._depth_cache
                result = (replace(cached, validity_status=ValidityStatus.STALE)
                          if cached is not None and cached.relative_depth_map.shape == original_hw else None)
            else:
                before = perf_counter()
                role_rgb = detection_rgb if role == "detection" and detection_rgb is not None else rgb
                if gpu_rgb is not None and backend.provenance.is_gpu_accelerated:
                    role_gpu_rgb = gpu_rgb if role_rgb is rgb else upload_rgb(role_rgb, self._device)
                    options = {"return_top2": True} if role == "segmentation" and self.compute_seg_top2 else {}
                    result = backend.predict_from_gpu_rgb(role_gpu_rgb, original_hw, fid, timestamp, image_rgb=role_rgb, **options)
                    if role == "segmentation" and self.compute_seg_top2:
                        self.last_seg_top2 = backend.last_seg_top2
                elif role == "segmentation" and self.compute_seg_top2:
                    result, self.last_seg_top2 = backend.predict_frame_with_logits(rgb, fid, timestamp)
                else:
                    result = getattr(backend, method)(role_rgb, fid, timestamp)
                if result.source_frame_id != fid or result.source_timestamp != timestamp:
                    raise ValueError(f"{role} returned mismatched observation metadata")
                if role == "depth":
                    self._depth_cache = replace(result) if result.validity_status == ValidityStatus.VALID else None
                measured = getattr(backend, "last_timings", None) or {"infer_ms": (perf_counter() - before) * 1000}
            setattr(frame, role, result)
            frame.freshness[role] = self._freshness(role, result, packet)
            frame.model_versions[role] = backend.provenance.model_id
            for stage in ("preprocess_ms", "infer_ms", "postprocess_ms"):
                timings[f"{_TIMING_PREFIXES[role]}_{stage}"] = measured.get(stage, 0.0)
            if result is not None and result.error_message:
                frame.warnings.append(f"{role}: {result.error_message}")

        before = perf_counter()
        if frame.detection.validity_status == ValidityStatus.VALID:
            frame.tracking = self.tracker.update(frame.detection.detections, fid, timestamp, packet.stream_id, original_hw)
        else:
            frame.tracking = self.tracker.predict_only(fid, timestamp, packet.stream_id, original_hw)
        tracking_ms = (perf_counter() - before) * 1000
        frame.freshness["tracking"] = self._freshness("tracking", frame.tracking, packet)
        statuses = {item.validity_status for item in frame.freshness.values()}
        if statuses & {ValidityStatus.INVALID, ValidityStatus.ERROR}:
            frame.degraded_mode_status = DegradedModeStatus.DEGRADED
        elif ValidityStatus.MISSING in statuses:
            frame.degraded_mode_status = DegradedModeStatus.PARTIAL
        rgb_ms = 0.0
        if upload_end is not None:
            if not upload_end.query():
                upload_end.synchronize()
            rgb_ms = upload_start.elapsed_time(upload_end)
        total_ms = (perf_counter() - started) * 1000
        fresh_fields = {}
        for role, prefix in _TIMING_PREFIXES.items():
            item = frame.freshness[role]
            fresh_fields[f"{prefix}_fresh"] = item.validity_status == ValidityStatus.VALID and not item.is_stale
            fresh_fields[f"{prefix}_age_sec"] = item.age_sec
        breakdown = FrameTimingBreakdown(
            frame_id=fid, timestamp_sec=timestamp, rgb_upload_ms=rgb_ms, tracking_ms=tracking_ms,
            total_perception_ms=total_ms, **timings, **fresh_fields,
            backend_kinds={role: backend.provenance.backend_kind.value for role, backend in self.backends.items()},
        )
        frame.timing_ms = timings | {"rgb_upload_ms": rgb_ms, "tracking_ms": tracking_ms,
                                     "total_perception_ms": total_ms}
        self._last_frame_id, self._last_timestamp = fid, timestamp
        return frame, breakdown

    @staticmethod
    def _freshness(role: str, result, packet: FramePacket) -> ComponentFreshness:
        if result is None:
            return ComponentFreshness(role, None, None, None, None, False, ValidityStatus.MISSING)
        lag = packet.frame_id - result.source_frame_id
        age = packet.source_timestamp - result.source_timestamp
        return ComponentFreshness(role, result.source_frame_id, result.source_timestamp, lag, age,
                                  result.validity_status == ValidityStatus.STALE, result.validity_status)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._depth_cache = self.last_seg_top2 = None
            errors = []
            for backend in self.backends.values():
                try:
                    backend.close()
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise ExceptionGroup("Errors closing Phase 07 backends", errors)


@dataclass(frozen=True)
class AsyncPerceptionResult:
    perception_frame: PerceptionFrame
    timing: FrameTimingBreakdown
    dropped_frames: int
    observation_age_sec: float | None
    queue_wait_sec: float


class AsyncBoundedPerceptionWorker:
    """One in-flight frame, two FIFO pending frames, explicit oldest-frame cancellation."""

    maxsize = 2
    drop_policy = "drop_oldest"

    def __init__(self, pipeline: Phase07PerceptionPipeline) -> None:
        self.pipeline = pipeline
        self._condition = Condition()
        self._pending: deque[tuple[FramePacket, Future[AsyncPerceptionResult], float]] = deque()
        self._dropped_frames = 0
        self._closed = False
        self._latest: tuple[str, int, float] | None = None
        self._thread = Thread(target=self._run, name="aura-phase07-perception", daemon=True)
        self._thread.start()

    @property
    def dropped_frames(self) -> int:
        with self._condition:
            return self._dropped_frames

    def submit_frame(self, packet: FramePacket) -> Future[AsyncPerceptionResult]:
        """Queue owned RGB storage and return a future cancelled if the frame is dropped."""
        if not isinstance(packet.stream_id, str) or not packet.stream_id:
            raise ValueError("stream_id must be a non-empty string")
        rgb = validate_rgb_frame(packet.image_rgb)
        future: Future[AsyncPerceptionResult] = Future()
        dropped = None
        with self._condition:
            if self._closed:
                raise RuntimeError("AsyncBoundedPerceptionWorker is closed")
            if self._latest is not None and packet.stream_id == self._latest[0]:
                _, latest_id, latest_timestamp = self._latest
                if packet.frame_id <= latest_id or packet.source_timestamp < latest_timestamp:
                    raise ValueError("Queued frame IDs must increase and timestamps must be nondecreasing within a stream")
            owned = replace(packet, image_rgb=rgb.copy(order="C"), source_metadata=dict(packet.source_metadata))
            if len(self._pending) == self.maxsize:
                _, dropped, _ = self._pending.popleft()
                self._dropped_frames += 1
            self._latest = packet.stream_id, packet.frame_id, packet.source_timestamp
            self._pending.append((owned, future, perf_counter()))
            self._condition.notify()
        if dropped is not None:
            dropped.cancel()
        return future

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending or self._closed)
                if not self._pending:
                    return
                packet, future, enqueued_at = self._pending.popleft()
            if not future.set_running_or_notify_cancel():
                continue
            queue_wait = perf_counter() - enqueued_at
            try:
                frame, timing = self.pipeline.process_frame(packet)
                with self._condition:
                    newest = self._latest
                    age = (newest[2] - packet.source_timestamp
                           if newest is not None and newest[0] == packet.stream_id else None)
                    dropped = self._dropped_frames
                future.set_result(AsyncPerceptionResult(frame, timing, dropped, age, queue_wait))
            except Exception as exc:
                future.set_exception(exc)

    def close(self) -> None:
        """Drain retained work, join the worker, then close its pipeline."""
        if current_thread() is self._thread:
            raise RuntimeError("Close the perception worker from outside its inference thread")
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._thread.join()
        self._latest = None
        self.pipeline.close()
