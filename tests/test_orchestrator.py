"""CPU-only orchestration, cache provenance, failure injection, and video parity."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

from inference import engine, segmentation_fast
from inference.segmentation_fast import FastSegmentationAdapter
from src.contracts import (
    DEPTH_SEMANTICS_RELATIVE_INVERSE,
    BoundingBoxXYXY,
    DegradedModeStatus,
    DepthResult,
    Detection,
    DetectionResult,
    FramePacket,
    ObservationStatus,
    SegmentationResult,
    ValidityStatus,
)
from src.perception.comma10k import ROAD_CLASS_NAMES, UNKNOWN_CLASS_ID, render_overlay
from src.perception.orchestrator import (
    BoundedFrameQueue,
    OrchestratorConfig,
    PerceptionMode,
    PerceptionOrchestrator,
    SchedulePolicy,
)
from src.tracking.bytetrack import ByteTrackTracker
from training.trainer import CHECKPOINT_SCHEMA_VERSION

_COMPONENTS = ("segmentation", "detection", "tracking", "depth")
_IMAGE_HW = (12, 16)
_BBOX = BoundingBoxXYXY(0, 0, 12, 10)


def _packet(frame_id: int, timestamp: float | None = None, stream_id: str = "clip") -> FramePacket:
    image = np.zeros((*_IMAGE_HW, 3), dtype=np.uint8)
    return FramePacket(stream_id, frame_id, frame_id / 8 if timestamp is None else timestamp,
                       image.shape, image_rgb=image)


class _Segmenter:
    model_id = "mock-segmentation"
    movable_class_id = 3

    def predict_frame(self, image_rgb, frame_id, timestamp, compute_confidence=None):
        mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
        mask[:3] = self.movable_class_id
        confidence = np.full(mask.shape, 0.75, dtype=np.float32) if compute_confidence else None
        return SegmentationResult(frame_id, timestamp, mask, {}, self.model_id, ValidityStatus.VALID, confidence)


class _Detector:
    model_id = "mock-detector"

    def detect(self, image_rgb, frame_id, timestamp):
        detection = Detection(frame_id, timestamp, _BBOX, "car", 2, "car", 0.9, self.model_id)
        return DetectionResult(frame_id, timestamp, [detection], self.model_id, ValidityStatus.VALID)


class _DepthEstimator:
    model_id = "mock-depth"

    def estimate(self, image_rgb, frame_id, timestamp):
        raw = np.full(image_rgb.shape[:2], 2.0, dtype=np.float32)
        raw[:3] = 8.0
        return DepthResult(frame_id, timestamp, raw, DEPTH_SEMANTICS_RELATIVE_INVERSE, {}, self.model_id,
                           ValidityStatus.VALID)


@pytest.fixture
def adapters():
    tracker = ByteTrackTracker(min_hits=1)
    tracker.reset = Mock(wraps=tracker.reset)
    tracker.update = Mock(wraps=tracker.update)
    tracker.predict_only = Mock(wraps=tracker.predict_only)
    return dict(segmentation=_Segmenter(), detector=_Detector(), tracker=tracker, depth_estimator=_DepthEstimator())


@pytest.mark.parametrize(
    ("mode", "enabled"),
    [
        (PerceptionMode.SEGMENTATION_ONLY, {"segmentation"}),
        (PerceptionMode.DETECTION_ONLY, {"detection"}),
        (PerceptionMode.DETECTION_TRACKING, {"detection", "tracking"}),
        (PerceptionMode.DEPTH_ONLY, {"depth"}),
        (PerceptionMode.FULL, set(_COMPONENTS)),
    ],
)
def test_modes(mode, enabled, adapters) -> None:
    orchestrator = PerceptionOrchestrator(OrchestratorConfig(mode=mode), **adapters)
    result = orchestrator.process_frame(_packet(0))

    assert result.degraded_mode_status == DegradedModeStatus.NOMINAL
    assert not result.warnings
    assert set(result.model_versions) == enabled
    assert set(result.timing_ms) == {"total_ms", *(f"{name}_ms" for name in enabled)}
    assert orchestrator.get_telemetry_snapshot()["run_counts"] == {name: int(name in enabled) for name in _COMPONENTS}
    for name in _COMPONENTS:
        if name in enabled:
            assert getattr(result, name).validity_status == ValidityStatus.VALID
            assert result.freshness[name].validity_status == ValidityStatus.VALID
        else:
            assert getattr(result, name) is None
            assert result.freshness[name].validity_status == ValidityStatus.DISABLED


def test_component_overrides_keep_tracking_enabled_independent_of_detection(adapters) -> None:
    config = OrchestratorConfig(mode=PerceptionMode.DETECTION_ONLY, enable_detection=False, enable_segmentation=True,
                                enable_tracking=True, compute_seg_confidence=True)
    orchestrator = PerceptionOrchestrator(config, **adapters)
    frame = orchestrator.process_rgb(_packet(0).image_rgb, stream_id="clip", frame_id=0, timestamp=0.5,
                                     source_metadata={"source": "synthetic"})

    assert frame.frame_packet.source_metadata == {"source": "synthetic"}
    assert frame.segmentation.confidence_map.shape == _IMAGE_HW
    assert frame.detection is None and frame.depth is None
    assert frame.freshness["detection"].validity_status == ValidityStatus.DISABLED
    assert frame.tracking.validity_status == ValidityStatus.VALID
    assert frame.degraded_mode_status == DegradedModeStatus.NOMINAL
    adapters["tracker"].predict_only.assert_called_once_with(0, 0.5, "clip", _IMAGE_HW)
    adapters["tracker"].update.assert_not_called()


def test_enabled_but_unconfigured_components_are_missing(adapters) -> None:
    orchestrator = PerceptionOrchestrator(OrchestratorConfig(), segmentation=adapters["segmentation"])
    frame = orchestrator.process_frame(_packet(0))

    assert frame.degraded_mode_status == DegradedModeStatus.PARTIAL
    assert frame.segmentation.validity_status == ValidityStatus.VALID
    assert all(frame.freshness[name].validity_status == ValidityStatus.MISSING for name in ("detection", "tracking", "depth"))
    assert orchestrator.get_telemetry_snapshot()["run_counts"] == dict.fromkeys(_COMPONENTS, 0) | {"segmentation": 1}


@pytest.mark.parametrize("policy", list(SchedulePolicy))
def test_schedule_run_counts_and_freshness(policy, adapters) -> None:
    config = OrchestratorConfig(schedule_policy=policy, seg_stride=3, det_stride=2, depth_stride=4)
    orchestrator = PerceptionOrchestrator(config, **adapters)
    first_frame = 11
    results = [orchestrator.process_frame(_packet(first_frame + index)) for index in range(8)]
    expected = {
        "segmentation": (0, 3, 6), "detection": (0, 2, 4, 6), "tracking": tuple(range(8)), "depth": (0, 4),
    }
    if policy == SchedulePolicy.EVERY_FRAME:
        expected = dict.fromkeys(_COMPONENTS, tuple(range(8)))

    telemetry = orchestrator.get_telemetry_snapshot()
    assert telemetry["processed_frames"] == 8
    assert telemetry["run_counts"] == {name: len(attempts) for name, attempts in expected.items()}
    assert telemetry["stale_counts"] == {name: 8 - len(attempts) for name, attempts in expected.items()}
    assert telemetry["error_counts"] == dict.fromkeys(_COMPONENTS, 0)
    assert telemetry["degraded_mode_status"] == "nominal"

    for index, frame in enumerate(results):
        assert frame.degraded_mode_status == DegradedModeStatus.NOMINAL
        for name, attempts in expected.items():
            source_index = max(attempt for attempt in attempts if attempt <= index)
            lag = index - source_index
            freshness = frame.freshness[name]
            component = getattr(frame, name)
            original = getattr(results[source_index], name)
            assert freshness.source_frame_id == component.source_frame_id == first_frame + source_index
            assert freshness.source_timestamp == component.source_timestamp == (first_frame + source_index) / 8
            assert freshness.frame_lag == lag and freshness.age_sec == lag / 8
            assert freshness.is_stale == bool(lag)
            assert freshness.validity_status == component.validity_status == (
                ValidityStatus.STALE if lag else ValidityStatus.VALID
            )
            assert original.validity_status == ValidityStatus.VALID
            if lag:
                assert component is not original
                if name == "segmentation":
                    assert np.shares_memory(component.class_mask, original.class_mask)
                elif name == "depth":
                    assert np.shares_memory(component.relative_depth_map, original.relative_depth_map)
                elif name == "detection":
                    assert component.detections is original.detections

        track, = frame.tracking.active_tracks
        assert track.observation_status == (ObservationStatus.OBSERVED if index in expected["detection"]
                                            else ObservationStatus.PREDICTED)

    updates = adapters["tracker"].update.call_args_list
    assert [call.args[1] for call in updates] == [first_frame + idx for idx in expected["detection"]]
    assert all([det.frame_id for det in call.args[0]] == [call.args[1]] for call in updates)
    predictions = adapters["tracker"].predict_only.call_args_list
    assert [call.args[0] for call in predictions] == [first_frame + idx for idx in range(8) if idx not in expected["detection"]]


def test_scheduled_rate_and_stride_are_independent_triggers(adapters) -> None:
    config = OrchestratorConfig(schedule_policy=SchedulePolicy.SCHEDULED, seg_stride=3, det_stride=4, depth_stride=5,
                                seg_hz=2.0, det_hz=2.0, depth_hz=2.0)
    orchestrator = PerceptionOrchestrator(config, **adapters)
    timestamps = (0.0, 0.125, 0.5, 0.625, 0.75, 0.875, 1.125, 1.5)
    results = [orchestrator.process_frame(_packet(index, time)) for index, time in enumerate(timestamps)]

    ran = {name: [i for i, result in enumerate(results) if result.freshness[name].validity_status == ValidityStatus.VALID]
           for name in _COMPONENTS}
    assert ran == {"segmentation": [0, 2, 3, 6], "detection": [0, 2, 4, 7], "depth": [0, 2, 5, 7],
                   "tracking": list(range(8))}


@pytest.mark.parametrize(("frame_id", "timestamp", "status"), [
    (12, 5.25, ValidityStatus.STALE),   # Both limits are inclusive.
    (13, 5.125, ValidityStatus.MISSING),  # Only the source-frame budget expires.
    (11, 5.5, ValidityStatus.MISSING),  # Only the source-time budget expires.
])
def test_cache_staleness_caps_use_source_ids_and_timestamps(frame_id, timestamp, status, adapters) -> None:
    config = OrchestratorConfig(schedule_policy=SchedulePolicy.SCHEDULED, seg_stride=4, det_stride=4, depth_stride=4,
                                max_stale_frames=2, max_stale_seconds=0.25)
    orchestrator = PerceptionOrchestrator(config, **adapters)
    orchestrator.process_frame(_packet(10, 5.0))
    skipped = orchestrator.process_frame(_packet(frame_id, timestamp))

    for name in ("segmentation", "detection", "depth"):
        freshness = skipped.freshness[name]
        assert freshness.validity_status == status and freshness.is_stale
        assert freshness.source_frame_id == 10 and freshness.frame_lag == frame_id - 10
        assert freshness.source_timestamp == 5.0 and freshness.age_sec == timestamp - 5.0
        assert (getattr(skipped, name) is None) == (status == ValidityStatus.MISSING)
    assert skipped.tracking.active_tracks[0].observation_status == ObservationStatus.PREDICTED
    if status == ValidityStatus.MISSING:
        assert skipped.degraded_mode_status == DegradedModeStatus.PARTIAL
        assert skipped.object_depths == {}


def test_first_failure_does_not_create_cache_and_rate_uses_last_attempt(adapters, monkeypatch) -> None:
    segmenter = adapters["segmentation"]
    predict = segmenter.predict_frame
    monkeypatch.setattr(segmenter, "predict_frame", Mock(side_effect=[RuntimeError("backend offline"),
                                                                      predict(_packet(2).image_rgb, 2, 0.5)]))
    config = OrchestratorConfig(mode=PerceptionMode.SEGMENTATION_ONLY, schedule_policy=SchedulePolicy.SCHEDULED,
                                seg_stride=5, seg_hz=2.0)
    orchestrator = PerceptionOrchestrator(config, segmentation=segmenter)
    failed = orchestrator.process_frame(_packet(0, 0.0))
    skipped = orchestrator.process_frame(_packet(1, 0.125))
    recovered = orchestrator.process_frame(_packet(2, 0.5))

    assert failed.segmentation.validity_status == ValidityStatus.ERROR
    assert failed.degraded_mode_status == DegradedModeStatus.FAILED
    assert skipped.segmentation is None and skipped.degraded_mode_status == DegradedModeStatus.PARTIAL
    freshness = skipped.freshness["segmentation"]
    assert freshness.is_stale and freshness.validity_status == ValidityStatus.MISSING
    assert freshness.source_frame_id is None and freshness.frame_lag is None
    assert recovered.degraded_mode_status == DegradedModeStatus.NOMINAL


@pytest.mark.parametrize("reset_to", [None, "clip-b"])
def test_stream_switch_and_explicit_reset_isolate_tracks_and_cached_results(reset_to, adapters, monkeypatch) -> None:
    config = OrchestratorConfig(schedule_policy=SchedulePolicy.SCHEDULED, seg_stride=2, det_stride=2, depth_stride=2)
    orchestrator = PerceptionOrchestrator(config, **adapters)
    old = orchestrator.process_frame(_packet(10, stream_id="clip-a"))
    assert old.tracking.active_tracks[0].track_id == 1
    orchestrator.process_frame(_packet(11, stream_id="clip-a"))
    assert orchestrator.submit_frame(_packet(12, stream_id="clip-a"))

    with monkeypatch.context() as patch:
        patch.setattr(adapters["detector"], "detect", Mock(side_effect=RuntimeError("clip-b detector outage")))
        switched = orchestrator.process_frame(_packet(12, stream_id="clip-b"))
    assert switched.segmentation.source_frame_id == 12
    assert switched.detection.validity_status == ValidityStatus.ERROR
    assert switched.tracking.active_tracks == []
    assert orchestrator.process_next_queued() is None

    skipped = orchestrator.process_frame(_packet(13, stream_id="clip-b"))
    assert skipped.detection is None and skipped.freshness["detection"].validity_status == ValidityStatus.MISSING
    assert skipped.segmentation.source_frame_id == 12
    fresh = orchestrator.process_frame(_packet(14, stream_id="clip-b"))
    track, = fresh.tracking.active_tracks
    assert (track.stream_id, track.track_id, track.first_seen_frame_id, track.hits) == ("clip-b", 1, 14, 1)
    assert len(track.history_centers) == 1

    assert orchestrator.submit_frame(_packet(15, stream_id="clip-b"))
    orchestrator.reset_stream(reset_to)
    adapters["tracker"].reset.assert_called_with(reset_to)
    assert orchestrator.process_next_queued() is None
    restarted = orchestrator.process_frame(_packet(0, stream_id="clip-b"))
    assert restarted.detection.source_frame_id == restarted.depth.source_frame_id == 0
    track, = restarted.tracking.active_tracks
    assert (track.track_id, track.hits, track.first_seen_frame_id) == (1, 1, 0)
    assert orchestrator.get_telemetry_snapshot()["dropped_frames"] == 2


@pytest.mark.parametrize(("policy", "accepted", "remaining"), [
    ("drop_oldest", True, (1, 2)), ("drop_newest", False, (0, 1)),
])
def test_queue_is_bounded_fifo_and_counts_all_discards(policy, accepted, remaining) -> None:
    queue = BoundedFrameQueue(2, policy)
    assert queue.max_size == 2 and queue.pop() is None
    assert queue.push(_packet(0)) and queue.push(_packet(1))
    assert queue.push(_packet(2)) == accepted
    assert queue.size == 2 and queue.dropped_frames == 1
    assert queue.total_enqueued == 2 + int(accepted)
    assert queue.pop().frame_id == remaining[0]
    assert queue.pop().frame_id == remaining[1]
    assert queue.pop() is None

    queue.push(_packet(3))
    queue.clear()
    queue.clear()
    assert queue.size == 0 and queue.dropped_frames == 2
    assert queue.total_enqueued == 3 + int(accepted)


def test_concurrent_producers_keep_the_queue_bounded() -> None:
    queue = BoundedFrameQueue(4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(queue.push, [_packet(index) for index in range(32)]))
    assert queue.size == 4 and queue.total_enqueued == 32 and queue.dropped_frames == 28
    assert len({queue.pop().frame_id for _ in range(4)}) == 4
    assert queue.pop() is None


def test_queued_processing_retains_initial_stream_backlog(adapters) -> None:
    config = OrchestratorConfig(mode=PerceptionMode.DETECTION_ONLY, queue_max_size=2)
    orchestrator = PerceptionOrchestrator(config, **adapters)
    for index in range(3):
        assert orchestrator.submit_frame(_packet(index))
    assert orchestrator.process_next_queued().frame_packet.frame_id == 1
    assert orchestrator.process_next_queued().frame_packet.frame_id == 2
    assert orchestrator.process_next_queued() is None
    telemetry = orchestrator.get_telemetry_snapshot()
    assert (telemetry["queue_size"], telemetry["dropped_frames"], telemetry["total_enqueued"]) == (0, 1, 3)


def test_object_depth_intersection_uses_configured_class_and_preserves_stale_depth_provenance(adapters) -> None:
    adapters["segmentation"].movable_class_id = 7
    config = OrchestratorConfig(schedule_policy=SchedulePolicy.SCHEDULED, seg_stride=3, movable_class_id=7,
                                det_stride=2, depth_stride=2)
    orchestrator = PerceptionOrchestrator(config, **adapters)
    fresh, stale, depth_refreshed = [orchestrator.process_frame(_packet(i, 0.5 + i / 8)) for i in range(3)]

    for frame, status, depth_frame_id in ((fresh, ValidityStatus.VALID, 0), (stale, ValidityStatus.STALE, 0),
                                          (depth_refreshed, ValidityStatus.STALE, 2)):
        track, = frame.tracking.active_tracks
        assert set(frame.object_depths) == {f"track:{track.track_id}", "det:0"}
        assert track.relative_depth is frame.object_depths[f"track:{track.track_id}"]
        for summary in frame.object_depths.values():
            assert summary.relative_depth == 8.0
            assert summary.valid_pixel_coverage == pytest.approx(0.3)
            assert summary.depth_dispersion == 0.0
            assert summary.sampling_method == "seg_movable_intersection"
            assert summary.validity_status == status
            assert (summary.depth_frame_id, summary.depth_timestamp) == (depth_frame_id, 0.5 + depth_frame_id / 8)
            assert summary.semantics == DEPTH_SEMANTICS_RELATIVE_INVERSE
    assert stale.depth.validity_status == ValidityStatus.STALE
    assert depth_refreshed.depth.validity_status == ValidityStatus.VALID


def test_expired_segmentation_is_excluded_from_depth_intersection(adapters) -> None:
    config = OrchestratorConfig(schedule_policy=SchedulePolicy.SCHEDULED, seg_stride=2, det_stride=1, depth_stride=1,
                                max_stale_frames=0)
    orchestrator = PerceptionOrchestrator(config, **adapters)
    orchestrator.process_frame(_packet(0))
    frame = orchestrator.process_frame(_packet(1))

    assert frame.segmentation is None
    assert frame.freshness["segmentation"].validity_status == ValidityStatus.MISSING
    assert set(frame.object_depths) == {"track:1", "det:0"}
    for summary in frame.object_depths.values():
        assert summary.validity_status == ValidityStatus.VALID
        assert summary.sampling_method == "eroded_center_roi" and summary.relative_depth == 2.0


@pytest.mark.parametrize("bad_image", [None, "not pixels", np.zeros((0, 0, 3), dtype=np.uint8),
                                       np.zeros((12, 16), dtype=np.uint8), np.zeros((12, 16, 3), dtype=np.float32),
                                       np.zeros((3, 4, 3), dtype=np.uint8)],
                         ids=["missing", "not-array", "empty", "bad-channels", "bad-dtype", "shape-mismatch"])
def test_invalid_or_corrupted_packet_fails_without_running_adapters(bad_image, adapters) -> None:
    orchestrator = PerceptionOrchestrator(OrchestratorConfig(), **adapters)
    packet = _packet(0)
    packet.image_rgb = bad_image  # Simulate corruption after construction and before consumption.
    frame = orchestrator.process_frame(packet)

    assert frame.degraded_mode_status == DegradedModeStatus.FAILED
    assert "Invalid input frame" in frame.warnings[0]
    assert all(frame.freshness[name].validity_status == ValidityStatus.INVALID for name in _COMPONENTS)
    assert all(getattr(frame, name) is None for name in _COMPONENTS)
    assert frame.object_depths == {}
    assert orchestrator.get_telemetry_snapshot()["run_counts"] == dict.fromkeys(_COMPONENTS, 0)


def test_process_rgb_reports_malformed_payload_as_invalid(adapters) -> None:
    orchestrator = PerceptionOrchestrator(OrchestratorConfig(), **adapters)
    frame = orchestrator.process_rgb(np.zeros((4, 3)), stream_id="clip", frame_id=5, timestamp=1.25)
    assert frame.degraded_mode_status == DegradedModeStatus.FAILED
    assert frame.frame_packet.frame_id == 5 and frame.frame_packet.image_rgb is None
    assert "(H, W, 3)" in frame.warnings[0]


@pytest.mark.parametrize(("adapter", "method", "component"), [
    ("segmentation", "predict_frame", "segmentation"),
    ("detector", "detect", "detection"),
    ("tracker", "update", "tracking"),
    ("depth_estimator", "estimate", "depth"),
])
def test_component_runtime_errors_are_isolated(adapter, method, component, adapters, monkeypatch) -> None:
    monkeypatch.setattr(adapters[adapter], method, Mock(side_effect=RuntimeError("test backend fault")))
    orchestrator = PerceptionOrchestrator(OrchestratorConfig(), **adapters)
    frame = orchestrator.process_frame(_packet(0))

    assert frame.degraded_mode_status == DegradedModeStatus.DEGRADED
    result = getattr(frame, component)
    assert result.validity_status == ValidityStatus.ERROR
    assert result.error_message == "RuntimeError: test backend fault"
    assert frame.warnings == [f"{component}: RuntimeError: test backend fault"]
    normal = set(_COMPONENTS) - {component}
    assert all(getattr(frame, name).validity_status == ValidityStatus.VALID for name in normal)
    assert orchestrator.get_telemetry_snapshot()["error_counts"][component] == 1


def test_cuda_oom_clears_cache_and_recovers_on_next_frame(adapters, monkeypatch) -> None:
    clear_cuda = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", clear_cuda)
    orchestrator = PerceptionOrchestrator(OrchestratorConfig(), **adapters)
    with monkeypatch.context() as patch:
        patch.setattr(adapters["segmentation"], "predict_frame", Mock(side_effect=torch.cuda.OutOfMemoryError("mock OOM")))
        failed = orchestrator.process_frame(_packet(0))

    clear_cuda.assert_called_once_with()
    assert failed.segmentation.validity_status == ValidityStatus.ERROR
    assert failed.degraded_mode_status == DegradedModeStatus.DEGRADED
    assert "CUDA out of memory" in failed.warnings[0] and "mock OOM" in failed.segmentation.error_message
    assert all(getattr(failed, name).validity_status == ValidityStatus.VALID for name in ("detection", "tracking", "depth"))
    assert orchestrator.process_frame(_packet(1)).degraded_mode_status == DegradedModeStatus.NOMINAL


@pytest.mark.parametrize("failure_status", [ValidityStatus.ERROR, ValidityStatus.MISSING, ValidityStatus.INVALID])
def test_detection_dropout_coasts_then_valid_empty_detection_and_recovery(failure_status, adapters, monkeypatch) -> None:
    orchestrator = PerceptionOrchestrator(OrchestratorConfig(mode=PerceptionMode.DETECTION_TRACKING), **adapters)
    start = orchestrator.process_frame(_packet(0))
    first_track, = start.tracking.active_tracks
    with monkeypatch.context() as patch:
        patch.setattr(adapters["detector"], "detect", Mock(side_effect=[
            DetectionResult(1, 0.125, [], "mock-detector", failure_status, error_message="detector dropout"),
            DetectionResult(2, 0.25, [], "mock-detector", ValidityStatus.VALID),
        ]))
        dropout = orchestrator.process_frame(_packet(1))
        no_objects = orchestrator.process_frame(_packet(2))
    recovered = orchestrator.process_frame(_packet(3))

    predicted, = dropout.tracking.active_tracks
    assert predicted.observation_status == ObservationStatus.PREDICTED
    assert predicted.track_id == first_track.track_id and predicted.last_seen_frame_id == 0
    expected_health = DegradedModeStatus.PARTIAL if failure_status == ValidityStatus.MISSING else DegradedModeStatus.DEGRADED
    assert dropout.degraded_mode_status == expected_health
    assert no_objects.detection.validity_status == ValidityStatus.VALID
    assert recovered.tracking.active_tracks[0].track_id == first_track.track_id
    assert recovered.tracking.active_tracks[0].observation_status == ObservationStatus.OBSERVED
    adapters["tracker"].predict_only.assert_called_once_with(1, 0.125, "clip", _IMAGE_HW)
    updates = adapters["tracker"].update.call_args_list
    assert [call.args[1] for call in updates] == [0, 2, 3]
    assert updates[1].args[0] == []


def test_stale_detection_rows_never_reach_tracker_update(adapters, monkeypatch) -> None:
    orchestrator = PerceptionOrchestrator(OrchestratorConfig(mode=PerceptionMode.DETECTION_TRACKING), **adapters)
    initial = orchestrator.process_frame(_packet(0))
    detector = adapters["detector"]
    monkeypatch.setattr(detector, "detect", Mock(return_value=DetectionResult(
        1, 0.125, initial.detection.detections, detector.model_id, ValidityStatus.VALID,
    )))

    frame = orchestrator.process_frame(_packet(1))

    assert frame.detection.validity_status == ValidityStatus.INVALID
    assert frame.detection.detections == []
    assert frame.tracking.active_tracks[0].observation_status == ObservationStatus.PREDICTED
    assert adapters["tracker"].update.call_count == 1
    adapters["tracker"].predict_only.assert_called_once_with(1, 0.125, "clip", _IMAGE_HW)


@pytest.mark.parametrize("bad_depth", [None, np.ones((1, 2), dtype=np.float32),
                                       np.full(_IMAGE_HW, np.nan, dtype=np.float32),
                                       np.full(_IMAGE_HW, np.inf, dtype=np.float32)],
                         ids=["missing-map", "bad-shape", "nan", "infinity"])
def test_invalid_depth_map_is_rejected_before_object_fusion(bad_depth, adapters, monkeypatch) -> None:
    monkeypatch.setattr(adapters["depth_estimator"], "estimate", Mock(return_value=DepthResult(
        0, 0.0, bad_depth, DEPTH_SEMANTICS_RELATIVE_INVERSE, {}, "mock-depth", ValidityStatus.VALID,
    )))
    frame = PerceptionOrchestrator(OrchestratorConfig(), **adapters).process_frame(_packet(0))

    assert frame.depth.validity_status == frame.freshness["depth"].validity_status == ValidityStatus.INVALID
    assert frame.depth.relative_depth_map is None
    assert frame.degraded_mode_status == DegradedModeStatus.DEGRADED
    assert frame.object_depths == {} and frame.tracking.active_tracks[0].relative_depth is None


def test_context_manager_drains_queue_and_shuts_down_once(adapters, monkeypatch) -> None:
    clear_cuda = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", clear_cuda)
    adapters["detector"].close = Mock()
    with PerceptionOrchestrator(OrchestratorConfig(), **adapters) as orchestrator:
        assert orchestrator.process_frame(_packet(0)).degraded_mode_status == DegradedModeStatus.NOMINAL
        assert orchestrator.submit_frame(_packet(1))

    orchestrator.close()
    clear_cuda.assert_called_once_with()
    adapters["detector"].close.assert_called_once_with()
    assert not orchestrator.submit_frame(_packet(2)) and orchestrator.process_next_queued() is None
    assert orchestrator.get_telemetry_snapshot()["dropped_frames"] == 1
    with pytest.raises(RuntimeError, match="closed"):
        orchestrator.process_frame(_packet(2))


class _TinyLogits(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("offset", torch.tensor(0.25, dtype=torch.float32))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        red, green, blue = image.unbind(dim=1)
        return torch.stack((red, green, blue, -red, -blue + self.offset), dim=1)


@pytest.fixture
def media_dir():
    with TemporaryDirectory(prefix="aura-t204-") as directory:
        yield Path(directory)


@pytest.fixture
def phase01_reference(media_dir, monkeypatch):
    path = media_dir / "small_checkpoint.pt"
    model = _TinyLogits()
    torch.save({
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "arch": "mobilenet_v3_large_unet",
        "num_classes": len(ROAD_CLASS_NAMES),
        "ignore_index": UNKNOWN_CLASS_ID,
        "image_hw": _IMAGE_HW,
        "class_names": ROAD_CLASS_NAMES,
        "imagenet_mean": (0.485, 0.456, 0.406),
        "imagenet_std": (0.229, 0.224, 0.225),
        "pretrained_backbone": False,
        "epoch": 1,
        "best_val_miou": 0.0,
        "epochs_without_improvement": 0,
        "class_weights": [1.0] * len(ROAD_CLASS_NAMES),
        "train_config": {},
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
        "scaler_state_dict": {},
    }, path)
    build = Mock(side_effect=lambda arch, num_classes, pretrained: _TinyLogits())
    monkeypatch.setattr(engine, "build_segmentation_model", build)
    monkeypatch.setattr(segmentation_fast, "build_segmentation_model", build)
    return path, engine.SegmentationInferenceEngine(path, device="cpu"), build


def test_fast_adapter_loads_phase01_schema_and_matches_confidence(phase01_reference) -> None:
    checkpoint, reference, build_model = phase01_reference
    adapter = FastSegmentationAdapter(checkpoint, device="cpu", compute_confidence=True)
    build_model.assert_called_with("mobilenet_v3_large_unet", len(ROAD_CLASS_NAMES), pretrained=False)
    image = np.random.default_rng(17).integers(0, 256, (32, 48, 3), dtype=np.uint8)
    expected = reference.predict_rgb(image)
    actual = adapter.predict_frame(image, 12, 3.5)

    assert actual.validity_status == ValidityStatus.VALID
    assert actual.model_id == reference.arch == adapter.arch
    assert actual.inference_ms > 0
    assert (actual.source_frame_id, actual.source_timestamp) == (12, 3.5)
    assert actual.class_mask.shape == (32, 48) and actual.class_mask.dtype == np.uint8
    assert actual.confidence_map.shape == (32, 48) and actual.confidence_map.dtype == np.float32
    np.testing.assert_array_equal(actual.class_mask, expected.class_ids)
    np.testing.assert_allclose(actual.confidence_map, expected.confidence, rtol=0, atol=1e-7)
    assert actual.confidence_summary == pytest.approx({"mean_confidence": expected.mean_confidence,
                                                       "low_confidence_ratio": expected.low_confidence_ratio})


def test_fast_adapter_injected_model_bypasses_checkpoint_and_softmax(media_dir, monkeypatch) -> None:
    adapter = FastSegmentationAdapter(media_dir / "missing.pt", device="cpu", input_hw=_IMAGE_HW,
                                      model=_TinyLogits(), arch="tiny", class_names=ROAD_CLASS_NAMES)
    image = _packet(0).image_rgb[:, ::-1]
    expected = adapter.predict_frame(image, compute_confidence=True)
    assert expected.validity_status == ValidityStatus.VALID and expected.confidence_map is not None
    monkeypatch.setattr(torch.Tensor, "softmax", Mock(side_effect=AssertionError("unexpected softmax")))
    fast = adapter.predict_frame(image, compute_confidence=False)
    default = adapter.predict_frame(image)

    assert fast.validity_status == default.validity_status == ValidityStatus.VALID
    assert fast.model_id == "tiny" and fast.confidence_map is None and fast.confidence_summary == {}
    assert default.confidence_map is None
    assert not fast.class_mask.flags.writeable
    np.testing.assert_array_equal(fast.class_mask, expected.class_mask)


def test_fast_adapter_explains_missing_checkpoint(media_dir) -> None:
    absent = media_dir / "missing.pt"
    with pytest.raises(FileNotFoundError, match="Checkpoint file not found: .*missing.pt"):
        FastSegmentationAdapter(absent, device="cpu")


def test_fast_adapter_reports_invalid_rgb_and_handles_cuda_oom(monkeypatch) -> None:
    model = _TinyLogits()
    adapter = FastSegmentationAdapter(device="cpu", input_hw=_IMAGE_HW, model=model)
    invalid = adapter.predict_frame(np.empty((*_IMAGE_HW, 3), dtype=np.float32))
    assert invalid.validity_status == ValidityStatus.INVALID and "uint8" in invalid.error_message

    clear_cuda = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", clear_cuda)
    with monkeypatch.context() as patch:
        patch.setattr(model, "forward", Mock(side_effect=torch.cuda.OutOfMemoryError("mock model OOM")))
        failed = adapter.predict_frame(_packet(1).image_rgb, 1, 0.125)
    assert failed.validity_status == ValidityStatus.ERROR and failed.class_mask is None
    assert "CUDA out of memory" in failed.error_message
    clear_cuda.assert_called_once_with()
    assert adapter.predict_frame(_packet(2).image_rgb).validity_status == ValidityStatus.VALID


def test_cuda_preprocessing_transfers_uint8_before_normalizing(monkeypatch) -> None:
    adapter = FastSegmentationAdapter(device="cpu", input_hw=_IMAGE_HW, model=_TinyLogits())
    image = _packet(0).image_rgb[:, ::-1]
    expected = adapter.predict_frame(image)
    adapter.device = torch.device("cuda")
    adapter._mean_t = torch.from_numpy(adapter._mean).view(3, 1, 1)
    adapter._std_t = torch.from_numpy(adapter._std).view(3, 1, 1)

    transfers = []
    real_to = torch.Tensor.to

    def transfer_on_cpu(tensor, *args, **kwargs):
        if args == (adapter.device,):
            transfers.append((tensor.dtype, tuple(tensor.shape), kwargs.get("non_blocking")))
            return tensor
        return real_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", transfer_on_cpu)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    result = adapter.predict_frame(image)

    assert result.validity_status == ValidityStatus.VALID
    assert transfers == [(torch.uint8, (*_IMAGE_HW, 3), True)]
    np.testing.assert_array_equal(result.class_mask, expected.class_mask)


def _decode_bgr(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        frames = []
        while True:
            ok, image = capture.read()
            if not ok:
                return frames
            frames.append(image)
    finally:
        capture.release()


def test_fast_video_overlay_matches_phase01_before_encoding(media_dir, phase01_reference, monkeypatch) -> None:
    _, reference, _ = phase01_reference
    source, output = media_dir / "source.mp4", media_dir / "overlay.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (64, 48))
    rng = np.random.default_rng(23)
    try:
        assert writer.isOpened()
        for _ in range(5):
            writer.write(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
    finally:
        writer.release()
    decoded = _decode_bgr(source)
    assert len(decoded) == 5
    alpha = 0.45
    references = []
    for bgr in decoded:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        class_mask = reference.predict_rgb(rgb).class_ids
        references.append((class_mask, render_overlay(rgb, class_mask, alpha)))

    buffers = []
    render = segmentation_fast.fast_render_segmentation_overlay

    def verify_render(bgr, mask, alpha, *, bgr_mode, out_buf, color_buf):
        index = len(buffers)
        assert bgr_mode and out_buf is not None and color_buf is not None
        np.testing.assert_array_equal(bgr, decoded[index])
        expected_mask, expected_rgb = references[index]
        np.testing.assert_array_equal(mask, expected_mask)
        actual_bgr = render(bgr, mask, alpha, bgr_mode=bgr_mode, out_buf=out_buf, color_buf=color_buf)
        assert actual_bgr is out_buf
        diff = np.abs(actual_bgr[..., ::-1].astype(np.int16) - expected_rgb.astype(np.int16))
        assert diff.max() <= 1
        buffers.append((out_buf, color_buf))
        return actual_bgr

    color_conversions = []
    convert = cv2.cvtColor

    def verify_convert(image, code):
        color_conversions.append((image.shape, code))
        return convert(image, code)

    adapter = FastSegmentationAdapter(device="cpu", input_hw=_IMAGE_HW, model=_TinyLogits(), compute_confidence=True)
    monkeypatch.setattr(segmentation_fast, "fast_render_segmentation_overlay", verify_render)
    monkeypatch.setattr(cv2, "cvtColor", verify_convert)
    monkeypatch.setattr(torch.Tensor, "softmax", Mock(side_effect=AssertionError("video must bypass confidence")))
    summary = adapter.predict_video_fast(source, output, overlay_alpha=alpha)

    assert len(buffers) == 5 and all(out is buffers[0][0] and color is buffers[0][1] for out, color in buffers)
    assert color_conversions == [((*_IMAGE_HW, 3), cv2.COLOR_BGR2RGB)] * 5
    assert set(summary) == {"frames_processed", "corrupted_frames", "model_only_fps", "end_to_end_fps",
                            "latency_summary", "per_frame_timings", "output_video_path", "output_fps"}
    stages = {"decode_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "render_ms", "encode_ms", "total_ms"}
    assert set(summary["latency_summary"]) == stages
    assert all(set(stats) == {"mean", "p50", "p95"} for stats in summary["latency_summary"].values())
    assert all(set(timing) == stages | {"frame_index"} for timing in summary["per_frame_timings"])
    assert summary["frames_processed"] == 5 and summary["corrupted_frames"] == 0
    assert 0 < summary["end_to_end_fps"] <= summary["model_only_fps"]
    assert summary["output_video_path"] == str(output) and summary["output_fps"] == 8.0
    assert [item["frame_index"] for item in summary["per_frame_timings"]] == list(range(5))
    encoded = _decode_bgr(output)
    assert len(encoded) == 5 and all(frame.shape == (48, 64, 3) for frame in encoded)
