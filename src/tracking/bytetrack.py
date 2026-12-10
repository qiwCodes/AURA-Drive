"""ByteTrack-style IoU association and shared offline tracker lifecycle."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Integral, Real
from sys import float_info, maxsize
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.contracts import (
    BoundingBoxXYXY,
    Detection,
    ObservationStatus,
    TrackingResult,
    TrackLifecycleState,
    TrackState,
    TrafficLightAssessment,
    ValidityStatus,
)

from .kalman import KalmanBoxFilter, _validate_image_box, _validated_min_size


def _box_overlaps(
    first: Sequence[BoundingBoxXYXY],
    second: Sequence[BoundingBoxXYXY],
    *,
    intersection_over_first: bool = False,
) -> np.ndarray:
    left = np.array([bbox.as_tuple() for bbox in first]).reshape(-1, 4)
    right = np.array([bbox.as_tuple() for bbox in second]).reshape(-1, 4)
    upper_left = np.maximum(left[:, None, :2], right[None, :, :2])
    lower_right = np.minimum(left[:, None, 2:], right[None, :, 2:])
    intersection = np.maximum(lower_right - upper_left, 0.0).prod(axis=2)
    left_area = (left[:, 2:] - left[:, :2]).prod(axis=1)[:, None]
    if intersection_over_first:
        denominator = left_area
    else:
        right_area = (right[:, 2:] - right[:, :2]).prod(axis=1)
        denominator = left_area - intersection + right_area
    return np.divide(intersection, denominator, out=np.zeros_like(intersection), where=denominator > 0)


def _gated_assignment(scores: np.ndarray, eligible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximize valid match count, then total score for scores in [0, 1]."""
    if not eligible.any():
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    # A missing valid pair costs more than any possible improvement in total score.
    priority = min(scores.shape) + 1
    rows, columns = linear_sum_assignment(np.where(eligible, priority + scores, 0.0), maximize=True)
    selected = eligible[rows, columns]
    return rows[selected], columns[selected]


def _is_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _unit_threshold(value: float, name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return float(value)


@dataclass(slots=True)
class _Track:
    track_id: int
    filter: KalmanBoxFilter
    bbox: BoundingBoxXYXY | None
    canonical_class: str
    confidence: float
    traffic_light: TrafficLightAssessment | None
    first_seen_frame_id: int
    first_seen_timestamp: float
    last_seen_frame_id: int
    last_seen_timestamp: float
    lifecycle: TrackLifecycleState
    history: deque[tuple[float, float]]
    hits: int = 1


class BaseMultiObjectTracker(ABC):
    """Shared per-stream tracking API for offline and simulated perception.

    IDs start at 1 for each stream/reset. Frame IDs must increase strictly
    within a stream, and timestamps are finite, non-negative and nondecreasing.
    Invalid frame metadata or detections from another frame raise ValueError
    before advancing the tracker. Equal timestamps are valid on distinct frames.

    Class-aware matching requires exact canonical class equality. Confirmation
    counts detection hits. A detector miss drops a tentative track and marks a
    confirmed track lost. A scheduled detector skip only coasts each track,
    preserving its lifecycle until a detection update or expiry. Expired tracks
    are removed. Skipped frame IDs count toward the frame budget, and the time
    budget measures elapsed seconds from the last matched detection.

    Output filters affect visibility only. If supplied, the latest image bounds
    are reused within the stream. Tracks wholly outside the image stay internal
    until they reenter or expire. Observed boxes use the current detection;
    predicted boxes retain the last detection confidence and clear traffic_light.
    """

    tracker_id: str

    def __init__(
        self,
        *,
        high_thresh: float = 0.50,
        init_thresh: float | None = None,
        iou_threshold: float = 0.30,
        class_aware: bool = True,
        min_hits: int = 2,
        max_lost_frames: int = 30,
        max_lost_seconds: float | None = 1.0,
        default_fps: float = 30.0,
        min_box_size: float = 1.0,
        max_history: int = 30,
        include_tentative: bool = False,
        include_predicted: bool = True,
    ) -> None:
        self.high_thresh = _unit_threshold(high_thresh, "high_thresh")
        self.init_thresh = self.high_thresh if init_thresh is None else _unit_threshold(init_thresh, "init_thresh")
        self.iou_threshold = _unit_threshold(iou_threshold, "iou_threshold")
        if not _is_integer(min_hits) or min_hits < 1:
            raise ValueError("min_hits must be a positive integer")
        if not _is_integer(max_lost_frames) or max_lost_frames < 0:
            raise ValueError("max_lost_frames must be a non-negative integer")
        if not _is_integer(max_history) or not 0 <= max_history <= maxsize:
            raise ValueError("max_history must be a non-negative integer within the platform limit")
        if (max_lost_seconds is not None
                and (not isinstance(max_lost_seconds, Real) or isinstance(max_lost_seconds, bool)
                     or not 0 <= max_lost_seconds <= float_info.max)):
            raise ValueError("max_lost_seconds must be finite and non-negative, or None")
        if (not isinstance(default_fps, Real) or isinstance(default_fps, bool)
                or not 0 < default_fps <= float_info.max):
            raise ValueError("default_fps must be positive with a finite frame period")
        fps = float(default_fps)
        if fps == 0 or not isfinite(1 / fps):
            raise ValueError("default_fps must be positive with a finite frame period")

        self.class_aware = class_aware
        self.min_hits = int(min_hits)
        self.max_lost_frames = int(max_lost_frames)
        self.max_lost_seconds = None if max_lost_seconds is None else float(max_lost_seconds)
        self.default_fps = fps
        self.min_box_size = _validated_min_size(min_box_size)
        self.max_history = int(max_history)
        self.include_tentative = include_tentative
        self.include_predicted = include_predicted
        self.reset()

    def reset(self, stream_id: str | None = None) -> None:
        """Clear tracks, clocks, image bounds and the ID counter."""
        if stream_id is not None and (not isinstance(stream_id, str) or not stream_id):
            raise ValueError("stream_id must be a non-empty string")
        self._stream_id = stream_id
        self._tracks: dict[int, _Track] = {}
        self._last_frame_id: int | None = None
        self._last_timestamp: float | None = None
        self._image_hw: tuple[int, int] | None = None
        self._next_track_id = 1

    def update(
        self,
        detections: Sequence[Detection],
        frame_id: int,
        timestamp: float,
        stream_id: str,
        image_hw: tuple[int, int] | None = None,
    ) -> TrackingResult:
        """Advance a frame on which the detector ran, including valid empty results."""
        return self._step(detections, frame_id, timestamp, stream_id, image_hw, detector_ran=True)

    def predict_only(
        self,
        frame_id: int,
        timestamp: float,
        stream_id: str,
        image_hw: tuple[int, int] | None = None,
    ) -> TrackingResult:
        """Advance a frame on which the scheduler skipped detection."""
        return self._step((), frame_id, timestamp, stream_id, image_hw, detector_ran=False)

    def _step(
        self,
        detections: Sequence[Detection],
        frame_id: int,
        timestamp: float,
        stream_id: str,
        image_hw: tuple[int, int] | None,
        *,
        detector_ran: bool,
    ) -> TrackingResult:
        start = perf_counter()
        if not isinstance(stream_id, str) or not stream_id:
            raise ValueError("stream_id must be a non-empty string")
        if not _is_integer(frame_id) or frame_id < 0:
            raise ValueError("frame_id must be a non-negative integer")
        if (not isinstance(timestamp, Real) or isinstance(timestamp, bool)
                or not 0 <= timestamp <= float_info.max):
            raise ValueError("timestamp must be finite and non-negative")
        if image_hw is not None and (not isinstance(image_hw, tuple) or len(image_hw) != 2
                                     or not all(_is_integer(size) and size > 0 for size in image_hw)):
            raise ValueError("image_hw must be (height, width) with positive integers")

        frame_id, timestamp = int(frame_id), float(timestamp)
        stream_changed = stream_id != self._stream_id
        previous_timestamp = None if stream_changed else self._last_timestamp
        if previous_timestamp is not None and timestamp < previous_timestamp:
            raise ValueError("timestamp must be nondecreasing within a stream")
        if not stream_changed and self._last_frame_id is not None and frame_id <= self._last_frame_id:
            raise ValueError("frame_id must be strictly increasing within a stream")
        bounds = image_hw if image_hw is not None or stream_changed else self._image_hw
        fresh = self._prepare_detections(detections, frame_id, bounds)
        if stream_changed:
            self.reset(stream_id)
        self._image_hw = bounds

        dt = 1 / self.default_fps if previous_timestamp is None else timestamp - previous_timestamp
        for track in list(self._tracks.values()):
            # The current frame may still match, so only earlier frames are known misses.
            if self._past_lost_limit(track, frame_id - 1, timestamp):
                self._expire(track)
                continue
            track.bbox = _clip_box(track.filter.predict(dt), bounds)

        if detector_ran:
            matched, new_detections = self._match_detections(list(self._tracks.values()), fresh)
            for track, detection in matched:
                self._observe(track, detection, frame_id, timestamp)
        else:
            new_detections = []

        for track in list(self._tracks.values()):
            if track.last_seen_frame_id == frame_id:
                continue
            if self._past_lost_limit(track, frame_id, timestamp):
                self._expire(track)
            elif detector_ran:
                if track.lifecycle == TrackLifecycleState.TENTATIVE:
                    self._expire(track)
                else:
                    track.lifecycle = TrackLifecycleState.LOST

        for detection in new_detections:
            if detection.confidence >= self.init_thresh:
                self._start_track(detection, frame_id, timestamp)

        self._last_frame_id, self._last_timestamp = frame_id, timestamp
        tracks = self._snapshot(frame_id, stream_id)
        return TrackingResult(
            source_frame_id=frame_id, source_timestamp=timestamp, stream_id=stream_id,
            active_tracks=tracks, tracker_id=self.tracker_id, validity_status=ValidityStatus.VALID,
            update_ms=(perf_counter() - start) * 1000,
        )

    @staticmethod
    def _prepare_detections(
        detections: Sequence[Detection], frame_id: int, bounds: tuple[int, int] | None,
    ) -> list[Detection]:
        prepared = []
        for detection in detections:
            if (not isinstance(detection, Detection) or not _is_integer(detection.frame_id)
                    or detection.frame_id != frame_id):
                raise ValueError("each detection must belong to the current frame_id")
            if not isinstance(detection.canonical_class, str) or not detection.canonical_class:
                raise ValueError("detection canonical_class must be a non-empty string")
            _unit_threshold(detection.confidence, "detection confidence")
            _validate_image_box(detection.bbox)
            box = _clip_box(detection.bbox, bounds)
            if box is not None:
                prepared.append(detection if box == detection.bbox else replace(detection, bbox=box))
        return prepared

    def _past_lost_limit(self, track: _Track, frame_id: int, timestamp: float) -> bool:
        return (frame_id - track.last_seen_frame_id > self.max_lost_frames
                or (self.max_lost_seconds is not None
                    and timestamp > track.last_seen_timestamp + self.max_lost_seconds))

    def _expire(self, track: _Track) -> None:
        track.lifecycle = TrackLifecycleState.EXPIRED
        del self._tracks[track.track_id]

    def _observe(self, track: _Track, detection: Detection, frame_id: int, timestamp: float) -> None:
        track.filter.update(detection.bbox)
        track.bbox = detection.bbox
        track.canonical_class = detection.canonical_class
        track.confidence = float(detection.confidence)
        track.traffic_light = detection.traffic_light
        track.last_seen_frame_id, track.last_seen_timestamp = frame_id, timestamp
        track.hits += 1
        if track.hits >= self.min_hits:
            track.lifecycle = TrackLifecycleState.CONFIRMED

    def _start_track(self, detection: Detection, frame_id: int, timestamp: float) -> None:
        lifecycle = TrackLifecycleState.CONFIRMED if self.min_hits == 1 else TrackLifecycleState.TENTATIVE
        track = _Track(
            track_id=self._next_track_id, filter=KalmanBoxFilter(detection.bbox, min_box_size=self.min_box_size),
            bbox=detection.bbox, canonical_class=detection.canonical_class, confidence=float(detection.confidence),
            traffic_light=detection.traffic_light, first_seen_frame_id=frame_id, first_seen_timestamp=timestamp,
            last_seen_frame_id=frame_id, last_seen_timestamp=timestamp, lifecycle=lifecycle,
            history=deque(maxlen=self.max_history),
        )
        self._tracks[track.track_id] = track
        self._next_track_id += 1

    def _snapshot(self, frame_id: int, stream_id: str) -> list[TrackState]:
        states = []
        for track in self._tracks.values():
            if track.bbox is None:
                continue
            track.history.append(track.bbox.center)
            observed = track.last_seen_frame_id == frame_id
            if track.lifecycle == TrackLifecycleState.TENTATIVE and not self.include_tentative:
                continue
            if not observed and not self.include_predicted:
                continue
            states.append(TrackState(
                track_id=track.track_id, stream_id=stream_id, canonical_class=track.canonical_class,
                bbox=track.bbox, detection_confidence=track.confidence,
                first_seen_timestamp=track.first_seen_timestamp, last_seen_timestamp=track.last_seen_timestamp,
                first_seen_frame_id=track.first_seen_frame_id, last_seen_frame_id=track.last_seen_frame_id,
                age_frames=frame_id - track.first_seen_frame_id + 1, hits=track.hits,
                time_since_update=frame_id - track.last_seen_frame_id, lifecycle_state=track.lifecycle,
                observation_status=ObservationStatus.OBSERVED if observed else ObservationStatus.PREDICTED,
                image_plane_velocity_px_per_s=track.filter.velocity_px_per_s, history_centers=list(track.history),
                traffic_light=track.traffic_light if observed else None,
            ))
        return states

    def _associate(
        self, tracks: list[_Track], detections: list[Detection],
    ) -> tuple[list[tuple[_Track, Detection]], list[_Track], list[Detection]]:
        visible = [(track, track.bbox) for track in tracks if track.bbox is not None]
        if not visible or not detections:
            return [], tracks, detections
        ious = _box_overlaps([box for _, box in visible], [detection.bbox for detection in detections])
        eligible = (ious >= self.iou_threshold) & (ious > 0)
        if self.class_aware:
            track_classes = np.array([track.canonical_class for track, _ in visible])
            detection_classes = np.array([detection.canonical_class for detection in detections])
            eligible &= track_classes[:, None] == detection_classes
        rows, columns = _gated_assignment(ious, eligible)
        matches = [(visible[row][0], detections[column]) for row, column in zip(rows, columns, strict=True)]
        matched_ids = {track.track_id for track, _ in matches}
        unmatched_tracks = [track for track in tracks if track.track_id not in matched_ids]
        matched_columns = set(columns)
        unmatched_detections = [detection for i, detection in enumerate(detections) if i not in matched_columns]
        return matches, unmatched_tracks, unmatched_detections

    @abstractmethod
    def _match_detections(
        self, tracks: list[_Track], detections: list[Detection],
    ) -> tuple[list[tuple[_Track, Detection]], list[Detection]]:
        """Return matched pairs and remaining detections eligible for initialization."""


def _clip_box(bbox: BoundingBoxXYXY, image_hw: tuple[int, int] | None) -> BoundingBoxXYXY | None:
    return bbox if image_hw is None else bbox.clip(*image_hw)


class ByteTrackTracker(BaseMultiObjectTracker):
    """BYTE association as described by Zhang et al. (arXiv:2110.06864).

    High-score detections match established tracks first. Low-score detections
    can update unmatched confirmed tracks. Remaining high scores then confirm
    tentative tracks or start new ones at ``init_thresh``.
    """

    tracker_id = "bytetrack"

    def __init__(self, *, low_thresh: float = 0.10, **kwargs) -> None:
        super().__init__(**kwargs)
        self.low_thresh = _unit_threshold(low_thresh, "low_thresh")
        if self.low_thresh > self.high_thresh:
            raise ValueError("low_thresh must be <= high_thresh")

    def _match_detections(
        self, tracks: list[_Track], detections: list[Detection],
    ) -> tuple[list[tuple[_Track, Detection]], list[Detection]]:
        high = [detection for detection in detections if detection.confidence >= self.high_thresh]
        low = [detection for detection in detections if self.low_thresh <= detection.confidence < self.high_thresh]
        established = [track for track in tracks if track.lifecycle != TrackLifecycleState.TENTATIVE]
        tentative = [track for track in tracks if track.lifecycle == TrackLifecycleState.TENTATIVE]

        primary, unmatched, high = self._associate(established, high)
        still_confirmed = [track for track in unmatched if track.lifecycle == TrackLifecycleState.CONFIRMED]
        recovered, _, _ = self._associate(still_confirmed, low)
        confirmed, _, high = self._associate(tentative, high)
        return primary + recovered + confirmed, high
