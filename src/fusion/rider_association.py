"""Conservative image-plane association for COCO riders and two-wheelers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from numbers import Integral

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.contracts.perception import (
    DEPTH_SEMANTICS_RELATIVE_INVERSE,
    BoundingBoxXYXY,
    Detection,
    ObjectRelativeDepth,
    ObservationStatus,
    TrackState,
    ValidityStatus,
    _JsonContract,
)


class RiderAssociationStatus(str, Enum):
    CYCLIST = "cyclist"
    MOTORCYCLIST = "motorcyclist"
    UNASSOCIATED_PERSON = "unassociated_person"
    UNASSOCIATED_BICYCLE = "unassociated_bicycle"
    UNASSOCIATED_MOTORCYCLE = "unassociated_motorcycle"
    AMBIGUOUS_ASSOCIATION = "ambiguous_association"


_SINGLE_STATUSES = {
    "person": RiderAssociationStatus.UNASSOCIATED_PERSON,
    "bicycle": RiderAssociationStatus.UNASSOCIATED_BICYCLE,
    "motorcycle": RiderAssociationStatus.UNASSOCIATED_MOTORCYCLE,
}
_COMPOSITE_STATUSES = {"bicycle": RiderAssociationStatus.CYCLIST, "motorcycle": RiderAssociationStatus.MOTORCYCLIST}


@dataclass
class AssociatedEntity(_JsonContract):
    entity_id: str
    status: RiderAssociationStatus
    canonical_class: str
    bbox: BoundingBoxXYXY
    confidence: float
    association_confidence: float
    rider_track_id: int | None
    vehicle_track_id: int | None
    rider_index: int | None
    vehicle_index: int | None
    original_classes: list[str]
    original_track_ids: list[int]
    reason: str
    observation_status: str
    relative_depth: ObjectRelativeDepth | None


@dataclass(frozen=True)
class RiderAssociationConfig:
    min_confidence: float = 0.45
    ambiguous_floor: float = 0.25
    max_horiz_offset_ratio: float = 0.75
    min_horiz_overlap_ratio: float = 0.25
    max_depth_diff_norm: float = 0.25
    min_rider_above_bike_ratio: float = 0.05
    temporal_bonus: float = 0.12
    temporal_history_frames: int = 10

    def __post_init__(self) -> None:
        if not 0 < self.ambiguous_floor <= self.min_confidence <= 1:
            raise ValueError("association thresholds must satisfy 0 < ambiguous_floor <= min_confidence <= 1")
        if not 0 < self.min_horiz_overlap_ratio <= 1 or not 0 <= self.temporal_bonus <= 1:
            raise ValueError("horizontal overlap and temporal bonus must be valid proportions")
        if not isfinite(self.max_horiz_offset_ratio) or self.max_horiz_offset_ratio <= 0:
            raise ValueError("max_horiz_offset_ratio must be finite and positive")
        for name in ("max_depth_diff_norm", "min_rider_above_bike_ratio"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (not isinstance(self.temporal_history_frames, Integral) or isinstance(self.temporal_history_frames, bool)
                or self.temporal_history_frames < 0):
            raise ValueError("temporal_history_frames must be a nonnegative integer")


@dataclass(frozen=True)
class _Observation:
    index: int
    canonical_class: str
    bbox: BoundingBoxXYXY
    confidence: float
    track_id: int | None
    observation_status: str
    depth: ObjectRelativeDepth | None

    @property
    def item_id(self) -> str:
        return f"track:{self.track_id}" if self.track_id is not None else f"det:{self.index}"


@dataclass(frozen=True)
class _PairEvidence:
    score: float
    reason: str
    eligible: bool = False


def _depth_value(depth: ObjectRelativeDepth | None) -> float | None:
    if (depth is None or depth.validity_status != ValidityStatus.VALID
            or depth.semantics != DEPTH_SEMANTICS_RELATIVE_INVERSE
            or depth.relative_depth is None or not isfinite(depth.relative_depth)):
        return None
    return float(depth.relative_depth)


def _track_pair(rider: _Observation, vehicle: _Observation) -> tuple[int, int] | None:
    if rider.track_id is None or vehicle.track_id is None:
        return None
    return rider.track_id, vehicle.track_id


class RiderAssociator:
    """Associate rider-class inputs in one active stream and preserve unresolved observations."""

    def __init__(self, config: RiderAssociationConfig = RiderAssociationConfig()) -> None:
        self.config = config
        self.reset()

    def reset(self, stream_id: str | None = None) -> None:
        """Clear accepted co-occurrences and optionally select the next stream."""
        self._stream_id = stream_id
        self._frame_id: int | None = None
        self._recent_matches: dict[tuple[int, int], int] = {}

    def _score_pair(
        self, rider: _Observation, vehicle: _Observation, depth_span: float, seen_recently: bool,
    ) -> _PairEvidence:
        cfg = self.config
        person, bike = rider.bbox, vehicle.bbox
        offset = abs(person.center[0] - bike.center[0]) / bike.width
        overlap_width = max(0.0, min(person.x2, bike.x2) - max(person.x1, bike.x1))
        overlap = overlap_width / min(person.width, bike.width)
        if offset > cfg.max_horiz_offset_ratio or overlap < cfg.min_horiz_overlap_ratio:
            return _PairEvidence(0.0, "horizontal_misalignment")

        head_above = (bike.y1 - person.y1) / bike.height
        feet_below = (person.y2 - bike.y2) / bike.height
        if (head_above <= -0.25 or feet_below > 0.25 or person.y2 <= bike.y1
                or not 0.5 <= person.height / bike.height <= 3.5):
            return _PairEvidence(0.0, "implausible_rider_vertical_geometry")

        rider_depth, bike_depth = _depth_value(rider.depth), _depth_value(vehicle.depth)
        if rider_depth is not None and bike_depth is not None:
            scale = max(depth_span, abs(rider_depth), abs(bike_depth), 1.0)
            if abs(rider_depth - bike_depth) / scale > cfg.max_depth_diff_norm:
                return _PairEvidence(0.0, "relative_depth_mismatch")

        alignment = (overlap + 1 - offset / cfg.max_horiz_offset_ratio) / 2
        head_support = min(1.0, head_above + 0.25)
        foot_support = 1 - max(0.0, feet_below) / 0.25
        posture = (head_support + foot_support) / 2
        # Lateral alignment carries more weight than bbox height, which varies by posture.
        score = (0.65 * alignment + 0.35 * posture) * min(rider.confidence, vehicle.confidence)
        if head_above < cfg.min_rider_above_bike_ratio:
            return _PairEvidence(score, "insufficient_rider_height_above_vehicle")
        if ObservationStatus.PREDICTED in (rider.observation_status, vehicle.observation_status) and not seen_recently:
            return _PairEvidence(score, "unconfirmed_predicted_pair")
        if seen_recently:
            score = min(1.0, score + cfg.temporal_bonus)
        if score < cfg.min_confidence:
            return _PairEvidence(score, "borderline_association_geometry")
        reason = "geometry_and_recent_cooccurrence" if seen_recently else "compatible_rider_geometry"
        return _PairEvidence(score, reason, eligible=True)

    def associate(
        self,
        items: Sequence[Detection | TrackState],
        *,
        stream_id: str | None = None,
        frame_id: int | None = None,
        depth_span: float = 0.0,
        object_depths: Mapping[str, ObjectRelativeDepth] | None = None,
    ) -> list[AssociatedEntity]:
        """Return rider entities in input order, with a composite at its earliest member index.

        Input indices refer to ``items``. Callers keep non-rider classes separately.
        Pass the current frame ID when there can be gaps between calls. An
        ambiguous pair keeps its members as separate entities with original boxes.
        """
        if not isfinite(depth_span) or depth_span < 0:
            raise ValueError("depth_span must be finite and nonnegative")
        input_streams = {item.stream_id for item in items if isinstance(item, TrackState)}
        if len(input_streams) > 1:
            raise ValueError("rider association requires tracks from a single stream")
        if stream_id is None:
            stream_id = next(iter(input_streams), self._stream_id or "default")
        if not isinstance(stream_id, str) or not stream_id:
            raise ValueError("stream_id must be a non-empty string")
        previous_frame = self._frame_id if stream_id == self._stream_id else None
        if frame_id is None:
            frame_id = 0 if previous_frame is None else previous_frame + 1
        if not isinstance(frame_id, Integral) or isinstance(frame_id, bool) or frame_id < 0:
            raise ValueError("frame_id must be a nonnegative integer")
        if previous_frame is not None and frame_id <= previous_frame:
            raise ValueError("frame_id must increase within a stream")

        recent = {
            pair: last_frame for pair, last_frame in self._recent_matches.items()
            if frame_id - last_frame <= self.config.temporal_history_frames
        } if previous_frame is not None else {}

        observations: list[_Observation] = []
        track_ids: set[int] = set()
        for index, item in enumerate(items):
            if item.canonical_class not in _SINGLE_STATUSES:
                continue
            is_track = isinstance(item, TrackState)
            track_id = item.track_id if is_track else None
            if track_id is not None:
                if track_id in track_ids:
                    raise ValueError(f"duplicate rider association track ID {track_id}")
                track_ids.add(track_id)
            confidence = item.detection_confidence if is_track else item.confidence
            if not 0 <= confidence <= 1:
                raise ValueError("rider and vehicle confidence must be in [0, 1]")
            item_id = f"track:{track_id}" if is_track else f"det:{index}"
            fallback_depth = item.relative_depth if is_track else None
            depth = object_depths.get(item_id, fallback_depth) if object_depths is not None else fallback_depth
            observations.append(_Observation(
                index, item.canonical_class, item.bbox, confidence, track_id,
                ObservationStatus(item.observation_status).value if is_track else ObservationStatus.OBSERVED.value,
                depth,
            ))

        riders = [item for item in observations if item.canonical_class == "person"]
        vehicles = [item for item in observations if item.canonical_class in _COMPOSITE_STATUSES]
        weights = np.zeros((len(riders), len(vehicles)), dtype=np.float64)
        no_pair = _PairEvidence(0.0, "no_compatible_rider_vehicle_pair")
        best = {item.index: no_pair for item in observations}
        for row, rider in enumerate(riders):
            for col, vehicle in enumerate(vehicles):
                evidence = self._score_pair(rider, vehicle, depth_span, _track_pair(rider, vehicle) in recent)
                # Weak candidates cannot take a vehicle away from an eligible pair.
                if evidence.eligible:
                    weights[row, col] = evidence.score
                for member in (rider, vehicle):
                    previous = best[member.index]
                    if (evidence.score > previous.score or previous is no_pair
                            or (previous.score == 0 and evidence.reason == "relative_depth_mismatch")):
                        best[member.index] = evidence

        entities = {}
        matched: set[int] = set()
        row_ids, col_ids = linear_sum_assignment(weights, maximize=True)
        for row, col in zip(row_ids, col_ids):
            if weights[row, col] == 0:
                continue
            rider, vehicle = riders[row], vehicles[col]
            track_pair = _track_pair(rider, vehicle)
            status = _COMPOSITE_STATUSES[vehicle.canonical_class]
            predicted = ObservationStatus.PREDICTED in (rider.observation_status, vehicle.observation_status)
            observation_status = ObservationStatus.PREDICTED if predicted else ObservationStatus.OBSERVED
            p, b = rider.bbox, vehicle.bbox
            depth = vehicle.depth if _depth_value(vehicle.depth) is not None else rider.depth
            entities[min(rider.index, vehicle.index)] = AssociatedEntity(
                f"{status.value}:{rider.item_id}+{vehicle.item_id}", status, status.value,
                BoundingBoxXYXY(min(p.x1, b.x1), min(p.y1, b.y1), max(p.x2, b.x2), max(p.y2, b.y2)),
                min(rider.confidence, vehicle.confidence), float(weights[row, col]), rider.track_id, vehicle.track_id,
                rider.index, vehicle.index, [rider.canonical_class, vehicle.canonical_class],
                [track_id for track_id in (rider.track_id, vehicle.track_id) if track_id is not None],
                "geometry_and_recent_cooccurrence" if track_pair in recent else "compatible_rider_geometry",
                observation_status.value, depth,
            )
            matched.update((rider.index, vehicle.index))
            if track_pair is not None and not predicted:
                recent[track_pair] = int(frame_id)

        for item in observations:
            if item.index in matched:
                continue
            evidence = best[item.index]
            ambiguous = evidence.score >= self.config.ambiguous_floor
            status = (RiderAssociationStatus.AMBIGUOUS_ASSOCIATION if ambiguous
                      else _SINGLE_STATUSES[item.canonical_class])
            is_person = item.canonical_class == "person"
            entities[item.index] = AssociatedEntity(
                item.item_id, status, item.canonical_class, item.bbox, item.confidence,
                evidence.score, item.track_id if is_person else None, None if is_person else item.track_id,
                item.index if is_person else None, None if is_person else item.index,
                [item.canonical_class], [] if item.track_id is None else [item.track_id],
                "one_to_one_assignment_conflict" if evidence.eligible else evidence.reason,
                item.observation_status, item.depth,
            )

        self._stream_id, self._frame_id, self._recent_matches = stream_id, int(frame_id), recent
        return [entities[item.index] for item in observations if item.index in entities]
