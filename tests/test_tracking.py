from math import isfinite, sqrt
from sys import float_info

import pytest

from src.contracts import (
    BoundingBoxXYXY,
    Detection,
    ObservationStatus,
    TrackLifecycleState,
    TrafficLightAssessment,
    TrafficLightState,
    ValidityStatus,
)
from src.tracking import (
    HOTA_ALPHA_THRESHOLDS,
    BaseMultiObjectTracker,
    ByteTrackTracker,
    KalmanBoxFilter,
    KalmanIoUTracker,
    build_tracker,
    compute_tracking_metrics,
)


def _box(x=10.0, y=10.0, width=20.0, height=16.0):
    return BoundingBoxXYXY(x, y, x + width, y + height)


def _detection(frame_id, *, x=10.0, y=10.0, width=20.0, score=0.9, name="car", light=None):
    return Detection(frame_id, frame_id / 10, _box(x, y, width), name, 0, name, score, "test", light)


def _row(identity, *, x=0, y=0, width=10, name="car"):
    return {"track_id": identity, "canonical_class": name, "bbox": (x, y, x + width, y + 10)}


@pytest.mark.parametrize("times", [(0.1, 0.2, 0.3, 0.4), (0.03, 0.16, 0.19, 0.48)])
def test_kalman_velocity_and_variable_time_prediction(times):
    model = KalmanBoxFilter(_box())
    previous = 0.0
    for time in times:
        model.predict(time - previous)
        model.update(_box(10 + 40 * time, 10 - 12 * time))
        previous = time

    vx, vy = model.velocity_px_per_s
    assert (vx, vy) == pytest.approx((40, -12), abs=0.5)
    cx, cy = model.bbox.center
    for dt in (1 / 30, 0.25, 0.7):
        predicted = model.predict(dt)
        cx, cy = cx + vx * dt, cy + vy * dt
        assert predicted.center == pytest.approx((cx, cy))
        assert (predicted.width, predicted.height) == pytest.approx((20, 16))


def test_kalman_zero_time_shrinking_boxes_and_extreme_steps():
    model = KalmanBoxFilter(_box(), min_box_size=2.5)
    model.predict(0.2)
    posterior = model.update(_box(18, 12, width=7, height=5))
    assert model.predict(0) == posterior
    velocity = model.velocity_px_per_s

    predicted = model.predict(1.0)
    assert model.velocity_px_per_s == velocity
    assert (predicted.width, predicted.height) == pytest.approx((2.5, 2.5))
    for _ in range(4):
        predicted = model.predict(float_info.max)
        assert all(isfinite(value) for value in predicted.as_tuple())
        assert predicted.width >= 2.5 and predicted.height >= 2.5
        assert isfinite(predicted.area) and predicted.area > 0
    corrected = model.update(_box())
    assert all(isfinite(value) for value in (*corrected.as_tuple(), *model.velocity_px_per_s))


@pytest.mark.parametrize("dt", [-0.01, float("nan"), float("inf"), float("-inf")])
def test_kalman_rejects_invalid_time_without_changing_state(dt):
    model = KalmanBoxFilter(_box())
    before = model.bbox
    with pytest.raises(ValueError, match="dt must be finite"):
        model.predict(dt)
    assert model.bbox == before


@pytest.mark.parametrize("tracker_type", [ByteTrackTracker, KalmanIoUTracker])
def test_lifecycle_reassociation_and_expiry(tracker_type):
    tracker = tracker_type(min_hits=2, max_lost_frames=2, max_lost_seconds=None, include_tentative=True)
    tentative, = tracker.update([_detection(0)], 0, 0.0, "clip").active_tracks
    assert tentative.lifecycle_state is TrackLifecycleState.TENTATIVE
    assert tentative.observation_status is ObservationStatus.OBSERVED

    confirmed, = tracker.update([_detection(1)], 1, 0.1, "clip").active_tracks
    assert confirmed.track_id == tentative.track_id
    assert confirmed.lifecycle_state is TrackLifecycleState.CONFIRMED
    assert confirmed.hits == 2

    missing = tracker.update([], 2, 0.2, "clip")
    lost, = missing.active_tracks
    assert (missing.observed_track_count, missing.predicted_track_count) == (0, 1)
    assert lost.lifecycle_state is TrackLifecycleState.LOST
    assert lost.observation_status is ObservationStatus.PREDICTED
    assert (lost.last_seen_frame_id, lost.last_seen_timestamp, lost.time_since_update) == (1, 0.1, 1)
    coasted, = tracker.predict_only(3, 0.3, "clip").active_tracks
    assert coasted.lifecycle_state is TrackLifecycleState.LOST
    assert coasted.time_since_update == 2

    resumed, = tracker.update([_detection(4)], 4, 0.4, "clip").active_tracks
    assert resumed.track_id == confirmed.track_id
    assert resumed.lifecycle_state is TrackLifecycleState.CONFIRMED
    assert resumed.observation_status is ObservationStatus.OBSERVED
    assert (resumed.first_seen_frame_id, resumed.last_seen_frame_id, resumed.age_frames, resumed.hits) == (0, 4, 5, 3)

    assert tracker.update([], 5, 0.5, "clip").predicted_track_count == 1
    assert tracker.update([], 6, 0.6, "clip").predicted_track_count == 1
    assert tracker.update([], 7, 0.7, "clip").active_tracks == []
    new, = tracker.update([_detection(8)], 8, 0.8, "clip").active_tracks
    assert new.track_id != resumed.track_id
    assert new.lifecycle_state is TrackLifecycleState.TENTATIVE


@pytest.mark.parametrize(
    ("limits", "frame_id", "timestamp"),
    [({"max_lost_frames": 2, "max_lost_seconds": None}, 4, 0.1),
     ({"max_lost_frames": 40, "max_lost_seconds": 0.25}, 1, 0.251)],
)
def test_frame_jumps_and_elapsed_time_prevent_revival_beyond_budget(limits, frame_id, timestamp):
    tracker = ByteTrackTracker(min_hits=1, **limits)
    first, = tracker.update([_detection(0)], 0, 0.0, "clip").active_tracks
    current, = tracker.update([_detection(frame_id)], frame_id, timestamp, "clip").active_tracks
    assert current.track_id != first.track_id
    assert current.hits == 1


def test_lost_time_budget_includes_the_deadline():
    tracker = ByteTrackTracker(min_hits=1, max_lost_seconds=0.3)
    tracker.update([_detection(1)], 1, 0.1, "clip")
    assert tracker.predict_only(4, 0.4, "clip").predicted_track_count == 1
    assert tracker.predict_only(5, 0.401, "clip").active_tracks == []


def test_predict_only_uses_exact_time_and_preserves_observation_provenance():
    tracker = ByteTrackTracker(min_hits=1, max_lost_frames=10, max_lost_seconds=None)
    tracker.update([_detection(0)], 0, 0, "clip")
    observed, = tracker.update([_detection(1, x=16)], 1, 0.1, "clip").active_tracks
    previous, = tracker.predict_only(2, 0.15, "clip").active_tracks
    coast = tracker.predict_only(7, 0.45, "clip")
    predicted, = coast.active_tracks

    vx, vy = observed.image_plane_velocity_px_per_s
    assert vx > 40 and vy == pytest.approx(0)
    assert predicted.bbox.center == pytest.approx((previous.bbox.center[0] + 0.30 * vx, previous.bbox.center[1]))
    assert (coast.source_frame_id, coast.source_timestamp, coast.validity_status) == (7, 0.45, ValidityStatus.VALID)
    assert (coast.observed_track_count, coast.predicted_track_count) == (0, 1)
    assert predicted.lifecycle_state is TrackLifecycleState.CONFIRMED
    assert predicted.observation_status is ObservationStatus.PREDICTED
    assert (predicted.last_seen_timestamp, predicted.time_since_update, predicted.hits) == (0.1, 6, 2)

    resumed_detection = _detection(8, x=predicted.bbox.x1, score=0.2)
    resumed, = tracker.update([resumed_detection], 8, 0.46, "clip").active_tracks
    assert resumed.track_id == observed.track_id
    assert resumed.observation_status is ObservationStatus.OBSERVED
    assert resumed.bbox == resumed_detection.bbox


def test_bytetrack_recovers_low_score_detections_that_fallback_misses():
    byte = ByteTrackTracker(min_hits=1, max_lost_frames=1)
    fallback = KalmanIoUTracker(min_hits=1, max_lost_frames=1)
    for tracker in (byte, fallback):
        initial, = tracker.update([_detection(0)], 0, 0.0, "clip").active_tracks
        assert initial.track_id == 1

    low = [_detection(1, score=0.10), _detection(1, x=80, score=0.30)]
    recovered, = byte.update(low, 1, 0.1, "clip").active_tracks
    missing, = fallback.update(low, 1, 0.1, "clip").active_tracks
    assert recovered.track_id == missing.track_id == 1
    assert (recovered.lifecycle_state, recovered.observation_status) == (
        TrackLifecycleState.CONFIRMED, ObservationStatus.OBSERVED,
    )
    assert (missing.lifecycle_state, missing.observation_status) == (TrackLifecycleState.LOST, ObservationStatus.PREDICTED)

    continued, = byte.update([_detection(2, score=0.2)], 2, 0.2, "clip").active_tracks
    assert continued.track_id == 1 and continued.hits == 3
    assert fallback.update([_detection(2, score=0.2)], 2, 0.2, "clip").active_tracks == []
    assert fallback.update([_detection(3)], 3, 0.3, "clip").active_tracks[0].track_id == 2


def test_bytetrack_applies_init_threshold_and_low_stage_only_to_confirmed_tracks():
    tracker = ByteTrackTracker(min_hits=2, high_thresh=0.5, init_thresh=0.65, include_tentative=True)
    assert tracker.update([_detection(0, score=0.64), _detection(0, x=60, score=0.2)], 0, 0, "clip").active_tracks == []
    first, = tracker.update([_detection(1, score=0.65)], 1, 0.1, "clip").active_tracks
    assert first.lifecycle_state is TrackLifecycleState.TENTATIVE
    assert tracker.update([_detection(2, score=0.49)], 2, 0.2, "clip").active_tracks == []
    new, = tracker.update([_detection(3)], 3, 0.3, "clip").active_tracks
    assert new.track_id != first.track_id
    confirmed, = tracker.update([_detection(4, score=0.5)], 4, 0.4, "clip").active_tracks
    assert confirmed.track_id == new.track_id and confirmed.lifecycle_state is TrackLifecycleState.CONFIRMED
    tracker.update([_detection(5, score=0.09)], 5, 0.5, "clip")
    lost, = tracker.update([_detection(6, score=0.49)], 6, 0.6, "clip").active_tracks
    assert lost.lifecycle_state is TrackLifecycleState.LOST
    assert lost.observation_status is ObservationStatus.PREDICTED
    assert lost.last_seen_frame_id == 4


def test_bytetrack_matches_established_tracks_before_tentative_and_low_scores():
    tracker = ByteTrackTracker(include_tentative=True)
    tracker.update([_detection(0)], 0, 0.0, "clip")
    established, = tracker.update([_detection(1)], 1, 0.1, "clip").active_tracks
    tracks = tracker.update([_detection(2, x=17), _detection(2)], 2, 0.2, "clip").active_tracks
    assert len(tracks) == 2 and tracks[1].lifecycle_state is TrackLifecycleState.TENTATIVE
    high = _detection(3, x=17)
    observed, = tracker.update([_detection(3, score=0.25), high], 3, 0.3, "clip").active_tracks
    assert observed.track_id == established.track_id and observed.bbox == high.bbox


@pytest.mark.parametrize("tracker_type", [ByteTrackTracker, KalmanIoUTracker])
def test_association_gates_invalid_edges_before_assignment(tracker_type):
    tracker = tracker_type(min_hits=1, iou_threshold=0.4)
    tracker.update([_detection(0, x=10, width=10), _detection(0, x=15, width=10)], 0, 0.0, "clip")
    result = tracker.update([_detection(1, x=11, width=10), _detection(1, x=6, width=10)], 1, 0.1, "clip")
    assert result.observed_track_count == 2
    assert [(track.track_id, track.bbox.x1) for track in result.active_tracks] == [(1, 6), (2, 11)]


@pytest.mark.parametrize("tracker_type", [ByteTrackTracker, KalmanIoUTracker])
@pytest.mark.parametrize("class_aware", [False, True])
def test_class_aware_association_blocks_adjacent_wrong_class(tracker_type, class_aware):
    tracker = tracker_type(min_hits=1, class_aware=class_aware)
    original, = tracker.update([_detection(0)], 0, 0.0, "clip").active_tracks
    result = tracker.update([_detection(1, x=11, name="pedestrian")], 1, 0.1, "clip")
    observed, = [track for track in result.active_tracks if track.observation_status is ObservationStatus.OBSERVED]
    assert observed.canonical_class == "pedestrian"
    assert (observed.track_id != original.track_id) is class_aware
    assert result.predicted_track_count == int(class_aware)


@pytest.mark.parametrize("tracker_type", [ByteTrackTracker, KalmanIoUTracker])
def test_stream_changes_and_reset_isolate_tracks_clocks_and_ids(tracker_type):
    tracker = tracker_type(min_hits=1)
    result = tracker.update([_detection(42), _detection(42, x=60)], 42, 4.2, "first")
    assert [track.track_id for track in result.active_tracks] == [1, 2]
    assert tracker.predict_only(0, 0.0, "second").active_tracks == []
    second, = tracker.update([_detection(1, x=60)], 1, 0.1, "second").active_tracks
    assert (second.stream_id, second.track_id, second.first_seen_frame_id, second.hits) == ("second", 1, 1, 1)
    third, = tracker.update([_detection(0)], 0, 0.0, "third").active_tracks
    assert (third.stream_id, third.track_id, third.first_seen_timestamp, third.hits) == ("third", 1, 0.0, 1)

    tracker.reset("third")
    restarted, = tracker.update([_detection(0)], 0, 0.0, "third").active_tracks
    assert restarted.track_id == 1 and restarted.hits == 1
    tracker.reset()
    assert tracker.predict_only(0, 0.0, "third").active_tracks == []


@pytest.mark.parametrize("timestamp", [0.9, -0.1, float("nan"), float("inf")])
def test_invalid_tracker_timestamp_does_not_advance_stream(timestamp):
    tracker = ByteTrackTracker(min_hits=1)
    tracker.update([_detection(1)], 1, 1.0, "clip")
    with pytest.raises(ValueError, match="timestamp"):
        tracker.predict_only(2, timestamp, "clip")
    predicted, = tracker.predict_only(2, 1.0, "clip").active_tracks
    assert predicted.last_seen_frame_id == 1
    assert predicted.observation_status is ObservationStatus.PREDICTED


def test_tracker_rejects_stale_rows_and_duplicate_frames_before_reset_or_mutation():
    tracker = ByteTrackTracker(min_hits=1)
    tracker.update([_detection(1)], 1, 0.1, "clip")
    with pytest.raises(ValueError, match="strictly increasing"):
        tracker.update([_detection(1)], 1, 0.1, "clip")
    with pytest.raises(ValueError, match="current frame_id"):
        tracker.update([_detection(1)], 0, 0.0, "other")
    with pytest.raises(ValueError, match="confidence"):
        tracker.update([_detection(2, score=float("nan"))], 2, 0.2, "clip")
    with pytest.raises(ValueError, match="image_hw"):
        tracker.predict_only(2, 0.2, "clip", image_hw=(0, 100))
    track, = tracker.update([_detection(2)], 2, 0.2, "clip").active_tracks
    assert (track.track_id, track.hits, track.first_seen_frame_id) == (1, 2, 1)


def test_output_filters_keep_tentative_and_predicted_tracks_internal():
    tracker = ByteTrackTracker(include_predicted=False)
    assert tracker.update([_detection(0)], 0, 0.0, "clip").active_tracks == []
    assert tracker.predict_only(1, 0.1, "clip").active_tracks == []
    confirmed, = tracker.update([_detection(2)], 2, 0.2, "clip").active_tracks
    assert confirmed.first_seen_frame_id == 0 and confirmed.hits == 2
    assert tracker.update([], 3, 0.3, "clip").active_tracks == []
    current, = tracker.update([_detection(4)], 4, 0.4, "clip").active_tracks
    assert current.track_id == confirmed.track_id and current.hits == 3


def test_track_history_is_bounded_and_predicted_light_state_is_cleared():
    tracker = ByteTrackTracker(min_hits=1, max_history=2)
    red = TrafficLightAssessment(TrafficLightState.RED, 0.9, "red crop", (16, 20))
    green = TrafficLightAssessment(TrafficLightState.GREEN, 0.85, "green crop", (16, 20))
    first, = tracker.update([_detection(0, name="traffic_light", light=red)], 0, 0, "clip").active_tracks
    assert first.traffic_light == red
    predicted, = tracker.predict_only(1, 0.1, "clip").active_tracks
    assert predicted.traffic_light is None
    assert predicted.detection_confidence == first.detection_confidence

    observed, = tracker.update([_detection(2, x=11, name="traffic_light", light=green)], 2, 0.2, "clip").active_tracks
    assert observed.traffic_light == green
    assert observed.history_centers == [predicted.bbox.center, observed.bbox.center]
    assert first.history_centers == [first.bbox.center]


def test_predicted_box_clipping_remembers_bounds_only_within_the_stream():
    tracker = ByteTrackTracker(min_hits=1, max_lost_seconds=None)
    tracker.update([_detection(0, x=65), _detection(0, x=105)], 0, 0.0, "clip", image_hw=(50, 100))
    first, = tracker.update([_detection(1, x=73)], 1, 0.1, "clip").active_tracks
    clipped, = tracker.predict_only(2, 0.3, "clip").active_tracks
    assert clipped.track_id == first.track_id
    assert 0 <= clipped.bbox.x1 < clipped.bbox.x2 == 100
    assert 0 <= clipped.bbox.y1 < clipped.bbox.y2 <= 50
    assert tracker.predict_only(3, 0.6, "clip").active_tracks == []
    other, = tracker.update([_detection(0, x=105)], 0, 0.0, "other").active_tracks
    assert other.bbox.x1 == 105


def test_bytetrack_crowded_crossing_with_entering_leaving_and_dropped_detections():
    tracker = ByteTrackTracker(min_hits=1, max_lost_frames=2, max_lost_seconds=None)
    ids = {}
    for frame_id in range(11):
        targets = {
            "a": _detection(frame_id, x=10 + 5 * frame_id, y=20, width=26, score=0.2 if frame_id == 8 else 0.9),
            "b": _detection(frame_id, x=66 - 5.5 * frame_id, y=24, width=26, score=0.2 if frame_id == 4 else 0.9),
        }
        if frame_id == 6:
            del targets["a"]
        if 2 <= frame_id <= 6:
            targets["c"] = _detection(frame_id, x=128 + 2 * frame_id, y=60)
        detections = list(targets.values())
        if frame_id % 2:
            detections.reverse()

        result = tracker.update(detections, frame_id, frame_id / 10, "crossing", image_hw=(100, 180))
        observed_by_box = {
            track.bbox: track for track in result.active_tracks if track.observation_status is ObservationStatus.OBSERVED
        }
        assert len(observed_by_box) == len(targets)
        for name, detection in targets.items():
            observed = observed_by_box[detection.bbox]
            assert ids.setdefault(name, observed.track_id) == observed.track_id
        assert len({track.track_id for track in result.active_tracks}) == len(result.active_tracks)
        if frame_id == 6:
            missing, = [track for track in result.active_tracks if track.track_id == ids["a"]]
            assert missing.observation_status is ObservationStatus.PREDICTED
        if frame_id >= 9:
            assert ids["c"] not in {track.track_id for track in result.active_tracks}
    assert len(set(ids.values())) == 3


@pytest.mark.parametrize(("name", "tracker_type"), [
    ("bytetrack", ByteTrackTracker), ("kalman_iou", KalmanIoUTracker), ("sort", KalmanIoUTracker),
])
def test_tracker_factory(name, tracker_type):
    tracker = build_tracker(name, min_hits=1)
    assert isinstance(tracker, BaseMultiObjectTracker) and type(tracker) is tracker_type
    assert tracker.update([], 0, 0.0, "clip").tracker_id == tracker_type.tracker_id


def test_invalid_tracker_configuration():
    with pytest.raises(ValueError, match="Unknown tracker"):
        build_tracker("unsupported")
    with pytest.raises(ValueError, match="low_thresh"):
        ByteTrackTracker(low_thresh=0.6)
    with pytest.raises(ValueError, match="min_hits"):
        KalmanIoUTracker(min_hits=0)


def test_clear_identity_and_hota_hand_calculated():
    truths = {frame: [_row("a"), _row("b", x=40)] for frame in range(4)}
    predictions = {
        3: [_row(3), _row(2, x=40)],
        0: [_row(1), _row(2, x=40), _row(99, x=80)],
        2: [_row(3), _row(2, x=40)],
        1: [_row(2, x=40)],
    }
    scores = compute_tracking_metrics(predictions, truths)

    assert (scores["tp"], scores["fp"], scores["fn"]) == (7, 1, 1)
    assert scores["mota"] == pytest.approx(5 / 8)
    assert scores["motp"] == 1
    assert [scores[key] for key in ("precision", "recall", "f1")] == pytest.approx([7 / 8] * 3)
    assert (scores["id_switches"], scores["fragmentations"], scores["false_tracks"]) == (1, 1, 1)
    assert (scores["idtp"], scores["idfp"], scores["idfn"]) == (6, 2, 2)
    assert [scores[key] for key in ("idf1", "idp", "idr")] == pytest.approx([3 / 4] * 3)
    assert scores["deta"] == pytest.approx(7 / 9)
    assert scores["assa"] == pytest.approx((1 / 4 + 2 * (2 / 4) + 4) / 7)
    assert scores["hota"] == pytest.approx(sqrt(7 / 12))
    assert tuple(scores["hota_by_alpha"]) == HOTA_ALPHA_THRESHOLDS
    assert (scores["mostly_tracked"], scores["partially_tracked"], scores["mostly_lost"]) == (1, 1, 0)
    assert (scores["occlusion_gap_tracks"], scores["occlusion_recovery_rate"]) == (1, 0)


def test_id_assignment_optimizes_all_eligible_frames_globally():
    truths = {frame: [_row("a" if frame < 3 else "b")] for frame in range(5)}
    predictions = {frame: [_row("x")] for frame in range(5)}
    for frame in (0, 1):
        predictions[frame].append(_row("y", x=1))
    scores = compute_tracking_metrics(predictions, truths, hota_alpha_thresholds=(0.5,))
    # Eligible overlap counts are [[3, 2], [2, 0]]. The optimum uses both 2s.
    assert scores["idtp"] == 4
    assert (scores["idfp"], scores["idfn"]) == (3, 1)
    assert scores["idf1"] == pytest.approx(8 / 12)
    assert scores["idp"] == pytest.approx(4 / 7)
    assert scores["idr"] == pytest.approx(4 / 5)
    assert scores["false_tracks"] == 1


def test_clear_preserves_continuity_and_hota_matches_separately_per_alpha():
    truths = {0: [_row("a"), _row("b", x=50)], 1: [_row("a", x=20), _row("b", x=24)],
              2: [_row("a"), _row("b", x=50)]}
    predictions = {0: [_row(1), _row(2, x=50)], 1: [_row(1, x=24), _row(2, x=20)],
                   2: [_row(1), _row(2, x=50)]}
    scores = compute_tracking_metrics(predictions, truths, iou_threshold=0.4, hota_alpha_thresholds=(0.4, 0.5))
    assert scores["id_switches"] == 0
    assert scores["motp"] == pytest.approx((4 + 2 * (6 / 14)) / 6)
    assert scores["hota_by_alpha"][0.4]["hota"] == 1
    assert scores["hota_by_alpha"][0.5]["hota"] == pytest.approx(sqrt(0.4))
    assert scores["deta"] == 1
    assert scores["hota"] == pytest.approx((1 + sqrt(0.4)) / 2)
    assert scores["assa"] == pytest.approx(0.7)


def test_hota_localization_threshold_affects_deta_and_assa():
    truths = {0: [_row("a")], 1: [_row("a")]}
    predictions = {0: [_row(1, width=6)], 1: [_row(1)]}
    scores = compute_tracking_metrics(predictions, truths, hota_alpha_thresholds=(0.5, 0.6, 0.65))
    assert scores["motp"] == pytest.approx(0.8)
    assert scores["hota_by_alpha"][0.6] == {"hota": 1, "deta": 1, "assa": 1}
    assert scores["hota_by_alpha"][0.65] == pytest.approx({"hota": 1 / 3, "deta": 1 / 3, "assa": 1 / 3})
    assert scores["hota"] == pytest.approx(7 / 9)


def test_identity_recovery_counts_reappearance_with_no_match_and_wrong_id():
    first = [_row("resumes"), _row("switches", x=20), _row("missed", x=40), _row("exits", x=60)]
    truths = {0: first, 2: first[:3]}
    predictions = {
        0: [_row(10), _row(20, x=20), _row(30, x=40), _row(40, x=60)],
        2: [_row(10), _row(21, x=20)],
    }
    scores = compute_tracking_metrics(predictions, truths, hota_alpha_thresholds=(0.5,))
    assert (scores["id_switches"], scores["fragmentations"]) == (1, 2)
    assert (scores["occlusion_gap_tracks"], scores["occlusion_recovered_tracks"]) == (3, 1)
    assert scores["occlusion_recovery_rate"] == pytest.approx(1 / 3)


def test_track_coverage_includes_exact_mostly_tracked_and_partial_boundaries():
    truths = {frame: [_row("mt"), _row("pt", x=20), _row("ml", x=40)] for frame in range(5)}
    truths[5] = [_row("ml", x=40)]
    predictions = {frame: [_row(1)] for frame in (0, 1, 2, 3)}
    predictions[0] += [_row(2, x=20), _row(3, x=40)]
    scores = compute_tracking_metrics(predictions, truths, hota_alpha_thresholds=(0.5,))
    assert (scores["mostly_tracked"], scores["partially_tracked"], scores["mostly_lost"]) == (1, 1, 1)


def test_ignore_regions_suppress_unmatched_predictions_without_hiding_valid_matches():
    truths = {0: [_row("a"), {"bbox": {"x1": -5, "y1": -5, "x2": 30, "y2": 15}, "ignore": True}]}
    predictions = {0: [_row(1), _row(2, x=25, name="pedestrian"), _row(3, x=100)]}
    scores = compute_tracking_metrics(predictions, truths, hota_alpha_thresholds=(0.5,))
    assert (scores["tp"], scores["fp"], scores["fn"], scores["false_tracks"]) == (1, 1, 0, 1)
    assert (scores["idtp"], scores["idfp"], scores["idfn"]) == (1, 1, 0)
    assert scores["hota"] == pytest.approx(sqrt(0.5))


def test_metrics_accepts_results_and_scores_only_compatible_classes_by_default():
    tracker = ByteTrackTracker(min_hits=1)
    predictions = {0: tracker.update([_detection(0, x=0, y=0, width=10, name="pedestrian")], 0, 0, "clip")}
    truths = {0: [_row("a")]}
    strict = compute_tracking_metrics(predictions, truths, hota_alpha_thresholds=(0.5,))
    agnostic = compute_tracking_metrics(predictions, truths, class_aware=False, hota_alpha_thresholds=(0.5,))
    assert (strict["tp"], strict["fp"], strict["fn"], strict["mota"], strict["idf1"], strict["hota"]) == (0, 1, 1, -1, 0, 0)
    assert (agnostic["tp"], agnostic["mota"], agnostic["idf1"], agnostic["hota"]) == (1, 1, 1, 1)


@pytest.mark.parametrize(("predictions", "truths", "fp", "fn"), [
    ({}, {}, 0, 0), ({0: []}, {0: []}, 0, 0),
    ({0: [_row(1)]}, {}, 1, 0), ({}, {0: [_row("a")]}, 0, 1),
    ({0: [_row(1)]}, {0: [{"bbox": (0, 0, 20, 20), "ignore": True}]}, 0, 0),
])
def test_metrics_empty_sequences_and_one_sided_frames(predictions, truths, fp, fn):
    scores = compute_tracking_metrics(predictions, truths)
    assert (scores["tp"], scores["fp"], scores["fn"]) == (0, fp, fn)
    assert (scores["false_tracks"], scores["mostly_lost"]) == (fp, fn)
    for key in ("mota", "motp", "idf1", "idp", "idr", "hota", "deta", "assa", "occlusion_recovery_rate"):
        assert scores[key] == 0


def test_metrics_rejects_duplicate_ids_and_invalid_alpha_values():
    with pytest.raises(ValueError, match="duplicate track_id"):
        compute_tracking_metrics({0: [_row(1), _row(1, x=20)]}, {})
    with pytest.raises(ValueError, match="hota_alpha_thresholds"):
        compute_tracking_metrics({}, {}, hota_alpha_thresholds=())
    with pytest.raises(ValueError, match="HOTA alpha"):
        compute_tracking_metrics({}, {}, hota_alpha_thresholds=(float("nan"),))
