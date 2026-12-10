"""Geometry, serialization, and buffer ownership for Phase 02 contracts."""

import json
from dataclasses import replace

import numpy as np
import pytest

from src.contracts import (
    COLOR_CONVENTION,
    COORDINATE_CONVENTION,
    DEPTH_SEMANTICS_RELATIVE_INVERSE,
    SCHEMA_VERSION,
    TIME_UNITS,
    BoundingBoxXYXY,
    ComponentFreshness,
    DegradedModeStatus,
    DepthResult,
    Detection,
    DetectionResult,
    FramePacket,
    ObjectRelativeDepth,
    ObservationStatus,
    PerceptionFrame,
    SegmentationResult,
    TrackingResult,
    TrackLifecycleState,
    TrackState,
    TrafficLightAssessment,
    TrafficLightState,
    ValidityStatus,
)


def test_contract_conventions() -> None:
    assert SCHEMA_VERSION == "2.0.0"
    assert COORDINATE_CONVENTION == "pixel_xyxy_top_left_origin"
    assert COLOR_CONVENTION == "RGB_uint8"
    assert TIME_UNITS == "seconds"
    assert DEPTH_SEMANTICS_RELATIVE_INVERSE == "relative_inverse_depth_higher_is_closer_non_metric"


@pytest.mark.parametrize(
    ("enum", "values"),
    [
        (ValidityStatus, ("valid", "stale", "missing", "invalid", "disabled", "error")),
        (TrackLifecycleState, ("tentative", "confirmed", "lost", "expired")),
        (ObservationStatus, ("observed", "predicted")),
        (TrafficLightState, ("red", "yellow", "green", "off", "unknown")),
        (DegradedModeStatus, ("nominal", "partial", "degraded", "failed")),
    ],
)
def test_enum_values_are_stable_json_strings(enum, values) -> None:
    assert tuple(member.value for member in enum) == values
    assert tuple(member.name for member in enum) == tuple(value.upper() for value in values)
    assert json.loads(json.dumps(list(enum))) == list(values)


def test_box_geometry_clipping_and_iou() -> None:
    box = BoundingBoxXYXY(-2, -4, 12, 10)
    assert box.as_tuple() == (-2, -4, 12, 10)
    assert (box.width, box.height, box.area, box.center) == (14, 14, 196, (5, 3))
    clipped = box.clip(height=8, width=10)
    assert clipped == BoundingBoxXYXY(0, 0, 10, 8)
    assert clipped.to_dict() == {"x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 8.0}
    assert BoundingBoxXYXY(10, 1, 12, 3).clip(8, 10) is None
    assert BoundingBoxXYXY(-3, -3, -1, -1).clip(8, 10) is None
    assert box.clip(0, 10) is None
    with pytest.raises(ValueError, match="non-negative integers"):
        box.clip(-1, 10)

    first, second = BoundingBoxXYXY(0, 0, 10, 10), BoundingBoxXYXY(5, 5, 15, 15)
    assert first.iou(first) == 1.0
    assert first.iou(second) == second.iou(first) == pytest.approx(1 / 7)
    assert first.iou(BoundingBoxXYXY(10, 0, 20, 10)) == 0.0


@pytest.mark.parametrize(
    "coordinates",
    [(0, 0, 0, 1), (1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 1, 1),
     (float("nan"), 0, 1, 1), (0, 0, float("inf"), 1), (0, "0", 1, 1)],
)
def test_box_rejects_invalid_coordinates(coordinates) -> None:
    with pytest.raises(ValueError, match="Bounding box"):
        BoundingBoxXYXY(*coordinates)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("frame_id", -1), ("frame_id", True), ("frame_id", 1.5),
        ("source_timestamp", -0.1), ("source_timestamp", float("nan")), ("source_timestamp", float("inf")),
        ("source_timestamp", "0.0"), ("source_timestamp", True),
        ("original_image_shape", (2, 4)), ("original_image_shape", (0, 4, 3)),
        ("original_image_shape", (2, -1, 3)), ("original_image_shape", (2, 4, 1)),
        ("original_image_shape", (2.0, 4, 3)),
    ],
)
def test_frame_packet_validates_source_identity_and_shape(field, value) -> None:
    arguments = {"stream_id": "cam", "frame_id": 0, "source_timestamp": 0.0, "original_image_shape": (2, 4, 3)}
    arguments[field] = value
    with pytest.raises(ValueError, match=field):
        FramePacket(**arguments)


def test_frame_packet_rejects_inconsistent_image_buffer() -> None:
    with pytest.raises(ValueError, match="shape must match"):
        FramePacket("camera", 0, 0.0, (2, 4, 3), image_rgb=np.zeros((2, 3, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="RGB uint8"):
        FramePacket("camera", 0, 0.0, (2, 4, 3), image_rgb=np.zeros((2, 4, 3), dtype=np.float32))


def test_nested_perception_frame_serializes_every_contract() -> None:
    image = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
    mask = np.ones((4, 6), dtype=np.int32)
    confidence = np.full((4, 6), 0.75, dtype=np.float32)
    depth_map = np.linspace(0.0, 1.0, num=24, dtype=np.float32).reshape(4, 6)
    originals = [image, mask, confidence, depth_map]
    before = [array.copy() for array in originals]

    frame = FramePacket("camera", np.int64(4), 0.5, image.shape, {"decoded": np.bool_(True)}, image)
    segmentation = SegmentationResult(4, 0.5, mask, {"mean": np.float32(0.75)}, "segmenter", ValidityStatus.VALID,
                                      confidence_map=confidence)
    rgb_light = TrafficLightAssessment(TrafficLightState.RED, 0.8, "dominant_lit_bulb", (4, 2))
    box = BoundingBoxXYXY(0, 0, 2, 4)
    detection = Detection(4, 0.5, box, "traffic_light", 10, "traffic light", 0.8, "detector", rgb_light)
    detections = DetectionResult(4, 0.5, [detection], "detector", ValidityStatus.VALID)
    object_depth = ObjectRelativeDepth(0.75, 0.8, 0.02, 3, 0.4, ValidityStatus.STALE)
    seen = TrackState(
        track_id=10, stream_id="camera", canonical_class="traffic_light", bbox=box,
        detection_confidence=0.8, first_seen_timestamp=0.25, last_seen_timestamp=0.5,
        first_seen_frame_id=1, last_seen_frame_id=4, age_frames=4, hits=3, time_since_update=0,
        lifecycle_state=TrackLifecycleState.CONFIRMED, observation_status=ObservationStatus.OBSERVED,
        image_plane_velocity_px_per_s=(0.1, -0.3), history_centers=[(1.0, 2.0)],
        relative_depth=object_depth, traffic_light=rgb_light,
    )
    predicted = replace(seen, track_id=11, lifecycle_state=TrackLifecycleState.LOST,
                        observation_status=ObservationStatus.PREDICTED, time_since_update=1)
    tracking = TrackingResult(4, 0.5, "camera", [seen, predicted], "tracker", ValidityStatus.VALID)
    depth = DepthResult(3, 0.4, depth_map, "relative_inverse", {"scale": 1.0}, "depth", ValidityStatus.STALE)
    freshness = ComponentFreshness("depth", 3, 0.4, 1, 0.1, True, ValidityStatus.STALE)
    perception = PerceptionFrame(
        frame, segmentation, detections, tracking, depth, object_depths={"10": object_depth},
        timing_ms={"detection": 3.5}, freshness={"depth": freshness}, model_versions={"detector": "local-v1"},
        warnings=["depth delayed"], degraded_mode_status=DegradedModeStatus.PARTIAL,
    )

    encoded = json.loads(json.dumps(perception.to_dict(), allow_nan=False))
    assert encoded["schema_version"] == "2.0.0"
    assert encoded["degraded_mode_status"] == "partial"
    assert encoded["frame_packet"]["image_rgb"] == {"shape": [4, 6, 3], "dtype": "uint8"}
    assert encoded["frame_packet"]["source_metadata"] == {"decoded": True}
    assert encoded["frame_packet"]["frame_id"] == 4
    assert encoded["segmentation"]["class_mask"] == {"shape": [4, 6], "dtype": "int32"}
    assert encoded["segmentation"]["confidence_map"] == {"shape": [4, 6], "dtype": "float32"}
    assert encoded["segmentation"]["confidence_summary"] == {"mean": 0.75}
    assert encoded["detection"]["detections"] == [detection.to_dict()]
    assert detection.to_dict()["traffic_light"] == rgb_light.to_dict() == {
        "state": "red", "confidence": 0.8, "reason": "dominant_lit_bulb", "crop_hw": [4, 2],
    }
    assert (tracking.observed_track_count, tracking.predicted_track_count) == (1, 1)
    assert encoded["tracking"]["active_tracks"][0]["history_centers"] == [[1.0, 2.0]]
    assert encoded["tracking"]["active_tracks"][1]["observation_status"] == "predicted"
    assert encoded["tracking"]["active_tracks"][1]["lifecycle_state"] == "lost"
    assert encoded["depth"]["relative_depth_map"] == {"shape": [4, 6], "dtype": "float32"}
    assert encoded["object_depths"]["10"] == object_depth.to_dict()
    assert object_depth.to_dict()["semantics"] == DEPTH_SEMANTICS_RELATIVE_INVERSE
    assert object_depth.to_dict()["sampling_method"] == "bbox_trimmed"
    assert encoded["freshness"]["depth"] == freshness.to_dict()
    assert encoded["warnings"] == ["depth delayed"]

    contract_arrays = [frame.image_rgb, segmentation.class_mask, segmentation.confidence_map, depth.relative_depth_map]
    for original, saved, stored in zip(originals, before, contract_arrays, strict=True):
        assert original.flags.writeable
        assert not stored.flags.writeable
        assert np.shares_memory(original, stored)
        with pytest.raises(ValueError, match="read-only"):
            stored.flat[0] = 0
        np.testing.assert_array_equal(original, saved)


def test_missing_disabled_and_error_results_remain_distinct() -> None:
    frame = FramePacket("camera", 0, 0.0, (2, 4, 3))
    perception = PerceptionFrame(frame)
    blank = perception.to_dict()
    assert all(blank[component] is None for component in ("segmentation", "detection", "tracking", "depth"))
    assert blank["degraded_mode_status"] == "nominal"
    assert SegmentationResult(0, 0.0, None, {}, "segmenter", ValidityStatus.DISABLED).to_dict()["class_mask"] is None
    assert DetectionResult(0, 0.0, [], "detector", ValidityStatus.VALID).to_dict()["validity_status"] == "valid"
    tracking = TrackingResult(0, 0.0, "camera", [], "tracker", ValidityStatus.MISSING)
    assert tracking.observed_track_count == tracking.predicted_track_count == 0
    failed = DepthResult(0, 0.0, None, "relative_inverse", {}, "depth", ValidityStatus.ERROR, error_message="backend")
    assert failed.to_dict()["error_message"] == "backend"
    freshness = ComponentFreshness("depth", None, None, None, None, False, ValidityStatus.MISSING)
    assert freshness.to_dict()["frame_lag"] is None

    perception.warnings.append("warning")
    frame.source_metadata["non_finite"] = [np.float64("nan"), float("inf")]
    assert json.loads(json.dumps(frame.to_dict(), allow_nan=False))["source_metadata"] == {"non_finite": [None, None]}
    assert PerceptionFrame(frame).warnings == []
    assert FramePacket("other", 0, 0.0, (3, 4, 3)).source_metadata == {}
