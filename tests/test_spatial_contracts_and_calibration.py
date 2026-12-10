"""Offline Phase 03 calibration, spatial contracts, and scene fusion."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import pytest
import torch

from src.contracts import (
    DEPTH_SEMANTICS_RELATIVE_INVERSE,
    SCHEMA_VERSION,
    SPATIAL_SCHEMA_VERSION,
    VEHICLE_COORDINATE_FRAME,
    BEVSceneFrame,
    BEVScenePayload,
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
    SpatialMode,
    TrackLifecycleState,
    TrackingResult,
    TrackState,
    ValidityStatus,
    spatial_object_from_localized,
)
from src.fusion import (
    EgoMotionDelta,
    EgoMotionSource,
    LaneEvidenceStatus,
    SpatialFusionConfig,
    SpatialLocalizer,
    SpatialSceneFuser,
    warp_bev_points_2d,
)
from src.fusion import scene_fusion
from src.geometry import BEVGridSpec, RigidTransform, load_camera_registry, project_vehicle_to_image
from src.perception import calibration
from src.perception.calibration import CalibrationAccumulator, CalibrationArtifact, TemperatureScaler, validate_disjoint_split_ids


def _overconfident_logits(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    predicted = rng.integers(0, 5, size=size)
    targets = predicted.copy()
    indices = rng.choice(size, size * 3 // 10, replace=False)
    targets[indices] = (targets[indices] + 1) % 5
    logits = np.zeros((size, 5), dtype=np.float32)
    logits[np.arange(size), predicted] = 6.0
    return logits, targets


def test_temperature_fit_improves_held_out_nll_and_ece_with_argmax_preservation():
    logits, targets = _overconfident_logits(100, seed=42)
    test_logits, test_targets = _overconfident_logits(80, seed=47)
    scaler = TemperatureScaler()
    temperature = scaler.fit_from_logits(logits.T.reshape(5, 10, 10), targets.reshape(10, 10))
    assert 1.0 < temperature < 10.0
    assert scaler.fit_sample_count == 100 and scaler.fit_nll_after < scaler.fit_nll_before
    assert scaler.argmax_preservation_verified
    assert scaler.verify_argmax_preserved(logits, temperature)
    assert scaler.verify_argmax_preserved(torch.from_numpy(logits), temperature)
    scaled = scaler.calibrate_logits(torch.from_numpy(logits), temperature)
    assert isinstance(scaled, torch.Tensor)
    np.testing.assert_allclose(scaled.numpy(), logits / temperature)
    np.testing.assert_allclose(scaler.calibrate_probabilities(logits, temperature), scaled.softmax(-1).numpy(), rtol=1e-6)

    batch = [(test_logits[:30], test_targets[:30]), (test_logits[30:], test_targets[30:])]
    before = scaler.evaluate_streaming(iter(batch), temperature=1.0)["global"]
    after = scaler.evaluate_streaming(iter(batch), fit_ids=["fit-route"], eval_ids=["held-out-route"])["global"]
    assert after["nll"] < before["nll"] and after["ece"] < before["ece"]
    assert after["accuracy"] == before["accuracy"] == 0.7
    np.testing.assert_array_equal(logits.max(axis=1), 6)


def _artifact(temperature=1.7) -> CalibrationArtifact:
    return CalibrationArtifact(model_id="phase01", checkpoint_sha256="a" * 64, temperature=temperature,
                               fit_split="comma10k_val", fit_sample_count=32, fit_nll_before=1.3, fit_nll_after=1.0,
                               argmax_preservation_verified=True, notes="Frozen model with a route-disjoint fit.")


def test_calibration_artifact_json_round_trip_and_rejects_invalid_file():
    artifact = _artifact()
    with TemporaryDirectory(prefix="aura-calibration-test-") as folder:
        path = Path(folder) / "phase01-temperature.json"
        artifact.save_json(path)
        saved = path.read_text(encoding="utf-8")
        assert CalibrationArtifact.load_json(path) == artifact
        assert json.loads(saved) == artifact.to_dict()
        assert artifact.schema_version == "3.0.0" and artifact.method == "temperature_scaling"
        artifact.save_json(path)
        assert path.read_text(encoding="utf-8") == saved
        path.write_text(json.dumps({**artifact.to_dict(), "temperature": float("nan")}), encoding="utf-8")
        with pytest.raises(ValueError, match="temperature"):
            CalibrationArtifact.load_json(path)


@pytest.mark.parametrize("temperature", [0.0, -1.0, np.nan, np.inf, -np.inf, True])
def test_non_positive_or_non_finite_temperature_is_rejected(temperature):
    logits = np.ones((3, 5))
    with pytest.raises(ValueError, match="temperature"):
        _artifact(temperature)
    with pytest.raises(ValueError, match="temperature"):
        TemperatureScaler.calibrate_logits(logits, temperature)
    with pytest.raises(ValueError, match="temperature"):
        TemperatureScaler.calibrate_probabilities(logits, temperature)
    with pytest.raises(ValueError, match="temperature"):
        CalibrationAccumulator().update_from_logits(logits, np.zeros(3, dtype=int), temperature=temperature)


def test_route_overlap_is_rejected_before_evaluation():
    validate_disjoint_split_ids(["route-a", "route-a"], ["route-b"])
    with pytest.raises(ValueError, match="overlap on 1 ID"):
        validate_disjoint_split_ids(iter(["route-a", "route-b"]), iter(["route-b", "route-c"]))

    def never_read():
        pytest.fail("evaluation read a batch despite fit/eval route overlap")
        yield

    with pytest.raises(ValueError, match="overlap"):
        TemperatureScaler().evaluate_streaming(never_read(), fit_ids=["route-a"], eval_ids=["route-a"])


def test_streaming_fit_is_seeded_capped_and_exact_on_unsubsampled_frames():
    logits, targets = _overconfident_logits(120, seed=48)
    targets[2] = 255
    logits[2] = np.nan
    nhwc, targets = logits.reshape(3, 5, 8, 5), targets.reshape(3, 5, 8)
    direct, streaming = TemperatureScaler(), TemperatureScaler()
    direct.fit_from_logits(nhwc, targets)
    nchw = torch.from_numpy(np.moveaxis(nhwc, -1, 1).copy())
    assert streaming.fit_streaming(iter([(nchw, torch.from_numpy(targets))])) == pytest.approx(direct.temperature)
    assert streaming.fit_sample_count == direct.fit_sample_count == 119
    assert streaming.fit_nll_before == pytest.approx(direct.fit_nll_before)

    small = TemperatureScaler(seed=851, samples_per_frame=14, max_fit_samples=23)
    batches = [(nhwc[i], targets[i]) for i in range(3)]
    first = small.fit_streaming(iter(batches))
    loss = small.fit_nll_after
    assert small.fit_sample_count == 23 and small.argmax_preservation_verified
    assert small.fit_streaming(iter(batches)) == first and small.fit_nll_after == loss
    report = small.evaluate_streaming(iter(batches))
    assert report["global"]["sample_count"] == 119
    with pytest.raises(ValueError, match="at least one non-ignored pixel"):
        small.fit_streaming([(nhwc, np.full_like(targets, 255))])
    assert small.temperature == first and small.fit_sample_count == 23


def _reference_bins(confidence, events, bins):
    edges = np.linspace(0, 1, bins + 1)
    counts, gaps = [], []
    for i, (low, high) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        inside = (confidence >= low) & ((confidence <= high) if i == bins - 1 else (confidence < high))
        counts.append(int(inside.sum()))
        gaps.append(abs(confidence[inside].mean() - events[inside].mean()) if counts[-1] else 0.0)
    return counts, float(np.dot(counts, gaps) / len(confidence)), max(gaps), counts[int(np.argmax(gaps))]


def _assert_reliability(report, confidence, events, bins):
    counts, ece, mce, worst_count = _reference_bins(confidence, events, bins)
    assert report["bin_counts"] == counts
    assert report["ece"] == pytest.approx(ece) and report["mce"] == pytest.approx(mce)
    assert report["mce_bin_count"] == worst_count
    for i, row in enumerate(report["bins"]):
        assert row["bin_lo"] == pytest.approx(i / bins) and row["bin_hi"] == pytest.approx((i + 1) / bins)
        assert row["count"] == counts[i] and row["fraction"] == pytest.approx(counts[i] / len(confidence))
        if counts[i]:
            assert row["mean_conf"] == pytest.approx(report["bin_conf_sum"][i] / counts[i])
            assert row["empirical_acc"] == pytest.approx(report["bin_acc_sum"][i] / counts[i])
            assert row["gap"] == pytest.approx(abs(row["mean_conf"] - row["empirical_acc"]))
        else:
            assert row["mean_conf"] is row["empirical_acc"] is row["gap"] is None


def test_exact_global_class_boundary_and_selective_metrics():
    probs = np.array([[[.81, .04, .05, .05, .05], [.15, .61, .09, .10, .05], [.20] * 5],
                      [[.04, .84, .04, .04, .04], [.05, .05, .72, .1, .08], [.04, .03, .01, .91, .01]]])
    probs /= probs.sum(axis=-1, keepdims=True)
    labels = np.array([[0, 0, 255], [1, 2, 0]])
    boundary = np.array([[False, True, True], [True, False, False]])
    bins = 4
    accumulator = CalibrationAccumulator(bins)
    accumulator.update_from_logits(np.moveaxis(np.log(probs), -1, 0), labels, boundary_mask=boundary)
    report = accumulator.compute()
    p, y = probs[labels != 255], labels[labels != 255]
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    correct = pred == y
    nll = -np.log(p[np.arange(len(y)), y])
    brier = ((p - np.eye(5)[y]) ** 2).sum(axis=1)

    global_stats = report["global"]
    _assert_reliability(global_stats, conf, correct, bins)
    assert global_stats["sample_count"] == 5 and global_stats["accuracy"] == pytest.approx(correct.mean())
    assert global_stats["mean_confidence"] == pytest.approx(conf.mean())
    assert global_stats["nll"] == pytest.approx(nll.mean()) and global_stats["brier"] == pytest.approx(brier.mean())
    on_boundary = boundary[labels != 255]
    bstats = report["boundary"]
    _assert_reliability(bstats, conf[on_boundary], correct[on_boundary], bins)
    assert bstats["sample_count"] == 2
    assert bstats["nll"] == pytest.approx(nll[on_boundary].mean())
    assert bstats["brier"] == pytest.approx(brier[on_boundary].mean())

    assert list(report["classwise"]) == ["road", "lane_markings", "undrivable", "movable", "my_car"]
    for c, entry in enumerate(report["classwise"].values()):
        truth = y == c
        ovr = entry["one_vs_rest"]
        _assert_reliability(ovr, p[:, c], truth, bins)
        assert ovr["brier"] == pytest.approx(np.mean((p[:, c] - truth) ** 2))
        assert ovr["nll"] == pytest.approx(-np.log(np.where(truth, p[:, c], 1 - p[:, c])).mean())
        assert entry["pixel_share"] == pytest.approx(truth.mean())
        assert entry["predicted_pixel_share"] == pytest.approx((pred == c).mean())
        if (pred == c).any():
            _assert_reliability(entry["predicted_class"], conf[pred == c], correct[pred == c], bins)
    assert report["dominant_background_class"] == "road"
    assert report["dominant_background_pixel_share"] == pytest.approx(.6)
    assert report["background_pixel_share"] == pytest.approx(.8)

    curve = report["confidence_vs_coverage"]
    for row in curve:
        kept = conf >= row["threshold"]
        assert row["coverage"] == pytest.approx(kept.mean()) and row["count"] == kept.sum()
        if kept.any():
            assert row["selective_accuracy"] == pytest.approx(correct[kept].mean())
        else:
            assert row["selective_accuracy"] is None
    assert np.all(np.diff([row["coverage"] for row in curve]) <= 0)
    assert json.dumps(accumulator.compute(), allow_nan=False) == json.dumps(report, allow_nan=False)


def test_auto_boundary_ignores_ignore_label_and_agrees_across_chunks(monkeypatch):
    labels = np.zeros((2, 6, 7), dtype=np.uint8)
    labels[:, 1, 1] = 255
    labels[1, 3, 3] = 1
    logits = np.random.default_rng(42).normal(size=(*labels.shape, 5))
    explicit = np.zeros(labels.shape, dtype=bool)
    explicit[1, 2:5, 2:5] = True
    reference = CalibrationAccumulator()
    reference.update_from_logits(logits, labels, boundary_mask=explicit, temperature=1.7)
    expected = reference.compute()
    monkeypatch.setattr(calibration, "_PIXEL_CHUNK", 10)
    by_frame = TemperatureScaler().evaluate_streaming(
        ((np.moveaxis(x, -1, 0), target) for x, target in zip(logits, labels, strict=True)), temperature=1.7,
    )
    assert by_frame["boundary"]["sample_count"] == 9
    assert by_frame["global"]["sample_count"] == labels.size - 2
    for name in ("global", "boundary"):
        for metric in ("bin_counts", "bin_conf_sum", "bin_acc_sum", "ece", "mce", "nll", "brier"):
            assert by_frame[name][metric] == pytest.approx(expected[name][metric])
    for name in expected["classwise"]:
        for mode in ("one_vs_rest", "predicted_class"):
            assert by_frame["classwise"][name][mode]["ece"] == pytest.approx(expected["classwise"][name][mode]["ece"])
    assert by_frame["confidence_vs_coverage"] == expected["confidence_vs_coverage"]


def test_calibration_handles_empty_pixels_extreme_logits_and_bad_labels():
    accumulator = CalibrationAccumulator(class_names=("a", "b"))
    accumulator.update_from_logits(np.array([[np.nan, np.inf]]), np.array([255]))
    empty = accumulator.compute()
    assert empty["global"]["ece"] is None and empty["global"]["mce_bin_count"] == 0
    assert empty["boundary"]["nll"] is None
    accumulator.update_from_logits(np.array([[1_000.0, -1_000.0]]), np.array([1]))
    report = accumulator.compute()
    assert report["global"]["nll"] == 2_000 and report["global"]["brier"] == 2.0
    assert report["classwise"]["a"]["one_vs_rest"]["nll"] == 2_000
    assert report["global"]["bin_counts"][-1] == 1 and report["global"]["mce_bin_count"] == 1
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="finite"):
        accumulator.update_from_logits(np.array([[np.nan, 1.0]]), np.array([1]))
    with pytest.raises(ValueError, match="target class ID"):
        accumulator.update_from_logits(np.array([[0.0, 1.0]]), np.array([2]))


_IMAGE_HW = (240, 320)
_STREAM = "offline"
_SYNTHETIC = "synthetic_pinhole_benchmark"
_KITTI = "kitti_tracking_0014"
_COMMA = "comma2k19_eon_nominal"
_MISSING = "uncalibrated_missing_fallback"


@pytest.fixture(scope="module")
def camera_profiles():
    profiles = load_camera_registry(Path(__file__).resolve().parents[1] / "configs" / "phase03_cameras.yaml")
    return {name: profile.for_image_resolution(*_IMAGE_HW[::-1]) for name, profile in profiles.items()}


def _projected_box(profile, x, y, width=16, height=23):
    (u, v), valid, _ = project_vehicle_to_image([x, y, 0.0], profile)
    assert valid
    return (u - width / 2, v - height, u + width / 2, v)


def _semantics(profile, *, hood=False):
    labels = np.zeros(_IMAGE_HW, dtype=np.uint8)
    for y in (-1.7, 1.7):
        corners = [[5, y - .19, 0], [24, y - .19, 0], [24, y + .19, 0], [5, y + .19, 0]]
        uv, valid, _ = project_vehicle_to_image(corners, profile)
        assert valid.all()
        cv2.fillConvexPoly(labels, np.round(uv).astype(np.int32), 1)
    if hood:
        labels[198:] = 4
    return labels


def _track(track_id, label, bbox, frame_id=0, timestamp=0.0, stream=_STREAM, depth=None):
    return TrackState(track_id, stream, label, BoundingBoxXYXY(*bbox), .96, 0.0, timestamp, 0, frame_id, frame_id + 1,
                      frame_id + 1, 0, TrackLifecycleState.CONFIRMED, ObservationStatus.OBSERVED, relative_depth=depth)


def _detection(label, bbox, frame_id=0, timestamp=0.0, confidence=.96):
    return Detection(frame_id, timestamp, BoundingBoxXYXY(*bbox), label, 0, label, confidence, "detector")


def _perception(*, frame_id=0, timestamp=0.0, stream=_STREAM, tracks=None, detections=(), segmentation=None, depth=None):
    packet = FramePacket(stream, frame_id, timestamp, (*_IMAGE_HW, 3))
    return PerceptionFrame(
        packet,
        segmentation=None if segmentation is None else SegmentationResult(frame_id, timestamp, segmentation, {}, "seg", ValidityStatus.VALID),
        tracking=None if tracks is None else TrackingResult(frame_id, timestamp, stream, list(tracks), "tracker", ValidityStatus.VALID),
        detection=DetectionResult(frame_id, timestamp, list(detections), "detector", ValidityStatus.VALID),
        depth=None if depth is None else DepthResult(frame_id, timestamp, depth, DEPTH_SEMANTICS_RELATIVE_INVERSE, {}, "depth", ValidityStatus.VALID),
        model_versions={"segmentation": "seg-v1", "detection": "detector-v1"},
    )


@pytest.fixture
def metric_scene(camera_profiles):
    profile = camera_profiles[_SYNTHETIC]
    track = _track(10, "car", _projected_box(profile, 10.0, .4))
    frame = _perception(tracks=[track], segmentation=_semantics(profile))
    return SpatialSceneFuser().fuse(frame, profile)


def test_spatial_contract_serialization_and_dense_payload(metric_scene):
    frame, payload = metric_scene
    assert isinstance(frame, BEVSceneFrame) and isinstance(payload, BEVScenePayload)
    assert frame.schema_version == SPATIAL_SCHEMA_VERSION == "3.0.0"
    assert frame.source_perception_schema_version == SCHEMA_VERSION == "2.0.0"
    assert frame.coordinate_frame == VEHICLE_COORDINATE_FRAME == "vehicle_x_forward_y_left_z_up"
    assert frame.to_dict()["spatial_mode"] == "metric_estimated"
    assert json.dumps(frame.to_dict(), allow_nan=False) == json.dumps(frame.to_dict(), allow_nan=False)
    for name in ("bev_road_mask", "bev_lane_mask", "stabilized_bev_lane_mask", "verified_ego_mask", "depth_viz_exclusion_mask"):
        assert name not in frame.to_dict() and not hasattr(frame, name)
        array = getattr(payload, name)
        assert array.dtype == np.bool_ and not array.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        payload.bev_road_mask[0, 0] = True


@pytest.mark.parametrize("status", ["missing", "invalid", "estimated"])
def test_metric_estimated_scene_requires_verified_calibration(metric_scene, status):
    frame, _ = metric_scene
    with pytest.raises(ValueError, match="verified"):
        replace(frame, calibration_status=status)


@pytest.mark.parametrize("mode", [SpatialMode.NON_METRIC, SpatialMode.IMAGE_PLANE_ONLY])
def test_non_metric_modes_forbid_metric_coordinates(metric_scene, mode):
    frame, _ = metric_scene
    with pytest.raises(ValueError, match="Metric coordinates"):
        replace(frame, spatial_mode=mode)


def test_image_plane_only_scene_forbids_nominal_spatial_objects(metric_scene):
    frame, _ = metric_scene
    obj, = frame.spatial_objects
    nominal = replace(obj, position_x_forward_m=None, position_y_lateral_m=None, non_metric_bev_x=1.0, non_metric_bev_y=2.0)
    with pytest.raises(ValueError, match="cannot carry spatial objects"):
        replace(frame, spatial_mode=SpatialMode.IMAGE_PLANE_ONLY, spatial_objects=[nominal])


@pytest.mark.parametrize("change, message", [
    ({"position_x_forward_m": np.nan}, "finite x/y"),
    ({"position_y_lateral_m": np.inf}, "finite x/y"),
    ({"position_y_lateral_m": None}, "finite x/y"),
    ({"is_image_plane_only": True}, "Image-plane-only"),
    ({"non_metric_bev_x": 1.0, "non_metric_bev_y": 0.0}, "both metric and non-metric"),
])
def test_spatial_object_rejects_inconsistent_coordinates(metric_scene, change, message):
    obj, = metric_scene[0].spatial_objects
    with pytest.raises(ValueError, match=message):
        replace(obj, **change)


def test_localized_adapter_preserves_uncertainty_and_history(camera_profiles):
    profile = camera_profiles[_SYNTHETIC]
    track = _track(10, "car", _projected_box(profile, 10.0, 0.0))
    loc = SpatialLocalizer().localize_object(track, profile, _IMAGE_HW)
    obj = spatial_object_from_localized(loc, np.array([[11, 0], [10, 0]]))
    for name in ("sigma_x_m", "sigma_y_m", "cov_xy_m2", "bound_x_m", "bound_y_m",
                 "reliability_status", "is_calibrated_probability_interval"):
        assert obj.covariance_or_error_bounds[name] == getattr(loc.uncertainty, name)
    assert obj.history_xy == [[11., 0.], [10., 0.]]


@pytest.mark.parametrize("name, mode, calibration_status", [
    (_SYNTHETIC, SpatialMode.METRIC_ESTIMATED, "verified"),
    (_KITTI, SpatialMode.METRIC_ESTIMATED, "verified"),
    (_COMMA, SpatialMode.NON_METRIC, "estimated"),
    (_MISSING, SpatialMode.IMAGE_PLANE_ONLY, "missing"),
])
def test_real_perception_contract_fuses_all_spatial_modes(camera_profiles, name, mode, calibration_status):
    profile = camera_profiles[name]
    usable = mode != SpatialMode.IMAGE_PLANE_ONLY
    labels = _semantics(profile) if usable else np.zeros(_IMAGE_HW, dtype=np.uint8)
    box = _projected_box(profile, 9.0, .6) if usable else (90, 130, 112, 170)
    track = _track(10, "car", box)
    traffic = _track(11, "traffic_light", (260, 60, 269, 78))
    frame = _perception(tracks=[track, traffic], segmentation=labels, depth=np.ones(_IMAGE_HW, dtype=np.float32))
    scene, payload = SpatialSceneFuser().fuse(frame, profile)
    assert scene.spatial_mode == mode and scene.calibration_status == calibration_status
    assert scene.ego_motion_source == EgoMotionSource.UNAVAILABLE.value
    assert scene.model_versions == frame.model_versions
    assert scene.observed_road_region.available is usable
    assert scene.observed_road_region.label == "observed_semantic_road_not_verified_free_space"
    assert scene.valid_projection_region.available is usable
    assert "traffic_light" in [obj.canonical_class for obj in scene.image_plane_only_objects]
    if usable:
        assert payload.bev_road_mask.any() and payload.bev_lane_mask.any()
        assert scene.valid_projection_region.fov_polygon_xy and scene.valid_projection_region.valid_pixel_ratio > 0
        assert any(region.region_type == "outside_camera_fov" for region in scene.unknown_regions)
        assert len(scene.lane_boundaries) == 2
        obj, = scene.spatial_objects
        assert obj.source_track_id == 10
        metric = mode == SpatialMode.METRIC_ESTIMATED
        assert all(lane["is_metric"] is metric for lane in scene.lane_boundaries)
        assert scene.observed_road_region.is_metric is metric
        if metric:
            assert obj.position_x_forward_m == pytest.approx(9, abs=.25)
            assert obj.non_metric_bev_x is None and obj.covariance_or_error_bounds["sigma_x_m"] > 0
            assert any(region.region_type == "beyond_reliable_range" for region in scene.unknown_regions)
        else:
            assert obj.position_x_forward_m is None and obj.non_metric_bev_x == pytest.approx(9, abs=.25)
            assert scene.valid_projection_region.max_reliable_x_m is None
            assert any("non-metric nominal BEV" in warning for warning in scene.warnings)
    else:
        assert scene.spatial_objects == scene.lane_boundaries == scene.unknown_regions == []
        assert len(scene.image_plane_only_objects) == 2
        assert payload.bev_road_mask is payload.bev_lane_mask is payload.stabilized_bev_lane_mask is None
        assert scene.degraded_mode_status == DegradedModeStatus.DEGRADED
        assert any("image-plane only" in warning for warning in scene.warnings)
    json.dumps(scene.to_dict(), allow_nan=False)


def test_fused_scene_renders_in_both_existing_visualizations(metric_scene):
    from visualization.bev_2d import ScientificBEVRenderer
    from visualization.spatial_2p5d import Spatial2p5DRenderer

    frame, payload = metric_scene
    bev = ScientificBEVRenderer().render_bev(frame, bev_road_mask=payload.bev_road_mask)
    spatial = Spatial2p5DRenderer().render(frame.to_dict())
    for image in (bev, spatial):
        assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[-1] == 3
        assert image.std() > 0


@pytest.mark.parametrize("bike_class, composite", [("bicycle", "cyclist"), ("motorcycle", "motorcyclist")])
def test_ego_hood_suppression_and_rider_composite_keep_raw_tracks_and_depth(camera_profiles, bike_class, composite):
    profile = camera_profiles[_COMMA]
    labels = _semantics(profile, hood=True)
    depth = np.full(_IMAGE_HW, 2., dtype=np.float32)
    depth[198:] = 100.
    u1, v1, u2, v2 = _projected_box(profile, 7, 1, width=27, height=18)
    tracks = [_track(14, "car", (22, 183, 301, 239)),
              _track(20, "person", (u1 + 3, v1 - 17, u2 - 3, v2 - 4)),
              _track(21, bike_class, (u1, v1, u2, v2)),
              _track(30, "truck", _projected_box(profile, 9, -1.1)),
              _track(31, "bus", _projected_box(profile, 11, -2)),
              _track(32, "stop_sign", (210, 50, 220, 70))]
    frame = _perception(tracks=tracks, segmentation=labels, depth=depth)
    before_seg, before_depth = labels.copy(), depth.copy()
    scene, payload = SpatialSceneFuser().fuse(frame, profile)
    assert [decision["source_track_id"] for decision in scene.suppressed_ego_detections] == [14]
    assert payload.verified_ego_mask.any() and payload.depth_viz_exclusion_mask.any()
    assert payload.ego_excluded_depth_norm_meta["median"] == 2.0
    assert payload.ego_excluded_depth_norm_meta["p_high"] == 2.0
    assert payload.ego_excluded_depth_norm_meta["finite_ratio"] < 1.0
    assert {(obj.canonical_class, obj.source_track_id) for obj in scene.spatial_objects} == {
        (composite, None), ("truck", 30), ("bus", 31),
    }
    rider, = [obj for obj in scene.spatial_objects if obj.canonical_class == composite]
    assert rider.composite_member_track_ids == [20, 21] and len(rider.history_xy) == 1
    assert scene.image_plane_only_objects[0].canonical_class == "stop_sign"
    assert frame.tracking.active_tracks == tracks
    np.testing.assert_array_equal(frame.segmentation.class_mask, before_seg)
    np.testing.assert_array_equal(frame.depth.relative_depth_map, before_depth)


def test_detection_identity_and_depth_use_original_indices_after_ego_suppression(camera_profiles):
    profile = camera_profiles[_COMMA]
    box = _projected_box(profile, 8, .25)
    frame = _perception(segmentation=_semantics(profile, hood=True), detections=[
        _detection("car", (22, 183, 301, 239)), _detection("car", box),
    ])
    frame.object_depths["det:1"] = ObjectRelativeDepth(2.4, 1.0, .1, 0, 0.0, ValidityStatus.VALID)
    scene, _ = SpatialSceneFuser().fuse(frame, profile)
    obj, = scene.spatial_objects
    assert obj.object_id == "det:1"
    assert obj.relative_depth["relative_depth"] == 2.4
    assert scene.suppressed_ego_detections[0]["item_id"] == "det:0"


@pytest.mark.parametrize("camera_id, motion_source", [
    (_SYNTHETIC, EgoMotionSource.SYNTHETIC_GROUND_TRUTH),
    (_COMMA, EgoMotionSource.RECORDED_POSE_COMMA2K19),
])
def test_temporal_lane_coasting_and_object_trail_use_ego_motion(camera_profiles, camera_id, motion_source):
    profile = camera_profiles[camera_id]
    fuser = SpatialSceneFuser()
    initial = _perception(tracks=[_track(4, "car", _projected_box(profile, 10, .5))], segmentation=_semantics(profile))
    first, _ = fuser.fuse(initial, profile)
    motion = EgoMotionDelta(motion_source, camera_id == _COMMA, True, True, dt_sec=.1, dx_forward_m=1., dy_lateral_m=.25,
                            T_curr_from_prev_vehicle=RigidTransform(np.eye(3), [-1., -.25, 0.]))
    next_frame = _perception(frame_id=1, timestamp=.1, tracks=[_track(4, "car", _projected_box(profile, 9, .25), 1, .1)])
    second, payload = fuser.fuse(next_frame, profile, motion)
    trail = second.spatial_objects[0].history_xy
    assert len(trail) == 2
    expected = warp_bev_points_2d(np.asarray(first.spatial_objects[0].history_xy), motion)
    np.testing.assert_allclose(trail[:1], expected, atol=1e-6)
    assert second.ego_motion_source == motion.source.value
    assert payload.bev_lane_mask is None and payload.stabilized_bev_lane_mask.any()
    assert len(first.lane_boundaries) == len(second.lane_boundaries) == 2
    for observed, predicted in zip(first.lane_boundaries, second.lane_boundaries, strict=True):
        assert predicted["evidence_status"] == LaneEvidenceStatus.TEMPORALLY_PREDICTED.value
        assert predicted["lane_id"] == observed["lane_id"] and predicted["is_metric"] is (camera_id != _COMMA)
        assert predicted["x_min_m"] == pytest.approx(observed["x_min_m"] - 1.0)
        assert predicted["sampled_points_xy"][0][1] == pytest.approx(observed["sampled_points_xy"][0][1] - .25, abs=.015)
    assert second.component_freshness["segmentation"].validity_status == ValidityStatus.MISSING


def test_fuser_can_disable_nominal_lane_fitting(camera_profiles):
    profile = camera_profiles[_COMMA]
    fuser = SpatialSceneFuser(SpatialFusionConfig(allow_non_metric_fitting=False))
    scene, payload = fuser.fuse(_perception(segmentation=_semantics(profile)), profile)
    assert scene.spatial_mode == SpatialMode.NON_METRIC and scene.lane_boundaries == []
    assert payload.bev_lane_mask.any() and not payload.stabilized_bev_lane_mask.any()


def test_identical_active_lane_evidence_is_cached_and_stale_masks_are_excluded(camera_profiles, monkeypatch):
    profile = camera_profiles[_SYNTHETIC]
    fuser = SpatialSceneFuser()
    labels = _semantics(profile)
    rebuilds = []
    reconstruct = fuser._lanes.reconstruct_bev

    def count_rebuilds(*args, **kwargs):
        rebuilds.append(1)
        return reconstruct(*args, **kwargs)

    monkeypatch.setattr(fuser._lanes, "reconstruct_bev", count_rebuilds)
    first, _ = fuser.fuse(_perception(segmentation=labels), profile)
    fresh, fresh_payload = fuser.fuse(_perception(frame_id=1, timestamp=.1, segmentation=labels.copy()), profile)
    assert len(rebuilds) == 1 and fresh_payload.bev_lane_mask.any()
    assert all(lane["evidence_status"] == LaneEvidenceStatus.FITTED_BOUNDARY for lane in fresh.lane_boundaries)

    stale_input = _perception(frame_id=2, timestamp=.2, segmentation=np.zeros_like(labels))
    stale_input.freshness["segmentation"] = ComponentFreshness("segmentation", 1, .1, 1, .1, True, ValidityStatus.STALE)
    stale, stale_payload = fuser.fuse(stale_input, profile)
    assert len(rebuilds) == 1 and stale_payload.bev_lane_mask is None
    assert stale.component_freshness["segmentation"].validity_status == ValidityStatus.STALE
    assert [lane["lane_id"] for lane in stale.lane_boundaries] == [lane["lane_id"] for lane in first.lane_boundaries]
    assert all(lane["evidence_status"] == LaneEvidenceStatus.TEMPORALLY_PREDICTED for lane in stale.lane_boundaries)

    _, changed_payload = fuser.fuse(_perception(frame_id=3, timestamp=.3, segmentation=np.zeros_like(labels)), profile)
    assert len(rebuilds) == 2 and not changed_payload.bev_lane_mask.any()


def test_stream_profile_and_resolution_reset_ipm_and_temporal_state(camera_profiles, monkeypatch):
    profile = camera_profiles[_SYNTHETIC]
    constructions = []

    def build(*args, **kwargs):
        constructions.append(args[0].native_resolution_wh)
        return original(*args, **kwargs)

    original = scene_fusion.IPMTransformer
    monkeypatch.setattr(scene_fusion, "IPMTransformer", build)
    fuser = SpatialSceneFuser(grid_spec=BEVGridSpec(0., 40., -10., 10., .2))
    box = _projected_box(profile, 9, .5)
    labels = _semantics(profile)
    first, _ = fuser.fuse(_perception(tracks=[_track(4, "car", box)], segmentation=labels), profile)
    same, _ = fuser.fuse(_perception(frame_id=1, timestamp=.1, tracks=[_track(4, "car", box, 1, .1)]), replace(profile))
    assert len(constructions) == 1 and len(same.spatial_objects[0].history_xy) == 2
    assert first.lane_boundaries and same.lane_boundaries

    switched, _ = fuser.fuse(_perception(stream="other", tracks=[_track(4, "car", box, stream="other")]), profile)
    assert len(constructions) == 2 and len(switched.spatial_objects[0].history_xy) == 1
    assert switched.lane_boundaries == []
    assert any("Fusion state reset" in warning for warning in switched.warnings)

    changed = replace(profile, intrinsics=replace(profile.intrinsics, fx=profile.intrinsics.fx + 1))
    updated, _ = fuser.fuse(_perception(frame_id=1, timestamp=.1, stream="other",
                                      tracks=[_track(4, "car", box, 1, .1, "other")]), changed)
    assert len(constructions) == 3 and len(updated.spatial_objects[0].history_xy) == 1
    shaped = PerceptionFrame(FramePacket("other", 2, .2, (120, 160, 3)))
    resized, _ = fuser.fuse(shaped, changed)
    assert constructions[-1] == (160, 120) and len(constructions) == 4
    assert any("full-frame resize" in warning for warning in resized.warnings)


def test_stale_missing_error_and_corrupt_inputs_degrade_with_usable_outputs(camera_profiles):
    profile = camera_profiles[_SYNTHETIC]
    box = _projected_box(profile, 9, .4)
    frame = _perception(frame_id=2, timestamp=.2, tracks=[], depth=np.full(_IMAGE_HW, np.nan),
                        segmentation=np.zeros((5, 8), dtype=np.uint8), detections=[
                            _detection("car", box, timestamp=0.0), _detection("person", box, confidence=np.nan),
                        ])
    frame.tracking.validity_status = ValidityStatus.ERROR
    frame.tracking.error_message = "tracker timeout"
    frame.detection = replace(frame.detection, source_frame_id=0, source_timestamp=0.0, validity_status=ValidityStatus.STALE)
    frame.freshness["tracking"] = ComponentFreshness("tracking", 2, .2, 0, 0., False, ValidityStatus.ERROR)
    frame.warnings.append("upstream diagnostic")
    motion = EgoMotionDelta(EgoMotionSource.SYNTHETIC_GROUND_TRUTH, False, True, True, dx_forward_m=np.nan)
    scene, payload = SpatialSceneFuser().fuse(frame, profile, motion)
    obj, = scene.spatial_objects
    assert obj.object_id == "det:0" and obj.source_frame_id == 0 and obj.freshness["is_stale"]
    assert "stale_detection" in obj.uncertainty_reasons and obj.history_xy == []
    assert scene.degraded_mode_status == DegradedModeStatus.DEGRADED
    assert scene.component_freshness["tracking"].validity_status == ValidityStatus.ERROR
    assert scene.component_freshness["segmentation"].validity_status == ValidityStatus.INVALID
    assert scene.component_freshness["depth"].validity_status == ValidityStatus.INVALID
    assert scene.uncertainty.high_uncertainty_object_count == 1
    assert payload.bev_lane_mask is None and payload.ego_excluded_depth_norm_meta["p_low"] is None
    assert scene.ego_motion_source == "unavailable"
    assert "invalid_ego_motion" in scene.uncertainty.unreliable_reasons
    for message in ("upstream diagnostic", "tracker timeout", "frame resolution", "non-finite", "invalid or duplicate"):
        assert any(message.lower() in warning.lower() for warning in scene.warnings)
    json.dumps(scene.to_dict(), allow_nan=False)


def test_unusable_camera_and_nonfinite_frame_metadata_fall_back_without_bev(camera_profiles):
    profile = camera_profiles[_SYNTHETIC]
    invalid = replace(profile, ground_plane_vehicle_normal=(0, 0, np.nan))
    fuser = SpatialSceneFuser()
    scene, payload = fuser.fuse(_perception(detections=[_detection("car", (60, 130, 78, 170))]), invalid)
    assert scene.spatial_mode == SpatialMode.IMAGE_PLANE_ONLY and scene.calibration_status == "invalid"
    assert len(scene.image_plane_only_objects) == 1 and payload.bev_road_mask is None
    assert any("camera profile metadata" in warning for warning in scene.warnings)
    frame = _perception(frame_id=1, timestamp=.1)
    frame.frame_packet.source_timestamp = np.nan
    frame.frame_packet.image_rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    corrupt, dense = fuser.fuse(frame, profile)
    assert corrupt.spatial_mode == SpatialMode.IMAGE_PLANE_ONLY and corrupt.degraded_mode_status == DegradedModeStatus.FAILED
    assert dense.verified_ego_mask is None and not corrupt.spatial_objects
    json.dumps(corrupt.to_dict(), allow_nan=False)


def test_synthetic_fusion_warm_performance(camera_profiles):
    profile = camera_profiles[_SYNTHETIC]
    labels = _semantics(profile)
    frames = []
    for i in range(41):
        boxes = [_projected_box(profile, x - .02 * i, y) for x, y in ((9, .6), (12, -2))]
        tracks = [_track(j, "car", box, i, i / 10) for j, box in enumerate(boxes)]
        frames.append(_perception(frame_id=i, timestamp=i / 10, tracks=tracks,
                                  segmentation=labels, depth=np.ones(_IMAGE_HW, dtype=np.float32)))
    motion = EgoMotionDelta(EgoMotionSource.SYNTHETIC_GROUND_TRUTH, False, True, True, dt_sec=.1,
                            T_curr_from_prev_vehicle=RigidTransform(np.eye(3), [-.02, 0., 0.]))
    fuser = SpatialSceneFuser()
    fuser.fuse(frames[0], profile, motion)
    times = []
    for frame in frames[1:]:
        start = perf_counter()
        scene, payload = fuser.fuse(frame, profile, motion)
        times.append((perf_counter() - start) * 1_000)
    assert len(scene.spatial_objects) == len(scene.lane_boundaries) == 2 and payload.stabilized_bev_lane_mask.any()
    assert all(value >= 0 for value in scene.timing.values())
    median, p95 = np.percentile(times, [50, 95])
    print(f"Warm fusion, 40 synthetic 320x240 frames: median {median:.3f} ms, p95 {p95:.3f} ms")
    assert median < 10.0
