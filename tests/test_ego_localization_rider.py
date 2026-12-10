"""T-302 behavior and failure cases using offline camera profiles and synthetic observations."""

import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.contracts.perception import (
    BoundingBoxXYXY,
    Detection,
    ObjectRelativeDepth,
    ObservationStatus,
    TrackLifecycleState,
    TrackState,
    ValidityStatus,
)
from src.fusion.ego_mask import EgoMaskConfig, EgoMaskEvaluator, compute_ego_excluded_depth_normalization
from src.fusion.localization import CLASS_FOOTPRINT_TEMPLATES_M, ContactPointMethod, LocalizationConfig, SpatialLocalizer
from src.fusion.rider_association import RiderAssociationStatus, RiderAssociator
from src.geometry import CalibrationStatus, ProjectionResult, UncertaintyConfig, load_camera_registry, project_vehicle_to_image


IMAGE_HW = (240, 320)
COMMA = "comma2k19_eon_nominal"
KITTI = "kitti_tracking_0014"
SYNTHETIC = "synthetic_pinhole_benchmark"
STREAM = "offline-demo"


@pytest.fixture(scope="module")
def profiles():
    return load_camera_registry(Path(__file__).resolve().parents[1] / "configs" / "phase03_cameras.yaml")


def _depth(value, status=ValidityStatus.VALID):
    return ObjectRelativeDepth(value, 0.9, 0.1, 12, 2.0, status)


def _track(track_id, label, box, *, depth=None, confidence=0.96, predicted=False):
    return TrackState(
        track_id=track_id, stream_id=STREAM, canonical_class=label, bbox=BoundingBoxXYXY(*box),
        detection_confidence=confidence, first_seen_timestamp=1.0, last_seen_timestamp=2.0,
        first_seen_frame_id=0, last_seen_frame_id=12, age_frames=13, hits=10, time_since_update=2 if predicted else 0,
        lifecycle_state=TrackLifecycleState.LOST if predicted else TrackLifecycleState.CONFIRMED,
        observation_status=ObservationStatus.PREDICTED if predicted else ObservationStatus.OBSERVED,
        relative_depth=depth,
    )


def _detection(label, box):
    return Detection(12, 2.0, BoundingBoxXYXY(*box), label, 0, label, 0.96, "unit-test")


def _ground_detection(profile, label="car"):
    height, width = IMAGE_HW
    (u, v), valid, _ = project_vehicle_to_image([10, 1, 0], profile.for_image_resolution(width, height))
    assert valid
    return _detection(label, (u - 15, v - 40, u + 15, v))


@pytest.fixture
def hood_scene():
    segmentation = np.zeros(IMAGE_HW, dtype=np.uint8)
    segmentation[198:, :] = 4
    tracks = [
        _track(14, "car", (22, 183, 301, 239), depth=_depth(10.8), confidence=0.99),
        _track(101, "car", (120, 140, 205, 172)),
        _track(102, "car", (250, 172, 303, 238)),
        _track(103, "person", (100, 150, 130, 219)),
        _track(104, "cyclist", (170, 143, 232, 215)),
    ]
    return tracks, segmentation


def test_comma_hood_suppresses_track_14_and_preserves_road_users(profiles, hood_scene):
    tracks, segmentation = hood_scene
    before = segmentation.copy()
    result = EgoMaskEvaluator().evaluate(tracks, profiles[COMMA], IMAGE_HW, seg_mask=segmentation, stream_id=STREAM)
    assert result.suppressed_indices == [0]
    assert result.kept_indices == [1, 2, 3, 4]
    decision = result.decisions[0]
    assert decision.reason_code == "suppressed_ego_hood_roi_and_my_car"
    assert decision.source_track_id == 14 and decision.item_id == "track:14"
    assert decision.confidence == 0.99 and decision.touches_bottom_edge
    assert decision.to_dict()["bbox_xyxy"] == list(tracks[0].bbox.as_tuple())
    assert result.decisions[2].reason_code == "kept_genuine_nearby_vehicle_plausibility"
    assert result.excluded_area_ratio > 0
    assert result.false_my_car_outside_roi_ratio == 0
    for mask in (result.verified_ego_mask, result.camera_roi_mask, result.raw_my_car_mask, result.depth_viz_exclusion_mask):
        assert mask.shape == IMAGE_HW and mask.dtype == np.bool_ and not mask.flags.writeable
    np.testing.assert_array_equal(result.raw_my_car_mask, before == 4)
    np.testing.assert_array_equal(result.depth_viz_exclusion_mask, result.verified_ego_mask)
    np.testing.assert_array_equal(segmentation, before)


@pytest.mark.parametrize("label", ["person", "bicycle", "motorcycle", "cyclist", "motorcyclist", "traffic_light", "stop_sign"])
def test_protected_classes_never_suppressed_even_if_configured_as_ego(profiles, hood_scene, label):
    tracks, segmentation = hood_scene
    evaluator = EgoMaskEvaluator(EgoMaskConfig(ego_vehicle_classes=(label,)))
    result = evaluator.evaluate([replace(tracks[0], canonical_class=label)], profiles[COMMA], IMAGE_HW, seg_mask=segmentation)
    assert result.kept_indices == [0]
    assert result.decisions[0].reason_code == "kept_non_ego_class"


def test_kitti_my_car_hallucinations_are_audited_and_never_excluded(profiles, hood_scene, caplog):
    tracks, segmentation = hood_scene
    # Even a supplied ROI is ignored on a profile declaring no visible hood.
    kitti = replace(profiles[KITTI], ego_hood_roi_norm=profiles[COMMA].ego_hood_roi_norm)
    with caplog.at_level(logging.DEBUG, logger="src.fusion.ego_mask"):
        result = EgoMaskEvaluator().evaluate(tracks, kitti, IMAGE_HW, seg_mask=segmentation)
    assert result.kept_indices == list(range(len(tracks))) and not result.suppressed_indices
    assert result.decisions[0].reason_code == "kept_no_ego_hood_on_camera"
    assert not result.camera_roi_mask.any() and not result.verified_ego_mask.any()
    assert not result.depth_viz_exclusion_mask.any()
    assert result.raw_my_car_mask.any() and result.false_my_car_outside_roi_ratio == 1
    assert "false_my_car_outside_roi_ratio=1.000000" in caplog.text


def test_comma_upward_bleed_stays_outside_verified_mask(profiles, hood_scene):
    tracks, segmentation = hood_scene
    evaluator = EgoMaskEvaluator()
    evaluator.evaluate(tracks, profiles[COMMA], IMAGE_HW, seg_mask=segmentation)
    segmentation[130:, :] = 4
    wide_genuine_car = _track(105, "car", (35, 142, 284, 237))
    result = evaluator.evaluate([*tracks, wide_genuine_car], profiles[COMMA], IMAGE_HW, seg_mask=segmentation)
    assert result.suppressed_indices == [0]
    assert result.decisions[-1].reason_code == "kept_genuine_nearby_vehicle_plausibility"
    assert result.false_my_car_outside_roi_ratio > 0
    assert result.raw_my_car_mask[150, 150] and not result.verified_ego_mask[150, 150]
    assert not np.any(result.verified_ego_mask & ~result.camera_roi_mask)


def test_roi_geometry_fallback_and_road_veto(profiles, hood_scene):
    tracks, segmentation = hood_scene
    camera = replace(profiles[COMMA], ego_hood_roi_norm={"x_min": 0.0, "x_max": 1.0, "y_min": 0.75, "y_max": 1.0})
    evaluator = EgoMaskEvaluator(EgoMaskConfig(exclude_ego_from_depth_viz=False))
    fallback = evaluator.evaluate([tracks[0]], camera, IMAGE_HW)
    assert fallback.suppressed_indices == [0]
    assert fallback.decisions[0].reason_code == "suppressed_ego_hood_verified_roi_geometry"
    assert fallback.verified_ego_mask.any() and not fallback.depth_viz_exclusion_mask.any()
    assert "my_car_segmentation_unavailable" in fallback.uncertainty_notes

    segmentation.fill(0)
    segmentation[226:232, 100:220] = 4
    uncertain = evaluator.evaluate([tracks[0]], camera, IMAGE_HW, seg_mask=segmentation)
    assert uncertain.kept_indices == uncertain.ambiguous_indices == [0]
    assert uncertain.decisions[0].reason_code == "kept_ambiguous_conservative"


def test_instance_mask_outside_the_hood_keeps_a_plausible_box(profiles, hood_scene):
    tracks, segmentation = hood_scene
    candidate = replace(tracks[0], bbox=BoundingBoxXYXY(50, 157, 270, 235))
    instance_mask = np.zeros(IMAGE_HW, dtype=bool)
    instance_mask[158:172, 50:270] = True
    evaluator = EgoMaskEvaluator()
    result = evaluator.evaluate([candidate], profiles[COMMA], IMAGE_HW, seg_mask=segmentation)
    assert result.suppressed_indices == [0]
    masked = evaluator.evaluate([candidate], profiles[COMMA], IMAGE_HW, seg_mask=segmentation,
                                detection_masks=[instance_mask])
    assert masked.kept_indices == [0]
    assert masked.decisions[0].roi_overlap_ratio == 0


@pytest.mark.parametrize("roi", [None, {"y_min": 0.7}, {"polygon_xy_norm": [[0, 1], [0.5, 1.2], [1, 1]]}])
def test_missing_or_invalid_hood_roi_fails_closed(profiles, hood_scene, roi):
    tracks, segmentation = hood_scene
    camera = replace(profiles[COMMA], ego_hood_roi_norm=roi)
    result = EgoMaskEvaluator().evaluate(tracks, camera, IMAGE_HW, seg_mask=segmentation)
    assert not result.suppressed_indices and not result.verified_ego_mask.any()
    assert "invalid_or_missing_ego_hood_roi" in result.uncertainty_notes


@pytest.mark.parametrize("reset_kind", ["explicit", "stream", "camera"])
def test_ego_mask_temporal_support_isolated_on_reset(profiles, hood_scene, reset_kind):
    _, segmentation = hood_scene
    segmentation_gap = np.full_like(segmentation, 2)
    evaluator = EgoMaskEvaluator()
    initial = evaluator.evaluate([], profiles[COMMA], IMAGE_HW, seg_mask=segmentation, stream_id=STREAM)
    held = evaluator.evaluate([], profiles[COMMA], IMAGE_HW, seg_mask=segmentation_gap, stream_id=STREAM)
    assert initial.verified_ego_mask.any()
    np.testing.assert_array_equal(initial.verified_ego_mask, held.verified_ego_mask)
    camera, stream_id = profiles[COMMA], STREAM
    if reset_kind == "explicit":
        evaluator.reset(STREAM)
    elif reset_kind == "stream":
        stream_id = "new-video"
    else:
        camera = replace(camera, camera_id="different-camera")
    result = evaluator.evaluate([], camera, IMAGE_HW, seg_mask=segmentation_gap, stream_id=stream_id)
    assert not result.verified_ego_mask.any()
    assert initial.verified_ego_mask.any()


def test_ego_mask_infers_stream_changes_from_tracks(profiles, hood_scene):
    tracks, segmentation = hood_scene
    evaluator = EgoMaskEvaluator()
    first = evaluator.evaluate(tracks[1:], profiles[COMMA], IMAGE_HW, seg_mask=segmentation)
    switched = [replace(track, stream_id="another-video") for track in tracks[1:]]
    empty = evaluator.evaluate(switched, profiles[COMMA], IMAGE_HW, seg_mask=np.full_like(segmentation, 2))
    assert first.verified_ego_mask.any() and not empty.verified_ego_mask.any()


def test_ego_depth_exclusion_recovers_percentiles_without_changing_the_map(profiles, hood_scene):
    tracks, segmentation = hood_scene
    result = EgoMaskEvaluator().evaluate(tracks, profiles[COMMA], IMAGE_HW, seg_mask=segmentation)
    depth = np.tile(np.linspace(0.1, 2.0, IMAGE_HW[1], dtype=np.float32), (IMAGE_HW[0], 1))
    depth[result.depth_viz_exclusion_mask] = 10.8
    depth[0, 0] = np.nan
    original = depth.copy()
    depth.setflags(write=False)
    excluded = compute_ego_excluded_depth_normalization(depth, result.depth_viz_exclusion_mask)
    full = compute_ego_excluded_depth_normalization(depth, np.zeros_like(result.depth_viz_exclusion_mask))
    assert excluded["p_high"] < 2.0 and full["p_high"] == pytest.approx(10.8)
    usable = np.count_nonzero(np.isfinite(depth) & ~result.depth_viz_exclusion_mask)
    assert excluded["finite_ratio"] == pytest.approx(usable / depth.size)
    np.testing.assert_array_equal(depth, original)


def test_ego_depth_exclusion_handles_no_remaining_finite_samples():
    depth = np.array([[10.8, np.nan, np.inf]])
    result = compute_ego_excluded_depth_normalization(depth, np.array([[True, False, False]]))
    assert result["finite_ratio"] == 0
    assert np.isnan(result["p_low"]) and np.isnan(result["p_high"])


def test_compare_contact_methods_uses_contiguous_segmentation_support():
    box = BoundingBoxXYXY(60, 90, 160, 176)
    seg = np.zeros(IMAGE_HW, dtype=np.uint8)
    seg[150:170, 81:111] = 3
    seg[175, 140] = 3  # Distinct low outlier, with insufficient contiguous support.
    localizer = SpatialLocalizer()
    bottom = localizer.estimate_contact_point(box, IMAGE_HW, ContactPointMethod.BBOX_BOTTOM_CENTER, seg)
    robust = localizer.estimate_contact_point(box, IMAGE_HW, ContactPointMethod.ROBUST_LOWER_REGION, seg)
    supported = localizer.estimate_contact_point(box, IMAGE_HW, ContactPointMethod.SEG_SUPPORTED_CONTACT, seg)
    assert bottom == ((110.0, 176.0), "bbox_bottom_center", False)
    assert robust[0] == pytest.approx((110.0, 174.28))
    assert robust[1:] == ("robust_lower_region", False)
    assert supported == ((95.5, 169.0), "seg_supported_contact", False)
    assert localizer.estimate_contact_point(box, IMAGE_HW, ContactPointMethod.SEG_SUPPORTED_CONTACT, seg == 3) == supported


@pytest.mark.parametrize("seg_case", ["missing", "wrong_shape", "scattered"])
def test_segmentation_contact_falls_back_when_coverage_is_unusable(seg_case):
    box = BoundingBoxXYXY(60, 90, 160, 176)
    seg = None if seg_case == "missing" else np.zeros(IMAGE_HW, dtype=np.uint8)
    if seg_case == "wrong_shape":
        seg = seg[:10, :10]
    elif seg_case == "scattered":
        seg[146:176:2, 60:160:2] = 3
    localizer = SpatialLocalizer()
    assert localizer.estimate_contact_point(box, IMAGE_HW, "seg_supported_contact", seg) == (
        localizer.estimate_contact_point(box, IMAGE_HW, "robust_lower_region")
    )


@pytest.mark.parametrize("method", list(ContactPointMethod))
def test_contact_truncation_and_ego_occlusion_never_return_a_ground_point(method):
    localizer = SpatialLocalizer()
    for y2 in (237, 250):
        box = BoundingBoxXYXY(60, 181, 160, y2)
        uv, _, occluded = localizer.estimate_contact_point(box, IMAGE_HW, method)
        assert uv is None and occluded
    box = BoundingBoxXYXY(60, 90, 160, 176)
    ego = np.zeros(IMAGE_HW, dtype=bool)
    ego[175, 106:114] = True
    uv, _, occluded = localizer.estimate_contact_point(box, IMAGE_HW, method, ego_mask=ego)
    assert uv is None and occluded


def test_ego_occlusion_also_checks_an_off_center_segmentation_contact():
    box = BoundingBoxXYXY(60, 90, 160, 176)
    foreground = np.zeros(IMAGE_HW, dtype=bool)
    foreground[150:170, 81:111] = True
    ego = np.zeros(IMAGE_HW, dtype=bool)
    ego[169, 95] = True
    uv, method, occluded = SpatialLocalizer().estimate_contact_point(box, IMAGE_HW, "seg_supported_contact", foreground, ego)
    assert method == "seg_supported_contact" and uv is None and occluded


@pytest.mark.parametrize("camera_id", [SYNTHETIC, KITTI])
def test_verified_profiles_localize_in_meters_with_uncertainty(profiles, camera_id):
    profile = profiles[camera_id]
    detection = _ground_detection(profile)
    localizer = SpatialLocalizer(LocalizationConfig(contact_method=ContactPointMethod.BBOX_BOTTOM_CENTER))
    spatial, image_plane = localizer.localize_batch([detection], profile, IMAGE_HW, object_depths={"det:0": _depth(7.5)})
    assert not image_plane and len(spatial) == 1
    result = spatial[0]
    assert result.position_validity == "metric_valid"
    assert (result.position_x_forward_m, result.position_y_lateral_m) == pytest.approx((10, 1))
    assert result.non_metric_bev_x is None and result.non_metric_bev_y is None
    assert result.uncertainty.reliability_status == "reliable"
    assert result.covariance_or_error_bounds["bound_x_m"] > 0
    assert result.estimated_footprint_lwh_m == CLASS_FOOTPRINT_TEMPLATES_M["car"]
    assert result.footprint_type == "estimated_template" and result.source_detection_index == 0
    assert result.relative_depth["relative_depth"] == 7.5
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False))["observation_status"] == "observed"


def test_comma_only_publishes_nominal_non_metric_coordinates(profiles):
    profile = profiles[COMMA]
    item = _ground_detection(profile)
    localizer = SpatialLocalizer()
    near = localizer.localize_object(item, profile, IMAGE_HW, relative_depth=_depth(10.8))
    far = localizer.localize_object(item, profile, IMAGE_HW, relative_depth=_depth(0.5))
    assert near.position_validity == "non_metric_estimated" and not near.is_image_plane_only
    assert near.position_x_forward_m is None and near.position_y_lateral_m is None
    assert np.isfinite([near.non_metric_bev_x, near.non_metric_bev_y]).all()
    assert (near.non_metric_bev_x, near.non_metric_bev_y) == (far.non_metric_bev_x, far.non_metric_bev_y)
    assert near.uncertainty is None and near.covariance_or_error_bounds is None
    assert "non_metric_camera_calibration" in near.uncertainty_reasons

    wrong_mode = replace(profile, spatial_mode_capability="metric_estimated")
    unavailable = localizer.localize_object(item, wrong_mode, IMAGE_HW)
    assert unavailable.is_image_plane_only and unavailable.non_metric_bev_x is None


@pytest.mark.parametrize("status", [CalibrationStatus.MISSING, CalibrationStatus.INVALID])
def test_unavailable_calibration_routes_ground_objects_to_image_plane(profiles, status):
    profile = replace(profiles[SYNTHETIC], calibration_status=status)
    item = _ground_detection(profiles[SYNTHETIC])
    spatial, image_plane = SpatialLocalizer().localize_batch([item], profile, IMAGE_HW)
    assert not spatial
    result = image_plane[0]
    assert result.is_image_plane_only and result.position_validity == "missing_calibration"
    assert result.contact_uv is not None
    assert (result.position_x_forward_m, result.position_y_lateral_m, result.non_metric_bev_x, result.non_metric_bev_y) == (
        None, None, None, None,
    )


@pytest.mark.parametrize("camera_id", [SYNTHETIC, COMMA, "uncalibrated_missing_fallback"])
def test_elevated_objects_are_strictly_image_plane_only(profiles, camera_id):
    objects = [_detection(label, (130, 120, 148, 172)) for label in ("traffic_light", "stop_sign")]
    localizer = SpatialLocalizer(LocalizationConfig(elevated_classes=()))
    spatial, elevated = localizer.localize_batch(objects, profiles[camera_id], IMAGE_HW)
    assert not spatial and [item.canonical_class for item in elevated] == ["traffic_light", "stop_sign"]
    for item in elevated:
        assert item.is_image_plane_only and item.position_validity == "image_plane_only"
        assert item.footprint_type == "image_plane_only" and item.estimated_footprint_lwh_m is None
        assert item.contact_uv is None and item.position_x_forward_m is None and item.position_y_lateral_m is None
        assert item.non_metric_bev_x is None and item.non_metric_bev_y is None


def test_invalid_and_occluded_ground_contacts_have_no_metric_coordinates(profiles):
    above_horizon = _detection("person", (140, 20, 170, 60))
    truncated = _detection("car", (120, 190, 210, 240))
    spatial, image_plane = SpatialLocalizer().localize_batch([above_horizon, truncated], profiles[SYNTHETIC], IMAGE_HW)
    assert not spatial
    invalid, occluded = image_plane
    assert invalid.position_validity == "invalid_projection" and "above_horizon" in invalid.uncertainty_reasons
    assert occluded.position_validity == "occluded_or_unreliable" and occluded.contact_occluded
    assert all(item.position_x_forward_m is None and item.position_y_lateral_m is None for item in image_plane)


def test_non_finite_projection_is_rejected_even_with_a_validity_flag(profiles, monkeypatch):
    bad_projection = ProjectionResult(float("nan"), 1.0, 0.0, True, "ok", 0.1, 20.0, None)
    monkeypatch.setattr("src.fusion.localization.project_pixel_to_ground", lambda *_args, **_kwargs: bad_projection)
    profile = profiles[SYNTHETIC]
    result = SpatialLocalizer().localize_object(_ground_detection(profile), profile, IMAGE_HW)
    assert result.position_validity == "invalid_projection" and result.is_image_plane_only
    assert result.position_x_forward_m is None and result.position_y_lateral_m is None
    assert "non_finite_projection" in result.uncertainty_reasons


def test_freshness_inflates_metric_uncertainty_for_predicted_tracks(profiles):
    profile = profiles[SYNTHETIC]
    bbox = _ground_detection(profile).bbox.as_tuple()
    localizer = SpatialLocalizer()
    fresh = localizer.localize_object(_track(4, "car", bbox), profile, IMAGE_HW, frame_id=12, timestamp=2.0)
    previous = localizer.localize_object(_track(4, "car", bbox, predicted=True), profile, IMAGE_HW, frame_id=14, timestamp=2.4)
    assert previous.observation_status == "predicted" and previous.source_frame_id == 12
    assert previous.freshness["frame_lag"] == 2 and previous.freshness["is_stale"]
    assert previous.freshness["age_sec"] == pytest.approx(0.4)
    assert previous.uncertainty.sigma_x_m > fresh.uncertainty.sigma_x_m
    assert "stale_input" in previous.uncertainty_reasons


def test_unreliable_uncertainty_withholds_metric_coordinates(profiles):
    profile = profiles[SYNTHETIC]
    localizer = SpatialLocalizer(LocalizationConfig(uncertainty_config=UncertaintyConfig(max_reliable_sigma_x_m=0.1)))
    result = localizer.localize_object(_ground_detection(profile), profile, IMAGE_HW)
    assert result.position_validity == "occluded_or_unreliable" and result.position_x_forward_m is None
    assert "uncertainty_exceeds_threshold" in result.uncertainty_reasons
    assert result.covariance_or_error_bounds["bound_x_m"] > 0


def _rider_pair(vehicle="bicycle", *, borderline=False):
    rider_box = (161, 94, 201, 201) if borderline else (120, 90, 160, 178)
    return [_track(11, "person", rider_box, depth=_depth(2.35)), _track(24, vehicle, (100, 130, 180, 190), depth=_depth(2.4))]


@pytest.mark.parametrize("vehicle, status", [
    ("bicycle", RiderAssociationStatus.CYCLIST), ("motorcycle", RiderAssociationStatus.MOTORCYCLIST),
])
def test_true_rider_merges_with_union_box_and_original_provenance(vehicle, status):
    rider, bike = _rider_pair(vehicle)
    (entity,) = RiderAssociator().associate([bike, rider], frame_id=12)
    assert entity.status == status and entity.canonical_class == status.value
    assert entity.bbox.as_tuple() == (100, 90, 180, 190)
    assert entity.rider_track_id == 11 and entity.vehicle_track_id == 24
    assert entity.rider_index == 1 and entity.vehicle_index == 0
    assert entity.original_classes == ["person", vehicle] and entity.original_track_ids == [11, 24]
    assert entity.observation_status == "observed" and entity.relative_depth is bike.relative_depth
    assert json.loads(json.dumps(entity.to_dict(), allow_nan=False))["status"] == status.value


def test_adjacent_pedestrian_and_two_wheelers_remain_unassociated():
    _, bike = _rider_pair()
    pedestrian = _track(31, "person", (40, 90, 81, 180))
    motorcycle = _track(32, "motorcycle", (235, 130, 291, 193))
    unrelated = _track(33, "car", (115, 129, 200, 190))
    entities = RiderAssociator().associate([pedestrian, bike, unrelated, motorcycle])
    assert [entity.status.value for entity in entities] == [
        "unassociated_person", "unassociated_bicycle", "unassociated_motorcycle",
    ]
    assert [entity.bbox for entity in entities] == [pedestrian.bbox, bike.bbox, motorcycle.bbox]


def test_background_pedestrian_is_rejected_by_relative_depth_even_with_2d_overlap():
    rider, bike = _rider_pair()
    inputs = [replace(rider, relative_depth=_depth(1)), replace(bike, relative_depth=_depth(9))]
    entities = RiderAssociator().associate(inputs, depth_span=12.0)
    assert [entity.status.value for entity in entities] == ["unassociated_person", "unassociated_bicycle"]
    assert all(entity.reason == "relative_depth_mismatch" for entity in entities)
    assert RiderAssociator().associate(inputs, depth_span=40.0)[0].status == RiderAssociationStatus.CYCLIST


def test_stale_depth_does_not_veto_geometrically_compatible_riders():
    rider, bike = _rider_pair()
    rider = replace(rider, relative_depth=_depth(0.1, ValidityStatus.STALE))
    (entity,) = RiderAssociator().associate([rider, bike])
    assert entity.status == RiderAssociationStatus.CYCLIST
    assert entity.relative_depth is bike.relative_depth


def test_vertical_geometry_rejects_a_centered_person_with_feet_far_below_the_bike():
    _, bike = _rider_pair()
    pedestrian = _track(11, "person", (121, 95, 162, 222))
    single_rider, single_bike = RiderAssociator().associate([pedestrian, bike])
    assert single_rider.status == RiderAssociationStatus.UNASSOCIATED_PERSON
    assert single_bike.status == RiderAssociationStatus.UNASSOCIATED_BICYCLE
    assert single_rider.reason == "implausible_rider_vertical_geometry"


def test_rider_association_handles_detection_depths_without_track_ids():
    rider, bike = _rider_pair()
    inputs = [_detection(item.canonical_class, item.bbox.as_tuple()) for item in (rider, bike)]
    (entity,) = RiderAssociator().associate(inputs, object_depths={"det:0": _depth(2.0), "det:1": _depth(2.1)})
    assert entity.status == RiderAssociationStatus.CYCLIST and not entity.original_track_ids
    assert entity.rider_track_id is None and entity.vehicle_track_id is None
    assert entity.rider_index == 0 and entity.vehicle_index == 1


def test_borderline_pair_retains_both_original_boxes_and_is_explicitly_ambiguous():
    pair = _rider_pair(borderline=True)
    entities = RiderAssociator().associate(pair)
    assert len(entities) == 2
    assert all(entity.status == RiderAssociationStatus.AMBIGUOUS_ASSOCIATION for entity in entities)
    assert [entity.bbox for entity in entities] == [item.bbox for item in pair]
    assert all(0.25 <= entity.association_confidence < 0.45 for entity in entities)


def test_assignment_is_globally_optimal_and_does_not_reuse_a_member():
    riders = [_track(21, "person", (142, 90, 182, 178)), _track(22, "person", (110, 92, 140, 175), confidence=0.75)]
    bikes = [_track(41, "bicycle", (100, 130, 180, 190)), _track(42, "bicycle", (163, 130, 243, 190))]
    entities = RiderAssociator().associate([*riders, *bikes])
    assert all(entity.status == RiderAssociationStatus.CYCLIST for entity in entities)
    assert [(entity.rider_track_id, entity.vehicle_track_id) for entity in entities] == [(21, 42), (22, 41)]


@pytest.mark.parametrize("history_change", ["reset", "switch", "expire"])
def test_recent_cooccurrence_bonus_and_history_boundaries(history_change):
    associator = RiderAssociator()
    associator.associate(_rider_pair(), frame_id=12)
    continued = associator.associate(_rider_pair(borderline=True), frame_id=13)
    assert len(continued) == 1 and continued[0].status == RiderAssociationStatus.CYCLIST
    assert continued[0].reason == "geometry_and_recent_cooccurrence"
    stream_id, frame_id = STREAM, 14
    if history_change == "reset":
        associator.reset(STREAM)
    elif history_change == "switch":
        stream_id = "another-video"
    else:
        frame_id = 24
    unresolved = associator.associate(_rider_pair(borderline=True), stream_id=stream_id, frame_id=frame_id)
    assert len(unresolved) == 2
    assert all(entity.status == RiderAssociationStatus.AMBIGUOUS_ASSOCIATION for entity in unresolved)


def test_predicted_pairs_do_not_create_or_refresh_history():
    rider, bike = _rider_pair()
    predicted = [replace(rider, observation_status=ObservationStatus.PREDICTED), bike]
    associator = RiderAssociator()
    assert len(associator.associate(predicted, frame_id=12)) == 2
    associator.associate([rider, bike], frame_id=13)
    (continued,) = associator.associate(predicted, frame_id=23)
    assert continued.status == RiderAssociationStatus.CYCLIST and continued.observation_status == "predicted"
    assert len(associator.associate(predicted, frame_id=24)) == 2


def test_associated_composite_reaches_localization_with_original_member_ids(profiles):
    (entity,) = RiderAssociator().associate(_rider_pair())
    spatial, image_plane = SpatialLocalizer().localize_batch([entity], profiles[SYNTHETIC], IMAGE_HW,
                                                            frame_id=12, timestamp=2.0)
    assert not image_plane and len(spatial) == 1
    result = spatial[0]
    assert result.object_id == entity.entity_id and result.canonical_class == "cyclist"
    assert result.position_validity == "metric_valid" and result.source_track_id is None
    assert result.composite_member_track_ids == [11, 24]
    assert result.relative_depth["relative_depth"] == 2.4
