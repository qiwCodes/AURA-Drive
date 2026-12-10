"""Causal spatial fusion of Phase 02 perception for offline research and simulation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields, replace
from functools import cached_property
from math import isfinite
from numbers import Integral, Real
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from src.contracts import (
    BEVSceneFrame,
    BEVScenePayload,
    BoundingBoxXYXY,
    ComponentFreshness,
    DegradedModeStatus,
    Detection,
    FramePacket,
    ObjectRelativeDepth,
    ObservationStatus,
    ObservedRoadRegion,
    PerceptionFrame,
    SceneUncertaintySummary,
    SpatialMode,
    SpatialObjectContract,
    TrackState,
    UnknownRegion,
    ValidityStatus,
    ValidProjectionRegion,
    spatial_object_from_localized,
)
from src.geometry import BEVGridSpec, CalibrationStatus, CameraProfile, IPMTransformer, RigidTransform

from .ego_mask import EgoMaskConfig, EgoMaskEvaluator, compute_ego_excluded_depth_normalization
from .ego_motion import EgoMotionDelta, UnavailableEgoMotionProvider, warp_bev_points_2d
from .lane_geometry import LaneReconstructionConfig, LaneReconstructionResult, LaneReconstructor, LaneTopologyStatus
from .localization import LocalizationConfig, LocalizedObject, SpatialLocalizer
from .rider_association import AssociatedEntity, RiderAssociationConfig, RiderAssociationStatus, RiderAssociator
from .temporal_bev import TemporalBEVConfig, TemporalBEVStabilizer


_COMPONENTS = ("segmentation", "detection", "tracking", "depth")
_USABLE = {ValidityStatus.VALID, ValidityStatus.STALE}
_FAULT = {ValidityStatus.INVALID, ValidityStatus.ERROR}
_HEALTH_ORDER = tuple(DegradedModeStatus)
_INPUT_ERRORS = (TypeError, ValueError, AttributeError, ArithmeticError, np.linalg.LinAlgError, cv2.error)
_COMPOSITES = {RiderAssociationStatus.CYCLIST, RiderAssociationStatus.MOTORCYCLIST}
_EGO_SCALARS = ("dt_sec", "dx_forward_m", "dy_lateral_m", "dz_up_m", "dyaw_rad", "dpitch_rad", "droll_rad",
                "speed_mps", "yaw_rate_rad_s", "image_flow_median_dx_px", "image_flow_median_dy_px")


@dataclass(frozen=True)
class SpatialFusionConfig:
    ego_mask: EgoMaskConfig = EgoMaskConfig()
    rider_association: RiderAssociationConfig = RiderAssociationConfig()
    localization: LocalizationConfig = LocalizationConfig()
    lane_reconstruction: LaneReconstructionConfig = LaneReconstructionConfig()
    temporal_bev: TemporalBEVConfig = TemporalBEVConfig()
    allow_non_metric_fitting: bool = True
    allow_non_metric_stabilization: bool = True
    min_horizon_margin_px: float = 12.0
    max_reliable_x_m: float = 40.0
    history_max_points: int = 12
    history_max_age_sec: float = 0.5

    def __post_init__(self) -> None:
        if (not isinstance(self.history_max_points, Integral) or isinstance(self.history_max_points, bool)
                or self.history_max_points < 1):
            raise ValueError("history_max_points must be a positive integer")
        for name in ("min_horizon_margin_px", "max_reliable_x_m", "history_max_age_sec"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0 or (name != "min_horizon_margin_px" and value == 0):
                raise ValueError(f"{name} must be finite and within its positive range")


@dataclass
class _CameraProjection:
    profile: CameraProfile
    mode: SpatialMode
    ipm: IPMTransformer | None
    valid_region: ValidProjectionRegion
    unknown_regions: list[UnknownRegion]
    warnings: list[str]
    intrinsics_rescaled: bool = False


@dataclass
class _ObjectTrail:
    points: np.ndarray
    last_observed_at: float


class _CameraSnapshot(CameraProfile):
    """Cache calibration validation for a camera snapshot owned by the active stream."""

    @cached_property
    def _validated_projection_error(self) -> str | None:
        return super()._projection_error()

    def _projection_error(self) -> str | None:
        return self._validated_projection_error


def _valid_source(frame_id: object, timestamp: object) -> bool:
    return (isinstance(frame_id, Integral) and not isinstance(frame_id, bool) and frame_id >= 0
            and isinstance(timestamp, Real) and not isinstance(timestamp, bool) and isfinite(timestamp) and timestamp >= 0)


def _frame_resolution(packet: FramePacket) -> tuple[int, int] | None:
    shape, image = packet.original_image_shape, packet.image_rgb
    if (not isinstance(shape, tuple) or len(shape) != 3 or shape[2] != 3
            or any(not isinstance(size, Integral) or isinstance(size, bool) or size <= 0 for size in shape[:2])):
        return None
    if image is not None and (not isinstance(image, np.ndarray) or image.shape != shape or image.dtype != np.uint8):
        return None
    return shape[:2]


def _component_freshness(
    frame: PerceptionFrame, frame_id: int, timestamp: float,
) -> dict[str, ComponentFreshness]:
    freshness = dict(frame.freshness)
    for name in _COMPONENTS:
        result, reported = getattr(frame, name), freshness.get(name)
        source = result if result is not None else reported
        default = ValidityStatus.MISSING if source is None else ValidityStatus.INVALID
        try:
            status = ValidityStatus(getattr(source, "validity_status", default))
            if reported is not None and reported.validity_status not in _USABLE and status not in _FAULT:
                status = ValidityStatus(reported.validity_status)
        except (TypeError, ValueError):
            status = ValidityStatus.INVALID
        source_id = getattr(source, "source_frame_id", None)
        source_time = getattr(source, "source_timestamp", None)
        reported_stale = reported is not None and (reported.is_stale or reported.validity_status == ValidityStatus.STALE)
        if reported_stale and _valid_source(reported.source_frame_id, reported.source_timestamp):
            source_id, source_time = reported.source_frame_id, reported.source_timestamp
        lag = age = None
        if _valid_source(source_id, source_time) and source_id <= frame_id and source_time <= timestamp:
            lag, age = frame_id - source_id, timestamp - source_time
        else:
            source_id = source_time = None
            if status in _USABLE:
                status = ValidityStatus.INVALID
        if result is None and status in _USABLE:
            status = ValidityStatus.MISSING
        stale = status == ValidityStatus.STALE or bool((lag or 0) > 0 or (age or 0) > 0) or reported_stale
        if status == ValidityStatus.VALID and stale:
            status = ValidityStatus.STALE
        freshness[name] = ComponentFreshness(name, source_id, source_time, lag, age, stale, status)
    return freshness


def _invalidate(freshness: dict[str, ComponentFreshness], name: str) -> None:
    freshness[name] = replace(freshness[name], validity_status=ValidityStatus.INVALID)


def _segmentation_mask(
    frame: PerceptionFrame, image_hw: tuple[int, int], freshness: dict[str, ComponentFreshness], warnings: list[str],
) -> np.ndarray | None:
    if freshness["segmentation"].validity_status != ValidityStatus.VALID:
        return None
    mask = getattr(frame.segmentation, "class_mask", None)
    if not isinstance(mask, np.ndarray) or mask.shape != image_hw or mask.dtype.kind not in "iu":
        _invalidate(freshness, "segmentation")
        warnings.append("Segmentation class mask requires integer labels at the frame resolution.")
        return None
    return mask


def _depth_metadata(
    frame: PerceptionFrame, exclusion: np.ndarray, freshness: dict[str, ComponentFreshness], warnings: list[str],
) -> dict[str, float | None] | None:
    if freshness["depth"].validity_status not in _USABLE:
        return None
    depth = getattr(frame.depth, "relative_depth_map", None)
    if not isinstance(depth, np.ndarray) or depth.shape != exclusion.shape or depth.dtype.kind not in "fiu":
        _invalidate(freshness, "depth")
        warnings.append("Relative depth requires a numeric map at the frame resolution.")
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        stats = compute_ego_excluded_depth_normalization(depth, exclusion)
    eligible_ratio = np.count_nonzero(~exclusion) / depth.size
    if stats["finite_ratio"] < eligible_ratio:
        _invalidate(freshness, "depth")
        warnings.append("Non-finite relative depth pixels were excluded from display normalization.")
    if eligible_ratio and not all(isfinite(stats[name]) for name in ("p_low", "median", "p_high")):
        _invalidate(freshness, "depth")
    return {name: value if isfinite(value) else None for name, value in stats.items()}


def _is_valid_observation(item: Detection | TrackState, stream_id: str, frame_id: int, timestamp: float) -> bool:
    if isinstance(item, TrackState):
        if (item.stream_id != stream_id or not isinstance(item.track_id, Integral)
                or item.observation_status not in (ObservationStatus.OBSERVED, ObservationStatus.PREDICTED)):
            return False
        source_id, source_time, confidence = item.last_seen_frame_id, item.last_seen_timestamp, item.detection_confidence
    elif isinstance(item, Detection):
        source_id, source_time, confidence = item.frame_id, item.timestamp, item.confidence
    else:
        return False
    box = item.bbox
    return (_valid_source(source_id, source_time) and source_id <= frame_id and source_time <= timestamp
            and isinstance(confidence, Real) and 0 <= confidence <= 1 and isinstance(item.canonical_class, str)
            and isinstance(box, BoundingBoxXYXY) and isfinite(box.width) and isfinite(box.height))


def _active_items(
    frame: PerceptionFrame, stream_id: str, frame_id: int, timestamp: float,
    freshness: dict[str, ComponentFreshness], warnings: list[str],
) -> tuple[str, list[tuple[int, Detection | TrackState]]]:
    for name in ("tracking", "detection"):
        status = freshness[name].validity_status
        if status not in _USABLE or (name == "tracking" and status != ValidityStatus.VALID):
            continue
        result = getattr(frame, name)
        items = getattr(result, "active_tracks" if name == "tracking" else "detections", None)
        expected = TrackState if name == "tracking" else Detection
        if not isinstance(items, (list, tuple)) or (name == "tracking" and result.stream_id != stream_id):
            _invalidate(freshness, name)
            warnings.append(f"{name} observations do not match the active stream or item list contract.")
            continue
        kept = []
        track_ids: set[int] = set()
        for index, item in enumerate(items):
            if not isinstance(item, expected) or not _is_valid_observation(item, stream_id, frame_id, timestamp):
                continue
            if isinstance(item, TrackState):
                if item.track_id in track_ids:
                    continue
                track_ids.add(item.track_id)
            kept.append((index, item))
        if len(kept) != len(items):
            _invalidate(freshness, name)
            warnings.append(f"{name}: discarded {len(items) - len(kept)} invalid or duplicate observations.")
            if not kept:
                continue
        return name, kept
    return "detection", []


def _item_id(index: int, item: Detection | TrackState) -> str:
    return f"track:{item.track_id}" if isinstance(item, TrackState) else f"det:{index}"


def _object_depth(
    depth: ObjectRelativeDepth | None, frame_id: int, timestamp: float, status: ValidityStatus,
) -> ObjectRelativeDepth | None:
    if depth is None or status in _FAULT or not isinstance(depth, ObjectRelativeDepth):
        return None
    if (not _valid_source(depth.depth_frame_id, depth.depth_timestamp)
            or depth.depth_frame_id > frame_id or depth.depth_timestamp > timestamp):
        return None
    if depth.relative_depth is not None and (not isinstance(depth.relative_depth, Real) or not isfinite(depth.relative_depth)):
        return replace(depth, relative_depth=None, validity_status=ValidityStatus.INVALID)
    if depth.validity_status == ValidityStatus.VALID and (
        status == ValidityStatus.STALE or depth.depth_frame_id < frame_id or depth.depth_timestamp < timestamp
    ):
        return replace(depth, validity_status=ValidityStatus.STALE)
    return depth


def _polygons(mask: np.ndarray, grid: BEVGridSpec) -> list[list[list[float]]]:
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for index, contour in enumerate(contours):
        # A single ring cannot encode holes in an observation or unknown region.
        area = cv2.contourArea(contour)
        if area > 0 and hierarchy[0, index, 2] < 0 and hierarchy[0, index, 3] < 0:
            col, row = contour[:, 0].T
            x, y = grid.bev_rc_to_vehicle_xy(row, col)
            polygons.append((area, np.column_stack((x, y)).tolist()))
    return [polygon for _, polygon in sorted(polygons, key=lambda item: item[0], reverse=True)]


def _projection_regions(
    ipm: IPMTransformer, is_metric: bool, max_reliable_x_m: float | None,
) -> tuple[ValidProjectionRegion, list[UnknownRegion]]:
    grid, valid = ipm.grid_spec, ipm.valid_bev_mask
    bounds = {name: float(getattr(grid, name)) for name in ("x_min_m", "x_max_m", "y_min_m", "y_max_m")} if is_metric else None
    fov = [list(point) for point in ipm.compute_bev_fov_polygon()]
    region = ValidProjectionRegion(bool(valid.any()), is_metric, max_reliable_x_m, bounds, fov, float(valid.mean()))

    unknown = []
    if not valid.all():
        # Left and right of the visible row spans, plus wholly unseen rows.
        seen = valid.any(axis=1)[:, None]
        cols = np.arange(grid.width_px)
        masks = (seen & (cols < valid.argmax(axis=1)[:, None]),
                 seen & (cols >= grid.width_px - valid[:, ::-1].argmax(axis=1)[:, None]),
                 np.broadcast_to(~seen, valid.shape))
        polygons = [polygon for mask in masks for polygon in _polygons(mask, grid)]
        for polygon in polygons or [[]]:
            unknown.append(UnknownRegion("outside_camera_fov", "Ground projection has no camera support here.",
                                         polygon, "outside_valid_projection"))
    if max_reliable_x_m is not None and max_reliable_x_m < grid.x_max_m:
        x_min = max(max_reliable_x_m, grid.x_min_m)
        polygon = [[x_min, grid.y_min_m], [grid.x_max_m, grid.y_min_m],
                   [grid.x_max_m, grid.y_max_m], [x_min, grid.y_max_m]]
        unknown.append(UnknownRegion("beyond_reliable_range", "Ground projection exceeds the forward reliability limit.",
                                     polygon, "beyond_max_reliable_x_m"))
    return region, unknown


def _ego_motion(
    ego_motion: EgoMotionDelta | None, warnings: list[str],
) -> tuple[EgoMotionDelta, dict[str, Any]]:
    if isinstance(ego_motion, EgoMotionDelta):
        transform = ego_motion.T_curr_from_prev_vehicle
        if transform is None or isinstance(transform, RigidTransform):
            data = ego_motion.to_dict()
            matrix = data["T_curr_from_prev_vehicle"]
            if (all(data[name] is None or (isinstance(data[name], Real) and isfinite(data[name])) for name in _EGO_SCALARS)
                    and (matrix is None or np.isfinite(matrix).all())):
                warnings.extend(ego_motion.warnings)
                return ego_motion, data
    if ego_motion is not None:
        warnings.append("Non-finite or invalid ego motion was discarded.")
    unavailable = UnavailableEgoMotionProvider().get_delta()
    return unavailable, unavailable.to_dict()


class SpatialSceneFuser:
    """Fuse ordered PerceptionFrame v2.0.0 inputs for one active stream."""

    def __init__(self, config: SpatialFusionConfig | None = None, grid_spec: BEVGridSpec | None = None) -> None:
        self.config = SpatialFusionConfig() if config is None else config
        self.grid_spec = BEVGridSpec() if grid_spec is None else grid_spec
        cfg = self.config
        self._ego_mask = EgoMaskEvaluator(cfg.ego_mask)
        self._rider = RiderAssociator(cfg.rider_association)
        self._localizer = SpatialLocalizer(cfg.localization)
        self._lanes = LaneReconstructor(config=replace(cfg.lane_reconstruction,
                                                       allow_non_metric_fitting=cfg.allow_non_metric_fitting))
        self._temporal = TemporalBEVStabilizer(replace(cfg.temporal_bev,
                                                        allow_non_metric_stabilization=cfg.allow_non_metric_stabilization))
        self.reset_stream()

    def reset_stream(self, stream_id: str | None = None) -> None:
        """Clear all per-stream and camera state, including cached IPM tables."""
        self._stream_id = stream_id
        self._camera_key = None
        self._projection: _CameraProjection | None = None
        self._lane_evidence: tuple[np.ndarray, LaneReconstructionResult] | None = None
        self._last_frame: tuple[int, float] | None = None
        self._trails: dict[str, _ObjectTrail] = {}
        self._ego_mask.reset(stream_id)
        self._rider.reset(stream_id)
        self._temporal.reset(stream_id)

    def _resolve_camera(
        self, camera: CameraProfile, image_hw: tuple[int, int] | None, usable: bool,
    ) -> _CameraProjection:
        warnings = []
        status = camera.calibration_status
        if usable and image_hw is not None:
            try:
                mode = SpatialMode.IMAGE_PLANE_ONLY
                if camera.is_metric_valid:
                    mode = SpatialMode.METRIC_ESTIMATED
                elif status == CalibrationStatus.ESTIMATED and camera.is_projectable:
                    mode = SpatialMode.NON_METRIC
                if mode != SpatialMode.IMAGE_PLANE_ONLY:
                    image_wh = image_hw[::-1]
                    rescaled = camera.native_resolution_wh != image_wh
                    if rescaled:
                        camera = camera.for_image_resolution(*image_wh)
                        warnings.append("Camera intrinsics rescaled to frame resolution assuming a full-frame resize.")
                    metric = mode == SpatialMode.METRIC_ESTIMATED
                    if not metric:
                        warnings.append("Estimated camera calibration supports nominal, non-metric BEV visualization only.")
                    if not metric and camera.spatial_mode_capability != "non_metric":
                        camera = replace(camera, spatial_mode_capability="non_metric")
                    camera = _CameraSnapshot(**{field.name: getattr(camera, field.name) for field in fields(CameraProfile)})
                    ipm = IPMTransformer(camera, self.grid_spec, min_horizon_margin_px=self.config.min_horizon_margin_px)
                    limit = None
                    if metric:
                        configured = (camera.validity_range_m or {}).get("max_reliable_x_m", self.config.max_reliable_x_m)
                        if not isfinite(configured) or configured <= 0:
                            raise ValueError("forward reliability limit must be finite and positive")
                        limit = min(float(configured), self.config.max_reliable_x_m)
                    region, unknown = _projection_regions(ipm, metric, limit)
                    if not region.available:
                        warnings.append("The configured BEV grid has no valid ground projection samples.")
                    return _CameraProjection(camera, mode, ipm, region, unknown, warnings, rescaled)
            except _INPUT_ERRORS as exc:
                warnings.append(f"Camera projection failed: {exc}")
        status = CalibrationStatus.MISSING if status == CalibrationStatus.MISSING else CalibrationStatus.INVALID
        fallback = CameraProfile(camera.camera_id, status, has_visible_ego_hood=usable and camera.has_visible_ego_hood,
                                 ego_hood_roi_norm=camera.ego_hood_roi_norm)
        warnings.append(f"Camera calibration {status.value} for this frame. Spatial scene is image-plane only.")
        region = ValidProjectionRegion(False, False, None, None, [], 0.0)
        return _CameraProjection(fallback, SpatialMode.IMAGE_PLANE_ONLY, None, region, [], warnings)

    def _reconstruct(
        self, projection: _CameraProjection, segmentation: np.ndarray | None, ego_mask: np.ndarray | None,
    ) -> LaneReconstructionResult:
        ipm = projection.ipm
        metric = projection.mode == SpatialMode.METRIC_ESTIMATED
        if ipm is None or segmentation is None:
            return LaneReconstructionResult(LaneTopologyStatus.UNKNOWN, metric, [], 0, None, None)
        projected, valid = ipm.warp_mask_to_bev(segmentation, valid_image_mask=None if ego_mask is None else ~ego_mask)
        limit = projection.valid_region.max_reliable_x_m
        if limit is not None and limit < self.grid_spec.x_max_m:
            x, _ = self.grid_spec.bev_rc_to_vehicle_xy(np.arange(self.grid_spec.height_px), 0)
            valid &= x[:, None] <= limit
        valid &= projected != 255
        if not valid.any():
            return LaneReconstructionResult(LaneTopologyStatus.UNKNOWN, metric, [], 0, None, None,
                                            ["No eligible semantic pixels projected into the BEV grid."])
        # Reuse a deterministic fit only when the current valid BEV evidence is identical.
        projected[~valid] = 255
        if self._lane_evidence is not None and np.array_equal(projected, self._lane_evidence[0]):
            return self._lane_evidence[1]
        result = self._lanes.reconstruct_bev(projected, self.grid_spec, is_metric=metric)
        self._lane_evidence = projected, result
        return result

    def _associate(
        self, frame: PerceptionFrame, entries: list[tuple[int, Detection | TrackState]],
        stream_id: str, frame_id: int, timestamp: float, depth_status: ValidityStatus,
    ) -> list[tuple[int, Detection | TrackState | AssociatedEntity, ObjectRelativeDepth | None]]:
        depths = {}
        items = []
        for index, (source_index, item) in enumerate(entries):
            fallback = item.relative_depth if isinstance(item, TrackState) else None
            depth = _object_depth(frame.object_depths.get(_item_id(source_index, item), fallback), frame_id, timestamp, depth_status)
            if isinstance(item, TrackState) and item.relative_depth is not depth:
                item = replace(item, relative_depth=depth)
            depths[_item_id(index, item)] = depth
            items.append(item)
        entities = self._rider.associate(items, stream_id=stream_id, frame_id=frame_id, object_depths=depths)
        merged = {}
        covered = set()
        for entity in entities:
            if entity.status not in _COMPOSITES:
                continue
            rider, vehicle = entity.rider_index, entity.vehicle_index
            member_ids = [_item_id(*entries[index]) for index in (rider, vehicle)]
            merged[min(rider, vehicle)] = replace(entity, entity_id=f"{entity.canonical_class}:{'+'.join(member_ids)}")
            covered.update((rider, vehicle))
        associated = []
        for index, item in enumerate(items):
            if index in merged:
                entity = merged[index]
                associated.append((entries[index][0], entity, entity.relative_depth))
            elif index not in covered:
                associated.append((entries[index][0], item, depths[_item_id(index, item)]))
        return associated

    def _advance_trails(self, timestamp: float, motion: EgoMotionDelta, warnings: list[str]) -> None:
        self._trails = {key: trail for key, trail in self._trails.items()
                        if timestamp - trail.last_observed_at <= self.config.history_max_age_sec}
        if motion.can_warp_bev:
            for key, trail in list(self._trails.items()):
                with np.errstate(over="ignore", invalid="ignore"):
                    points = warp_bev_points_2d(trail.points, motion)
                if np.isfinite(points).all():
                    trail.points = points
                else:
                    del self._trails[key]
                    warnings.append("A non-finite warped object trail was discarded.")
        elif self._trails:
            warnings.append("Object BEV trails held because ego motion is unavailable.")

    def _trail_points(self, loc: LocalizedObject, timestamp: float) -> np.ndarray | None:
        if loc.is_image_plane_only or (loc.source_track_id is None and not loc.composite_member_track_ids):
            return None
        trail = self._trails.get(loc.object_id)
        if not loc.freshness["is_stale"]:
            xy = ((loc.position_x_forward_m, loc.position_y_lateral_m) if loc.position_x_forward_m is not None
                  else (loc.non_metric_bev_x, loc.non_metric_bev_y))
            point = np.asarray([xy], dtype=np.float64)
            points = point if trail is None else np.vstack((trail.points, point))[-self.config.history_max_points:]
            trail = self._trails[loc.object_id] = _ObjectTrail(points, timestamp)
        return None if trail is None else trail.points

    def _localize_objects(
        self, associated: list[tuple[int, Detection | TrackState | AssociatedEntity, ObjectRelativeDepth | None]],
        projection: _CameraProjection, image_hw: tuple[int, int] | None, segmentation: np.ndarray | None,
        ego_mask: np.ndarray | None, frame_id: int, timestamp: float, source: ComponentFreshness, warnings: list[str],
    ) -> tuple[list[SpatialObjectContract], list[SpatialObjectContract], bool]:
        spatial: list[SpatialObjectContract] = []
        image_only: list[SpatialObjectContract] = []
        failed = False
        if image_hw is None:
            return spatial, image_only, failed
        limit = projection.valid_region.max_reliable_x_m
        for index, item, depth in associated:
            try:
                loc = self._localizer.localize_object(
                    item, projection.profile, image_hw, seg_mask=segmentation, ego_mask=ego_mask,
                    source_detection_index=index, relative_depth=depth, frame_id=frame_id, timestamp=timestamp,
                )
            except _INPUT_ERRORS as exc:
                failed = True
                warnings.append(f"Object localization failed for {item.canonical_class}: {exc}")
                fallback = CameraProfile(projection.profile.camera_id, CalibrationStatus.INVALID)
                loc = self._localizer.localize_object(item, fallback, image_hw, source_detection_index=index,
                                                      relative_depth=depth, frame_id=frame_id, timestamp=timestamp)
            if source.is_stale:
                loc.freshness["is_stale"] = True
                loc.uncertainty_reasons.append(f"stale_{source.component}")
                if isinstance(item, AssociatedEntity) and source.source_frame_id is not None and source.source_timestamp is not None:
                    loc.source_frame_id, loc.source_timestamp = source.source_frame_id, source.source_timestamp
                    loc.freshness.update(source_frame_id=source.source_frame_id, source_timestamp=source.source_timestamp,
                                         frame_lag=source.frame_lag, age_sec=source.age_sec)
            if loc.position_x_forward_m is not None and limit is not None and loc.position_x_forward_m > limit:
                loc = replace(loc, position_x_forward_m=None, position_y_lateral_m=None, is_image_plane_only=True,
                              position_validity="beyond_reliable_range", footprint_type="image_plane_only",
                              estimated_footprint_lwh_m=None, uncertainty_reasons=[*loc.uncertainty_reasons, "beyond_reliable_range"])
            contract = spatial_object_from_localized(loc, self._trail_points(loc, timestamp))
            (image_only if contract.is_image_plane_only else spatial).append(contract)
        return spatial, image_only, failed

    def fuse(
        self, perception_frame: PerceptionFrame, camera_profile: CameraProfile, ego_motion: EgoMotionDelta | None = None,
    ) -> tuple[BEVSceneFrame, BEVScenePayload]:
        started = stage_started = perf_counter()
        timing: dict[str, float] = {}

        def mark(stage: str) -> None:
            nonlocal stage_started
            now = perf_counter()
            timing[f"{stage}_ms"] = (now - stage_started) * 1000
            stage_started = now

        frame, packet = perception_frame, perception_frame.frame_packet
        warnings = list(frame.warnings)
        stream = packet.stream_id if isinstance(packet.stream_id, str) and packet.stream_id else "unknown"
        valid_source = _valid_source(packet.frame_id, packet.source_timestamp) and stream == packet.stream_id
        frame_id, timestamp = (packet.frame_id, packet.source_timestamp) if valid_source else (0, 0.0)
        image_hw = _frame_resolution(packet)
        if image_hw is None or not valid_source:
            warnings.append("Frame source metadata or image resolution is invalid.")
        usable_camera = image_hw is not None and valid_source
        try:
            camera_key = camera_profile.to_dict(), camera_profile.intrinsics
        except _INPUT_ERRORS as exc:
            camera_key = camera_profile.camera_id
            usable_camera = False
            warnings.append(f"Invalid camera profile metadata: {exc}")
        mark("input_validation")

        key = camera_key, image_hw, usable_camera, self.grid_spec
        discontinuous = self._last_frame is not None and (
            frame_id <= self._last_frame[0] or timestamp <= self._last_frame[1]
            or timestamp - self._last_frame[1] > 2 * self.config.temporal_bev.max_stale_seconds
        )
        if stream != self._stream_id or key != self._camera_key or discontinuous:
            if self._last_frame is not None:
                warnings.append("Fusion state reset after a stream, camera, grid, resolution, or frame discontinuity.")
            self.reset_stream(stream)
            self._camera_key = key
        mark("stream_reset")
        if self._projection is None:
            self._projection = self._resolve_camera(camera_profile, image_hw, usable_camera)
        projection = self._projection
        warnings.extend(projection.warnings)
        mark("spatial_mode")

        motion, motion_metadata = _ego_motion(ego_motion, warnings)
        freshness = _component_freshness(frame, frame_id, timestamp)
        if not valid_source or image_hw is None:
            for component in _COMPONENTS:
                _invalidate(freshness, component)
        segmentation = verified_ego = depth_exclusion = depth_meta = None
        source, kept, suppressed = "detection", [], []
        if image_hw is not None:
            segmentation = _segmentation_mask(frame, image_hw, freshness, warnings)
            source, entries = _active_items(frame, stream, frame_id, timestamp, freshness, warnings)
            ego = self._ego_mask.evaluate([item for _, item in entries], projection.profile, image_hw,
                                          seg_mask=segmentation, stream_id=stream)
            warnings.extend(ego.uncertainty_notes)
            verified_ego, depth_exclusion = ego.verified_ego_mask, ego.depth_viz_exclusion_mask
            for index in ego.suppressed_indices:
                decision = ego.decisions[index].to_dict()
                decision["item_id"] = _item_id(*entries[index])
                suppressed.append(decision)
            kept = [entries[index] for index in ego.kept_indices]
            depth_meta = _depth_metadata(frame, depth_exclusion, freshness, warnings)
        mark("ego_mask")

        associated = self._associate(frame, kept, stream, frame_id, timestamp, freshness["depth"].validity_status)
        mark("rider_association")
        self._advance_trails(timestamp, motion, warnings)
        spatial, image_only, localization_failed = self._localize_objects(
            associated, projection, image_hw, segmentation, verified_ego, frame_id, timestamp, freshness[source], warnings,
        )
        if localization_failed:
            _invalidate(freshness, source)
        mark("localization")

        try:
            lanes = self._reconstruct(projection, segmentation, verified_ego)
        except _INPUT_ERRORS as exc:
            _invalidate(freshness, "segmentation")
            warnings.append(f"BEV lane reconstruction unavailable: {exc}")
            lanes = self._reconstruct(projection, None, verified_ego)
        mark("lane_reconstruction")
        stabilized = self._temporal.update(stream, frame_id, timestamp, lanes, motion,
                                           self.grid_spec if projection.ipm is not None else None)
        if projection.ipm is not None:
            warnings.extend(stabilized.warnings)
        mark("temporal_bev")

        observed = ObservedRoadRegion(lanes.bev_road_mask is not None, lanes.is_metric)
        unknown = deepcopy(projection.unknown_regions)
        if lanes.bev_road_mask is not None:
            observed.bev_coverage_ratio = float(lanes.bev_road_mask.mean())
            if observed.bev_coverage_ratio:
                observed.polygon_xy = next(iter(_polygons(lanes.bev_road_mask, self.grid_spec)), None)
        elif projection.ipm is not None:
            unknown.append(UnknownRegion("semantic_road_unavailable", "Current semantic road evidence is unavailable.",
                                         deepcopy(projection.valid_region.fov_polygon_xy), "no_valid_segmentation"))
        mark("regions")

        status, uncertainty = self._health(
            frame, freshness, projection, spatial + image_only, warnings, road_available=observed.available,
            invalid_motion=ego_motion is not None and motion is not ego_motion,
        )
        payload = BEVScenePayload(lanes.bev_road_mask, lanes.bev_lane_mask, stabilized.stabilized_bev_lane_mask,
                                  verified_ego, depth_exclusion, depth_meta)
        scene = BEVSceneFrame(
            stream_id=stream, frame_id=frame_id, source_timestamp=timestamp, camera_profile_id=camera_profile.camera_id,
            calibration_status=projection.profile.calibration_status.value, spatial_mode=projection.mode,
            ego_pose=motion_metadata, ego_motion_source=motion.source.value, observed_road_region=observed,
            lane_boundaries=[lane.to_dict() for lane in stabilized.stabilized_lanes], lane_topology_status=lanes.topology_status.value,
            spatial_objects=spatial, image_plane_only_objects=image_only, suppressed_ego_detections=suppressed,
            unknown_regions=unknown, valid_projection_region=deepcopy(projection.valid_region), uncertainty=uncertainty,
            component_freshness=freshness, model_versions=frame.model_versions.copy(), timing=timing,
            warnings=list(dict.fromkeys(warnings)), degraded_mode_status=status, source_perception_schema_version=frame.schema_version,
        )
        self._last_frame = frame_id, timestamp
        mark("output")
        timing["total_ms"] = (perf_counter() - started) * 1000
        return scene, payload

    @staticmethod
    def _health(
        frame: PerceptionFrame, freshness: dict[str, ComponentFreshness], projection: _CameraProjection,
        objects: list[SpatialObjectContract], warnings: list[str], *, road_available: bool, invalid_motion: bool,
    ) -> tuple[DegradedModeStatus, SceneUncertaintySummary]:
        reasons = []
        statuses = set()
        for name in _COMPONENTS:
            status = freshness[name].validity_status
            statuses.add(status)
            if status != ValidityStatus.VALID:
                message = getattr(getattr(frame, name), "error_message", None)
                warnings.append(f"{name}: {status.value}" + (f" ({message})" if message else ""))
                reasons.append(f"{name}_{status.value}")
        mode = projection.mode
        if mode == SpatialMode.NON_METRIC:
            reasons.append("unmeasured_camera_extrinsics")
        if projection.intrinsics_rescaled:
            reasons.append("camera_intrinsics_rescaled")
        if invalid_motion:
            reasons.append("invalid_ego_motion")
        if not projection.valid_region.available:
            reasons.append("ground_projection_unavailable")
        elif not road_available:
            reasons.append("semantic_road_evidence_unavailable")
        if statuses & _FAULT and not statuses & _USABLE and not objects:
            health = DegradedModeStatus.FAILED
        elif statuses & _FAULT or not projection.valid_region.available or mode == SpatialMode.NON_METRIC:
            health = DegradedModeStatus.DEGRADED
        elif reasons:
            health = DegradedModeStatus.PARTIAL
        else:
            health = DegradedModeStatus.NOMINAL
        try:
            upstream_health = DegradedModeStatus(frame.degraded_mode_status)
        except (TypeError, ValueError):
            upstream_health = DegradedModeStatus.DEGRADED
            reasons.append("invalid_perception_health")
            warnings.append("Upstream perception reported an invalid degraded mode status.")
        health = max(health, upstream_health, key=_HEALTH_ORDER.index)
        high_count = sum(obj.position_validity in {"occluded_or_unreliable", "invalid_projection", "beyond_reliable_range"}
                         or (obj.covariance_or_error_bounds or {}).get("reliability_status") in {"unknown", "unreliable", "degraded"}
                         or obj.freshness["is_stale"] for obj in objects)
        if high_count:
            reasons.append("object_localization_uncertainty")
        if not projection.valid_region.available:
            reliability = "unknown"
        elif reasons or health != DegradedModeStatus.NOMINAL:
            reliability = "degraded"
        else:
            reliability = "reliable"
        uncertainty = SceneUncertaintySummary(
            reliability, deepcopy(projection.profile.calibration_uncertainty), high_count, reasons,
        )
        return health, uncertainty
