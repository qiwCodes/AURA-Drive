"""Ground-plane lane marking evidence for offline perception and simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from itertools import combinations
from math import isfinite
from numbers import Integral

import cv2
import numpy as np

from src.contracts.perception import SegmentationResult, ValidityStatus
from src.geometry import BEVGridSpec, IPMTransformer


class LaneEvidenceStatus(str, Enum):
    OBSERVED_SEGMENT = "observed_segment"
    FITTED_BOUNDARY = "fitted_boundary"
    TEMPORALLY_PREDICTED = "temporally_predicted"
    MISSING_OR_UNRESOLVED = "missing_or_unresolved"


class LaneTopologyStatus(str, Enum):
    STRUCTURED = "structured"
    AMBIGUOUS = "ambiguous"
    LOW_CONFIDENCE = "low_confidence"
    UNKNOWN = "unknown"


@dataclass
class LaneBoundaryEstimate:
    """A fitted marking over its supported longitudinal interval.

    Fit-quality fields describe the current observation. Visible range is the
    length of the supported x interval, which may contain gaps between dashes.
    """

    lane_id: str
    side: str
    evidence_status: LaneEvidenceStatus
    is_metric: bool
    poly_coeffs_y_of_x: list[float] | None
    poly_degree: int
    x_min_m: float
    x_max_m: float
    visible_range_m: float
    sampled_points_xy: list[tuple[float, float]]
    observed_segment_points_xy: list[tuple[float, float]]
    fit_residual_rmse_m: float | None
    inlier_ratio: float
    point_count: int
    is_dashed: bool
    confidence: float
    age_frames: int = 0
    staleness_sec: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["evidence_status"] = self.evidence_status.value
        result["sampled_points_xy"] = [list(point) for point in self.sampled_points_xy]
        result["observed_segment_points_xy"] = [list(point) for point in self.observed_segment_points_xy]
        return result


@dataclass
class LaneReconstructionResult:
    """Observed semantic rasters and the boundaries supported by lane pixels.

    The count and lane raster include all valid projected marking cells prior
    to removing speckles for fitting. The road raster represents semantic road
    observations only. Space occupancy is unresolved.
    """

    topology_status: LaneTopologyStatus
    is_metric: bool
    boundaries: list[LaneBoundaryEstimate]
    observed_marking_pixel_count: int
    bev_lane_mask: np.ndarray | None
    bev_road_mask: np.ndarray | None
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        for name in ("bev_lane_mask", "bev_road_mask"):
            mask = getattr(self, name)
            if mask is not None:
                if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.bool_:
                    raise ValueError(f"{name} must be a 2-D boolean array")
                view = mask.view()
                view.setflags(write=False)
                setattr(self, name, view)

    def to_dict(self) -> dict[str, object]:
        """Return JSON metadata with raster shape and dtype summaries."""
        def raster_info(mask: np.ndarray | None) -> dict[str, object] | None:
            return None if mask is None else {"shape": list(mask.shape), "dtype": str(mask.dtype)}

        return {
            "topology_status": self.topology_status.value,
            "is_metric": self.is_metric,
            "boundaries": [boundary.to_dict() for boundary in self.boundaries],
            "observed_marking_pixel_count": self.observed_marking_pixel_count,
            "bev_lane_mask": raster_info(self.bev_lane_mask),
            "bev_road_mask": raster_info(self.bev_road_mask),
            "warnings": self.warnings.copy(),
        }


@dataclass(frozen=True)
class LaneReconstructionConfig:
    lane_class_id: int = 1
    road_class_id: int = 0
    min_component_area_px: int = 35
    min_bev_points: int = 10
    min_x_span_m: float = 4.0
    poly_degree: int = 2
    ransac_iterations: int = 60
    ransac_inlier_threshold_m: float = 0.35
    max_fit_residual_m: float = 0.65
    lateral_cluster_merge_m: float = 1.25
    sample_step_m: float = 1.0
    use_skeleton: bool = True
    seed: int = 42
    allow_non_metric_fitting: bool = False

    def __post_init__(self) -> None:
        counts = (self.min_component_area_px, self.min_bev_points, self.ransac_iterations)
        if any(not isinstance(count, Integral) or isinstance(count, bool) or count <= 0 for count in counts):
            raise ValueError("lane component, point, and iteration counts must be positive integers")
        if self.poly_degree not in (1, 2) or self.min_bev_points < 2:
            raise ValueError("lane fitting requires degree 1 or 2 and at least two BEV points")
        labels = (self.lane_class_id, self.road_class_id)
        if any(not isinstance(label, Integral) or label < 0 or label == 255 for label in labels) or len(set(labels)) != 2:
            raise ValueError("lane and road labels must be distinct nonnegative integers distinct from 255")
        distances = (self.min_x_span_m, self.ransac_inlier_threshold_m, self.max_fit_residual_m,
                     self.lateral_cluster_merge_m, self.sample_step_m)
        if any(not isfinite(distance) or distance <= 0 for distance in distances):
            raise ValueError("lane fitting distances must be finite and positive")
        if not isinstance(self.seed, Integral) or self.seed < 0:
            raise ValueError("lane RANSAC seed must be a nonnegative integer")


@dataclass
class _Segment:
    points: np.ndarray  # Sorted by increasing x.
    start_y: float
    end_y: float
    start_slope: float
    end_slope: float
    branched: bool


@dataclass
class _Fit:
    coefficients: np.ndarray
    inliers: np.ndarray
    rmse_m: float


_MIN_QUADRATIC_SPAN_M = 10.0
_MAX_DASH_GAP_M = 12.0


def _sample_lane_xy(coefficients: list[float], x_min: float, x_max: float, step: float) -> list[tuple[float, float]]:
    xs = np.arange(x_min, x_max - 1e-9, step, dtype=np.float64)
    xs = np.append(xs, x_max)
    return list(zip(xs.tolist(), np.polyval(coefficients, xs).tolist(), strict=True))


def _lane_side(near_y: float) -> str:
    if abs(near_y) <= 0.25:
        return "center"
    return "left" if near_y > 0 else "right"


def _line_at_endpoint(points: np.ndarray, x: float) -> tuple[float, float]:
    dx = points[:, 0] - x
    mean_dx = dx.mean()
    centered = dx - mean_dx
    spread = centered @ centered
    y = points[:, 1]
    slope = float(centered @ y / spread) if spread > 0 else 0.0
    return float(y.mean() - slope * mean_dx), slope


def _extract_segments(mask: np.ndarray, grid: BEVGridSpec, config: LaneReconstructionConfig) -> tuple[list[_Segment], int]:
    if not mask.any():
        return [], 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= config.min_component_area_px
    keep[0] = False
    transverse = keep & (stats[:, cv2.CC_STAT_WIDTH] > 1.5 * stats[:, cv2.CC_STAT_HEIGHT])
    keep &= ~transverse
    selected = keep[labels]
    if config.use_skeleton:
        # Find each contiguous lane run along a row. Separate runs preserve
        # evidence from branches and crossings within a connected component.
        edges = np.diff(selected.view(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
        edge_rows, edge_cols = np.nonzero(edges)
        # With zero padding, starts and stops alternate on every row.
        rows, starts, stops = edge_rows[::2], edge_cols[::2], edge_cols[1::2]
        cols = (starts + stops - 1) * 0.5
        component_ids = labels[rows, starts]
    else:
        rows, cols = np.nonzero(selected)
        component_ids = labels[rows, cols]
    if not len(rows):
        return [], int(transverse.sum())
    x, y = grid.bev_rc_to_vehicle_xy(rows, cols)
    order = np.argsort(component_ids[::-1], kind="stable")
    order = len(component_ids) - 1 - order  # Preserve ascending x within each component.
    points = np.column_stack((x[order], y[order]))
    splits = np.flatnonzero(np.diff(component_ids[order])) + 1
    segments = []
    for segment in np.split(points, splits):
        xs = segment[:, 0]
        start_x, end_x = xs[0], xs[-1]
        start_y, start_slope = _line_at_endpoint(segment[xs <= start_x + 2.5], start_x)
        end_y, end_slope = _line_at_endpoint(segment[xs >= end_x - 2.5], end_x)
        branched = False
        if config.use_skeleton:
            _, run_counts = np.unique(xs, return_counts=True)
            branched = bool(np.mean(run_counts > 1) > 0.15)
        segments.append(_Segment(segment, start_y, end_y, start_slope, end_slope, branched))
    return segments, int(transverse.sum())


def _link_score(previous: _Segment, following: _Segment, lateral_gate_m: float) -> float:
    gap = following.points[0, 0] - previous.points[-1, 0]
    if previous.branched or following.branched or gap <= 0 or gap > _MAX_DASH_GAP_M:
        return np.inf
    slope_change = abs(previous.end_slope - following.start_slope)
    if slope_change > 0.20 + 0.035 * gap:
        return np.inf
    shift = following.start_y - previous.end_y
    expected_shift = gap * (previous.end_slope + following.start_slope) / 2
    error = abs(shift - expected_shift)
    # Tight lateral continuity for nearby fragments, relaxed across longer gaps.
    if error > min(lateral_gate_m, 0.22 + 0.045 * gap):
        return np.inf
    return float(error + 0.08 * gap + 0.5 * slope_change)


def _cluster_segments(segments: list[_Segment], lateral_gate_m: float) -> list[list[_Segment]]:
    groups: list[list[_Segment]] = []
    active: list[list[_Segment]] = []
    for segment in sorted(segments, key=lambda item: item.points[0, 0]):
        earliest_end = segment.points[0, 0] - _MAX_DASH_GAP_M
        active = [group for group in active if group[-1].points[-1, 0] >= earliest_end]
        scored = [(_link_score(group[-1], segment, lateral_gate_m), index) for index, group in enumerate(active)]
        score, index = min(scored, default=(np.inf, -1))
        if np.isfinite(score):
            active[index].append(segment)
        else:
            group = [segment]
            groups.append(group)
            active.append(group)
    return groups


def _ransac_fit(points: np.ndarray, degree: int, config: LaneReconstructionConfig, rng: np.random.Generator) -> _Fit | None:
    x, y = points.T
    lo, hi = x.min(), x.max()
    required = max(config.min_bev_points, degree + 1, (len(x) + 1) // 2)
    if len(x) < required or hi - lo + 1e-9 < config.min_x_span_m:
        return None
    # Solve and score minimal models in a normalized x coordinate in one batch.
    u = 2 * (x - lo) / (hi - lo) - 1
    design = np.vander(u, degree + 1)
    full_fit, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < degree + 1:
        return None
    ids = rng.integers(len(x), size=(config.ransac_iterations, degree + 1))
    sample_x, sample_y = u[ids], y[ids]
    distinct = (np.abs(sample_x[:, 1] - sample_x[:, 0]) > 1e-6)
    if degree == 2:
        distinct &= (np.abs(sample_x[:, 2:] - sample_x[:, :2]) > 1e-6).all(axis=1)
    sample_x, sample_y = sample_x[distinct], sample_y[distinct]
    a, b = sample_x[:, :2].T
    ya, yb = sample_y[:, :2].T
    slope = (yb - ya) / (b - a)
    if degree == 1:
        hypotheses = np.column_stack((slope, ya - slope * a))
    else:
        c, yc = sample_x[:, 2], sample_y[:, 2]
        quadratic = ((yc - yb) / (c - b) - slope) / (c - a)
        linear = slope - quadratic * (a + b)
        hypotheses = np.column_stack((quadratic, linear, ya - a * (linear + a * quadratic)))
    hypotheses = np.vstack((full_fit, hypotheses))
    errors = np.abs(hypotheses @ design.T - y)
    supports = errors <= config.ransac_inlier_threshold_m
    inlier_counts = supports.sum(axis=1)
    squared_error = np.square(np.where(supports, errors, 0)).sum(axis=1)
    for winner in np.lexsort((squared_error, -inlier_counts)):
        if inlier_counts[winner] < required:
            return None
        inliers = supports[winner]
        if np.ptp(x[inliers]) + 1e-9 >= config.min_x_span_m:
            break
    else:
        return None

    # Refit with all supported points and recheck support against the final curve.
    for _ in range(2):
        if inliers.sum() < required:
            return None
        fit, _, rank, _ = np.linalg.lstsq(design[inliers], y[inliers], rcond=None)
        if rank < degree + 1:
            return None
        residuals = design @ fit - y
        fitted_inliers = np.abs(residuals) <= config.ransac_inlier_threshold_m
        if np.array_equal(fitted_inliers, inliers):
            break
        inliers = fitted_inliers
    if inliers.sum() < required or np.ptp(x[inliers]) + 1e-9 < config.min_x_span_m:
        return None
    rmse = float(np.sqrt(np.mean(np.square(residuals[inliers]))))
    if rmse > config.max_fit_residual_m:
        return None
    coefficients = np.polynomial.Polynomial(fit[::-1], domain=[lo, hi]).convert().coef
    coefficients = np.pad(coefficients, (0, degree + 1 - len(coefficients)))[::-1]
    return _Fit(coefficients, inliers, rmse)


def _fit_boundary(
    points: np.ndarray, config: LaneReconstructionConfig, cell_m: float, rng: np.random.Generator, *, is_metric: bool,
) -> LaneBoundaryEstimate | None:
    fit = _ransac_fit(points, 1, config, rng)
    if config.poly_degree == 2 and np.ptp(points[:, 0]) >= _MIN_QUADRATIC_SPAN_M:
        curved = _ransac_fit(points, 2, config, rng)
        if curved is not None:
            span = np.ptp(points[curved.inliers, 0])
            deflection = abs(curved.coefficients[0]) * span**2 / 4
            measurable_curve = span >= _MIN_QUADRATIC_SPAN_M and deflection >= max(cell_m / 2, config.ransac_inlier_threshold_m / 4)
            if measurable_curve and (fit is None or (
                curved.inliers.sum() >= fit.inliers.sum()
                and (curved.rmse_m < 0.75 * fit.rmse_m or curved.inliers.sum() >= fit.inliers.sum() + 0.1 * len(points))
            )):
                fit = curved
    if fit is None:
        return None

    supported_x = np.unique(points[fit.inliers, 0])
    x_min, x_max = float(supported_x[0]), float(supported_x[-1])
    span = x_max - x_min
    coefficients = fit.coefficients.tolist()
    side = _lane_side(float(np.polyval(coefficients, x_min)))
    inlier_ratio = float(fit.inliers.mean())
    residual_quality = 1 / (1 + fit.rmse_m / config.ransac_inlier_threshold_m)
    span_quality = 0.45 + 0.55 * min(1.0, span / 12.0)
    return LaneBoundaryEstimate(
        lane_id="", side=side, evidence_status=LaneEvidenceStatus.FITTED_BOUNDARY, is_metric=is_metric,
        poly_coeffs_y_of_x=coefficients, poly_degree=len(coefficients) - 1,
        x_min_m=x_min, x_max_m=x_max, visible_range_m=span,
        sampled_points_xy=_sample_lane_xy(coefficients, x_min, x_max, config.sample_step_m),
        observed_segment_points_xy=list(zip(points[:, 0].tolist(), points[:, 1].tolist(), strict=True)),
        fit_residual_rmse_m=fit.rmse_m, inlier_ratio=inlier_ratio, point_count=len(points),
        is_dashed=bool((np.diff(supported_x) > max(1.0, 4 * cell_m)).any()),
        confidence=inlier_ratio * residual_quality * span_quality,
    )


def _topology(boundaries: list[LaneBoundaryEstimate], clutter: bool) -> LaneTopologyStatus:
    if not boundaries:
        return LaneTopologyStatus.UNKNOWN
    if clutter:
        return LaneTopologyStatus.AMBIGUOUS
    for first, second in combinations(boundaries, 2):
        lower, upper = max(first.x_min_m, second.x_min_m), min(first.x_max_m, second.x_max_m)
        overlap = upper - lower
        if overlap <= 0:
            continue
        xs = np.linspace(lower, upper, 9)
        signed_separation = np.polyval(first.poly_coeffs_y_of_x, xs) - np.polyval(second.poly_coeffs_y_of_x, xs)
        separation = np.abs(signed_separation)
        crossing = signed_separation.min() <= 0 <= signed_separation.max()
        crowding = overlap >= 2.0 and separation.min() < 1.5
        divergence = np.ptp(separation) > max(1.25, 0.12 * overlap)
        if crossing or crowding or divergence:
            return LaneTopologyStatus.AMBIGUOUS
    if any(lane.confidence >= 0.55 and lane.visible_range_m >= _MIN_QUADRATIC_SPAN_M for lane in boundaries):
        return LaneTopologyStatus.STRUCTURED
    return LaneTopologyStatus.LOW_CONFIDENCE


class LaneReconstructor:
    """Project semantic labels and fit boundaries supported by present evidence."""

    def __init__(self, ipm: IPMTransformer | None = None, config: LaneReconstructionConfig | None = None) -> None:
        self.ipm = ipm
        self.config = config if config is not None else LaneReconstructionConfig()

    def reconstruct(
        self, segmentation: SegmentationResult | np.ndarray | None, *,
        ego_mask: np.ndarray | None = None, valid_image_mask: np.ndarray | None = None,
    ) -> LaneReconstructionResult:
        """Run IPM using nearest-neighbor labels with source exclusions."""
        if self.ipm is None:
            return LaneReconstructionResult(
                LaneTopologyStatus.UNKNOWN, False, [], 0, None, None, ["Camera projection is unavailable."],
            )
        mask = segmentation
        if isinstance(segmentation, SegmentationResult):
            mask = segmentation.class_mask if segmentation.validity_status == ValidityStatus.VALID else None
        is_metric = self.ipm.profile.is_metric_valid
        if mask is None:
            return LaneReconstructionResult(LaneTopologyStatus.UNKNOWN, is_metric, [], 0, None, None, ["Lane segmentation is unavailable."])
        if ego_mask is not None:
            ego = np.asarray(ego_mask)
            if ego.shape != np.shape(mask) or ego.dtype.kind not in "bui":
                raise ValueError("ego exclusion must be an integer or boolean mask matching the segmentation")
            allowed = ~ego.astype(bool)
            if valid_image_mask is not None:
                valid = np.asarray(valid_image_mask)
                if valid.shape != ego.shape or valid.dtype.kind not in "bui":
                    raise ValueError("image validity must be an integer or boolean mask matching the segmentation")
                allowed &= valid.astype(bool)
            valid_image_mask = allowed
        projected, valid_bev = self.ipm.warp_mask_to_bev(mask, ignore_value=255, valid_image_mask=valid_image_mask)
        return self.reconstruct_bev(projected, self.ipm.grid_spec, valid_bev_mask=valid_bev, is_metric=is_metric)

    def reconstruct_bev(
        self, class_mask: np.ndarray, grid_spec: BEVGridSpec, *,
        valid_bev_mask: np.ndarray | None = None, is_metric: bool = True,
    ) -> LaneReconstructionResult:
        """Fit from preprojected semantic labels in the supplied BEV grid."""
        config = self.config
        labels = np.asarray(class_mask)
        if labels.shape != (grid_spec.height_px, grid_spec.width_px) or labels.dtype.kind not in "bui":
            raise ValueError("BEV class mask must contain integer or boolean labels matching the grid shape")
        lane_mask, road_mask = labels == config.lane_class_id, labels == config.road_class_id
        if valid_bev_mask is not None:
            valid = np.asarray(valid_bev_mask)
            if valid.shape != labels.shape or valid.dtype.kind not in "bui":
                raise ValueError("BEV validity must be an integer or boolean mask matching the grid")
            lane_mask &= valid.astype(bool)
            road_mask &= valid.astype(bool)

        boundaries: list[LaneBoundaryEstimate] = []
        warnings = []
        clutter = False
        if is_metric or config.allow_non_metric_fitting:
            if not is_metric:
                warnings.append("Non-metric nominal BEV lane fitting (unmeasured extrinsics; not calibrated meters).")
            segments, transverse = _extract_segments(lane_mask, grid_spec, config)
            groups = _cluster_segments(segments, config.lateral_cluster_merge_m)
            rng = np.random.default_rng(config.seed)
            for group in groups:
                points = np.concatenate([segment.points for segment in group], axis=0)
                fit = _fit_boundary(points, config, grid_spec.resolution_m_per_cell, rng, is_metric=bool(is_metric))
                if fit is not None:
                    fit.warnings.extend(warnings)
                    boundaries.append(fit)
            clutter = (transverse >= 2 or any(segment.branched for segment in segments)
                       or len(groups) - len(boundaries) >= 2)
            if not boundaries and lane_mask.any():
                warnings.append("Projected markings have insufficient support for a lane boundary.")
        else:
            warnings.append("Metric lane fitting requires verified camera calibration.")

        boundaries.sort(key=lambda lane: abs(lane.sampled_points_xy[0][1]))
        side_counts: dict[str, int] = {}
        for lane in boundaries:
            side_counts[lane.side] = side_counts.get(lane.side, 0) + 1
            lane.lane_id = f"{lane.side}_{side_counts[lane.side]}"
        topology = _topology(boundaries, clutter)
        if topology == LaneTopologyStatus.AMBIGUOUS:
            warnings.append("Projected markings support competing lane arrangements.")
        return LaneReconstructionResult(topology, bool(is_metric), boundaries, int(lane_mask.sum()), lane_mask, road_mask, warnings)
