"""Explicit uncertainty-aware 2D occupancy & unknown-space representation (Workstream C).

Every grid cell carries one explicit SpatialEvidenceState:
  0: UNKNOWN                  (default — absence of evidence is NEVER free space!)
  1: KNOWN_FREE_SIMULATION    (verified simulated free corridor ONLY)
  2: OBSERVED_SEMANTIC_ROAD   (Phase 03 semantic road evidence — NOT verified free space!)
  3: OCCLUDED                 (2D line-of-sight shadow behind solid obstacles)
  4: OUTSIDE_VALID_RANGE      (outside camera FOV or beyond reliable metric range)
  5: OCCUPIED                 (obstacle footprint inflated by analytical uncertainty envelope)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from src.contracts.planning import (
    STATE_TO_CODE,
    OccupancyEvidence,
    SimObstacleObservation,
    SpatialEvidenceState,
    VelocityProvenance,
)

CODE_TO_STATE: dict[int, SpatialEvidenceState] = {v: k for k, v in STATE_TO_CODE.items()}
STATIC_OCCUPIED_BIT = 1 << 6
NEW_UNKNOWN_BIT = 1 << 7
_OCCUPIED = STATE_TO_CODE[SpatialEvidenceState.OCCUPIED]
_OUTSIDE = STATE_TO_CODE[SpatialEvidenceState.OUTSIDE_VALID_RANGE]
_UNKNOWN = STATE_TO_CODE[SpatialEvidenceState.UNKNOWN]


@dataclass(frozen=True)
class OccupancyConfig:
    x_min_m: float = -5.0
    x_max_m: float = 55.0
    y_min_m: float = -14.0
    y_max_m: float = 14.0
    resolution_m: float = 0.40
    default_reliable_range_m: float = 26.0
    uncertainty_envelope_scale: float = 1.0
    min_inflation_margin_m: float = 0.25
    max_inflation_margin_m: float = 3.50
    extra_longitudinal_perturbation_m: float = 0.0
    extra_lateral_perturbation_m: float = 0.0
    enable_occlusion_shadows: bool = True

    def __post_init__(self) -> None:
        if self.x_max_m <= self.x_min_m or self.y_max_m <= self.y_min_m or self.resolution_m <= 0.0:
            raise ValueError("Invalid OccupancyConfig grid dimensions")
        if self.uncertainty_envelope_scale < 0.0 or self.min_inflation_margin_m < 0.0:
            raise ValueError("Uncertainty inflation parameters must be non-negative")


def oriented_box_corners(cx: float, cy: float, length_m: float, width_m: float, yaw_rad: float) -> np.ndarray:
    """Return (4, 2) world/ego XY corners of an oriented rectangle."""
    hl, hw = 0.5 * length_m, 0.5 * width_m
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=np.float64)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([cx, cy], dtype=np.float64)


class OccupancyGrid2D:
    """Deterministic 2D ego-frame spatial evidence grid."""

    def __init__(self, config: OccupancyConfig | None = None) -> None:
        self.config = config or OccupancyConfig()
        self.height = int(round((self.config.x_max_m - self.config.x_min_m) / self.config.resolution_m))
        self.width = int(round((self.config.y_max_m - self.config.y_min_m) / self.config.resolution_m))
        # Default UNKNOWN everywhere (never initialized to free space)
        self.grid = np.full((self.height, self.width), STATE_TO_CODE[SpatialEvidenceState.UNKNOWN], dtype=np.uint8)
        self.static_occupied_mask = np.zeros(self.grid.shape, dtype=bool)
        self._moving_occupied_mask = np.zeros(self.grid.shape, dtype=bool)
        self.reliable_range_x_m: float | None = None
        self._x_centers = self.config.x_max_m - (np.arange(self.height) + 0.5) * self.config.resolution_m
        self._y_centers = self.config.y_max_m - (np.arange(self.width) + 0.5) * self.config.resolution_m
        self._fp_cache: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}
        self._bit_lut = np.array([1 << i for i in range(8)], dtype=np.uint8)

    def xy_to_rc(self, x_m: float, y_m: float) -> tuple[int, int]:
        row = int(math.floor((self.config.x_max_m - x_m) / self.config.resolution_m))
        col = int(math.floor((self.config.y_max_m - y_m) / self.config.resolution_m))
        return row, col

    def _poly_to_cv_pts(self, poly_xy: Sequence[Sequence[float]]) -> np.ndarray:
        pts = []
        for p in poly_xy:
            r, c = self.xy_to_rc(float(p[0]), float(p[1]))
            pts.append([c, r])
        return np.asarray(pts, dtype=np.int32)

    def fill_polygon(
        self, poly_xy: Sequence[Sequence[float]], state: SpatialEvidenceState, *, static_occupied: bool = True,
    ) -> None:
        if len(poly_xy) < 3:
            return
        pts = self._poly_to_cv_pts(poly_xy)
        if state in {SpatialEvidenceState.UNKNOWN, SpatialEvidenceState.OCCLUDED, SpatialEvidenceState.OCCUPIED}:
            mask = np.zeros_like(self.grid)
            cv2.fillPoly(mask, [pts], 1)
            eligible = (mask != 0) & (self.grid != _OUTSIDE)
            if state in {SpatialEvidenceState.UNKNOWN, SpatialEvidenceState.OCCLUDED}:
                eligible &= self.grid != _OCCUPIED
                if state == SpatialEvidenceState.UNKNOWN:
                    eligible &= self.grid != STATE_TO_CODE[SpatialEvidenceState.OCCLUDED]
            elif static_occupied:
                self.static_occupied_mask[eligible] = True
            elif state == SpatialEvidenceState.OCCUPIED:
                self._moving_occupied_mask[eligible] = True
            self.grid[eligible] = STATE_TO_CODE[state]
        else:
            cv2.fillPoly(self.grid, [pts], STATE_TO_CODE[state])

    def load_evidence(self, evidence: OccupancyEvidence) -> None:
        """Import an ego-local raster with conservative defaults for external occupied cells."""
        evidence.validate_state_grid()
        raster = evidence.state_grid
        if raster is None or raster.shape != self.grid.shape:
            raise ValueError("state_grid must match the occupancy grid before loading evidence")
        self.grid[:] = raster
        builder_mask = evidence._builder_static_occupancy
        if builder_mask is not None and builder_mask[0] is raster:
            self.static_occupied_mask[:] = builder_mask[1]
        else:
            self.static_occupied_mask[:] = raster == _OCCUPIED
        self._moving_occupied_mask[:] = (raster == _OCCUPIED) & ~self.static_occupied_mask

    def mark_beyond_range(self, reliable_range_x_m: float) -> None:
        self.reliable_range_x_m = reliable_range_x_m
        beyond_rows = self._x_centers - 0.5 * self.config.resolution_m >= reliable_range_x_m
        self.grid[beyond_rows[:, None] & (self.grid != _OCCUPIED)] = _OUTSIDE

    def mark_occlusion_shadow(self, obs_corners_xy: np.ndarray, max_x_m: float) -> list[list[float]] | None:
        """Cast a 2D line-of-sight shadow wedge behind an obstacle from ego (0, 0)."""
        # Only cast shadow for obstacles ahead of ego
        if float(np.max(obs_corners_xy[:, 0])) <= 1.0:
            return None
        angles = np.arctan2(obs_corners_xy[:, 1], np.maximum(0.5, obs_corners_xy[:, 0]))
        idx_min = int(np.argmin(angles))
        idx_max = int(np.argmax(angles))
        p_min = obs_corners_xy[idx_min]
        p_max = obs_corners_xy[idx_max]
        far_x = max(max_x_m, self.config.x_max_m, float(np.max(obs_corners_xy[:, 0]))) + self.config.resolution_m
        far_min = (far_x, far_x * math.tan(float(angles[idx_min])))
        far_max = (far_x, far_x * math.tan(float(angles[idx_max])))
        shadow = np.array([p_min, far_min, far_max, p_max], dtype=np.float64)
        self.fill_polygon(shadow, SpatialEvidenceState.OCCLUDED)
        return shadow.tolist()

    def query_state_at(self, x_m: float, y_m: float) -> SpatialEvidenceState:
        if self.reliable_range_x_m is not None and x_m > self.reliable_range_x_m:
            return SpatialEvidenceState.OUTSIDE_VALID_RANGE
        r, c = self.xy_to_rc(x_m, y_m)
        if 0 <= r < self.height and 0 <= c < self.width:
            return CODE_TO_STATE[int(self.grid[r, c])]
        return SpatialEvidenceState.OUTSIDE_VALID_RANGE

    def query_footprint_states(
        self, cx: float, cy: float, length_m: float, width_m: float, yaw_rad: float
    ) -> dict[SpatialEvidenceState, int]:
        """Sample all grid cells covered by the oriented ego vehicle footprint."""
        corners = oriented_box_corners(cx, cy, length_m, width_m, yaw_rad)
        xs = corners[:, 0]
        ys = corners[:, 1]
        r_lo, c_lo = self.xy_to_rc(float(np.max(xs)), float(np.max(ys)))
        r_hi, c_hi = self.xy_to_rc(float(np.min(xs)), float(np.min(ys)))
        r0 = max(0, r_lo)
        r1 = min(self.height - 1, r_hi)
        c0 = max(0, c_lo)
        c1 = min(self.width - 1, c_hi)

        counts: dict[SpatialEvidenceState, int] = {}
        if r0 > r1 or c0 > c1:
            counts[SpatialEvidenceState.OUTSIDE_VALID_RANGE] = 1
            return counts

        # Check exact OBB containment for cell centers in bounding patch
        sub_x = self._x_centers[r0 : r1 + 1][:, None]
        sub_y = self._y_centers[c0 : c1 + 1][None, :]
        dx = sub_x - cx
        dy = sub_y - cy
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)
        local_x = dx * cos_y + dy * sin_y
        local_y = -dx * sin_y + dy * cos_y
        inside = (np.abs(local_x) <= 0.5 * length_m + 0.5 * self.config.resolution_m) & (
            np.abs(local_y) <= 0.5 * width_m + 0.5 * self.config.resolution_m
        )
        codes = self.grid[r0 : r1 + 1, c0 : c1 + 1][inside]
        if codes.size == 0:
            counts[self.query_state_at(cx, cy)] = 1
            return counts
        vals, cnts = np.unique(codes, return_counts=True)
        for v, cnt in zip(vals.tolist(), cnts.tolist()):
            counts[CODE_TO_STATE[v]] = int(cnt)
        return counts

    def query_swept_poses_bitmask(
        self,
        ex: np.ndarray,
        ey: np.ndarray,
        eyaw: np.ndarray,
        length_m: float,
        width_m: float,
    ) -> np.ndarray:
        """Return evidence bits per pose, including exact contact with occupied or out-of-range cells."""
        restore = None
        if ex.size > 1:
            # Exact pose reuse preserves the caller's sample multiplicity and order.
            order = np.lexsort((eyaw, ey, ex))
            x, y, yaw = ex[order], ey[order], eyaw[order]
            distinct = np.r_[True, (x[1:] != x[:-1]) | (y[1:] != y[:-1]) | (yaw[1:] != yaw[:-1])]
            if not distinct.all():
                restore = np.empty(ex.size, dtype=np.intp)
                restore[order] = np.cumsum(distinct) - 1
                ex, ey, eyaw = x[distinct], y[distinct], yaw[distinct]
        res = self.config.resolution_m
        inv_res = 1.0 / res
        c = np.cos(eyaw)
        s = np.sin(eyaw)
        hl, hw = 0.5 * length_m, 0.5 * width_m
        extent_x = hl * np.abs(c) + hw * np.abs(s)
        extent_y = hl * np.abs(s) + hw * np.abs(c)
        xmin, xmax, ymin, ymax = ex - extent_x, ex + extent_x, ey - extent_y, ey + extent_y
        x_edge, y_edge = self.config.x_max_m, self.config.y_max_m
        # Cell-edge contacts count in the bounding patch, even when a sample lands in the adjacent cell.
        r0 = np.clip(np.floor((x_edge - xmax) * inv_res - 1e-9).astype(np.int32), 0, self.height)
        r1 = np.clip(np.floor((x_edge - xmin) * inv_res + 1e-9).astype(np.int32) + 1, 0, self.height)
        c0 = np.clip(np.floor((y_edge - ymax) * inv_res - 1e-9).astype(np.int32), 0, self.width)
        c1 = np.clip(np.floor((y_edge - ymin) * inv_res + 1e-9).astype(np.int32) + 1, 0, self.width)
        bounds_outside = ((xmin < x_edge - self.height * res) | (xmax > x_edge)
                          | (ymin < y_edge - self.width * res) | (ymax > y_edge))
        if self.reliable_range_x_m is not None:
            bounds_outside |= xmax > self.reliable_range_x_m + 1e-9
        masks = np.where(bounds_outside, 1 << _OUTSIDE, 0).astype(np.uint8)
        area = (r1 - r0) * (c1 - c0)

        def patch_counts(cells: np.ndarray, rows_lo: np.ndarray, rows_hi: np.ndarray,
                         cols_lo: np.ndarray, cols_hi: np.ndarray) -> np.ndarray:
            integral = cv2.integral(cells.astype(np.uint8, copy=False))
            return integral[rows_hi, cols_hi] - integral[rows_lo, cols_hi] - integral[rows_hi, cols_lo] + integral[rows_lo, cols_lo]

        # A uniform bounding patch proves all in-grid samples have the same evidence.
        needs_samples = area > 0
        for state in (SpatialEvidenceState.KNOWN_FREE_SIMULATION, SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD):
            code = STATE_TO_CODE[state]
            uniform = needs_samples & (patch_counts(self.grid == code, r0, r1, c0, c1) == area)
            masks[uniform] |= 1 << code
            needs_samples &= ~uniform

        key = (length_m, width_m)
        cached = self._fp_cache.get(key)
        pitch = 0.75 * res
        nx = max(3, int(math.ceil(length_m / pitch)) + 1)
        ny = max(2, int(math.ceil(width_m / pitch)) + 1)
        if cached is None:
            # Include corners, the full perimeter, and the interior of the footprint.
            bx_1d = np.linspace(-0.5 * length_m, 0.5 * length_m, nx, dtype=np.float64)
            by_1d = np.linspace(-0.5 * width_m, 0.5 * width_m, ny, dtype=np.float64)
            bx, by = np.meshgrid(bx_1d, by_1d)
            cached = (bx.ravel()[None, :], by.ravel()[None, :])
            self._fp_cache[key] = cached
        bx_f, by_f = cached

        occupied = self.grid == _OCCUPIED
        static = self._effective_static_occupancy(occupied)
        encoded = self._bit_lut[self.grid] | (static.astype(np.uint8) * STATIC_OCCUPIED_BIT)
        # Cells already covered at t=0 remain unknown but create no new exposure.
        initial_x = np.abs(self._x_centers) <= hl + 0.5 * res
        initial_y = np.abs(self._y_centers) <= hw + 0.5 * res
        encoded[(self.grid == _UNKNOWN) & ~(initial_x[:, None] & initial_y)] |= NEW_UNKNOWN_BIT
        sample_indices = np.flatnonzero(needs_samples)

        def sample_cells(i: np.ndarray, bx: np.ndarray, by: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            cos_y, sin_y = c[i, None], s[i, None]
            wx = ex[i, None] + bx * cos_y - by * sin_y
            wy = ey[i, None] + bx * sin_y + by * cos_y
            rows = np.floor((x_edge - wx) * inv_res).astype(np.int32)
            cols = np.floor((y_edge - wy) * inv_res).astype(np.int32)
            return rows, cols

        def sample_bits(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
            inside = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
            rows = np.clip(rows, 0, self.height - 1)
            cols = np.clip(cols, 0, self.width - 1)
            bits = np.where(inside, encoded[rows, cols], 1 << _OUTSIDE)
            return np.bitwise_or.reduce(bits, axis=1)

        if sample_indices.size and bx_f.size > 9:
            # The four transformed corners bound the raster indices of all footprint samples.
            # Probe original samples and run the full stencil only if their patch can add bits.
            probe = (np.array([0, ny // 2, ny - 1])[:, None] * nx + [0, nx // 2, nx - 1]).ravel()
            probe_x, probe_y = bx_f[:, probe], by_f[:, probe]
            present = int(np.bitwise_or.reduce(encoded, axis=None))
            pending = np.empty(sample_indices.size, dtype=bool)
            probe_chunk = 131_072 // probe.size
            for lo in range(0, sample_indices.size, probe_chunk):
                i = sample_indices[lo:lo + probe_chunk]
                rows, cols = sample_cells(i, probe_x, probe_y)
                masks[i] |= sample_bits(rows, cols)
                row_min, row_max = rows.min(axis=1), rows.max(axis=1)
                col_min, col_max = cols.min(axis=1), cols.max(axis=1)
                probe_bounds = (np.clip(row_min, 0, self.height), np.clip(row_max, -1, self.height - 1) + 1,
                                np.clip(col_min, 0, self.width), np.clip(col_max, -1, self.width - 1) + 1)
                # An integer conversion outside the index dtype cannot certify the sample bounds.
                full = (row_min == np.iinfo(np.int32).min) | (col_min == np.iinfo(np.int32).min)
                for shift in range(8):
                    bit = 1 << shift
                    if present & bit:
                        missing = (masks[i] & bit) == 0
                        if missing.any():
                            full |= missing & (patch_counts((encoded & bit) != 0, *probe_bounds) > 0)
                pending[lo:lo + i.size] = full
            sample_indices = sample_indices[pending]

        # Bound intermediates for large batches and fine-resolution rasters.
        chunk_size = max(1, 131_072 // bx_f.size)
        for lo in range(0, sample_indices.size, chunk_size):
            i = sample_indices[lo:lo + chunk_size]
            masks[i] |= sample_bits(*sample_cells(i, bx_f, by_f))

        # Point samples cannot prove absence at an arbitrarily small corner/edge overlap.
        # Run box/cell SAT only for hard states near a pose that sampling did not already find.
        outside_cells = self.grid == _OUTSIDE
        if self.reliable_range_x_m is not None:
            # The analytic footprint bound already covers cells entirely beyond the reliable range.
            outside_cells &= self._x_centers[:, None] <= self.reliable_range_x_m + 0.5 * res
        for bit, cells in ((STATIC_OCCUPIED_BIT, static), (1 << _OCCUPIED, occupied),
                           (1 << _OUTSIDE, outside_cells)):
            if not np.any(cells):
                continue
            near = np.flatnonzero(((masks & bit) == 0) & (patch_counts(cells, r0, r1, c0, c1) > 0))
            if not near.size:
                continue
            cell_rows, cell_cols = np.nonzero(cells)
            cell_x, cell_y = self._x_centers[cell_rows], self._y_centers[cell_cols]
            cell_radius = 0.5 * res + 1e-9
            chunk_size = max(1, 131_072 // cell_x.size)
            for lo in range(0, near.size, chunk_size):
                i = near[lo:lo + chunk_size]
                dx, dy = cell_x - ex[i, None], cell_y - ey[i, None]
                cos_y, sin_y = c[i, None], s[i, None]
                radius_local = cell_radius * (np.abs(cos_y) + np.abs(sin_y))
                intersects = (
                    (np.abs(dx) <= extent_x[i, None] + cell_radius)
                    & (np.abs(dy) <= extent_y[i, None] + cell_radius)
                    & (np.abs(dx * cos_y + dy * sin_y) <= hl + radius_local)
                    & (np.abs(-dx * sin_y + dy * cos_y) <= hw + radius_local)
                )
                masks[i[intersects.any(axis=1)]] |= bit
        masks[(masks & STATIC_OCCUPIED_BIT) != 0] |= 1 << _OCCUPIED
        return masks if restore is None else masks[restore]

    def _effective_static_occupancy(self, occupied: np.ndarray) -> np.ndarray:
        return self.static_occupied_mask | (occupied & ~self._moving_occupied_mask)

    def state_counts_dict(self) -> dict[str, int]:
        vals, cnts = np.unique(self.grid, return_counts=True)
        out = {s.value: 0 for s in SpatialEvidenceState}
        for v, cnt in zip(vals.tolist(), cnts.tolist()):
            out[CODE_TO_STATE[v].value] = int(cnt)
        return out


class OccupancyBuilder:
    """Constructs explicit OccupancyEvidence from known free regions, semantic road, unknown regions & obstacles."""

    def __init__(self, config: OccupancyConfig | None = None) -> None:
        self.config = config or OccupancyConfig()

    def build(
        self,
        *,
        known_free_polygons_xy: Sequence[Sequence[Sequence[float]]] = (),
        observed_semantic_road_polygons_xy: Sequence[Sequence[Sequence[float]]] = (),
        unknown_regions_xy: Sequence[Sequence[Sequence[float]]] = (),
        occluded_regions_xy: Sequence[Sequence[Sequence[float]]] = (),
        obstacles: Sequence[SimObstacleObservation] = (),
        reliable_range_x_m: float | None = None,
        unresolved_image_plane_count: int = 0,
        ego_pose: tuple[float, float, float] | None = None,
        polygons_in_ego_frame: bool = False,
    ) -> tuple[OccupancyGrid2D, OccupancyEvidence]:
        cfg = self.config
        grid = OccupancyGrid2D(cfg)

        def _to_ego_xy(x: float, y: float) -> tuple[float, float]:
            if ego_pose is None:
                return float(x), float(y)
            ex0, ey0, eyaw0 = ego_pose
            dx, dy = float(x) - ex0, float(y) - ey0
            c0, s0 = math.cos(eyaw0), math.sin(eyaw0)
            return dx * c0 + dy * s0, -dx * s0 + dy * c0

        def _to_ego_poly(poly: Sequence[Sequence[float]]) -> list[list[float]]:
            return [list(_to_ego_xy(float(p[0]), float(p[1]))) for p in poly]

        def _input_polygon(poly: Sequence[Sequence[float]]) -> Sequence[Sequence[float]]:
            return poly if polygons_in_ego_frame else _to_ego_poly(poly)

        # 1. Verified simulated free corridor (ONLY when explicitly supplied by simulation)
        for poly in known_free_polygons_xy:
            grid.fill_polygon(_input_polygon(poly), SpatialEvidenceState.KNOWN_FREE_SIMULATION)

        # 2. Phase 03 semantic road mask (NEVER upgrades UNKNOWN to KNOWN_FREE_SIMULATION!)
        for poly in observed_semantic_road_polygons_xy:
            mask = np.zeros((grid.height, grid.width), dtype=np.uint8)
            if len(poly) >= 3:
                cv2.fillPoly(mask, [grid._poly_to_cv_pts(_input_polygon(poly))], 1)
                # Only paint semantic road over UNKNOWN cells — never overwrite KNOWN_FREE or OCCUPIED
                unk_code = STATE_TO_CODE[SpatialEvidenceState.UNKNOWN]
                grid.grid[(mask == 1) & (grid.grid == unk_code)] = STATE_TO_CODE[SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD]

        # 3. Explicit unknown regions (override free space conservatively!)
        for poly in unknown_regions_xy:
            grid.fill_polygon(_input_polygon(poly), SpatialEvidenceState.UNKNOWN)

        # 4. Beyond reliable sensing range -> OUTSIDE_VALID_RANGE
        eff_range = reliable_range_x_m if reliable_range_x_m is not None else cfg.default_reliable_range_m
        grid.mark_beyond_range(eff_range)
        for poly in occluded_regions_xy:
            grid.fill_polygon(_input_polygon(poly), SpatialEvidenceState.OCCLUDED)

        # 5. Obstacles (rectangular or polygonal) with analytical uncertainty inflation + occlusion shadows
        occluded_polys = [[list(map(float, p)) for p in poly] for poly in occluded_regions_xy]
        for obs in obstacles:
            if obs.is_unresolved_image_plane or not obs.is_metric or obs.x_m is None or obs.y_m is None:
                continue
            ox, oy = _to_ego_xy(obs.x_m, obs.y_m)
            oyaw = obs.yaw_rad - (ego_pose[2] if ego_pose is not None else 0.0)
            is_static = (obs.canonical_class.lower() == "barrier" or obs.velocity_provenance == VelocityProvenance.UNKNOWN
                         or math.hypot(obs.vx_mps or 0.0, obs.vy_mps or 0.0) < 0.25)
            infl_x = min(
                cfg.max_inflation_margin_m,
                max(cfg.min_inflation_margin_m, cfg.uncertainty_envelope_scale * obs.bound_x_m)
                + cfg.extra_longitudinal_perturbation_m,
            )
            infl_y = min(
                cfg.max_inflation_margin_m,
                max(cfg.min_inflation_margin_m, cfg.uncertainty_envelope_scale * obs.bound_y_m)
                + cfg.extra_lateral_perturbation_m,
            )
            if obs.polygon_xy is not None:
                base_poly = np.asarray(_to_ego_poly(obs.polygon_xy), dtype=np.float64)
                center = base_poly.mean(axis=0)
                vecs = base_poly - center
                norms = np.maximum(1e-6, np.linalg.norm(vecs, axis=1, keepdims=True))
                infl_poly = base_poly + (vecs / norms) * max(infl_x, infl_y)
                grid.fill_polygon(infl_poly, SpatialEvidenceState.OCCUPIED, static_occupied=is_static)
                shadow_src = base_poly
            else:
                corners = oriented_box_corners(
                    ox,
                    oy,
                    obs.length_m + 2.0 * infl_x,
                    obs.width_m + 2.0 * infl_y,
                    oyaw,
                )
                grid.fill_polygon(corners, SpatialEvidenceState.OCCUPIED, static_occupied=is_static)
                shadow_src = oriented_box_corners(ox, oy, obs.length_m, obs.width_m, oyaw)

            if cfg.enable_occlusion_shadows:
                shadow = grid.mark_occlusion_shadow(shadow_src, max_x_m=min(eff_range, cfg.x_max_m))
                if shadow is not None:
                    if ego_pose is not None and not polygons_in_ego_frame:
                        ex, ey, eyaw = ego_pose
                        c, s = math.cos(eyaw), math.sin(eyaw)
                        shadow = [[ex + x * c - y * s, ey + x * s + y * c] for x, y in shadow]
                    occluded_polys.append(shadow)

        evidence = OccupancyEvidence(
            x_min_m=cfg.x_min_m,
            x_max_m=cfg.x_max_m,
            y_min_m=cfg.y_min_m,
            y_max_m=cfg.y_max_m,
            resolution_m=cfg.resolution_m,
            state_grid=grid.grid,
            known_free_polygons_xy=[[list(map(float, p)) for p in poly] for poly in known_free_polygons_xy],
            observed_semantic_road_polygons_xy=[[list(map(float, p)) for p in poly] for poly in observed_semantic_road_polygons_xy],
            unknown_regions_xy=[[list(map(float, p)) for p in poly] for poly in unknown_regions_xy],
            occluded_regions_xy=occluded_polys,
            outside_valid_range_x_m=eff_range,
            unresolved_image_plane_count=unresolved_image_plane_count,
            semantic_road_is_not_verified_free_space=True,
            state_counts=grid.state_counts_dict(),
        )
        static_snapshot = np.frombuffer(grid.static_occupied_mask.tobytes(), dtype=bool).reshape(grid.grid.shape)
        evidence._builder_static_occupancy = (evidence.state_grid, static_snapshot)
        return grid, evidence
