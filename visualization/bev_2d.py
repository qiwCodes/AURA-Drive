"""AURA Drive — Phase 03 2D Scientific Bird's-Eye View Renderer (Workstream L / T-306).

Displays an ego-centric Bird's-Eye View strictly honoring scientific provenance:
- Fixed ego vehicle reference at bottom-center (vehicle x forward = up, y left = left).
- Metric coordinate grid rendered ONLY when spatial_mode == "metric_estimated";
  non-metric / missing-calibration modes explicitly display non-metric/unavailable notices.
- Camera FOV frustum, valid projection coverage polygon, observed semantic road region
  (explicitly labeled NOT verified free space), directly observed vs fitted vs temporally
  predicted lane boundaries, spatial objects with track IDs, canonical classes, observed
  vs predicted styling, uncertainty ellipses/error bounds, object history trails,
  unknown/occluded regions, calibration status, pose source, and freshness badges.
- Side-by-side camera + BEV composition with mandatory offline research warning banner.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from inference.visualizer_v2 import PHASE02_STAMP, PerceptionVisualizerV2, _draw_label_pill

_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Muted, high-contrast scientific dark palette (RGB)
_BG_COLOR = (13, 17, 23)
_PANEL_BG = (19, 25, 34)
_GRID_MAJOR = (44, 54, 68)
_GRID_MINOR = (28, 36, 47)
_AXIS_COLOR = (120, 140, 165)
_FOV_FILL = (24, 34, 46)
_FOV_BORDER = (72, 118, 152)
_ROAD_FILL = (36, 46, 58)
_UNKNOWN_HATCH = (58, 44, 32)
_EGO_FILL = (232, 238, 244)
_EGO_OUTLINE = (56, 189, 248)
_TEXT_LIGHT = (232, 238, 244)
_TEXT_MUTED = (148, 163, 184)
_AMBER = (245, 158, 11)
_RED = (239, 68, 68)
_CYAN = (45, 212, 191)
_GREEN = (52, 211, 153)

_CLASS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "car": (56, 189, 248),
    "truck": (251, 146, 60),
    "bus": (244, 114, 182),
    "cyclist": (52, 211, 153),
    "motorcyclist": (167, 139, 250),
    "bicycle": (45, 212, 191),
    "motorcycle": (192, 132, 252),
    "person": (250, 204, 21),
    "traffic_light": (248, 113, 113),
    "stop_sign": (239, 68, 68),
}

_DEFAULT_FOOTPRINTS_LW: dict[str, tuple[float, float]] = {
    "car": (4.4, 1.85),
    "truck": (7.5, 2.4),
    "bus": (10.5, 2.5),
    "cyclist": (1.8, 0.75),
    "motorcyclist": (2.1, 0.85),
    "bicycle": (1.7, 0.65),
    "motorcycle": (2.1, 0.8),
    "person": (0.6, 0.6),
}


@dataclass(frozen=True)
class BEVOverlayToggles:
    show_grid: bool = True
    show_fov: bool = True
    show_road_region: bool = True
    show_unknown_regions: bool = True
    show_observed_lane_points: bool = True
    show_fitted_lanes: bool = True
    show_objects: bool = True
    show_uncertainty: bool = True
    show_history: bool = True
    show_ground_truth: bool = True
    show_labels: bool = True
    show_header: bool = True


def _as_dict(scene_or_dict: Any) -> dict[str, Any]:
    if isinstance(scene_or_dict, Mapping):
        return dict(scene_or_dict)
    if hasattr(scene_or_dict, "to_dict") and callable(scene_or_dict.to_dict):
        return scene_or_dict.to_dict()
    raise TypeError(f"Expected BEVSceneFrame or Mapping, got {type(scene_or_dict).__name__}")


def _extract_xy(obj: Mapping[str, Any], spatial_mode: str) -> tuple[float | None, float | None, bool]:
    """Return (x_fwd, y_left, is_metric) strictly honoring spatial_mode without conflation."""
    if spatial_mode == "metric_estimated":
        x = obj.get("position_x_forward_m")
        y = obj.get("position_y_lateral_m")
        if x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y)):
            return float(x), float(y), True
        return None, None, False
    if spatial_mode == "non_metric":
        x = obj.get("non_metric_bev_x")
        y = obj.get("non_metric_bev_y")
        if x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y)):
            return float(x), float(y), False
        return None, None, False
    return None, None, False


def _draw_dashed_polyline(
    canvas: np.ndarray,
    pts: Sequence[tuple[int, int]],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_px: int = 8,
    gap_px: int = 6,
) -> None:
    if len(pts) < 2:
        return
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        dist = math.hypot(x2 - x1, y2 - y1)
        if dist < 1e-3:
            continue
        step = dash_px + gap_px
        pos = 0.0
        while pos < dist:
            t0 = pos / dist
            t1 = min(1.0, (pos + dash_px) / dist)
            p0 = (int(round(x1 + t0 * (x2 - x1))), int(round(y1 + t0 * (y2 - y1))))
            p1 = (int(round(x1 + t1 * (x2 - x1))), int(round(y1 + t1 * (y2 - y1))))
            cv2.line(canvas, p0, p1, color, thickness, cv2.LINE_AA)
            pos += step


class ScientificBEVRenderer:
    """Renders 2D scientific BEV views and side-by-side camera+BEV research frames (RGB uint8)."""

    def __init__(
        self,
        bev_size_wh: tuple[int, int] = (460, 620),
        x_range_m: tuple[float, float] = (-4.0, 52.0),
        y_range_m: tuple[float, float] = (-14.0, 14.0),
        stamp_text: str = PHASE02_STAMP,
    ) -> None:
        self.bev_w, self.bev_h = int(bev_size_wh[0]), int(bev_size_wh[1])
        self.x_min, self.x_max = float(x_range_m[0]), float(x_range_m[1])
        self.y_min, self.y_max = float(y_range_m[0]), float(y_range_m[1])
        self.stamp_text = stamp_text
        self._margin_top = 58
        self._margin_bottom = 44
        self._margin_left = 44
        self._margin_right = 18
        self._banner_helper = PerceptionVisualizerV2(stamp_text=stamp_text)

    @property
    def _plot_rect(self) -> tuple[int, int, int, int]:
        return (
            self._margin_left,
            self._margin_top,
            self.bev_w - self._margin_right,
            self.bev_h - self._margin_bottom,
        )

    def xy_to_px(self, x_fwd: float, y_left: float) -> tuple[int, int]:
        x0, y0, x1, y1 = self._plot_rect
        pw = max(1, x1 - x0)
        ph = max(1, y1 - y0)
        # +x forward -> up (smaller pixel y); +y left -> left (smaller pixel x)
        nx = (self.y_max - y_left) / max(1e-6, self.y_max - self.y_min)
        ny = (self.x_max - x_fwd) / max(1e-6, self.x_max - self.x_min)
        return (int(round(x0 + nx * pw)), int(round(y0 + ny * ph)))

    def _meters_to_px_scale(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self._plot_rect
        sx = (x1 - x0) / max(1e-6, self.y_max - self.y_min)
        sy = (y1 - y0) / max(1e-6, self.x_max - self.x_min)
        return sx, sy

    def render_bev(
        self,
        scene: Any,
        *,
        toggles: BEVOverlayToggles | None = None,
        bev_road_mask: np.ndarray | None = None,
        bev_grid_bounds: tuple[float, float, float, float] | None = None,
        ground_truth_objects: Sequence[Mapping[str, Any]] | None = None,
        object_reliable_x_m: float | None = None,
        stamp: bool = False,
    ) -> np.ndarray:
        """Render a standalone 2D scientific BEV panel (RGB uint8)."""
        tog = toggles or BEVOverlayToggles()
        data = _as_dict(scene)
        spatial_mode = str(data.get("spatial_mode", "image_plane_only")).lower()
        calib_status = str(data.get("calibration_status", "missing")).lower()
        ego_src = str(data.get("ego_motion_source", "unavailable"))
        is_metric = spatial_mode == "metric_estimated" and calib_status == "verified"
        is_non_metric = spatial_mode == "non_metric" and calib_status == "estimated"

        canvas = np.full((self.bev_h, self.bev_w, 3), _BG_COLOR, dtype=np.uint8)
        x0, y0, x1, y1 = self._plot_rect
        cv2.rectangle(canvas, (x0, y0), (x1, y1), _PANEL_BG, -1)

        eff_mode = "metric_estimated" if is_metric else ("non_metric" if is_non_metric else "image_plane_only")
        if not (is_metric or is_non_metric):
            self._draw_unavailable_bev(canvas, data, calib_status, eff_mode)
            if tog.show_header:
                self._draw_header_and_footer(canvas, data, False, calib_status, ego_src, effective_mode=eff_mode)
            return self._banner_helper._apply_stamp(canvas) if stamp else canvas

        # 1. Valid projection FOV region & unknown/outside-FOV hatching
        valid_proj = data.get("valid_projection_region") or {}
        fov_poly = valid_proj.get("fov_polygon_xy") or []
        if tog.show_unknown_regions:
            # Subtle diagonal hatch over unobserved/outside-FOV area
            for k in range(-self.bev_h, self.bev_w, 16):
                cv2.line(canvas, (x0 + k, y0), (x0 + k + (y1 - y0), y1), (22, 26, 33), 1)
            cv2.rectangle(canvas, (0, 0), (x0 - 1, self.bev_h - 1), _BG_COLOR, -1)
            cv2.rectangle(canvas, (x1 + 1, 0), (self.bev_w - 1, self.bev_h - 1), _BG_COLOR, -1)
            cv2.rectangle(canvas, (0, 0), (self.bev_w - 1, y0 - 1), _BG_COLOR, -1)
            cv2.rectangle(canvas, (0, y1 + 1), (self.bev_w - 1, self.bev_h - 1), _BG_COLOR, -1)

        if tog.show_fov and len(fov_poly) >= 3:
            pts = np.asarray([self.xy_to_px(float(p[0]), float(p[1])) for p in fov_poly], dtype=np.int32)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [pts], _FOV_FILL)
            cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0.0, dst=canvas)
            cv2.polylines(canvas, [pts], True, _FOV_BORDER, 1, cv2.LINE_AA)

        # 2. Observed semantic road mask projection (NOT guaranteed free space)
        if tog.show_road_region and bev_road_mask is not None and bev_road_mask.size:
            bx0, bx1, by0, by1 = bev_grid_bounds if bev_grid_bounds is not None else (0.0, 50.0, -12.0, 12.0)
            tl = self.xy_to_px(bx1, by1)
            br = self.xy_to_px(bx0, by0)
            rw = max(1, br[0] - tl[0])
            rh = max(1, br[1] - tl[1])
            resized = cv2.resize(bev_road_mask.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
            px_x0 = max(x0, tl[0])
            px_y0 = max(y0, tl[1])
            px_x1 = min(x1, tl[0] + rw)
            px_y1 = min(y1, tl[1] + rh)
            if px_x1 > px_x0 and px_y1 > px_y0:
                sub = resized[px_y0 - tl[1] : px_y1 - tl[1], px_x0 - tl[0] : px_x1 - tl[0]]
                roi = canvas[px_y0:px_y1, px_x0:px_x1]
                tint = roi.copy()
                tint[sub] = (44, 62, 74) if is_metric else (56, 50, 38)
                cv2.addWeighted(tint, 0.55, roi, 0.45, 0.0, dst=roi)
        elif tog.show_road_region:
            obs_road = data.get("observed_road_region") or {}
            poly = obs_road.get("polygon_xy") or []
            if len(poly) >= 3:
                pts = np.asarray([self.xy_to_px(float(p[0]), float(p[1])) for p in poly], dtype=np.int32)
                overlay = canvas.copy()
                cv2.fillPoly(overlay, [pts], _ROAD_FILL)
                cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0.0, dst=canvas)

        # 3. Unknown / occluded regions explicitly marked
        if tog.show_unknown_regions:
            for reg in data.get("unknown_regions") or []:
                poly = reg.get("polygon_xy") or []
                if len(poly) >= 3:
                    pts = np.asarray([self.xy_to_px(float(p[0]), float(p[1])) for p in poly], dtype=np.int32)
                    overlay = canvas.copy()
                    cv2.fillPoly(overlay, [pts], _UNKNOWN_HATCH)
                    cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0.0, dst=canvas)
                    cv2.polylines(canvas, [pts], True, _AMBER, 1, cv2.LINE_AA)

        # 4. Coordinate grid (METRIC ticks ONLY when verified metric!)
        if tog.show_grid:
            obj_limit_x = object_reliable_x_m if object_reliable_x_m is not None else valid_proj.get("object_reliable_x_m")
            self._draw_grid_and_axes(
                canvas,
                is_metric=is_metric,
                max_reliable_x=valid_proj.get("max_reliable_x_m"),
                object_reliable_x=obj_limit_x,
            )

        # 5. Lane geometry (distinguish observed segments vs fitted vs temporally predicted)
        for lane in data.get("lane_boundaries") or []:
            ev = str(lane.get("evidence_status", "missing_or_unresolved")).lower()
            if tog.show_observed_lane_points:
                obs_pts = lane.get("observed_segment_points_xy") or []
                for p in obs_pts:
                    px = self.xy_to_px(float(p[0]), float(p[1]))
                    if x0 <= px[0] <= x1 and y0 <= px[1] <= y1:
                        cv2.circle(canvas, px, 2, (248, 113, 113), -1)
            if tog.show_fitted_lanes:
                spts = lane.get("sampled_points_xy") or []
                px_pts = [self.xy_to_px(float(p[0]), float(p[1])) for p in spts]
                px_pts = [p for p in px_pts if x0 <= p[0] <= x1 and y0 <= p[1] <= y1]
                if len(px_pts) >= 2:
                    if ev == "temporally_predicted":
                        _draw_dashed_polyline(canvas, px_pts, _AMBER, thickness=2, dash_px=6, gap_px=5)
                    elif ev == "fitted_boundary":
                        col = _CYAN if is_metric else (196, 181, 253)
                        if lane.get("is_dashed"):
                            _draw_dashed_polyline(canvas, px_pts, col, thickness=2, dash_px=10, gap_px=6)
                        else:
                            arr = np.asarray(px_pts, dtype=np.int32).reshape(-1, 1, 2)
                            cv2.polylines(canvas, [arr], False, col, 2, cv2.LINE_AA)

        # 6. Optional independent Ground Truth markers (strictly visually distinct: green hollow diamonds)
        if tog.show_ground_truth and ground_truth_objects and is_metric:
            for gt in ground_truth_objects:
                gx, gy = gt.get("x_forward_m"), gt.get("y_lateral_m")
                if gx is None or gy is None:
                    continue
                px, py = self.xy_to_px(float(gx), float(gy))
                if x0 <= px <= x1 and y0 <= py <= y1:
                    diamond = np.array([[px, py - 6], [px + 6, py], [px, py + 6], [px - 6, py]], dtype=np.int32)
                    cv2.polylines(canvas, [diamond], True, (74, 222, 128), 2, cv2.LINE_AA)

        # 7. Spatial objects with history, uncertainty ellipses, estimated templates, non-overlapping labels
        sx, sy = self._meters_to_px_scale()
        placed_labels: list[tuple[int, int, int, int]] = []
        if tog.show_objects:
            for obj in data.get("spatial_objects") or []:
                ox, oy, obj_metric = _extract_xy(obj, spatial_mode)
                if ox is None or oy is None:
                    continue
                px, py = self.xy_to_px(ox, oy)
                if not (x0 <= px <= x1 and y0 <= py <= y1):
                    continue

                cls = str(obj.get("canonical_class", "car"))
                obs_st = str(obj.get("observation_status", "observed")).lower()
                is_pred = obs_st == "predicted"
                col = _AMBER if is_pred else _CLASS_COLORS_RGB.get(cls, _CYAN)

                # History trail
                if tog.show_history:
                    hist = obj.get("history_xy") or []
                    if len(hist) >= 2:
                        hpts = [self.xy_to_px(float(p[0]), float(p[1])) for p in hist]
                        hpts = [p for p in hpts if x0 <= p[0] <= x1 and y0 <= p[1] <= y1]
                        if len(hpts) >= 2:
                            arr = np.asarray(hpts, dtype=np.int32).reshape(-1, 1, 2)
                            cv2.polylines(canvas, [arr], False, col, 1, cv2.LINE_AA)

                # Uncertainty ellipse / error bounds (metric mode only — unclipped true scale)
                unc = obj.get("covariance_or_error_bounds") or {}
                if is_metric and tog.show_uncertainty:
                    bx = unc.get("bound_x_m") if unc.get("bound_x_m") is not None else unc.get("sigma_x_m")
                    by = unc.get("bound_y_m") if unc.get("bound_y_m") is not None else unc.get("sigma_y_m")
                    if bx is not None and by is not None and math.isfinite(float(bx)) and math.isfinite(float(by)) and float(bx) > 0 and float(by) > 0:
                        rx = max(3, int(round(float(by) * sx)))
                        ry = max(3, int(round(float(bx) * sy)))
                        roi = canvas[y0:y1, x0:x1]
                        overlay = roi.copy()
                        cv2.ellipse(overlay, (px - x0, py - y0), (rx, ry), 0, 0, 360, _AMBER, -1)
                        cv2.addWeighted(overlay, 0.16, roi, 0.84, 0.0, dst=roi)
                        cv2.ellipse(roi, (px - x0, py - y0), (rx, ry), 0, 0, 360, _AMBER, 1, cv2.LINE_AA)

                # Metric mode: estimated class footprint template; Non-metric mode: unitless glyph (never meter-valued)
                if is_metric:
                    fp = obj.get("estimated_footprint_lwh_m")
                    if fp and len(fp) >= 2:
                        length_m, width_m = float(fp[0]), float(fp[1])
                    else:
                        length_m, width_m = _DEFAULT_FOOTPRINTS_LW.get(cls, (3.8, 1.8))
                    hw_px = max(3, int(round(0.5 * width_m * sx)))
                    hl_px = max(4, int(round(0.5 * length_m * sy)))
                    if is_pred:
                        _draw_dashed_polyline(
                            canvas,
                            [(px - hw_px, py - hl_px), (px + hw_px, py - hl_px), (px + hw_px, py + hl_px), (px - hw_px, py + hl_px), (px - hw_px, py - hl_px)],
                            col,
                            thickness=2,
                            dash_px=4,
                            gap_px=3,
                        )
                    else:
                        cv2.rectangle(canvas, (px - hw_px, py - hl_px), (px + hw_px, py + hl_px), col, 2, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), 3, col, -1)
                else:
                    hw_px = 7
                    if is_pred:
                        pts_g = [(px, py - 7), (px + 7, py), (px, py + 7), (px - 7, py), (px, py - 7)]
                        _draw_dashed_polyline(canvas, pts_g, col, thickness=2, dash_px=4, gap_px=3)
                    else:
                        cv2.circle(canvas, (px, py), 7, col, 2, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), 3, col, -1)

                # Non-overlapping compact label
                if tog.show_labels:
                    tid = obj.get("source_track_id")
                    tid_str = f"#{tid}" if tid is not None else obj.get("object_id", "")[:6]
                    if is_metric:
                        lbl = f"{tid_str} {cls[:4]} {ox:.1f}m"
                    else:
                        lbl = f"{tid_str} {cls[:4]} [NM]"
                    if is_pred:
                        lbl += "*"
                    self._place_non_overlapping_label(canvas, lbl, px + hw_px + 3, py, col, placed_labels, (x0, y0, x1, y1))

        # 8. Ego vehicle fixed reference at (0, 0)
        ex, ey = self.xy_to_px(0.0, 0.0)
        ego_w = max(7, int(round(0.95 * sx)))
        ego_l = max(12, int(round(2.25 * sy)))
        cv2.rectangle(canvas, (ex - ego_w, ey - ego_l), (ex + ego_w, ey + ego_l), _EGO_FILL, -1)
        cv2.rectangle(canvas, (ex - ego_w, ey - ego_l), (ex + ego_w, ey + ego_l), _EGO_OUTLINE, 2, cv2.LINE_AA)
        cv2.arrowedLine(canvas, (ex, ey), (ex, max(y0 + 4, ey - ego_l - 12)), _EGO_OUTLINE, 2, tipLength=0.35)
        cv2.putText(canvas, "EGO", (ex - 12, min(y1 - 4, ey + ego_l + 12)), _FONT, 0.34, _TEXT_LIGHT, 1, cv2.LINE_AA)

        cv2.rectangle(canvas, (x0, y0), (x1, y1), (62, 76, 94), 1)
        if tog.show_header:
            self._draw_header_and_footer(canvas, data, is_metric, calib_status, ego_src)
        return self._banner_helper._apply_stamp(canvas) if stamp else canvas

    def _draw_grid_and_axes(
        self,
        canvas: np.ndarray,
        *,
        is_metric: bool,
        max_reliable_x: float | None,
        object_reliable_x: float | None = None,
    ) -> None:
        x0, y0, x1, y1 = self._plot_rect
        for xm in range(0, int(self.x_max) + 1, 5):
            _, py = self.xy_to_px(float(xm), 0.0)
            if y0 <= py <= y1:
                col = _GRID_MAJOR if xm % 10 == 0 else _GRID_MINOR
                cv2.line(canvas, (x0, py), (x1, py), col, 1)
                if xm % 10 == 0:
                    lbl = f"{xm}m" if is_metric else f"~{xm}"
                    cv2.putText(canvas, lbl, (4, py + 4), _FONT, 0.34, _TEXT_MUTED, 1, cv2.LINE_AA)

        for ym in range(int(self.y_min), int(self.y_max) + 1, 4):
            px, _ = self.xy_to_px(0.0, float(ym))
            if x0 <= px <= x1:
                col = _AXIS_COLOR if ym == 0 else _GRID_MINOR
                cv2.line(canvas, (px, y0), (px, y1), col, 1)
                if is_metric and ym % 4 == 0:
                    cv2.putText(canvas, f"{ym:+d}m", (px - 14, y1 + 13), _FONT, 0.32, _TEXT_MUTED, 1, cv2.LINE_AA)

        if not is_metric:
            _draw_label_pill(canvas, "NON-METRIC SCALE (UNMEASURED EXTRINSICS)", x0 + 6, y0 + 18, _AMBER, scale=0.36)

        if max_reliable_x is not None and math.isfinite(float(max_reliable_x)):
            _, py = self.xy_to_px(float(max_reliable_x), 0.0)
            if y0 <= py <= y1:
                _draw_dashed_polyline(canvas, [(x0, py), (x1, py)], _AMBER, thickness=1, dash_px=6, gap_px=5)
                tag = (
                    f"GROUND IPM CAP {float(max_reliable_x):.0f}m (OBJ UNCERT-GATED)"
                    if is_metric
                    else "NOMINAL IPM BOUND"
                )
                cv2.putText(canvas, tag, (x0 + 6, max(y0 + 30, py - 4)), _FONT, 0.30, _AMBER, 1, cv2.LINE_AA)

        if is_metric and object_reliable_x is not None and math.isfinite(float(object_reliable_x)):
            _, py_obj = self.xy_to_px(float(object_reliable_x), 0.0)
            if y0 <= py_obj <= y1:
                _draw_dashed_polyline(canvas, [(x0, py_obj), (x1, py_obj)], _CYAN, thickness=1, dash_px=4, gap_px=4)
                cv2.putText(
                    canvas,
                    f"OBJ SIGMA GATE ~{float(object_reliable_x):.1f}m (EST.)",
                    (x0 + 6, max(y0 + 42, py_obj - 4)),
                    _FONT,
                    0.30,
                    _CYAN,
                    1,
                    cv2.LINE_AA,
                )

    def _draw_unavailable_bev(
        self, canvas: np.ndarray, data: dict[str, Any], calib_status: str, spatial_mode: str
    ) -> None:
        x0, y0, x1, y1 = self._plot_rect
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (26, 22, 24), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), _RED, 2)
        cv2.putText(canvas, "METRIC BEV UNAVAILABLE", (max(x0 + 16, cx - 125), cy - 28), _FONT, 0.58, _RED, 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"Calibration: {calib_status.upper()} | Mode: {spatial_mode.upper()}",
            (max(x0 + 14, cx - 145), cy + 4),
            _FONT,
            0.40,
            _TEXT_LIGHT,
            1,
            cv2.LINE_AA,
        )
        n_img_only = len(data.get("image_plane_only_objects") or [])
        cv2.putText(
            canvas,
            f"Image-plane-only objects preserved: {n_img_only}",
            (max(x0 + 14, cx - 135), cy + 30),
            _FONT,
            0.38,
            _TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "No synthetic coordinates fabricated.",
            (max(x0 + 14, cx - 115), cy + 54),
            _FONT,
            0.38,
            _AMBER,
            1,
            cv2.LINE_AA,
        )

    def _place_non_overlapping_label(
        self,
        canvas: np.ndarray,
        text: str,
        x: int,
        y: int,
        bg_color: tuple[int, int, int],
        placed: list[tuple[int, int, int, int]],
        bounds: tuple[int, int, int, int],
    ) -> None:
        bx0, by0, bx1, by1 = bounds
        (tw, th), _ = cv2.getTextSize(text, _FONT, 0.34, 1)
        bw, bh = tw + 6, th + 5
        candidates = [(x, y), (x, y - bh - 2), (x, y + bh + 2), (x - bw - 14, y), (x - bw - 14, y - bh - 2)]
        chosen = None
        for cx, cy in candidates:
            rx0 = max(bx0 + 2, min(cx, bx1 - bw - 2))
            ry0 = max(by0 + 2, min(cy - bh // 2, by1 - bh - 2))
            rect = (rx0, ry0, rx0 + bw, ry0 + bh)
            if not any(
                not (rect[2] < p[0] or rect[0] > p[2] or rect[3] < p[1] or rect[1] > p[3]) for p in placed
            ):
                chosen = rect
                break
        if chosen is None:
            return
        placed.append(chosen)
        cv2.rectangle(canvas, (chosen[0], chosen[1]), (chosen[2], chosen[3]), bg_color, -1)
        cv2.putText(canvas, text, (chosen[0] + 3, chosen[3] - 3), _FONT, 0.34, (14, 18, 25), 1, cv2.LINE_AA)

    def _draw_header_and_footer(
        self,
        canvas: np.ndarray,
        data: dict[str, Any],
        is_metric: bool,
        calib_status: str,
        ego_src: str,
        *,
        effective_mode: str | None = None,
    ) -> None:
        eff = effective_mode if effective_mode is not None else ("metric_estimated" if is_metric else str(data.get("spatial_mode", "non_metric")).lower())
        mode_str = "METRIC EST." if is_metric else eff.upper()
        cam_id = str(data.get("camera_profile_id", "unknown"))
        fid = data.get("frame_id", 0)
        ts = float(data.get("source_timestamp", 0.0))
        title = f"SCIENTIFIC BEV | {mode_str} | #{fid} t={ts:.2f}s"
        sub = f"Cam:{cam_id} ({calib_status.upper()}) | Pose:{ego_src}"
        cv2.putText(canvas, title[:56], (8, 18), _FONT, 0.42, _TEXT_LIGHT, 1, cv2.LINE_AA)
        cv2.putText(canvas, sub[:66], (8, 36), _FONT, 0.34, _TEXT_MUTED, 1, cv2.LINE_AA)

        # Freshness / topology summary
        topo = str(data.get("lane_topology_status", "unknown")).upper()
        n_sp = 0 if eff == "image_plane_only" else len(data.get("spatial_objects") or [])
        n_im = len(data.get("image_plane_only_objects") or [])
        n_sup = len([d for d in (data.get("suppressed_ego_detections") or []) if d.get("suppressed")])
        line3 = f"Lanes:{topo} | Obj:{n_sp} BEV / {n_im} ImgOnly | EgoSupp:{n_sup}"
        cv2.putText(canvas, line3[:66], (8, 52), _FONT, 0.33, _CYAN if is_metric else _AMBER, 1, cv2.LINE_AA)

        # Bottom legend
        ly = self.bev_h - 10
        cv2.putText(
            canvas,
            "Solid=Obs  Dashed=Pred  Amber=Uncert  Road!=FreeSpace  Templates=Est",
            (6, ly),
            _FONT,
            0.30,
            _TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

    def render_side_by_side(
        self,
        camera_rgb: np.ndarray,
        scene: Any,
        *,
        toggles: BEVOverlayToggles | None = None,
        bev_road_mask: np.ndarray | None = None,
        bev_grid_bounds: tuple[float, float, float, float] | None = None,
        ground_truth_objects: Sequence[Mapping[str, Any]] | None = None,
        object_reliable_x_m: float | None = None,
        camera_title: str = "CAMERA VIEW (MODEL PREDICTIONS)",
        stamp: bool = True,
    ) -> np.ndarray:
        """Compose side-by-side camera view + 2D scientific BEV panel with research warning banner."""
        bev = self.render_bev(
            scene,
            toggles=toggles,
            bev_road_mask=bev_road_mask,
            bev_grid_bounds=bev_grid_bounds,
            ground_truth_objects=ground_truth_objects,
            object_reliable_x_m=object_reliable_x_m,
            stamp=False,
        )
        ch, cw = camera_rgb.shape[:2]
        target_h = bev.shape[0]
        target_w = max(320, int(round(cw * (target_h / max(1, ch)))))
        # Clamp extreme wide aspect ratios nicely while keeping undistorted aspect via letterbox if needed
        if target_w > 960:
            scale = 960.0 / cw
            new_h = max(120, int(round(ch * scale)))
            cam_resized = cv2.resize(camera_rgb, (960, new_h), interpolation=cv2.INTER_LINEAR)
            cam_panel = np.full((target_h, 960, 3), _BG_COLOR, dtype=np.uint8)
            y_off = (target_h - new_h) // 2
            cam_panel[y_off : y_off + new_h, :] = cam_resized
        else:
            cam_panel = cv2.resize(camera_rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        _draw_label_pill(cam_panel, camera_title, 10, 24, (30, 41, 59), fg_color=_TEXT_LIGHT, scale=0.44)
        combined = np.hstack((cam_panel, bev))
        if stamp:
            return self._banner_helper._apply_stamp(combined)
        return combined
