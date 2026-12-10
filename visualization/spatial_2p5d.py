"""AURA Drive — Phase 03 Lightweight 2.5D Spatial Visualization Renderer (Workstream M / T-306).

Renders a minimal dark autonomous-driving research scene strictly driven by actual
BEVSceneFrame v3.0.0 data (never hardcoded vehicles, lanes, or motion):
- Neutral charcoal road surface, white/pale-gray ego vehicle, muted cyan/teal observed
  objects, amber uncertainty rings and temporally predicted dashed ghosts.
- Simplified class-based 3D wireframe+shaded bounding templates explicitly labeled
  ESTIMATED TEMPLATES (never implying measured physical dimensions or headings).
- Supports perspective and orthographic camera projections with yaw/pitch/zoom controls.
- Deterministic RGB uint8 output suitable for fast offline MP4 video export and testing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from inference.visualizer_v2 import PHASE02_STAMP, PerceptionVisualizerV2, _draw_label_pill
from visualization.bev_2d import _DEFAULT_FOOTPRINTS_LW, _as_dict, _extract_xy

_FONT = cv2.FONT_HERSHEY_SIMPLEX

_BG_TOP = (10, 14, 20)
_BG_BOT = (17, 22, 30)
_ROAD_CHARCOAL = (34, 40, 48)
_GRID_LINE = (44, 52, 64)
_EGO_WHITE = (232, 238, 245)
_EGO_SIDE = (182, 194, 208)
_EGO_ROOF = (245, 249, 252)
_CYAN_OBS = (56, 200, 210)
_CYAN_SIDE = (32, 134, 148)
_AMBER_UNC = (245, 165, 36)
_AMBER_SIDE = (178, 114, 24)
_PED_GOLD = (240, 200, 72)
_CYCLIST_TEAL = (52, 211, 153)
_TEXT_LIGHT = (232, 238, 245)
_TEXT_MUTED = (148, 163, 184)

_DEFAULT_HEIGHTS_M: dict[str, float] = {
    "car": 1.50,
    "truck": 2.90,
    "bus": 3.10,
    "cyclist": 1.65,
    "motorcyclist": 1.55,
    "bicycle": 1.10,
    "motorcycle": 1.20,
    "person": 1.70,
}


@dataclass(frozen=True)
class Spatial2p5DCamera:
    """Configurable perspective or orthographic camera viewing the ego vehicle scene."""

    mode: str = "perspective"  # "perspective" or "orthographic"
    eye_x_m: float = -10.5
    eye_y_m: float = 0.0
    eye_z_m: float = 8.5
    look_x_m: float = 16.0
    look_y_m: float = 0.0
    look_z_m: float = 0.4
    fov_deg: float = 52.0
    ortho_span_m: float = 42.0

    def __post_init__(self) -> None:
        if self.mode not in ("perspective", "orthographic"):
            raise ValueError(f"Unsupported 2.5D camera mode: {self.mode!r}")


class Spatial2p5DRenderer:
    """Lightweight CPU 2.5D painter's-algorithm renderer driven strictly by BEVSceneFrame."""

    def __init__(
        self,
        size_wh: tuple[int, int] = (960, 540),
        camera: Spatial2p5DCamera | None = None,
        stamp_text: str = PHASE02_STAMP,
    ) -> None:
        self.width, self.height = int(size_wh[0]), int(size_wh[1])
        self.camera = camera or Spatial2p5DCamera()
        self.stamp_text = stamp_text
        self._banner_helper = PerceptionVisualizerV2(stamp_text=stamp_text)
        self._bg_cache = self._build_gradient_bg()

    def _build_gradient_bg(self) -> np.ndarray:
        t = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None, None]
        top = np.asarray(_BG_TOP, dtype=np.float32)[None, None, :]
        bot = np.asarray(_BG_BOT, dtype=np.float32)[None, None, :]
        return np.rint(top * (1.0 - t) + bot * t).astype(np.uint8).repeat(self.width, axis=1)

    def _build_view_basis(self, cam: Spatial2p5DCamera) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eye = np.array([cam.eye_x_m, cam.eye_y_m, cam.eye_z_m], dtype=np.float64)
        target = np.array([cam.look_x_m, cam.look_y_m, cam.look_z_m], dtype=np.float64)
        fwd = target - eye
        fwd = fwd / max(1e-9, float(np.linalg.norm(fwd)))
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(fwd, world_up))) > 0.995:
            world_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        right = np.cross(fwd, world_up)
        right = right / max(1e-9, float(np.linalg.norm(right)))
        up = np.cross(right, fwd)
        return eye, right, up, fwd

    def project_points(
        self, pts_xyz: np.ndarray, cam: Spatial2p5DCamera | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project (N, 3) vehicle-frame points into (N, 2) screen pixels, depths, and valid mask."""
        c = cam or self.camera
        eye, right, up, fwd = self._build_view_basis(c)
        rel = np.asarray(pts_xyz, dtype=np.float64) - eye[None, :]
        cx = rel @ right
        cy = rel @ up
        cz = rel @ fwd

        if c.mode == "perspective":
            valid = cz > 0.35
            f = 0.5 * self.height / math.tan(math.radians(c.fov_deg) * 0.5)
            z_safe = np.where(valid, cz, 1.0)
            u = self.width * 0.5 + f * (cx / z_safe)
            v = self.height * 0.54 - f * (cy / z_safe)
        else:
            valid = np.isfinite(cz)
            scale = self.height / max(1.0, c.ortho_span_m)
            u = self.width * 0.5 + cx * scale
            v = self.height * 0.52 - cy * scale

        uv = np.column_stack((u, v))
        return uv, cz, valid

    def _draw_3d_polyline(
        self,
        canvas: np.ndarray,
        pts_xyz: np.ndarray,
        color: tuple[int, int, int],
        thickness: int = 2,
        cam: Spatial2p5DCamera | None = None,
        dashed: bool = False,
    ) -> None:
        uv, _, valid = self.project_points(pts_xyz, cam)
        for i in range(len(uv) - 1):
            if not (valid[i] and valid[i + 1]):
                continue
            if dashed and (i % 2 == 1):
                continue
            p0 = (int(round(uv[i, 0])), int(round(uv[i, 1])))
            p1 = (int(round(uv[i + 1, 0])), int(round(uv[i + 1, 1])))
            cv2.line(canvas, p0, p1, color, thickness, cv2.LINE_AA)

    def _draw_3d_box_template(
        self,
        canvas: np.ndarray,
        x_center: float,
        y_center: float,
        length_m: float,
        width_m: float,
        height_m: float,
        top_color: tuple[int, int, int],
        side_color: tuple[int, int, int],
        edge_color: tuple[int, int, int],
        *,
        cam: Spatial2p5DCamera | None = None,
        alpha: float = 0.88,
        wireframe_only: bool = False,
    ) -> tuple[int, int] | None:
        hl, hw = 0.5 * length_m, 0.5 * width_m
        corners = np.array(
            [
                [x_center - hl, y_center - hw, 0.0],
                [x_center + hl, y_center - hw, 0.0],
                [x_center + hl, y_center + hw, 0.0],
                [x_center - hl, y_center + hw, 0.0],
                [x_center - hl, y_center - hw, height_m],
                [x_center + hl, y_center - hw, height_m],
                [x_center + hl, y_center + hw, height_m],
                [x_center - hl, y_center + hw, height_m],
            ],
            dtype=np.float64,
        )
        uv, cz, valid = self.project_points(corners, cam)
        if not np.all(valid):
            return None
        pts_i = np.rint(uv).astype(np.int32)

        faces = [
            ([0, 1, 5, 4], side_color),
            ([1, 2, 6, 5], side_color),
            ([2, 3, 7, 6], side_color),
            ([3, 0, 4, 7], side_color),
            ([4, 5, 6, 7], top_color),
        ]
        # Painter's order: draw farthest faces first
        faces.sort(key=lambda item: float(np.mean(cz[item[0]])), reverse=True)
        if not wireframe_only:
            overlay = canvas.copy()
            for idxs, fcol in faces:
                cv2.fillConvexPoly(overlay, pts_i[idxs], fcol, cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)

        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for a, b in edges:
            cv2.line(canvas, tuple(pts_i[a]), tuple(pts_i[b]), edge_color, 1, cv2.LINE_AA)

        top_center = (int(round(np.mean(uv[4:8, 0]))), int(round(np.min(uv[4:8, 1]))))
        return top_center

    def _draw_ground_ring(
        self,
        canvas: np.ndarray,
        x_center: float,
        y_center: float,
        rx_m: float,
        ry_m: float,
        color: tuple[int, int, int],
        cam: Spatial2p5DCamera | None = None,
    ) -> None:
        angles = np.linspace(0.0, 2.0 * math.pi, 28)
        ring = np.column_stack(
            (
                x_center + rx_m * np.cos(angles),
                y_center + ry_m * np.sin(angles),
                np.full_like(angles, 0.03),
            )
        )
        self._draw_3d_polyline(canvas, ring, color, thickness=1, cam=cam, dashed=False)

    def render(
        self,
        scene: Any,
        *,
        camera: Spatial2p5DCamera | None = None,
        ground_truth_objects: Sequence[Mapping[str, Any]] | None = None,
        stamp: bool = True,
    ) -> np.ndarray:
        """Render a single 2.5D spatial research visualization frame (RGB uint8)."""
        cam = camera or self.camera
        data = _as_dict(scene)
        spatial_mode = str(data.get("spatial_mode", "image_plane_only")).lower()
        calib_status = str(data.get("calibration_status", "missing")).lower()
        is_metric = spatial_mode == "metric_estimated" and calib_status == "verified"
        is_non_metric = spatial_mode == "non_metric" and calib_status == "estimated"

        canvas = self._bg_cache.copy()

        eff_mode = "metric_estimated" if is_metric else ("non_metric" if is_non_metric else "image_plane_only")
        if not (is_metric or is_non_metric):
            cv2.putText(
                canvas,
                "2.5D SPATIAL VIEW SUSPENDED — CALIBRATION MISSING / IMAGE-PLANE ONLY",
                (max(20, self.width // 2 - 315), self.height // 2 - 12),
                _FONT,
                0.56,
                _AMBER_UNC,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "AURA Drive never fabricates 3D road geometry without calibration.",
                (max(20, self.width // 2 - 235), self.height // 2 + 22),
                _FONT,
                0.44,
                _TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )
            self._draw_hud(canvas, data, cam, False, calib_status, effective_mode=eff_mode)
            return self._banner_helper._apply_stamp(canvas) if stamp else canvas

        # 1. Neutral charcoal ground plane & subtle grid
        road_quad = np.array(
            [[-4.0, -14.0, 0.0], [52.0, -14.0, 0.0], [52.0, 14.0, 0.0], [-4.0, 14.0, 0.0]],
            dtype=np.float64,
        )
        uv_road, _, val_road = self.project_points(road_quad, cam)
        if np.all(val_road):
            cv2.fillConvexPoly(canvas, np.rint(uv_road).astype(np.int32), _ROAD_CHARCOAL, cv2.LINE_AA)

        # Valid FOV ground polygon highlight
        valid_proj = data.get("valid_projection_region") or {}
        fov_poly = valid_proj.get("fov_polygon_xy") or []
        if len(fov_poly) >= 3:
            fpts = np.array([[float(p[0]), float(p[1]), 0.01] for p in fov_poly], dtype=np.float64)
            fuv, _, fval = self.project_points(fpts, cam)
            if np.all(fval):
                ov = canvas.copy()
                cv2.fillPoly(ov, [np.rint(fuv).astype(np.int32)], (42, 52, 64))
                cv2.addWeighted(ov, 0.55, canvas, 0.45, 0.0, dst=canvas)
                cv2.polylines(canvas, [np.rint(fuv).astype(np.int32)], True, (74, 102, 128), 1, cv2.LINE_AA)

        # Ground reference grid lines
        for xm in range(0, 55, 5):
            line = np.array([[float(xm), -14.0, 0.01], [float(xm), 14.0, 0.01]], dtype=np.float64)
            self._draw_3d_polyline(canvas, line, _GRID_LINE, thickness=1, cam=cam)
            if is_metric and xm % 10 == 0 and xm > 0:
                p_uv, _, p_val = self.project_points(np.array([[float(xm), 11.8, 0.02]]), cam)
                if p_val[0]:
                    cv2.putText(
                        canvas,
                        f"{xm}m",
                        (int(round(p_uv[0, 0])), int(round(p_uv[0, 1]))),
                        _FONT,
                        0.36,
                        _TEXT_MUTED,
                        1,
                        cv2.LINE_AA,
                    )
        for ym in (-12, -8, -4, 0, 4, 8, 12):
            line = np.array([[-2.0, float(ym), 0.01], [52.0, float(ym), 0.01]], dtype=np.float64)
            self._draw_3d_polyline(canvas, line, _GRID_LINE, thickness=1, cam=cam)

        # 2. Lane ribbons (observed vs fitted vs temporally predicted)
        for lane in data.get("lane_boundaries") or []:
            spts = lane.get("sampled_points_xy") or []
            if len(spts) < 2:
                continue
            ev = str(lane.get("evidence_status", "missing_or_unresolved")).lower()
            pts3 = np.array([[float(p[0]), float(p[1]), 0.04] for p in spts], dtype=np.float64)
            if ev == "temporally_predicted":
                self._draw_3d_polyline(canvas, pts3, _AMBER_UNC, thickness=2, cam=cam, dashed=True)
            else:
                col = _CYAN_OBS if is_metric else (186, 172, 248)
                self._draw_3d_polyline(canvas, pts3, col, thickness=3, cam=cam, dashed=bool(lane.get("is_dashed")))

        # 3. Collect all 3D template entities and sort back-to-front by camera depth
        eye, _, _, fwd = self._build_view_basis(cam)
        renderables: list[tuple[float, str, dict[str, Any]]] = []

        # Ego vehicle at (0, 0)
        ego_depth = float((np.array([0.0, 0.0, 0.7]) - eye) @ fwd)
        renderables.append((ego_depth, "ego", {}))

        # Optional GT markers
        if ground_truth_objects and is_metric:
            for gt in ground_truth_objects:
                gx, gy = gt.get("x_forward_m"), gt.get("y_lateral_m")
                if gx is None or gy is None:
                    continue
                d = float((np.array([float(gx), float(gy), 0.5]) - eye) @ fwd)
                renderables.append((d, "gt", dict(gt)))

        for obj in data.get("spatial_objects") or []:
            ox, oy, _ = _extract_xy(obj, spatial_mode)
            if ox is None or oy is None:
                continue
            d = float((np.array([ox, oy, 0.7]) - eye) @ fwd)
            renderables.append((d, "obj", {"obj": obj, "x": ox, "y": oy}))

        renderables.sort(key=lambda item: item[0], reverse=True)

        for _, kind, payload in renderables:
            if kind == "ego":
                # Lower body + slightly inset pale cabin roof for clean modern research silhouette
                self._draw_3d_box_template(
                    canvas, 0.0, 0.0, 4.4, 1.85, 0.85, _EGO_WHITE, _EGO_SIDE, (120, 178, 218), cam=cam, alpha=0.95
                )
                self._draw_3d_box_template(
                    canvas, -0.25, 0.0, 2.2, 1.50, 1.42, _EGO_ROOF, (206, 216, 228), (140, 196, 232), cam=cam, alpha=0.92
                )
            elif kind == "gt":
                gx, gy = float(payload["x_forward_m"]), float(payload["y_lateral_m"])
                self._draw_ground_ring(canvas, gx, gy, 0.9, 0.9, (74, 222, 128), cam=cam)
            else:
                obj = payload["obj"]
                ox, oy = float(payload["x"]), float(payload["y"])
                cls = str(obj.get("canonical_class", "car"))
                is_pred = str(obj.get("observation_status", "observed")).lower() == "predicted"

                # Uncertainty ring on road surface (metric mode only — true unclipped bounds)
                unc = obj.get("covariance_or_error_bounds") or {}
                if is_metric:
                    bx = unc.get("bound_x_m") if unc.get("bound_x_m") is not None else unc.get("sigma_x_m")
                    by = unc.get("bound_y_m") if unc.get("bound_y_m") is not None else unc.get("sigma_y_m")
                    if bx is not None and by is not None and math.isfinite(float(bx)) and math.isfinite(float(by)) and float(bx) > 0 and float(by) > 0:
                        self._draw_ground_ring(
                            canvas, ox, oy, max(0.35, float(bx)), max(0.35, float(by)), _AMBER_UNC, cam=cam
                        )

                # History ribbon
                hist = obj.get("history_xy") or []
                if len(hist) >= 2:
                    h3 = np.array([[float(p[0]), float(p[1]), 0.06] for p in hist], dtype=np.float64)
                    self._draw_3d_polyline(canvas, h3, _AMBER_UNC if is_pred else _CYAN_OBS, thickness=2, cam=cam)

                if is_pred:
                    top_c, side_c, edge_c = _AMBER_UNC, _AMBER_SIDE, (255, 214, 102)
                elif cls == "person":
                    top_c, side_c, edge_c = _PED_GOLD, (176, 142, 42), (255, 232, 140)
                elif cls in ("cyclist", "motorcyclist", "bicycle", "motorcycle"):
                    top_c, side_c, edge_c = _CYCLIST_TEAL, (28, 146, 108), (134, 239, 172)
                else:
                    top_c, side_c, edge_c = _CYAN_OBS, _CYAN_SIDE, (125, 232, 240)

                if is_metric:
                    fp = obj.get("estimated_footprint_lwh_m")
                    if fp and len(fp) >= 3:
                        l_m, w_m, h_m = float(fp[0]), float(fp[1]), float(fp[2])
                    else:
                        l_m, w_m = _DEFAULT_FOOTPRINTS_LW.get(cls, (4.2, 1.85))
                        h_m = _DEFAULT_HEIGHTS_M.get(cls, 1.50)

                    anchor = self._draw_3d_box_template(
                        canvas,
                        ox,
                        oy,
                        l_m,
                        w_m,
                        h_m,
                        top_c,
                        side_c,
                        edge_c,
                        cam=cam,
                        alpha=0.55 if is_pred else 0.80,
                        wireframe_only=is_pred,
                    )
                else:
                    # Non-metric mode: unitless beacon pin glyph (never meter-valued vehicle templates)
                    p_uv, _, p_val = self.project_points(np.array([[ox, oy, 0.05], [ox, oy, 1.0]]), cam)
                    anchor = None
                    if np.all(p_val):
                        b_pt = (int(round(p_uv[0, 0])), int(round(p_uv[0, 1])))
                        t_pt = (int(round(p_uv[1, 0])), int(round(p_uv[1, 1])))
                        cv2.circle(canvas, b_pt, 6, edge_c, 2, cv2.LINE_AA)
                        cv2.line(canvas, b_pt, t_pt, top_c, 2, cv2.LINE_AA)
                        cv2.circle(canvas, t_pt, 4, top_c, -1, cv2.LINE_AA)
                        anchor = (t_pt[0], t_pt[1] - 6)
                if anchor is not None and 8 < anchor[0] < self.width - 70 and 45 < anchor[1] < self.height - 30:
                    tid = obj.get("source_track_id")
                    tag = f"#{tid}" if tid is not None else obj.get("object_id", "")[:5]
                    dist_txt = f"{ox:.1f}m" if is_metric else "NM"
                    _draw_label_pill(
                        canvas,
                        f"{tag} {cls[:4]} {dist_txt}" + (" [PRED]" if is_pred else ""),
                        anchor[0] - 26,
                        anchor[1] - 4,
                        edge_c,
                        scale=0.34,
                    )

        self._draw_hud(canvas, data, cam, is_metric, calib_status, effective_mode=eff_mode)
        return self._banner_helper._apply_stamp(canvas) if stamp else canvas

    def _draw_hud(
        self,
        canvas: np.ndarray,
        data: dict[str, Any],
        cam: Spatial2p5DCamera,
        is_metric: bool,
        calib_status: str,
        *,
        effective_mode: str = "image_plane_only",
    ) -> None:
        fid = data.get("frame_id", 0)
        ts = float(data.get("source_timestamp", 0.0))
        cam_id = str(data.get("camera_profile_id", "unknown"))
        pose_src = str(data.get("ego_motion_source", "unavailable"))
        mode_tag = "METRIC EST." if is_metric else effective_mode.upper()

        _draw_label_pill(
            canvas,
            f"AURA 2.5D SPATIAL VIEW ({cam.mode.upper()}) | {mode_tag} | #{fid} t={ts:.2f}s",
            12,
            24,
            (26, 35, 48),
            fg_color=_TEXT_LIGHT,
            scale=0.44,
        )
        sub = f"Cam: {cam_id} ({calib_status.upper()}) | Pose: {pose_src} | Templates: ESTIMATED CLASS SHAPES (NOT MEASURED)"
        cv2.putText(canvas, sub, (14, self.height - 12), _FONT, 0.36, _TEXT_MUTED, 1, cv2.LINE_AA)
        if not is_metric:
            _draw_label_pill(canvas, "NON-METRIC VISUALIZATION MODE", self.width - 240, 24, _AMBER_UNC, scale=0.38)
