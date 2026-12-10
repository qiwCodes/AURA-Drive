"""Scientific 2D, lightweight 2.5D, and combined planning visualizer (Workstream N).

Visual grammar (dark technical research aesthetic, non-saturated, high clarity):
- Neutral dark slate road surface
- White/pale-gray simulated ego vehicle
- Cyan/teal selected trajectory candidate
- Muted gray feasible alternative candidates
- Red rejected candidates
- Amber/orange unknown/occluded regions & nominal uncertainty envelopes
- Mandatory watermark:
    - Synthetic planning:  `SIMULATION ONLY — EXPERIMENTAL PLANNING`
    - Real-data replay:    `EXPERIMENTAL OFFLINE PERCEPTION — NOT DRIVING GUIDANCE` (ZERO trajectories!)
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np

from src.contracts.planning import (
    BehaviorState,
    PlanningResult,
    RealReplayEligibilityReport,
    SpatialEvidenceState,
)
from src.planning.occupancy import STATE_TO_CODE, OccupancyGrid2D, oriented_box_corners
from simulation.scenario_runner.runner import ScenarioStepRecord
from simulation.scenarios.manifests import ScenarioManifest

SYNTHETIC_WATERMARK = "SIMULATION ONLY - EXPERIMENTAL PLANNING"
REAL_REPLAY_WATERMARK = "EXPERIMENTAL OFFLINE PERCEPTION - NOT DRIVING GUIDANCE"

# BGR palette (OpenCV uses BGR)
_BG_DARK = (24, 20, 16)
_PANEL_BG = (34, 28, 22)
_BORDER = (72, 64, 56)
_TEXT_MAIN = (242, 240, 236)
_TEXT_MUTED = (176, 170, 162)
_EGO_FILL = (242, 240, 235)
_EGO_EDGE = (255, 255, 255)
_SEL_CYAN = (228, 208, 46)
_ALT_GRAY = (130, 122, 114)
_REJ_RED = (72, 72, 230)
_AMBER = (36, 162, 242)
_AMBER_DARK = (24, 92, 148)
_OBS_BLUE = (232, 168, 66)
_VRU_CORAL = (132, 116, 248)
_GT_GREEN = (98, 214, 112)
_REF_LINE = (165, 195, 215)

# Occupancy BGR color lookup by SpatialEvidenceState code
_OCC_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    STATE_TO_CODE[SpatialEvidenceState.UNKNOWN]: (28, 68, 108),  # muted amber-brown
    STATE_TO_CODE[SpatialEvidenceState.KNOWN_FREE_SIMULATION]: (48, 40, 34),  # neutral road slate
    STATE_TO_CODE[SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD]: (62, 54, 40),  # slightly cool slate (distinct!)
    STATE_TO_CODE[SpatialEvidenceState.OCCLUDED]: (24, 88, 138),  # deeper amber occlusion shadow
    STATE_TO_CODE[SpatialEvidenceState.OUTSIDE_VALID_RANGE]: (22, 22, 24),  # dark outer region
    STATE_TO_CODE[SpatialEvidenceState.OCCUPIED]: (58, 58, 126),  # dark crimson occupied footprint
}


def _put_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float = 0.45,
    color: tuple[int, int, int] = _TEXT_MAIN,
    thickness: int = 1,
) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_header_banner(img: np.ndarray, title: str, watermark: str, accent_bgr: tuple[int, int, int]) -> None:
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 34), (18, 16, 14), -1)
    cv2.line(img, (0, 34), (w, 34), accent_bgr, 2)
    _put_text(img, title, (12, 22), 0.52, _TEXT_MAIN, 1)
    (tw, _), _ = cv2.getTextSize(watermark, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
    cv2.rectangle(img, (w - tw - 24, 5), (w - 8, 29), accent_bgr, -1)
    _put_text(img, watermark, (w - tw - 16, 22), 0.50, (12, 12, 12), 2)


def _world_to_ego(x: float, y: float, ex: float, ey: float, eyaw: float) -> tuple[float, float]:
    dx, dy = x - ex, y - ey
    c, s = math.cos(eyaw), math.sin(eyaw)
    return dx * c + dy * s, -dx * s + dy * c


def _draw_2d_canvas(
    record: ScenarioStepRecord,
    manifest: ScenarioManifest,
    width: int = 620,
    height: int = 580,
    show_gt_overlay: bool = True,
) -> np.ndarray:
    """Render ego-centered scientific 2D BEV planning canvas (forward UP, left LEFT)."""
    canvas = np.full((height, width, 3), _BG_DARK, dtype=np.uint8)
    ego = record.ego_true
    res = record.result
    art = record.artifacts

    x_min, x_max = -6.0, 50.0
    y_min, y_max = -15.0, 15.0
    margin_l, margin_r, margin_t, margin_b = 46, 16, 26, 36
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    def ego_to_px(ex: float, ey: float) -> tuple[int, int]:
        # +x forward -> top; +y left -> left
        u = margin_l + int(round((y_max - ey) / (y_max - y_min) * plot_w))
        v = margin_t + int(round((x_max - ex) / (x_max - x_min) * plot_h))
        return u, v

    # 1. Rasterize occupancy grid background directly inside plot area
    occ_grid: OccupancyGrid2D | None = art.occupancy_grid
    if occ_grid is not None:
        gh, gw = occ_grid.grid.shape
        occ_rgb = np.zeros((gh, gw, 3), dtype=np.uint8)
        for code, bgr in _OCC_COLORS_BGR.items():
            occ_rgb[occ_grid.grid == code] = bgr
        # Map occ_grid physical bounds onto our plot canvas
        u0, v0 = ego_to_px(occ_grid.config.x_max_m, occ_grid.config.y_max_m)
        u1, v1 = ego_to_px(occ_grid.config.x_min_m, occ_grid.config.y_min_m)
        x0p, x1p = max(margin_l, min(u0, u1)), min(margin_l + plot_w, max(u0, u1))
        y0p, y1p = max(margin_t, min(v0, v1)), min(margin_t + plot_h, max(v0, v1))
        if x1p > x0p and y1p > y0p:
            # Sample grid cells corresponding to visible plot rectangle
            xs_lin = np.linspace(
                x_max - (y0p - margin_t) / plot_h * (x_max - x_min),
                x_max - (y1p - margin_t) / plot_h * (x_max - x_min),
                y1p - y0p,
            )
            ys_lin = np.linspace(
                y_max - (x0p - margin_l) / plot_w * (y_max - y_min),
                y_max - (x1p - margin_l) / plot_w * (y_max - y_min),
                x1p - x0p,
            )
            rr = np.floor((occ_grid.config.x_max_m - xs_lin) / occ_grid.config.resolution_m).astype(np.int32)
            cc = np.floor((occ_grid.config.y_max_m - ys_lin) / occ_grid.config.resolution_m).astype(np.int32)
            valid_r = (rr >= 0) & (rr < gh)
            valid_c = (cc >= 0) & (cc < gw)
            rr_s = np.clip(rr, 0, gh - 1)
            cc_s = np.clip(cc, 0, gw - 1)
            patch = occ_rgb[rr_s[:, None], cc_s[None, :]]
            oob = ~(valid_r[:, None] & valid_c[None, :])
            patch[oob] = _OCC_COLORS_BGR[STATE_TO_CODE[SpatialEvidenceState.OUTSIDE_VALID_RANGE]]
            canvas[y0p:y1p, x0p:x1p] = patch

    # 2. Range rings & coordinate grid lines
    for rx in range(0, 51, 10):
        _, vy = ego_to_px(float(rx), 0.0)
        if margin_t <= vy <= margin_t + plot_h:
            cv2.line(canvas, (margin_l, vy), (margin_l + plot_w, vy), (62, 58, 52), 1)
            _put_text(canvas, f"{rx}m", (6, vy + 4), 0.36, _TEXT_MUTED)
    for ry in (-10, -5, 0, 5, 10):
        ux, _ = ego_to_px(0.0, float(ry))
        if margin_l <= ux <= margin_l + plot_w:
            cv2.line(canvas, (ux, margin_t), (ux, margin_t + plot_h), (52, 48, 44), 1)
            _put_text(canvas, f"{ry:+d}", (ux - 10, height - 14), 0.34, _TEXT_MUTED)

    # Reliable object range line
    occ_ev = record.context.occupancy_evidence
    if occ_ev is not None and occ_ev.outside_valid_range_x_m is not None:
        rrx = float(occ_ev.outside_valid_range_x_m)
        if x_min <= rrx <= x_max:
            _, vy = ego_to_px(rrx, 0.0)
            cv2.line(canvas, (margin_l, vy), (margin_l + plot_w, vy), _AMBER, 1, cv2.LINE_AA)
            _put_text(canvas, f"VALID RANGE CAP {rrx:.0f}m", (margin_l + 6, max(margin_t + 14, vy - 5)), 0.37, _AMBER)

    # 3. Reference path & corridor boundaries
    ref_pts = np.asarray(manifest.reference_path_xy, dtype=np.float64)
    ref_ego = np.array([_world_to_ego(p[0], p[1], ego.x_m, ego.y_m, ego.yaw_rad) for p in ref_pts])
    diffs = np.gradient(ref_ego, axis=0)
    yaws_r = np.arctan2(diffs[:, 1], diffs[:, 0])
    nx_r, ny_r = -np.sin(yaws_r), np.cos(yaws_r)
    hw = manifest.corridor_half_width_m
    for side in (-1.0, 1.0):
        b_pts = np.array([ego_to_px(ref_ego[i, 0] + side * hw * nx_r[i], ref_ego[i, 1] + side * hw * ny_r[i]) for i in range(len(ref_ego))], dtype=np.int32)
        cv2.polylines(canvas, [b_pts], False, (105, 115, 125), 1, cv2.LINE_AA)
    c_pts = np.array([ego_to_px(p[0], p[1]) for p in ref_ego], dtype=np.int32)
    cv2.polylines(canvas, [c_pts], False, _REF_LINE, 1, cv2.LINE_AA)

    # 4. Unknown polygons highlighted with amber dashed edge
    for upoly in manifest.unknown_regions_xy:
        u_ego = [_world_to_ego(p[0], p[1], ego.x_m, ego.y_m, ego.yaw_rad) for p in upoly]
        pts_u = np.array([ego_to_px(p[0], p[1]) for p in u_ego], dtype=np.int32)
        cv2.polylines(canvas, [pts_u], True, _AMBER, 2, cv2.LINE_AA)
        cx_u = float(np.mean([p[0] for p in u_ego]))
        cy_u = float(np.mean([p[1] for p in u_ego]))
        if x_min <= cx_u <= x_max:
            pu = ego_to_px(cx_u, cy_u)
            _put_text(canvas, "UNKNOWN SPACE", (max(margin_l + 6, pu[0] - 48), pu[1]), 0.40, _AMBER, 1)

    # 5. Candidate trajectories: rejected (red), feasible alternatives (muted gray), selected (cyan)
    sel_id = res.selected_candidate.candidate_id if res.selected_candidate is not None else None
    for cand in art.evaluated_candidates:
        if cand.candidate_id == sel_id:
            continue
        pts_c = np.array(
            [ego_to_px(*_world_to_ego(p.x_m, p.y_m, ego.x_m, ego.y_m, ego.yaw_rad)) for p in cand.points],
            dtype=np.int32,
        )
        if not cand.is_feasible:
            cv2.polylines(canvas, [pts_c], False, _REJ_RED, 1, cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [pts_c], False, _ALT_GRAY, 1, cv2.LINE_AA)

    if res.selected_candidate is not None:
        pts_sel = np.array(
            [ego_to_px(*_world_to_ego(p.x_m, p.y_m, ego.x_m, ego.y_m, ego.yaw_rad)) for p in res.selected_candidate.points],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pts_sel], False, _SEL_CYAN, 3, cv2.LINE_AA)
        for p in res.selected_candidate.points[::4]:
            cv2.circle(canvas, ego_to_px(*_world_to_ego(p.x_m, p.y_m, ego.x_m, ego.y_m, ego.yaw_rad)), 3, _SEL_CYAN, -1, cv2.LINE_AA)

    # 6. Predicted obstacle motion envelopes (amber) & observed obstacles (blue/coral)
    for pred in art.predictions:
        for pp in pred.poses[::5]:
            px_e, py_e = _world_to_ego(pp.x_m, pp.y_m, ego.x_m, ego.y_m, ego.yaw_rad)
            if x_min <= px_e <= x_max and y_min <= py_e <= y_max:
                corners = oriented_box_corners(
                    px_e,
                    py_e,
                    pred.length_m + 2.0 * pp.radius_x_m,
                    pred.width_m + 2.0 * pp.radius_y_m,
                    pp.yaw_rad - ego.yaw_rad,
                )
                c_px = np.array([ego_to_px(c[0], c[1]) for c in corners], dtype=np.int32)
                cv2.polylines(canvas, [c_px], True, _AMBER_DARK, 1, cv2.LINE_AA)

    for obs in record.context.obstacles:
        if obs.x_m is None or obs.y_m is None or not obs.is_metric:
            continue
        ox, oy = _world_to_ego(obs.x_m, obs.y_m, ego.x_m, ego.y_m, ego.yaw_rad)
        if not (x_min - 5 <= ox <= x_max + 5):
            continue
        # Nominal uncertainty envelope around observed obstacle
        env = oriented_box_corners(ox, oy, obs.length_m + 2.0 * obs.bound_x_m, obs.width_m + 2.0 * obs.bound_y_m, obs.yaw_rad - ego.yaw_rad)
        cv2.polylines(canvas, [np.array([ego_to_px(c[0], c[1]) for c in env], dtype=np.int32)], True, _AMBER, 1, cv2.LINE_AA)
        # Observed body box
        body = oriented_box_corners(ox, oy, obs.length_m, obs.width_m, obs.yaw_rad - ego.yaw_rad)
        col = _VRU_CORAL if obs.canonical_class in {"pedestrian", "person", "cyclist"} else _OBS_BLUE
        b_px = np.array([ego_to_px(c[0], c[1]) for c in body], dtype=np.int32)
        cv2.fillPoly(canvas, [b_px], col)
        cv2.polylines(canvas, [b_px], True, (255, 255, 255), 1, cv2.LINE_AA)
        lp = ego_to_px(ox + 0.5 * obs.length_m + 0.6, oy)
        _put_text(canvas, obs.object_id, (lp[0] - 18, max(margin_t + 14, lp[1] - 4)), 0.34, _TEXT_MAIN)

    # Optional eval-only ground-truth outline (green)
    if show_gt_overlay:
        for gt in record.gt_actors:
            gx, gy = _world_to_ego(gt["x_m"], gt["y_m"], ego.x_m, ego.y_m, ego.yaw_rad)
            if not (x_min - 5 <= gx <= x_max + 5):
                continue
            gbox = oriented_box_corners(gx, gy, gt["length_m"], gt["width_m"], gt["yaw_rad"] - ego.yaw_rad)
            g_px = np.array([ego_to_px(c[0], c[1]) for c in gbox], dtype=np.int32)
            cv2.polylines(canvas, [g_px], True, _GT_GREEN, 1, cv2.LINE_AA)

    # 7. Ego vehicle footprint (white/pale gray at ego origin (0,0))
    veh = record.context.vehicle_dimensions
    ebox = oriented_box_corners(0.0, 0.0, veh.length_m, veh.width_m, 0.0)
    e_px = np.array([ego_to_px(c[0], c[1]) for c in ebox], dtype=np.int32)
    cv2.fillPoly(canvas, [e_px], _EGO_FILL)
    cv2.polylines(canvas, [e_px], True, _EGO_EDGE, 2, cv2.LINE_AA)
    # Forward heading tick
    cv2.line(canvas, ego_to_px(0.0, 0.0), ego_to_px(0.65 * veh.length_m, 0.0), (20, 20, 20), 2)

    # Frame border & title
    cv2.rectangle(canvas, (margin_l, margin_t), (margin_l + plot_w, margin_t + plot_h), _BORDER, 1)
    _put_text(canvas, "2D SCIENTIFIC BEV (EGO FRAME: +X FWD, +Y LEFT)", (margin_l, 17), 0.42, _TEXT_MAIN, 1)
    return canvas


def _draw_2p5d_canvas(
    record: ScenarioStepRecord,
    manifest: ScenarioManifest,
    width: int = 560,
    height: int = 580,
) -> np.ndarray:
    """Render lightweight isometric 2.5D elevated planning perspective (pure OpenCV, zero 3D engine)."""
    canvas = np.full((height, width, 3), _BG_DARK, dtype=np.uint8)
    ego = record.ego_true
    res = record.result
    art = record.artifacts

    # Elevated chase-camera perspective projection (camera behind & above ego at x=-12, y=0, z=9.5, pitched down)
    cam_x, cam_y, cam_z = -11.0, 0.0, 8.8
    pitch = math.radians(17.5)
    cp, sp = math.cos(pitch), math.sin(pitch)
    fx, fy = 430.0, 430.0
    cx0, cy0 = width * 0.5, height * 0.46

    def proj(ex: float, ey: float, ez: float = 0.0) -> tuple[int, int] | None:
        # Camera frame: forward=+X, left=+Y, up=+Z
        dx, dy, dz = ex - cam_x, ey - cam_y, ez - cam_z
        # Pitch rotation around left axis (+Y): looking down (+pitch moves +Z down -> z_cam forward)
        fwd = dx * cp - dz * sp
        up = dx * sp + dz * cp
        if fwd <= 1.2:
            return None
        u = int(round(cx0 - fx * (dy / fwd)))
        v = int(round(cy0 - fy * (up / fwd)))
        return u, v

    # 1. Ground road surface polygon + grid lines
    ref_pts = np.asarray(manifest.reference_path_xy, dtype=np.float64)
    ref_ego = np.array([_world_to_ego(p[0], p[1], ego.x_m, ego.y_m, ego.yaw_rad) for p in ref_pts])
    diffs = np.gradient(ref_ego, axis=0)
    yaws_r = np.arctan2(diffs[:, 1], diffs[:, 0])
    nx_r, ny_r = -np.sin(yaws_r), np.cos(yaws_r)
    hw = manifest.corridor_half_width_m

    # Draw corridor ribbon segments back-to-front
    seg_indices = [i for i in range(len(ref_ego) - 1) if -8.0 <= ref_ego[i, 0] <= 55.0]
    for i in reversed(seg_indices):
        quad_3d = [
            (ref_ego[i, 0] + hw * nx_r[i], ref_ego[i, 1] + hw * ny_r[i], 0.0),
            (ref_ego[i, 0] - hw * nx_r[i], ref_ego[i, 1] - hw * ny_r[i], 0.0),
            (ref_ego[i + 1, 0] - hw * nx_r[i + 1], ref_ego[i + 1, 1] - hw * ny_r[i + 1], 0.0),
            (ref_ego[i + 1, 0] + hw * nx_r[i + 1], ref_ego[i + 1, 1] + hw * ny_r[i + 1], 0.0),
        ]
        q2 = [proj(*p) for p in quad_3d]
        if all(p is not None for p in q2):
            arr = np.array(q2, dtype=np.int32)
            cv2.fillPoly(canvas, [arr], (46, 40, 35))
            cv2.line(canvas, q2[0], q2[3], (110, 120, 130), 1, cv2.LINE_AA)
            cv2.line(canvas, q2[1], q2[2], (110, 120, 130), 1, cv2.LINE_AA)

    # Transverse distance ticks on ground
    for rx in (10.0, 20.0, 30.0, 40.0):
        p_l = proj(rx, hw, 0.0)
        p_r = proj(rx, -hw, 0.0)
        if p_l and p_r:
            cv2.line(canvas, p_l, p_r, (72, 68, 62), 1, cv2.LINE_AA)
            _put_text(canvas, f"{int(rx)}m", (p_r[0] + 6, p_r[1] + 4), 0.35, _TEXT_MUTED)

    # Unknown regions as translucent-look amber 2.5D volume wireframes
    for upoly in manifest.unknown_regions_xy:
        u_ego = [_world_to_ego(p[0], p[1], ego.x_m, ego.y_m, ego.yaw_rad) for p in upoly]
        base = [proj(p[0], p[1], 0.0) for p in u_ego]
        top = [proj(p[0], p[1], 1.6) for p in u_ego]
        if all(base) and all(top):
            b_arr = np.array(base, dtype=np.int32)
            t_arr = np.array(top, dtype=np.int32)
            cv2.fillPoly(canvas, [b_arr], (28, 72, 118))
            cv2.polylines(canvas, [b_arr], True, _AMBER, 2, cv2.LINE_AA)
            cv2.polylines(canvas, [t_arr], True, _AMBER, 1, cv2.LINE_AA)
            for b, t in zip(base, top):
                cv2.line(canvas, b, t, _AMBER, 1, cv2.LINE_AA)

    # Candidate trajectories on ground plane
    sel_id = res.selected_candidate.candidate_id if res.selected_candidate is not None else None
    for cand in art.evaluated_candidates:
        if cand.candidate_id == sel_id:
            continue
        pts2 = [proj(*_world_to_ego(p.x_m, p.y_m, ego.x_m, ego.y_m, ego.yaw_rad), 0.06) for p in cand.points]
        pts2 = [p for p in pts2 if p is not None]
        if len(pts2) >= 2:
            col = _ALT_GRAY if cand.is_feasible else _REJ_RED
            cv2.polylines(canvas, [np.array(pts2, dtype=np.int32)], False, col, 1, cv2.LINE_AA)

    if res.selected_candidate is not None:
        pts_s = [proj(*_world_to_ego(p.x_m, p.y_m, ego.x_m, ego.y_m, ego.yaw_rad), 0.12) for p in res.selected_candidate.points]
        pts_s = [p for p in pts_s if p is not None]
        if len(pts_s) >= 2:
            cv2.polylines(canvas, [np.array(pts_s, dtype=np.int32)], False, _SEL_CYAN, 3, cv2.LINE_AA)

    def _draw_3d_box(cx: float, cy: float, length: float, width_b: float, height_b: float, yaw: float, fill_bgr: tuple[int, int, int], edge_bgr: tuple[int, int, int]) -> None:
        corners = oriented_box_corners(cx, cy, length, width_b, yaw)
        bot = [proj(c[0], c[1], 0.0) for c in corners]
        top = [proj(c[0], c[1], height_b) for c in corners]
        if not (all(bot) and all(top)):
            return
        b_arr = np.array(bot, dtype=np.int32)
        t_arr = np.array(top, dtype=np.int32)
        # Draw side faces + top face
        for k in range(4):
            kn = (k + 1) % 4
            face = np.array([bot[k], bot[kn], top[kn], top[k]], dtype=np.int32)
            dark = tuple(int(c * 0.72) for c in fill_bgr)
            cv2.fillPoly(canvas, [face], dark)
            cv2.polylines(canvas, [face], True, edge_bgr, 1, cv2.LINE_AA)
        cv2.fillPoly(canvas, [t_arr], fill_bgr)
        cv2.polylines(canvas, [t_arr], True, edge_bgr, 1, cv2.LINE_AA)

    # Sort obstacles far-to-near (painter's algorithm)
    obs_sorted = sorted(
        [o for o in record.context.obstacles if o.is_metric and o.x_m is not None and o.y_m is not None],
        key=lambda o: _world_to_ego(o.x_m, o.y_m, ego.x_m, ego.y_m, ego.yaw_rad)[0],
        reverse=True,
    )
    for obs in obs_sorted:
        ox, oy = _world_to_ego(obs.x_m, obs.y_m, ego.x_m, ego.y_m, ego.yaw_rad)
        if ox < -4.0 or ox > 55.0:
            continue
        bh = 1.75 if obs.canonical_class in {"pedestrian", "person"} else (2.4 if obs.canonical_class == "truck" else (1.1 if obs.canonical_class == "barrier" else 1.5))
        col = _VRU_CORAL if obs.canonical_class in {"pedestrian", "person", "cyclist"} else _OBS_BLUE
        _draw_3d_box(ox, oy, obs.length_m, obs.width_m, bh, obs.yaw_rad - ego.yaw_rad, col, (240, 240, 240))

    # Draw ego 3D vehicle box
    veh = record.context.vehicle_dimensions
    _draw_3d_box(0.0, 0.0, veh.length_m, veh.width_m, 1.45, 0.0, _EGO_FILL, _EGO_EDGE)

    cv2.rectangle(canvas, (8, 26), (width - 8, height - 10), _BORDER, 1)
    _put_text(canvas, "2.5D ELEVATED PLANNING PERSPECTIVE (LIGHTWEIGHT SIM VIEW)", (12, 17), 0.42, _TEXT_MAIN, 1)
    return canvas


def _draw_telemetry_sidebar(
    record: ScenarioStepRecord,
    manifest: ScenarioManifest,
    width: int = 340,
    height: int = 580,
) -> np.ndarray:
    """Render structured explainable telemetry, cost breakdown, rejection summary, and speed profile."""
    panel = np.full((height, width, 3), _PANEL_BG, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), _BORDER, 1)

    res = record.result
    ego = record.ego_true
    y = 22
    _put_text(panel, "PLANNER TELEMETRY & EXPLAINABILITY", (12, y), 0.44, _SEL_CYAN, 1)
    y += 12
    cv2.line(panel, (12, y), (width - 12, y), _BORDER, 1)
    y += 18

    state_col = _REJ_RED if res.planner_state in {BehaviorState.NO_VALID_PLAN, BehaviorState.NO_METRIC_PLANNING} else (_AMBER if res.fallback_active else _GT_GREEN)
    lines = [
        (f"Scenario: {manifest.scenario_id[:30]}", _TEXT_MAIN),
        (f"Mode:     {res.operating_mode.value}", _TEXT_MUTED),
        (f"Step/t:   #{record.step_idx:02d}  t={record.t_sec:4.1f} s", _TEXT_MAIN),
        (f"State:    {res.planner_state.value.upper()}", state_col),
        (f"Fallback: {'ACTIVE' if res.fallback_active else 'OFF'}", _AMBER if res.fallback_active else _TEXT_MUTED),
        (f"Ego v:    {ego.speed_mps:4.2f} m/s  a={ego.accel_mps2:+4.2f} m/s2", _TEXT_MAIN),
        (f"Latency:  {res.planning_latency_ms:5.2f} ms (cfg {res.config_version})", _TEXT_MAIN),
        (f"Cands:    {res.feasible_candidates_count} feasible / {res.rejected_candidates_count} rejected", _TEXT_MAIN),
    ]
    for txt, col in lines:
        _put_text(panel, txt, (12, y), 0.39, col, 1)
        y += 17

    if res.fallback_reason:
        _put_text(panel, f"FB Reason: {res.fallback_reason[:34]}", (12, y), 0.35, _AMBER)
        y += 15
    elif res.behavior_transition_reason:
        _put_text(panel, f"Reason: {res.behavior_transition_reason[:36]}", (12, y), 0.35, _TEXT_MUTED)
        y += 15

    # Selected candidate cost breakdown bars
    y += 5
    cv2.line(panel, (12, y), (width - 12, y), _BORDER, 1)
    y += 15
    _put_text(panel, "SELECTED CANDIDATE COST TERMS", (12, y), 0.40, _SEL_CYAN, 1)
    y += 15
    sel = res.selected_candidate
    if sel is not None and sel.cost_breakdown is not None:
        cb = sel.cost_breakdown
        _put_text(panel, f"ID: {sel.candidate_id[:34]}", (12, y), 0.35, _TEXT_MAIN)
        y += 14
        terms = [
            ("Ref Dev", cb.reference_deviation),
            ("Progress", cb.progress),
            ("Smoothness", cb.smoothness),
            ("Clearance", cb.clearance),
            ("Accel/Jerk", cb.accel_jerk),
            ("Consistency", cb.behavior_consistency),
            ("UnknownProx", cb.unknown_space_proximity),
        ]
        max_val = max(1.0, max(v for _, v in terms))
        for label, val in terms:
            _put_text(panel, f"{label:11s} {val:5.2f}", (12, y), 0.34, _TEXT_MUTED)
            bar_x = 132
            bar_w = int(round((val / max_val) * (width - bar_x - 16)))
            cv2.rectangle(panel, (bar_x, y - 8), (width - 16, y + 1), (48, 44, 40), -1)
            cv2.rectangle(panel, (bar_x, y - 8), (bar_x + max(1, bar_w), y + 1), _SEL_CYAN, -1)
            y += 14
        _put_text(panel, f"TOTAL COST: {cb.total_cost:.3f} | MinClr: {sel.collision_eval.min_clearance_m:.2f}m", (12, y + 2), 0.36, _TEXT_MAIN)
        y += 16
        ttc_txt = f"TTC: {sel.collision_eval.ttc_sec:.2f}s" if sel.collision_eval.ttc_sec is not None else f"TTC: {sel.collision_eval.ttc_status[:24]}"
        _put_text(panel, ttc_txt, (12, y), 0.35, _TEXT_MUTED)
        y += 14
    else:
        _put_text(panel, "NO CANDIDATE SELECTED (FAIL-CLOSED)", (12, y), 0.39, _REJ_RED, 1)
        y += 20

    # Rejection summary (strictly clipped above speed profile header)
    plot_top = height - 100
    plot_bot = height - 22
    rej_counts: dict[str, int] = {}
    for c in res.candidate_summaries:
        for r in c.rejection_reasons:
            rej_counts[r] = rej_counts.get(r, 0) + 1
    cv2.line(panel, (12, y), (width - 12, y), _BORDER, 1)
    y += 15
    _put_text(panel, "REJECTION REASONS", (12, y), 0.39, _REJ_RED, 1)
    y += 14
    if rej_counts:
        for rk, rv in sorted(rej_counts.items(), key=lambda kv: -kv[1])[:3]:
            if y > plot_top - 18:
                break
            _put_text(panel, f"  {rk[:28]}: {rv}", (12, y), 0.34, _TEXT_MUTED)
            y += 14
    elif y <= plot_top - 18:
        _put_text(panel, "  None (all candidates feasible)", (12, y), 0.34, _TEXT_MUTED)

    # Speed profile mini-plot at bottom
    plot_l, plot_r = 38, width - 16
    cv2.rectangle(panel, (plot_l, plot_top), (plot_r, plot_bot), (24, 22, 20), -1)
    cv2.rectangle(panel, (plot_l, plot_top), (plot_r, plot_bot), _BORDER, 1)
    _put_text(panel, "SPEED PROFILE (m/s vs 4s horizon)", (plot_l, plot_top - 5), 0.35, _TEXT_MUTED)
    _put_text(panel, "15", (14, plot_top + 10), 0.32, _TEXT_MUTED)
    _put_text(panel, "0", (20, plot_bot), 0.32, _TEXT_MUTED)
    if sel is not None and sel.speed_profile_mps:
        sp = sel.speed_profile_mps
        n_s = len(sp)
        pts_v = []
        for idx, v in enumerate(sp):
            ux = plot_l + int(round(idx / max(1, n_s - 1) * (plot_r - plot_l)))
            vy = plot_bot - int(round(min(15.0, max(0.0, v)) / 15.0 * (plot_bot - plot_top)))
            pts_v.append((ux, vy))
        cv2.polylines(panel, [np.array(pts_v, dtype=np.int32)], False, _SEL_CYAN, 2, cv2.LINE_AA)
    else:
        _put_text(panel, "NO SPEED PROFILE", (plot_l + 68, (plot_top + plot_bot) // 2), 0.40, _REJ_RED)

    # Legend strip at very bottom
    _put_text(panel, "Cyan=Sel Gray=Alt Red=Rej Amb=Unk Grn=GT", (10, height - 6), 0.32, _TEXT_MUTED)
    return panel


def render_planning_2d(record: ScenarioStepRecord, manifest: ScenarioManifest, title: str | None = None) -> np.ndarray:
    """Render 2D scientific BEV + explainability sidebar with mandatory simulation-only watermark."""
    bev = _draw_2d_canvas(record, manifest, width=620, height=580, show_gt_overlay=True)
    side = _draw_telemetry_sidebar(record, manifest, width=340, height=580)
    body = np.hstack([bev, side])
    out = np.zeros((body.shape[0] + 34, body.shape[1], 3), dtype=np.uint8)
    out[34:] = body
    _draw_header_banner(out, title or f"AURA Drive Phase 04 - {manifest.scenario_id}", SYNTHETIC_WATERMARK, _SEL_CYAN)
    return out


def render_planning_2p5d(record: ScenarioStepRecord, manifest: ScenarioManifest, title: str | None = None) -> np.ndarray:
    """Render lightweight 2.5D elevated planning perspective + sidebar."""
    p25 = _draw_2p5d_canvas(record, manifest, width=620, height=580)
    side = _draw_telemetry_sidebar(record, manifest, width=340, height=580)
    body = np.hstack([p25, side])
    out = np.zeros((body.shape[0] + 34, body.shape[1], 3), dtype=np.uint8)
    out[34:] = body
    _draw_header_banner(out, title or f"AURA Drive Phase 04 2.5D - {manifest.scenario_id}", SYNTHETIC_WATERMARK, _SEL_CYAN)
    return out


def render_planning_combined(record: ScenarioStepRecord, manifest: ScenarioManifest, title: str | None = None) -> np.ndarray:
    """Render combined 2D Scientific BEV + 2.5D Perspective + Telemetry Sidebar."""
    bev = _draw_2d_canvas(record, manifest, width=560, height=580, show_gt_overlay=True)
    p25 = _draw_2p5d_canvas(record, manifest, width=520, height=580)
    side = _draw_telemetry_sidebar(record, manifest, width=340, height=580)
    body = np.hstack([bev, p25, side])
    out = np.zeros((body.shape[0] + 34, body.shape[1], 3), dtype=np.uint8)
    out[34:] = body
    _draw_header_banner(out, title or f"AURA Drive Phase 04 Combined 2D+2.5D - {manifest.scenario_id}", SYNTHETIC_WATERMARK, _SEL_CYAN)
    return out


def render_real_replay_diagnostic_panel(
    *,
    source_image_bgr: np.ndarray,
    report: RealReplayEligibilityReport,
    engine_result: PlanningResult,
    title: str,
) -> np.ndarray:
    """Render passive Phase 03 real-data diagnostic panel with ZERO generated trajectories."""
    assert engine_result.selected_candidate is None, "SAFETY INVARIANT: Real replay MUST NEVER render a trajectory!"
    assert report.emitted_trajectory is None

    target_h = 540
    sh, sw = source_image_bgr.shape[:2]
    scaled_w = max(480, int(round(sw * (target_h / max(1, sh)))))
    left = cv2.resize(source_image_bgr, (scaled_w, target_h), interpolation=cv2.INTER_AREA)

    side_w = 400
    side = np.full((target_h, side_w, 3), _PANEL_BG, dtype=np.uint8)
    cv2.rectangle(side, (0, 0), (side_w - 1, target_h - 1), _BORDER, 1)

    y = 26
    _put_text(side, "PASSIVE ELIGIBILITY AUDIT (READ-ONLY)", (14, y), 0.46, _AMBER, 1)
    y += 12
    cv2.line(side, (14, y), (side_w - 14, y), _BORDER, 1)
    y += 22

    rows = [
        (f"Stream:        {report.stream_id[:28]}", _TEXT_MAIN),
        (f"Frame / Time:  #{report.frame_id}  t={report.source_timestamp_sec:.2f}s", _TEXT_MAIN),
        (f"Camera Prof:   {report.camera_profile_id[:28]}", _TEXT_MUTED),
        (f"Spatial Mode:  {report.spatial_mode.upper()}", _AMBER if report.spatial_mode != "metric_estimated" else _GT_GREEN),
        (f"Calibration:   {report.calibration_status.upper()}", _GT_GREEN if report.calibration_status == "verified" else _REJ_RED),
        (f"Degraded Stat: {report.degraded_mode_status.upper()}", _TEXT_MAIN),
        (f"Lane Topology: {report.lane_topology_status}", _TEXT_MAIN),
        (f"Spatial Objs:  {report.spatial_object_count} localized / {report.image_plane_only_object_count} img-only", _TEXT_MAIN),
        (f"Lanes Metric:  {report.metric_lane_count} metric / {report.non_metric_lane_count} non-metric", _TEXT_MAIN),
        (f"Calib Prob?:   {report.is_calibrated_probability_interval} (nominal only)", _TEXT_MUTED),
        ("", _TEXT_MUTED),
        ("CONTAINMENT & PLANNING GATE VERDICT", _REJ_RED),
        (f"Real Footage Blocked:  {report.planning_blocked_real_footage}", _REJ_RED),
        (f"Engine State:          {engine_result.planner_state.value.upper()}", _REJ_RED),
        (f"Emitted Trajectory:    NONE (PROHIBITED)", _REJ_RED),
        (f"If Synthetic Metric?:  {'YES' if report.planning_eligible_for_simulation_if_synthetic else 'NO'}", _TEXT_MAIN),
    ]
    for txt, col in rows:
        if txt:
            _put_text(side, txt, (14, y), 0.40, col, 1)
        y += 20

    y += 6
    cv2.line(side, (14, y), (side_w - 14, y), _BORDER, 1)
    y += 18
    _put_text(side, "ELIGIBILITY / CONTAINMENT REASONS:", (14, y), 0.40, _AMBER, 1)
    y += 18
    for r in report.eligibility_failure_reasons[:7]:
        _put_text(side, f"- {r[:46]}", (14, y), 0.35, _TEXT_MUTED)
        y += 16

    body = np.hstack([left, side])
    out = np.zeros((body.shape[0] + 34, body.shape[1], 3), dtype=np.uint8)
    out[34:] = body
    _draw_header_banner(out, title, REAL_REPLAY_WATERMARK, _AMBER)
    return out
