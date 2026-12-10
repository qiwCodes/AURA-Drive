"""Calibrated perspective virtual camera & synthetic ground-truth generator (Workstream H).

Uses exact pinhole camera intrinsics & extrinsics compatible with `src/geometry/camera_model.py`
(`CameraProfile`, `CameraIntrinsics`, `RigidTransform`) and Phase 03 `SpatialSceneFuser`.

STRICT GROUND-TRUTH ISOLATION:
- `VirtualCameraFrame` contains ONLY the synthetic RGB image, camera timestamp, frame_id,
  camera_profile_id, and explicit synthetic provenance (ZERO hidden ground truth).
- `CameraGroundTruthBundle` is returned separately strictly for explicitly labeled oracle
  experiments and independent evaluation — NEVER passed to neural perception or SIM_PERCEPTION.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np

from src.geometry.camera_model import (
    CalibrationStatus,
    CameraIntrinsics,
    CameraProfile,
    RectificationStatus,
)
from src.geometry.transforms import camera_extrinsics_from_mount
from simulation.actors.traffic import ActorKinematics
from simulation.world.road import SyntheticRoadWorld


# comma10k 5-class semantic IDs (matches frozen Phase 01 MobileNetV3-Large U-Net exactly!)
SEG_ROAD = 0
SEG_LANE_MARKINGS = 1
SEG_UNDRIVABLE = 2
SEG_MOVABLE = 3
SEG_MY_CAR = 4


@dataclass(frozen=True)
class VirtualCameraConfig:
    """Explicit synthetic pinhole camera intrinsics, vehicle-frame mount extrinsics, and lighting."""

    camera_id: str = "phase05_synthetic_front_cam"
    width_px: int = 640
    height_px: int = 480
    fx_px: float = 520.0
    fy_px: float = 520.0
    cx_px: float = 320.0
    cy_px: float = 240.0
    mount_x_m: float = 1.20
    mount_y_m: float = 0.0
    mount_z_m: float = 1.50
    pitch_rad: float = 0.04  # positive tilts camera slightly downward toward road
    roll_rad: float = 0.0
    yaw_rad: float = 0.0
    max_render_range_m: float = 75.0
    lighting_preset: str = "daylight"  # "daylight", "overcast", "dusk", "glare"

    def to_camera_profile(self) -> CameraProfile:
        """Build an exact verified Phase 03 CameraProfile matching this virtual camera."""
        ext_cam_from_veh, ext_veh_from_cam = camera_extrinsics_from_mount(
            [self.mount_x_m, self.mount_y_m, self.mount_z_m],
            roll_rad=self.roll_rad,
            pitch_rad=self.pitch_rad,
            yaw_rad=self.yaw_rad,
        )
        intr = CameraIntrinsics(
            fx=self.fx_px,
            fy=self.fy_px,
            cx=self.cx_px,
            cy=self.cy_px,
            width=self.width_px,
            height=self.height_px,
            skew=0.0,
            distortion_model="ideal_pinhole_zero_distortion",
            distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
            rectification_status=RectificationStatus.IDEAL_SYNTHETIC,
        )
        return CameraProfile(
            camera_id=self.camera_id,
            calibration_status=CalibrationStatus.VERIFIED,
            native_resolution_wh=(self.width_px, self.height_px),
            intrinsics=intr,
            distortion_model="ideal_pinhole_zero_distortion",
            distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
            rectification_status=RectificationStatus.IDEAL_SYNTHETIC,
            extrinsics_cam_from_vehicle=ext_cam_from_veh,
            extrinsics_vehicle_from_cam=ext_veh_from_cam,
            camera_height_m=self.mount_z_m,
            pitch_rad=self.pitch_rad,
            roll_rad=self.roll_rad,
            yaw_rad=self.yaw_rad,
            vehicle_coordinate_convention="x_forward_y_left_z_up",
            ground_plane_vehicle_normal=(0.0, 0.0, 1.0),
            ground_plane_vehicle_d=0.0,
            calibration_source="Phase 05 exact synthetic pinhole virtual camera specification",
            calibration_uncertainty={
                "focal_sigma_px": 0.5,
                "principal_point_sigma_px": 0.5,
                "camera_height_sigma_m": 0.02,
                "pitch_sigma_rad": 0.004,
                "roll_sigma_rad": 0.004,
                "ground_slope_sigma_rad": 0.005,
            },
            validity_range_m={
                "min_x_m": 2.0,
                "max_reliable_x_m": 45.0,
                "max_eval_x_m": self.max_render_range_m,
                "max_abs_y_m": 18.0,
            },
            spatial_mode_capability="metric_estimated",
            has_visible_ego_hood=False,
            ego_hood_roi_norm=None,
        )


@dataclass(frozen=True)
class VirtualCameraFrame:
    """Sensor-only output passed to neural perception (contains ZERO ground truth)."""

    frame_id: int
    timestamp_sec: float
    camera_profile_id: str
    rgb_image: np.ndarray  # (H, W, 3) uint8 RGB
    lighting_preset: str
    is_synthetic_asset: bool = True
    synthetic_label: str = "SYNTHETIC_VIRTUAL_CAMERA_FRAME"


@dataclass(frozen=True)
class GroundTruthObjectAnnotation:
    """Independent ground-truth annotation for one actor in the virtual camera frame."""

    actor_id: str
    canonical_class: str
    bbox_xyxy: tuple[float, float, float, float]
    ground_x_ego_m: float
    ground_y_ego_m: float
    world_x_m: float
    world_y_m: float
    world_yaw_rad: float
    depth_z_cam_m: float
    visible_pixels: int
    total_unoccluded_pixels: int
    visibility_ratio: float


@dataclass(frozen=True)
class CameraGroundTruthBundle:
    """Strictly isolated ground truth (NEVER accessible to perception or SIM_PERCEPTION consumers)."""

    frame_id: int
    timestamp_sec: float
    camera_pose_world: dict[str, float]
    semantic_mask_5class: np.ndarray  # (H, W) uint8 comma10k 5-class IDs
    metric_depth_m: np.ndarray  # (H, W) float32 metric z_cam depth (inf for sky)
    object_annotations: tuple[GroundTruthObjectAnnotation, ...]
    traffic_light_state: str | None


_LIGHTING_PALETTES: dict[str, dict[str, tuple[int, int, int]]] = {
    "daylight": {
        "sky_top": (92, 148, 212),
        "sky_horizon": (182, 206, 228),
        "terrain": (78, 96, 66),
        "shoulder": (108, 106, 102),
        "road": (74, 76, 80),
        "road_dark": (62, 64, 68),
        "white_line": (236, 238, 234),
        "yellow_line": (236, 198, 64),
    },
    "overcast": {
        "sky_top": (124, 134, 144),
        "sky_horizon": (168, 174, 180),
        "terrain": (68, 80, 62),
        "shoulder": (96, 96, 94),
        "road": (68, 70, 74),
        "road_dark": (58, 60, 64),
        "white_line": (218, 220, 218),
        "yellow_line": (214, 182, 68),
    },
    "dusk": {
        "sky_top": (36, 46, 82),
        "sky_horizon": (162, 106, 86),
        "terrain": (42, 48, 40),
        "shoulder": (66, 62, 62),
        "road": (48, 50, 56),
        "road_dark": (40, 42, 48),
        "white_line": (196, 198, 194),
        "yellow_line": (208, 166, 54),
    },
    "glare": {
        "sky_top": (132, 176, 226),
        "sky_horizon": (236, 232, 214),
        "terrain": (92, 106, 74),
        "shoulder": (128, 126, 120),
        "road": (96, 98, 102),
        "road_dark": (84, 86, 90),
        "white_line": (248, 248, 245),
        "yellow_line": (246, 214, 88),
    },
}


class PerspectiveVirtualCamera:
    """Fast NumPy/OpenCV perspective 3D renderer for simulated road scenes + exact GT annotations."""

    def __init__(self, config: VirtualCameraConfig | None = None) -> None:
        self.config = config or VirtualCameraConfig()
        self.profile = self.config.to_camera_profile()
        assert self.profile.extrinsics_cam_from_vehicle is not None
        assert self.profile.extrinsics_vehicle_from_cam is not None
        assert self.profile.intrinsics is not None
        self._R_cv = self.profile.extrinsics_cam_from_vehicle.rotation
        self._t_cv = self.profile.extrinsics_cam_from_vehicle.translation
        self._K = self.profile.intrinsics.K
        self._K_inv = self.profile.intrinsics.K_inv
        self._R_vc = self.profile.extrinsics_vehicle_from_cam.rotation
        self._t_vc = self.profile.extrinsics_vehicle_from_cam.translation

        # Precompute ground-plane ray intersections per pixel (H, W) in ego vehicle frame!
        # Because the camera mount relative to ego is rigid and road is flat z_veh = 0,
        # every pixel (u, v) below the horizon maps to a fixed (x_ego, y_ego, z_cam)!
        w, h = self.config.width_px, self.config.height_px
        us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        ones = np.ones_like(us)
        pix_h = np.stack([us, vs, ones], axis=-1)  # (H, W, 3)
        ray_cam = pix_h @ self._K_inv.T  # (H, W, 3)
        ray_veh = ray_cam @ self._R_vc.T  # direction in vehicle frame (x fwd, y left, z up)
        cam_z = float(self._t_vc[2])
        cam_x = float(self._t_vc[0])
        cam_y = float(self._t_vc[1])
        # Ground plane intersection: cam_z + lambda * ray_veh_z = 0 -> lambda = -cam_z / ray_veh_z
        rz = ray_veh[..., 2]
        valid_ground = rz < -1e-4
        safe_rz = np.where(valid_ground, rz, -1.0)
        lam = np.where(valid_ground, -cam_z / safe_rz, 0.0)
        gx = cam_x + lam * ray_veh[..., 0]
        gy = cam_y + lam * ray_veh[..., 1]
        in_range = valid_ground & (gx >= 1.0) & (gx <= self.config.max_render_range_m) & (np.abs(gy) <= 45.0)
        self._ground_valid = in_range
        self._ground_x_ego = np.where(in_range, gx, 0.0).astype(np.float32)
        self._ground_y_ego = np.where(in_range, gy, 0.0).astype(np.float32)
        # Camera z_cam of ground point: ray_cam_z == 1.0, so z_cam = lam!
        self._ground_depth = np.where(in_range, lam, np.inf).astype(np.float32)
        self._horizon_v = int(np.argmax(np.any(valid_ground, axis=1))) if np.any(valid_ground) else h // 2
        # Subtle static asphalt micro-texture (deterministic)
        rng = np.random.default_rng(202605)
        self._asphalt_noise = rng.integers(-6, 7, size=(h, w, 1), dtype=np.int16)

    def _world_to_ego_points(self, pts_world_xyz: np.ndarray, ego_x: float, ego_y: float, ego_yaw: float) -> np.ndarray:
        dx = pts_world_xyz[:, 0] - ego_x
        dy = pts_world_xyz[:, 1] - ego_y
        c, s = math.cos(ego_yaw), math.sin(ego_yaw)
        ex = dx * c + dy * s
        ey = -dx * s + dy * c
        return np.column_stack([ex, ey, pts_world_xyz[:, 2]])

    def project_ego_points(self, pts_ego_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (N, 3) ego-frame points into image (u, v) and z_cam depths."""
        pts_cam = pts_ego_xyz @ self._R_cv.T + self._t_cv[None, :]
        z = pts_cam[:, 2]
        safe_z = np.where(z > 0.25, z, 0.25)
        u = self.config.fx_px * (pts_cam[:, 0] / safe_z) + self.config.cx_px
        v = self.config.fy_px * (pts_cam[:, 1] / safe_z) + self.config.cy_px
        return np.column_stack([u, v]), z

    def _project_ground_poly(
        self, poly_world_xy: Sequence[Sequence[float]], ego_x: float, ego_y: float, ego_yaw: float
    ) -> np.ndarray | None:
        arr = np.asarray(poly_world_xy, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 3:
            return None
        pts_w = np.column_stack([arr[:, 0], arr[:, 1], np.zeros(len(arr), dtype=np.float64)])
        pts_e = self._world_to_ego_points(pts_w, ego_x, ego_y, ego_yaw)
        # Clip polygon in camera z >= 1.0 plane using Sutherland-Hodgman!
        pts_c = pts_e @ self._R_cv.T + self._t_cv[None, :]
        z_near = 1.0
        clipped: list[np.ndarray] = []
        n = len(pts_c)
        for i in range(n):
            a = pts_c[i]
            b = pts_c[(i + 1) % n]
            a_in = a[2] >= z_near
            b_in = b[2] >= z_near
            if a_in and b_in:
                clipped.append(b)
            elif a_in and not b_in:
                t = (z_near - a[2]) / (b[2] - a[2] - 1e-12)
                clipped.append(a + t * (b - a))
            elif not a_in and b_in:
                t = (z_near - a[2]) / (b[2] - a[2] + 1e-12)
                clipped.append(a + t * (b - a))
                clipped.append(b)
        if len(clipped) < 3:
            return None
        c_arr = np.asarray(clipped, dtype=np.float64)
        u = self.config.fx_px * (c_arr[:, 0] / c_arr[:, 2]) + self.config.cx_px
        v = self.config.fy_px * (c_arr[:, 1] / c_arr[:, 2]) + self.config.cy_px
        return np.round(np.column_stack([u, v])).astype(np.int32)

    def _render_ground_plane(
        self,
        rgb: np.ndarray,
        seg: np.ndarray,
        road: SyntheticRoadWorld,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        palette: dict[str, tuple[int, int, int]],
    ) -> None:
        h, w = self.config.height_px, self.config.width_px
        # Sky vertical gradient
        sky_h = max(1, min(h, self._horizon_v + 4))
        t_sky = np.linspace(0.0, 1.0, sky_h, dtype=np.float32)[:, None, None]
        top_c = np.array(palette["sky_top"], dtype=np.float32)
        hor_c = np.array(palette["sky_horizon"], dtype=np.float32)
        rgb[:sky_h] = np.clip((1.0 - t_sky) * top_c + t_sky * hor_c, 0, 255).astype(np.uint8)
        rgb[sky_h:] = np.array(palette["terrain"], dtype=np.uint8)
        seg[:, :] = SEG_UNDRIVABLE

        # Add subtle glare sun disc if lighting_preset == "glare"
        if self.config.lighting_preset == "glare":
            cv2.circle(rgb, (int(w * 0.68), max(24, sky_h - 48)), 42, (255, 248, 224), -1)
            cv2.circle(rgb, (int(w * 0.68), max(24, sky_h - 48)), 76, (242, 236, 214), 12)

        # Render road & shoulder quads segment-by-segment along local visible s-range
        s_ego, _, _, _ = road.world_to_frenet(ego_x, ego_y)
        s_min = max(0.0, s_ego - 6.0)
        s_max = min(road.total_length_m, s_ego + self.config.max_render_range_m + 6.0)

        # Shoulder ribbon
        sh_poly = self._project_ground_poly(
            road.ribbon_polygon_world(road.outer_right_shoulder_d, road.outer_left_shoulder_d, s_min=s_min, s_max=s_max, step=1),
            ego_x, ego_y, ego_yaw,
        )
        if sh_poly is not None:
            cv2.fillPoly(rgb, [sh_poly], palette["shoulder"])

        # Road asphalt segments (alternating subtle tonal bands every 4 m for optical-flow & depth cues!)
        s_cursor = s_min
        band_idx = int(s_min // 4.0)
        while s_cursor < s_max:
            s_next = min(s_max, s_cursor + 4.0)
            seg_poly = self._project_ground_poly(
                road.ribbon_polygon_world(road.road_right_edge_d, road.road_left_edge_d, s_min=s_cursor, s_max=s_next, step=1),
                ego_x, ego_y, ego_yaw,
            )
            if seg_poly is not None:
                col = palette["road"] if (band_idx % 2 == 0) else palette["road_dark"]
                cv2.fillPoly(rgb, [seg_poly], col)
                cv2.fillPoly(seg, [seg_poly], SEG_ROAD)
            s_cursor = s_next
            band_idx += 1

        # Add subtle deterministic asphalt texture inside road pixels
        road_mask = seg == SEG_ROAD
        if np.any(road_mask):
            noisy = np.clip(rgb.astype(np.int16) + self._asphalt_noise, 0, 255).astype(np.uint8)
            rgb[road_mask] = noisy[road_mask]

        # Lane markings projected as real 3D ground strips (width 0.16 m)
        for mk in road.lane_marking_polylines_world():
            d_off = float(mk["d_offset_m"])
            col = palette["yellow_line"] if mk["color"] == "yellow" else palette["white_line"]
            half_w = 0.085
            if mk["style"] == "solid":
                # Draw in 6 m chunks so curved roads stay crisp
                sc = s_min
                while sc < s_max:
                    sn = min(s_max, sc + 6.0)
                    poly = self._project_ground_poly(
                        road.ribbon_polygon_world(d_off - half_w, d_off + half_w, s_min=sc, s_max=sn, step=1),
                        ego_x, ego_y, ego_yaw,
                    )
                    if poly is not None:
                        cv2.fillPoly(rgb, [poly], col)
                        cv2.fillPoly(seg, [poly], SEG_LANE_MARKINGS)
                    sc = sn
            else:
                # Standard dashed markings: 3.0 m paint, 5.0 m gap (8.0 m period)
                period = 8.0
                dash_len = 3.0
                k0 = max(0, int(s_min // period))
                k1 = int(s_max // period) + 1
                for k in range(k0, k1):
                    ds0 = max(s_min, k * period)
                    ds1 = min(s_max, k * period + dash_len)
                    if ds1 - ds0 < 0.3:
                        continue
                    poly = self._project_ground_poly(
                        road.ribbon_polygon_world(d_off - half_w, d_off + half_w, s_min=ds0, s_max=ds1, step=1),
                        ego_x, ego_y, ego_yaw,
                    )
                    if poly is not None:
                        cv2.fillPoly(rgb, [poly], col)
                        cv2.fillPoly(seg, [poly], SEG_LANE_MARKINGS)

        # Synthetic stop line (0.45 m wide white strip across ego lane)
        if road.spec.traffic_light is not None:
            sl_s = road.spec.traffic_light.stop_line_s_m
            if s_min <= sl_s <= s_max:
                lw = road.spec.lane_width_m
                sl_poly = self._project_ground_poly(
                    road.ribbon_polygon_world(-0.5 * lw, 0.5 * lw, s_min=max(0.0, sl_s - 0.25), s_max=min(road.total_length_m, sl_s + 0.25), step=1),
                    ego_x, ego_y, ego_yaw,
                )
                if sl_poly is not None:
                    cv2.fillPoly(rgb, [sl_poly], palette["white_line"])
                    cv2.fillPoly(seg, [sl_poly], SEG_LANE_MARKINGS)

    def _render_traffic_light(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        road: SyntheticRoadWorld,
        t_sec: float,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
    ) -> str | None:
        tl = road.spec.traffic_light
        if tl is None:
            return None
        state = tl.state_at(t_sec)
        px, py, _ = road.frenet_to_world(tl.stop_line_s_m + 3.0, tl.pole_lateral_offset_m)
        hx, hy, _ = road.frenet_to_world(tl.stop_line_s_m + 3.0, 0.0)
        pts_w = np.array(
            [
                [px, py, 0.0],
                [px, py, tl.height_m],
                [hx, hy, tl.height_m],
                [hx, hy, tl.height_m - 0.85],
            ],
            dtype=np.float64,
        )
        pts_e = self._world_to_ego_points(pts_w, ego_x, ego_y, ego_yaw)
        uv, z = self.project_ego_points(pts_e)
        if np.any(z < 1.5) or float(np.mean(z)) > self.config.max_render_range_m:
            return state
        p0, p1, p2 = (int(uv[0, 0]), int(uv[0, 1])), (int(uv[1, 0]), int(uv[1, 1])), (int(uv[2, 0]), int(uv[2, 1]))
        cv2.line(rgb, p0, p1, (90, 96, 104), 3, cv2.LINE_AA)
        cv2.line(rgb, p1, p2, (90, 96, 104), 3, cv2.LINE_AA)
        # Signal housing box centered at p2
        scale = max(3, int(round(self.config.fy_px * 0.45 / max(2.0, float(z[2])))))
        cx, cy = p2
        bw = max(5, int(scale * 0.55))
        bh = max(10, int(scale * 1.4))
        cv2.rectangle(rgb, (cx - bw, cy - bh // 2), (cx + bw, cy + bh // 2), (24, 24, 28), -1)
        lamp_r = max(2, bw - 2)
        lamps = [
            ("red", cy - bh // 3, (240, 48, 48), (64, 22, 22)),
            ("yellow", cy, (245, 204, 48), (64, 54, 20)),
            ("green", cy + bh // 3, (48, 228, 96), (20, 56, 28)),
        ]
        for lname, ly, on_col, off_col in lamps:
            cv2.circle(rgb, (cx, ly), lamp_r, on_col if state == lname else off_col, -1)
        return state

    def _actor_3d_box_world(self, actor: ActorKinematics) -> np.ndarray:
        """Return 8 corners of actor 3D bounding box in world coordinates (bottom 0..3, top 4..7)."""
        hl, hw, h = 0.5 * actor.length_m, 0.5 * actor.width_m, actor.height_m
        c, s = math.cos(actor.yaw_rad), math.sin(actor.yaw_rad)
        base = np.array(
            [
                [hl, hw, 0.0],   # 0: FL bottom
                [hl, -hw, 0.0],  # 1: FR bottom
                [-hl, -hw, 0.0], # 2: RR bottom
                [-hl, hw, 0.0],  # 3: RL bottom
                [hl, hw, h],     # 4: FL top
                [hl, -hw, h],    # 5: FR top
                [-hl, -hw, h],   # 6: RR top
                [-hl, hw, h],    # 7: RL top
            ],
            dtype=np.float64,
        )
        xw = actor.x_m + base[:, 0] * c - base[:, 1] * s
        yw = actor.y_m + base[:, 0] * s + base[:, 1] * c
        return np.column_stack([xw, yw, base[:, 2]])

    def _draw_actor_3d(
        self,
        rgb: np.ndarray,
        seg: np.ndarray,
        depth: np.ndarray,
        owner_id_map: np.ndarray,
        actor: ActorKinematics,
        actor_idx: int,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
    ) -> tuple[tuple[float, float, float, float] | None, float, float, float, int]:
        """Render shaded 3D actor silhouette into rgb/seg/depth/owner_id_map.

        Returns (unoccluded_bbox_xyxy, ground_x_ego, ground_y_ego, z_cam_center, unoccluded_pixel_count).
        """
        h_img, w_img = self.config.height_px, self.config.width_px
        center_w = np.array([[actor.x_m, actor.y_m, 0.0]], dtype=np.float64)
        center_e = self._world_to_ego_points(center_w, ego_x, ego_y, ego_yaw)[0]
        _, z_center_arr = self.project_ego_points(center_e[None, :])
        z_center = float(z_center_arr[0])
        if z_center < 1.2 or z_center > self.config.max_render_range_m:
            return None, float(center_e[0]), float(center_e[1]), z_center, 0

        box_w = self._actor_3d_box_world(actor)
        box_e = self._world_to_ego_points(box_w, ego_x, ego_y, ego_yaw)
        uv, z_corners = self.project_ego_points(box_e)
        if np.any(z_corners < 0.8):
            return None, float(center_e[0]), float(center_e[1]), z_center, 0

        # Screen-space bounding box clipped to image
        x1 = float(np.clip(np.min(uv[:, 0]), 0.0, w_img - 1.0))
        y1 = float(np.clip(np.min(uv[:, 1]), 0.0, h_img - 1.0))
        x2 = float(np.clip(np.max(uv[:, 0]), 0.0, w_img - 1.0))
        y2 = float(np.clip(np.max(uv[:, 1]), 0.0, h_img - 1.0))
        if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
            return None, float(center_e[0]), float(center_e[1]), z_center, 0

        # Render actor silhouette onto local binary mask for exact pixel count & GT ownership
        local_mask = np.zeros((h_img, w_img), dtype=np.uint8)
        faces = [
            ((0, 1, 5, 4), 1.05, "front"),
            ((2, 3, 7, 6), 0.85, "rear"),
            ((0, 3, 7, 4), 0.72, "left"),
            ((1, 2, 6, 5), 0.72, "right"),
            ((4, 5, 6, 7), 1.15, "roof"),
        ]
        # Painter-sort faces far-to-near by mean corner z_cam
        face_order = sorted(
            faces,
            key=lambda f: float(np.mean(z_corners[list(f[0])])),
            reverse=True,
        )
        base_col = np.array(actor.color_rgb, dtype=np.float32)

        # Ground contact shadow underneath vehicle/actor
        shadow_pts = np.round(uv[:4]).astype(np.int32)
        cv2.fillConvexPoly(rgb, shadow_pts, (32, 34, 38))

        for idxs, shade, fname in face_order:
            poly = np.round(uv[list(idxs)]).astype(np.int32)
            col = tuple(int(c) for c in np.clip(base_col * shade, 15, 250))
            cv2.fillConvexPoly(rgb, poly, col)
            cv2.polylines(rgb, [poly], True, (24, 24, 28), 1, cv2.LINE_AA)
            cv2.fillConvexPoly(local_mask, poly, 1)

            # Add realistic car/truck details (dark rear/front window + tail lights + license plate)
            # so frozen RT-DETRv2-R18 recognizes synthetic vehicles more faithfully!
            if actor.canonical_class in {"car", "truck", "bus"} and fname in {"rear", "front"}:
                p_bl, p_br, p_tr, p_tl = uv[idxs[0]], uv[idxs[1]], uv[idxs[2]], uv[idxs[3]]
                # Upper cabin windshield/rear glass inset
                w_poly = np.round(
                    np.array(
                        [
                            p_bl * 0.48 + p_tl * 0.52 + (p_br - p_bl) * 0.12,
                            p_br * 0.48 + p_tr * 0.52 - (p_br - p_bl) * 0.12,
                            p_br * 0.12 + p_tr * 0.88 - (p_br - p_bl) * 0.16,
                            p_bl * 0.12 + p_tl * 0.88 + (p_br - p_bl) * 0.16,
                        ]
                    )
                ).astype(np.int32)
                cv2.fillConvexPoly(rgb, w_poly, (36, 46, 58))
                # Tail lights (red) or headlights (warm white)
                lamp_col = (228, 38, 38) if fname == "rear" else (246, 240, 206)
                for side_f in (0.14, 0.86):
                    lp = p_bl * (1.0 - side_f) + p_br * side_f
                    lp_u = lp * 0.62 + (p_tl * (1.0 - side_f) + p_tr * side_f) * 0.38
                    r_lamp = max(2, int(round((x2 - x1) * 0.06)))
                    cv2.circle(rgb, (int(round(lp_u[0])), int(round(lp_u[1]))), r_lamp, lamp_col, -1)
            elif actor.canonical_class == "barrier" and fname in {"front", "rear"}:
                p_bl, p_br, p_tr, p_tl = uv[idxs[0]], uv[idxs[1]], uv[idxs[2]], uv[idxs[3]]
                mid1 = np.round(p_bl * 0.55 + p_tl * 0.45).astype(np.int32)
                mid2 = np.round(p_br * 0.55 + p_tr * 0.45).astype(np.int32)
                cv2.line(rgb, tuple(mid1), tuple(mid2), (240, 240, 240), max(2, int((y2 - y1) * 0.18)))

        # Wheels silhouette on bottom edge for vehicles & cyclists
        if actor.canonical_class in {"car", "truck", "bus", "cyclist"}:
            wheel_r = max(2, int(round((y2 - y1) * 0.14)))
            for wi in (0, 1, 2, 3):
                wx, wy = int(round(uv[wi, 0])), int(round(uv[wi, 1]))
                if 0 <= wx < w_img and 0 <= wy < h_img:
                    cv2.circle(rgb, (wx, wy), wheel_r, (22, 22, 24), -1)

        # Pedestrian head circle on top center
        if actor.canonical_class == "pedestrian":
            head_center = np.mean(uv[4:8], axis=0)
            hr = max(2, int(round((y2 - y1) * 0.11)))
            hc = (int(round(head_center[0])), int(round(head_center[1] + hr * 0.6)))
            cv2.circle(rgb, hc, hr, (220, 186, 156), -1)
            cv2.circle(local_mask, hc, hr, 1, -1)

        mask_bool = local_mask > 0
        unocc_pixels = int(np.count_nonzero(mask_bool))
        if unocc_pixels == 0:
            return None, float(center_e[0]), float(center_e[1]), z_center, 0

        # Update semantic GT (movable class 3 for vehicles/pedestrians/cyclists; undrivable 2 for barriers)
        seg_label = SEG_MOVABLE if actor.canonical_class != "barrier" else SEG_UNDRIVABLE
        seg[mask_bool] = seg_label
        depth[mask_bool] = np.minimum(depth[mask_bool], np.float32(z_center))
        owner_id_map[mask_bool] = actor_idx
        return (round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)), float(center_e[0]), float(center_e[1]), z_center, unocc_pixels

    def render(
        self,
        *,
        frame_id: int,
        timestamp_sec: float,
        ego_x_m: float,
        ego_y_m: float,
        ego_yaw_rad: float,
        road: SyntheticRoadWorld,
        actors: Sequence[ActorKinematics],
        lighting_override: str | None = None,
    ) -> tuple[VirtualCameraFrame, CameraGroundTruthBundle]:
        """Render clean synthetic perspective RGB frame AND isolated ground-truth bundle."""
        h, w = self.config.height_px, self.config.width_px
        preset = lighting_override or self.config.lighting_preset
        palette = _LIGHTING_PALETTES.get(preset, _LIGHTING_PALETTES["daylight"])

        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        seg = np.full((h, w), SEG_UNDRIVABLE, dtype=np.uint8)
        depth = self._ground_depth.copy()
        owner_id_map = np.full((h, w), -1, dtype=np.int32)

        # 1. Ground road, shoulders, lane markings, stop line
        self._render_ground_plane(rgb, seg, road, ego_x_m, ego_y_m, ego_yaw_rad, palette)

        # 2. Synthetic traffic light gantry
        tl_state = self._render_traffic_light(rgb, depth, road, timestamp_sec, ego_x_m, ego_y_m, ego_yaw_rad)

        # 3. Sort actors far-to-near by camera depth for true painter occlusion!
        actor_depths: list[tuple[float, int, ActorKinematics]] = []
        for idx, a in enumerate(actors):
            cw = np.array([[a.x_m, a.y_m, 0.0]], dtype=np.float64)
            ce = self._world_to_ego_points(cw, ego_x_m, ego_y_m, ego_yaw_rad)
            _, zc = self.project_ego_points(ce)
            actor_depths.append((float(zc[0]), idx, a))
        actor_depths.sort(key=lambda item: item[0], reverse=True)

        raw_drawn: list[tuple[int, ActorKinematics, tuple[float, float, float, float], float, float, float, int]] = []
        for _, idx, actor in actor_depths:
            bbox, gx_e, gy_e, zc, unocc_px = self._draw_actor_3d(
                rgb, seg, depth, owner_id_map, actor, idx, ego_x_m, ego_y_m, ego_yaw_rad
            )
            if bbox is not None and unocc_px > 0:
                raw_drawn.append((idx, actor, bbox, gx_e, gy_e, zc, unocc_px))

        # 4. Compute post-occlusion exact pixel visibility & clipped visible boxes for GT bundle!
        annotations: list[GroundTruthObjectAnnotation] = []
        for idx, actor, full_bbox, gx_e, gy_e, zc, unocc_px in raw_drawn:
            vis_ys, vis_xs = np.nonzero(owner_id_map == idx)
            vis_px = int(vis_xs.size)
            vis_ratio = round(vis_px / max(1, unocc_px), 4)
            if vis_px > 0:
                vis_bbox = (
                    float(vis_xs.min()),
                    float(vis_ys.min()),
                    float(vis_xs.max()),
                    float(vis_ys.max()),
                )
            else:
                vis_bbox = full_bbox
            annotations.append(
                GroundTruthObjectAnnotation(
                    actor_id=actor.actor_id,
                    canonical_class=actor.canonical_class,
                    bbox_xyxy=vis_bbox,
                    ground_x_ego_m=round(gx_e, 4),
                    ground_y_ego_m=round(gy_e, 4),
                    world_x_m=round(actor.x_m, 4),
                    world_y_m=round(actor.y_m, 4),
                    world_yaw_rad=round(actor.yaw_rad, 4),
                    depth_z_cam_m=round(zc, 4),
                    visible_pixels=vis_px,
                    total_unoccluded_pixels=unocc_px,
                    visibility_ratio=vis_ratio,
                )
            )

        # World pose of virtual camera
        c_e, s_e = math.cos(ego_yaw_rad), math.sin(ego_yaw_rad)
        cam_wx = ego_x_m + self.config.mount_x_m * c_e - self.config.mount_y_m * s_e
        cam_wy = ego_y_m + self.config.mount_x_m * s_e + self.config.mount_y_m * c_e

        frame = VirtualCameraFrame(
            frame_id=frame_id,
            timestamp_sec=round(timestamp_sec, 4),
            camera_profile_id=self.config.camera_id,
            rgb_image=rgb,
            lighting_preset=preset,
        )
        gt_bundle = CameraGroundTruthBundle(
            frame_id=frame_id,
            timestamp_sec=round(timestamp_sec, 4),
            camera_pose_world={
                "x_m": round(cam_wx, 4),
                "y_m": round(cam_wy, 4),
                "z_m": round(self.config.mount_z_m, 4),
                "yaw_rad": round(ego_yaw_rad + self.config.yaw_rad, 5),
                "pitch_rad": round(self.config.pitch_rad, 5),
                "roll_rad": round(self.config.roll_rad, 5),
            },
            semantic_mask_5class=seg,
            metric_depth_m=depth,
            object_annotations=tuple(annotations),
            traffic_light_state=tl_state,
        )
        return frame, gt_bundle

    @staticmethod
    def label_display_copy(rgb_image: np.ndarray, extra_text: str = "") -> np.ndarray:
        """Return a display-only copy stamped clearly as SYNTHETIC VIRTUAL CAMERA (never mutate raw frame)."""
        out = rgb_image.copy()
        text = "SYNTHETIC VIRTUAL CAMERA — SIMULATION ONLY"
        if extra_text:
            text = f"{text} | {extra_text}"
        cv2.rectangle(out, (0, 0), (out.shape[1], 24), (16, 20, 26), -1)
        cv2.putText(out, text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (56, 212, 224), 1, cv2.LINE_AA)
        return out
