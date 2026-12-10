"""Parametric synthetic road world geometry for Phase 05 closed-loop simulation (Workstream G).

Supports reproducible straight, constant-radius curved, and S-curve multi-lane roads with
explicit lane markings, road boundaries, shoulders, stop lines, synthetic traffic lights,
and exact Frenet (s, d) <-> world (x, y) transformations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class TrafficLightSpec:
    """Synthetic traffic light positioned at arc-length s_m along the road."""

    stop_line_s_m: float
    initial_state: str = "green"  # "green", "yellow", "red"
    change_at_sec: float | None = None
    state_after_change: str | None = None
    pole_lateral_offset_m: float = -4.2
    height_m: float = 4.6

    def __post_init__(self) -> None:
        if self.initial_state not in {"green", "yellow", "red"}:
            raise ValueError(f"Unsupported traffic light state: {self.initial_state!r}")
        if self.state_after_change is not None and self.state_after_change not in {"green", "yellow", "red"}:
            raise ValueError(f"Unsupported traffic light state_after_change: {self.state_after_change!r}")

    def state_at(self, t_sec: float) -> str:
        if (
            self.change_at_sec is not None
            and self.state_after_change is not None
            and t_sec >= self.change_at_sec
        ):
            return self.state_after_change
        return self.initial_state


@dataclass(frozen=True)
class RoadSpec:
    """Declarative reproducible road geometry specification (all SI meters/radians)."""

    road_id: str
    geometry_type: str = "straight"  # "straight", "curve", "s_curve", "polyline"
    length_m: float = 200.0
    sample_step_m: float = 1.0
    lane_width_m: float = 3.6
    lanes_left: int = 1
    lanes_right: int = 1
    shoulder_width_m: float = 1.6
    corridor_half_width_m: float = 3.2
    # Curve parameters
    curve_radius_m: float = 75.0
    curve_sign: float = 1.0  # +1 left turn, -1 right turn
    # S-curve parameters
    scurve_amplitude_m: float = 4.0
    scurve_wavelength_m: float = 140.0
    scurve_ramp_m: float = 25.0
    # Optional custom centerline polyline
    custom_waypoints_xy: tuple[tuple[float, float], ...] = ()
    # Optional synthetic traffic control
    traffic_light: TrafficLightSpec | None = None
    # Explicit static unknown regions in world frame
    unknown_regions_xy: tuple[tuple[tuple[float, float], ...], ...] = ()

    def __post_init__(self) -> None:
        if self.geometry_type not in {"straight", "curve", "s_curve", "polyline"}:
            raise ValueError(f"Unsupported road geometry_type: {self.geometry_type!r}")
        if self.length_m <= 5.0 or self.sample_step_m <= 0.05:
            raise ValueError("Invalid road length_m or sample_step_m")
        if self.lane_width_m <= 1.5 or self.shoulder_width_m < 0.0 or self.corridor_half_width_m <= 0.5:
            raise ValueError("Invalid lane, shoulder, or corridor width")


@dataclass(frozen=True)
class RoadSample:
    s_m: float
    x_m: float
    y_m: float
    yaw_rad: float
    curvature_rad_per_m: float


class SyntheticRoadWorld:
    """Compiled multi-lane road geometry with fast Frenet queries, markings, and boundary polygons."""

    def __init__(self, spec: RoadSpec) -> None:
        self.spec = spec
        pts = self._build_centerline_points(spec)
        self._xy = np.asarray(pts, dtype=np.float64)
        diffs = np.diff(self._xy, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        valid = seg_lens > 1e-9
        if not np.all(valid):
            keep = np.concatenate([[True], valid])
            self._xy = self._xy[keep]
            diffs = np.diff(self._xy, axis=0)
            seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        self._s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        self._seg_lens = seg_lens
        self._seg_ux = diffs[:, 0] / seg_lens
        self._seg_uy = diffs[:, 1] / seg_lens
        seg_yaws = np.arctan2(diffs[:, 1], diffs[:, 0])
        self._yaw = np.unwrap(np.concatenate([seg_yaws, [seg_yaws[-1]]]))
        # Smooth curvature via central difference of unwrapped yaw w.r.t. arclength
        self._kappa = np.zeros_like(self._s)
        if len(self._s) >= 3:
            ds_central = np.maximum(1e-6, self._s[2:] - self._s[:-2])
            self._kappa[1:-1] = (self._yaw[2:] - self._yaw[:-2]) / ds_central
            self._kappa[0] = self._kappa[1]
            self._kappa[-1] = self._kappa[-2]
        self._nx = -np.sin(self._yaw)
        self._ny = np.cos(self._yaw)
        self._total_length = float(self._s[-1])

        # Total paved road half-width (ego lane centered at d=0, plus adjacent lanes)
        self.road_left_edge_d = (0.5 + spec.lanes_left) * spec.lane_width_m
        self.road_right_edge_d = -(0.5 + spec.lanes_right) * spec.lane_width_m
        self.outer_left_shoulder_d = self.road_left_edge_d + spec.shoulder_width_m
        self.outer_right_shoulder_d = self.road_right_edge_d - spec.shoulder_width_m

    @staticmethod
    def _build_centerline_points(spec: RoadSpec) -> list[tuple[float, float]]:
        if spec.geometry_type == "polyline":
            if len(spec.custom_waypoints_xy) < 2:
                raise ValueError("polyline road requires >= 2 custom_waypoints_xy")
            return list(spec.custom_waypoints_xy)
        n = int(round(spec.length_m / spec.sample_step_m)) + 1
        pts: list[tuple[float, float]] = []
        if spec.geometry_type == "straight":
            for i in range(n):
                pts.append((float(i * spec.sample_step_m), 0.0))
        elif spec.geometry_type == "curve":
            r = max(15.0, float(spec.curve_radius_m))
            sgn = 1.0 if spec.curve_sign >= 0.0 else -1.0
            for i in range(n):
                s = float(i * spec.sample_step_m)
                theta = sgn * (s / r)
                x = r * math.sin(abs(theta))
                y = sgn * r * (1.0 - math.cos(theta))
                pts.append((round(x, 5), round(y, 5)))
        elif spec.geometry_type == "s_curve":
            amp = float(spec.scurve_amplitude_m)
            wl = max(20.0, float(spec.scurve_wavelength_m))
            ramp = max(1.0, float(spec.scurve_ramp_m))
            for i in range(n):
                x = float(i * spec.sample_step_m)
                blend = min(1.0, x / ramp)
                # C1 smooth ramp into sine wave
                smooth_blend = blend * blend * (3.0 - 2.0 * blend)
                y = amp * math.sin(2.0 * math.pi * x / wl) * smooth_blend
                pts.append((round(x, 5), round(y, 5)))
        return pts

    @property
    def total_length_m(self) -> float:
        return self._total_length

    @property
    def centerline_xy(self) -> np.ndarray:
        return self._xy.copy()

    def planner_waypoints_xy(self, stride_m: float = 4.0) -> tuple[tuple[float, float], ...]:
        """Coarse-sampled centerline waypoints suitable for RouteIntent.reference_path_xy."""
        step = max(1, int(round(stride_m / self.spec.sample_step_m)))
        pts = [(round(float(self._xy[i, 0]), 4), round(float(self._xy[i, 1]), 4)) for i in range(0, len(self._xy), step)]
        last = (round(float(self._xy[-1, 0]), 4), round(float(self._xy[-1, 1]), 4))
        if pts[-1] != last:
            pts.append(last)
        return tuple(pts)

    def sample_at_s(self, s_m: float) -> RoadSample:
        """Interpolate centerline (x, y, yaw, kappa) at arclength s_m."""
        sc = float(np.clip(s_m, 0.0, self._total_length))
        idx = int(np.searchsorted(self._s, sc, side="right")) - 1
        idx = max(0, min(idx, len(self._s) - 2))
        ds = max(1e-9, float(self._s[idx + 1] - self._s[idx]))
        frac = (sc - float(self._s[idx])) / ds
        x = float(self._xy[idx, 0] + frac * (self._xy[idx + 1, 0] - self._xy[idx, 0]))
        y = float(self._xy[idx, 1] + frac * (self._xy[idx + 1, 1] - self._xy[idx, 1]))
        yaw = float(self._yaw[idx] + frac * (self._yaw[idx + 1] - self._yaw[idx]))
        kappa = float(self._kappa[idx] + frac * (self._kappa[idx + 1] - self._kappa[idx]))
        return RoadSample(s_m=sc, x_m=x, y_m=y, yaw_rad=yaw, curvature_rad_per_m=kappa)

    def frenet_to_world(self, s_m: float, d_m: float) -> tuple[float, float, float]:
        """Map (s, d) in road coordinates to world (x, y, road_yaw_rad) consistent with world_to_frenet."""
        sc = float(np.clip(s_m, 0.0, self._total_length))
        idx = int(np.searchsorted(self._s, sc, side="right")) - 1
        idx = max(0, min(idx, len(self._s) - 2))
        ds = max(1e-9, float(self._s[idx + 1] - self._s[idx]))
        frac = (sc - float(self._s[idx])) / ds
        cx = float(self._xy[idx, 0] + frac * (self._xy[idx + 1, 0] - self._xy[idx, 0]))
        cy = float(self._xy[idx, 1] + frac * (self._xy[idx + 1, 1] - self._xy[idx, 1]))
        yaw = float(self._yaw[idx] + frac * (self._yaw[idx + 1] - self._yaw[idx]))
        nx = float(-self._seg_uy[idx])
        ny = float(self._seg_ux[idx])
        return cx + d_m * nx, cy + d_m * ny, yaw

    def world_to_frenet(self, x_m: float, y_m: float) -> tuple[float, float, float, float]:
        """Project world (x, y) onto centerline returning (s_m, signed_d_m, road_yaw_rad, kappa)."""
        p0 = self._xy[:-1]
        dx = x_m - p0[:, 0]
        dy = y_m - p0[:, 1]
        proj = dx * self._seg_ux + dy * self._seg_uy
        t = np.clip(proj / self._seg_lens, 0.0, 1.0)
        cx = p0[:, 0] + t * self._seg_lens * self._seg_ux
        cy = p0[:, 1] + t * self._seg_lens * self._seg_uy
        dist_sq = (x_m - cx) ** 2 + (y_m - cy) ** 2
        best = int(np.argmin(dist_sq))
        s_val = float(self._s[best] + t[best] * self._seg_lens[best])
        nx = -self._seg_uy[best]
        ny = self._seg_ux[best]
        signed_d = float((x_m - cx[best]) * nx + (y_m - cy[best]) * ny)
        yaw = float(self._yaw[best] + t[best] * (self._yaw[best + 1] - self._yaw[best]))
        kappa = float(self._kappa[best] + t[best] * (self._kappa[best + 1] - self._kappa[best]))
        return s_val, signed_d, yaw, kappa

    def ribbon_polygon_world(self, d_right: float, d_left: float, *, s_min: float = 0.0, s_max: float | None = None, step: int = 2) -> list[list[float]]:
        """Return closed world-frame polygon for lateral band [d_right, d_left] strictly within [s_min, s_max]."""
        s_lo = float(np.clip(s_min, 0.0, self._total_length))
        s_hi = self._total_length if s_max is None else float(np.clip(s_max, s_lo, self._total_length))
        if s_hi <= s_lo + 1e-6:
            return []
        interior = self._s[(self._s > s_lo + 1e-6) & (self._s < s_hi - 1e-6)]
        if interior.size > 0:
            interior = interior[::max(1, step)]
        s_samples = [s_lo, *(float(v) for v in interior), s_hi]
        left_pts: list[list[float]] = []
        right_pts: list[list[float]] = []
        for sv in s_samples:
            lx, ly, _ = self.frenet_to_world(sv, d_left)
            rx, ry, _ = self.frenet_to_world(sv, d_right)
            left_pts.append([lx, ly])
            right_pts.append([rx, ry])
        right_pts.reverse()
        return left_pts + right_pts

    def corridor_polygon_world(self, extra_margin_m: float = 0.4) -> list[list[float]]:
        hw = self.spec.corridor_half_width_m + extra_margin_m
        return self.ribbon_polygon_world(-hw, hw)

    def drivable_road_polygon_world(self) -> list[list[float]]:
        return self.ribbon_polygon_world(self.road_right_edge_d, self.road_left_edge_d)

    def lane_marking_polylines_world(self) -> list[dict[str, Any]]:
        """Return lane marking polylines (style='solid'|'dashed', color='white'|'yellow', d_offset, points_xy)."""
        lw = self.spec.lane_width_m
        markings: list[dict[str, Any]] = []
        # Ego lane edges (+/- 0.5 * lw) and adjacent lane boundaries
        offsets: list[tuple[float, str, str]] = [
            (self.road_right_edge_d, "solid", "white"),
            (self.road_left_edge_d, "solid", "white"),
        ]
        for k in range(-self.spec.lanes_right, self.spec.lanes_left + 1):
            d_line = (k - 0.5) * lw
            if abs(d_line - self.road_right_edge_d) < 0.05 or abs(d_line - self.road_left_edge_d) < 0.05:
                continue
            color = "yellow" if abs(d_line - 0.5 * lw) < 0.05 and self.spec.lanes_left >= 1 else "white"
            offsets.append((d_line, "dashed", color))

        for d_off, style, color in offsets:
            pts = np.column_stack([self._xy[:, 0] + d_off * self._nx, self._xy[:, 1] + d_off * self._ny])
            markings.append(
                {
                    "d_offset_m": round(float(d_off), 3),
                    "style": style,
                    "color": color,
                    "points_xy": pts,
                    "s_m": self._s,
                }
            )
        return markings

    def traffic_light_state_at(self, t_sec: float) -> str | None:
        if self.spec.traffic_light is None:
            return None
        return self.spec.traffic_light.state_at(t_sec)

    @property
    def stop_line_s_m(self) -> float | None:
        if self.spec.traffic_light is None:
            return None
        return self.spec.traffic_light.stop_line_s_m

    def is_within_corridor(self, x_m: float, y_m: float, vehicle_width_m: float, tolerance_m: float = 0.05) -> bool:
        _, d, _, _ = self.world_to_frenet(x_m, y_m)
        return abs(d) + 0.5 * vehicle_width_m <= self.spec.corridor_half_width_m + tolerance_m

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "road_id": self.spec.road_id,
            "geometry_type": self.spec.geometry_type,
            "length_m": round(self._total_length, 3),
            "lane_width_m": self.spec.lane_width_m,
            "lanes_left": self.spec.lanes_left,
            "lanes_right": self.spec.lanes_right,
            "shoulder_width_m": self.spec.shoulder_width_m,
            "corridor_half_width_m": self.spec.corridor_half_width_m,
            "stop_line_s_m": self.stop_line_s_m,
        }
