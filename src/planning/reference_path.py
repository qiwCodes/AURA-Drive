"""Arclength-parameterized 2D reference path utilities for Frenet planning (Workstream F)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


class ReferencePath:
    """Deterministic piecewise-smooth 2D reference path supporting Cartesian <-> Frenet transforms."""

    def __init__(self, waypoints_xy: Sequence[tuple[float, float]], sample_step_m: float = 0.5) -> None:
        pts = np.asarray(waypoints_xy, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2 or not np.isfinite(pts).all():
            raise ValueError("ReferencePath requires at least 2 finite (x, y) waypoints")

        # Densify along polyline then gently smooth tangent/curvature without distorting endpoints
        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        keep = np.concatenate(([True], seg_lens > 1e-6))
        pts = pts[keep]
        if len(pts) < 2:
            raise ValueError("ReferencePath waypoints cannot all be identical")

        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        s_raw = np.concatenate(([0.0], np.cumsum(seg_lens)))
        self.total_length_m = float(s_raw[-1])

        n_samples = max(2, int(math.ceil(self.total_length_m / max(0.1, sample_step_m))) + 1)
        self.s = np.linspace(0.0, self.total_length_m, n_samples, dtype=np.float64)
        self.x = np.interp(self.s, s_raw, pts[:, 0])
        self.y = np.interp(self.s, s_raw, pts[:, 1])

        dx = np.gradient(self.x, self.s)
        dy = np.gradient(self.y, self.s)
        self.yaw = np.arctan2(dy, dx)
        self.unwrapped_yaw = np.unwrap(self.yaw)
        self.kappa = np.gradient(self.unwrapped_yaw, self.s)
        # Clamp extreme numerical corner spikes at polyline vertices
        self.kappa = np.clip(self.kappa, -0.5, 0.5)

    def sample_at_s(self, s_query: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sq = np.clip(np.asarray(s_query, dtype=np.float64), 0.0, self.total_length_m)
        x = np.interp(sq, self.s, self.x)
        y = np.interp(sq, self.s, self.y)
        yaw = np.interp(sq, self.s, self.unwrapped_yaw)
        kappa = np.interp(sq, self.s, self.kappa)
        return x, y, yaw, kappa

    def frenet_to_cartesian(self, s: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rx, ry, ryaw, rkappa = self.sample_at_s(s)
        # Normal vector pointing left (+y_ref) is (-sin(yaw), cos(yaw))
        cx = rx - d * np.sin(ryaw)
        cy = ry + d * np.cos(ryaw)
        return cx, cy, ryaw, rkappa

    def project_xy_to_frenet(self, x_m: float, y_m: float) -> tuple[float, float, float, float]:
        """Return (s_m, d_m, yaw_ref_rad, kappa_ref) for an XY point."""
        dists_sq = (self.x - x_m) ** 2 + (self.y - y_m) ** 2
        idx = int(np.argmin(dists_sq))
        # Local linear projection along tangent
        rx, ry, ryaw, rkappa = float(self.x[idx]), float(self.y[idx]), float(self.yaw[idx]), float(self.kappa[idx])
        dx = x_m - rx
        dy = y_m - ry
        ds = dx * math.cos(ryaw) + dy * math.sin(ryaw)
        s_proj = float(np.clip(self.s[idx] + ds, 0.0, self.total_length_m))
        rx2, ry2, ryaw2, rkappa2 = self.sample_at_s(s_proj)
        dx2 = x_m - float(rx2)
        dy2 = y_m - float(ry2)
        d_proj = -dx2 * math.sin(float(ryaw2)) + dy2 * math.cos(float(ryaw2))
        return s_proj, float(d_proj), float(ryaw2), float(rkappa2)
