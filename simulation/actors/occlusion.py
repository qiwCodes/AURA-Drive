"""2D line-of-sight angular visibility & occlusion shadow analyzer (Workstream G & H).

Computes geometric visibility ratios for traffic actors from the ego sensor position and
generates world-frame occlusion shadow polygons cast behind solid foreground obstacles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .traffic import ActorKinematics


@dataclass(frozen=True)
class ActorVisibilityReport:
    actor_id: str
    distance_m: float
    in_forward_fov: bool
    visibility_ratio: float  # 0.0 (fully occluded / out of FOV) .. 1.0 (fully unobstructed)
    occluded_by_actor_id: str | None


def _actor_corners_world(actor: ActorKinematics) -> np.ndarray:
    hl, hw = 0.5 * actor.length_m, 0.5 * actor.width_m
    c, s = math.cos(actor.yaw_rad), math.sin(actor.yaw_rad)
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=np.float64)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([actor.x_m, actor.y_m], dtype=np.float64)


def _angular_span_in_ego_frame(
    corners_world: np.ndarray,
    sensor_x: float,
    sensor_y: float,
    sensor_yaw: float,
) -> tuple[float, float, float, float]:
    """Return (min_angle_rad, max_angle_rad, min_dist_m, center_x_ego)."""
    dx = corners_world[:, 0] - sensor_x
    dy = corners_world[:, 1] - sensor_y
    c, s = math.cos(sensor_yaw), math.sin(sensor_yaw)
    ex = dx * c + dy * s
    ey = -dx * s + dy * c
    angles = np.arctan2(ey, ex)
    dists = np.hypot(ex, ey)
    # Unwrap angular span around mean direction to avoid +/-pi discontinuities
    center_ang = math.atan2(float(np.mean(ey)), float(np.mean(ex)))
    rel = np.arctan2(np.sin(angles - center_ang), np.cos(angles - center_ang))
    return (
        center_ang + float(np.min(rel)),
        center_ang + float(np.max(rel)),
        float(np.min(dists)),
        float(np.mean(ex)),
    )


class OcclusionAnalyzer:
    """Fast deterministic 2D angular occlusion and shadow-polygon analyzer."""

    def __init__(self, half_fov_rad: float = math.radians(52.0), max_range_m: float = 75.0) -> None:
        self.half_fov_rad = float(half_fov_rad)
        self.max_range_m = float(max_range_m)

    def analyze(
        self,
        *,
        sensor_x_m: float,
        sensor_y_m: float,
        sensor_yaw_rad: float,
        actors: Sequence[ActorKinematics],
        n_rays_per_actor: int = 11,
    ) -> tuple[dict[str, ActorVisibilityReport], list[list[list[float]]]]:
        """Return (visibility_by_actor_id, world_frame_shadow_polygons)."""
        spans: list[tuple[ActorKinematics, float, float, float, float, np.ndarray]] = []
        for a in actors:
            corners = _actor_corners_world(a)
            amin, amax, dmin, x_ego = _angular_span_in_ego_frame(corners, sensor_x_m, sensor_y_m, sensor_yaw_rad)
            spans.append((a, amin, amax, dmin, x_ego, corners))

        # Sort near-to-far for occlusion casting
        spans.sort(key=lambda item: item[3])

        reports: dict[str, ActorVisibilityReport] = {}
        occluders: list[tuple[str, float, float, float, float]] = []  # (id, amin, amax, dist, height)
        shadow_polys: list[list[list[float]]] = []

        for actor, amin, amax, dmin, x_ego, corners in spans:
            in_fov = (
                x_ego > 0.5
                and dmin <= self.max_range_m
                and amax >= -self.half_fov_rad
                and amin <= self.half_fov_rad
            )
            if not in_fov:
                reports[actor.actor_id] = ActorVisibilityReport(
                    actor_id=actor.actor_id,
                    distance_m=round(dmin, 3),
                    in_forward_fov=False,
                    visibility_ratio=0.0,
                    occluded_by_actor_id=None,
                )
                continue

            # Cast deterministic sample rays across actor angular span inside FOV
            lo = max(amin, -self.half_fov_rad)
            hi = min(amax, self.half_fov_rad)
            if hi <= lo + 1e-6:
                rays = np.array([0.5 * (lo + hi)], dtype=np.float64)
            else:
                rays = np.linspace(lo, hi, max(3, n_rays_per_actor))

            visible_rays = 0
            blocker_counts: dict[str, int] = {}
            for ray_ang in rays:
                blocked_by: str | None = None
                for occ_id, o_min, o_max, o_dist, o_h in occluders:
                    # Only foreground objects at least 0.5 m closer and tall enough block line of sight
                    if o_dist + 0.5 < dmin and o_min <= ray_ang <= o_max and o_h >= 0.7 * actor.height_m:
                        blocked_by = occ_id
                        break
                if blocked_by is None:
                    visible_rays += 1
                else:
                    blocker_counts[blocked_by] = blocker_counts.get(blocked_by, 0) + 1

            vis_ratio = visible_rays / float(len(rays))
            primary_blocker = max(blocker_counts.items(), key=lambda kv: kv[1])[0] if blocker_counts else None
            reports[actor.actor_id] = ActorVisibilityReport(
                actor_id=actor.actor_id,
                distance_m=round(dmin, 3),
                in_forward_fov=True,
                visibility_ratio=round(vis_ratio, 4),
                occluded_by_actor_id=primary_blocker,
            )

            # Solid actors cast occlusion wedges behind them in world frame
            if actor.canonical_class in {"car", "truck", "bus", "barrier"} and dmin > 1.0:
                occluders.append((actor.actor_id, amin, amax, dmin, actor.height_m))
                # Build world shadow quad from actor angular extrema out to max_range_m
                ang_world_1 = sensor_yaw_rad + amin
                ang_world_2 = sensor_yaw_rad + amax
                r_near = dmin + 0.5 * min(actor.length_m, actor.width_m)
                r_far = min(self.max_range_m, r_near + 32.0)
                p1 = [sensor_x_m + r_near * math.cos(ang_world_1), sensor_y_m + r_near * math.sin(ang_world_1)]
                p2 = [sensor_x_m + r_near * math.cos(ang_world_2), sensor_y_m + r_near * math.sin(ang_world_2)]
                p3 = [sensor_x_m + r_far * math.cos(ang_world_2), sensor_y_m + r_far * math.sin(ang_world_2)]
                p4 = [sensor_x_m + r_far * math.cos(ang_world_1), sensor_y_m + r_far * math.sin(ang_world_1)]
                shadow_polys.append([p1, p2, p3, p4])

        return reports, shadow_polys
