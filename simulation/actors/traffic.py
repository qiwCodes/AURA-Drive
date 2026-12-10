"""Deterministic scripted traffic actors independent of ego planner internals (Workstream G).

Actors follow either Cartesian kinematic schedules or road-Frenet schedules (allowing smooth
lead-vehicle driving along curved and S-curve roads!). They NEVER read planner trajectories,
controller outputs, or hidden ego intent to artificially avoid collisions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from simulation.world.road import SyntheticRoadWorld

_DEFAULT_HEIGHTS_M: dict[str, float] = {
    "car": 1.50,
    "truck": 2.65,
    "bus": 3.00,
    "pedestrian": 1.72,
    "cyclist": 1.65,
    "barrier": 1.05,
}

_DEFAULT_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "car": (185, 58, 52),
    "truck": (72, 108, 152),
    "bus": (205, 165, 52),
    "pedestrian": (212, 156, 72),
    "cyclist": (66, 168, 142),
    "barrier": (222, 118, 36),
}


@dataclass(frozen=True)
class ActorKinematics:
    """Instantaneous true simulator state of one traffic actor (SI units)."""

    actor_id: str
    canonical_class: str
    x_m: float
    y_m: float
    yaw_rad: float
    vx_mps: float
    vy_mps: float
    length_m: float
    width_m: float
    height_m: float
    timestamp_sec: float
    is_static: bool
    color_rgb: tuple[int, int, int]


@dataclass(frozen=True)
class TrafficActorSpec:
    """Declarative traffic actor specification supporting Cartesian OR Frenet road-following motion."""

    actor_id: str
    canonical_class: str  # "car", "truck", "pedestrian", "cyclist", "barrier"
    # Cartesian initial pose (used when follow_road_frenet=False)
    x0_m: float = 30.0
    y0_m: float = 0.0
    yaw0_rad: float = 0.0
    vx0_mps: float = 0.0
    vy0_mps: float = 0.0
    # Optional road-aligned Frenet coordinates (used when follow_road_frenet=True)
    follow_road_frenet: bool = False
    s0_m: float | None = None
    d0_m: float = 0.0
    vs0_mps: float = 0.0
    # Physical dimensions (SI meters)
    length_m: float = 4.5
    width_m: float = 1.9
    height_m: float | None = None
    color_rgb: tuple[int, int, int] | None = None
    # Deterministic motion schedule parameters (never reads ego planner!)
    decel_start_sec: float | None = None
    decel_mps2: float = 0.0
    cutin_start_sec: float | None = None
    cutin_end_sec: float | None = None
    cutin_target_lateral_m: float | None = None  # world y (Cartesian) or Frenet d (road-following)
    # Fault metadata (used strictly by synthetic perception layer, never alters true physics)
    track_id_switch_sec: float | None = None
    switched_actor_id: str | None = None
    hide_velocity_even_in_oracle: bool = False
    drop_frames: tuple[int, ...] = ()

    @property
    def resolved_height_m(self) -> float:
        if self.height_m is not None:
            return float(self.height_m)
        return _DEFAULT_HEIGHTS_M.get(self.canonical_class, 1.50)

    @property
    def resolved_color_rgb(self) -> tuple[int, int, int]:
        if self.color_rgb is not None:
            return self.color_rgb
        return _DEFAULT_COLORS_RGB.get(self.canonical_class, (160, 160, 175))

    def _longitudinal_at(self, pos0: float, v0: float, t_sec: float) -> tuple[float, float]:
        if self.decel_start_sec is None or t_sec <= self.decel_start_sec or abs(self.decel_mps2) < 1e-6:
            return pos0 + v0 * t_sec, v0
        t1 = self.decel_start_sec
        dt = t_sec - t1
        p1 = pos0 + v0 * t1
        if self.decel_mps2 < 0.0 and v0 > 0.0:
            t_stop = -v0 / self.decel_mps2
            if dt >= t_stop:
                return p1 + v0 * t_stop + 0.5 * self.decel_mps2 * (t_stop**2), 0.0
            return p1 + v0 * dt + 0.5 * self.decel_mps2 * (dt**2), v0 + self.decel_mps2 * dt
        return p1 + v0 * dt + 0.5 * self.decel_mps2 * (dt**2), max(0.0, v0 + self.decel_mps2 * dt)

    def _lateral_at(self, lat0: float, vlat0: float, t_sec: float) -> tuple[float, float]:
        if (
            self.cutin_start_sec is not None
            and self.cutin_end_sec is not None
            and self.cutin_target_lateral_m is not None
            and self.cutin_end_sec > self.cutin_start_sec
        ):
            ta, tb = self.cutin_start_sec, self.cutin_end_sec
            if t_sec <= ta:
                return lat0, 0.0
            if t_sec >= tb:
                return self.cutin_target_lateral_m, 0.0
            dur = tb - ta
            u = (t_sec - ta) / dur
            dl = self.cutin_target_lateral_m - lat0
            pos = lat0 + 0.5 * dl * (1.0 - math.cos(math.pi * u))
            vel = 0.5 * dl * (math.pi / dur) * math.sin(math.pi * u)
            return pos, vel
        return lat0 + vlat0 * t_sec, vlat0

    def state_at(self, t_sec: float, road: SyntheticRoadWorld | None = None) -> ActorKinematics:
        """Compute exact deterministic ground-truth actor pose & velocity at t_sec."""
        t = max(0.0, float(t_sec))
        if self.follow_road_frenet and road is not None:
            s0 = self.s0_m if self.s0_m is not None else self.x0_m
            s_cur, vs = self._longitudinal_at(s0, self.vs0_mps, t)
            d_cur, vd = self._lateral_at(self.d0_m, 0.0, t)
            x, y, road_yaw = road.frenet_to_world(s_cur, d_cur)
            c, s = math.cos(road_yaw), math.sin(road_yaw)
            vx = vs * c - vd * s
            vy = vs * s + vd * c
            spd = math.hypot(vx, vy)
            yaw = math.atan2(vy, vx) if spd > 0.15 else road_yaw
            is_static = abs(self.vs0_mps) < 1e-6 and self.cutin_target_lateral_m is None and abs(self.decel_mps2) < 1e-6
        else:
            x, vx = self._longitudinal_at(self.x0_m, self.vx0_mps, t)
            y, vy = self._lateral_at(self.y0_m, self.vy0_mps, t)
            spd = math.hypot(vx, vy)
            yaw = math.atan2(vy, vx) if spd > 0.15 else self.yaw0_rad
            is_static = (
                abs(self.vx0_mps) < 1e-6
                and abs(self.vy0_mps) < 1e-6
                and self.cutin_target_lateral_m is None
                and abs(self.decel_mps2) < 1e-6
            )

        return ActorKinematics(
            actor_id=self.actor_id,
            canonical_class=self.canonical_class,
            x_m=round(x, 5),
            y_m=round(y, 5),
            yaw_rad=round(yaw, 5),
            vx_mps=round(vx, 5),
            vy_mps=round(vy, 5),
            length_m=self.length_m,
            width_m=self.width_m,
            height_m=self.resolved_height_m,
            timestamp_sec=round(t, 5),
            is_static=is_static,
            color_rgb=self.resolved_color_rgb,
        )

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "canonical_class": self.canonical_class,
            "x0_m": self.x0_m,
            "y0_m": self.y0_m,
            "yaw0_rad": self.yaw0_rad,
            "vx0_mps": self.vx0_mps,
            "vy0_mps": self.vy0_mps,
            "follow_road_frenet": self.follow_road_frenet,
            "s0_m": self.s0_m,
            "d0_m": self.d0_m,
            "vs0_mps": self.vs0_mps,
            "length_m": self.length_m,
            "width_m": self.width_m,
            "height_m": self.height_m,
            "color_rgb": list(self.color_rgb) if self.color_rgb is not None else None,
            "decel_start_sec": self.decel_start_sec,
            "decel_mps2": self.decel_mps2,
            "cutin_start_sec": self.cutin_start_sec,
            "cutin_end_sec": self.cutin_end_sec,
            "cutin_target_lateral_m": self.cutin_target_lateral_m,
            "track_id_switch_sec": self.track_id_switch_sec,
            "switched_actor_id": self.switched_actor_id,
            "hide_velocity_even_in_oracle": self.hide_velocity_even_in_oracle,
            "drop_frames": list(self.drop_frames),
        }
