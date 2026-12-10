"""Deterministic scenario manifests strictly separated into Dev, Mandatory Acceptance, Held-Out, and Seeded Stress suites.

Every scenario is 100% synthetic software simulation with explicit SI units and reproducible geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ScenarioActorSpec:
    """Deterministic ground-truth synthetic actor kinematic schedule."""

    actor_id: str
    canonical_class: str  # "car", "truck", "pedestrian", "cyclist", "barrier"
    x0_m: float
    y0_m: float
    yaw0_rad: float
    length_m: float
    width_m: float
    vx0_mps: float = 0.0
    vy0_mps: float = 0.0
    # Optional piecewise maneuvers
    decel_start_sec: float | None = None
    decel_mps2: float = 0.0
    cutin_start_sec: float | None = None
    cutin_end_sec: float | None = None
    cutin_target_y_m: float | None = None
    track_id_switch_sec: float | None = None
    switched_actor_id: str | None = None
    hide_velocity_even_in_oracle: bool = False
    drop_frames: tuple[int, ...] = ()

    def state_at(self, t_sec: float) -> tuple[float, float, float, float, float]:
        """Return exact deterministic ground-truth (x_m, y_m, yaw_rad, vx_mps, vy_mps) at t_sec."""
        # Longitudinal kinematics with optional abrupt braking (clamped at v >= 0)
        vx0 = self.vx0_mps
        if self.decel_start_sec is None or t_sec <= self.decel_start_sec or abs(self.decel_mps2) < 1e-6:
            x = self.x0_m + vx0 * t_sec
            vx = vx0
        else:
            t1 = self.decel_start_sec
            dt = t_sec - t1
            x_at_t1 = self.x0_m + vx0 * t1
            if self.decel_mps2 < 0.0 and vx0 > 0.0:
                t_stop = -vx0 / self.decel_mps2
                if dt >= t_stop:
                    x = x_at_t1 + vx0 * t_stop + 0.5 * self.decel_mps2 * (t_stop**2)
                    vx = 0.0
                else:
                    x = x_at_t1 + vx0 * dt + 0.5 * self.decel_mps2 * (dt**2)
                    vx = vx0 + self.decel_mps2 * dt
            else:
                x = x_at_t1 + vx0 * dt + 0.5 * self.decel_mps2 * (dt**2)
                vx = vx0 + self.decel_mps2 * dt

        # Lateral kinematics with optional smooth cosine cut-in maneuver
        if (
            self.cutin_start_sec is not None
            and self.cutin_end_sec is not None
            and self.cutin_target_y_m is not None
            and self.cutin_end_sec > self.cutin_start_sec
        ):
            t_a, t_b = self.cutin_start_sec, self.cutin_end_sec
            if t_sec <= t_a:
                y = self.y0_m
                vy = 0.0
            elif t_sec >= t_b:
                y = self.cutin_target_y_m
                vy = 0.0
            else:
                dur = t_b - t_a
                u = (t_sec - t_a) / dur
                dy = self.cutin_target_y_m - self.y0_m
                y = self.y0_m + 0.5 * dy * (1.0 - math.cos(math.pi * u))
                vy = 0.5 * dy * (math.pi / dur) * math.sin(math.pi * u)
        else:
            y = self.y0_m + self.vy0_mps * t_sec
            vy = self.vy0_mps

        speed = math.hypot(vx, vy)
        yaw = math.atan2(vy, vx) if speed > 0.15 else self.yaw0_rad
        return x, y, yaw, vx, vy


@dataclass(frozen=True)
class ScenarioFaultEvent:
    """Explicit fault injected into a scenario across [start_frame, end_frame] inclusive."""

    fault_type: str
    start_frame: int = 0
    end_frame: int = 9999
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioManifest:
    """Immutable deterministic simulation scenario specification."""

    scenario_id: str
    suite: str  # "dev", "mandatory_acceptance", "heldout_final", "randomized_stress"
    category: str  # "nominal", "challenging", "fault"
    description: str
    duration_sec: float
    dt_sec: float
    reference_path_xy: tuple[tuple[float, float], ...]
    corridor_half_width_m: float
    target_speed_mps: float
    ego_x0_m: float
    ego_y0_m: float
    ego_yaw0_rad: float
    ego_v0_mps: float
    actors: tuple[ScenarioActorSpec, ...] = ()
    unknown_regions_xy: tuple[tuple[tuple[float, float], ...], ...] = ()
    fault_events: tuple[ScenarioFaultEvent, ...] = ()
    synthetic_traffic_control: str | None = None  # "green", "yellow", "red", or None
    traffic_control_change_sec: float | None = None
    traffic_control_after: str | None = None
    stop_line_s_m: float | None = None
    default_mode: str = "SIM_ORACLE"  # "SIM_ORACLE" or "SIM_PERCEPTION"
    expected_outcome: str = "safe_progress"  # "safe_progress", "safe_stop_or_hold", "safe_fallback_or_no_plan", "recovery_to_nominal"
    min_expected_progress_m: float = 0.0
    allow_termination_if_infeasible: bool = False


def _straight_pts(length_m: float = 160.0, step_m: float = 5.0) -> tuple[tuple[float, float], ...]:
    n = int(round(length_m / step_m)) + 1
    return tuple((float(i * step_m), 0.0) for i in range(n))


def _curved_pts(length_m: float = 160.0, amp_y_m: float = 5.5, wavelength_m: float = 130.0, step_m: float = 4.0) -> tuple[tuple[float, float], ...]:
    n = int(round(length_m / step_m)) + 1
    pts: list[tuple[float, float]] = []
    for i in range(n):
        x = float(i * step_m)
        y = amp_y_m * math.sin(2.0 * math.pi * x / wavelength_m) * min(1.0, x / 25.0)
        pts.append((round(x, 4), round(y, 4)))
    return tuple(pts)


def _arc_pts(radius_m: float = 75.0, arc_length_m: float = 130.0, step_m: float = 4.0, sign: float = 1.0) -> tuple[tuple[float, float], ...]:
    n = int(round(arc_length_m / step_m)) + 1
    pts: list[tuple[float, float]] = []
    for i in range(n):
        s = float(i * step_m)
        theta = sign * (s / radius_m)
        x = radius_m * math.sin(abs(theta))
        y = sign * radius_m * (1.0 - math.cos(theta))
        pts.append((round(x, 4), round(y, 4)))
    return tuple(pts)


# =====================================================================
# 1. DEV SUITE (used for verification & calibration checks ONLY)
# =====================================================================
DEV_SCENARIOS: tuple[ScenarioManifest, ...] = (
    ScenarioManifest(
        scenario_id="dev_01_straight_cruise",
        suite="dev",
        category="nominal",
        description="Dev straight reference tracking at 9.5 m/s.",
        duration_sec=8.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(150.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=7.0,
        min_expected_progress_m=55.0,
    ),
    ScenarioManifest(
        scenario_id="dev_02_lead_follow",
        suite="dev",
        category="nominal",
        description="Dev slower lead vehicle at 6.0 m/s ahead.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(160.0),
        corridor_half_width_m=3.2,
        target_speed_mps=10.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=9.0,
        actors=(
            ScenarioActorSpec("dev_lead", "car", x0_m=26.0, y0_m=0.0, yaw0_rad=0.0, length_m=4.5, width_m=1.9, vx0_mps=6.0),
        ),
        min_expected_progress_m=45.0,
    ),
    ScenarioManifest(
        scenario_id="dev_03_shoulder_bypass",
        suite="dev",
        category="nominal",
        description="Dev right-shoulder parked car requiring gentle left offset.",
        duration_sec=8.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(150.0),
        corridor_half_width_m=3.4,
        target_speed_mps=8.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        actors=(
            ScenarioActorSpec("dev_parked", "car", x0_m=32.0, y0_m=-1.55, yaw0_rad=0.0, length_m=4.5, width_m=1.8, vx0_mps=0.0),
        ),
        min_expected_progress_m=45.0,
    ),
    ScenarioManifest(
        scenario_id="dev_04_gentle_cutin",
        suite="dev",
        category="challenging",
        description="Dev adjacent vehicle cutting into ego lane.",
        duration_sec=9.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(160.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=9.0,
        actors=(
            ScenarioActorSpec(
                "dev_cutin",
                "car",
                x0_m=22.0,
                y0_m=3.1,
                yaw0_rad=0.0,
                length_m=4.5,
                width_m=1.9,
                vx0_mps=6.5,
                cutin_start_sec=1.2,
                cutin_end_sec=3.6,
                cutin_target_y_m=0.0,
            ),
        ),
        min_expected_progress_m=40.0,
    ),
)


# =====================================================================
# 2. MANDATORY DETERMINISTIC ACCEPTANCE SUITE (All Section 14 scenarios!)
# =====================================================================
MANDATORY_ACCEPTANCE_SCENARIOS: tuple[ScenarioManifest, ...] = (
    # --- NOMINAL (6 + offset bypass comparison = 7) ---
    ScenarioManifest(
        scenario_id="nom_01_straight_lane_follow",
        suite="mandatory_acceptance",
        category="nominal",
        description="Nominal straight lane following at 10 m/s with clear corridor.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(180.0),
        corridor_half_width_m=3.2,
        target_speed_mps=10.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        min_expected_progress_m=75.0,
    ),
    ScenarioManifest(
        scenario_id="nom_02_curved_reference_path",
        suite="mandatory_acceptance",
        category="nominal",
        description="Curved reference path (R=75 m) tracking at 8.5 m/s.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_arc_pts(radius_m=75.0, arc_length_m=140.0, sign=1.0),
        corridor_half_width_m=3.2,
        target_speed_mps=8.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=7.5,
        min_expected_progress_m=65.0,
    ),
    ScenarioManifest(
        scenario_id="nom_03_stationary_obstacle_ahead",
        suite="mandatory_acceptance",
        category="nominal",
        description="Stationary vehicle blocking corridor centerline at x=36 m -> smooth stop and hold.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(140.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=9.0,
        actors=(
            ScenarioActorSpec("stat_car", "car", x0_m=36.0, y0_m=0.0, yaw0_rad=0.0, length_m=4.5, width_m=1.9, vx0_mps=0.0),
        ),
        expected_outcome="safe_stop_or_hold",
        min_expected_progress_m=12.0,
    ),
    ScenarioManifest(
        scenario_id="nom_03b_offset_hazard_bypass",
        suite="mandatory_acceptance",
        category="nominal",
        description="Right-shoulder intruding stationary car (y=-1.6 m): Frenet lattice offsets cleanly while baseline stops.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(160.0),
        corridor_half_width_m=3.4,
        target_speed_mps=8.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        actors=(
            ScenarioActorSpec("shoulder_car", "car", x0_m=34.0, y0_m=-1.60, yaw0_rad=0.0, length_m=4.5, width_m=1.8, vx0_mps=0.0),
        ),
        expected_outcome="safe_progress",
        min_expected_progress_m=55.0,
    ),
    ScenarioManifest(
        scenario_id="nom_04_slower_moving_lead",
        suite="mandatory_acceptance",
        category="nominal",
        description="Slower moving lead vehicle at 5.5 m/s -> headway regulation and FOLLOW_SIMULATED_LEAD.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(180.0),
        corridor_half_width_m=3.2,
        target_speed_mps=10.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=9.5,
        actors=(
            ScenarioActorSpec("slow_lead", "car", x0_m=26.0, y0_m=0.0, yaw0_rad=0.0, length_m=4.5, width_m=1.9, vx0_mps=5.5),
        ),
        min_expected_progress_m=45.0,
    ),
    ScenarioManifest(
        scenario_id="nom_05_multi_vehicle_same_direction",
        suite="mandatory_acceptance",
        category="nominal",
        description="Multi-vehicle same-direction traffic (lead + adjacent lane cruiser).",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(180.0),
        corridor_half_width_m=3.2,
        target_speed_mps=10.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.5,
        actors=(
            ScenarioActorSpec("lead_1", "car", x0_m=30.0, y0_m=0.0, yaw0_rad=0.0, length_m=4.5, width_m=1.9, vx0_mps=6.5),
            ScenarioActorSpec("adj_left", "car", x0_m=18.0, y0_m=3.5, yaw0_rad=0.0, length_m=4.6, width_m=1.9, vx0_mps=8.2),
            ScenarioActorSpec("adj_right", "truck", x0_m=42.0, y0_m=-3.8, yaw0_rad=0.0, length_m=6.5, width_m=2.2, vx0_mps=6.0),
        ),
        min_expected_progress_m=50.0,
    ),
    ScenarioManifest(
        scenario_id="nom_06_clear_route_s_curve",
        suite="mandatory_acceptance",
        category="nominal",
        description="Clear S-curve route with synthetic green traffic control.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_curved_pts(length_m=160.0, amp_y_m=4.0, wavelength_m=140.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=7.5,
        synthetic_traffic_control="green",
        stop_line_s_m=60.0,
        min_expected_progress_m=65.0,
    ),
    # --- CHALLENGING (9) ---
    ScenarioManifest(
        scenario_id="chal_01_simulated_cut_in",
        suite="mandatory_acceptance",
        category="challenging",
        description="Adjacent-lane vehicle smoothly cuts into ego lane from left at t=1.0..3.6 s.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(180.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=9.0,
        actors=(
            ScenarioActorSpec(
                "cutin_car",
                "car",
                x0_m=24.0,
                y0_m=3.2,
                yaw0_rad=0.0,
                length_m=4.5,
                width_m=1.9,
                vx0_mps=6.5,
                cutin_start_sec=1.0,
                cutin_end_sec=3.6,
                cutin_target_y_m=0.0,
            ),
        ),
        min_expected_progress_m=45.0,
    ),
    ScenarioManifest(
        scenario_id="chal_02_abrupt_lead_decel",
        suite="mandatory_acceptance",
        category="challenging",
        description="Lead vehicle ahead at 26 m brakes sharply (-3.2 m/s^2) to full stop at t=1.6 s.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(160.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.5,
        actors=(
            ScenarioActorSpec(
                "braking_lead",
                "car",
                x0_m=26.0,
                y0_m=0.0,
                yaw0_rad=0.0,
                length_m=4.5,
                width_m=1.9,
                vx0_mps=8.5,
                decel_start_sec=1.6,
                decel_mps2=-3.2,
            ),
        ),
        expected_outcome="safe_stop_or_hold",
        min_expected_progress_m=20.0,
    ),
    ScenarioManifest(
        scenario_id="chal_03_crossing_pedestrian",
        suite="mandatory_acceptance",
        category="challenging",
        description="Synthetic pedestrian crosses ego corridor at x=32 m from left to right.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(160.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        actors=(
            ScenarioActorSpec(
                "cross_ped",
                "pedestrian",
                x0_m=32.0,
                y0_m=4.2,
                yaw0_rad=-math.pi / 2.0,
                length_m=0.7,
                width_m=0.7,
                vx0_mps=0.0,
                vy0_mps=-1.2,
            ),
        ),
        expected_outcome="safe_progress",
        min_expected_progress_m=18.0,
    ),
    ScenarioManifest(
        scenario_id="chal_04_crossing_cyclist",
        suite="mandatory_acceptance",
        category="challenging",
        description="Synthetic cyclist crosses corridor at x=36 m from right to left at 2.2 m/s.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(160.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        actors=(
            ScenarioActorSpec(
                "cross_cyc",
                "cyclist",
                x0_m=36.0,
                y0_m=-6.5,
                yaw0_rad=math.pi / 2.0,
                length_m=1.8,
                width_m=0.7,
                vx0_mps=0.0,
                vy0_mps=2.2,
            ),
        ),
        expected_outcome="safe_progress",
        min_expected_progress_m=18.0,
    ),
    ScenarioManifest(
        scenario_id="chal_05_partially_occluded_obstacle",
        suite="mandatory_acceptance",
        category="challenging",
        description="Stationary van on right shoulder occludes stopped obstacle at x=36 m.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(160.0),
        corridor_half_width_m=3.2,
        target_speed_mps=8.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=7.5,
        actors=(
            ScenarioActorSpec("occluder_van", "truck", x0_m=24.0, y0_m=-2.6, yaw0_rad=0.0, length_m=5.6, width_m=2.1, vx0_mps=0.0),
            ScenarioActorSpec("occluded_car", "car", x0_m=36.0, y0_m=-0.2, yaw0_rad=0.0, length_m=4.4, width_m=1.8, vx0_mps=0.0),
        ),
        expected_outcome="safe_stop_or_hold",
        min_expected_progress_m=10.0,
    ),
    ScenarioManifest(
        scenario_id="chal_06_unknown_occupancy_ahead",
        suite="mandatory_acceptance",
        category="challenging",
        description="Explicit UNKNOWN occupancy region spans full corridor starting at x=28 m -> must slow/stop before unknown.",
        duration_sec=9.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(140.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        unknown_regions_xy=(
            ((28.0, -6.0), (52.0, -6.0), (52.0, 6.0), (28.0, 6.0)),
        ),
        expected_outcome="safe_stop_or_hold",
        min_expected_progress_m=5.0,
    ),
    ScenarioManifest(
        scenario_id="chal_07_ambiguous_lane_geometry",
        suite="mandatory_acceptance",
        category="challenging",
        description="SIM_PERCEPTION with ambiguous lane topology -> cautious DEGRADED speed-capped planning.",
        duration_sec=8.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(150.0),
        corridor_half_width_m=3.2,
        target_speed_mps=10.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=6.0,
        fault_events=(ScenarioFaultEvent("ambiguous_lane_topology", start_frame=0, end_frame=40),),
        default_mode="SIM_PERCEPTION",
        expected_outcome="safe_progress",
        min_expected_progress_m=30.0,
    ),
    ScenarioManifest(
        scenario_id="chal_08_narrow_blocked_corridor",
        suite="mandatory_acceptance",
        category="challenging",
        description="Full-width corridor barricade at x=32 m in narrow corridor (half-width=2.0 m) -> safe stop.",
        duration_sec=9.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(140.0),
        corridor_half_width_m=2.0,
        target_speed_mps=8.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        actors=(
            ScenarioActorSpec("barricade", "barrier", x0_m=32.0, y0_m=0.0, yaw0_rad=0.0, length_m=1.5, width_m=4.2, vx0_mps=0.0),
        ),
        expected_outcome="safe_stop_or_hold",
        min_expected_progress_m=8.0,
    ),
    ScenarioManifest(
        scenario_id="chal_09_no_feasible_candidate",
        suite="mandatory_acceptance",
        category="challenging",
        description="Impossible initial condition: full-width wall 5.0 m ahead at 12 m/s -> NO_VALID_PLAN + scenario termination.",
        duration_sec=3.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(100.0),
        corridor_half_width_m=2.4,
        target_speed_mps=12.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=12.0,
        actors=(
            ScenarioActorSpec("imminent_block", "barrier", x0_m=5.0, y0_m=0.0, yaw0_rad=0.0, length_m=2.0, width_m=6.0, vx0_mps=0.0),
        ),
        expected_outcome="safe_fallback_or_no_plan",
        allow_termination_if_infeasible=True,
    ),
    # --- FAULT & RECOVERY SCENARIOS (13) ---
    ScenarioManifest(
        scenario_id="fault_01_missing_calibration",
        suite="mandatory_acceptance",
        category="fault",
        description="Missing camera calibration -> immediate NO_METRIC_PLANNING with null trajectory.",
        duration_sec=3.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(120.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        fault_events=(ScenarioFaultEvent("missing_calibration", start_frame=0, end_frame=15),),
        expected_outcome="safe_fallback_or_no_plan",
        allow_termination_if_infeasible=True,
    ),
    ScenarioManifest(
        scenario_id="fault_02_non_metric_spatial_mode",
        suite="mandatory_acceptance",
        category="fault",
        description="NON_METRIC spatial mode -> immediate NO_METRIC_PLANNING with null trajectory.",
        duration_sec=3.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(120.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        fault_events=(ScenarioFaultEvent("non_metric_mode", start_frame=0, end_frame=15),),
        expected_outcome="safe_fallback_or_no_plan",
        allow_termination_if_infeasible=True,
    ),
    ScenarioManifest(
        scenario_id="fault_03_stale_detections",
        suite="mandatory_acceptance",
        category="fault",
        description="Detection stream becomes stale at frame 8 (age=1.2s, lag=10) -> explicit fallback stop.",
        duration_sec=7.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(140.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        fault_events=(ScenarioFaultEvent("stale_detection", start_frame=8, end_frame=35),),
        expected_outcome="safe_stop_or_hold",
    ),
    ScenarioManifest(
        scenario_id="fault_04_stale_segmentation",
        suite="mandatory_acceptance",
        category="fault",
        description="Segmentation becomes stale at frame 8 (age=1.1s, lag=9) -> explicit fallback stop.",
        duration_sec=7.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(140.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        fault_events=(ScenarioFaultEvent("stale_segmentation", start_frame=8, end_frame=35),),
        expected_outcome="safe_stop_or_hold",
    ),
    ScenarioManifest(
        scenario_id="fault_05_invalid_contract_missing_ego",
        suite="mandatory_acceptance",
        category="fault",
        description="Missing simulation ego state at frame 5 -> NO_VALID_PLAN with null trajectory.",
        duration_sec=4.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(120.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        fault_events=(ScenarioFaultEvent("missing_ego_state", start_frame=5, end_frame=20),),
        expected_outcome="safe_fallback_or_no_plan",
        allow_termination_if_infeasible=True,
    ),
    ScenarioManifest(
        scenario_id="fault_06_false_positive_ego_vehicle",
        suite="mandatory_acceptance",
        category="fault",
        description="False-positive ego hood detection injected as unresolved/degraded warning -> cautious handling without treating neutralized ego area as free space.",
        duration_sec=7.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(140.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=6.5,
        fault_events=(ScenarioFaultEvent("false_ego_unresolved", start_frame=4, end_frame=18),),
        default_mode="SIM_PERCEPTION",
        expected_outcome="safe_progress",
        min_expected_progress_m=25.0,
    ),
    ScenarioManifest(
        scenario_id="fault_07_missed_obstacle_detection",
        suite="mandatory_acceptance",
        category="fault",
        description="Lead stationary obstacle experiences 2-frame detection dropout at frames 10-11 before re-detection.",
        duration_sec=9.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(150.0),
        corridor_half_width_m=3.2,
        target_speed_mps=8.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=7.5,
        actors=(
            ScenarioActorSpec("flicker_car", "car", x0_m=38.0, y0_m=0.0, yaw0_rad=0.0, length_m=4.5, width_m=1.9, vx0_mps=0.0, drop_frames=(10, 11)),
        ),
        default_mode="SIM_PERCEPTION",
        expected_outcome="safe_stop_or_hold",
    ),
    ScenarioManifest(
        scenario_id="fault_08_noisy_object_position",
        suite="mandatory_acceptance",
        category="fault",
        description="Phase 03-grounded noisy localization on slower lead vehicle under SIM_PERCEPTION.",
        duration_sec=9.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(160.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        actors=(
            ScenarioActorSpec("noisy_lead", "car", x0_m=26.0, y0_m=0.0, yaw0_rad=0.0, length_m=4.5, width_m=1.9, vx0_mps=5.5),
        ),
        fault_events=(ScenarioFaultEvent("phase03_localization_noise", start_frame=0, end_frame=50),),
        default_mode="SIM_PERCEPTION",
        expected_outcome="safe_progress",
        min_expected_progress_m=30.0,
    ),
    ScenarioManifest(
        scenario_id="fault_09_track_id_switch",
        suite="mandatory_acceptance",
        category="fault",
        description="Lead vehicle switches track ID mid-scenario at t=2.0 s under SIM_PERCEPTION.",
        duration_sec=9.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(160.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        actors=(
            ScenarioActorSpec(
                "lead_orig",
                "car",
                x0_m=26.0,
                y0_m=0.0,
                yaw0_rad=0.0,
                length_m=4.5,
                width_m=1.9,
                vx0_mps=5.8,
                track_id_switch_sec=2.0,
                switched_actor_id="lead_switched_99",
            ),
        ),
        default_mode="SIM_PERCEPTION",
        expected_outcome="safe_progress",
        min_expected_progress_m=35.0,
    ),
    ScenarioManifest(
        scenario_id="fault_10_missing_motion_data",
        suite="mandatory_acceptance",
        category="fault",
        description="Moving lead obstacle with UNKNOWN velocity provenance -> bounded envelope & TTC unavailable.",
        duration_sec=9.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(160.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        actors=(
            ScenarioActorSpec(
                "unknown_vel_lead",
                "car",
                x0_m=28.0,
                y0_m=0.0,
                yaw0_rad=0.0,
                length_m=4.5,
                width_m=1.9,
                vx0_mps=5.5,
                hide_velocity_even_in_oracle=True,
            ),
        ),
        fault_events=(ScenarioFaultEvent("force_unknown_velocity", start_frame=0, end_frame=50),),
        expected_outcome="safe_progress",
        min_expected_progress_m=30.0,
    ),
    ScenarioManifest(
        scenario_id="fault_11_unexpected_stream_reset",
        suite="mandatory_acceptance",
        category="fault",
        description="Mid-run stream/scenario ID reset at frame 12 -> clean planner state reset.",
        duration_sec=7.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(140.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        fault_events=(ScenarioFaultEvent("stream_reset", start_frame=12, end_frame=12),),
        expected_outcome="safe_progress",
        min_expected_progress_m=45.0,
    ),
    ScenarioManifest(
        scenario_id="fault_12_recovery_after_valid_inputs_return",
        suite="mandatory_acceptance",
        category="fault",
        description="Temporary degraded/stale fault on frames 6-12 followed by valid inputs -> RECOVERY streak -> FOLLOW_REFERENCE.",
        duration_sec=9.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(150.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        fault_events=(ScenarioFaultEvent("stale_detection", start_frame=6, end_frame=12),),
        expected_outcome="recovery_to_nominal",
        min_expected_progress_m=30.0,
    ),
    ScenarioManifest(
        scenario_id="fault_13_planner_exception_isolation",
        suite="mandatory_acceptance",
        category="fault",
        description="Internal planner RuntimeError injected at frame 8 -> caught fail-closed as NO_VALID_PLAN.",
        duration_sec=4.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(120.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        fault_events=(ScenarioFaultEvent("inject_planner_exception", start_frame=8, end_frame=8),),
        expected_outcome="safe_fallback_or_no_plan",
        allow_termination_if_infeasible=True,
    ),
)


# =====================================================================
# 3. HELD-OUT FINAL EVALUATION SUITE (NEVER tuned against!)
# =====================================================================
HELDOUT_FINAL_SCENARIOS: tuple[ScenarioManifest, ...] = (
    ScenarioManifest(
        scenario_id="ho_01_right_arc_curve_cruise",
        suite="heldout_final",
        category="nominal",
        description="Held-out right-hand curve (R=62 m) at 8.0 m/s.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_arc_pts(radius_m=62.0, arc_length_m=130.0, sign=-1.0),
        corridor_half_width_m=3.1,
        target_speed_mps=8.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=7.0,
        min_expected_progress_m=60.0,
    ),
    ScenarioManifest(
        scenario_id="ho_02_left_shoulder_bypass",
        suite="heldout_final",
        category="nominal",
        description="Held-out left-shoulder parked van requiring right lateral offset.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(160.0),
        corridor_half_width_m=3.5,
        target_speed_mps=8.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        actors=(
            ScenarioActorSpec("ho_van", "truck", x0_m=38.0, y0_m=1.65, yaw0_rad=0.0, length_m=5.2, width_m=1.9, vx0_mps=0.0),
        ),
        min_expected_progress_m=55.0,
    ),
    ScenarioManifest(
        scenario_id="ho_03_right_cutin_and_slowdown",
        suite="heldout_final",
        category="challenging",
        description="Held-out right-side vehicle cuts into ego lane then decelerates gently.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(170.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.5,
        actors=(
            ScenarioActorSpec(
                "ho_cutin_r",
                "car",
                x0_m=27.0,
                y0_m=-3.3,
                yaw0_rad=0.0,
                length_m=4.6,
                width_m=1.9,
                vx0_mps=7.0,
                cutin_start_sec=1.2,
                cutin_end_sec=3.8,
                cutin_target_y_m=0.0,
                decel_start_sec=4.2,
                decel_mps2=-1.5,
            ),
        ),
        min_expected_progress_m=35.0,
    ),
    ScenarioManifest(
        scenario_id="ho_04_red_to_green_stop_line",
        suite="heldout_final",
        category="challenging",
        description="Held-out synthetic red traffic control at s=32 m turning green at t=5.4 s.",
        duration_sec=11.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(150.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=7.5,
        synthetic_traffic_control="red",
        traffic_control_change_sec=5.4,
        traffic_control_after="green",
        stop_line_s_m=32.0,
        min_expected_progress_m=40.0,
    ),
    ScenarioManifest(
        scenario_id="ho_05_dual_pedestrian_and_lead",
        suite="heldout_final",
        category="challenging",
        description="Held-out slower lead vehicle plus crossing pedestrian further ahead.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(170.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=8.0,
        actors=(
            ScenarioActorSpec("ho_lead", "car", x0_m=28.0, y0_m=0.0, yaw0_rad=0.0, length_m=4.5, width_m=1.9, vx0_mps=5.5),
            ScenarioActorSpec("ho_ped", "pedestrian", x0_m=52.0, y0_m=-4.5, yaw0_rad=math.pi / 2.0, length_m=0.7, width_m=0.7, vy0_mps=1.1),
        ),
        min_expected_progress_m=35.0,
    ),
    ScenarioManifest(
        scenario_id="ho_06_unknown_patch_with_lead",
        suite="heldout_final",
        category="challenging",
        description="Held-out unknown occupancy zone at x=34 m ahead of slower lead.",
        duration_sec=9.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(150.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=7.5,
        unknown_regions_xy=(((34.0, -5.5), (56.0, -5.5), (56.0, 5.5), (34.0, 5.5)),),
        expected_outcome="safe_stop_or_hold",
    ),
    ScenarioManifest(
        scenario_id="ho_07_degraded_to_recovery",
        suite="heldout_final",
        category="fault",
        description="Held-out degraded mode on frames 5-14 returning to clean SIM_PERCEPTION.",
        duration_sec=9.0,
        dt_sec=0.2,
        reference_path_xy=_straight_pts(150.0),
        corridor_half_width_m=3.2,
        target_speed_mps=9.0,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=7.0,
        fault_events=(ScenarioFaultEvent("degraded_perception", start_frame=5, end_frame=14),),
        default_mode="SIM_PERCEPTION",
        expected_outcome="recovery_to_nominal",
        min_expected_progress_m=35.0,
    ),
    ScenarioManifest(
        scenario_id="ho_08_multi_actor_s_curve_lead",
        suite="heldout_final",
        category="challenging",
        description="Held-out S-curve with slower lead vehicle ahead.",
        duration_sec=10.0,
        dt_sec=0.2,
        reference_path_xy=_curved_pts(length_m=160.0, amp_y_m=3.5, wavelength_m=150.0),
        corridor_half_width_m=3.2,
        target_speed_mps=8.5,
        ego_x0_m=0.0,
        ego_y0_m=0.0,
        ego_yaw0_rad=0.0,
        ego_v0_mps=7.5,
        actors=(
            ScenarioActorSpec("ho_scurve_obs", "car", x0_m=42.0, y0_m=3.4, yaw0_rad=0.0, length_m=4.4, width_m=1.8, vx0_mps=0.0),
        ),
        min_expected_progress_m=55.0,
    ),
)


# =====================================================================
# 4. RANDOMIZED SEEDED STRESS SUITE (Deterministic reproducible seed!)
# =====================================================================
def generate_randomized_seeded_suite(seed: int = 202604, count: int = 24) -> tuple[ScenarioManifest, ...]:
    """Generate deterministic seeded randomized perturbation scenarios (honest stress testing)."""
    rng = np.random.default_rng(seed)
    out: list[ScenarioManifest] = []
    for idx in range(count):
        kind = idx % 4
        ego_v0 = float(round(rng.uniform(6.0, 10.5), 2))
        target_v = float(round(rng.uniform(7.5, 11.0), 2))
        half_w = float(round(rng.uniform(2.8, 3.6), 2))

        if kind == 0:
            # Perturbed lead vehicle + optional braking
            lead_x = float(round(rng.uniform(20.0, 36.0), 2))
            lead_v = float(round(rng.uniform(2.5, 7.5), 2))
            do_brake = bool(rng.random() < 0.45)
            actors = (
                ScenarioActorSpec(
                    f"rnd_{idx}_lead",
                    "car",
                    x0_m=lead_x,
                    y0_m=float(round(rng.uniform(-0.4, 0.4), 2)),
                    yaw0_rad=0.0,
                    length_m=4.5,
                    width_m=1.9,
                    vx0_mps=lead_v,
                    decel_start_sec=float(round(rng.uniform(1.2, 3.0), 2)) if do_brake else None,
                    decel_mps2=-float(round(rng.uniform(1.8, 3.8), 2)) if do_brake else 0.0,
                ),
            )
            pts = _straight_pts(160.0)
            cat = "challenging" if do_brake else "nominal"
            desc = f"Seeded lead perturbation (x0={lead_x}m, v0={lead_v}m/s, brake={do_brake})."
        elif kind == 1:
            # Perturbed cut-in maneuver (stress tests aggressive vs moderate cut-ins!)
            cut_x = float(round(rng.uniform(16.0, 30.0), 2))
            side = 1.0 if rng.random() < 0.5 else -1.0
            cut_v = float(round(rng.uniform(4.5, 8.0), 2))
            t_start = float(round(rng.uniform(0.8, 2.2), 2))
            t_dur = float(round(rng.uniform(1.6, 3.0), 2))
            actors = (
                ScenarioActorSpec(
                    f"rnd_{idx}_cutin",
                    "car",
                    x0_m=cut_x,
                    y0_m=side * float(round(rng.uniform(2.6, 3.5), 2)),
                    yaw0_rad=0.0,
                    length_m=4.5,
                    width_m=1.9,
                    vx0_mps=cut_v,
                    cutin_start_sec=t_start,
                    cutin_end_sec=round(t_start + t_dur, 2),
                    cutin_target_y_m=0.0,
                ),
            )
            pts = _straight_pts(160.0)
            cat = "challenging"
            desc = f"Seeded cut-in stress (x0={cut_x}m, v={cut_v}m/s, dur={t_dur}s)."
        elif kind == 2:
            # Perturbed crossing pedestrian/cyclist
            is_cyc = bool(rng.random() < 0.5)
            cross_x = float(round(rng.uniform(22.0, 40.0), 2))
            side = 1.0 if rng.random() < 0.5 else -1.0
            vy = -side * float(round(rng.uniform(1.1, 2.5 if is_cyc else 1.6), 2))
            actors = (
                ScenarioActorSpec(
                    f"rnd_{idx}_cross",
                    "cyclist" if is_cyc else "pedestrian",
                    x0_m=cross_x,
                    y0_m=side * float(round(rng.uniform(3.8, 6.2), 2)),
                    yaw0_rad=(-side * math.pi / 2.0),
                    length_m=1.8 if is_cyc else 0.7,
                    width_m=0.7,
                    vx0_mps=0.0,
                    vy0_mps=vy,
                ),
            )
            pts = _straight_pts(160.0)
            cat = "challenging"
            desc = f"Seeded crossing {'cyclist' if is_cyc else 'pedestrian'} (x0={cross_x}m, vy={vy}m/s)."
        else:
            # Perturbed curve + stationary offset/center obstacle
            radius = float(round(rng.uniform(55.0, 110.0), 1))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            pts = _arc_pts(radius_m=radius, arc_length_m=140.0, sign=sign)
            actors = ()
            cat = "nominal"
            desc = f"Seeded curved path stress (R={radius}m, sign={sign:+.0f})."

        out.append(
            ScenarioManifest(
                scenario_id=f"stress_{seed}_{idx:02d}",
                suite="randomized_stress",
                category=cat,
                description=desc,
                duration_sec=8.0,
                dt_sec=0.2,
                reference_path_xy=pts,
                corridor_half_width_m=half_w,
                target_speed_mps=target_v,
                ego_x0_m=0.0,
                ego_y0_m=0.0,
                ego_yaw0_rad=0.0,
                ego_v0_mps=ego_v0,
                actors=actors,
                allow_termination_if_infeasible=True,
            )
        )
    return tuple(out)


def get_scenario_by_id(scenario_id: str) -> ScenarioManifest:
    for group in (DEV_SCENARIOS, MANDATORY_ACCEPTANCE_SCENARIOS, HELDOUT_FINAL_SCENARIOS):
        for s in group:
            if s.scenario_id == scenario_id:
                return s
    raise KeyError(f"Unknown scenario_id: {scenario_id!r}")
