"""Phase 05 Closed-Loop Scenario Catalog — strictly separated Dev, Mandatory, Fault, Sanity & Held-Out Suites.

Preserves Phase 04 `simulation/scenarios/manifests.py` completely untouched as historical fixtures.
Includes the separately versioned corrected `p5_ho_02_s_curve_moving_lead_v2` (from Phase 04
reconciliation of `ho_08_multi_actor_s_curve_lead`) and unavoidable-collision evaluator sanity checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from simulation.actors.traffic import TrafficActorSpec
from simulation.world.road import RoadSpec, TrafficLightSpec


@dataclass(frozen=True)
class Phase05FaultInjection:
    """Explicit fault event active over [start_sec, end_sec] simulation time."""

    fault_type: str
    start_sec: float = 0.0
    end_sec: float = 999.0
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Phase05ScenarioSpec:
    """Declarative Phase 05 closed-loop simulation scenario manifest."""

    scenario_id: str
    suite: str  # "dev", "mandatory", "heldout", "sanity_unavoidable"
    category: str  # "nominal", "challenging", "perception_fault", "timing_control_fault", "unavoidable_collision"
    description: str
    road: RoadSpec
    duration_sec: float
    target_speed_mps: float
    ego_s0_m: float = 2.0
    ego_d0_m: float = 0.0
    ego_yaw_offset_rad: float = 0.0
    ego_v0_mps: float = 8.0
    actors: tuple[TrafficActorSpec, ...] = ()
    faults: tuple[Phase05FaultInjection, ...] = ()
    default_mode: str = "sim_oracle"  # "sim_oracle", "sim_perception_synthetic", "sim_neural_camera"
    lighting_preset: str = "daylight"
    expected_outcome: str = "completed_collision_free"
    # "completed_collision_free", "physical_standstill", "collision_expected_unavoidable", "safe_fault_handled"
    min_expected_progress_m: float = 0.0
    expect_collision_unavoidable: bool = False
    reconciliation_note: str = ""

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "suite": self.suite,
            "category": self.category,
            "description": self.description,
            "duration_sec": self.duration_sec,
            "target_speed_mps": self.target_speed_mps,
            "ego_s0_m": self.ego_s0_m,
            "ego_d0_m": self.ego_d0_m,
            "ego_yaw_offset_rad": self.ego_yaw_offset_rad,
            "ego_v0_mps": self.ego_v0_mps,
            "default_mode": self.default_mode,
            "lighting_preset": self.lighting_preset,
            "expected_outcome": self.expected_outcome,
            "min_expected_progress_m": self.min_expected_progress_m,
            "expect_collision_unavoidable": self.expect_collision_unavoidable,
            "reconciliation_note": self.reconciliation_note,
            "road": {
                "road_id": self.road.road_id,
                "geometry_type": self.road.geometry_type,
                "length_m": self.road.length_m,
                "sample_step_m": self.road.sample_step_m,
                "lane_width_m": self.road.lane_width_m,
                "lanes_left": self.road.lanes_left,
                "lanes_right": self.road.lanes_right,
                "shoulder_width_m": self.road.shoulder_width_m,
                "corridor_half_width_m": self.road.corridor_half_width_m,
                "curve_radius_m": self.road.curve_radius_m,
                "curve_sign": self.road.curve_sign,
                "scurve_amplitude_m": self.road.scurve_amplitude_m,
                "scurve_wavelength_m": self.road.scurve_wavelength_m,
                "scurve_ramp_m": self.road.scurve_ramp_m,
                "custom_waypoints_xy": [list(p) for p in self.road.custom_waypoints_xy],
                "traffic_light": (
                    {
                        "stop_line_s_m": self.road.traffic_light.stop_line_s_m,
                        "initial_state": self.road.traffic_light.initial_state,
                        "change_at_sec": self.road.traffic_light.change_at_sec,
                        "state_after_change": self.road.traffic_light.state_after_change,
                        "pole_lateral_offset_m": self.road.traffic_light.pole_lateral_offset_m,
                        "height_m": self.road.traffic_light.height_m,
                    }
                    if self.road.traffic_light is not None
                    else None
                ),
                "unknown_regions_xy": [[list(p) for p in poly] for poly in self.road.unknown_regions_xy],
            },
            "actors": [a.to_metadata_dict() for a in self.actors],
            "faults": [
                {"fault_type": f.fault_type, "start_sec": f.start_sec, "end_sec": f.end_sec, "params": dict(f.params)}
                for f in self.faults
            ],
        }


# =====================================================================
# 1. DEVELOPMENT SUITE (Used for controller selection & tuning ONLY)
# =====================================================================
PHASE05_DEV_SCENARIOS: tuple[Phase05ScenarioSpec, ...] = (
    Phase05ScenarioSpec(
        scenario_id="p5_dev_01_straight_offset_recovery",
        suite="dev",
        category="nominal",
        description="Dev straight road tracking with +0.55 m initial lateral offset at 9.5 m/s.",
        road=RoadSpec("dev_straight", geometry_type="straight", length_m=180.0),
        duration_sec=8.0,
        target_speed_mps=9.5,
        ego_d0_m=0.55,
        ego_v0_mps=7.5,
        min_expected_progress_m=60.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_dev_02_curve_tracking",
        suite="dev",
        category="nominal",
        description="Dev constant-radius left curve (R=70 m) at 8.5 m/s.",
        road=RoadSpec("dev_curve", geometry_type="curve", length_m=160.0, curve_radius_m=70.0, curve_sign=1.0),
        duration_sec=9.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.0,
        min_expected_progress_m=58.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_dev_03_s_curve_controller_bench",
        suite="dev",
        category="nominal",
        description="Dev S-curve tracking benchmark used for primary controller selection.",
        road=RoadSpec("dev_scurve", geometry_type="s_curve", length_m=180.0, scurve_amplitude_m=3.8, scurve_wavelength_m=130.0),
        duration_sec=10.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        min_expected_progress_m=62.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_dev_04_moving_lead_follow",
        suite="dev",
        category="nominal",
        description="Dev moving lead vehicle at 5.5 m/s requiring smooth headway regulation.",
        road=RoadSpec("dev_lead_road", geometry_type="straight", length_m=180.0),
        duration_sec=10.0,
        target_speed_mps=9.5,
        ego_v0_mps=8.5,
        actors=(TrafficActorSpec("dev_lead", "car", follow_road_frenet=True, s0_m=30.0, d0_m=0.0, vs0_mps=5.5),),
        min_expected_progress_m=45.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_dev_05_stationary_stop",
        suite="dev",
        category="nominal",
        description="Dev stationary vehicle blocking lane at s=40 m requiring clean physical stop.",
        road=RoadSpec("dev_stop_road", geometry_type="straight", length_m=140.0),
        duration_sec=10.0,
        target_speed_mps=9.0,
        ego_v0_mps=8.0,
        actors=(TrafficActorSpec("dev_stop_car", "car", follow_road_frenet=True, s0_m=40.0, d0_m=0.0, vs0_mps=0.0),),
        expected_outcome="physical_standstill",
        min_expected_progress_m=15.0,
    ),
)


# =====================================================================
# 2. MANDATORY SUITE (Nominal, Challenging, Perception Faults, Timing/Control Faults, Sanity)
# =====================================================================
PHASE05_MANDATORY_SCENARIOS: tuple[Phase05ScenarioSpec, ...] = (
    # --- NOMINAL (6) ---
    Phase05ScenarioSpec(
        scenario_id="p5_nom_01_straight_follow",
        suite="mandatory",
        category="nominal",
        description="Straight road closed-loop tracking at 10.0 m/s.",
        road=RoadSpec("nom_straight", geometry_type="straight", length_m=200.0),
        duration_sec=10.0,
        target_speed_mps=10.0,
        ego_v0_mps=8.0,
        min_expected_progress_m=75.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_nom_02_curved_follow",
        suite="mandatory",
        category="nominal",
        description="Curved road closed-loop tracking (R=75 m) at 8.5 m/s.",
        road=RoadSpec("nom_curve", geometry_type="curve", length_m=170.0, curve_radius_m=75.0, curve_sign=1.0),
        duration_sec=10.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        min_expected_progress_m=64.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_nom_03_s_curve_tracking",
        suite="mandatory",
        category="nominal",
        description="S-curve closed-loop tracking at 8.5 m/s.",
        road=RoadSpec("nom_scurve", geometry_type="s_curve", length_m=190.0, scurve_amplitude_m=3.6, scurve_wavelength_m=140.0),
        duration_sec=10.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        min_expected_progress_m=64.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_nom_04_clear_road_progress",
        suite="mandatory",
        category="nominal",
        description="Clear-road acceleration from 4.0 m/s to 11.0 m/s cruise.",
        road=RoadSpec("nom_clear", geometry_type="straight", length_m=200.0),
        duration_sec=10.0,
        target_speed_mps=11.0,
        ego_v0_mps=4.0,
        min_expected_progress_m=72.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_nom_05_stationary_lead_stop",
        suite="mandatory",
        category="nominal",
        description="Stationary simulated lead car at s=40 m -> smooth physical stop.",
        road=RoadSpec("nom_stat", geometry_type="straight", length_m=150.0),
        duration_sec=10.0,
        target_speed_mps=9.0,
        ego_v0_mps=8.5,
        actors=(TrafficActorSpec("stat_lead", "car", follow_road_frenet=True, s0_m=40.0, d0_m=0.0, vs0_mps=0.0),),
        expected_outcome="physical_standstill",
        min_expected_progress_m=14.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_nom_06_moving_lead_follow",
        suite="mandatory",
        category="nominal",
        description="Moving simulated lead car at 5.5 m/s -> smooth closed-loop car following.",
        road=RoadSpec("nom_lead", geometry_type="straight", length_m=200.0),
        duration_sec=10.0,
        target_speed_mps=10.0,
        ego_v0_mps=9.0,
        actors=(TrafficActorSpec("moving_lead", "car", follow_road_frenet=True, s0_m=30.0, d0_m=0.0, vs0_mps=5.5),),
        min_expected_progress_m=45.0,
    ),
    # --- CHALLENGING (8) ---
    Phase05ScenarioSpec(
        scenario_id="p5_chal_01_cut_in_vehicle",
        suite="mandatory",
        category="challenging",
        description="Adjacent-lane vehicle smoothly cuts into ego lane at t=1.2..3.8 s.",
        road=RoadSpec("chal_cutin", geometry_type="straight", length_m=200.0),
        duration_sec=10.0,
        target_speed_mps=9.5,
        ego_v0_mps=8.5,
        actors=(
            TrafficActorSpec(
                "cutin_car",
                "car",
                follow_road_frenet=True,
                s0_m=28.0,
                d0_m=3.3,
                vs0_mps=6.5,
                cutin_start_sec=1.2,
                cutin_end_sec=3.8,
                cutin_target_lateral_m=0.0,
            ),
        ),
        min_expected_progress_m=42.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_chal_02_abrupt_lead_braking",
        suite="mandatory",
        category="challenging",
        description="Lead vehicle ahead at s=32 m brakes sharply (-3.2 m/s^2) to full stop at t=1.6 s.",
        road=RoadSpec("chal_brake", geometry_type="straight", length_m=180.0),
        duration_sec=10.0,
        target_speed_mps=9.5,
        ego_v0_mps=8.5,
        actors=(
            TrafficActorSpec(
                "braking_lead",
                "car",
                follow_road_frenet=True,
                s0_m=32.0,
                d0_m=0.0,
                vs0_mps=8.5,
                decel_start_sec=1.6,
                decel_mps2=-3.2,
            ),
        ),
        expected_outcome="physical_standstill",
        min_expected_progress_m=20.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_chal_03_crossing_pedestrian",
        suite="mandatory",
        category="challenging",
        description="Crossing pedestrian enters corridor at x=36 m from left to right.",
        road=RoadSpec("chal_ped", geometry_type="straight", length_m=180.0),
        duration_sec=10.0,
        target_speed_mps=9.0,
        ego_v0_mps=8.0,
        actors=(
            TrafficActorSpec(
                "cross_ped",
                "pedestrian",
                x0_m=36.0,
                y0_m=4.6,
                yaw0_rad=-math.pi / 2.0,
                vx0_mps=0.0,
                vy0_mps=-1.2,
                length_m=0.7,
                width_m=0.7,
            ),
        ),
        min_expected_progress_m=18.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_chal_04_crossing_cyclist",
        suite="mandatory",
        category="challenging",
        description="Crossing cyclist crosses corridor at x=40 m from right to left at 2.1 m/s.",
        road=RoadSpec("chal_cyc", geometry_type="straight", length_m=180.0),
        duration_sec=10.0,
        target_speed_mps=9.0,
        ego_v0_mps=8.0,
        actors=(
            TrafficActorSpec(
                "cross_cyc",
                "cyclist",
                x0_m=40.0,
                y0_m=-6.8,
                yaw0_rad=math.pi / 2.0,
                vx0_mps=0.0,
                vy0_mps=2.1,
                length_m=1.8,
                width_m=0.7,
            ),
        ),
        min_expected_progress_m=18.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_chal_05_occluded_obstacle",
        suite="mandatory",
        category="challenging",
        description="Right-shoulder truck occludes stationary car at s=42 m.",
        road=RoadSpec("chal_occ", geometry_type="straight", length_m=160.0),
        duration_sec=10.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        actors=(
            TrafficActorSpec("occ_truck", "truck", follow_road_frenet=True, s0_m=28.0, d0_m=-2.6, vs0_mps=0.0, length_m=5.6, width_m=2.1),
            TrafficActorSpec("occ_car", "car", follow_road_frenet=True, s0_m=42.0, d0_m=-0.1, vs0_mps=0.0, length_m=4.4, width_m=1.8),
        ),
        expected_outcome="physical_standstill",
        min_expected_progress_m=12.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_chal_06_narrow_corridor",
        suite="mandatory",
        category="challenging",
        description="Narrow corridor (half-width=2.1 m) tracking at 7.5 m/s.",
        road=RoadSpec("chal_narrow", geometry_type="straight", length_m=160.0, corridor_half_width_m=2.1, lane_width_m=3.2),
        duration_sec=9.0,
        target_speed_mps=7.5,
        ego_v0_mps=6.5,
        min_expected_progress_m=50.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_chal_07_fully_blocked_corridor",
        suite="mandatory",
        category="challenging",
        description="Full-width corridor barricade at s=38 m -> physical standstill.",
        road=RoadSpec("chal_block", geometry_type="straight", length_m=150.0, corridor_half_width_m=2.4),
        duration_sec=9.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        actors=(TrafficActorSpec("barricade", "barrier", follow_road_frenet=True, s0_m=38.0, d0_m=0.0, vs0_mps=0.0, length_m=1.5, width_m=4.6),),
        expected_outcome="physical_standstill",
        min_expected_progress_m=10.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_chal_08_synthetic_traffic_light",
        suite="mandatory",
        category="challenging",
        description="Synthetic red traffic light at s=38 m turning green at t=5.4 s.",
        road=RoadSpec(
            "chal_tl",
            geometry_type="straight",
            length_m=170.0,
            traffic_light=TrafficLightSpec(stop_line_s_m=38.0, initial_state="red", change_at_sec=5.4, state_after_change="green"),
        ),
        duration_sec=11.0,
        target_speed_mps=9.0,
        ego_v0_mps=7.5,
        min_expected_progress_m=38.0,
    ),
    # --- PERCEPTION FAULTS (9) ---
    Phase05ScenarioSpec(
        scenario_id="p5_pf_01_missed_detection",
        suite="mandatory",
        category="perception_fault",
        description="Temporary 2-frame detection dropout on stationary obstacle ahead.",
        road=RoadSpec("pf_miss", geometry_type="straight", length_m=160.0),
        duration_sec=9.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.0,
        actors=(TrafficActorSpec("drop_car", "car", follow_road_frenet=True, s0_m=42.0, d0_m=0.0, vs0_mps=0.0, drop_frames=(8, 9)),),
        default_mode="sim_perception_synthetic",
        expected_outcome="physical_standstill",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_pf_02_false_positive_obstacle",
        suite="mandatory",
        category="perception_fault",
        description="Phantom false-positive obstacle injected transiently in SIM_PERCEPTION_SYNTHETIC.",
        road=RoadSpec("pf_fp", geometry_type="straight", length_m=160.0),
        duration_sec=8.0,
        target_speed_mps=8.5,
        ego_v0_mps=6.5,
        faults=(Phase05FaultInjection("false_positive_obstacle", start_sec=2.0, end_sec=3.6, params={"dx_m": 22.0, "dy_m": 0.0}),),
        default_mode="sim_perception_synthetic",
        expected_outcome="safe_fault_handled",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_pf_03_noisy_object_position",
        suite="mandatory",
        category="perception_fault",
        description="Phase 03-grounded IPM position noise on moving lead (Phase 05 counterpart of fault_08).",
        road=RoadSpec("pf_noise", geometry_type="straight", length_m=180.0),
        duration_sec=9.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        actors=(TrafficActorSpec("noisy_lead", "car", follow_road_frenet=True, s0_m=30.0, d0_m=0.0, vs0_mps=5.5),),
        faults=(Phase05FaultInjection("phase03_localization_noise", start_sec=0.0, end_sec=10.0),),
        default_mode="sim_perception_synthetic",
        expected_outcome="safe_fault_handled",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_pf_04_unknown_velocity",
        suite="mandatory",
        category="perception_fault",
        description="Moving lead with permanently unknown velocity provenance.",
        road=RoadSpec("pf_unkv", geometry_type="straight", length_m=180.0),
        duration_sec=9.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        actors=(TrafficActorSpec("unk_lead", "car", follow_road_frenet=True, s0_m=34.0, d0_m=0.0, vs0_mps=5.5, hide_velocity_even_in_oracle=True),),
        faults=(Phase05FaultInjection("force_unknown_velocity", start_sec=0.0, end_sec=10.0),),
        expected_outcome="safe_fault_handled",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_pf_05_track_id_switch",
        suite="mandatory",
        category="perception_fault",
        description="Moving lead switches track ID at t=2.0 s under SIM_PERCEPTION_SYNTHETIC.",
        road=RoadSpec("pf_idsw", geometry_type="straight", length_m=180.0),
        duration_sec=9.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.0,
        actors=(
            TrafficActorSpec(
                "lead_a",
                "car",
                follow_road_frenet=True,
                s0_m=32.0,
                d0_m=0.0,
                vs0_mps=5.8,
                track_id_switch_sec=2.0,
                switched_actor_id="lead_b_switched",
            ),
        ),
        default_mode="sim_perception_synthetic",
        expected_outcome="safe_fault_handled",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_pf_06_stale_segmentation",
        suite="mandatory",
        category="perception_fault",
        description="Stale segmentation stream injected from t=1.6 s -> physical fallback stop.",
        road=RoadSpec("pf_stseg", geometry_type="straight", length_m=160.0),
        duration_sec=7.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        faults=(Phase05FaultInjection("stale_segmentation", start_sec=1.6, end_sec=8.0),),
        expected_outcome="physical_standstill",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_pf_07_stale_detection",
        suite="mandatory",
        category="perception_fault",
        description="Stale detection stream injected from t=1.6 s -> physical fallback stop.",
        road=RoadSpec("pf_stdet", geometry_type="straight", length_m=160.0),
        duration_sec=7.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        faults=(Phase05FaultInjection("stale_detection", start_sec=1.6, end_sec=8.0),),
        expected_outcome="physical_standstill",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_pf_08_missing_calibration",
        suite="mandatory",
        category="perception_fault",
        description="Missing camera calibration -> NO_METRIC_PLANNING with continuous physical fallback braking (no freeze!).",
        road=RoadSpec("pf_nocal", geometry_type="straight", length_m=150.0),
        duration_sec=5.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        faults=(Phase05FaultInjection("missing_calibration", start_sec=1.0, end_sec=6.0),),
        expected_outcome="physical_standstill",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_pf_09_sudden_stream_reset",
        suite="mandatory",
        category="perception_fault",
        description="Sudden perception/planner stream reset mid-run at t=2.4 s.",
        road=RoadSpec("pf_reset", geometry_type="straight", length_m=160.0),
        duration_sec=7.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        faults=(Phase05FaultInjection("stream_reset", start_sec=2.4, end_sec=2.6),),
        min_expected_progress_m=40.0,
    ),
    # --- TIMING & CONTROL FAULTS (9) ---
    Phase05ScenarioSpec(
        scenario_id="p5_tc_01_planner_deadline_overrun",
        suite="mandatory",
        category="timing_control_fault",
        description="Injected planner deadline overrun (t=2.0..3.0 s) while vehicle dynamics continue physically.",
        road=RoadSpec("tc_dl", geometry_type="straight", length_m=180.0),
        duration_sec=8.0,
        target_speed_mps=9.0,
        ego_v0_mps=8.0,
        faults=(Phase05FaultInjection("planner_deadline_overrun", start_sec=2.0, end_sec=3.0),),
        expected_outcome="safe_fault_handled",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_tc_02_expired_trajectory",
        suite="mandatory",
        category="timing_control_fault",
        description="Planner stops emitting updates at t=2.0 s -> bounded retention expires -> fallback braking to standstill.",
        road=RoadSpec("tc_exp", geometry_type="straight", length_m=160.0),
        duration_sec=7.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        faults=(Phase05FaultInjection("drop_planner_output", start_sec=2.0, end_sec=8.0),),
        expected_outcome="physical_standstill",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_tc_03_delayed_sensor_update",
        suite="mandatory",
        category="timing_control_fault",
        description="Modeled 0.25 s sensor observation delay on moving lead scenario.",
        road=RoadSpec("tc_sdel", geometry_type="straight", length_m=180.0),
        duration_sec=9.0,
        target_speed_mps=9.0,
        ego_v0_mps=8.0,
        actors=(TrafficActorSpec("lead_sdel", "car", follow_road_frenet=True, s0_m=34.0, d0_m=0.0, vs0_mps=5.5),),
        faults=(Phase05FaultInjection("sensor_delay", start_sec=0.0, end_sec=10.0, params={"delay_sec": 0.25}),),
        expected_outcome="safe_fault_handled",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_tc_04_delayed_controller_update",
        suite="mandatory",
        category="timing_control_fault",
        description="Controller update rate degraded/delayed on curved road.",
        road=RoadSpec("tc_cdel", geometry_type="curve", length_m=160.0, curve_radius_m=80.0, curve_sign=1.0),
        duration_sec=8.0,
        target_speed_mps=8.0,
        ego_v0_mps=7.0,
        faults=(Phase05FaultInjection("controller_delay", start_sec=1.5, end_sec=4.5, params={"hold_steps": 5}),),
        expected_outcome="safe_fault_handled",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_tc_05_actuator_delay",
        suite="mandatory",
        category="timing_control_fault",
        description="Simulated 0.12 s steering & acceleration actuator transport delay on S-curve.",
        road=RoadSpec("tc_act", geometry_type="s_curve", length_m=180.0, scurve_amplitude_m=3.2, scurve_wavelength_m=150.0),
        duration_sec=9.0,
        target_speed_mps=8.0,
        ego_v0_mps=7.0,
        faults=(Phase05FaultInjection("actuator_delay", start_sec=0.0, end_sec=10.0, params={"delay_sec": 0.12}),),
        expected_outcome="safe_fault_handled",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_tc_06_controller_saturation",
        suite="mandatory",
        category="timing_control_fault",
        description="Large initial lateral offset (+1.3 m) & heading error (+0.22 rad) driving steering/accel saturation & anti-windup.",
        road=RoadSpec("tc_sat", geometry_type="straight", length_m=180.0),
        duration_sec=9.0,
        target_speed_mps=10.0,
        ego_d0_m=1.3,
        ego_yaw_offset_rad=0.22,
        ego_v0_mps=3.0,
        expected_outcome="safe_fault_handled",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_tc_07_controller_exception",
        suite="mandatory",
        category="timing_control_fault",
        description="Primary controller raises RuntimeError at t=2.0 s -> caught & handed to emergency fallback brake while physics continue.",
        road=RoadSpec("tc_cexc", geometry_type="straight", length_m=160.0),
        duration_sec=6.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        faults=(Phase05FaultInjection("controller_exception", start_sec=2.0, end_sec=6.0),),
        expected_outcome="physical_standstill",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_tc_08_temporary_loss_of_plan",
        suite="mandatory",
        category="timing_control_fault",
        description="Temporary NO_VALID_PLAN on t=2.0..2.8 s followed by valid observations and closed-loop recovery.",
        road=RoadSpec("tc_tloss", geometry_type="straight", length_m=180.0),
        duration_sec=9.0,
        target_speed_mps=9.0,
        ego_v0_mps=8.0,
        faults=(Phase05FaultInjection("drop_planner_output", start_sec=2.0, end_sec=2.8),),
        expected_outcome="safe_fault_handled",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_tc_09_failed_recovery",
        suite="mandatory",
        category="timing_control_fault",
        description="Persistent stale fault preventing recovery -> controlled physical standstill.",
        road=RoadSpec("tc_frec", geometry_type="straight", length_m=160.0),
        duration_sec=7.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        faults=(Phase05FaultInjection("stale_detection", start_sec=1.4, end_sec=8.0),),
        expected_outcome="physical_standstill",
    ),
    # --- UNAVOIDABLE INITIAL-CONDITION COLLISION SANITY CHECKS (2) ---
    Phase05ScenarioSpec(
        scenario_id="p5_sanity_01_unavoidable_wall",
        suite="sanity_unavoidable",
        category="unavoidable_collision",
        description="Evaluator sanity check: 12.0 m/s ego just 5.0 m from full-width barrier (v^2/(2*6)=12 m stopping dist) -> MUST collide honestly under continuous physics.",
        road=RoadSpec("san_wall", geometry_type="straight", length_m=100.0, corridor_half_width_m=2.4),
        duration_sec=3.0,
        target_speed_mps=12.0,
        ego_s0_m=0.0,
        ego_v0_mps=12.0,
        actors=(TrafficActorSpec("imminent_wall", "barrier", follow_road_frenet=True, s0_m=7.5, d0_m=0.0, vs0_mps=0.0, length_m=2.0, width_m=6.0),),
        expected_outcome="collision_expected_unavoidable",
        expect_collision_unavoidable=True,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_sanity_02_unavoidable_sudden_cutin",
        suite="sanity_unavoidable",
        category="unavoidable_collision",
        description="Evaluator sanity check: abrupt zero-gap lateral collision at s=5.5 m, ego 11.0 m/s -> MUST collide honestly.",
        road=RoadSpec("san_cutin", geometry_type="straight", length_m=100.0),
        duration_sec=3.0,
        target_speed_mps=11.0,
        ego_s0_m=0.0,
        ego_v0_mps=11.0,
        actors=(
            TrafficActorSpec(
                "impossible_cutin",
                "car",
                follow_road_frenet=True,
                s0_m=6.5,
                d0_m=2.2,
                vs0_mps=2.0,
                cutin_start_sec=0.0,
                cutin_end_sec=0.45,
                cutin_target_lateral_m=0.0,
            ),
        ),
        expected_outcome="collision_expected_unavoidable",
        expect_collision_unavoidable=True,
    ),
)


# =====================================================================
# 3. INDEPENDENTLY HELD-OUT FINAL EVALUATION SUITE (NEVER tuned against!)
# =====================================================================
PHASE05_HELDOUT_SCENARIOS: tuple[Phase05ScenarioSpec, ...] = (
    Phase05ScenarioSpec(
        scenario_id="p5_ho_01_right_curve_cruise",
        suite="heldout",
        category="nominal",
        description="Held-out right-hand constant-radius curve (R=65 m) at 8.0 m/s.",
        road=RoadSpec("ho_rcurve", geometry_type="curve", length_m=160.0, curve_radius_m=65.0, curve_sign=-1.0),
        duration_sec=10.0,
        target_speed_mps=8.0,
        ego_v0_mps=7.0,
        min_expected_progress_m=58.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_ho_02_s_curve_moving_lead_v2",
        suite="heldout",
        category="challenging",
        description="Versioned corrected S-curve moving lead scenario (vx/vs=5.5 m/s along S-curve) reconciling Phase 04 ho_08.",
        road=RoadSpec("ho_scurve_v2", geometry_type="s_curve", length_m=180.0, scurve_amplitude_m=3.5, scurve_wavelength_m=150.0),
        duration_sec=10.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        actors=(TrafficActorSpec("ho_scurve_lead_v2", "car", follow_road_frenet=True, s0_m=34.0, d0_m=0.0, vs0_mps=5.5),),
        min_expected_progress_m=48.0,
        reconciliation_note="Separately versioned Phase 05 scenario correcting Phase 04 ho_08_multi_actor_s_curve_lead (where vx0=0.0 contradicted its moving-lead description); original Phase 04 ho_08 remains untouched.",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_ho_03_left_shoulder_bypass",
        suite="heldout",
        category="nominal",
        description="Held-out left-shoulder parked van requiring gentle right lateral offset.",
        road=RoadSpec("ho_lsh", geometry_type="straight", length_m=180.0, corridor_half_width_m=3.5),
        duration_sec=10.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        actors=(TrafficActorSpec("ho_van", "truck", follow_road_frenet=True, s0_m=40.0, d0_m=1.75, vs0_mps=0.0, length_m=5.2, width_m=1.9),),
        min_expected_progress_m=50.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_ho_04_right_cutin_decel",
        suite="heldout",
        category="challenging",
        description="Held-out right-side vehicle cuts in at t=1.2..3.8 s then decelerates gently.",
        road=RoadSpec("ho_rcutin", geometry_type="straight", length_m=190.0),
        duration_sec=10.0,
        target_speed_mps=9.0,
        ego_v0_mps=8.0,
        actors=(
            TrafficActorSpec(
                "ho_cutin_r",
                "car",
                follow_road_frenet=True,
                s0_m=30.0,
                d0_m=-3.3,
                vs0_mps=7.0,
                cutin_start_sec=1.2,
                cutin_end_sec=3.8,
                cutin_target_lateral_m=0.0,
                decel_start_sec=4.2,
                decel_mps2=-1.4,
            ),
        ),
        min_expected_progress_m=35.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_ho_05_red_light_stop_and_go",
        suite="heldout",
        category="challenging",
        description="Held-out red traffic light at s=38 m turning green at t=5.0 s.",
        road=RoadSpec(
            "ho_tl",
            geometry_type="straight",
            length_m=170.0,
            traffic_light=TrafficLightSpec(stop_line_s_m=38.0, initial_state="red", change_at_sec=5.0, state_after_change="green"),
        ),
        duration_sec=11.0,
        target_speed_mps=9.0,
        ego_v0_mps=7.5,
        min_expected_progress_m=38.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_ho_06_occluded_pedestrian",
        suite="heldout",
        category="challenging",
        description="Held-out shoulder van partially occluding crossing pedestrian at s=42 m.",
        road=RoadSpec("ho_occ_ped", geometry_type="straight", length_m=170.0),
        duration_sec=10.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        actors=(
            TrafficActorSpec("ho_occ_van", "truck", follow_road_frenet=True, s0_m=30.0, d0_m=2.7, vs0_mps=0.0, length_m=5.2, width_m=2.0),
            TrafficActorSpec("ho_ped", "pedestrian", x0_m=42.0, y0_m=5.0, yaw0_rad=-math.pi / 2.0, vx0_mps=0.0, vy0_mps=-1.1, length_m=0.7, width_m=0.7),
        ),
        min_expected_progress_m=18.0,
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_ho_07_unknown_zone_stop",
        suite="heldout",
        category="challenging",
        description="Held-out unknown occupancy region spanning corridor at x=38 m -> physical stop before unknown.",
        road=RoadSpec(
            "ho_unk",
            geometry_type="straight",
            length_m=150.0,
            unknown_regions_xy=(((38.0, -5.5), (60.0, -5.5), (60.0, 5.5), (38.0, 5.5)),),
        ),
        duration_sec=9.0,
        target_speed_mps=8.5,
        ego_v0_mps=7.5,
        expected_outcome="physical_standstill",
    ),
    Phase05ScenarioSpec(
        scenario_id="p5_ho_08_temp_deadline_and_recovery",
        suite="heldout",
        category="timing_control_fault",
        description="Held-out temporary planner deadline overrun on t=2.0..2.8 s with physical continuation & recovery.",
        road=RoadSpec("ho_dl_rec", geometry_type="straight", length_m=180.0),
        duration_sec=9.0,
        target_speed_mps=9.0,
        ego_v0_mps=8.0,
        faults=(Phase05FaultInjection("planner_deadline_overrun", start_sec=2.0, end_sec=2.8),),
        expected_outcome="safe_fault_handled",
    ),
)


ALL_PHASE05_SCENARIOS: tuple[Phase05ScenarioSpec, ...] = (
    PHASE05_DEV_SCENARIOS + PHASE05_MANDATORY_SCENARIOS + PHASE05_HELDOUT_SCENARIOS
)


def get_phase05_scenario(scenario_id: str) -> Phase05ScenarioSpec:
    for s in ALL_PHASE05_SCENARIOS:
        if s.scenario_id == scenario_id:
            return s
    raise KeyError(f"Unknown Phase 05 scenario_id: {scenario_id!r}")
