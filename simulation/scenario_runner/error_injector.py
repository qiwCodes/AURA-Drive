"""Phase 03-grounded perception error injector & 5-mode observation builder (Workstream J).

Guarantees strict GT isolation: hidden simulator ground truth is NEVER attached to SIM_PERCEPTION contexts.
Error scales are directly grounded in Phase 03 reconciliation measurements (KITTI 1.3–1.8 m MAE,
+1.2 m longitudinal bias, ~26 m reliable metric object range cutoff, uncalibrated envelopes).
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

import numpy as np

from src.contracts.perception import ComponentFreshness, DegradedModeStatus, ValidityStatus
from src.contracts.planning import (
    OccupancyEvidence,
    OperatingMode,
    PlanningSceneContext,
    RouteIntent,
    SimEgoState,
    SimObstacleObservation,
    VehicleDimensions,
    VelocityProvenance,
)
from src.contracts.spatial import SpatialMode
from src.planning.occupancy import OccupancyBuilder, OccupancyConfig
from simulation.scenarios.manifests import ScenarioFaultEvent, ScenarioManifest


class PerceptionMode(str, Enum):
    MODE_A_SIM_ORACLE = "mode_a_sim_oracle"
    MODE_B_SIM_PERCEPTION_CLEAN = "mode_b_sim_perception_clean"
    MODE_C_SIM_PERCEPTION_NOISY = "mode_c_sim_perception_noisy"
    MODE_D_SIM_PERCEPTION_STALE_INCOMPLETE = "mode_d_sim_perception_stale_incomplete"
    MODE_E_SIM_PERCEPTION_DEGRADED = "mode_e_sim_perception_degraded"


class PerceptionErrorInjector:
    """Builds PlanningSceneContext v4.0.0 from simulator state according to comparison mode & active fault events."""

    def __init__(self, seed: int = 42, occupancy_config: OccupancyConfig | None = None) -> None:
        self.seed = seed
        self.occ_builder = OccupancyBuilder(occupancy_config or OccupancyConfig())

    def _corridor_polygon(self, manifest: ScenarioManifest, extra_w: float = 0.6) -> list[list[float]]:
        """Build a clean polygonal ribbon covering the reference corridor."""
        pts = np.asarray(manifest.reference_path_xy, dtype=np.float64)
        hw = manifest.corridor_half_width_m + extra_w
        diffs = np.gradient(pts, axis=0)
        yaws = np.arctan2(diffs[:, 1], diffs[:, 0])
        nx = -np.sin(yaws)
        ny = np.cos(yaws)
        left = np.column_stack([pts[:, 0] + hw * nx, pts[:, 1] + hw * ny])
        right = np.column_stack([pts[:, 0] - hw * nx, pts[:, 1] - hw * ny])[::-1]
        return np.vstack([left, right]).tolist()

    @staticmethod
    def _active_faults(manifest: ScenarioManifest, frame_idx: int) -> dict[str, ScenarioFaultEvent]:
        return {
            f.fault_type: f
            for f in manifest.fault_events
            if f.start_frame <= frame_idx <= f.end_frame
        }

    def build_context(
        self,
        *,
        manifest: ScenarioManifest,
        mode: PerceptionMode,
        run_id: str,
        frame_idx: int,
        t_sec: float,
        ego_true: SimEgoState,
        vehicle: VehicleDimensions,
        rng: np.random.Generator,
    ) -> tuple[PlanningSceneContext, bool]:
        """Return (PlanningSceneContext, should_inject_planner_exception)."""
        faults = self._active_faults(manifest, frame_idx)
        inject_exc = "inject_planner_exception" in faults

        # Determine operating mode
        is_oracle = mode == PerceptionMode.MODE_A_SIM_ORACLE
        op_mode = OperatingMode.SIM_ORACLE if is_oracle else OperatingMode.SIM_PERCEPTION

        # Spatial mode & calibration status (may be overridden by fault events)
        spatial_mode = SpatialMode.METRIC_ESTIMATED
        calib_status = "verified"
        if "missing_calibration" in faults:
            spatial_mode = SpatialMode.IMAGE_PLANE_ONLY
            calib_status = "missing"
        elif "non_metric_mode" in faults:
            spatial_mode = SpatialMode.NON_METRIC
            calib_status = "estimated"

        # Degraded status & lane topology
        degraded_status = DegradedModeStatus.NOMINAL
        lane_status = "single_lane_confident"
        if mode == PerceptionMode.MODE_E_SIM_PERCEPTION_DEGRADED or "degraded_perception" in faults:
            degraded_status = DegradedModeStatus.DEGRADED
            lane_status = "ambiguous"
        if "ambiguous_lane_topology" in faults:
            lane_status = "ambiguous"
        if mode == PerceptionMode.MODE_C_SIM_PERCEPTION_NOISY and frame_idx % 9 == 4:
            # Grounded in Phase 03 lane flicker observation
            lane_status = "ambiguous"

        # Synthetic traffic control state
        tc_state = manifest.synthetic_traffic_control
        if (
            tc_state is not None
            and manifest.traffic_control_change_sec is not None
            and t_sec >= manifest.traffic_control_change_sec
            and manifest.traffic_control_after is not None
        ):
            tc_state = manifest.traffic_control_after

        # Component freshness
        freshness: dict[str, ComponentFreshness] = {}
        for comp in ("detection", "tracking", "segmentation"):
            is_stale = False
            age = 0.0
            lag = 0
            vstat = ValidityStatus.VALID
            if mode == PerceptionMode.MODE_D_SIM_PERCEPTION_STALE_INCOMPLETE and (frame_idx % 7 in {3, 4}):
                is_stale = True
                age = 0.72
                lag = 7
                vstat = ValidityStatus.STALE
            if comp == "detection" and "stale_detection" in faults:
                is_stale = True
                age = 1.2
                lag = 10
                vstat = ValidityStatus.STALE
            if comp == "segmentation" and "stale_segmentation" in faults:
                is_stale = True
                age = 1.1
                lag = 9
                vstat = ValidityStatus.STALE
            freshness[comp] = ComponentFreshness(
                component=comp,
                source_frame_id=max(0, frame_idx - lag),
                source_timestamp=max(0.0, t_sec - age),
                frame_lag=lag,
                age_sec=age,
                is_stale=is_stale,
                validity_status=vstat,
            )

        # Reliable object range (grounded in Phase 03 Finding C!)
        if is_oracle:
            reliable_range_m = 52.0
        elif mode == PerceptionMode.MODE_E_SIM_PERCEPTION_DEGRADED:
            reliable_range_m = 22.0
        elif mode in {PerceptionMode.MODE_C_SIM_PERCEPTION_NOISY, PerceptionMode.MODE_D_SIM_PERCEPTION_STALE_INCOMPLETE}:
            reliable_range_m = 26.0
        else:
            reliable_range_m = 32.0

        # Build obstacle observations (NEVER leaking GT velocity into SIM_PERCEPTION!)
        obstacles: list[SimObstacleObservation] = []
        unresolved: list[dict[str, Any]] = []
        use_noise = (mode in {PerceptionMode.MODE_C_SIM_PERCEPTION_NOISY, PerceptionMode.MODE_D_SIM_PERCEPTION_STALE_INCOMPLETE}) or (
            "phase03_localization_noise" in faults
        )
        perturb_geom = use_noise or (mode == PerceptionMode.MODE_E_SIM_PERCEPTION_DEGRADED)
        det_is_stale = bool(freshness["detection"].is_stale)
        det_age_sec = float(freshness["detection"].age_sec or 0.0)
        obs_t_sec = max(0.0, t_sec - det_age_sec) if det_is_stale else t_sec
        c_e, s_e = math.cos(ego_true.yaw_rad), math.sin(ego_true.yaw_rad)

        for actor in manifest.actors:
            if frame_idx in actor.drop_frames:
                continue
            # Sample historical actor state when detection stream is stale (never fabricate stale tags from current GT!)
            ax, ay, ayaw, avx, avy = actor.state_at(obs_t_sec)
            # Distance in ego forward frame
            dx_e = (ax - ego_true.x_m) * c_e + (ay - ego_true.y_m) * s_e
            dy_e = -(ax - ego_true.x_m) * s_e + (ay - ego_true.y_m) * c_e
            rng_dist = math.hypot(dx_e, dy_e)

            # Actor ID (support track ID switch fault)
            oid = actor.actor_id
            if actor.track_id_switch_sec is not None and actor.switched_actor_id and obs_t_sec >= actor.track_id_switch_sec:
                oid = actor.switched_actor_id

            if not is_oracle:
                # Objects beyond reliable perception range become image-plane-only unresolved evidence (Phase 03 Finding B!)
                if dx_e > reliable_range_m + 3.0 and dx_e < 65.0:
                    unresolved.append(
                        {
                            "object_id": oid,
                            "canonical_class": actor.canonical_class,
                            "position_validity": "image_plane_only",
                            "uncertainty_reasons": ["beyond_reliable_metric_range"],
                        }
                    )
                    continue
                if dx_e < -10.0 or dx_e >= 65.0:
                    continue
                # Intermittent distant dropout in Mode D
                if mode == PerceptionMode.MODE_D_SIM_PERCEPTION_STALE_INCOMPLETE and dx_e > 22.0 and rng.random() < 0.15:
                    continue

            if is_oracle:
                obs_x, obs_y, obs_yaw = ax, ay, ayaw
                obs_len, obs_wid = actor.length_m, actor.width_m
                sig_x, sig_y = 0.05, 0.05
                bnd_x, bnd_y = 0.10, 0.10
                obs_geom_src = "simulator_oracle_geometry"
                if actor.hide_velocity_even_in_oracle or "force_unknown_velocity" in faults:
                    vx_out, vy_out, vprov = None, None, VelocityProvenance.UNKNOWN
                else:
                    vx_out, vy_out, vprov = avx, avy, VelocityProvenance.SIMULATOR_GROUND_TRUTH
            else:
                # Phase 03-grounded IPM uncertainty scaling: sigma_x grows ~ O(x^2)
                x_fwd = max(2.0, dx_e)
                sig_x = min(4.0, 0.25 + 0.0020 * (x_fwd**2))
                sig_y = min(1.5, 0.12 + 0.008 * x_fwd)
                # Nominal ±1.96 sigma analytical bounds (explicitly NOT calibrated probability intervals)
                bnd_x = min(3.2, 1.96 * sig_x)
                bnd_y = min(1.2, 1.96 * sig_y)

                if use_noise:
                    # Grounded in KITTI longitudinal bias & noise (clipped to realistic range so uncertainty envelope tracks it)
                    lon_bias = 0.45 if x_fwd > 12.0 else 0.15
                    err_x_local = float(np.clip(rng.normal(lon_bias, 0.45 * sig_x), -1.6 * sig_x, 1.6 * sig_x))
                    err_y_local = float(np.clip(rng.normal(0.0, 0.45 * sig_y), -1.5 * sig_y, 1.5 * sig_y))
                    obs_x = ax + err_x_local * c_e - err_y_local * s_e
                    obs_y = ay + err_x_local * s_e + err_y_local * c_e
                elif mode == PerceptionMode.MODE_E_SIM_PERCEPTION_DEGRADED:
                    # Degraded perception includes small localization bias/jitter (not exact GT geometry)
                    err_x_local = float(np.clip(rng.normal(0.10, 0.18), -0.45, 0.45))
                    err_y_local = float(np.clip(rng.normal(0.0, 0.10), -0.25, 0.25))
                    obs_x = ax + err_x_local * c_e - err_y_local * s_e
                    obs_y = ay + err_x_local * s_e + err_y_local * c_e
                else:
                    obs_x, obs_y = ax, ay

                if perturb_geom:
                    obs_len = max(0.5, actor.length_m + float(np.clip(rng.normal(0.0, 0.08), -0.20, 0.20)))
                    obs_wid = max(0.4, actor.width_m + float(np.clip(rng.normal(0.0, 0.04), -0.10, 0.10)))
                    obs_yaw = ayaw + float(np.clip(rng.normal(0.0, 0.03), -0.08, 0.08))
                    obs_geom_src = "perturbed_sim_perception_estimate"
                else:
                    obs_len, obs_wid, obs_yaw = actor.length_m, actor.width_m, ayaw
                    obs_geom_src = "mode_b_perfect_geometry_control"

                # STRICT GT ISOLATION: SIM_PERCEPTION NEVER receives simulator GT velocity!
                vx_out, vy_out, vprov = None, None, VelocityProvenance.UNKNOWN

            obstacles.append(
                SimObstacleObservation(
                    object_id=oid,
                    canonical_class=actor.canonical_class,
                    x_m=round(obs_x, 4) if spatial_mode == SpatialMode.METRIC_ESTIMATED else None,
                    y_m=round(obs_y, 4) if spatial_mode == SpatialMode.METRIC_ESTIMATED else None,
                    length_m=round(obs_len, 4),
                    width_m=round(obs_wid, 4),
                    yaw_rad=round(obs_yaw, 4),
                    vx_mps=vx_out,
                    vy_mps=vy_out,
                    velocity_provenance=vprov,
                    observation_status="observed",
                    sigma_x_m=round(sig_x, 4),
                    sigma_y_m=round(sig_y, 4),
                    bound_x_m=round(bnd_x, 4),
                    bound_y_m=round(bnd_y, 4),
                    age_sec=det_age_sec,
                    is_stale=det_is_stale,
                    is_metric=(spatial_mode == SpatialMode.METRIC_ESTIMATED),
                    is_unresolved_image_plane=False,
                    is_calibrated_probability_interval=False,
                    uncertainty_reasons=("phase03_nominal_ipm_noise",) if use_noise else (),
                    provenance={
                        "geometry_source": obs_geom_src,
                        "observation_timestamp_sec": round(obs_t_sec, 4),
                    },
                )
            )

        if "false_ego_unresolved" in faults:
            unresolved.append(
                {
                    "object_id": "suppressed_false_ego_hood",
                    "canonical_class": "car",
                    "position_validity": "image_plane_only",
                    "uncertainty_reasons": ["false_positive_ego_hood_neutralized_not_free_space"],
                }
            )

        # Build explicit occupancy grid in ego frame
        corridor_poly = self._corridor_polygon(manifest)
        unk_polys = [[list(p) for p in poly] for poly in manifest.unknown_regions_xy]
        _, occ_evidence = self.occ_builder.build(
            known_free_polygons_xy=[corridor_poly] if is_oracle else [],
            observed_semantic_road_polygons_xy=[] if is_oracle else [corridor_poly],
            unknown_regions_xy=unk_polys,
            obstacles=obstacles,
            reliable_range_x_m=reliable_range_m,
            unresolved_image_plane_count=len(unresolved),
            ego_pose=(ego_true.x_m, ego_true.y_m, ego_true.yaw_rad),
        )

        # Ego & Route (may be omitted for contract fault testing)
        ego_out: SimEgoState | None = None if "missing_ego_state" in faults else ego_true
        route_out: RouteIntent | None = (
            None
            if "missing_route_intent" in faults
            else RouteIntent(
                route_id=f"{manifest.scenario_id}_route",
                reference_path_xy=manifest.reference_path_xy,
                target_speed_mps=manifest.target_speed_mps,
                corridor_half_width_m=manifest.corridor_half_width_m,
                supported_maneuver="lane_follow",
                stop_line_s_m=manifest.stop_line_s_m,
                synthetic_traffic_control=tc_state,
            )
        )

        # Stream/scenario ID switch fault
        scen_id_out = f"{manifest.scenario_id}_reset_stream" if ("stream_reset" in faults or frame_idx > 12 and any(f.fault_type == "stream_reset" for f in manifest.fault_events)) else manifest.scenario_id

        ctx = PlanningSceneContext(
            simulation_run_id=run_id,
            scenario_id=scen_id_out,
            frame_id=frame_idx,
            simulation_timestamp_sec=round(t_sec, 4),
            operating_mode=op_mode,
            spatial_mode=spatial_mode,
            calibration_status=calib_status,
            provenance={
                "simulation_only": True,
                "is_real_world_footage": False,
                "contains_ground_truth": is_oracle,
                "perception_comparison_mode": mode.value,
                "mode_b_perfect_geometry_control": mode == PerceptionMode.MODE_B_SIM_PERCEPTION_CLEAN,
                "free_space_source": (
                    "verified_sim_oracle_corridor" if is_oracle else "observed_semantic_road_not_verified_free"
                ),
            },
            ego_state=ego_out,
            vehicle_dimensions=vehicle,
            route_intent=route_out,
            obstacles=obstacles,
            unresolved_image_plane_objects=unresolved,
            occupancy_evidence=occ_evidence,
            component_freshness=freshness,
            degraded_mode_status=degraded_status,
            lane_topology_status=lane_status,
            uncertainty_assumptions={
                "is_calibrated_probability_interval": False,
                "noise_model": "phase03_kitti_grounded" if use_noise else ("oracle" if is_oracle else "clean_sim_perception"),
                "reliable_range_x_m": reliable_range_m,
            },
            motion_evidence={
                "velocity_source": "simulator_ground_truth" if is_oracle else "track_estimator_only_no_gt",
            },
        )
        return ctx, inject_exc
