"""Unit tests for Phase 04 planning contracts (v4.0.0), containment, eligibility, and occupancy."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from src.contracts import (
    BEVSceneFrame,
    ComponentFreshness,
    DegradedModeStatus,
    SpatialMode,
    ValidityStatus,
)
from src.contracts.planning import (
    PLANNING_SCHEMA_VERSION,
    BehaviorState,
    CandidateSummary,
    CandidateCostBreakdown,
    CollisionCheckResult,
    OccupancyEvidence,
    OperatingMode,
    PlanningResult,
    PlanningSceneContext,
    RouteIntent,
    SimEgoState,
    SimObstacleObservation,
    SimulatedBEVSceneInput,
    SpatialEvidenceState,
    TrajectoryCandidate,
    TrajectoryPoint,
    VehicleDimensions,
    VelocityProvenance,
)
from src.planning.occupancy import OccupancyBuilder, OccupancyConfig
from src.planning.scene_adapter import Phase03SceneAdapter, SyntheticBEVSimulatorSession
from src.safety import EligibilityConfig, PlanningEligibilityGate, SimulationContainmentGuard


def _fresh_records() -> dict[str, ComponentFreshness]:
    return {name: ComponentFreshness(name, 1, 1.0, 0, 0.0, False, ValidityStatus.VALID)
            for name in ("detection", "tracking", "segmentation")}


def _valid_ego() -> SimEgoState:
    return SimEgoState(0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 1.0)


def _valid_route(maneuver: str = "lane_follow") -> RouteIntent:
    return RouteIntent("r1", ((0.0, 0.0), (20.0, 0.0), (50.0, 0.0)), 12.0, 2.0, supported_maneuver=maneuver)


def _valid_occ(mode: OperatingMode = OperatingMode.SIM_ORACLE) -> OccupancyEvidence:
    corridor = [[[0.0, -2.5], [40.0, -2.5], [40.0, 2.5], [0.0, 2.5]]]
    _, ev = OccupancyBuilder().build(
        known_free_polygons_xy=corridor if mode == OperatingMode.SIM_ORACLE else [],
        observed_semantic_road_polygons_xy=corridor if mode == OperatingMode.SIM_PERCEPTION else [],
        reliable_range_x_m=30.0,
    )
    return ev


def _valid_context(
    *,
    mode: OperatingMode = OperatingMode.SIM_ORACLE,
    spatial_mode: SpatialMode = SpatialMode.METRIC_ESTIMATED,
    calib: str = "verified",
    provenance: dict | None = None,
    ego_state: SimEgoState | None = ...,
    route_intent: RouteIntent | None = ...,
    occupancy_evidence: OccupancyEvidence | None = ...,
    freshness: dict | None = None,
    obstacles: list[SimObstacleObservation] | None = None,
    unresolved: list[dict] | None = None,
    degraded: DegradedModeStatus = DegradedModeStatus.NOMINAL,
) -> PlanningSceneContext:
    return PlanningSceneContext(
        simulation_run_id="run_01",
        scenario_id="sc_01",
        frame_id=1,
        simulation_timestamp_sec=1.0,
        operating_mode=mode,
        spatial_mode=spatial_mode,
        calibration_status=calib,
        provenance=provenance if provenance is not None else {"simulation_only": True, "is_real_world_footage": False, "contains_ground_truth": mode == OperatingMode.SIM_ORACLE},
        ego_state=_valid_ego() if ego_state is ... else ego_state,
        route_intent=_valid_route() if route_intent is ... else route_intent,
        occupancy_evidence=_valid_occ(mode) if occupancy_evidence is ... else occupancy_evidence,
        component_freshness=freshness or {},
        obstacles=obstacles or [],
        unresolved_image_plane_objects=unresolved or [],
        degraded_mode_status=degraded,
    )


def test_contract_validation_rejects_malformed_and_non_finite() -> None:
    with pytest.raises(ValueError):
        SimEgoState(float("nan"), 0.0, 0.0, 5.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        VehicleDimensions(length_m=-1.0)
    with pytest.raises(ValueError):
        RouteIntent("r", ((0.0, 0.0),), 10.0, 2.0)  # < 2 waypoints
    with pytest.raises(ValueError):
        SimObstacleObservation("o1", "car", 10.0, 0.0, 4.5, 1.8, 0.0, vx_mps=5.0, vy_mps=0.0, velocity_provenance=VelocityProvenance.UNKNOWN)
    with pytest.raises(ValueError):
        SimObstacleObservation("o1", "car", 10.0, 0.0, 4.5, 1.8, 0.0, vx_mps=None, vy_mps=None, velocity_provenance=VelocityProvenance.SIMULATOR_GROUND_TRUTH)
    with pytest.raises(ValueError):
        SimObstacleObservation("o1", "car", 10.0, 0.0, 4.5, 1.8, 0.0, is_unresolved_image_plane=True)
    with pytest.raises(ValueError):
        OccupancyEvidence(0.0, 10.0, -5.0, 5.0, 0.5, semantic_road_is_not_verified_free_space=False)


def test_real_replay_containment_and_gt_leakage_hard_guards() -> None:
    # Real footage masquerading as SIM_PERCEPTION is rejected at contract init
    with pytest.raises(ValueError):
        _valid_context(mode=OperatingMode.SIM_PERCEPTION, provenance={"is_real_world_footage": True, "simulation_only": False})

    # SIM_PERCEPTION with contains_ground_truth=True rejected at contract init
    with pytest.raises(ValueError):
        _valid_context(mode=OperatingMode.SIM_PERCEPTION, provenance={"is_real_world_footage": False, "contains_ground_truth": True})

    # OFFLINE_REAL_REPLAY PlanningResult can NEVER carry selected_candidate
    pt = TrajectoryPoint(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0)
    cand = TrajectoryCandidate(
        "c0", "lattice", 0.0, 5.0, (pt,), (5.0,), True, True, (),
        CollisionCheckResult(True, 5.0, None, (), 1), {}, None, (), True, False,
    )
    with pytest.raises(ValueError):
        PlanningResult(
            simulation_run_id="r", scenario_id="s", source_frame_id=0, source_timestamp_sec=0.0,
            operating_mode=OperatingMode.OFFLINE_REAL_REPLAY,
            planner_state=BehaviorState.NO_METRIC_PLANNING,
            selected_candidate=cand,
        )

    # Containment guard blocks OFFLINE_REAL_REPLAY and detects GT velocity leak in SIM_PERCEPTION
    ctx_real = _valid_context(mode=OperatingMode.OFFLINE_REAL_REPLAY, provenance={"is_real_world_footage": True, "simulation_only": False})
    v_real = SimulationContainmentGuard.check(ctx_real)
    assert not v_real.allowed_to_plan and v_real.is_real_replay_blocked

    leaked_obs = SimObstacleObservation("o1", "car", 15.0, 0.0, 4.5, 1.8, 0.0, vx_mps=8.0, vy_mps=0.0, velocity_provenance=VelocityProvenance.SIMULATOR_GROUND_TRUTH)
    ctx_leak = _valid_context(mode=OperatingMode.SIM_PERCEPTION, obstacles=[leaked_obs])
    v_leak = SimulationContainmentGuard.check(ctx_leak)
    assert not v_leak.allowed_to_plan and v_leak.is_gt_leakage_detected


def test_eligibility_gate_metric_calibration_freshness_and_maneuver() -> None:
    gate = PlanningEligibilityGate(EligibilityConfig())

    # Valid oracle scene passes cleanly
    d_ok = gate.evaluate(_valid_context())
    assert d_ok.eligible_for_metric_planning and not d_ok.degraded_cautious_only

    # NON_METRIC -> NO_METRIC_PLANNING
    d_nm = gate.evaluate(_valid_context(spatial_mode=SpatialMode.NON_METRIC, calib="estimated"))
    assert not d_nm.eligible_for_metric_planning and d_nm.recommended_gate_state == BehaviorState.NO_METRIC_PLANNING

    # Missing ego state -> NO_VALID_PLAN
    d_no_ego = gate.evaluate(_valid_context(ego_state=None))
    assert not d_no_ego.eligible_for_metric_planning and "ego_state" in d_no_ego.missing_required_info

    # Unsupported maneuver (lane_change) rejected explicitly
    d_lc = gate.evaluate(_valid_context(route_intent=_valid_route("lane_change")))
    assert not d_lc.eligible_for_metric_planning and any("unsupported_maneuver" in r for r in d_lc.failure_reasons)

    # Stale detections exceeding max age rejected
    stale_fresh = _fresh_records()
    stale_fresh["detection"] = ComponentFreshness("detection", 0, 0.0, 8, 0.8, True, ValidityStatus.STALE)
    d_stale = gate.evaluate(_valid_context(mode=OperatingMode.SIM_PERCEPTION, freshness=stale_fresh))
    assert not d_stale.eligible_for_metric_planning and any("stale_component_exceeded" in r for r in d_stale.failure_reasons)

    # Unresolved road image-plane object triggers cautious degraded speed cap
    d_unres = gate.evaluate(
        _valid_context(mode=OperatingMode.SIM_PERCEPTION, freshness=_fresh_records(),
                       unresolved=[{"object_id": "u1", "canonical_class": "car"}])
    )
    assert d_unres.eligible_for_metric_planning and d_unres.degraded_cautious_only
    assert d_unres.effective_speed_cap_mps == pytest.approx(5.5)


def test_occupancy_explicit_states_semantic_road_not_free_and_occlusion() -> None:
    builder = OccupancyBuilder(OccupancyConfig(resolution_m=0.5, enable_occlusion_shadows=True))
    obs = SimObstacleObservation(
        "car_1", "car", 14.0, 0.0, 4.4, 1.8, 0.0,
        sigma_x_m=0.8, sigma_y_m=0.25, bound_x_m=1.5, bound_y_m=0.5,
    )
    grid, ev = builder.build(
        known_free_polygons_xy=[[[0.0, -2.5], [12.0, -2.5], [12.0, 2.5], [0.0, 2.5]]],
        observed_semantic_road_polygons_xy=[[[12.0, -2.5], [24.0, -2.5], [24.0, 2.5], [12.0, 2.5]]],
        obstacles=[obs],
        reliable_range_x_m=26.0,
        unresolved_image_plane_count=2,
    )
    assert grid.query_state_at(6.0, 0.0) == SpatialEvidenceState.KNOWN_FREE_SIMULATION
    # Semantic road region MUST remain OBSERVED_SEMANTIC_ROAD, NOT KNOWN_FREE_SIMULATION!
    assert grid.query_state_at(19.0, 2.0) == SpatialEvidenceState.OBSERVED_SEMANTIC_ROAD
    assert grid.query_state_at(14.0, 0.0) == SpatialEvidenceState.OCCUPIED
    assert grid.query_state_at(22.0, 0.0) == SpatialEvidenceState.OCCLUDED
    assert grid.query_state_at(32.0, 0.0) == SpatialEvidenceState.OUTSIDE_VALID_RANGE
    assert grid.query_state_at(6.0, 8.0) == SpatialEvidenceState.UNKNOWN
    assert ev.semantic_road_is_not_verified_free_space is True
    assert ev.unresolved_image_plane_count == 2
    assert json.dumps(ev.to_dict(), allow_nan=False)


def test_planning_result_snapshots_inputs_and_rechecks_containment_when_serializing() -> None:
    warnings = ["diagnostic"]
    timings = {"total_ms": 1.0}
    summaries = [CandidateSummary("c", "test", 0.0, 0.0, False, False, 0.0, None, ("collision",))]
    result = PlanningResult(
        simulation_run_id="r", scenario_id="s", source_frame_id=0, source_timestamp_sec=0.0,
        operating_mode=OperatingMode.OFFLINE_REAL_REPLAY, planner_state=BehaviorState.NO_METRIC_PLANNING,
        selected_candidate=None, stage_timings_ms=timings, warnings=warnings, candidate_summaries=summaries,
    )
    warnings.clear()
    timings["total_ms"] = 2.0
    summaries.clear()
    assert result.warnings == ("diagnostic",)
    assert result.stage_timings_ms["total_ms"] == 1.0
    assert len(result.candidate_summaries) == 1
    with pytest.raises(FrozenInstanceError):
        result.selected_candidate = object()
    with pytest.raises(TypeError):
        result.stage_timings_ms["total_ms"] = 3.0
    payload = result.to_dict()
    payload["warnings"].clear()
    assert json.loads(result.to_json())["warnings"] == ["diagnostic"]

    # Exercise the serialization boundary even if a caller deliberately bypasses the dataclass guard.
    object.__setattr__(result, "selected_candidate", object())
    for state in (BehaviorState.NO_METRIC_PLANNING, BehaviorState.NO_VALID_PLAN):
        object.__setattr__(result, "planner_state", state)
        for serialize in (result.to_dict, result.to_json):
            with pytest.raises(ValueError, match="selected_candidate"):
                serialize()
        if state == BehaviorState.NO_METRIC_PLANNING:
            object.__setattr__(result, "operating_mode", OperatingMode.SIM_ORACLE)


@pytest.mark.parametrize("provenance", [
    {"source_kind": "bev_scene_frame"},
    {"source_kind": "bev_scene_frame", "simulator_authorized": 1},
    {"source_kind": "bev_scene_frame", "simulator_authorized": True, "simulator_authorization_verified": True},
    {"simulation_only": False},
])
def test_containment_requires_explicit_bev_authorization(provenance: dict) -> None:
    assert not SimulationContainmentGuard.check(_valid_context(provenance=provenance)).allowed_to_plan


def test_public_constructor_cannot_forge_or_rebind_synthetic_bev_input() -> None:
    args = dict(simulation_run_id="run_01", scenario_id="sc_01", source_stream_id="sim-bev", frame_id=1, timestamp_sec=1.0,
                obstacles_ego_local=(), road_polygon_xy=(), reliable_range_x_m=26.0)
    for token in (None, object()):
        with pytest.raises(ValueError, match="emit_synthetic_scene"):
            SimulatedBEVSceneInput(**args, _token=token)
    issued = SyntheticBEVSimulatorSession("run_01", "sc_01", "sim-bev").emit_synthetic_scene(
        frame_id=1, timestamp_sec=1.0, road_polygon_xy=(),
    )
    with pytest.raises(ValueError, match="emit_synthetic_scene"):
        replace(issued, source_stream_id="another-stream")


@pytest.mark.parametrize(("stream_id", "metadata"), [
    ("SIM-Diag-01", {}),
    ("sim-bev", {"camera_profile_id": "Camera-ComMa2k19"}),
    ("sim-bev", {"ego_motion_source": "Visual_Odometry_Proxy"}),
])
def test_containment_blocks_recorded_provenance_even_on_sealed_input(stream_id: str, metadata: dict) -> None:
    sim_input = SyntheticBEVSimulatorSession("run_01", "sc_01", stream_id).emit_synthetic_scene(
        frame_id=1, timestamp_sec=1.0, road_polygon_xy=(),
    )
    context = Phase03SceneAdapter().adapt_simulated_bev_scene(sim_input, ego_state=_valid_ego(), route_intent=_valid_route())
    assert SimulationContainmentGuard.check(context).allowed_to_plan == (stream_id == "sim-bev")
    assert "_simulated_bev_input" not in context.to_dict()
    context.provenance.update(metadata)
    verdict = SimulationContainmentGuard.check(context)
    assert verdict.is_real_replay_blocked and not verdict.allowed_to_plan
    assert "containment_recorded_bev_prohibited_from_planning" in verdict.reasons


@pytest.mark.parametrize("source", ["loaded_raster", "polygons"])
def test_sim_perception_rejects_unlabeled_known_free_evidence(source: str) -> None:
    evidence = _valid_occ()
    evidence = (replace(evidence, known_free_polygons_xy=[]) if source == "loaded_raster"
                else replace(evidence, state_grid=None))
    context = _valid_context(mode=OperatingMode.SIM_PERCEPTION, occupancy_evidence=evidence)
    verdict = SimulationContainmentGuard.check(context)
    assert not verdict.allowed_to_plan and verdict.is_gt_leakage_detected
    assert "containment_unverified_known_free_in_sim_perception" in verdict.reasons
    assert SimulationContainmentGuard.check(replace(context, operating_mode=OperatingMode.SIM_ORACLE)).allowed_to_plan


@pytest.mark.parametrize("source", ["obstacle_provenance", "obstacle_uncertainty", "free_space"])
def test_sim_perception_rejects_oracle_geometry_and_free_space(source: str) -> None:
    obstacle = SimObstacleObservation("a", "car", 10.0, 0.0, 2.0, 1.0, 0.0)
    ctx = _valid_context(mode=OperatingMode.SIM_PERCEPTION, obstacles=[obstacle])
    if source == "obstacle_provenance":
        ctx.obstacles = [replace(obstacle, provenance={"geometry_source": "oracle_ground_truth"})]
    elif source == "obstacle_uncertainty":
        ctx.obstacles = [replace(obstacle, uncertainty_reasons=("oracle_ground_truth_geometry",))]
    else:
        ctx.provenance["free_space_source"] = "oracle_ground_truth"
    verdict = SimulationContainmentGuard.check(ctx)
    assert not verdict.allowed_to_plan and verdict.is_gt_leakage_detected


@pytest.mark.parametrize("changes", [
    {"source_timestamp": float("nan")}, {"age_sec": float("inf")}, {"source_frame_id": 11},
    {"source_timestamp": 10.01}, {"frame_lag": -1}, {"source_frame_id": -1},
    {"source_frame_id": float("inf")}, {"frame_lag": float("nan")},
])
def test_invalid_component_freshness_is_a_hard_failure(changes: dict) -> None:
    record = ComponentFreshness("detection", 10, 10.0, 0, 0.0, False, ValidityStatus.VALID)
    ctx = _valid_context(freshness={"detection": replace(record, **changes)})
    ctx.frame_id, ctx.simulation_timestamp_sec = 10, 10.0
    ctx.ego_state = replace(ctx.ego_state, timestamp_sec=10.0)
    result = PlanningEligibilityGate().evaluate(ctx)
    assert not result.eligible_for_metric_planning
    assert result.recommended_gate_state == BehaviorState.NO_VALID_PLAN


@pytest.mark.parametrize("changes", [
    {"source_timestamp": 8.0}, {"source_frame_id": 1}, {"age_sec": 1.0}, {"frame_lag": 8},
])
def test_freshness_is_derived_even_when_component_is_marked_valid(changes: dict) -> None:
    record = ComponentFreshness("detection", 10, 10.0, 0, 0.0, False, ValidityStatus.VALID)
    ctx = _valid_context(freshness={"detection": replace(record, **changes)})
    ctx.frame_id, ctx.simulation_timestamp_sec = 10, 10.0
    ctx.ego_state = replace(ctx.ego_state, timestamp_sec=10.0)
    result = PlanningEligibilityGate().evaluate(ctx)
    assert not result.eligible_for_metric_planning
    assert len(result.failure_reasons) == 1 and result.failure_reasons[0].startswith("stale_component_exceeded:")


@pytest.mark.parametrize("stamp,age,source_frame,lag,eligible", [
    (None, None, None, None, False), (None, None, 1, 0, False), (1.0, 0.0, None, None, False),
    (None, 0.0, None, 0, True), (1.0, None, 1, None, True),
])
def test_valid_freshness_requires_timing_and_frame_metadata(stamp, age, source_frame, lag, eligible: bool) -> None:
    records = _fresh_records()
    records["detection"] = ComponentFreshness("detection", source_frame, stamp, lag, age, False, ValidityStatus.VALID)
    ctx = _valid_context(mode=OperatingMode.SIM_PERCEPTION, freshness=records)
    result = PlanningEligibilityGate().evaluate(ctx)
    assert result.eligible_for_metric_planning is eligible
    assert ("missing_component_freshness_metadata:detection" in result.failure_reasons) is (not eligible)


@pytest.mark.parametrize("timestamp", [0.0, 1.01, float("nan"), float("inf")])
def test_ego_timestamp_must_be_current_and_finite(timestamp: float) -> None:
    ctx = _valid_context()
    object.__setattr__(ctx.ego_state, "timestamp_sec", timestamp)
    assert PlanningEligibilityGate().evaluate(ctx).recommended_gate_state == BehaviorState.NO_VALID_PLAN


@pytest.mark.parametrize("component", ["detection", "tracking"])
def test_perception_requires_each_critical_freshness_record(component: str) -> None:
    freshness = _fresh_records()
    del freshness[component]
    result = PlanningEligibilityGate().evaluate(_valid_context(mode=OperatingMode.SIM_PERCEPTION, freshness=freshness))
    assert result.recommended_gate_state == BehaviorState.NO_VALID_PLAN
    assert f"missing_critical_freshness_record:{component}" in result.failure_reasons


@pytest.mark.parametrize("raster", [
    np.full((20, 20), 257, dtype=np.uint16), np.ones((20, 20), dtype=np.int32),
    np.ones((20, 20), dtype=np.float64), np.zeros((20, 20, 1), dtype=np.uint8),
    np.zeros((20, 19), dtype=np.uint8), np.full((20, 20), 6, dtype=np.uint8), [[0]],
])
def test_rejects_malformed_occupancy_raster_before_copy(raster: object) -> None:
    with pytest.raises(ValueError, match="state_grid"):
        OccupancyEvidence(0.0, 10.0, -5.0, 5.0, 0.5, state_grid=raster)


def test_explicit_occlusion_shadows_and_static_occupancy_precedence() -> None:
    def rect(x0: float, x1: float, y0: float, y1: float) -> list[list[float]]:
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    grid, evidence = OccupancyBuilder().build(
        known_free_polygons_xy=[rect(-5, 55, -5, 5)],
        observed_semantic_road_polygons_xy=[rect(-5, 55, 6, 8)],
        unknown_regions_xy=[rect(9, 12, 2, 3)],
        occluded_regions_xy=[rect(9, 55, 2, 9)],
        obstacles=[SimObstacleObservation("near", "barrier", 2.0, 0.0, 0.4, 0.4, 0.0),
                   SimObstacleObservation("moving", "car", 16.0, 4.0, 2.0, 1.0, 0.0,
                                          2.0, 0.0, VelocityProvenance.ESTIMATED_METRIC_TRACK),
                   SimObstacleObservation("unknown", "car", 12.0, 7.0, 1.0, 1.0, 0.0),
                   SimObstacleObservation("stopped", "car", 12.0, -5.0, 1.0, 1.0, 0.0,
                                          0.2, 0.0, VelocityProvenance.ESTIMATED_METRIC_TRACK)],
        reliable_range_x_m=50.0,
    )
    for xy in [(10, 2.5), (10, 4), (10, 7), (10, 9), (40, 0), (49.5, 0)]:
        assert grid.query_state_at(*xy) == SpatialEvidenceState.OCCLUDED
    assert grid.query_state_at(52, 4) == SpatialEvidenceState.OUTSIDE_VALID_RANGE
    assert grid.query_state_at(16, 4) == SpatialEvidenceState.OCCUPIED
    assert not grid.static_occupied_mask[grid.xy_to_rc(16, 4)]
    for xy in [(2, 0), (12, 7), (12, -5)]:
        assert grid.static_occupied_mask[grid.xy_to_rc(*xy)]
    assert evidence.occluded_regions_xy
