"""Unit tests for Phase 05 synthetic road world, traffic actors, occlusion, and virtual camera (T-505)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.geometry.projection import project_pixels_to_ground_batch, project_vehicle_to_image
from simulation.actors import OcclusionAnalyzer, TrafficActorSpec
from simulation.sensors import (
    SEG_LANE_MARKINGS,
    SEG_MOVABLE,
    SEG_ROAD,
    CameraGroundTruthBundle,
    PerspectiveVirtualCamera,
    VirtualCameraConfig,
    VirtualCameraFrame,
)
from simulation.scenarios.loader import load_scenario_file, scenario_from_dict
from simulation.scenarios.phase05_catalog import (
    ALL_PHASE05_SCENARIOS,
    PHASE05_DEV_SCENARIOS,
    PHASE05_HELDOUT_SCENARIOS,
    PHASE05_MANDATORY_SCENARIOS,
    get_phase05_scenario,
)
from simulation.world import RoadSpec, SyntheticRoadWorld, TrafficLightSpec


def test_road_geometries_and_frenet_roundtrip() -> None:
    for gtype in ("straight", "curve", "s_curve"):
        spec = RoadSpec(
            road_id=f"test_{gtype}",
            geometry_type=gtype,
            length_m=140.0,
            curve_radius_m=70.0,
            curve_sign=1.0,
            scurve_amplitude_m=3.5,
            scurve_wavelength_m=120.0,
            traffic_light=TrafficLightSpec(stop_line_s_m=50.0, initial_state="red", change_at_sec=4.0, state_after_change="green"),
        )
        road = SyntheticRoadWorld(spec)
        assert road.total_length_m > 130.0
        assert road.traffic_light_state_at(2.0) == "red"
        assert road.traffic_light_state_at(4.0) == "green"
        assert road.stop_line_s_m == 50.0

        for s_in in (10.0, 45.0, 90.0):
            for d_in in (-1.5, 0.0, 1.8):
                wx, wy, _ = road.frenet_to_world(s_in, d_in)
                s_out, d_out, _, _ = road.world_to_frenet(wx, wy)
                assert abs(s_out - s_in) < 0.35
                assert abs(d_out - d_in) < 0.08

        markings = road.lane_marking_polylines_world()
        assert len(markings) >= 4
        assert road.is_within_corridor(0.0, 0.0, 1.85) is True
        assert road.is_within_corridor(0.0, 4.0, 1.85) is False


def test_curve_curvature_matches_analytical_inverse_radius() -> None:
    road = SyntheticRoadWorld(RoadSpec("arc", geometry_type="curve", length_m=120.0, curve_radius_m=60.0, curve_sign=-1.0))
    samp = road.sample_at_s(60.0)
    assert math.isclose(samp.curvature_rad_per_m, -1.0 / 60.0, abs_tol=1.5e-3)


def test_traffic_actors_cartesian_and_frenet_schedules() -> None:
    road = SyntheticRoadWorld(RoadSpec("sc", geometry_type="s_curve", length_m=180.0, scurve_amplitude_m=3.5, scurve_wavelength_m=140.0))

    braking_lead = TrafficActorSpec(
        "lead", "car", x0_m=20.0, y0_m=0.0, vx0_mps=8.0, decel_start_sec=1.0, decel_mps2=-4.0
    )
    s0 = braking_lead.state_at(0.0)
    s1 = braking_lead.state_at(1.0)
    s4 = braking_lead.state_at(4.0)
    assert s0.vx_mps == 8.0 and s1.x_m == pytest.approx(28.0, abs=1e-4)
    assert s4.vx_mps == 0.0  # stopped cleanly without reversing
    assert s4.x_m == pytest.approx(28.0 + 8.0, abs=1e-3)

    frenet_lead = TrafficActorSpec(
        "sc_lead", "car", follow_road_frenet=True, s0_m=25.0, d0_m=0.0, vs0_mps=6.0
    )
    a2 = frenet_lead.state_at(3.0, road=road)
    s_proj, d_proj, _, _ = road.world_to_frenet(a2.x_m, a2.y_m)
    assert abs(s_proj - 43.0) < 0.25
    assert abs(d_proj) < 0.05


def test_occlusion_analyzer_detects_shadowed_car() -> None:
    occ = OcclusionAnalyzer()
    front_truck = TrafficActorSpec("truck_front", "truck", x0_m=18.0, y0_m=0.0, length_m=5.5, width_m=2.3, height_m=2.8).state_at(0.0)
    hidden_car = TrafficActorSpec("car_behind", "car", x0_m=34.0, y0_m=0.0, length_m=4.4, width_m=1.8, height_m=1.5).state_at(0.0)
    side_car = TrafficActorSpec("car_side", "car", x0_m=24.0, y0_m=5.0, length_m=4.4, width_m=1.8, height_m=1.5).state_at(0.0)

    reports, shadows = occ.analyze(sensor_x_m=1.2, sensor_y_m=0.0, sensor_yaw_rad=0.0, actors=[front_truck, hidden_car, side_car])
    assert reports["truck_front"].visibility_ratio == 1.0
    assert reports["car_behind"].visibility_ratio < 0.35
    assert reports["car_behind"].occluded_by_actor_id == "truck_front"
    assert reports["car_side"].visibility_ratio == 1.0
    assert len(shadows) >= 2


def test_virtual_camera_calibration_geometry_occlusion_and_gt_isolation() -> None:
    cfg = VirtualCameraConfig()
    cam = PerspectiveVirtualCamera(cfg)
    prof = cam.profile
    assert prof.calibration_status.value == "verified"
    assert prof.spatial_mode_capability == "metric_estimated"
    assert prof._projection_error() is None

    # Verify exact analytical projection <-> ground-plane unprojection consistency with src.geometry!
    pt_veh = np.array([[18.0, -1.2, 0.0]], dtype=np.float64)
    uv_geom, valid_geom, z_geom = project_vehicle_to_image(pt_veh, prof)
    assert bool(valid_geom[0]) and float(z_geom[0]) > 15.0
    ground_back, valid_back, _ = project_pixels_to_ground_batch(uv_geom, prof)
    assert bool(valid_back[0])
    assert np.allclose(ground_back[0, :2], pt_veh[0, :2], atol=1e-3)

    # Render scene at two distinct ego poses + occlusion check
    road = SyntheticRoadWorld(
        RoadSpec(
            "cam_road",
            geometry_type="straight",
            length_m=160.0,
            traffic_light=TrafficLightSpec(stop_line_s_m=35.0, initial_state="red"),
        )
    )
    actors = [
        TrafficActorSpec("lead_car", "car", x0_m=16.0, y0_m=0.0, length_m=4.5, width_m=1.9).state_at(0.0),
        TrafficActorSpec("occluded_car", "car", x0_m=30.0, y0_m=0.1, length_m=4.5, width_m=1.8).state_at(0.0),
        TrafficActorSpec("ped_side", "pedestrian", x0_m=22.0, y0_m=3.2, length_m=0.7, width_m=0.7).state_at(0.0),
    ]

    frame0, gt0 = cam.render(frame_id=0, timestamp_sec=0.0, ego_x_m=0.0, ego_y_m=0.0, ego_yaw_rad=0.0, road=road, actors=actors)
    frame1, gt1 = cam.render(frame_id=1, timestamp_sec=0.5, ego_x_m=4.0, ego_y_m=0.2, ego_yaw_rad=0.03, road=road, actors=actors)

    assert isinstance(frame0, VirtualCameraFrame)
    assert isinstance(gt0, CameraGroundTruthBundle)
    assert frame0.rgb_image.shape == (480, 640, 3) and frame0.rgb_image.dtype == np.uint8
    assert not np.array_equal(frame0.rgb_image, frame1.rgb_image)  # camera updates as ego moves!

    # Strict Ground-Truth isolation on VirtualCameraFrame
    assert not hasattr(frame0, "semantic_mask_5class")
    assert not hasattr(frame0, "metric_depth_m")
    assert not hasattr(frame0, "object_annotations")

    # GT bundle contains road, lane markings, movable actors, finite depths, and occlusion ratios
    assert np.count_nonzero(gt0.semantic_mask_5class == SEG_ROAD) > 10000
    assert np.count_nonzero(gt0.semantic_mask_5class == SEG_LANE_MARKINGS) > 400
    assert np.count_nonzero(gt0.semantic_mask_5class == SEG_MOVABLE) > 500
    assert gt0.traffic_light_state == "red"
    ann_map = {a.actor_id: a for a in gt0.object_annotations}
    assert "lead_car" in ann_map and ann_map["lead_car"].visibility_ratio > 0.9
    assert "occluded_car" in ann_map and ann_map["occluded_car"].visibility_ratio < 0.5

    # Verify all lighting presets work cleanly
    for preset in ("daylight", "overcast", "dusk", "glare"):
        f_l, _ = cam.render(frame_id=2, timestamp_sec=0.0, ego_x_m=0.0, ego_y_m=0.0, ego_yaw_rad=0.0, road=road, actors=actors, lighting_override=preset)
        assert f_l.rgb_image.shape == (480, 640, 3)
        labeled = cam.label_display_copy(f_l.rgb_image, extra_text=preset)
        assert not np.array_equal(labeled, f_l.rgb_image)


def test_phase05_catalog_disjoint_and_loader_roundtrip(tmp_path) -> None:
    dev_ids = {s.scenario_id for s in PHASE05_DEV_SCENARIOS}
    mand_ids = {s.scenario_id for s in PHASE05_MANDATORY_SCENARIOS}
    ho_ids = {s.scenario_id for s in PHASE05_HELDOUT_SCENARIOS}
    assert len(dev_ids) == len(PHASE05_DEV_SCENARIOS) >= 5
    assert len(mand_ids) == len(PHASE05_MANDATORY_SCENARIOS) >= 34
    assert len(ho_ids) == len(PHASE05_HELDOUT_SCENARIOS) == 8
    assert dev_ids.isdisjoint(mand_ids) and dev_ids.isdisjoint(ho_ids) and mand_ids.isdisjoint(ho_ids)
    assert len(ALL_PHASE05_SCENARIOS) == len(dev_ids) + len(mand_ids) + len(ho_ids)

    # Check versioned corrected ho_08 scenario & unavoidable collision sanity checks exist
    ho2 = get_phase05_scenario("p5_ho_02_s_curve_moving_lead_v2")
    assert ho2.actors[0].vs0_mps == 5.5 and ho2.actors[0].follow_road_frenet is True
    san1 = get_phase05_scenario("p5_sanity_01_unavoidable_wall")
    assert san1.expect_collision_unavoidable is True

    # JSON round-trip via configurable scenario loader
    import json
    sample = get_phase05_scenario("p5_chal_08_synthetic_traffic_light")
    d = sample.to_manifest_dict()
    d["road"]["traffic_light"] = {"stop_line_s_m": 38.0, "initial_state": "red", "change_at_sec": 5.4, "state_after_change": "green"}
    p = tmp_path / "custom_scen.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    loaded = load_scenario_file(p)
    assert loaded.scenario_id == sample.scenario_id
    assert loaded.road.traffic_light is not None and loaded.road.traffic_light.stop_line_s_m == 38.0


def test_r510_lossless_manifest_roundtrip_all_47_scenarios() -> None:
    """R-510 P1-4: Every scenario in the 47-scenario catalog must round-trip losslessly."""
    assert len(ALL_PHASE05_SCENARIOS) == 47
    for spec in ALL_PHASE05_SCENARIOS:
        payload = spec.to_manifest_dict()
        restored = scenario_from_dict(payload)
        assert restored == spec, f"Lossy round-trip detected for {spec.scenario_id}"

    ho_curve = scenario_from_dict(get_phase05_scenario("p5_ho_01_right_curve_cruise").to_manifest_dict())
    assert ho_curve.road.geometry_type == "curve"
    assert ho_curve.road.curve_radius_m == pytest.approx(65.0)
    assert ho_curve.road.curve_sign == pytest.approx(-1.0)


def test_r510_curve_frenet_roundtrip_and_stop_line_ribbon_bounds() -> None:
    """R-510 P2-2 & P1-5: Exact curve Frenet round-trip and bounded 0.50 m stop-line ribbon."""
    curve_road = SyntheticRoadWorld(
        RoadSpec(
            "ho_right_curve_probe",
            geometry_type="curve",
            length_m=150.0,
            curve_radius_m=65.0,
            curve_sign=-1.0,
        )
    )
    wx, wy, _ = curve_road.frenet_to_world(50.5, 2.0)
    s_out, d_out, _, _ = curve_road.world_to_frenet(wx, wy)
    assert abs(s_out - 50.5) < 1e-9
    assert abs(d_out - 2.0) < 1e-9

    straight_tl = SyntheticRoadWorld(
        RoadSpec(
            "stop_line_probe_tl",
            geometry_type="straight",
            length_m=170.0,
            traffic_light=TrafficLightSpec(stop_line_s_m=38.0, initial_state="red"),
        )
    )
    straight_no_tl = SyntheticRoadWorld(
        RoadSpec("stop_line_probe_plain", geometry_type="straight", length_m=170.0)
    )
    ribbon = np.asarray(straight_tl.ribbon_polygon_world(-3.5, 3.5, s_min=37.75, s_max=38.25), dtype=np.float64)
    assert ribbon.shape[0] >= 4
    assert float(np.min(ribbon[:, 0])) == pytest.approx(37.75, abs=1e-6)
    assert float(np.max(ribbon[:, 0])) == pytest.approx(38.25, abs=1e-6)

    cam = PerspectiveVirtualCamera(VirtualCameraConfig())
    _, gt_plain = cam.render(
        frame_id=0, timestamp_sec=0.0, ego_x_m=0.0, ego_y_m=0.0, ego_yaw_rad=0.0, road=straight_no_tl, actors=[]
    )
    _, gt_tl = cam.render(
        frame_id=0, timestamp_sec=0.0, ego_x_m=0.0, ego_y_m=0.0, ego_yaw_rad=0.0, road=straight_tl, actors=[]
    )
    px_plain = int(np.count_nonzero(gt_plain.semantic_mask_5class == SEG_LANE_MARKINGS))
    px_tl = int(np.count_nonzero(gt_tl.semantic_mask_5class == SEG_LANE_MARKINGS))
    assert px_tl >= px_plain
    assert px_tl < 15000
    assert (px_tl - px_plain) < 4000
