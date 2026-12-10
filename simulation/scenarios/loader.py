"""Configurable Phase 05 scenario loader, serializer, and custom editor payload validator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from simulation.actors.traffic import TrafficActorSpec
from simulation.scenarios.phase05_catalog import (
    ALL_PHASE05_SCENARIOS,
    PHASE05_DEV_SCENARIOS,
    PHASE05_HELDOUT_SCENARIOS,
    PHASE05_MANDATORY_SCENARIOS,
    Phase05FaultInjection,
    Phase05ScenarioSpec,
    get_phase05_scenario,
)
from simulation.world.road import RoadSpec, TrafficLightSpec


def scenario_from_dict(data: dict[str, Any]) -> Phase05ScenarioSpec:
    """Parse and validate a Phase05ScenarioSpec from a JSON/YAML dictionary."""
    r = dict(data["road"])
    tl_raw = r.get("traffic_light")
    tl = (
        TrafficLightSpec(
            stop_line_s_m=float(tl_raw["stop_line_s_m"]),
            initial_state=str(tl_raw.get("initial_state", "green")),
            change_at_sec=float(tl_raw["change_at_sec"]) if tl_raw.get("change_at_sec") is not None else None,
            state_after_change=str(tl_raw["state_after_change"]) if tl_raw.get("state_after_change") is not None else None,
            pole_lateral_offset_m=float(tl_raw.get("pole_lateral_offset_m", -4.2)),
            height_m=float(tl_raw.get("height_m", 4.6)),
        )
        if tl_raw
        else None
    )
    unk = tuple(
        tuple((float(p[0]), float(p[1])) for p in poly)
        for poly in r.get("unknown_regions_xy", ())
    )
    road = RoadSpec(
        road_id=str(r.get("road_id", f"{data['scenario_id']}_road")),
        geometry_type=str(r.get("geometry_type", "straight")),
        length_m=float(r.get("length_m", 180.0)),
        sample_step_m=float(r.get("sample_step_m", 1.0)),
        lane_width_m=float(r.get("lane_width_m", 3.6)),
        lanes_left=int(r.get("lanes_left", 1)),
        lanes_right=int(r.get("lanes_right", 1)),
        shoulder_width_m=float(r.get("shoulder_width_m", 1.6)),
        corridor_half_width_m=float(r.get("corridor_half_width_m", 3.2)),
        curve_radius_m=float(r.get("curve_radius_m", 75.0)),
        curve_sign=float(r.get("curve_sign", 1.0)),
        scurve_amplitude_m=float(r.get("scurve_amplitude_m", 4.0)),
        scurve_wavelength_m=float(r.get("scurve_wavelength_m", 140.0)),
        scurve_ramp_m=float(r.get("scurve_ramp_m", 25.0)),
        custom_waypoints_xy=tuple((float(p[0]), float(p[1])) for p in r.get("custom_waypoints_xy", ())),
        traffic_light=tl,
        unknown_regions_xy=unk,
    )
    actors = tuple(
        TrafficActorSpec(
            actor_id=str(a["actor_id"]),
            canonical_class=str(a.get("canonical_class", "car")),
            x0_m=float(a.get("x0_m", 30.0)),
            y0_m=float(a.get("y0_m", 0.0)),
            yaw0_rad=float(a.get("yaw0_rad", 0.0)),
            vx0_mps=float(a.get("vx0_mps", 0.0)),
            vy0_mps=float(a.get("vy0_mps", 0.0)),
            follow_road_frenet=bool(a.get("follow_road_frenet", False)),
            s0_m=float(a["s0_m"]) if a.get("s0_m") is not None else None,
            d0_m=float(a.get("d0_m", 0.0)),
            vs0_mps=float(a.get("vs0_mps", 0.0)),
            length_m=float(a.get("length_m", 4.5)),
            width_m=float(a.get("width_m", 1.9)),
            height_m=float(a["height_m"]) if a.get("height_m") is not None else None,
            color_rgb=tuple(int(c) for c in a["color_rgb"]) if a.get("color_rgb") is not None else None,
            decel_start_sec=float(a["decel_start_sec"]) if a.get("decel_start_sec") is not None else None,
            decel_mps2=float(a.get("decel_mps2", 0.0)),
            cutin_start_sec=float(a["cutin_start_sec"]) if a.get("cutin_start_sec") is not None else None,
            cutin_end_sec=float(a["cutin_end_sec"]) if a.get("cutin_end_sec") is not None else None,
            cutin_target_lateral_m=float(a["cutin_target_lateral_m"]) if a.get("cutin_target_lateral_m") is not None else None,
            track_id_switch_sec=float(a["track_id_switch_sec"]) if a.get("track_id_switch_sec") is not None else None,
            switched_actor_id=str(a["switched_actor_id"]) if a.get("switched_actor_id") is not None else None,
            hide_velocity_even_in_oracle=bool(a.get("hide_velocity_even_in_oracle", False)),
            drop_frames=tuple(int(x) for x in a.get("drop_frames", ())),
        )
        for a in data.get("actors", ())
    )
    faults = tuple(
        Phase05FaultInjection(
            fault_type=str(f["fault_type"]),
            start_sec=float(f.get("start_sec", 0.0)),
            end_sec=float(f.get("end_sec", 999.0)),
            params=dict(f.get("params", {})),
        )
        for f in data.get("faults", ())
    )
    return Phase05ScenarioSpec(
        scenario_id=str(data["scenario_id"]),
        suite=str(data.get("suite", "custom")),
        category=str(data.get("category", "nominal")),
        description=str(data.get("description", "Custom loaded scenario")),
        road=road,
        duration_sec=float(data.get("duration_sec", 10.0)),
        target_speed_mps=float(data.get("target_speed_mps", 9.0)),
        ego_s0_m=float(data.get("ego_s0_m", 2.0)),
        ego_d0_m=float(data.get("ego_d0_m", 0.0)),
        ego_yaw_offset_rad=float(data.get("ego_yaw_offset_rad", 0.0)),
        ego_v0_mps=float(data.get("ego_v0_mps", 8.0)),
        actors=actors,
        faults=faults,
        default_mode=str(data.get("default_mode", "sim_oracle")),
        lighting_preset=str(data.get("lighting_preset", "daylight")),
        expected_outcome=str(data.get("expected_outcome", "completed_collision_free")),
        min_expected_progress_m=float(data.get("min_expected_progress_m", 0.0)),
        expect_collision_unavoidable=bool(data.get("expect_collision_unavoidable", False)),
        reconciliation_note=str(data.get("reconciliation_note", "")),
    )


def load_scenario_file(path: Path) -> Phase05ScenarioSpec:
    """Load a custom Phase05ScenarioSpec from JSON or YAML."""
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Scenario file must contain a mapping: {path}")
    return scenario_from_dict(data)


def export_frozen_scenario_manifests(out_path: Path) -> dict[str, Any]:
    """Export all Phase 05 scenario suites with deterministic manifest digest."""
    payload = {
        "schema_version": "5.0.0",
        "counts": {
            "dev": len(PHASE05_DEV_SCENARIOS),
            "mandatory": len(PHASE05_MANDATORY_SCENARIOS),
            "heldout": len(PHASE05_HELDOUT_SCENARIOS),
            "total": len(ALL_PHASE05_SCENARIOS),
        },
        "dev_scenarios": [s.to_manifest_dict() for s in PHASE05_DEV_SCENARIOS],
        "mandatory_scenarios": [s.to_manifest_dict() for s in PHASE05_MANDATORY_SCENARIOS],
        "heldout_scenarios": [s.to_manifest_dict() for s in PHASE05_HELDOUT_SCENARIOS],
    }
    raw = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    payload["manifest_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return payload
