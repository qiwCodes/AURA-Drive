"""Audit frozen and adverse scenario lineage without generating a new cohort."""

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def inspect_splits(rows):
    groups = defaultdict(lambda: defaultdict(set))
    for row in rows:
        for dimension in ("base_id", "family", "geometry", "actors", "lighting", "seed", "route"):
            value = row[dimension]
            if value is not None:
                groups[dimension][value].add(row["split"])
    return {dimension: sorted(str(key) for key, splits in entries.items() if {"dev", "heldout"} <= splits)
            for dimension, entries in groups.items()}


def actor_layout(actors):
    # Actor IDs and appearance do not determine the physical configuration.
    layout = [{k: v for k, v in actor.items() if k not in (
        "actor_id", "switched_actor_id", "track_id_switch_sec", "color_rgb", "drop_frames", "hide_velocity_even_in_oracle",
    )} for actor in actors]
    return _fingerprint(sorted(_fingerprint(actor) for actor in layout))


def evidence(row, *, split, base, lighting, seeds):
    road = row["road"]
    geometry = {key: value for key, value in road.items() if key not in ("road_id", "traffic_light", "unknown_regions_xy")}
    classes = ",".join(sorted({actor["canonical_class"] for actor in row["actors"]})) or "empty"
    family = "/".join((row["category"], road["geometry_type"], classes))
    route = {"geometry": geometry, **{k: row[k] for k in ("ego_s0_m", "ego_d0_m", "ego_yaw_offset_rad")}}
    return [{"case_id": row["scenario_id"], "base_id": base, "split": split,
             "family": family, "geometry": _fingerprint(geometry),
             "actors": actor_layout(row["actors"]), "lighting": lighting, "seed": seed,
             "route": _fingerprint(route)}
            for seed in seeds]


def main():
    from simulation.scenarios import DEV_SCENARIOS, HELDOUT_FINAL_SCENARIOS, MANDATORY_ACCEPTANCE_SCENARIOS

    assets = ROOT / "reports/assets"
    reports = {}
    phase04 = []
    for manifest in (*DEV_SCENARIOS, *MANDATORY_ACCEPTANCE_SCENARIOS, *HELDOUT_FINAL_SCENARIOS):
        geometry = (manifest.reference_path_xy, manifest.corridor_half_width_m)
        classes = ",".join(sorted({actor.canonical_class for actor in manifest.actors})) or "empty"
        path_type = "straight" if len({y for _, y in manifest.reference_path_xy}) == 1 else "nonstraight"
        phase04.append({"case_id": manifest.scenario_id, "base_id": manifest.scenario_id,
                        "split": "heldout" if manifest.suite == "heldout_final" else manifest.suite,
                        "family": "/".join((manifest.category, path_type, classes)), "geometry": _fingerprint(geometry),
                        "actors": actor_layout([asdict(actor) for actor in manifest.actors]),
                        "lighting": None, "seed": None,
                        "route": _fingerprint((geometry, manifest.ego_x0_m, manifest.ego_y0_m, manifest.ego_yaw0_rad))})
    reports["phase04_source_manifests"] = {"rows": phase04, "overlaps": inspect_splits(phase04),
                                            "seed_note": "Deterministic catalog entries have no case-level lighting or seed."}
    historical = json.loads((assets / "phase05/phase05_eval_results.json").read_text(encoding="utf-8"))
    execution_seeds = defaultdict(set)
    for section in historical.values():
        if isinstance(section, dict):
            for row in section.get("scenarios", []):
                if "seed" in row:
                    execution_seeds[row["scenario_id"]].add(row["seed"])
    for filename in ("scenario_manifests.json", "scenario_manifests_v5_1_lossless.json"):
        data = json.loads((assets / "phase05" / filename).read_text(encoding="utf-8"))
        rows = [r for row in data["scenarios"] for r in evidence(
            row, split=row["suite"], base=row["scenario_id"], lighting=row["lighting_preset"],
            seeds=sorted(execution_seeds[row["scenario_id"]]) or [None],
        )]
        reports[filename] = {"rows": rows, "overlaps": inspect_splits(rows),
                             "seed_source": "reports/assets/phase05/phase05_eval_results.json"}

    frozen = {row["scenario_id"]: row for row in data["scenarios"]}
    adverse = yaml.safe_load((ROOT / "configs/phase07_adverse_scenarios.yaml").read_text(encoding="utf-8"))
    rows = [r for item in adverse["scenarios"] for r in evidence(
        {**frozen[item["base_phase05_scenario_id"]], "scenario_id": item["scenario_id"]}, split=item["split"],
        base=item["base_phase05_scenario_id"], lighting=item["lighting_preset"], seeds=adverse["seeds"],
    )]
    assert len({(row["case_id"], row["seed"]) for row in rows}) == 42
    overlaps = inspect_splits(rows)
    assert len(overlaps["base_id"]) == 4
    reports["phase07_adverse_scenarios.yaml"] = {"rows": rows, "overlaps": overlaps,
                                                "holdout": "condition_level", "neural_seed": 42}
    payload = {"schema_version": "7.1.0-scenario-split-audit", "manifests": reports,
               "family_definition": "Coarse grouping by scenario category, road type and sorted actor classes",
               "geometry_definition": "Declared geometry excluding IDs, traffic lights and evidence masks",
               "actor_layout_definition": "Order-insensitive physical configuration excluding IDs and appearance",
               "proposed_new_cohort": {"status": "proposal_only", "group_by": ["geometry family", "route lineage", "actor layout lineage"],
                                       "seal": ["dataset IDs", "scene generator hash", "seeds", "cases", "evaluator version"]}}
    path = assets / "phase07r/scenario_split_audit.json"
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Shared adverse base IDs:", ", ".join(overlaps["base_id"]))


if __name__ == "__main__":
    main()
