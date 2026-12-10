from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest
import yaml

from simulation.core.closed_loop import ClosedLoopSimulator
from simulation.evaluator.executed_occupancy import ObservedOccupancy, evaluate_executed_occupancy
from simulation.evaluator.phase07r import route_metrics, summarize_occupancy
from simulation.scenarios.phase05_catalog import get_phase05_scenario
from src.contracts.perception import BoundingBoxXYXY
from src.contracts.planning import SpatialEvidenceState
from src.contracts.simulation import SimVehicleState
from src.evaluation.semantic_metrics import LabeledBox, canonical_label, detection_summary
from src.planning.engine import PlanningEngine
from src.planning.experimental_v7 import _high_density_context
from src.planning.occupancy import OccupancyBuilder, OccupancyConfig
from src.simulation_adapters import PlanAcceptanceStatus, PlannerControlAdapter, SimulatorFaultPolicy
from tools import phase07r_promotion as promotion


def ego(x, y=0., yaw=0.):
    return SimVehicleState(x, y, yaw, 2., 0., 0., 0., 0., 0.)


def study(state, *, origin=(0., 0., 0.)):
    config = OccupancyConfig(x_min_m=-5, x_max_m=8, y_min_m=-5, y_max_m=5, resolution_m=.25)
    grid, _ = OccupancyBuilder(config).build(known_free_polygons_xy=[[[-5, -5], [-5, 5], [8, 5], [8, -5]]])
    grid.fill_polygon([[.8, -1], [1.2, -1], [1.2, 1], [.8, 1]], state)
    return ObservedOccupancy(grid, origin, 0., 4)


@pytest.mark.parametrize("state,positive", [(SpatialEvidenceState.UNKNOWN, "unknown"), (SpatialEvidenceState.OCCLUDED, "occluded")])
def test_swept_entry_can_cross_strip_between_clear_endpoints(state, positive):
    grid = study(state)
    first = evaluate_executed_occupancy(0., ego(-1), grid, length=.5, width=.5, previous=None)
    assert first.status == "measured" and first.initial_unknown is False and first.initial_occluded is False
    next_tick = evaluate_executed_occupancy(.02, ego(3), grid, length=.5, width=.5, previous=(0., ego(-1), grid))
    assert getattr(next_tick, positive) is False
    assert getattr(next_tick, f"swept_{positive}") is True and getattr(next_tick, f"entered_{positive}") is True
    assert next_tick.interval_frame_id == 4


def test_rotated_footprint_and_initial_overlap_in_timestamped_local_frame():
    import math

    obs = study(SpatialEvidenceState.UNKNOWN, origin=(10., 20., math.pi / 2))
    first = evaluate_executed_occupancy(0., ego(10., 20., math.pi / 2), obs, length=1.8, width=.3, previous=None)
    assert first.initial_unknown is True and first.entered_unknown is None
    turned = evaluate_executed_occupancy(.02, ego(10., 20., 0.), obs, length=1.8, width=.3,
                                         previous=(0., ego(10., 20., math.pi / 2), obs))
    assert turned.unknown is False and turned.swept_unknown is True and turned.entered_unknown is False


@pytest.mark.parametrize("state,now,expected", [("none", .02, "unavailable"), ("stale", .5, "stale"),
                                                 ("mismatch", .02, "coordinate_frame_mismatch"), ("outside", .02, "partially_outside_evidence")])
def test_indeterminate_is_not_clear(state, now, expected):
    obs = study(SpatialEvidenceState.UNKNOWN)
    obs = None if state == "none" else replace(obs, coordinate_frame="wrong") if state == "mismatch" else obs
    sample = evaluate_executed_occupancy(now, ego(8 if state == "outside" else 0.), obs, length=.5, width=.5, previous=None)
    assert sample.status == expected and sample.unknown is None


def test_recorded_occupancy_and_fallback_continuation():
    sim = ClosedLoopSimulator(get_phase05_scenario("p5_dev_01_straight_offset_recovery"), phase07r_evaluation=True)
    sim.inject_live_fault("planner_no_valid_plan", duration_sec=1.)
    for _ in range(35):
        sim.step()
    record = sim.export_replay_record()
    assert record.compute_integrity_sha256() == record.integrity_sha256
    assert len(record.frames) == 36 and record.frames[-1].sim_time_sec > 0.
    for tick, frame in zip(sim._ticks, record.frames, strict=True):
        assert tick.executed_occupancy == frame.perception_summary["executed_occupancy"]
    summary = record.evaluation_summary["phase07r"]
    assert summary["executed_occupancy"] == summarize_occupancy(sim._ticks)
    assert any(t.fallback_control_active and t.sim_time_sec > 0 for t in sim._ticks)


@pytest.mark.parametrize("boundary,status", [(40_000_000, PlanAcceptanceStatus.ACCEPTED_NEW_PLAN),
                                             (40_000_001, PlanAcceptanceStatus.REJECTED_LATE_PLAN)])
def test_publication_boundary_after_on_time_internal_completion(monkeypatch, boundary, status):
    from src.simulation_adapters import planner_control_adapter as module

    scene = _high_density_context(0, 42)
    result = replace(PlanningEngine().plan(scene), planning_latency_ms=12.0)
    assert result.selected_candidate is not None
    adapter = PlannerControlAdapter(policy=SimulatorFaultPolicy(enforce_planner_deadline=True))
    checks = iter([13_000_000, boundary])
    monkeypatch.setattr(module, "perf_counter_ns", lambda: next(checks))
    accepted, _ = adapter.validate_and_ingest_plan(
        result, sim_time_sec=scene.simulation_timestamp_sec, simulation_run_id=scene.simulation_run_id,
        scenario_id=scene.scenario_id, compute_latency_ms=13., attempt_started_ns=0,
    )
    assert accepted is status
    assert (adapter.active_plan is not None) == (status is PlanAcceptanceStatus.ACCEPTED_NEW_PLAN)


def test_missing_planner_exception_records_unpublished_attempt(monkeypatch):
    sim = ClosedLoopSimulator(get_phase05_scenario("p5_dev_01_straight_offset_recovery"), phase07r_evaluation=True)
    def invalid(_):
        raise RuntimeError("diagnostic")
    monkeypatch.setattr(sim.planner, "plan", invalid)
    for _ in range(10):
        tick = sim.step().executed_tick
    assert tick.publication_attempt["publication_monotonic_ns"] is None
    assert tick.publication_attempt["rejection_reason"] == "planner_exception:RuntimeError"


def test_late_fallback_cannot_refresh_an_expiring_plan(monkeypatch):
    from src.simulation_adapters import planner_control_adapter as module

    scene = _high_density_context(0, 42)
    result = replace(PlanningEngine().plan(scene), planning_latency_ms=10.)
    adapter = PlannerControlAdapter(policy=SimulatorFaultPolicy(enforce_planner_deadline=True, max_plan_age_sec=.2))
    identifiers = {"simulation_run_id": scene.simulation_run_id, "scenario_id": scene.scenario_id}
    at = scene.simulation_timestamp_sec
    assert adapter.validate_and_ingest_plan(result, sim_time_sec=at, **identifiers)[0] is PlanAcceptanceStatus.ACCEPTED_NEW_PLAN
    fallback = replace(result, selected_candidate=replace(result.selected_candidate, is_fallback=True))
    monkeypatch.setattr(module, "perf_counter_ns", lambda: 41_000_000)
    assert adapter.validate_and_ingest_plan(fallback, sim_time_sec=at + .1, attempt_started_ns=0,
                                            **identifiers)[0] is PlanAcceptanceStatus.REJECTED_LATE_PLAN
    assert adapter.active_plan is result
    braking = adapter.compute_control(ego(0.), sim_time_sec=at + .21, dt_sec=.02, **identifiers)
    assert braking.command.is_fallback_control and braking.command.source_plan_timestamp_sec is None
    monkeypatch.setattr(module, "perf_counter_ns", lambda: 13_000_000)
    assert adapter.validate_and_ingest_plan(result, sim_time_sec=at + .21, attempt_started_ns=0,
                                            **identifiers)[0] is PlanAcceptanceStatus.REJECTED_EXPIRED_PLAN


def test_semantic_alias_and_wrong_class_agreement_are_distinct():
    box = BoundingBoxXYXY(0, 0, 5, 5)
    detected = [LabeledBox("truck", box), LabeledBox("person", box)]
    truth = [LabeledBox("car", box, 17., .4), LabeledBox("pedestrian", box, 12., .8)]
    report = detection_summary([(detected, truth), ([LabeledBox("unknown", box)], [])])
    assert report["class_agnostic"]["tp"] == 2 and report["class_aware"]["tp"] == 1
    assert report["confusion"]["car"]["truck"] == 1 and report["empty_scene_false_positives"] == 1
    assert report["per_class"]["person"]["recall"] == 1.
    assert canonical_label("van") == "car" and canonical_label("cyclist") == "bicycle"
    assert canonical_label("unsupported") == "unsupported:unsupported"


@pytest.fixture
def manifest():
    root = Path(__file__).resolve().parents[1]
    assets = root / "reports/assets/phase07"
    prior = json.loads((assets / "workstream_b_parity_results.json").read_text(encoding="utf-8"))
    benches = json.loads((assets / "workstream_b_model_benchmarks.json").read_text(encoding="utf-8"))["benchmarks"]
    prereg = yaml.safe_load(promotion.PREREG.read_text(encoding="utf-8"))
    frames = json.loads((promotion.OUTPUT / "preregistered_parity_inputs.json").read_text(encoding="utf-8"))
    ids = list(prereg["model_export_parity_gates"])
    runtime = {"cuda": "12.6", "ort_provider": "CUDAExecutionProvider", "ort_cpu_fallback": False, "trt_provider": "TensorRT"}
    models = {role: {"model_id": model, "source_sha256": "1" * 64, "artifacts": {"onnx": "2" * 64}}
              for role, model in zip(promotion.MODEL_ROLES, ids, strict=True)}
    before = {"schema_version": "7.1.0-backend-promotion", "gate_logic": "phase07-parity-v1",
              "preregistration_sha256": "prereg", "runtime": runtime, "models": models,
              "virtual_seed": 42, "role_support": promotion.SUPPORT, "frames": frames,
              "metrics": {r: prior[r] for r in promotion.MODEL_ROLES},
              "warm_mean_ms": {r: {b["backend"]: b["warm_latency_ms"]["mean"] for b in benches[r] if b["backend"] in promotion.CANDIDATES} for r in promotion.MODEL_ROLES},
              "selections": {r: prior["promotion_decisions"][r]["promoted_backend"] for r in promotion.MODEL_ROLES}}
    before["manifest_sha256"] = sha256(promotion.canonical(before)).hexdigest()
    return before, (frames, prereg, "prereg", runtime, models)


def test_strict_promotion_recovers_historical_choices(manifest):
    approved, context = manifest
    assert promotion.validate(approved, *context) == {"segmentation": "tensorrt_fp16",
                                                      "detection": "pytorch_frozen_baseline", "depth": "tensorrt_fp16"}


@pytest.mark.parametrize("mutation", ["missing_run", "incomplete", "digest", "source", "runtime", "provider", "metric",
                                     "nan", "inf", "pass_flag", "tamper", "dataset"])
def test_strict_promotion_rejects_mutations(manifest, mutation):
    original, context = manifest
    changed = deepcopy(original)
    row = changed["metrics"]["detection"]["onnxruntime_cuda"]
    if mutation == "missing_run":
        changed["frames"] = [r for r in changed["frames"] if r["run"] != "p5_nom_01_straight_follow__glare"]
    elif mutation == "incomplete":
        changed["frames"].pop()
    elif mutation == "digest":
        changed["models"]["depth"]["artifacts"]["onnx"] = "3" * 64
    elif mutation == "source":
        changed["models"]["detection"]["model_id"] = "wrong"
    elif mutation == "runtime":
        changed["runtime"]["cuda"] = "wrong"
    elif mutation == "provider":
        changed["runtime"]["ort_provider"] = "CPUExecutionProvider"
    elif mutation == "metric":
        row["matched_box_mean_iou_vs_baseline"] = 2.
    elif mutation in ("nan", "inf"):
        row["recall_drop_max"] = float(mutation)
    elif mutation == "pass_flag":
        row["all_gates_passed"] = True
    elif mutation == "tamper":
        changed["virtual_seed"] = 43
    elif mutation == "dataset":
        changed["frames"][0]["dataset"] = "comma10k_test"
    if mutation not in ("nan", "inf", "tamper"):
        changed.pop("manifest_sha256")
        changed["manifest_sha256"] = sha256(promotion.canonical(changed)).hexdigest()
    with pytest.raises(ValueError):
        promotion.validate(changed, *context)
