"""Local registry of measured runs and references to verified Phase 05 archives."""

from __future__ import annotations

from contextlib import closing
import csv
from datetime import UTC, datetime
from hashlib import sha256
from io import StringIO
from itertools import pairwise
import json
import logging
from math import dist, sqrt
from pathlib import Path
import sqlite3
import subprocess
from typing import TYPE_CHECKING

from simulation.evaluator.independent_evaluator import EVALUATOR_VERSION, _point_to_segment_dist_sq
from src.evaluation.maneuver_acceptance import evaluate_maneuver_aware_acceptance

from backend.config import PROJECT_ROOT
from backend.contracts import Compatibility, CompatibilityDifference, ExperimentCompareResponse, ExperimentRecord
from backend.presentation import utc_now
from backend.security import ApiError, safe_path

if TYPE_CHECKING:
    from simulation.replay.recorder import SimulationReplayRecord
    from backend.adapters.simulator_adapter import ResearchSimulatorAdapter

_LOG = logging.getLogger(__name__)
_COLUMNS = tuple(ExperimentRecord.model_fields)
_INTEGER = {"seed", "collision_count", "deadline_misses", "maneuver_acceptance_v6_passed", "is_experimental_manifest"}
_REAL = {"min_clearance_m", "progress_m", "cte_rmse_m", "speed_rmse_mps", "planner_p95_ms", "rtf"}
_COLUMN_DEFS = ", ".join(
    f"{name} {'TEXT PRIMARY KEY' if name == 'experiment_id' else 'INTEGER' if name in _INTEGER else 'REAL' if name in _REAL else 'TEXT'}"
    for name in _COLUMNS
)
_INSERT = f"INSERT INTO experiments ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' for _ in _COLUMNS)})"
_ARCHIVES = {
    "phase05_eval_results.json", "neural_camera_eval_results.json", "phase05_oracle_eval.json",
    "phase05_heldout_eval.json", "phase05_perception_eval.json", "phase05_neural_camera_eval.json",
}
_COMPATIBILITY_FIELDS = {
    "scenario_id": "scenario", "simulation_mode": "perception mode", "execution_policy": "execution policy",
    "hardware_profile": "hardware profile", "config_sha256": "simulator configuration digest",
    "phase04_config_sha256": "planner configuration digest", "lateral_controller": "lateral controller",
    "longitudinal_controller": "longitudinal controller", "source": "record source", "protocol": "evaluation protocol",
    "experimental_manifest_id": "experimental scenario manifest", "seed": "seed",
}
_PHASE07_ARCHIVE = "workstream_d_temporal_road_memory.json"
_PHASE07R_ARCHIVE = "executed_occupancy_evaluation.json"
_ROUTE_EXPORT_FIELDS = ("progress_ratio", "progress_ratio_criterion_met", "phase07_progress_criterion_met",
                        "absolute_progress_criterion_met", "speed_rmse_criterion_met", "frozen_evaluator_passed",
                        "physical_standstill", "expected_outcome", "expected_outcome_match",
                        "unknown_space_evaluation_status")


class ExperimentRegistry:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.git_commit: str | None = None
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=3.0)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self, artifact_dir: Path, reconciliation: dict) -> None:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as connection, connection:
                connection.execute(f"CREATE TABLE IF NOT EXISTS experiments ({_COLUMN_DEFS})")
                connection.execute("CREATE INDEX IF NOT EXISTS experiments_scenario_mode ON experiments (scenario_id, simulation_mode)")
                connection.executemany(f"{_INSERT} ON CONFLICT(experiment_id) DO NOTHING",
                                       (self._values(row) for row in self._archived_rows(artifact_dir, reconciliation)))
                connection.executemany(f"{_INSERT} ON CONFLICT(experiment_id) DO NOTHING",
                                       (self._values(row) for row in self._phase07_rows(artifact_dir.with_name("phase07"))))
                connection.executemany(f"{_INSERT} ON CONFLICT(experiment_id) DO NOTHING",
                                       (self._values(row) for row in self._phase07_rows(artifact_dir.with_name("phase07r"), corrected=True)))
            self._initialized = True
        except (OSError, ValueError, sqlite3.Error):
            _LOG.exception("Could not initialize the experiment registry")
        try:
            self.git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                                      stderr=subprocess.DEVNULL, text=True, timeout=2).strip() or None
        except (OSError, subprocess.SubprocessError):
            self.git_commit = None

    def healthy(self) -> bool:
        if not self._initialized:
            return False
        try:
            with closing(self._connect()) as connection:
                connection.execute("SELECT experiment_id FROM experiments LIMIT 1")
            return True
        except sqlite3.Error:
            return False

    def _require_initialized(self) -> None:
        if not self._initialized:
            raise ApiError(503, "EXPERIMENT_DB_UNAVAILABLE", "The local experiment registry is unavailable.")

    @staticmethod
    def _values(row: ExperimentRecord) -> tuple:
        values = row.model_dump()
        values["metrics_json"] = json.dumps(values["metrics_json"], allow_nan=False)
        return tuple(values[name] for name in _COLUMNS)

    @staticmethod
    def _decode(row: sqlite3.Row) -> ExperimentRecord:
        return ExperimentRecord(**{**dict(row), "metrics_json": json.loads(row["metrics_json"])})

    def _archived_rows(self, directory: Path, ledger: dict):
        provenance = ledger.get("f01_provenance", {})
        artifact_date = provenance.get("final_r516_commit_date")
        indexed_utc = datetime.fromisoformat(artifact_date).astimezone(UTC).isoformat() if artifact_date else None
        for artifact in provenance.get("phase05_artifact_provenance", []):
            relative = artifact["artifact"]
            filename = Path(relative).name
            if filename not in _ARCHIVES:
                continue
            try:
                raw = safe_path(directory, filename).read_bytes()
                if sha256(raw).hexdigest() != artifact["sha256"]:
                    _LOG.warning("Ignoring archive with a reconciliation digest mismatch: %s", relative)
                    continue
                document = json.loads(raw)
            except (OSError, ValueError, ApiError):
                _LOG.warning("Could not read verified evaluation archive %s", relative)
                continue
            groups = {"scenarios": document["scenarios"]} if "scenarios" in document else {
                name: value["scenarios"] for name, value in document.items()
                if isinstance(value, dict) and "summary" in value and "scenarios" in value
            }
            integrity = document.get("frozen_integrity", {})
            for group, rows in groups.items():
                for index, row in enumerate(rows):
                    key = f"{relative}#{group}/{index}"
                    is_baseline = filename == "phase05_eval_results.json"
                    yield ExperimentRecord(
                        experiment_id="p05_" + sha256(key.encode()).hexdigest()[:24],
                        created_utc=row.get("created_utc") or document.get("created_utc") or indexed_utc,
                        source="phase05_archived_eval", scenario_id=row["scenario_id"], suite=row.get("suite"),
                        category=row.get("category"), simulation_mode=row["simulation_mode"], seed=row.get("seed"),
                        execution_policy=row.get("execution_policy", "deterministic_sim_time" if is_baseline else None),
                        lateral_controller=row.get("lateral_controller", "stanley" if is_baseline else None),
                        longitudinal_controller=row.get("longitudinal_controller", "pid" if is_baseline else None),
                        config_sha256=integrity.get("phase05_config_sha256_before"),
                        phase04_config_sha256=integrity.get("phase04_config_sha256"), hardware_profile=document.get("gpu_name"),
                        git_commit=artifact.get("recorded_git_head") or provenance.get("final_r516_phase05_commit"),
                        artifact_path=relative, metrics_json={"archive_reference": key, "artifact_sha256": artifact["sha256"],
                            "protocol": document.get("evaluator_version"), "archive_group": group,
                            "timestamp_source": "evaluation" if row.get("created_utc") or document.get("created_utc") else "archive_commit"},
                        **_evaluation_fields(row),
                    )

    def _phase07_rows(self, directory: Path, *, corrected: bool = False) -> list[ExperimentRecord]:
        try:
            filename = _PHASE07R_ARCHIVE if corrected else _PHASE07_ARCHIVE
            raw = safe_path(directory, filename).read_bytes()
            archive = json.loads(raw)
            json.dumps(archive, allow_nan=False)
            schema = "7.1.0-executed-occupancy" if corrected else "7.0.0-workstream-d-temporal-memory"
            if archive["schema_version"] != schema:
                raise ValueError("Unsupported Phase 07 ablation schema")
            digest = sha256(raw).hexdigest()
            semantic = spatial = {}
            sidecar_digests = {}
            if corrected:
                for name in ("class_aware_evaluation.json", "localization_evaluation.json"):
                    try:
                        content = safe_path(directory, name).read_bytes()
                        extra = json.loads(content)
                        json.dumps(extra, allow_nan=False)
                    except (OSError, ValueError, TypeError, ApiError):
                        continue
                    sidecar_digests[name] = sha256(content).hexdigest()
                    if name.startswith("class_aware"):
                        semantic = extra.get("profiles", {})
                    else:
                        spatial = extra.get("methods", {})
            rows = []
            for profile, runs in archive["profiles" if corrected else "per_profile_scenarios"].items():
                for index, run in enumerate(runs):
                    comparison_digest = sha256(json.dumps([digest, sidecar_digests], sort_keys=True).encode()).hexdigest() if corrected else digest
                    key = f"{comparison_digest}/{profile}/{index}"
                    rows.append(ExperimentRecord(
                        experiment_id="p07_" + sha256(key.encode()).hexdigest()[:24],
                        created_utc=archive["generated_utc"], source="phase07r_archived_eval" if corrected else "phase07_archived_eval",
                        scenario_id=run["scenario_tag"], suite="neural_ablation", simulation_mode="sim_neural_camera",
                        seed=run["seed"], execution_policy=archive.get("execution_policy"),
                        lateral_controller="stanley", longitudinal_controller="pid",
                        config_sha256=archive.get("config_sha256", {}).get("simulation"),
                        phase04_config_sha256=archive.get("config_sha256", {}).get("planner"),
                        hardware_profile=archive.get("gpu_name"), artifact_path=f"reports/assets/{directory.name}/{filename}",
                        outcome=run["evaluator_outcome"], collision_count=run["collision_count"],
                        min_clearance_m=run["min_clearance_m"], progress_m=run["total_progress_m"],
                        cte_rmse_m=run["cte_rmse_m"], speed_rmse_mps=run["speed_rmse_mps"], rtf=run["rtf"],
                        metrics_json={"protocol": archive["evaluator_version"], "artifact_sha256": digest,
                                      "profile": profile, "profile_provenance": archive.get("profile_provenance", {}).get(profile),
                                      "evaluation": run, **({
                                          "semantic_evaluation": semantic.get(profile, {}).get(run["scenario_tag"], {}).get("processed"),
                                          "localization_support": spatial.get("rear_face_center_compensated_temporal") if profile.startswith("D2") else None,
                                          "model_selection_sha256": archive.get("model_selection_sha256"),
                                          "comparison_evidence_sha256": comparison_digest,
                                          "sidecar_sha256": sidecar_digests,
                                      } if corrected else {})},
                    ))
            return rows
        except FileNotFoundError:
            return []
        except (OSError, ValueError, TypeError, KeyError, AttributeError, ApiError):
            _LOG.warning("Ignoring invalid Phase 07 ablation archive", exc_info=True)
            return []

    def list(self, *, scenario_id=None, mode=None, suite=None, outcome=None, source=None,
             limit: int | None = 100) -> tuple[int, list[ExperimentRecord]]:
        self._require_initialized()
        filters = {"scenario_id": scenario_id, "simulation_mode": mode, "suite": suite, "outcome": outcome, "source": source}
        selected = {key: value for key, value in filters.items() if value is not None}
        where = " WHERE " + " AND ".join(f"{key} = ?" for key in selected) if selected else ""
        args = tuple(selected.values())
        query = f"SELECT * FROM experiments{where} ORDER BY created_utc DESC, experiment_id"
        with closing(self._connect()) as connection:
            total = connection.execute(f"SELECT COUNT(*) FROM experiments{where}", args).fetchone()[0]
            if limit is not None:
                query += " LIMIT ?"
                args += (limit,)
            records = [self._decode(row) for row in connection.execute(query, args)]
        return total, records

    def get(self, experiment_id: str) -> ExperimentRecord:
        self._require_initialized()
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)).fetchone()
        if row is None:
            raise ApiError(404, "EXPERIMENT_NOT_FOUND", "No experiment has that ID.")
        return self._decode(row)

    def record_live(self, adapter: "ResearchSimulatorAdapter", hardware_profile: str, *, notes: str | None = None,
                    replay_id: str | None = None, record: "SimulationReplayRecord | None" = None) -> ExperimentRecord:
        self._require_initialized()
        sim = adapter.sim
        completed = sim.is_finished
        experiment_id = f"run_{sim.simulation_run_id}" if completed else f"run_{sim.simulation_run_id}_step_{sim.step_index}"
        try:
            previous = self.get(experiment_id)
        except ApiError as exc:
            if exc.status != 404:
                raise
        else:
            if notes is not None or replay_id is not None:
                with closing(self._connect()) as connection, connection:
                    connection.execute("UPDATE experiments SET notes=coalesce(?, notes), replay_id=coalesce(?, replay_id) WHERE experiment_id=?",
                                       (notes, replay_id, experiment_id))
                return self.get(experiment_id)
            return previous

        metadata = sim._recorder.metadata
        frame = adapter.frame().record
        evaluation = sim._evaluation
        if evaluation is None:
            reason = "simulator_paused" if sim.backend.clock.is_paused else "snapshot_export"
            metrics = record.evaluation_summary if record is not None else sim._evaluate(sim._thresholds, terminal_reason=reason).to_dict()
        else:
            metrics = evaluation.to_dict()
        if sim.phase07r_evaluation and "phase07r" not in metrics:
            from simulation.evaluator.phase07r import route_metrics, summarize_occupancy

            occupancy = summarize_occupancy(sim._ticks)
            metrics["phase07r"] = {"executed_occupancy": occupancy,
                                   "route_metrics": route_metrics(evaluation, sim.scenario, sim._thresholds, occupancy)
                                   if evaluation is not None else None}
        verdict = None
        if evaluation is not None:
            verdict = evaluate_maneuver_aware_acceptance(evaluation, sim.scenario, sim.road,
                                                       ego_width_m=sim.vehicle_parameters.width_m)
            if verdict.geometry_audit.corridor_intruding_actor_ids:
                tracking, recovered = _bypass_evidence(sim, verdict.geometry_audit.corridor_intruding_actor_ids)
                verdict = evaluate_maneuver_aware_acceptance(evaluation, sim.scenario, sim.road,
                                                           planned_tracking_ctes_m=tracking, post_bypass_centerline_ds_m=recovered,
                                                           ego_width_m=sim.vehicle_parameters.width_m)
        row = ExperimentRecord(
            experiment_id=experiment_id, created_utc=utc_now(), source="phase06_live",
            scenario_id=metadata.scenario_id, suite=metadata.scenario_suite, category=metadata.scenario_category,
            simulation_mode=metadata.simulation_mode, execution_policy=metadata.execution_policy, seed=metadata.seed,
            lateral_controller=metadata.primary_lateral_controller, longitudinal_controller=metadata.primary_longitudinal_controller,
            is_experimental_manifest=adapter.experimental_manifest_id is not None,
            experimental_manifest_id=adapter.experimental_manifest_id, config_sha256=metadata.config_sha256,
            phase04_config_sha256=metadata.phase04_config_sha256, hardware_profile=hardware_profile, git_commit=self.git_commit,
            rtf=frame.sim_time_sec / frame.wall_time_sec if frame.wall_time_sec > 0 else None,
            maneuver_acceptance_v6_passed=verdict.passed if verdict else None,
            maneuver_acceptance_v6_verdict=("passed" if verdict.passed else "failed") if verdict else None,
            replay_id=replay_id, notes=notes,
            metrics_json={"protocol": verdict.protocol_version if verdict else f"{EVALUATOR_VERSION}/live_snapshot",
                          "evaluation": metrics, "maneuver_acceptance_v6": verdict.to_dict() if verdict else None},
            **_evaluation_fields(metrics),
        )
        with closing(self._connect()) as connection, connection:
            connection.execute(f"{_INSERT} ON CONFLICT(experiment_id) DO NOTHING", self._values(row))
        return self.get(experiment_id)

    def compare(self, experiment_ids: list[str]) -> ExperimentCompareResponse:
        records = [self.get(experiment_id) for experiment_id in experiment_ids]
        differences = []
        for field, label in _COMPATIBILITY_FIELDS.items():
            values = [record.metrics_json.get(field) if field == "protocol" else getattr(record, field) for record in records]
            unknown = None in values and field != "experimental_manifest_id"
            if unknown or len(set(values)) > 1:
                explanation = (f"Direct comparison cannot be verified because the {label} is missing on at least one run."
                               if unknown else f"The runs used different {label} values, so the measured results are not directly comparable.")
                differences.append(CompatibilityDifference(field=field, severity="warning", values=values, explanation=explanation))
        if all(record.source in ("phase07_archived_eval", "phase07r_archived_eval") for record in records):
            values = [record.metrics_json.get("comparison_evidence_sha256", record.metrics_json.get("artifact_sha256"))
                      for record in records]
            if None in values or len(set(values)) > 1:
                differences.append(CompatibilityDifference(
                    field="artifact_sha256", severity="warning", values=values,
                    explanation="Matched Phase 07 profiles require runs from the same evaluation archive.",
                ))
        return ExperimentCompareResponse(experiments=records, compatibility=Compatibility(
            is_directly_comparable=not differences, warning_count=len(differences), differences=differences,
        ))

    def export(self, format: str) -> str:
        _, rows = self.list(limit=None)
        records = [row.model_dump(mode="json") for row in rows]
        if format == "json":
            return json.dumps(records, allow_nan=False, ensure_ascii=False)
        stream = StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=(*_COLUMNS, *_ROUTE_EXPORT_FIELDS))
        writer.writeheader()
        for row in records:
            evidence = row["metrics_json"].get("evaluation") or {}
            versioned = evidence.get("route_metrics") or (evidence.get("phase07r") or {}).get("route_metrics") or {}
            row.update({key: versioned.get(key) for key in _ROUTE_EXPORT_FIELDS})
            row["metrics_json"] = json.dumps(row["metrics_json"], allow_nan=False, ensure_ascii=False)
            writer.writerow({key: _csv_value(value) for key, value in row.items()})
        return stream.getvalue()


def _csv_value(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _evaluation_fields(metrics: dict) -> dict:
    misses = [metrics[key] for key in ("planning_deadline_miss_count", "controller_deadline_miss_count") if key in metrics]
    return {"outcome": metrics["outcome"], "termination_reason": metrics.get("termination_reason"),
            "collision_count": metrics.get("collision_count"), "min_clearance_m": metrics.get("min_clearance_m"),
            "progress_m": metrics.get("progress_m"), "cte_rmse_m": metrics.get("cross_track_rmse_m"),
            "speed_rmse_mps": metrics.get("speed_rmse_mps"), "planner_p95_ms": metrics.get("planning_latency_p95_ms"),
            "deadline_misses": sum(misses) if misses else None}


def _bypass_evidence(sim, actor_ids: tuple[str, ...]) -> tuple[list[float], list[float]]:
    # F-02 measures recovery after a 25 m settling window beyond the obstructing footprint.
    threshold_s = max(sim.road.world_to_frenet(state.x_m, state.y_m)[0] + 0.5 * state.length_m
                      for state in sim._actor_states(0.0) if state.actor_id in actor_ids) + 25.0
    tracking, recovered = [], []
    for frame in sim._recorder._frames:
        ego = frame.ego_true
        points = frame.planning_summary["selected_trajectory_xy"]
        xy = (ego["x_m"], ego["y_m"])
        if len(points) >= 2:
            tracking.append(sqrt(min(_point_to_segment_dist_sq(*xy, *a, *b) for a, b in pairwise(points))))
        elif points:
            tracking.append(dist(xy, points[0]))
        s, d, _, _ = sim.road.world_to_frenet(ego["x_m"], ego["y_m"])
        if s >= threshold_s:
            recovered.append(d)
    return tracking, recovered
