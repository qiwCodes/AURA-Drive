"""Versioned deterministic simulation replay system (Workstream L).

Supports:
- Full versioned (`5.0.0`) JSON / `.json.gz` recordings with embedded SHA-256 payload integrity.
- Strict separation between:
  1. `LIVE_SIMULATION` (active closed-loop simulation)
  2. `RECORDED_SIMULATION_REPLAY` (playback-only inspection of recorded synthetic runs)
  3. `PASSIVE_REAL_WORLD_REPLAY` (passive real-world dataset inspection — NEVER feeds closed-loop control)
- Bit/float deterministic replay comparison ignoring non-deterministic wall-clock latencies.
- Interactive playback cursor (play, pause, seek by step or time, step forward/backward, speed multiplier).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.contracts.simulation import (
    SIMULATION_ONLY_STAMP,
    SIMULATION_SCHEMA_VERSION,
    WorldSnapshot,
)


class ReplayStreamKind(str, Enum):
    LIVE_SIMULATION = "live_simulation"
    RECORDED_SIMULATION_REPLAY = "recorded_simulation_replay"
    PASSIVE_REAL_WORLD_REPLAY = "passive_real_world_replay"


@dataclass(frozen=True)
class SimulationReplayMetadata:
    simulation_run_id: str
    scenario_id: str
    scenario_suite: str
    scenario_category: str
    scenario_manifest: dict[str, Any]
    seed: int
    execution_policy: str
    simulation_mode: str
    config_version: str
    config_sha256: str
    phase04_config_sha256: str
    model_revisions: dict[str, str]
    vehicle_parameters: dict[str, Any]
    primary_lateral_controller: str
    primary_longitudinal_controller: str
    created_utc: str
    stream_kind: str = ReplayStreamKind.RECORDED_SIMULATION_REPLAY.value
    schema_version: str = SIMULATION_SCHEMA_VERSION
    provenance: str = SIMULATION_ONLY_STAMP

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "provenance": self.provenance,
            "stream_kind": self.stream_kind,
            "simulation_run_id": self.simulation_run_id,
            "scenario_id": self.scenario_id,
            "scenario_suite": self.scenario_suite,
            "scenario_category": self.scenario_category,
            "scenario_manifest": self.scenario_manifest,
            "seed": self.seed,
            "execution_policy": self.execution_policy,
            "simulation_mode": self.simulation_mode,
            "config_version": self.config_version,
            "config_sha256": self.config_sha256,
            "phase04_config_sha256": self.phase04_config_sha256,
            "model_revisions": dict(self.model_revisions),
            "vehicle_parameters": dict(self.vehicle_parameters),
            "primary_lateral_controller": self.primary_lateral_controller,
            "primary_longitudinal_controller": self.primary_longitudinal_controller,
            "created_utc": self.created_utc,
        }


@dataclass(frozen=True)
class ReplayFrameRecord:
    step_index: int
    sim_time_sec: float
    wall_time_sec: float
    dt_sec: float
    paused: bool
    outcome: str
    ego_true: dict[str, Any]
    ego_observed: dict[str, Any]
    actors: tuple[dict[str, Any], ...]
    traffic_light_state: str | None
    stop_line_s_m: float | None
    timestamps: dict[str, Any]
    perception_summary: dict[str, Any]
    planning_summary: dict[str, Any]
    control_summary: dict[str, Any]
    events: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "sim_time_sec": self.sim_time_sec,
            "wall_time_sec": self.wall_time_sec,
            "dt_sec": self.dt_sec,
            "paused": self.paused,
            "outcome": self.outcome,
            "ego_true": dict(self.ego_true),
            "ego_observed": dict(self.ego_observed),
            "actors": [dict(a) for a in self.actors],
            "traffic_light_state": self.traffic_light_state,
            "stop_line_s_m": self.stop_line_s_m,
            "timestamps": dict(self.timestamps),
            "perception_summary": dict(self.perception_summary),
            "planning_summary": dict(self.planning_summary),
            "control_summary": dict(self.control_summary),
            "events": [dict(e) for e in self.events],
        }


@dataclass(frozen=True)
class SimulationReplayRecord:
    metadata: SimulationReplayMetadata
    frames: tuple[ReplayFrameRecord, ...]
    outcome: str
    termination_reason: str
    evaluation_summary: dict[str, Any]
    performance_summary: dict[str, Any]
    integrity_sha256: str = ""

    def canonical_payload_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "frames": [f.to_dict() for f in self.frames],
            "outcome": self.outcome,
            "termination_reason": self.termination_reason,
            "evaluation_summary": self.evaluation_summary,
            "performance_summary": self.performance_summary,
        }

    def compute_integrity_sha256(self) -> str:
        raw = json.dumps(self.canonical_payload_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        payload = self.canonical_payload_dict()
        digest = self.integrity_sha256 or self.compute_integrity_sha256()
        payload["integrity_sha256"] = digest
        return payload


class SimulationReplayRecorder:
    """Accumulates per-tick closed-loop frames and seals an immutable versioned replay."""

    def __init__(self, metadata: SimulationReplayMetadata) -> None:
        if metadata.schema_version != SIMULATION_SCHEMA_VERSION:
            raise ValueError(f"Expected schema_version {SIMULATION_SCHEMA_VERSION!r}")
        if metadata.provenance != SIMULATION_ONLY_STAMP:
            raise ValueError(f"Expected provenance {SIMULATION_ONLY_STAMP!r}")
        self.metadata = metadata
        self._frames: list[ReplayFrameRecord] = []

    def record_frame(
        self,
        snapshot: WorldSnapshot,
        *,
        dt_sec: float,
        perception_summary: Mapping[str, Any] | None = None,
        planning_summary: Mapping[str, Any] | None = None,
        control_summary: Mapping[str, Any] | None = None,
        events: Sequence[Mapping[str, Any]] = (),
    ) -> ReplayFrameRecord:
        frame = ReplayFrameRecord(
            step_index=snapshot.step_index,
            sim_time_sec=snapshot.sim_time_sec,
            wall_time_sec=snapshot.wall_time_sec,
            dt_sec=float(dt_sec),
            paused=snapshot.paused,
            outcome=snapshot.outcome.value,
            ego_true=snapshot.ego_true.to_dict(),
            ego_observed=snapshot.ego_observed.to_dict(),
            actors=tuple(a.to_dict() for a in snapshot.actors),
            traffic_light_state=snapshot.traffic_light_state,
            stop_line_s_m=snapshot.stop_line_s_m,
            timestamps=snapshot.timestamps.to_dict(),
            perception_summary=dict(perception_summary or {}),
            planning_summary=dict(planning_summary or {}),
            control_summary=dict(control_summary or {}),
            events=tuple(dict(e) for e in events),
        )
        self._frames.append(frame)
        return frame

    def finalize(
        self,
        *,
        outcome: str,
        termination_reason: str,
        evaluation_summary: Mapping[str, Any] | None = None,
        performance_summary: Mapping[str, Any] | None = None,
    ) -> SimulationReplayRecord:
        unsealed = SimulationReplayRecord(
            metadata=self.metadata,
            frames=tuple(self._frames),
            outcome=str(outcome),
            termination_reason=str(termination_reason),
            evaluation_summary=dict(evaluation_summary or {}),
            performance_summary=dict(performance_summary or {}),
        )
        digest = unsealed.compute_integrity_sha256()
        return SimulationReplayRecord(
            metadata=unsealed.metadata,
            frames=unsealed.frames,
            outcome=unsealed.outcome,
            termination_reason=unsealed.termination_reason,
            evaluation_summary=unsealed.evaluation_summary,
            performance_summary=unsealed.performance_summary,
            integrity_sha256=digest,
        )


def save_replay(path: str | Path, record: SimulationReplayRecord, *, compress: bool | None = None) -> Path:
    """Write a strict-JSON (`allow_nan=False`) integrity-hashed simulation replay file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    use_gz = out_path.suffix == ".gz" if compress is None else bool(compress)
    if use_gz and out_path.suffix != ".gz":
        out_path = out_path.with_suffix(out_path.suffix + ".gz")

    payload = record.to_dict()
    encoded = json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")
    if use_gz:
        with gzip.open(out_path, "wb") as fh:
            fh.write(encoded)
    else:
        out_path.write_bytes(encoded)
    return out_path


def load_replay(path: str | Path, *, verify_integrity: bool = True) -> SimulationReplayRecord:
    """Load and validate a versioned Phase 05 simulation replay file."""
    in_path = Path(path)
    if in_path.suffix == ".gz":
        with gzip.open(in_path, "rb") as fh:
            raw = json.loads(fh.read().decode("utf-8"))
    else:
        raw = json.loads(in_path.read_text(encoding="utf-8"))

    if not isinstance(raw, dict):
        raise ValueError("Replay file root must be a JSON object")

    # Verify raw canonical payload SHA-256 BEFORE any type coercion so string/type tampering fails!
    stored_digest = raw.get("integrity_sha256")
    if verify_integrity:
        if not isinstance(stored_digest, str) or not stored_digest:
            raise ValueError("Replay missing valid integrity_sha256 digest")
        raw_payload = {k: v for k, v in raw.items() if k != "integrity_sha256"}
        raw_canonical = json.dumps(raw_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        raw_computed = hashlib.sha256(raw_canonical).hexdigest()
        if raw_computed != stored_digest:
            raise ValueError(f"Replay integrity SHA-256 mismatch: stored={stored_digest!r}, computed={raw_computed!r}")

    meta_raw = raw.get("metadata")
    if not isinstance(meta_raw, dict):
        raise ValueError("Replay missing metadata object")
    if meta_raw.get("schema_version") != SIMULATION_SCHEMA_VERSION:
        raise ValueError(f"Unsupported replay schema_version: {meta_raw.get('schema_version')!r}")
    if meta_raw.get("provenance") != SIMULATION_ONLY_STAMP:
        raise ValueError(f"Invalid replay provenance: {meta_raw.get('provenance')!r}")

    def _req_int(obj: Mapping[str, Any], key: str) -> int:
        val = obj.get(key)
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"Replay field {key!r} must be an int, got {type(val).__name__}")
        return val

    def _req_num(obj: Mapping[str, Any], key: str) -> float:
        val = obj.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Replay field {key!r} must be a finite number, got {type(val).__name__}")
        return float(val)

    def _req_str(obj: Mapping[str, Any], key: str) -> str:
        val = obj.get(key)
        if not isinstance(val, str):
            raise ValueError(f"Replay field {key!r} must be a str, got {type(val).__name__}")
        return val

    def _req_bool(obj: Mapping[str, Any], key: str) -> bool:
        val = obj.get(key)
        if not isinstance(val, bool):
            raise ValueError(f"Replay field {key!r} must be a bool, got {type(val).__name__}")
        return val

    from dataclasses import fields as _dc_fields
    from src.contracts.simulation import (
        ComponentTimestampRecord,
        ObservedEgoState,
        SimActorSnapshot,
        SimVehicleState,
        VehicleParameters,
    )

    def _validate_contract_dict(obj: Any, contract_cls: type[Any], ctx: str) -> dict[str, Any]:
        if not isinstance(obj, dict):
            raise ValueError(f"Replay field {ctx!r} must be a JSON object, got {type(obj).__name__}")
        expected_keys = {fld.name for fld in _dc_fields(contract_cls)}
        actual_keys = set(obj.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(f"Replay field {ctx!r} key mismatch: missing={missing}, extra={extra}")
        try:
            contract_cls(**obj)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid replay schema in {ctx}: {exc}") from exc
        return dict(obj)

    vp_clean = _validate_contract_dict(meta_raw.get("vehicle_parameters"), VehicleParameters, "metadata.vehicle_parameters")
    metadata = SimulationReplayMetadata(
        simulation_run_id=_req_str(meta_raw, "simulation_run_id"),
        scenario_id=_req_str(meta_raw, "scenario_id"),
        scenario_suite=_req_str(meta_raw, "scenario_suite"),
        scenario_category=_req_str(meta_raw, "scenario_category"),
        scenario_manifest=dict(meta_raw["scenario_manifest"]),
        seed=_req_int(meta_raw, "seed"),
        execution_policy=_req_str(meta_raw, "execution_policy"),
        simulation_mode=_req_str(meta_raw, "simulation_mode"),
        config_version=_req_str(meta_raw, "config_version"),
        config_sha256=_req_str(meta_raw, "config_sha256"),
        phase04_config_sha256=_req_str(meta_raw, "phase04_config_sha256"),
        model_revisions={str(k): str(v) for k, v in dict(meta_raw.get("model_revisions", {})).items()},
        vehicle_parameters=vp_clean,
        primary_lateral_controller=_req_str(meta_raw, "primary_lateral_controller"),
        primary_longitudinal_controller=_req_str(meta_raw, "primary_longitudinal_controller"),
        created_utc=_req_str(meta_raw, "created_utc"),
        stream_kind=_req_str(meta_raw, "stream_kind") if "stream_kind" in meta_raw else ReplayStreamKind.RECORDED_SIMULATION_REPLAY.value,
        schema_version=_req_str(meta_raw, "schema_version"),
        provenance=_req_str(meta_raw, "provenance"),
    )

    raw_frames = raw.get("frames")
    if not isinstance(raw_frames, list):
        raise ValueError("Replay field 'frames' must be a list")
    frames_list: list[ReplayFrameRecord] = []
    for idx, f in enumerate(raw_frames):
        if not isinstance(f, dict):
            raise ValueError("Replay frame must be an object")
        sl = f.get("stop_line_s_m")
        if sl is not None and (isinstance(sl, bool) or not isinstance(sl, (int, float)) or not math.isfinite(float(sl))):
            raise ValueError("Replay stop_line_s_m must be None or a finite number")
        ego_true_clean = _validate_contract_dict(f.get("ego_true"), SimVehicleState, f"frames[{idx}].ego_true")
        ego_obs_clean = _validate_contract_dict(f.get("ego_observed"), ObservedEgoState, f"frames[{idx}].ego_observed")
        raw_actors = f.get("actors", [])
        if not isinstance(raw_actors, list):
            raise ValueError(f"Replay field frames[{idx}].actors must be a list")
        actors_clean = tuple(
            _validate_contract_dict(a, SimActorSnapshot, f"frames[{idx}].actors[{a_i}]")
            for a_i, a in enumerate(raw_actors)
        )
        ts_clean = _validate_contract_dict(f.get("timestamps"), ComponentTimestampRecord, f"frames[{idx}].timestamps")
        frames_list.append(
            ReplayFrameRecord(
                step_index=_req_int(f, "step_index"),
                sim_time_sec=_req_num(f, "sim_time_sec"),
                wall_time_sec=_req_num(f, "wall_time_sec"),
                dt_sec=_req_num(f, "dt_sec"),
                paused=_req_bool(f, "paused"),
                outcome=_req_str(f, "outcome"),
                ego_true=ego_true_clean,
                ego_observed=ego_obs_clean,
                actors=actors_clean,
                traffic_light_state=f.get("traffic_light_state"),
                stop_line_s_m=float(sl) if sl is not None else None,
                timestamps=ts_clean,
                perception_summary=dict(f.get("perception_summary", {})),
                planning_summary=dict(f.get("planning_summary", {})),
                control_summary=dict(f.get("control_summary", {})),
                events=tuple(dict(e) for e in f.get("events", [])),
            )
        )

    record = SimulationReplayRecord(
        metadata=metadata,
        frames=tuple(frames_list),
        outcome=_req_str(raw, "outcome"),
        termination_reason=_req_str(raw, "termination_reason"),
        evaluation_summary=dict(raw.get("evaluation_summary", {})),
        performance_summary=dict(raw.get("performance_summary", {})),
        integrity_sha256=str(stored_digest or ""),
    )
    if verify_integrity:
        computed = record.compute_integrity_sha256()
        if not stored_digest or stored_digest != computed:
            raise ValueError(f"Replay integrity SHA-256 mismatch: stored={stored_digest!r}, computed={computed!r}")
    return record


@dataclass(frozen=True)
class ReplayDeterminismReport:
    exact_match: bool
    frames_compared: int
    max_ego_pos_diff_m: float
    max_ego_yaw_diff_rad: float
    max_ego_speed_diff_mps: float
    max_control_diff: float
    outcome_match: bool
    mismatches: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "exact_match": self.exact_match,
            "frames_compared": self.frames_compared,
            "max_ego_pos_diff_m": self.max_ego_pos_diff_m,
            "max_ego_yaw_diff_rad": self.max_ego_yaw_diff_rad,
            "max_ego_speed_diff_mps": self.max_ego_speed_diff_mps,
            "max_control_diff": self.max_control_diff,
            "outcome_match": self.outcome_match,
            "mismatches": list(self.mismatches),
        }


def verify_replay_determinism(
    record_a: SimulationReplayRecord,
    record_b: SimulationReplayRecord,
    *,
    atol: float = 1e-9,
) -> ReplayDeterminismReport:
    """Compare two deterministic simulation runs ignoring wall-clock latency & UTC timestamps."""
    mismatches: list[str] = []
    if len(record_a.frames) != len(record_b.frames):
        mismatches.append(f"frame_count_mismatch: {len(record_a.frames)} vs {len(record_b.frames)}")
    outcome_match = (record_a.outcome == record_b.outcome) and (record_a.termination_reason == record_b.termination_reason)
    if not outcome_match:
        mismatches.append(
            f"outcome_mismatch: ({record_a.outcome}, {record_a.termination_reason}) vs "
            f"({record_b.outcome}, {record_b.termination_reason})"
        )

    n = min(len(record_a.frames), len(record_b.frames))
    max_pos = 0.0
    max_yaw = 0.0
    max_spd = 0.0
    max_ctrl = 0.0

    for i in range(n):
        fa = record_a.frames[i]
        fb = record_b.frames[i]
        if fa.step_index != fb.step_index or abs(fa.sim_time_sec - fb.sim_time_sec) > atol:
            mismatches.append(f"frame {i}: clock mismatch ({fa.step_index}/{fa.sim_time_sec} vs {fb.step_index}/{fb.sim_time_sec})")
            break
        ea, eb = fa.ego_true, fb.ego_true
        pos_diff = math.hypot(float(ea["x_m"]) - float(eb["x_m"]), float(ea["y_m"]) - float(eb["y_m"]))
        yaw_diff = abs(float(ea["yaw_rad"]) - float(eb["yaw_rad"]))
        spd_diff = abs(float(ea["speed_mps"]) - float(eb["speed_mps"]))
        max_pos = max(max_pos, pos_diff)
        max_yaw = max(max_yaw, yaw_diff)
        max_spd = max(max_spd, spd_diff)
        if pos_diff > atol or yaw_diff > atol or spd_diff > atol:
            mismatches.append(f"frame {i}: ego diff pos={pos_diff:.3e}, yaw={yaw_diff:.3e}, spd={spd_diff:.3e}")

        for ck in ("target_accel_mps2", "target_steering_rad"):
            if ck in fa.control_summary and ck in fb.control_summary:
                cd = abs(float(fa.control_summary[ck]) - float(fb.control_summary[ck]))
                max_ctrl = max(max_ctrl, cd)
                if cd > atol:
                    mismatches.append(f"frame {i}: control {ck} diff={cd:.3e}")

        if fa.planning_summary.get("selected_candidate_id") != fb.planning_summary.get("selected_candidate_id"):
            mismatches.append(
                f"frame {i}: planner selected_candidate_id mismatch "
                f"({fa.planning_summary.get('selected_candidate_id')} vs {fb.planning_summary.get('selected_candidate_id')})"
            )

    exact = (len(mismatches) == 0) and outcome_match and (len(record_a.frames) == len(record_b.frames))
    return ReplayDeterminismReport(
        exact_match=exact,
        frames_compared=n,
        max_ego_pos_diff_m=max_pos,
        max_ego_yaw_diff_rad=max_yaw,
        max_ego_speed_diff_mps=max_spd,
        max_control_diff=max_ctrl,
        outcome_match=outcome_match,
        mismatches=tuple(mismatches[:20]),
    )


class ReplayPlaybackSession:
    """Playback controller for recorded synthetic simulation replays (strictly read-only, no actuation)."""

    def __init__(
        self,
        record: SimulationReplayRecord,
        *,
        stream_kind: ReplayStreamKind = ReplayStreamKind.RECORDED_SIMULATION_REPLAY,
    ) -> None:
        if stream_kind is ReplayStreamKind.LIVE_SIMULATION:
            raise ValueError("ReplayPlaybackSession cannot be labeled LIVE_SIMULATION")
        if not record.frames:
            raise ValueError("Cannot open ReplayPlaybackSession on an empty replay")
        self.record = record
        self.stream_kind = stream_kind
        self._cursor = 0
        self._playing = False
        self._speed_multiplier = 1.0

    @staticmethod
    def is_closed_loop_control_allowed() -> bool:
        """Recorded replays and passive real-world streams MUST NEVER drive closed-loop control."""
        return False

    def assert_not_for_closed_loop_control(self) -> None:
        raise RuntimeError(
            f"Stream kind {self.stream_kind.value!r} is strictly read-only inspection and CANNOT drive closed-loop simulation control."
        )

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def frame_count(self) -> int:
        return len(self.record.frames)

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def speed_multiplier(self) -> float:
        return self._speed_multiplier

    def set_speed_multiplier(self, multiplier: float) -> None:
        if not math.isfinite(multiplier) or multiplier <= 0.0:
            raise ValueError("speed_multiplier must be finite and positive")
        self._speed_multiplier = float(multiplier)

    def current_frame(self) -> ReplayFrameRecord:
        return self.record.frames[self._cursor]

    def play(self) -> None:
        self._playing = True

    def pause(self) -> None:
        self._playing = False

    def reset(self) -> ReplayFrameRecord:
        self._cursor = 0
        self._playing = False
        return self.current_frame()

    def step_forward(self, steps: int = 1) -> ReplayFrameRecord:
        self._cursor = min(self.frame_count - 1, max(0, self._cursor + int(steps)))
        return self.current_frame()

    def step_backward(self, steps: int = 1) -> ReplayFrameRecord:
        return self.step_forward(-int(steps))

    def seek_step(self, index: int) -> ReplayFrameRecord:
        self._cursor = min(self.frame_count - 1, max(0, int(index)))
        return self.current_frame()

    def seek_time(self, sim_time_sec: float) -> ReplayFrameRecord:
        best_idx = 0
        best_err = float("inf")
        for i, frame in enumerate(self.record.frames):
            err = abs(frame.sim_time_sec - sim_time_sec)
            if err < best_err:
                best_err = err
                best_idx = i
        self._cursor = best_idx
        return self.current_frame()

    @staticmethod
    def utc_now_iso() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
