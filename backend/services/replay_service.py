"""Verified on-disk replay storage and read-only playback presentation."""

from bisect import bisect_left, bisect_right
from collections import OrderedDict
from datetime import UTC, datetime
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import uuid4

from simulation.actors.traffic import ActorKinematics, TrafficActorSpec
from simulation.replay.recorder import ReplayPlaybackSession, ReplayStreamKind, SimulationReplayRecord, load_replay, save_replay
from simulation.sensors.virtual_camera import PerspectiveVirtualCamera
from simulation.world.road import SyntheticRoadWorld

from backend.adapters.simulator_adapter import PNG_CACHE_CAPACITY
from backend.contracts import ReplayCatalogItem, ReplayControlRequest
from backend.presentation import encode_png, label_image, preview_road, unavailable_frame
from backend.scenarios import ManifestRoad
from backend.security import ApiError, safe_path, safe_relative_parts

_REPLAY_KINDS = {ReplayStreamKind.RECORDED_SIMULATION_REPLAY, ReplayStreamKind.PASSIVE_REAL_WORLD_REPLAY}
_EXTENSIONS = (".json", ".json.gz")


class ReplayService:
    def __init__(self, directories: tuple[tuple[str, Path], ...]) -> None:
        self.directories = dict(directories)
        self._cache: dict[str, tuple[tuple[int, int, int], ReplayCatalogItem]] = {}
        self._lock = Lock()

    def _root(self, name: str) -> Path:
        root = self.directories[name].absolute()
        if root.resolve() != root:
            raise ApiError(422, "INVALID_PATH", "The configured replay directory must resolve to its declared location.")
        return root

    def _path(self, replay_id: str) -> Path:
        parts = safe_relative_parts(replay_id)
        if len(parts) < 2 or parts[0] not in self.directories or not parts[-1].endswith(_EXTENSIONS):
            raise ApiError(422, "INVALID_PATH", "A replay ID must name a JSON replay in an allowed directory.")
        return safe_path(self._root(parts[0]), "/".join(parts[1:]))

    @staticmethod
    def _read(path: Path) -> SimulationReplayRecord:
        if not path.is_file():
            raise ApiError(404, "REPLAY_NOT_FOUND", "The requested replay does not exist.")
        try:
            record = load_replay(path, verify_integrity=True)
            if record.metadata.stream_kind not in _REPLAY_KINDS:
                raise ValueError("Replay stream kind is outside the read-only boundary.")
            if not record.frames or record.frames[0].step_index < 0 or record.frames[0].sim_time_sec < 0:
                raise ValueError("Replay must have a valid initial frame.")
            if any(b.step_index <= a.step_index or b.sim_time_sec <= a.sim_time_sec
                   for a, b in zip(record.frames, record.frames[1:])):
                raise ValueError("Replay steps and timestamps must increase strictly.")
        except (OSError, EOFError, ValueError, TypeError, LookupError, OverflowError, RecursionError) as exc:
            raise ApiError(422, "REPLAY_INTEGRITY_FAILED", "The replay failed SHA-256 or schema verification.") from exc
        return record

    def load(self, replay_id: str) -> "ReplayTimeline":
        record = self._read(self._path(replay_id))
        return ReplayTimeline(replay_id, record)

    @staticmethod
    def validate_filename(filename: str | None) -> None:
        if filename is not None and (len(safe_relative_parts(filename)) != 1 or len(filename) > 190):
            raise ApiError(422, "INVALID_PATH", "Replay save requires a single safe filename up to 190 characters.")

    def list(self) -> list[ReplayCatalogItem]:
        rows = []
        with self._lock:
            seen = set()
            for alias in self.directories:
                try:
                    root = self._root(alias)
                    paths = sorted(root.iterdir()) if root.is_dir() else []
                except (OSError, ApiError):
                    continue
                for path in paths:
                    if not path.name.endswith(_EXTENSIONS):
                        continue
                    replay_id = f"{alias}/{path.name}"
                    try:
                        target = self._path(replay_id)
                        if not target.is_file():
                            continue
                        stat = target.stat()
                    except (OSError, ApiError):
                        continue
                    seen.add(replay_id)
                    signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                    cached = self._cache.get(replay_id)
                    if cached is not None and cached[0] == signature:
                        rows.append(cached[1])
                        continue
                    base = dict(replay_id=replay_id, filename=path.name, directory=alias, size_bytes=stat.st_size,
                                modified_utc=datetime.fromtimestamp(stat.st_mtime, UTC).isoformat())
                    try:
                        record = self._read(target)
                    except ApiError as exc:
                        # The report directory also contains evaluation summaries and other non-replay JSONs.
                        if alias == "phase05_assets" and "replay" not in path.stem.lower():
                            continue
                        entry = ReplayCatalogItem(**base, error=exc.code)
                    else:
                        entry = ReplayCatalogItem(**base, scenario_id=record.metadata.scenario_id,
                                                  simulation_mode=record.metadata.simulation_mode, outcome=record.outcome,
                                                  stream_kind=record.metadata.stream_kind, frame_count=len(record.frames),
                                                  sha256_verified=True)
                    self._cache[replay_id] = (signature, entry)
                    rows.append(entry)
            self._cache = {key: value for key, value in self._cache.items() if key in seen}
        return rows

    def save(self, filename: str | None, record: SimulationReplayRecord) -> str:
        if filename is None:
            filename = f"{record.metadata.scenario_id}_{uuid4().hex[:12]}"
        self.validate_filename(filename)
        filename = filename.removesuffix(".json.gz").removesuffix(".json") + ".json.gz"
        replay_id = f"phase06/{filename}"
        path = self._path(replay_id)
        if path.exists():
            raise ApiError(409, "REPLAY_ALREADY_EXISTS", "A replay with that filename already exists.")
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, suffix=".json.gz", delete=False) as stream:
                temporary = Path(stream.name)
            save_replay(temporary, record)
            os.link(temporary, path)
        except FileExistsError as exc:
            raise ApiError(409, "REPLAY_ALREADY_EXISTS", "A replay with that filename already exists.") from exc
        except OSError as exc:
            raise ApiError(503, "REPLAY_SAVE_FAILED", "The replay could not be stored in the local Phase 06 directory.") from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return replay_id


class ReplayTimeline:
    def __init__(self, replay_id: str, record: SimulationReplayRecord) -> None:
        self.replay_id, self.record = replay_id, record
        self.playback = ReplayPlaybackSession(record, stream_kind=ReplayStreamKind(record.metadata.stream_kind))
        self._steps = [frame.step_index for frame in record.frames]
        self._event_indices: list[int] = []
        self._markers: list[dict] = []
        self._counters: list[tuple[int, int, tuple[str, ...]]] = []
        previous_plan, previous_control = None, None
        collisions, deadlines, faults = 0, 0, set()
        for frame in record.frames:
            for event in frame.events:
                kind = event.get("event_type")
                self._event_indices.append(frame.step_index)
                self._markers.append({**event, "step_index": frame.step_index, "sim_time_sec": frame.sim_time_sec})
                collisions += kind == "collision"
                if kind == "fault_started" and isinstance(event.get("message"), str):
                    faults.add(event["message"])
                if kind == "fault_ended":
                    faults.discard(event.get("message"))
            plan, control = frame.timestamps.get("planner_t_sec"), frame.timestamps.get("controller_t_sec")
            deadlines += bool(plan != previous_plan and frame.planning_summary.get("deadline_missed"))
            deadlines += bool(control != previous_control and frame.control_summary.get("controller_deadline_missed"))
            previous_plan, previous_control = plan, control
            self._counters.append((collisions, deadlines, tuple(sorted(faults))))

        self._road = None
        if self.playback.stream_kind is ReplayStreamKind.RECORDED_SIMULATION_REPLAY:
            try:
                spec = ManifestRoad.model_validate(record.metadata.scenario_manifest.get("road")).to_spec()
                self._road = SyntheticRoadWorld(spec)
            except (ValueError, TypeError, IndexError):
                pass
        self.road_preview = preview_road(self._road) if self._road is not None else {}
        self.available_layers = ["camera"] if self._road is not None else []
        self._camera: PerspectiveVirtualCamera | None = None
        self._pngs: OrderedDict[int, bytes] = OrderedDict()

    def close(self) -> None:
        self._pngs.clear()
        self._camera = None

    @property
    def info(self) -> dict:
        record = self.record
        info = {"replay_id": self.replay_id, "integrity_sha256": record.integrity_sha256,
                "frame_count": len(record.frames), "duration_sec": record.frames[-1].sim_time_sec - record.frames[0].sim_time_sec,
                "outcome": record.outcome, "termination_reason": record.termination_reason,
                "evaluation_summary": record.evaluation_summary, "event_markers": self._markers,
                "unavailable_layers": ["segmentation", "depth"]}
        phase07 = record.performance_summary.get("phase07")
        if isinstance(phase07, dict) and phase07.get("schema_version") == "7.0.0":
            profile = phase07.get("inspection_profile_at_export")
            if profile in ("full_research", "lightweight"):
                info["phase07"] = {"schema_version": "7.0.0", "inspection_profile_at_export": profile}
        return info

    def index(self, step: int | None = None) -> int:
        if step is None:
            return self.playback.cursor
        index = bisect_left(self._steps, step)
        if index == len(self._steps) or self._steps[index] != step:
            raise ApiError(404, "FRAME_NOT_FOUND", "No replay frame has that step index.", {"step": step})
        return index

    def recent_events(self, index: int) -> list[dict]:
        end = bisect_right(self._event_indices, self._steps[index])
        return self._markers[max(0, end - 24):end]

    def counters(self, index: int) -> tuple[int, int, list[dict]]:
        collisions, deadlines, faults = self._counters[index]
        if index == len(self._steps) - 1:
            report = self.record.evaluation_summary
            collisions = report.get("collision_count", collisions)
            deadlines = sum(report.get(key, 0) for key in ("planning_deadline_miss_count", "controller_deadline_miss_count")) if (
                "planning_deadline_miss_count" in report or "controller_deadline_miss_count" in report
            ) else deadlines
        return collisions, deadlines, [{"fault_type": name} for name in faults]

    def control(self, command: ReplayControlRequest) -> None:
        playback = self.playback
        if command.action == "seek":
            if command.step_index is not None:
                playback.seek_step(bisect_left(self._steps, command.step_index))
            else:
                playback.seek_time(command.time_sec)
        elif command.action == "set_speed":
            playback.set_speed_multiplier(command.speed_multiplier)
        elif command.action == "play" and playback.cursor == playback.frame_count - 1:
            playback.pause()
        else:
            getattr(playback, command.action)()
        if playback.cursor == playback.frame_count - 1:
            playback.pause()

    def unavailable_reason(self, kind: str) -> str:
        if kind == "camera":
            return "This replay has no reconstructable synthetic camera geometry."
        return f"Replay v5.0.0 did not store the {kind} layer."

    def render_png(self, kind: str, step: int | None) -> tuple[int, bytes]:
        if kind not in self.available_layers:
            raise unavailable_frame(kind, self.unavailable_reason(kind))
        frame = self.record.frames[self.index(step)]
        png = self._pngs.get(frame.step_index)
        if png is None:
            if self._camera is None:
                self._camera = PerspectiveVirtualCamera()
            ego = frame.ego_true
            actors = [_recorded_actor(actor, self.record.metadata.scenario_manifest) for actor in frame.actors]
            image, _ = self._camera.render(frame_id=frame.step_index, timestamp_sec=frame.sim_time_sec,
                                           ego_x_m=ego["x_m"], ego_y_m=ego["y_m"], ego_yaw_rad=ego["yaw_rad"],
                                           road=self._road, actors=actors,
                                           lighting_override=self.record.metadata.scenario_manifest.get("lighting_preset"))
            png = encode_png(label_image(image.rgb_image, "REPLAY RECONSTRUCTED CAMERA", own_line=True))
            self._pngs[frame.step_index] = png
            if len(self._pngs) > PNG_CACHE_CAPACITY:
                self._pngs.popitem(last=False)
        self._pngs.move_to_end(frame.step_index)
        return frame.step_index, png


def _recorded_actor(data: dict, manifest: dict) -> ActorKinematics:
    color = next((actor.get("color_rgb") for actor in manifest.get("actors", [])
                  if isinstance(actor, dict) and actor.get("actor_id") == data["actor_id"]), None)
    if not isinstance(color, (list, tuple)) or len(color) != 3 or any(type(c) is not int or not 0 <= c <= 255 for c in color):
        color = TrafficActorSpec(data["actor_id"], data["canonical_class"]).resolved_color_rgb
    return ActorKinematics(**data, color_rgb=tuple(color))
