"""One frozen neural model stack per process with isolated session state."""

from collections import deque
from contextlib import contextmanager
from copy import copy
from statistics import fmean
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING

from backend.presentation import timings
from backend.security import ApiError

if TYPE_CHECKING:
    from simulation.sensors.neural_bridge import NeuralCameraPerceptionBridge


class NeuralSingleton:
    def __init__(self) -> None:
        self._lock = Lock()
        self._stats_lock = Lock()
        self._bridge: NeuralCameraPerceptionBridge | None = None
        self._load_count = 0
        self._cold_start_ms: float | None = None
        self._peak_cuda_mb: float | None = None
        self._warm_inference_ms: deque[float] = deque(maxlen=300)
        self._first_frame = True

    @staticmethod
    def _load():
        from simulation.sensors.neural_bridge import NeuralCameraPerceptionBridge
        from simulation.sensors.virtual_camera import PerspectiveVirtualCamera

        return NeuralCameraPerceptionBridge(PerspectiveVirtualCamera())

    def get_or_load(self) -> "NeuralCameraPerceptionBridge":
        with self._lock:
            if self._bridge is None:
                start = perf_counter()
                try:
                    bridge = self._load()
                except (OSError, RuntimeError, ImportError, ValueError) as exc:
                    raise ApiError(503, "NEURAL_BRIDGE_UNAVAILABLE", "The local neural model stack could not be loaded.") from exc
                with self._stats_lock:
                    self._bridge = bridge
                    self._load_count += 1
                    self._cold_start_ms = (perf_counter() - start) * 1000
            return self._bridge

    def new_stream(self, on_frame):
        return NeuralStream(self, self.get_or_load(), on_frame)

    def _record_inference(self, latency: float, device: str) -> None:
        with self._stats_lock:
            if self._first_frame:
                self._first_frame = False
            else:
                self._warm_inference_ms.append(latency)
            if device == "cuda":
                import torch

                if torch.cuda.is_available():
                    self._peak_cuda_mb = torch.cuda.max_memory_allocated() / 1024**2

    def status(self) -> dict:
        with self._stats_lock:
            return {"loaded": self._bridge is not None, "load_count": self._load_count,
                    "device": self._bridge.device if self._bridge else "unloaded"}

    def snapshot_stats(self) -> dict:
        with self._stats_lock:
            warm = list(self._warm_inference_ms)
            bridge, count, cold, peak = self._bridge, self._load_count, self._cold_start_ms, self._peak_cuda_mb
        stats = timings(warm)
        return {
            "loaded": bridge is not None, "load_count": count, "device": bridge.device if bridge else "unloaded",
            "cold_start_ms": cold, "warm_inference_ms": warm, "warm_inference_p50_ms": stats.p50,
            "warm_inference_p95_ms": stats.p95, "warm_inference_p99_ms": stats.p99, "sample_count": len(warm),
            "neural_fps": 1000 / fmean(warm) if warm else None, "peak_cuda_mb": peak,
        }


class NeuralStream:
    """Separate the frozen bridge's single-stream trackers and caches from its weights."""

    def __init__(self, owner: NeuralSingleton, bridge: "NeuralCameraPerceptionBridge", on_frame) -> None:
        from src.fusion import SpatialSceneFuser
        from src.perception.orchestrator import PerceptionOrchestrator

        self.owner, self.bridge, self.on_frame = owner, bridge, on_frame
        # Each stream owns its camera instance and shares the fixed projection tables.
        self.virtual_camera = copy(bridge.virtual_camera)
        # The frozen orchestrator owns one temporal stream. Reuse its model adapters only.
        with owner._lock:
            base = bridge.orchestrator
            tracker = copy(base._tracker)
            tracker.reset()  # Replaces the track dictionary and resets the scalar state.
            self.orchestrator = PerceptionOrchestrator(base.config, base._segmentation, base._detector,
                                                       tracker, base._depth_estimator)
            self.fuser = SpatialSceneFuser(bridge.fuser.config, bridge.fuser.grid_spec)
        self._active_stream_id = None
        self._session = None

    @contextmanager
    def _activate(self):
        bridge = self.bridge
        with self.owner._lock:
            original = bridge.orchestrator, bridge.fuser, bridge._active_stream_id, bridge._session
            bridge.orchestrator, bridge.fuser = self.orchestrator, self.fuser
            bridge._active_stream_id, bridge._session = self._active_stream_id, self._session
            try:
                yield bridge
            finally:
                self._active_stream_id, self._session = bridge._active_stream_id, bridge._session
                bridge.orchestrator, bridge.fuser, bridge._active_stream_id, bridge._session = original

    def reset(self, **kwargs) -> None:
        with self._activate() as bridge:
            bridge.reset(**kwargs)

    def close(self) -> None:
        self.on_frame = None
        self.virtual_camera = None

    def process_frame(self, cam_frame, **kwargs):
        with self._activate() as bridge:
            start = perf_counter()
            result = bridge.process_frame(cam_frame, **kwargs)
            self.owner._record_inference((perf_counter() - start) * 1000, bridge.device)
        if (on_frame := self.on_frame) is not None:
            on_frame(result)
        return result


neural_singleton = NeuralSingleton()
