"""Measure local hardware and process memory without loading neural models."""

from collections import deque
import csv
import os
import platform
import subprocess
from threading import Event, Lock, Thread
from time import monotonic

import psutil
import torch

from src.evaluation.memory_stability import MEMORY_INTERPRETATION_VERSION, interpret_sustained_memory

from backend.contracts import HardwareGpu, HardwareHost, HardwareResponse
from backend.presentation import utc_now
from backend.security import finite_float

_MIB = 1024**2


class Diagnostics:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self._lock = Lock()
        self._driver_lock = Lock()
        self._samples: deque[tuple[float, float]] = deque(maxlen=601)
        self._cpu_percent: float | None = None
        self._driver_sample: list[tuple[str, float | None, float | None, float | None]] = []
        self._driver_updated = float("-inf")
        self._stop = Event()
        self._sampler: Thread | None = None
        self._platform = platform.system()
        self._processor = platform.processor() or platform.machine()

    def start(self) -> None:
        self._stop.clear()
        self._append_rss()
        self._sampler = Thread(target=self._sample, name="aura-diagnostics", daemon=True)
        self._sampler.start()

    def stop(self) -> None:
        self._stop.set()
        if self._sampler is not None:
            self._sampler.join()
            self._sampler = None

    def _append_rss(self) -> None:
        with self._lock:
            self._samples.append((monotonic(), self.process.memory_info().rss / _MIB))

    def _sample(self) -> None:
        psutil.cpu_percent()
        while not self._stop.wait(1.0):
            cpu = psutil.cpu_percent()
            with self._lock:
                self._cpu_percent = cpu
            self._append_rss()

    def _driver_stats(self) -> list[tuple[str, float | None, float | None, float | None]]:
        with self._driver_lock:
            if monotonic() - self._driver_updated >= 1:
                try:
                    probe = subprocess.run(
                        ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=0.8, check=True,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    )
                    self._driver_sample = [(name.strip(), _number(util), _number(used), _number(total))
                                           for name, util, used, total in csv.reader(probe.stdout.splitlines())]
                except (OSError, subprocess.SubprocessError, ValueError):
                    self._driver_sample = []
                self._driver_updated = monotonic()
            return self._driver_sample

    def _cuda(self) -> dict:
        fields = dict(available=False, name=None, device_total_mb=None, torch_allocated_mb=None,
                      torch_reserved_mb=None, torch_peak_allocated_mb=None)
        if torch.cuda.is_available():
            try:
                index = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(index)
                fields = dict(available=True, name=props.name, device_total_mb=props.total_memory / _MIB,
                              torch_allocated_mb=torch.cuda.memory_allocated(index) / _MIB,
                              torch_reserved_mb=torch.cuda.memory_reserved(index) / _MIB,
                              torch_peak_allocated_mb=torch.cuda.max_memory_allocated(index) / _MIB)
            except (RuntimeError, OSError):
                pass
        return fields

    def hardware_profile(self) -> str:
        cuda = self._cuda()
        gpu = cuda["name"] or "CPU only (PyTorch CUDA unavailable)"
        return f"{self._platform} / {self._processor} / {gpu}"

    def hardware(self) -> HardwareResponse:
        ram = psutil.virtual_memory()
        with self._lock:
            cpu = self._cpu_percent
        host = HardwareHost(os=platform.platform(), python_version=platform.python_version(),
                            cpu_count_logical=psutil.cpu_count(logical=True) or os.cpu_count() or 1,
                            cpu_percent=cpu, ram_used_gb=(ram.total - ram.available) / 1024**3,
                            ram_total_gb=ram.total / 1024**3, process_rss_mb=self.process.memory_info().rss / _MIB)
        cuda = self._cuda()
        driver = self._driver_stats()
        matching = [row for row in driver if row[0] == cuda["name"]] if cuda["available"] else driver
        selected = matching[0] if len(matching) == 1 else (None, None, None, None)
        if cuda["available"]:
            note = "PyTorch CUDA is available. Driver counters are shown when the GPU can be identified unambiguously."
        else:
            note = "PyTorch CUDA is unavailable. Driver counters may still be available from nvidia-smi."
            cuda["name"] = selected[0]
        gpu = HardwareGpu(**cuda, cuda_version=torch.version.cuda, driver_utilization_pct=selected[1],
                          driver_vram_used_mb=selected[2], driver_vram_total_mb=selected[3], availability_note=note)
        return HardwareResponse(timestamp_utc=utc_now(), host=host, gpu=gpu)

    def probe_ok(self) -> bool:
        try:
            self.hardware()
            return True
        except (OSError, psutil.Error, RuntimeError, ValueError):
            return False

    def memory_stability(self) -> dict:
        with self._lock:
            points = list(self._samples)
        if len(points) < 2:
            return {"schema_version": MEMORY_INTERPRETATION_VERSION, "status": "inconclusive_summary_only",
                    "proven_stable": False, "sample_count": len(points), "net_drift_mb": None,
                    "peak_above_start_mb": None, "post_trough_rebound_mb": None,
                    "explanation": "Waiting for a process RSS time series."}
        times, rss = zip(*points)
        result = interpret_sustained_memory(ram_start_mb=rss[0], ram_end_mb=rss[-1], ram_peak_mb=max(rss),
                                           duration_sec=times[-1] - times[0], samples_mb=rss, sample_times_sec=times)
        return {**result.to_dict(), "schema_version": result.interpretation_version,
                "peak_above_start_mb": result.peak_above_baseline_mb,
                "post_trough_rebound_mb": rss[-1] - min(rss), "explanation": " ".join(result.reasons)}


def _number(value: str) -> float | None:
    try:
        return finite_float(float(value))
    except ValueError:
        return None
