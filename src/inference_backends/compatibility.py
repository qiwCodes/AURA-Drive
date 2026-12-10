"""Dependency discovery and live checks through the Phase 07 CUDA runners."""

from __future__ import annotations

import importlib
import importlib.util
import os
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any

import torch

_DLL_LOCK = Lock()
_DLL_HANDLES: dict[str, Any] = {}


def bootstrap_cuda_and_trt_dlls() -> dict[str, Any]:
    """Keep Windows DLL search registrations alive for the process lifetime."""
    if os.name != "nt":
        return {"registered_paths": [], "errors": []}

    directories = [Path(torch.__file__).resolve().parent / "lib"]
    spec = importlib.util.find_spec("tensorrt_libs")
    if spec is not None and spec.origin:
        directories.append(Path(spec.origin).resolve().parent)

    errors = []
    with _DLL_LOCK:
        for directory in directories:
            raw = str(directory)
            if raw not in _DLL_HANDLES:
                try:
                    _DLL_HANDLES[raw] = os.add_dll_directory(raw)
                except OSError as exc:
                    errors.append(f"{raw}: {exc}")
        paths = [str(path) for path in directories if str(path) in _DLL_HANDLES]
        normalized = {os.path.normcase(os.path.normpath(path)) for path in paths}
        remaining = [
            entry for entry in os.environ.get("PATH", "").split(os.pathsep)
            if entry and os.path.normcase(os.path.normpath(entry)) not in normalized
        ]
        os.environ["PATH"] = os.pathsep.join([*paths, *remaining])
    return {"registered_paths": paths, "errors": errors}


def load_tensorrt_module():
    """Try the standalone bindings first, then the full TensorRT distribution."""
    bootstrap_cuda_and_trt_dlls()
    for name in ("tensorrt_bindings", "tensorrt"):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
    return None


def _module_info(name: str) -> dict[str, Any]:
    try:
        module = importlib.import_module(name)
        return {"version": module.__version__, "available": True}
    except Exception as exc:
        return {"version": None, "available": False, "error": f"{type(exc).__name__}: {exc}"}


def audit_inference_environment(*, run_live_smoke: bool = True) -> dict[str, Any]:
    """Report installed versions, actual GPU capabilities, and observed execution."""
    dlls = bootstrap_cuda_and_trt_dlls()
    cuda = torch.cuda.is_available()
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pytorch": {"version": torch.__version__, "cuda_version": torch.version.cuda,
                    "cudnn_version": torch.backends.cudnn.version(), "cuda_available": cuda},
        "gpu": None,
        "dll_bootstrap": dlls,
        "onnx": _module_info("onnx"),
        "onnxscript": _module_info("onnxscript"),
        "onnxruntime": {"available": False, "version": None, "available_providers": [],
                        "live_smoke": None},
        "tensorrt": {"available": False, "version": None, "platform_has_fast_fp16": None,
                     "live_smoke": None},
    }
    if cuda:
        gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
        report["gpu"] = {"name": gpu.name, "compute_capability": [gpu.major, gpu.minor],
                         "total_vram_mib": gpu.total_memory / 1024**2}
    ort_info, trt_info = report["onnxruntime"], report["tensorrt"]
    try:
        ort = importlib.import_module("onnxruntime")
        providers = ort.get_available_providers()
        ort_info.update(version=ort.__version__, available_providers=providers,
                        available="CUDAExecutionProvider" in providers)
        if not ort_info["available"]:
            ort_info["error"] = "CUDAExecutionProvider is absent"
    except Exception as exc:
        ort_info["error"] = f"{type(exc).__name__}: {exc}"
    try:
        trt = load_tensorrt_module()
        if trt is None:
            raise ImportError("TensorRT bindings are missing")
        trt_info.update(version=trt.__version__, module=trt.__name__)
        if not cuda:
            raise RuntimeError("PyTorch CUDA is unavailable")
        builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
        trt_info.update(platform_has_fast_fp16=bool(builder.platform_has_fast_fp16), available=True)
        if not trt_info["platform_has_fast_fp16"]:
            trt_info.update(available=False, error="TensorRT reports no fast FP16 support")
    except Exception as exc:
        trt_info["error"] = f"{type(exc).__name__}: {exc}"
    if run_live_smoke:
        _live_smoke(report, cuda)
    return report


def _live_smoke(report: dict[str, Any], cuda: bool) -> None:
    from .backends import _OnnxCudaRunner, _TensorRTRunner
    from .exporters import _build_trt_engine, _export_onnx

    providers = (report["onnxruntime"], report["tensorrt"])
    for info in providers:
        if not cuda or not info["available"]:
            info["live_smoke"] = {
                "success": False, "error": info.get("error", "PyTorch CUDA is unavailable"),
            }
    if not cuda or not any(info["available"] for info in providers):
        return

    model = torch.nn.Conv2d(3, 2, 1, bias=False).eval()
    with torch.no_grad():
        model.weight.fill_(0.25)
    sample = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4) / 16
    device = torch.device("cuda", torch.cuda.current_device())
    with TemporaryDirectory(prefix="aura-cuda-audit-") as directory:
        onnx_path = Path(directory) / "conv.onnx"
        engine_path = Path(directory) / "conv.engine"
        try:
            _export_onnx(model, sample, onnx_path, ("output",), opset=17)
            reference = model(sample).detach()
            gpu_input = sample.to(device)
        except Exception as exc:
            for info in providers:
                if info["available"]:
                    info["live_smoke"] = {"success": False, "error": f"{type(exc).__name__}: {exc}"}
            return

        for info, runner_cls, path in zip(
            providers, (_OnnxCudaRunner, _TensorRTRunner), (onnx_path, engine_path), strict=True,
        ):
            if not info["available"]:
                continue
            runner = None
            try:
                if path == engine_path:
                    _build_trt_engine(onnx_path, engine_path, fp16=True, device=device)
                runner = runner_cls(path, device)
                output, = runner(gpu_input)
                diff = float((output.cpu() - reference).abs().max())
                info["live_smoke"] = {"success": diff < 1e-2, "max_abs_diff": diff,
                                      "actual_provider": runner.provider}
                if diff >= 1e-2:
                    info["live_smoke"]["error"] = "Maximum absolute error exceeded FP16 tolerance"
            except Exception as exc:
                info["live_smoke"] = {"success": False, "error": f"{type(exc).__name__}: {exc}"}
            finally:
                if runner is not None:
                    runner.close()
