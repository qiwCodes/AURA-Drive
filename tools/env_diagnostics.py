"""AURA Drive — Phase 00 Environment & GPU Compute Diagnostics Tool.

Collects verified OS, CPU, RAM, disk, Python, PyTorch, and CUDA metrics,
and executes real FP32/FP16 GPU tensor compute smoke tests without modifying
any external system configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil


def _run_cmd(cmd: list[str], timeout: int = 10) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except FileNotFoundError:
        return {"ok": False, "returncode": None, "stdout": "", "stderr": f"Command not found: {cmd[0]}"}
    except Exception as exc:  # pragma: no cover - defensive fallback
        return {"ok": False, "returncode": None, "stdout": "", "stderr": str(exc)}


def _parse_optional_int(raw: str) -> int | None:
    token = raw.strip()
    if not token or token.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]", "UNKNOWN"}:
        return None
    try:
        return int(token)
    except ValueError:
        return None


def _parse_optional_float(raw: str) -> float | None:
    token = raw.strip()
    if not token or token.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]", "UNKNOWN"}:
        return None
    try:
        return float(token)
    except ValueError:
        return None


def _parse_optional_str(raw: str) -> str | None:
    token = raw.strip()
    if not token or token.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]", "UNKNOWN"}:
        return None
    return token


def collect_system_info(workspace_dir: Path) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    disks: dict[str, Any] = {}
    for drive in ("C:\\", "D:\\", "E:\\"):
        if os.path.exists(drive):
            usage = shutil.disk_usage(drive)
            disks[drive] = {
                "total_gb": round(usage.total / (1024**3), 2),
                "used_gb": round(usage.used / (1024**3), 2),
                "free_gb": round(usage.free / (1024**3), 2),
            }

    ws_usage = shutil.disk_usage(workspace_dir)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "ram_used_percent": vm.percent,
        "workspace_dir": str(workspace_dir.resolve()),
        "workspace_disk_free_gb": round(ws_usage.free / (1024**3), 2),
        "disks": disks,
    }


def collect_gpu_and_torch_info(matrix_size: int = 1024) -> dict[str, Any]:
    if not isinstance(matrix_size, int) or isinstance(matrix_size, bool) or matrix_size <= 0:
        raise ValueError(f"matrix_size must be a positive integer, got {matrix_size!r}")

    result: dict[str, Any] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "nvidia_smi": None,
        "torch_installed": False,
        "cuda_available": False,
        "compute_smoke": {},
    }

    smi = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,compute_cap,temperature.gpu,power.limit",
            "--format=csv,noheader,nounits",
        ]
    )
    if smi["ok"] and smi["stdout"]:
        parts = [p.strip() for p in smi["stdout"].splitlines()[0].split(",")]
        if len(parts) >= 8:
            result["nvidia_smi"] = {
                "name": _parse_optional_str(parts[0]),
                "driver_version": _parse_optional_str(parts[1]),
                "memory_total_mib": _parse_optional_int(parts[2]),
                "memory_used_mib": _parse_optional_int(parts[3]),
                "memory_free_mib": _parse_optional_int(parts[4]),
                "compute_capability": _parse_optional_str(parts[5]),
                "temperature_c": _parse_optional_int(parts[6]),
                "power_limit_w": _parse_optional_float(parts[7]),
            }

    try:
        import torch  # noqa: PLC0415
    except ImportError as exc:
        result["torch_error"] = str(exc)
        return result

    result["torch_installed"] = True
    result["torch_version"] = torch.__version__
    result["torch_cuda_version"] = torch.version.cuda
    result["cudnn_version"] = torch.backends.cudnn.version()
    result["cuda_available"] = bool(torch.cuda.is_available())
    result["cuda_device_count"] = int(torch.cuda.device_count())

    if result["cuda_available"]:
        result["cuda_device_name"] = torch.cuda.get_device_name(0)
        result["cuda_device_capability"] = list(torch.cuda.get_device_capability(0))
        props = torch.cuda.get_device_properties(0)
        result["cuda_total_vram_mib"] = round(props.total_memory / (1024**2), 2)

        for label, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            # Warmup once so timing reflects kernel execution rather than cuBLAS init
            w = torch.randn(128, 128, device="cuda", dtype=dtype)
            _ = w @ w
            torch.cuda.synchronize()

            torch.cuda.reset_peak_memory_stats()
            a = torch.randn(matrix_size, matrix_size, device="cuda", dtype=dtype)
            b = torch.randn(matrix_size, matrix_size, device="cuda", dtype=dtype)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c = a @ b
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            peak_mib = torch.cuda.max_memory_allocated() / (1024**2)

            result["compute_smoke"][label] = {
                "ok": bool(c.numel() > 0 and torch.isfinite(c).all().item()),
                "shape": list(c.shape),
                "elapsed_ms": round(elapsed_ms, 3),
                "peak_allocated_mib": round(peak_mib, 2),
            }
            del a, b, c, w
            torch.cuda.empty_cache()

        # Minimal Conv2d AMP smoke test mirroring segmentation tensor layout (NCHW)
        torch.cuda.reset_peak_memory_stats()
        conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1).cuda()
        x = torch.randn(2, 3, 288, 384, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            y = conv(x)
        torch.cuda.synchronize()
        conv_ms = (time.perf_counter() - t0) * 1000.0
        conv_peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
        result["compute_smoke"]["amp_conv2d"] = {
            "ok": bool(y.numel() > 0 and torch.isfinite(y).all().item()) and y.dtype == torch.float16,
            "output_shape": list(y.shape),
            "output_dtype": str(y.dtype),
            "elapsed_ms": round(conv_ms, 3),
            "peak_allocated_mib": round(conv_peak_mib, 2),
        }
        del conv, x, y
        torch.cuda.empty_cache()

    return result


def collect_package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for module_name in (
        "torch",
        "torchvision",
        "numpy",
        "cv2",
        "PIL",
        "matplotlib",
        "yaml",
        "psutil",
        "pytest",
    ):
        try:
            mod = __import__(module_name)
            versions[module_name] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            versions[module_name] = None
    return versions


def collect_cli_versions() -> dict[str, str | None]:
    cli_map = {
        "git": ["git", "--version"],
        "uv": ["uv", "--version"],
        "node": ["node", "--version"],
    }
    results: dict[str, str | None] = {}
    for name, cmd in cli_map.items():
        out = _run_cmd(cmd, timeout=10)
        results[name] = out["stdout"].splitlines()[0] if out["ok"] and out["stdout"] else None
    return results


def run_diagnostics(workspace_dir: Path | None = None, matrix_size: int = 1024) -> dict[str, Any]:
    ws = workspace_dir or Path.cwd()
    return {
        "system": collect_system_info(ws),
        "gpu_and_torch": collect_gpu_and_torch_info(matrix_size=matrix_size),
        "packages": collect_package_versions(),
        "cli_tools": collect_cli_versions(),
    }


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="AURA Drive Phase 00 environment & GPU diagnostics")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON report")
    parser.add_argument(
        "--matrix-size",
        type=_positive_int,
        default=1024,
        help="Positive matmul dimension for GPU smoke test",
    )
    args = parser.parse_args()

    report = run_diagnostics(Path.cwd(), matrix_size=args.matrix_size)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    sys_info = report["system"]
    gpu_info = report["gpu_and_torch"]
    print("=== AURA DRIVE ENVIRONMENT DIAGNOSTICS ===")
    print(f"OS        : {sys_info['os']}")
    print(f"CPU       : {sys_info['cpu_physical_cores']}C/{sys_info['cpu_logical_cores']}T ({sys_info['processor']})")
    print(f"RAM       : {sys_info['ram_available_gb']} GB available / {sys_info['ram_total_gb']} GB total")
    print(f"Python    : {gpu_info['python_version']} ({gpu_info['python_executable']})")
    print(f"PyTorch   : {gpu_info.get('torch_version')} | CUDA build: {gpu_info.get('torch_cuda_version')} | CUDA avail: {gpu_info['cuda_available']}")
    if gpu_info["cuda_available"]:
        print(
            f"GPU       : {gpu_info['cuda_device_name']} "
            f"(CC {gpu_info['cuda_device_capability'][0]}.{gpu_info['cuda_device_capability'][1]}, "
            f"{gpu_info['cuda_total_vram_mib']} MiB total)"
        )
        for k, v in gpu_info["compute_smoke"].items():
            print(f"  smoke[{k}]: ok={v['ok']} time={v['elapsed_ms']}ms peak={v['peak_allocated_mib']} MiB")
    if args.json_out is not None:
        print(f"Saved JSON: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
