"""Windows-compatible local full-stack launcher for AURA Drive Research Studio (Workstream Q).

Checks local Python `.venv`, Node.js/npm, `dashboard/node_modules`, real socket-bind port
availability, CORS-compatible loopback origins, starts FastAPI (`127.0.0.1:8000`) and Next.js
(`127.0.0.1:3000`), verifies `/api/v1/health`, synthetic readiness, cross-origin backend access
from the frontend origin, and frontend HTTP 200, and tracks + cleans up the full owned child
process tree on exit / failure / Ctrl+C without disturbing unrelated processes.

Preserves `tools/launch_simulator.py` (Phase 05 standalone simulator) completely untouched.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = REPO_ROOT / "dashboard"
ALLOWED_LOCAL_FRONTEND_PORTS = frozenset({3000, 3001})


def _is_port_in_use(host: str, port: int) -> bool:
    """Return True if `(host, port)` cannot be bound cleanly (catches both listening and bound-only sockets)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return True
    return False


def _wait_http_ok(
    url: str,
    timeout_sec: float = 45.0,
    headers: dict[str, str] | None = None,
    on_poll: Callable[[], None] | None = None,
) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_sec
    last_err = "timed out"
    while time.monotonic() < deadline:
        if on_poll is not None:
            on_poll()
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if 200 <= resp.status < 300:
                    if on_poll is not None:
                        on_poll()
                    return True, f"HTTP {resp.status}"
                last_err = f"HTTP {resp.status}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = str(exc)
        time.sleep(0.4)
    return False, last_err


def _verify_frontend_origin_cors(backend_url: str, frontend_origin: str) -> tuple[bool, str]:
    """Verify the backend actually allows browser requests from `frontend_origin`."""
    try:
        req = urllib.request.Request(
            f"{backend_url}/api/v1/health",
            headers={"Origin": frontend_origin},
            method="OPTIONS",
        )
        req.add_header("Access-Control-Request-Method", "POST")
        req.add_header("Access-Control-Request-Headers", "Content-Type")
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            allow_origin = resp.headers.get("Access-Control-Allow-Origin", "")
            if resp.status == 200 and allow_origin == frontend_origin:
                return True, f"CORS OK ({allow_origin})"
            return False, f"Unexpected CORS preflight response: status={resp.status}, allow_origin={allow_origin!r}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, f"CORS preflight failed: {exc}"


def _snapshot_descendants(pid: int) -> list[psutil.Process]:
    try:
        parent = psutil.Process(pid)
        return parent.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return []


def _terminate_tree(
    proc: subprocess.Popen[bytes] | subprocess.Popen[str] | None,
    tracked_descendants: list[psutil.Process] | None = None,
    *,
    wait_timeout_sec: float = 5.0,
) -> bool:
    """Terminate an owned process and every surviving descendant, verifying teardown."""
    if proc is None:
        return True

    descendants = list(tracked_descendants or [])
    descendants.extend(_snapshot_descendants(proc.pid))
    # Deduplicate by PID while preserving order
    unique_children: dict[int, psutil.Process] = {p.pid: p for p in descendants if p.pid != proc.pid}

    taskkill_ok = False
    if os.name == "nt":
        res = subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        taskkill_ok = res.returncode == 0
    else:
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    # Fallback kill + bounded wait if parent is still alive or taskkill failed
    if proc.poll() is None:
        if not taskkill_ok:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=wait_timeout_sec)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=wait_timeout_sec)
            except Exception:
                pass

    # Explicitly verify and kill any tracked descendants even if the parent had already exited
    survivors: list[psutil.Process] = []
    for child in unique_children.values():
        try:
            if child.is_running():
                child.terminate()
                survivors.append(child)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if survivors:
        _, still_alive = psutil.wait_procs(survivors, timeout=min(2.0, wait_timeout_sec))
        for child in still_alive:
            try:
                child.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        psutil.wait_procs(still_alive, timeout=min(2.0, wait_timeout_sec))

    parent_dead = proc.poll() is not None
    children_dead = all(not c.is_running() for c in unique_children.values())
    return parent_dead and children_dead


def check_environment(
    *,
    host: str,
    backend_port: int,
    frontend_port: int,
    frontend_mode: str,
) -> list[str]:
    errors: list[str] = []
    if host not in {"127.0.0.1", "localhost"}:
        errors.append(
            f"Refusing non-localhost host {host!r}; Research Studio binds strictly to localhost by default."
        )
    if not (1 <= backend_port <= 65535):
        errors.append(f"Invalid backend port {backend_port}; expected 1..65535.")
    if not (1 <= frontend_port <= 65535):
        errors.append(f"Invalid frontend port {frontend_port}; expected 1..65535.")
    if backend_port == frontend_port:
        errors.append(
            f"Port conflict: backend_port and frontend_port cannot both be {backend_port}."
        )
    if frontend_port not in ALLOWED_LOCAL_FRONTEND_PORTS:
        errors.append(
            f"Unsupported frontend_port {frontend_port}: backend CORS allowlist permits only "
            f"{sorted(ALLOWED_LOCAL_FRONTEND_PORTS)} on loopback."
        )
    if not (REPO_ROOT / "backend" / "main.py").exists():
        errors.append("Missing backend/main.py.")
    if not (DASHBOARD_DIR / "package.json").exists():
        errors.append("Missing dashboard/package.json.")
    if not (DASHBOARD_DIR / "node_modules").exists():
        errors.append("Missing dashboard/node_modules. Run `npm install` inside `dashboard/`.")
    if frontend_mode == "start" and not (DASHBOARD_DIR / ".next").exists():
        errors.append(
            "Missing dashboard/.next production build. Run `npm run build` inside `dashboard/` or use `--frontend-mode dev`."
        )
    if shutil.which("npm") is None and shutil.which("npm.cmd") is None:
        errors.append("Node.js / npm not found on PATH.")
    if 1 <= backend_port <= 65535 and _is_port_in_use(host, backend_port):
        errors.append(f"Port conflict: {host}:{backend_port} is already in use or bound.")
    if 1 <= frontend_port <= 65535 and frontend_port != backend_port and _is_port_in_use(host, frontend_port):
        errors.append(f"Port conflict: {host}:{frontend_port} is already in use or bound.")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch AURA Drive Research Studio locally (FastAPI backend + Next.js frontend)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Localhost bind address (default: 127.0.0.1)")
    parser.add_argument("--backend-port", type=int, default=8000, help="FastAPI backend port (default: 8000)")
    parser.add_argument("--frontend-port", type=int, default=3000, help="Next.js frontend port (allowed: 3000, 3001)")
    parser.add_argument(
        "--frontend-mode",
        choices=("start", "dev"),
        default="start",
        help="Run built production server (`start`) or dev server (`dev`).",
    )
    parser.add_argument("--check-only", action="store_true", help="Validate environment and ports then exit.")
    parser.add_argument(
        "--smoke-seconds",
        type=float,
        default=0.0,
        help="If > 0, verify health/readiness/CORS/frontend then wait N seconds and cleanly shut down.",
    )
    args = parser.parse_args(argv)

    mode = args.frontend_mode
    if mode == "start" and not (DASHBOARD_DIR / ".next").exists() and not args.check_only:
        print("[launcher] dashboard/.next not found; falling back to `--frontend-mode dev`.")
        mode = "dev"

    errors = check_environment(
        host=args.host,
        backend_port=args.backend_port,
        frontend_port=args.frontend_port,
        frontend_mode=mode,
    )
    if errors:
        print("[launcher] Environment / preflight check failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if args.check_only:
        print("[launcher] Preflight OK: Python, FastAPI backend, Node/npm, dashboard dependencies, CORS origin, and ports ready.")
        return 0

    venv_py = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_py if venv_py.exists() else Path(sys.executable))
    npm_exe = shutil.which("npm.cmd") or shutil.which("npm") or "npm"

    backend_url = f"http://{args.host}:{args.backend_port}"
    frontend_url = f"http://{args.host}:{args.frontend_port}"

    env_backend = {
        **os.environ,
        "NO_ALBUMENTATIONS_UPDATE": "1",
        "AURA_BACKEND_HOST": args.host,
        "AURA_BACKEND_PORT": str(args.backend_port),
    }
    env_frontend = {
        **os.environ,
        "NEXT_PUBLIC_AURA_API_URL": backend_url,
        "PORT": str(args.frontend_port),
        "HOSTNAME": args.host,
    }

    backend_proc: subprocess.Popen[str] | None = None
    frontend_proc: subprocess.Popen[str] | None = None
    backend_descendants: dict[int, psutil.Process] = {}
    frontend_descendants: dict[int, psutil.Process] = {}

    def _track(proc: subprocess.Popen[str] | None, bucket: dict[int, psutil.Process]) -> None:
        if proc is None:
            return
        for child in _snapshot_descendants(proc.pid):
            bucket[child.pid] = child

    def _cleanup(*_sig: object) -> bool:
        print("\n[launcher] Shutting down owned Research Studio process trees...")
        ok_fe = _terminate_tree(frontend_proc, list(frontend_descendants.values()))
        ok_be = _terminate_tree(backend_proc, list(backend_descendants.values()))
        if not (ok_fe and ok_be):
            print("[launcher] ERROR: Owned child process tree failed clean teardown.", file=sys.stderr)
            return False
        return True

    signal.signal(signal.SIGINT, lambda *_: sys.exit(0 if _cleanup() else 1))

    exit_code = 0
    try:
        print(f"[launcher] Starting FastAPI backend on {backend_url} ...")
        backend_proc = subprocess.Popen(
            [
                py_exe,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                args.host,
                "--port",
                str(args.backend_port),
            ],
            cwd=str(REPO_ROOT),
            env=env_backend,
        )
        _track(backend_proc, backend_descendants)

        ok_h, msg_h = _wait_http_ok(
            f"{backend_url}/api/v1/health",
            timeout_sec=30.0,
            on_poll=lambda: _track(backend_proc, backend_descendants),
        )
        if not ok_h:
            raise RuntimeError(f"Backend health check failed: {msg_h}")
        ok_r, msg_r = _wait_http_ok(
            f"{backend_url}/api/v1/readiness?profile=synthetic",
            timeout_sec=20.0,
            on_poll=lambda: _track(backend_proc, backend_descendants),
        )
        if not ok_r:
            raise RuntimeError(f"Backend readiness check failed: {msg_r}")
        ok_cors, msg_cors = _verify_frontend_origin_cors(backend_url, frontend_url)
        if not ok_cors:
            raise RuntimeError(msg_cors)
        _track(backend_proc, backend_descendants)
        print(f"[launcher] Backend healthy, ready & CORS verified ({msg_h}, {msg_r}, {msg_cors}).")

        print(f"[launcher] Starting Next.js frontend ({mode}) on {frontend_url} ...")
        fe_cmd = (
            [npm_exe, "run", "start", "--", "--hostname", args.host, "--port", str(args.frontend_port)]
            if mode == "start"
            else [npm_exe, "run", "dev", "--", "--hostname", args.host, "--port", str(args.frontend_port)]
        )
        frontend_proc = subprocess.Popen(
            fe_cmd,
            cwd=str(DASHBOARD_DIR),
            env=env_frontend,
        )
        _track(frontend_proc, frontend_descendants)

        ok_fe, msg_fe = _wait_http_ok(
            frontend_url,
            timeout_sec=45.0,
            on_poll=lambda: _track(frontend_proc, frontend_descendants),
        )
        if not ok_fe:
            raise RuntimeError(f"Frontend startup check failed: {msg_fe}")
        _track(frontend_proc, frontend_descendants)

        display_url = (
            frontend_url
            if args.backend_port == 8000
            else f"{frontend_url}/?api={backend_url}"
        )
        print("=" * 72)
        print("  AURA DRIVE RESEARCH STUDIO — SIMULATION ONLY (EXPERIMENTAL RESEARCH)")
        print(f"  Dashboard URL : {display_url}")
        print(f"  Backend API   : {backend_url}/api/v1/health")
        print(f"  OpenAPI Docs  : {backend_url}/docs")
        print("=" * 72)

        if args.smoke_seconds > 0:
            print(f"[launcher] Smoke verification succeeded; holding for {args.smoke_seconds:.1f}s before clean exit...")
            time.sleep(args.smoke_seconds)
            exit_code = 0
        else:
            print("[launcher] Press Ctrl+C to stop both services cleanly.")
            while True:
                _track(backend_proc, backend_descendants)
                _track(frontend_proc, frontend_descendants)
                if backend_proc.poll() is not None:
                    raise RuntimeError(f"Backend exited unexpectedly with code {backend_proc.returncode}")
                if frontend_proc.poll() is not None:
                    raise RuntimeError(f"Frontend exited unexpectedly with code {frontend_proc.returncode}")
                time.sleep(0.5)

    except KeyboardInterrupt:
        exit_code = 0
    except Exception as exc:
        print(f"[launcher] ERROR: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        cleanup_ok = _cleanup()
        if not cleanup_ok:
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
