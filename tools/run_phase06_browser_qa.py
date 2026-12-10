"""Managed full-stack runner for Phase 06 Playwright E2E QA + 15-demonstration capture."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.launch_research_studio import (
    DASHBOARD_DIR,
    _is_port_in_use,
    _snapshot_descendants,
    _terminate_tree,
    _verify_frontend_origin_cors,
    _wait_http_ok,
)


def _pick_free_port(host: str, candidates: tuple[int, ...]) -> int:
    for port in candidates:
        if not _is_port_in_use(host, port):
            return port
    raise RuntimeError(f"No free port available among {candidates}")


def main() -> int:
    host = "127.0.0.1"
    backend_port = _pick_free_port(host, (8000, 8001, 8010, 8012))
    frontend_port = _pick_free_port(host, (3000, 3001))
    backend_url = f"http://{host}:{backend_port}"
    frontend_url = f"http://{host}:{frontend_port}"
    studio_entry_url = (
        frontend_url if backend_port == 8000 else f"{frontend_url}/?api={backend_url}"
    )

    venv_py = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_py if venv_py.exists() else Path(sys.executable))
    npm_exe = shutil.which("npm.cmd") or shutil.which("npm") or "npm"
    npx_exe = shutil.which("npx.cmd") or shutil.which("npx") or "npx"
    node_exe = shutil.which("node.exe") or shutil.which("node") or "node"

    env_backend = {
        **os.environ,
        "NO_ALBUMENTATIONS_UPDATE": "1",
        "AURA_BACKEND_HOST": host,
        "AURA_BACKEND_PORT": str(backend_port),
    }
    env_frontend = {
        **os.environ,
        "NEXT_PUBLIC_AURA_API_URL": backend_url,
        "PORT": str(frontend_port),
        "HOSTNAME": host,
    }
    env_pw = {
        **os.environ,
        "AURA_STUDIO_URL": studio_entry_url,
        "AURA_API_URL": backend_url,
    }

    backend_proc: subprocess.Popen[str] | None = None
    frontend_proc: subprocess.Popen[str] | None = None
    backend_desc: dict[int, psutil.Process] = {}
    frontend_desc: dict[int, psutil.Process] = {}

    def _track(proc: subprocess.Popen[str] | None, bucket: dict[int, psutil.Process]) -> None:
        if proc is None:
            return
        for child in _snapshot_descendants(proc.pid):
            bucket[child.pid] = child

    exit_code = 1
    try:
        print(f"[qa] Starting FastAPI backend on {backend_url} ...")
        backend_proc = subprocess.Popen(
            [py_exe, "-m", "uvicorn", "backend.main:app", "--host", host, "--port", str(backend_port)],
            cwd=str(REPO_ROOT),
            env=env_backend,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _track(backend_proc, backend_desc)
        ok_h, msg_h = _wait_http_ok(
            f"{backend_url}/api/v1/health",
            timeout_sec=35.0,
            on_poll=lambda: _track(backend_proc, backend_desc),
        )
        if not ok_h:
            raise RuntimeError(f"Backend health failed: {msg_h}")
        ok_r, msg_r = _wait_http_ok(
            f"{backend_url}/api/v1/readiness?profile=synthetic",
            timeout_sec=25.0,
            on_poll=lambda: _track(backend_proc, backend_desc),
        )
        if not ok_r:
            raise RuntimeError(f"Backend readiness failed: {msg_r}")
        ok_cors, msg_cors = _verify_frontend_origin_cors(backend_url, frontend_url)
        if not ok_cors:
            raise RuntimeError(msg_cors)
        _track(backend_proc, backend_desc)

        print(f"[qa] Starting Next.js production server on {frontend_url} (entry: {studio_entry_url}) ...")
        frontend_proc = subprocess.Popen(
            [npm_exe, "run", "start", "--", "--hostname", host, "--port", str(frontend_port)],
            cwd=str(DASHBOARD_DIR),
            env=env_frontend,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _track(frontend_proc, frontend_desc)
        ok_fe, msg_fe = _wait_http_ok(
            frontend_url,
            timeout_sec=40.0,
            on_poll=lambda: _track(frontend_proc, frontend_desc),
        )
        if not ok_fe:
            raise RuntimeError(f"Frontend startup failed: {msg_fe}")
        _track(frontend_proc, frontend_desc)

        e2e_rc = 0
        if "--demos-only" not in sys.argv:
            print("[qa] Running Playwright E2E test suite (1920x1080 + 1366x768)...")
            e2e_res = subprocess.run(
                [npx_exe, "playwright", "test"],
                cwd=str(DASHBOARD_DIR),
                env=env_pw,
                check=False,
            )
            e2e_rc = e2e_res.returncode
            print(f"[qa] Playwright E2E exit code: {e2e_rc}")

        if "--e2e-only" in sys.argv:
            exit_code = 0 if e2e_rc == 0 else 1
        else:
            print("[qa] Capturing all 15 verified demonstrations + walkthrough video...")
            demo_res = subprocess.run(
                [node_exe, "e2e/capture_demos.mjs"],
                cwd=str(DASHBOARD_DIR),
                env=env_pw,
                check=False,
            )
            print(f"[qa] Demo capture exit code: {demo_res.returncode}")
            exit_code = 0 if (e2e_rc == 0 and demo_res.returncode == 0) else 1
    finally:
        print("[qa] Shutting down owned backend & frontend process trees...")
        ok_fe = _terminate_tree(frontend_proc, list(frontend_desc.values()))
        ok_be = _terminate_tree(backend_proc, list(backend_desc.values()))
        if not (ok_fe and ok_be):
            print("[qa] ERROR: Owned child process tree failed clean teardown.", file=sys.stderr)
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
