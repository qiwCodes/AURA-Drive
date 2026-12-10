"""Unit tests for the Phase 06 full-stack local launcher (`tools/launch_research_studio.py`)."""

from __future__ import annotations

import socket
import subprocess
from types import SimpleNamespace

import pytest

from tools import launch_research_studio, run_phase06_browser_qa
from tools.launch_research_studio import _is_port_in_use, _terminate_tree, _wait_http_ok, check_environment


def test_launcher_rejects_non_localhost_bind() -> None:
    errors = check_environment(
        host="0.0.0.0",
        backend_port=18901,
        frontend_port=3000,
        frontend_mode="dev",
    )
    assert any("non-localhost" in e.lower() for e in errors)


def test_launcher_rejects_equal_backend_and_frontend_ports() -> None:
    errors = check_environment(
        host="127.0.0.1",
        backend_port=3000,
        frontend_port=3000,
        frontend_mode="dev",
    )
    assert any("cannot both be 3000" in e for e in errors)


def test_launcher_rejects_disallowed_cors_frontend_port() -> None:
    errors = check_environment(
        host="127.0.0.1",
        backend_port=18911,
        frontend_port=3011,
        frontend_mode="dev",
    )
    assert any("cors allowlist" in e.lower() for e in errors)


def test_launcher_detects_listening_port_conflict() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        busy_port = srv.getsockname()[1]
        assert _is_port_in_use("127.0.0.1", busy_port) is True
        errors = check_environment(
            host="127.0.0.1",
            backend_port=busy_port,
            frontend_port=3001 if busy_port != 3001 else 3000,
            frontend_mode="dev",
        )
        assert any(f":{busy_port}" in e and "already in use" in e for e in errors)


def test_launcher_detects_bound_non_listening_socket_conflict() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        bound_port = sock.getsockname()[1]
        assert _is_port_in_use("127.0.0.1", bound_port) is True


def test_terminate_tree_falls_back_to_kill_and_wait_when_taskkill_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class FakeProc:
        pid = 999991
        _alive = True

        def poll(self):
            return None if self._alive else 1

        def kill(self):
            calls.append("kill")
            self._alive = False

        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout=None):
            calls.append("wait")
            self._alive = False
            return 1

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: (calls.append("taskkill"), SimpleNamespace(returncode=1))[1],
    )
    monkeypatch.setattr("tools.launch_research_studio._snapshot_descendants", lambda pid: [])

    ok = _terminate_tree(FakeProc())  # type: ignore[arg-type]
    assert ok is True
    assert "kill" in calls
    assert "wait" in calls


def test_terminate_tree_cleans_surviving_descendants_even_after_parent_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    child_calls: list[str] = []

    class FakeChild:
        pid = 999992
        _running = True

        def is_running(self) -> bool:
            return self._running

        def terminate(self) -> None:
            child_calls.append("child_terminate")
            self._running = False

        def kill(self) -> None:
            child_calls.append("child_kill")
            self._running = False

    class ExitedParent:
        pid = 999990

        def poll(self):
            return 0  # already exited!

        def kill(self):
            raise AssertionError("parent already exited")

        def wait(self, timeout=None):
            return 0

    child = FakeChild()
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=128))
    monkeypatch.setattr("tools.launch_research_studio._snapshot_descendants", lambda pid: [])
    monkeypatch.setattr("psutil.wait_procs", lambda procs, timeout=None: (list(procs), []))

    ok = _terminate_tree(ExitedParent(), tracked_descendants=[child])  # type: ignore[arg-type]
    assert ok is True
    assert "child_terminate" in child_calls


def test_wait_http_ok_invokes_on_poll_before_readiness(monkeypatch: pytest.MonkeyPatch) -> None:
    poll_ticks: list[int] = []

    def _fail_urlopen(*_args, **_kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", _fail_urlopen)
    monkeypatch.setattr("tools.launch_research_studio.time.sleep", lambda _s: None)

    ok, _msg = _wait_http_ok(
        "http://127.0.0.1:18999/api/v1/health",
        timeout_sec=0.05,
        on_poll=lambda: poll_ticks.append(1),
    )
    assert ok is False
    assert len(poll_ticks) >= 1


def test_launcher_main_returns_nonzero_when_teardown_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.returncode = 0

        def poll(self):
            return None

    pids = iter([91001, 91002])
    monkeypatch.setattr(launch_research_studio, "check_environment", lambda **_kw: [])
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: DummyProc(next(pids)))
    monkeypatch.setattr(launch_research_studio, "_snapshot_descendants", lambda _pid: [])
    monkeypatch.setattr(launch_research_studio, "_wait_http_ok", lambda *_a, **_kw: (True, "HTTP 200"))
    monkeypatch.setattr(launch_research_studio, "_verify_frontend_origin_cors", lambda *_a, **_kw: (True, "CORS OK"))
    monkeypatch.setattr(launch_research_studio, "_terminate_tree", lambda *_a, **_kw: False)

    rc = launch_research_studio.main(
        ["--host", "127.0.0.1", "--backend-port", "18921", "--frontend-port", "3000", "--smoke-seconds", "0.01"]
    )
    assert rc == 1


def test_qa_runner_returns_nonzero_when_teardown_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.returncode = 0

        def poll(self):
            return None

    pids = iter([92001, 92002])
    monkeypatch.setattr(run_phase06_browser_qa, "_pick_free_port", lambda _h, cands: cands[0])
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: DummyProc(next(pids)))
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: SimpleNamespace(returncode=0))
    monkeypatch.setattr(run_phase06_browser_qa, "_snapshot_descendants", lambda _pid: [])
    monkeypatch.setattr(run_phase06_browser_qa, "_wait_http_ok", lambda *_a, **_kw: (True, "HTTP 200"))
    monkeypatch.setattr(run_phase06_browser_qa, "_verify_frontend_origin_cors", lambda *_a, **_kw: (True, "CORS OK"))
    monkeypatch.setattr(run_phase06_browser_qa, "_terminate_tree", lambda *_a, **_kw: False)
    monkeypatch.setattr("sys.argv", ["run_phase06_browser_qa.py", "--e2e-only"])

    rc = run_phase06_browser_qa.main()
    assert rc == 1
