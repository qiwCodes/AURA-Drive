"""Health, catalog, and diagnostics endpoints."""

import os
from time import monotonic
from typing import Literal

from fastapi import APIRouter, Request, Response

from backend.config import FROZEN_SEGMENTATION_CHECKPOINT
from backend.contracts import DiagnosticsResponse, HardwareResponse, HealthResponse, ModelRegistryResponse, ReadinessResponse, ScenarioCatalogResponse, ScenarioDetailResponse
from backend.presentation import utc_now
from backend.scenarios import SCENARIOS, get_scenario, scenario_catalog

router = APIRouter()


@router.get("/health")
def health(request: Request) -> HealthResponse:
    return HealthResponse(uptime_sec=monotonic() - request.app.state.started, server_pid=os.getpid())


@router.get("/readiness")
def readiness(request: Request, response: Response, profile: Literal["full", "synthetic"] = "full") -> ReadinessResponse:
    state = request.app.state
    hashes = state.frozen_hashes
    checks = {"frozen_hashes_ok": all(entry["match"] for entry in hashes.values()), "scenarios_loaded": len(SCENARIOS),
              "experiment_db_ok": state.registry.healthy(), "hardware_probe_ok": state.diagnostics.probe_ok()}
    digests_ready = checks["frozen_hashes_ok"]
    if profile == "synthetic":
        digests_ready = all(entry["match"] or (
            path == FROZEN_SEGMENTATION_CHECKPOINT and entry["actual"] is None
        ) for path, entry in hashes.items())
    ready = bool(digests_ready and checks["scenarios_loaded"] and checks["experiment_db_ok"] and checks["hardware_probe_ok"])
    if not ready:
        response.status_code = 503
    return ReadinessResponse(ready=ready, checks=checks, frozen_hashes=hashes, neural_bridge=state.neural.status())


@router.get("/hardware")
def hardware(request: Request) -> HardwareResponse:
    return request.app.state.diagnostics.hardware()


@router.get("/models")
def models(request: Request) -> ModelRegistryResponse:
    return request.app.state.model_catalog


@router.get("/scenarios")
def scenarios() -> ScenarioCatalogResponse:
    return scenario_catalog()


@router.get("/scenarios/{scenario_id}")
def scenario_detail(scenario_id: str) -> ScenarioDetailResponse:
    return ScenarioDetailResponse(scenario_id=scenario_id, manifest=get_scenario(scenario_id).to_manifest_dict())


@router.get("/diagnostics")
def diagnostics(request: Request) -> DiagnosticsResponse:
    state = request.app.state
    return DiagnosticsResponse(timestamp_utc=utc_now(), uptime_sec=monotonic() - state.started,
                               hardware=state.diagnostics.hardware(), neural_bridge=state.neural.snapshot_stats(),
                               websocket=state.sessions.hub.diagnostics(), active_session_timings=state.sessions.session_timings(),
                               memory_stability_v6=state.diagnostics.memory_stability())
