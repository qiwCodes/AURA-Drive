"""Experiment registry queries, recording, comparison, and downloads."""

from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request, Response

from backend.contracts import ExperimentCatalogResponse, ExperimentCompareRequest, ExperimentCompareResponse, ExperimentRecord, ExperimentRequest

router = APIRouter(prefix="/experiments")


@router.get("")
def list_experiments(request: Request, scenario_id: str | None = None, mode: str | None = None, suite: str | None = None,
                     outcome: str | None = None, source: str | None = None,
                     limit: Annotated[int, Query(ge=1, le=1000)] = 100) -> ExperimentCatalogResponse:
    total, records = request.app.state.registry.list(scenario_id=scenario_id, mode=mode, suite=suite, outcome=outcome,
                                                    source=source, limit=limit)
    return ExperimentCatalogResponse(total=total, experiments=records)


@router.post("/record", status_code=201)
def record(body: ExperimentRequest, request: Request) -> ExperimentRecord:
    return request.app.state.sessions.record_experiment(body.session_id, body.notes)


@router.post("/compare")
def compare(body: ExperimentCompareRequest, request: Request) -> ExperimentCompareResponse:
    return request.app.state.registry.compare(body.experiment_ids)


@router.get("/export")
def export(request: Request, format: Literal["json", "csv"] = "json") -> Response:
    mime_type = "text/csv" if format == "csv" else "application/json"
    return Response(request.app.state.registry.export(format), media_type=mime_type,
                    headers={"Content-Disposition": f'attachment; filename="aura_experiments.{format}"'})


@router.get("/{experiment_id}")
def detail(experiment_id: str, request: Request) -> ExperimentRecord:
    return request.app.state.registry.get(experiment_id)
