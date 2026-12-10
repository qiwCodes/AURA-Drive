"""FastAPI entry point for the simulation-only Research Studio."""

from contextlib import asynccontextmanager
from dataclasses import replace
import logging
from pathlib import Path
import sqlite3
from time import monotonic

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware

from .adapters.neural_singleton import neural_singleton
from .catalog import RECONCILIATION, known_limitations, model_catalog, read_json
from .config import PROVENANCE, SCHEMA_VERSION, Settings, verify_frozen_hashes
from .contracts import ErrorEnvelope
from .routes import experiments, replays, research, sessions, websocket
from .security import ApiError, LocalAccessMiddleware, RequestBodyLimitMiddleware, error_response
from .services.diagnostics import Diagnostics
from .services.experiment_registry import ExperimentRegistry
from .services.replay_service import ReplayService
from .services.session_manager import SessionManager

_LOG = logging.getLogger(__name__)


def create_app(db_path: str | Path | None = None, auto_bootstrap_default: bool = True) -> FastAPI:
    settings = Settings.from_env()
    if db_path is not None:
        settings = replace(settings, db_path=Path(db_path))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = app.state
        state.started = monotonic()
        state.neural = neural_singleton
        state.diagnostics = Diagnostics()
        state.registry = ExperimentRegistry(settings.db_path)
        state.replays = ReplayService(settings.replay_dirs)
        state.sessions = SessionManager(state.registry, state.replays, state.diagnostics, state.neural,
                                        queue_capacity=settings.ws_queue_capacity)
        state.frozen_hashes = await run_in_threadpool(verify_frozen_hashes)
        try:
            reconciliation = await run_in_threadpool(read_json, RECONCILIATION)
        except (OSError, ValueError):
            _LOG.warning("The archived Phase 05 reconciliation ledger is unavailable")
            reconciliation = {}
        state.known_limitations = await run_in_threadpool(known_limitations, reconciliation, state.frozen_hashes)
        state.model_catalog = await run_in_threadpool(model_catalog, state.frozen_hashes, reconciliation, state.known_limitations)
        await run_in_threadpool(state.registry.initialize, settings.artifact_dir, reconciliation)
        state.diagnostics.start()
        try:
            if auto_bootstrap_default:
                await run_in_threadpool(state.sessions.bootstrap)
            yield
        finally:
            await run_in_threadpool(state.sessions.close)
            await run_in_threadpool(state.diagnostics.stop)

    app = FastAPI(title="AURA Drive Research Studio", description=PROVENANCE, version=SCHEMA_VERSION, lifespan=lifespan,
                  responses={status: {"model": ErrorEnvelope} for status in (403, 404, 409, 413, 422)})
    app.state.settings = settings
    app.add_middleware(RequestBodyLimitMiddleware, max_bytes=settings.max_request_body_bytes, origins=settings.cors_origins)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["Content-Type"], expose_headers=["X-Aura-Frame-Step", "X-Aura-Stream-Kind", "X-Aura-Non-Metric",
                                                                      "Content-Disposition"])
    app.add_middleware(LocalAccessMiddleware, allow_non_localhost=settings.allow_non_localhost)

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError):
        return exc.response()

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        details = [{"field": list(error["loc"]), "message": error["msg"], "type": error["type"]} for error in exc.errors()]
        return error_response(422, "VALIDATION_ERROR", "Request validation failed.", details)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
        response = error_response(exc.status_code, code, str(exc.detail))
        response.headers.update(exc.headers or {})
        return response

    @app.exception_handler(sqlite3.Error)
    async def database_error(request: Request, exc: sqlite3.Error):
        _LOG.error("Experiment registry operation failed", exc_info=exc)
        return error_response(503, "EXPERIMENT_DB_UNAVAILABLE", "The local experiment registry could not complete the operation.")

    for module in (research, sessions, replays, experiments):
        app.include_router(module.router, prefix="/api/v1")
    app.include_router(websocket.router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=app.state.settings.host, port=app.state.settings.port, workers=1, ws="websockets-sansio")
