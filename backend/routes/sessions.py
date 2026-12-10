"""Live session controls and frame-keyed inspection endpoints."""

from typing import Annotated

from fastapi import APIRouter, Query, Request, Response

from backend.contracts import CreateSessionRequest, InjectFaultRequest, PerceptionInspectionResponse, PlanningInspectionResponse, SessionCatalogResponse, SessionControlRequest, SessionStateResponse
from backend.services.session_manager import SimulationSession

router = APIRouter(prefix="/sessions")
Step = Annotated[int | None, Query(ge=0)]


@router.get("")
def list_sessions(request: Request) -> SessionCatalogResponse:
    return SessionCatalogResponse(sessions=request.app.state.sessions.list())


@router.post("", status_code=201)
def create_session(body: CreateSessionRequest, request: Request) -> SessionStateResponse:
    return request.app.state.sessions.create(body)


@router.get("/{session_id}/state")
def session_state(session_id: str, request: Request) -> SessionStateResponse:
    session = request.app.state.sessions.get(session_id)
    with session.lock:
        session.require_open()
        return session.state()


@router.delete("/{session_id}")
def delete_session(session_id: str, request: Request) -> dict:
    request.app.state.sessions.delete(session_id)
    return {"deleted": True, "session_id": session_id}


@router.post("/{session_id}/control")
def control(session_id: str, body: SessionControlRequest, request: Request) -> SessionStateResponse:
    return request.app.state.sessions.control(session_id, body)


@router.post("/{session_id}/fault")
def inject_fault(session_id: str, body: InjectFaultRequest, request: Request) -> dict:
    return request.app.state.sessions.inject_fault(session_id, body)


@router.delete("/{session_id}/faults")
def clear_faults(session_id: str, request: Request) -> dict:
    request.app.state.sessions.clear_faults(session_id)
    return {"cleared": True, "session_id": session_id}


@router.get("/{session_id}/perception")
def perception(session_id: str, request: Request, step: Step = None) -> PerceptionInspectionResponse:
    state = request.app.state
    session = state.sessions.get(session_id)
    with session.lock:
        session.require_open()
        return session.perception(step, state.known_limitations)


@router.get("/{session_id}/planning")
def planning(session_id: str, request: Request, step: Step = None) -> PlanningInspectionResponse:
    session = request.app.state.sessions.get(session_id)
    with session.lock:
        session.require_open()
        return session.planning(step)


@router.get("/{session_id}/frames/{kind}.png", response_class=Response, responses={200: {"content": {"image/png": {}}}})
def image(session_id: str, kind: str, request: Request, step: Step = None) -> Response:
    session = request.app.state.sessions.get(session_id)
    with session.lock:
        session.require_open()
        source = session.adapter if isinstance(session, SimulationSession) else session.timeline
        frame_step, png = source.render_png(kind, step)
    return Response(png, media_type="image/png", headers={"X-Aura-Frame-Step": str(frame_step),
                    "X-Aura-Stream-Kind": session.stream_kind, "X-Aura-Non-Metric": "true" if kind == "depth" else "false",
                    "Cache-Control": "no-store"})
