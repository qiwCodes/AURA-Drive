"""Replay catalog, verified load, and cursor controls."""

from fastapi import APIRouter, Request

from backend.contracts import ReplayCatalogResponse, ReplayControlRequest, ReplayLoadRequest, ReplaySaveRequest, SessionStateResponse

router = APIRouter(prefix="/replays")


@router.get("")
def list_replays(request: Request) -> ReplayCatalogResponse:
    return ReplayCatalogResponse(replays=request.app.state.replays.list())


@router.post("/save")
def save(body: ReplaySaveRequest, request: Request) -> dict:
    return request.app.state.sessions.save_replay_from_session(
        body.session_id, body.filename, include_phase07_metadata=body.include_phase07_metadata,
    )


@router.post("/load")
def load(body: ReplayLoadRequest, request: Request) -> SessionStateResponse:
    return request.app.state.sessions.load_replay_session(body.replay_id)


@router.post("/{session_id}/control")
def playback_control(session_id: str, body: ReplayControlRequest, request: Request) -> SessionStateResponse:
    return request.app.state.sessions.replay_control(session_id, body)
