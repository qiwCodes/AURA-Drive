"""Local, read-only WebSocket telemetry."""

import asyncio
from time import perf_counter

from anyio import CancelScope
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from backend.config import is_loopback_host
from backend.security import ApiError, finite_float, is_local_ws_origin

router = APIRouter()


@router.websocket("/ws/v1/sessions/{session_id}/telemetry")
async def telemetry(websocket: WebSocket, session_id: str, max_hz: float = 15.0, include_ground_truth: bool = True) -> None:
    state = websocket.app.state
    origins = websocket.headers.getlist("origin")
    remote_without_origin = (not origins and state.settings.allow_non_localhost and websocket.client is not None
                             and not is_loopback_host(websocket.client.host))
    if len(origins) > 1 or remote_without_origin or not is_local_ws_origin(origins[0] if origins else None):
        await websocket.close(code=1008, reason="WebSocket telemetry requires a local origin.")
        return
    try:
        rate = max(1.0, min(30.0, finite_float(max_hz)))
        session = state.sessions.get(session_id)
    except (ApiError, ValueError):
        await websocket.close(code=1008, reason="Invalid telemetry session or query parameters.")
        return

    async def send_messages() -> None:
        while (message := await subscriber.next_message()) is not None:
            start = perf_counter()
            prepared = subscriber.prepare(message, start)
            await websocket.send_json(prepared.model_dump(mode="json"))
            subscriber.confirm_delivery(start, (perf_counter() - start) * 1000)

    tasks = set()
    subscriber = None
    try:
        with CancelScope(shield=True):
            subscriber = await run_in_threadpool(session.subscribe, asyncio.get_running_loop(), rate, include_ground_truth)
        await websocket.accept()
        sender = asyncio.create_task(send_messages(), name="aura-ws-send")
        receiver = asyncio.create_task(websocket.receive(), name="aura-ws-disconnect")
        tasks = {sender, receiver}
        completed, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if sender in completed:
            sender.result()
        if receiver in completed:
            if receiver.result()["type"] != "websocket.disconnect":
                await websocket.close(code=1008, reason="Telemetry sockets accept read-only subscriptions.")
        else:
            await websocket.close(code=1001, reason="The session has closed.")
    except WebSocketDisconnect:
        pass
    except ApiError:
        await websocket.close(code=1008, reason="This session is closed.")
    finally:
        for task in tasks:
            task.cancel()
        with CancelScope(shield=True):
            await asyncio.gather(*tasks, return_exceptions=True)
            if subscriber is not None:
                await run_in_threadpool(session.unsubscribe, subscriber)
