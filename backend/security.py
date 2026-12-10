"""Trust-boundary checks shared by HTTP, WebSocket, and replay storage."""

import json
from ipaddress import ip_address
import math
from pathlib import Path, PureWindowsPath
import re
from typing import Any
from urllib.parse import urlsplit

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .config import PROVENANCE, SCHEMA_VERSION, is_loopback_host

_LOCAL_ORIGIN = re.compile(r"https?://(?:localhost|127\.0\.0\.1)(?::([0-9]{1,5}))?", re.ASCII | re.IGNORECASE)
_SAFE_PATH_PART = re.compile(r"[A-Za-z0-9_.-]+", re.ASCII)
_WINDOWS_DEVICE_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)), *(f"LPT{i}" for i in range(10))}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details

    def response(self) -> JSONResponse:
        return error_response(self.status, self.code, self.message, self.details)


def error_response(status: int, code: str, message: str, details: Any = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {
        "code": code, "message": message, "details": details,
        "schema_version": SCHEMA_VERSION, "provenance": PROVENANCE,
    }})


def is_local_ws_origin(origin: str | None) -> bool:
    if origin is None:
        return True
    match = _LOCAL_ORIGIN.fullmatch(origin)
    return match is not None and (match[1] is None or 1 <= int(match[1]) <= 65535)


def finite_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("Expected a finite number") from exc
    if not math.isfinite(result):
        raise ValueError("Expected a finite number")
    return result


def safe_relative_parts(value: str) -> tuple[str, ...]:
    parts = tuple(value.split("/"))
    if len(value) > 512 or PureWindowsPath(value).drive or any(
        part in {"", ".", ".."} or len(part) > 255 or part.endswith(".")
        or not _SAFE_PATH_PART.fullmatch(part) or part.split(".")[0].upper() in _WINDOWS_DEVICE_NAMES
        for part in parts
    ):
        raise ApiError(422, "INVALID_PATH", "Use a safe relative path without traversal or drive names.")
    return parts


def safe_path(root: Path, relative: str) -> Path:
    parts = safe_relative_parts(relative)
    try:
        base = root.resolve()
        resolved = base.joinpath(*parts).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ApiError(422, "INVALID_PATH", "The requested path could not be resolved.") from exc
    if not resolved.is_relative_to(base):
        raise ApiError(422, "INVALID_PATH", "The requested path leaves its allowed directory.")
    return resolved


class LocalAccessMiddleware:
    """Enforce loopback access at the ASGI boundary as well as at the launcher."""

    def __init__(self, app: ASGIApp, allow_non_localhost: bool) -> None:
        self.app, self.allow_non_localhost = app, allow_non_localhost

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in {"http", "websocket"} and not self.allow_non_localhost and not _local_scope(scope):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008, "reason": "Loopback access required."})
            else:
                await error_response(403, "LOOPBACK_REQUIRED", "The local server only accepts loopback requests.")(scope, receive, send)
            return
        await self.app(scope, receive, send)


def _local_scope(scope: Scope) -> bool:
    server = scope.get("server")
    for address in (server, scope.get("client")):
        if address:
            try:
                ip_address(address[0])
            except ValueError:
                continue  # In-process ASGI transports can use symbolic addresses.
            if not is_loopback_host(address[0]):
                return False
    hosts = [value.decode("latin-1") for name, value in scope["headers"] if name == b"host"]
    if not hosts:
        return True
    try:
        host = urlsplit("//" + hosts[0])
        port = host.port
    except ValueError:
        return False
    return (len(hosts) == 1 and host.hostname is not None and host.username is None and
            not (host.path or host.query or host.fragment) and port != 0 and
            (is_loopback_host(host.hostname) or bool(server and host.hostname == server[0])))


class RequestBodyLimitMiddleware:
    """Enforce the limit on actual ASGI bytes, including chunked requests."""

    def __init__(self, app: ASGIApp, max_bytes: int, origins: tuple[str, ...]) -> None:
        self.app, self.max_bytes, self.origins = app, max_bytes, origins

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        if scope["method"] not in {"GET", "HEAD", "OPTIONS"} and b"origin" in headers:
            origins = [value.decode("latin-1") for name, value in scope["headers"] if name == b"origin"]
            if len(origins) != 1 or origins[0] not in self.origins:
                await error_response(403, "ORIGIN_FORBIDDEN", "The request origin is outside the local allowlist.")(scope, receive, send)
                return
        too_large = error_response(413, "REQUEST_BODY_TOO_LARGE", "The request body exceeds the configured size limit.")
        try:
            length = int(headers.get(b"content-length", b"0"))
            if length < 0:
                raise ValueError
        except ValueError:
            await error_response(400, "INVALID_CONTENT_LENGTH", "Invalid Content-Length header.")(scope, receive, send)
            return
        if length > self.max_bytes:
            await too_large(scope, receive, send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_bytes:
                await too_large(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        media_type = headers.get(b"content-type", b"").partition(b";")[0].strip().lower()
        if body and (not media_type or media_type == b"application/json" or media_type.endswith(b"+json")):
            try:
                json.loads(body, parse_float=lambda x: finite_float(float(x)), parse_constant=finite_float)
            except (ValueError, RecursionError):
                await error_response(422, "VALIDATION_ERROR", "Expected valid JSON with finite numbers.")(scope, receive, send)
                return

        forwarded = False

        async def read_body():
            nonlocal forwarded
            if forwarded:
                return await receive()
            forwarded = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, read_body, send)
