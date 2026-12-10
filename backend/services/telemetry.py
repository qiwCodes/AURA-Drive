"""Read-only, bounded fan-out from session workers to WebSocket event loops."""

import asyncio
from collections import deque
from threading import Lock
from time import perf_counter

from backend.contracts import Backpressure, TelemetryMessageV6, WebSocketDiagnostics
from backend.presentation import timings


class TelemetryHub:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._lock = Lock()
        self._active = self._dropped = self._delivered = self._max_depth = 0
        self._send_latency: deque[float] = deque(maxlen=600)

    def connection(self, delta: int) -> None:
        with self._lock:
            self._active += delta

    def buffer(self, *, depth: int = 0, dropped: int = 0) -> None:
        with self._lock:
            self._dropped += dropped
            self._max_depth = max(self._max_depth, depth)

    def delivered(self, latency_ms: float) -> None:
        with self._lock:
            self._delivered += 1
            self._send_latency.append(latency_ms)

    def diagnostics(self) -> WebSocketDiagnostics:
        with self._lock:
            active, dropped, delivered, depth = self._active, self._dropped, self._delivered, self._max_depth
            latency = list(self._send_latency)
        return WebSocketDiagnostics(active_connections=active, total_delivered_messages=delivered,
                                    total_dropped_messages=dropped, max_queue_depth=depth,
                                    queue_capacity=self.capacity, send_latency_ms=timings(latency))


class Subscriber:
    def __init__(self, hub: TelemetryHub, loop: asyncio.AbstractEventLoop, max_hz: float, include_ground_truth: bool) -> None:
        self.hub, self.loop = hub, loop
        self.max_hz, self.include_ground_truth = max_hz, include_ground_truth
        self.queue: asyncio.Queue[TelemetryMessageV6 | None] = asyncio.Queue(maxsize=hub.capacity)
        self._pending: deque[TelemetryMessageV6] = deque()
        self._lock = Lock()
        self._scheduled = self._closed = False
        self._generation = 0
        self._last_published = float("-inf")
        self._queued = 0
        self.dropped_messages = self.delivered_messages = 0
        self._sent_at: deque[float] = deque(maxlen=31)

    def due(self, now: float) -> bool:
        return now - self._last_published >= 1 / self.max_hz

    def offer(self, message: TelemetryMessageV6, now: float) -> None:
        with self._lock:
            if self._closed:
                return
            if message.reset_generation != self._generation:
                self._generation = message.reset_generation
                self._pending.clear()
            if len(self._pending) == self.hub.capacity:
                self._pending.popleft()
                self._drop()
            self._last_published = now
            self._pending.append(message)
            self._schedule()

    def _drop(self) -> None:
        self.dropped_messages += 1
        self.hub.buffer(dropped=1)

    def _schedule(self) -> None:
        if not self._scheduled:
            self._scheduled = True
            try:
                self.loop.call_soon_threadsafe(self._drain)
            except RuntimeError:
                self._closed = True
                self._pending.clear()

    def _drain(self) -> None:
        with self._lock:
            self._scheduled = False
            if self._closed or (self._pending and self._queued != self._generation):
                while not self.queue.empty():
                    self.queue.get_nowait()
                self._queued = self._generation
            if self._closed:
                self.queue.put_nowait(None)
                self._pending.clear()
                return
            while self._pending:
                if self.queue.full():
                    self.queue.get_nowait()
                    self._drop()
                self.queue.put_nowait(self._pending.popleft())
            self.hub.buffer(depth=self.queue.qsize())

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._schedule()

    def is_current(self, message: TelemetryMessageV6) -> bool:
        with self._lock:
            return not self._closed and message.reset_generation == self._generation

    async def next_message(self) -> TelemetryMessageV6 | None:
        while True:
            if self._sent_at:
                deadline = self._sent_at[-1] + 1 / self.max_hz
                # A timer can wake before the pacing deadline on Windows.
                while (delay := deadline - perf_counter()) > 0:
                    await asyncio.sleep(delay)
            message = await self.queue.get()
            if message is None or self.is_current(message):
                return message

    def prepare(self, message: TelemetryMessageV6, now: float) -> TelemetryMessageV6:
        with self._lock:
            delivered = self.delivered_messages + 1
            recent = [time for time in self._sent_at if now - time <= 5]
            send_hz = len(recent) / (now - recent[0]) if recent and now > recent[0] else 0.0
            pressure = Backpressure(queue_depth=self.queue.qsize(), queue_capacity=self.hub.capacity,
                                    dropped_messages=self.dropped_messages, delivered_messages=delivered, send_hz=send_hz)
        payload = message.payload
        if not self.include_ground_truth:
            payload = payload.model_copy(update={"ground_truth": None})
        return message.model_copy(update={"seq": delivered, "backpressure": pressure, "payload": payload})

    def confirm_delivery(self, sent_at: float, latency_ms: float) -> None:
        self.delivered_messages += 1
        self._sent_at.append(sent_at)
        self.hub.delivered(latency_ms)
