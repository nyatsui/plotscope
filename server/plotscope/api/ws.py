"""WebSocket event hub for real-time updates, sync events, and browser capture."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from typing import Any

from fastapi import WebSocket


class WebSocketHub:
    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            pass

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, event: str, data: dict[str, Any], *, exclude: WebSocket | None = None) -> None:
        if not self._clients:
            return
        envelope = {
            "event": event,
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "data": data,
        }
        payload = json.dumps(envelope)
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            if ws is exclude:
                continue
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    def broadcast_threadsafe(self, event: str, data: dict[str, Any]) -> None:
        """Emit an event safely from worker threads (e.g. transform executor)."""
        if self._loop is None or self._loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast(event, data), self._loop)
        except RuntimeError:
            pass

    async def request_browser_capture(self, payload: dict[str, Any]) -> bool:
        """Ask the first connected browser client to capture its live plot/dashboard."""
        if not self._clients:
            return False
        ws = next(iter(self._clients))
        try:
            await ws.send_text(
                json.dumps(
                    {
                        "event": "capture_request",
                        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "data": payload,
                    }
                )
            )
            return True
        except Exception:
            self._clients.discard(ws)
            return False
