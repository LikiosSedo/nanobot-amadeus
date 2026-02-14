"""Live2D WebSocket server for real-time character animation."""

from __future__ import annotations

import asyncio
import json
import mimetypes
from pathlib import Path

from loguru import logger
from websockets.asyncio.server import serve as ws_serve
from websockets.datastructures import Headers as WsHeaders
from websockets.http11 import Response as WsResponse


class Live2DServer:
    """WebSocket server + static file server for Live2D browser frontend.

    Serves the frontend HTML, Live2D model assets, and TTS audio files via HTTP,
    while pushing emotion/audio events to connected browsers via WebSocket.
    """

    def __init__(
        self,
        model_dir: Path,
        audio_dir: Path,
        frontend_dir: Path,
        port: int = 18791,
    ):
        self.model_dir = Path(model_dir)
        self.audio_dir = Path(audio_dir)
        self.frontend_dir = Path(frontend_dir)
        self.port = port
        self.clients: set = set()
        self._server = None

    async def start(self) -> None:
        """Start the WebSocket + HTTP server."""
        self._server = await ws_serve(
            self._ws_handler, "0.0.0.0", self.port,
            process_request=self._process_request,
        )
        logger.info(f"Live2D server started on port {self.port}")
        await self._server.serve_forever()

    async def _process_request(self, connection, request):
        """Intercept HTTP requests to serve static files; pass WebSocket upgrades through."""
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None

        path = request.path
        if path in ("/", "/index.html"):
            return self._file_response(self.frontend_dir / "index.html", self.frontend_dir)
        if path.startswith("/model/"):
            return self._file_response(self.model_dir / path[7:], self.model_dir)
        if path.startswith("/audio/"):
            return self._file_response(self.audio_dir / path[7:], self.audio_dir)
        return WsResponse(404, "Not Found", WsHeaders(), b"Not Found")

    @staticmethod
    def _file_response(file_path: Path, root: Path) -> WsResponse:
        """Read a file and return an HTTP response (with path-traversal guard)."""
        file_path = file_path.resolve()
        if not file_path.is_relative_to(root.resolve()):
            return WsResponse(403, "Forbidden", WsHeaders(), b"Forbidden")
        if not file_path.is_file():
            return WsResponse(404, "Not Found", WsHeaders(), b"Not Found")
        ct = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        body = file_path.read_bytes()
        return WsResponse(200, "OK", WsHeaders([("Content-Type", ct)]), body)

    async def _ws_handler(self, websocket) -> None:
        """Manage WebSocket connections (clients are receive-only)."""
        self.clients.add(websocket)
        logger.debug(f"Live2D client connected ({len(self.clients)} total)")
        try:
            async for _ in websocket:
                pass
        finally:
            self.clients.discard(websocket)
            logger.debug(f"Live2D client disconnected ({len(self.clients)} total)")

    async def broadcast(self, event: dict) -> None:
        """Push an event to all connected browser clients."""
        if not self.clients:
            return
        data = json.dumps(event)
        await asyncio.gather(*(c.send(data) for c in self.clients), return_exceptions=True)

    async def stop(self) -> None:
        """Stop the server and close all connections."""
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            logger.info("Live2D server stopped")
