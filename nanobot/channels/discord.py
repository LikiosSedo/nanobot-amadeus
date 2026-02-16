"""Discord channel implementation using Discord Gateway websocket."""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import websockets
from loguru import logger

from nanobot.bus.events import OutboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.channels.base import BaseChannel
from nanobot.config.schema import DiscordConfig

DISCORD_API_BASE = "https://discord.com/api/v10"
MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024  # 20MB


class DiscordChannel(BaseChannel):
    """Discord channel using Gateway websocket."""

    name = "discord"

    def __init__(self, config: DiscordConfig, bus: MessageBus):
        super().__init__(config, bus)
        self.config: DiscordConfig = config
        self._ws: websockets.WebSocketClientProtocol | None = None
        self._seq: int | None = None
        self._heartbeat_task: asyncio.Task | None = None
        self._typing_tasks: dict[str, asyncio.Task] = {}
        self._http: httpx.AsyncClient | None = None

    async def start(self) -> None:
        """Start the Discord gateway connection."""
        if not self.config.token:
            logger.error("Discord bot token not configured")
            return

        self._running = True
        self._http = httpx.AsyncClient(timeout=30.0)

        while self._running:
            try:
                logger.info("Connecting to Discord gateway...")
                async with websockets.connect(self.config.gateway_url) as ws:
                    self._ws = ws
                    await self._gateway_loop()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"Discord gateway error: {e}")
                if self._running:
                    logger.info("Reconnecting to Discord gateway in 5 seconds...")
                    await asyncio.sleep(5)

    async def stop(self) -> None:
        """Stop the Discord channel."""
        self._running = False
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None
        for task in self._typing_tasks.values():
            task.cancel()
        self._typing_tasks.clear()
        if self._ws:
            await self._ws.close()
            self._ws = None
        if self._http:
            await self._http.aclose()
            self._http = None

    async def send(self, msg: OutboundMessage) -> None:
        """Send a message through Discord REST API."""
        if not self._http:
            logger.warning("Discord HTTP client not initialized")
            return

        url = f"{DISCORD_API_BASE}/channels/{msg.chat_id}/messages"
        headers = {"Authorization": f"Bot {self.config.token}"}

        try:
            # Send text message (skip if empty — voice-only follow-up)
            if msg.content:
                payload: dict[str, Any] = {"content": msg.content}
                if msg.reply_to:
                    payload["message_reference"] = {"message_id": msg.reply_to}
                    payload["allowed_mentions"] = {"replied_user": False}
                for attempt in range(3):
                    try:
                        response = await self._http.post(url, headers=headers, json=payload)
                        if response.status_code == 429:
                            data = response.json()
                            retry_after = float(data.get("retry_after", 1.0))
                            logger.warning(f"Discord rate limited, retrying in {retry_after}s")
                            await asyncio.sleep(retry_after)
                            continue
                        response.raise_for_status()
                        break
                    except Exception as e:
                        if attempt == 2:
                            logger.error(f"Error sending Discord message: {e}")
                        else:
                            await asyncio.sleep(1)

            # Send image attachments (stickers, etc.)
            for media_path in msg.media:
                if media_path.endswith((".webp", ".png", ".jpg", ".jpeg", ".gif")):
                    try:
                        img = Path(media_path)
                        ext = img.suffix.lstrip(".")
                        mime = {"webp": "image/webp", "png": "image/png",
                                "jpg": "image/jpeg", "jpeg": "image/jpeg",
                                "gif": "image/gif"}.get(ext, "application/octet-stream")
                        files = {"files[0]": (img.name, img.read_bytes(), mime)}
                        await self._http.post(
                            url, headers=headers, data={"payload_json": "{}"},
                            files=files,
                        )
                    except Exception as ie:
                        logger.warning(f"Failed to send Discord image: {ie}")

            # Send voice messages
            for media_path in msg.media:
                if media_path.endswith((".mp3", ".ogg", ".wav")):
                    try:
                        await self._send_voice_message(msg.chat_id, media_path)
                    except Exception as ae:
                        logger.warning(f"Failed to send Discord voice message: {ae}")
        finally:
            await self._stop_typing(msg.chat_id)

    async def _gateway_loop(self) -> None:
        """Main gateway loop: identify, heartbeat, dispatch events."""
        if not self._ws:
            return

        async for raw in self._ws:
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning(f"Invalid JSON from Discord gateway: {raw[:100]}")
                continue

            op = data.get("op")
            event_type = data.get("t")
            seq = data.get("s")
            payload = data.get("d")

            if seq is not None:
                self._seq = seq

            if op == 10:
                # HELLO: start heartbeat and identify
                interval_ms = payload.get("heartbeat_interval", 45000)
                await self._start_heartbeat(interval_ms / 1000)
                await self._identify()
            elif op == 0 and event_type == "READY":
                logger.info("Discord gateway READY")
            elif op == 0 and event_type == "MESSAGE_CREATE":
                await self._handle_message_create(payload)
            elif op == 7:
                # RECONNECT: exit loop to reconnect
                logger.info("Discord gateway requested reconnect")
                break
            elif op == 9:
                # INVALID_SESSION: reconnect
                logger.warning("Discord gateway invalid session")
                break

    async def _identify(self) -> None:
        """Send IDENTIFY payload."""
        if not self._ws:
            return

        identify = {
            "op": 2,
            "d": {
                "token": self.config.token,
                "intents": self.config.intents,
                "properties": {
                    "os": "nanobot",
                    "browser": "nanobot",
                    "device": "nanobot",
                },
            },
        }
        await self._ws.send(json.dumps(identify))

    async def _start_heartbeat(self, interval_s: float) -> None:
        """Start or restart the heartbeat loop."""
        if self._heartbeat_task:
            self._heartbeat_task.cancel()

        async def heartbeat_loop() -> None:
            while self._running and self._ws:
                payload = {"op": 1, "d": self._seq}
                try:
                    await self._ws.send(json.dumps(payload))
                except Exception as e:
                    logger.warning(f"Discord heartbeat failed: {e}")
                    break
                await asyncio.sleep(interval_s)

        self._heartbeat_task = asyncio.create_task(heartbeat_loop())

    async def _handle_message_create(self, payload: dict[str, Any]) -> None:
        """Handle incoming Discord messages."""
        author = payload.get("author") or {}
        if author.get("bot"):
            return

        sender_id = str(author.get("id", ""))
        channel_id = str(payload.get("channel_id", ""))
        content = payload.get("content") or ""

        if not sender_id or not channel_id:
            return

        if not self.is_allowed(sender_id):
            return

        content_parts = [content] if content else []
        media_paths: list[str] = []
        media_dir = Path.home() / ".nanobot" / "media"

        for attachment in payload.get("attachments") or []:
            url = attachment.get("url")
            filename = attachment.get("filename") or "attachment"
            size = attachment.get("size") or 0
            if not url or not self._http:
                continue
            if size and size > MAX_ATTACHMENT_BYTES:
                content_parts.append(f"[attachment: {filename} - too large]")
                continue
            try:
                media_dir.mkdir(parents=True, exist_ok=True)
                file_path = media_dir / f"{attachment.get('id', 'file')}_{filename.replace('/', '_')}"
                resp = await self._http.get(url)
                resp.raise_for_status()
                file_path.write_bytes(resp.content)
                media_paths.append(str(file_path))
                content_parts.append(f"[attachment: {file_path}]")
            except Exception as e:
                logger.warning(f"Failed to download Discord attachment: {e}")
                content_parts.append(f"[attachment: {filename} - download failed]")

        reply_to = (payload.get("referenced_message") or {}).get("id")

        await self._start_typing(channel_id)

        await self._handle_message(
            sender_id=sender_id,
            chat_id=channel_id,
            content="\n".join(p for p in content_parts if p) or "[empty message]",
            media=media_paths,
            metadata={
                "message_id": str(payload.get("id", "")),
                "guild_id": payload.get("guild_id"),
                "reply_to": reply_to,
            },
        )

    async def _send_voice_message(self, channel_id: str, audio_path: str) -> None:
        """Send audio as a native Discord voice message (OGG Opus, flags=8192)."""
        if not self._http:
            return

        ogg_path = await self._convert_to_ogg_opus(audio_path)
        if not ogg_path:
            return

        ogg_bytes = Path(ogg_path).read_bytes()
        file_size = len(ogg_bytes)
        duration_secs = self._get_audio_duration(ogg_path)
        waveform = self._generate_waveform(ogg_path)
        headers = {"Authorization": f"Bot {self.config.token}"}

        # Step 1: Request upload URL
        resp = await self._http.post(
            f"{DISCORD_API_BASE}/channels/{channel_id}/attachments",
            headers={**headers, "Content-Type": "application/json"},
            json={"files": [{"filename": "voice-message.ogg", "file_size": file_size, "id": "0"}]},
        )
        resp.raise_for_status()
        upload_url = resp.json()["attachments"][0]["upload_url"]
        upload_filename = resp.json()["attachments"][0]["upload_filename"]

        # Step 2: Upload OGG file
        resp = await self._http.put(
            upload_url,
            headers={"Content-Type": "audio/ogg"},
            content=ogg_bytes,
        )
        resp.raise_for_status()

        # Step 3: Send voice message
        resp = await self._http.post(
            f"{DISCORD_API_BASE}/channels/{channel_id}/messages",
            headers={**headers, "Content-Type": "application/json"},
            json={
                "flags": 8192,
                "attachments": [{
                    "id": "0",
                    "filename": "voice-message.ogg",
                    "uploaded_filename": upload_filename,
                    "duration_secs": duration_secs,
                    "waveform": waveform,
                }],
            },
        )
        resp.raise_for_status()
        logger.debug(f"Discord voice message sent ({duration_secs:.1f}s)")

    @staticmethod
    async def _convert_to_ogg_opus(audio_path: str) -> str | None:
        """Convert audio file to OGG Opus format using PyAV."""
        try:
            import av

            ogg_path = str(Path(audio_path).with_suffix(".ogg"))
            in_c = av.open(audio_path)
            in_s = in_c.streams.audio[0]
            out_c = av.open(ogg_path, "w")
            out_s = out_c.add_stream("libopus", rate=48000)
            out_s.layout = "mono"
            for frame in in_c.decode(in_s):
                frame.pts = None
                for pkt in out_s.encode(frame):
                    out_c.mux(pkt)
            for pkt in out_s.encode(None):
                out_c.mux(pkt)
            out_c.close()
            in_c.close()
            return ogg_path
        except Exception as e:
            logger.error(f"OGG Opus conversion failed: {e}")
            return None

    @staticmethod
    def _get_audio_duration(ogg_path: str) -> float:
        """Get audio duration in seconds."""
        try:
            import av
            c = av.open(ogg_path)
            duration = float(c.duration) / av.time_base if c.duration else 0.0
            c.close()
            return duration
        except Exception:
            return 0.0

    @staticmethod
    def _generate_waveform(ogg_path: str) -> str:
        """Generate base64-encoded waveform (256 bytes) for Discord voice message preview."""
        import base64

        try:
            import av
            import numpy as np

            c = av.open(ogg_path)
            samples = []
            for frame in c.decode(audio=0):
                arr = frame.to_ndarray()
                if arr.ndim > 1:
                    arr = arr.mean(axis=0)
                samples.append(arr)
            c.close()

            if not samples:
                return base64.b64encode(bytes(256)).decode()

            audio = np.concatenate(samples)
            audio = np.abs(audio)
            # Downsample to 256 points
            chunk_size = max(1, len(audio) // 256)
            points = []
            for i in range(256):
                start = i * chunk_size
                end = min(start + chunk_size, len(audio))
                if start < len(audio):
                    points.append(int(min(255, audio[start:end].max() * 255)))
                else:
                    points.append(0)
            return base64.b64encode(bytes(points)).decode()
        except Exception:
            return base64.b64encode(bytes(256)).decode()

    async def _start_typing(self, channel_id: str) -> None:
        """Start periodic typing indicator for a channel."""
        await self._stop_typing(channel_id)

        async def typing_loop() -> None:
            url = f"{DISCORD_API_BASE}/channels/{channel_id}/typing"
            headers = {"Authorization": f"Bot {self.config.token}"}
            while self._running:
                try:
                    await self._http.post(url, headers=headers)
                except Exception:
                    pass
                await asyncio.sleep(8)

        self._typing_tasks[channel_id] = asyncio.create_task(typing_loop())

    async def _stop_typing(self, channel_id: str) -> None:
        """Stop typing indicator for a channel."""
        task = self._typing_tasks.pop(channel_id, None)
        if task:
            task.cancel()
