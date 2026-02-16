"""Channel manager for coordinating chat channels."""

from __future__ import annotations

import asyncio
import random
import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from loguru import logger

from nanobot.bus.events import OutboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.channels.base import BaseChannel
from nanobot.config.schema import Config

if TYPE_CHECKING:
    from nanobot.live2d.server import Live2DServer
    from nanobot.providers.tts import TTSProvider
    from nanobot.session.manager import SessionManager

_EMOTION_ALIASES: dict[str, str] = {
    "excited": "happy",
    "cheerful": "happy",
    "joyful": "happy",
    "embarrassed": "shy",
    "flustered": "shy",
    "bashful": "shy",
    "annoyed": "angry",
    "irritated": "angry",
    "frustrated": "angry",
    "melancholy": "sad",
    "lonely": "sad",
    "upset": "sad",
    "shocked": "surprised",
    "astonished": "surprised",
    "curious": "thinking",
    "confused": "thinking",
    "pondering": "thinking",
    "playful": "teasing",
    "mischievous": "teasing",
    "smug": "teasing",
    "calm": "neutral",
    "gentle": "neutral",
    "serious": "neutral",
    "warm": "happy",
    "tender": "shy",
}

_TRANSLATE_PROMPT = """\
将以下文本翻译成中文。保持角色语气和风格不变,只翻译语言。直接输出翻译结果,不要任何解释。

{text}"""


class ChannelManager:
    """
    Manages chat channels and coordinates message routing.

    Responsibilities:
    - Initialize enabled channels (Telegram, WhatsApp, etc.)
    - Start/stop channels
    - Route outbound messages
    - Optionally synthesize TTS audio for outbound messages
    """

    def __init__(self, config: Config, bus: MessageBus, session_manager: "SessionManager | None" = None):
        self.config = config
        self.bus = bus
        self.session_manager = session_manager
        self.channels: dict[str, BaseChannel] = {}
        self._dispatch_task: asyncio.Task | None = None
        self._tts: TTSProvider | None = None
        self._tts_dry_run: bool = config.tts.dry_run
        self._voice_buffer: dict[str, str] = {}
        self._voice_tasks: dict[str, asyncio.Task] = {}
        self._live2d: Live2DServer | None = None
        self._sticker_dir: Path | None = self._find_sticker_dir()

        self._init_tts()
        self._init_channels()

    def _init_tts(self) -> None:
        """Initialize TTS provider from config."""
        from nanobot.providers.tts import create_tts_provider
        tts_cfg = self.config.tts
        # Fall back to providers.dashscope API key for TTS
        if tts_cfg.provider == "dashscope" and not tts_cfg.dashscope_api_key:
            ds_key = self.config.providers.dashscope.api_key
            if ds_key:
                tts_cfg = tts_cfg.model_copy(update={"dashscope_api_key": ds_key})
        self._tts = create_tts_provider(tts_cfg)
        if self._tts:
            logger.info(f"TTS enabled (provider: {self._tts.name})")
            tts_dir = Path.home() / ".nanobot" / "media" / "tts"
            tts_dir.mkdir(parents=True, exist_ok=True)

    _last_sticker: dict[str, str] = {}  # emotion -> last picked path

    def _find_sticker_dir(self) -> Path | None:
        """Find the sticker directory from skill metadata."""
        from nanobot.agent.skills import SkillsLoader

        loader = SkillsLoader(self.config.workspace_path)
        for skill in loader.list_skills(filter_unavailable=False):
            meta = loader.get_skill_metadata(skill["name"]) or {}
            nanobot_meta = loader._parse_nanobot_metadata(meta.get("metadata", ""))
            sticker_rel = nanobot_meta.get("stickers")
            if sticker_rel:
                sticker_path = Path(skill["path"]).parent / sticker_rel
                if sticker_path.is_dir():
                    logger.info(f"Sticker dir: {sticker_path} (skill: {skill['name']})")
                    return sticker_path
        return None

    def _pick_sticker(self, emotion: str) -> str | None:
        """Pick a random sticker for the given emotion, avoiding repeats."""
        if not self._sticker_dir:
            return None
        key = emotion.lower().strip()
        key = _EMOTION_ALIASES.get(key, key)
        folder = self._sticker_dir / key
        if not folder.is_dir():
            return None
        stickers = list(folder.glob("*.webp"))
        if not stickers:
            return None
        last = self._last_sticker.get(key)
        if len(stickers) > 1 and last:
            stickers = [s for s in stickers if str(s) != last]
        pick = str(random.choice(stickers))
        self._last_sticker[key] = pick
        return pick

    @staticmethod
    def _parse_voice_tags(content: str) -> tuple[str, str, str] | None:
        """Parse <voice emotion="...">...</voice> and <text>...</text>.

        Returns (voice_text, text_content, emotion) or None.
        The </text> closing tag is optional (LLMs sometimes omit it).
        """
        voice_match = re.search(
            r'<voice\s+emotion="([^"]*)">\s*(.*?)\s*</voice>', content, re.DOTALL
        )
        text_match = re.search(r'<text>\s*(.*?)(?:</text>|$)', content, re.DOTALL)
        if voice_match and text_match:
            return voice_match.group(2).strip(), text_match.group(1).strip(), voice_match.group(1)
        return None

    @staticmethod
    def _strip_voice_markers(content: str) -> str:
        """Remove all voice/text XML tags and 🎙️ format lines from content."""
        # Remove <voice ...>...</voice> blocks
        content = re.sub(
            r'<voice\s+emotion="[^"]*">.*?</voice>', '', content, flags=re.DOTALL
        )
        # Remove residual <voice>, </voice>, <text>, </text> tags
        content = re.sub(r'</?(?:voice|text)[^>]*>', '', content)
        # Remove 🎙️ [...] ... lines (old dry-run format)
        content = re.sub(r'🎙️\s*\[.*?\].*', '', content)
        # Collapse excessive blank lines
        content = re.sub(r'\n{3,}', '\n\n', content)
        return content.strip()

    @staticmethod
    def _extract_japanese(content: str) -> tuple[str, str]:
        """Strip all trailing Japanese lines from content.

        Returns (text_without_japanese, japanese_text).
        Scans from bottom, collects consecutive Japanese lines (skipping blanks).
        """
        if not content:
            return content, ""
        jp_pattern = re.compile(r'[\u3040-\u309f]')
        lines = content.strip().split('\n')
        boundary = len(lines)
        jp_lines: list[str] = []
        for i in range(len(lines) - 1, -1, -1):
            line = lines[i].strip()
            if not line:
                continue
            if jp_pattern.search(line):
                jp_lines.append(line)
                boundary = i
            else:
                break
        if not jp_lines:
            return content, ""
        remaining = '\n'.join(lines[:boundary]).strip()
        japanese = '\n'.join(reversed(jp_lines))
        return remaining or content, japanese

    async def _synthesize_voice(self, voice_text: str) -> str | None:
        """Synthesize voice text to audio file. Returns file path or None."""
        if not self._tts or not voice_text:
            return None
        # Add trailing ～ for natural speech ending (avoid abrupt cutoff)
        if voice_text and not voice_text.rstrip().endswith(("～", "〜", "ー", "…", "。")):
            voice_text = voice_text.rstrip() + "～"
        tts_dir = Path.home() / ".nanobot" / "media" / "tts"
        output_path = tts_dir / f"{uuid.uuid4().hex}.mp3"
        result = await self._tts.synthesize(voice_text, output_path)
        if result:
            logger.debug(f"TTS audio: {result}")
        return str(result) if result else None

    def _init_channels(self) -> None:
        """Initialize channels based on config."""

        # Telegram channel
        if self.config.channels.telegram.enabled:
            try:
                from nanobot.channels.telegram import TelegramChannel
                self.channels["telegram"] = TelegramChannel(
                    self.config.channels.telegram,
                    self.bus,
                    groq_api_key=self.config.providers.groq.api_key,
                    session_manager=self.session_manager,
                )
                logger.info("Telegram channel enabled")
            except ImportError as e:
                logger.warning(f"Telegram channel not available: {e}")

        # WhatsApp channel
        if self.config.channels.whatsapp.enabled:
            try:
                from nanobot.channels.whatsapp import WhatsAppChannel
                self.channels["whatsapp"] = WhatsAppChannel(
                    self.config.channels.whatsapp, self.bus
                )
                logger.info("WhatsApp channel enabled")
            except ImportError as e:
                logger.warning(f"WhatsApp channel not available: {e}")

        # Discord channel
        if self.config.channels.discord.enabled:
            try:
                from nanobot.channels.discord import DiscordChannel
                self.channels["discord"] = DiscordChannel(
                    self.config.channels.discord, self.bus
                )
                logger.info("Discord channel enabled")
            except ImportError as e:
                logger.warning(f"Discord channel not available: {e}")

        # Feishu channel
        if self.config.channels.feishu.enabled:
            try:
                from nanobot.channels.feishu import FeishuChannel
                self.channels["feishu"] = FeishuChannel(
                    self.config.channels.feishu, self.bus
                )
                logger.info("Feishu channel enabled")
            except ImportError as e:
                logger.warning(f"Feishu channel not available: {e}")

        # Mochat channel
        if self.config.channels.mochat.enabled:
            try:
                from nanobot.channels.mochat import MochatChannel

                self.channels["mochat"] = MochatChannel(
                    self.config.channels.mochat, self.bus
                )
                logger.info("Mochat channel enabled")
            except ImportError as e:
                logger.warning(f"Mochat channel not available: {e}")

        # DingTalk channel
        if self.config.channels.dingtalk.enabled:
            try:
                from nanobot.channels.dingtalk import DingTalkChannel
                self.channels["dingtalk"] = DingTalkChannel(
                    self.config.channels.dingtalk, self.bus
                )
                logger.info("DingTalk channel enabled")
            except ImportError as e:
                logger.warning(f"DingTalk channel not available: {e}")

        # Email channel
        if self.config.channels.email.enabled:
            try:
                from nanobot.channels.email import EmailChannel
                self.channels["email"] = EmailChannel(
                    self.config.channels.email, self.bus
                )
                logger.info("Email channel enabled")
            except ImportError as e:
                logger.warning(f"Email channel not available: {e}")

        # Slack channel
        if self.config.channels.slack.enabled:
            try:
                from nanobot.channels.slack import SlackChannel
                self.channels["slack"] = SlackChannel(
                    self.config.channels.slack, self.bus
                )
                logger.info("Slack channel enabled")
            except ImportError as e:
                logger.warning(f"Slack channel not available: {e}")

        # QQ channel
        if self.config.channels.qq.enabled:
            try:
                from nanobot.channels.qq import QQChannel
                self.channels["qq"] = QQChannel(
                    self.config.channels.qq,
                    self.bus,
                )
                logger.info("QQ channel enabled")
            except ImportError as e:
                logger.warning(f"QQ channel not available: {e}")

        # Voice channel (microphone + speaker)
        if self.config.voice.enabled:
            try:
                from nanobot.channels.voice import VoiceChannel
                self.channels["voice"] = VoiceChannel(
                    self.config.voice,
                    self.bus,
                    groq_api_key=self.config.providers.groq.api_key,
                )
                logger.info("Voice channel enabled")
            except ImportError as e:
                logger.warning(f"Voice channel not available: {e}")

    async def _start_channel(self, name: str, channel: BaseChannel) -> None:
        """Start a channel and log any exceptions."""
        try:
            await channel.start()
        except Exception as e:
            logger.error(f"Failed to start channel {name}: {e}")

    async def start_all(self) -> None:
        """Start all channels and the outbound dispatcher."""
        if not self.channels:
            logger.warning("No channels enabled")
            return

        # Start outbound dispatcher
        self._dispatch_task = asyncio.create_task(self._dispatch_outbound())

        # Start channels
        tasks = []
        for name, channel in self.channels.items():
            logger.info(f"Starting {name} channel...")
            tasks.append(asyncio.create_task(self._start_channel(name, channel)))

        # Wait for all to complete (they should run forever)
        await asyncio.gather(*tasks, return_exceptions=True)

    async def stop_all(self) -> None:
        """Stop all channels and the dispatcher."""
        logger.info("Stopping all channels...")

        # Stop dispatcher
        if self._dispatch_task:
            self._dispatch_task.cancel()
            try:
                await self._dispatch_task
            except asyncio.CancelledError:
                pass

        # Stop all channels
        for name, channel in self.channels.items():
            try:
                await channel.stop()
                logger.info(f"Stopped {name} channel")
            except Exception as e:
                logger.error(f"Error stopping {name}: {e}")

    async def _dispatch_outbound(self) -> None:
        """Dispatch outbound messages to the appropriate channel.

        Structured path: when the LLM returns <voice>/<text> tags, send
        translated text + synthesized voice as separate messages (no debounce).

        Fallback path: translate full response + debounced voice (existing logic).
        """
        logger.info("Outbound dispatcher started")

        while True:
            try:
                msg = await asyncio.wait_for(
                    self.bus.consume_outbound(),
                    timeout=1.0
                )

                channel = self.channels.get(msg.channel)
                if not channel:
                    logger.warning(f"Unknown channel: {msg.channel}")
                    continue

                full_response = msg.content or ""

                # Try structured voice tags first (always, regardless of TTS)
                parsed = self._parse_voice_tags(full_response)
                if parsed:
                    voice_text, text_content, emotion = parsed
                    # Strip remaining <voice>/<text> tags and 🎙️ lines
                    text_content = self._strip_voice_markers(text_content)
                    logger.info(f"Structured voice mode (emotion={emotion})")

                    # Send translated text
                    translated = await self._translate(text_content)
                    msg.content = translated or text_content
                    try:
                        await channel.send(msg)
                    except Exception as e:
                        logger.error(f"Error sending text to {msg.channel}: {e}")

                    # Send sticker based on emotion
                    sticker_path = self._pick_sticker(emotion)
                    if sticker_path:
                        sticker_msg = OutboundMessage(
                            channel=msg.channel,
                            chat_id=msg.chat_id,
                            content="",
                            media=[sticker_path],
                            reply_to=None,
                            metadata=msg.metadata,
                        )
                        try:
                            await channel.send(sticker_msg)
                        except Exception as e:
                            logger.error(f"Error sending sticker to {msg.channel}: {e}")

                    # Voice: dry run sends text preview, normal mode synthesizes
                    audio_path = None
                    if voice_text and self._tts_dry_run:
                        preview_msg = OutboundMessage(
                            channel=msg.channel,
                            chat_id=msg.chat_id,
                            content=f"🎙️ [{emotion}] {voice_text}",
                            reply_to=msg.reply_to,
                            metadata=msg.metadata,
                        )
                        try:
                            await channel.send(preview_msg)
                        except Exception as e:
                            logger.error(f"Error sending voice preview to {msg.channel}: {e}")
                    elif voice_text and self._tts:
                        audio_path = await self._synthesize_voice(voice_text)
                        if audio_path:
                            voice_msg = OutboundMessage(
                                channel=msg.channel,
                                chat_id=msg.chat_id,
                                content="",
                                media=[audio_path],
                                reply_to=msg.reply_to,
                                metadata=msg.metadata,
                            )
                            try:
                                await channel.send(voice_msg)
                            except Exception as e:
                                logger.error(f"Error sending voice to {msg.channel}: {e}")
                    # Broadcast to Live2D frontend
                    if self._live2d:
                        l2d_audio = f"/audio/{Path(audio_path).name}" if audio_path else None
                        await self._live2d.broadcast({
                            "type": "response",
                            "emotion": emotion,
                            "audio": l2d_audio,
                            "voice_text": voice_text,
                            "text": text_content,
                        })
                else:
                    # Fallback: strip any leaked tags before sending
                    clean = self._strip_voice_markers(full_response)
                    translated = await self._translate(clean)
                    msg.content = translated or clean
                    try:
                        await channel.send(msg)
                    except Exception as e:
                        logger.error(f"Error sending to {msg.channel}: {e}")

                    if self._tts and clean:
                        chat_key = f"{msg.channel}:{msg.chat_id}"
                        self._voice_buffer[chat_key] = (
                            self._voice_buffer.get(chat_key, "") + "\n" + clean
                        ).strip()
                        old_task = self._voice_tasks.pop(chat_key, None)
                        if old_task:
                            old_task.cancel()
                        self._voice_tasks[chat_key] = asyncio.create_task(
                            self._debounced_voice(channel, msg, chat_key)
                        )

            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _llm_call(self, prompt: str, max_tokens: int = 300) -> str:
        """Quick LLM call for translation / voice composition."""
        provider = self.config.get_provider()
        if not provider or not provider.api_key:
            return ""

        api_base = self.config.get_api_base() or "https://api.openai.com/v1"
        api_base = api_base.rstrip("/")

        model = self.config.agents.defaults.model
        parts = model.split("/", 1)
        if len(parts) > 1 and parts[0].lower() in (
            "openai", "anthropic", "gemini", "deepseek",
        ):
            model = parts[1]

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                r = await client.post(
                    f"{api_base}/chat/completions",
                    headers={"Authorization": f"Bearer {provider.api_key}"},
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": max_tokens,
                        "temperature": 0.3,
                    },
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.warning(f"LLM call failed: {e}")
            return ""

    async def _translate(self, text: str) -> str:
        """Translate response to Chinese. Returns original if translation fails."""
        if not text:
            return text
        result = await self._llm_call(_TRANSLATE_PROMPT.format(text=text), max_tokens=2000)
        return result or text

    async def _debounced_voice(
        self, channel: BaseChannel, msg: OutboundMessage, chat_key: str
    ) -> None:
        """Wait for all response chunks, then send one voice message."""
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return  # Newer chunk arrived, this task is replaced
        text = self._voice_buffer.pop(chat_key, "")
        self._voice_tasks.pop(chat_key, None)
        if text:
            await self._send_voice_followup(channel, msg, text)

    async def _send_voice_followup(
        self, channel: BaseChannel, orig_msg: OutboundMessage, text_response: str
    ) -> None:
        """Synthesize original Japanese response to voice and send."""
        try:
            logger.info(f"TTS input: {text_response[:80]}...")
            audio_path = await self._synthesize_voice(text_response)
            if audio_path:
                voice_msg = OutboundMessage(
                    channel=orig_msg.channel,
                    chat_id=orig_msg.chat_id,
                    content="",
                    media=[audio_path],
                    reply_to=orig_msg.reply_to,
                )
                await channel.send(voice_msg)
        except Exception as e:
            logger.error(f"Voice follow-up failed: {e}")

    def get_channel(self, name: str) -> BaseChannel | None:
        """Get a channel by name."""
        return self.channels.get(name)

    def get_status(self) -> dict[str, Any]:
        """Get status of all channels."""
        return {
            name: {
                "enabled": True,
                "running": channel.is_running
            }
            for name, channel in self.channels.items()
        }

    @property
    def enabled_channels(self) -> list[str]:
        """Get list of enabled channel names."""
        return list(self.channels.keys())
