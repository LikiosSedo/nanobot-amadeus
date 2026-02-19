"""Text-to-Speech providers."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
from loguru import logger


class TTSProvider(ABC):
    """Abstract base class for TTS providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    async def synthesize(self, text: str, output_path: Path) -> Path | None:
        """Synthesize text to audio file. Returns path on success, None on failure."""
        pass


class EdgeTTSProvider(TTSProvider):
    """Free TTS using Microsoft Edge's online TTS service."""

    name = "edge"

    def __init__(self, voice: str = "en-US-AriaNeural", rate: str = "+0%", pitch: str = "+0Hz"):
        self.voice = voice
        self.rate = rate
        self.pitch = pitch

    async def synthesize(self, text: str, output_path: Path) -> Path | None:
        try:
            import edge_tts
        except ImportError:
            logger.error("edge-tts not installed. Run: pip install edge-tts")
            return None

        try:
            communicate = edge_tts.Communicate(text, self.voice, rate=self.rate, pitch=self.pitch)
            await communicate.save(str(output_path))
            return output_path
        except Exception as e:
            logger.error(f"Edge TTS synthesis failed: {e}")
            return None


class OpenAITTSProvider(TTSProvider):
    """TTS using OpenAI's audio API."""

    name = "openai"

    def __init__(
        self,
        api_key: str = "",
        model: str = "tts-1",
        voice: str = "nova",
        api_base: str = "https://api.openai.com/v1",
    ):
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.api_base = api_base.rstrip("/")

    async def synthesize(self, text: str, output_path: Path) -> Path | None:
        if not self.api_key:
            logger.error("OpenAI API key not configured for TTS")
            return None

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                r = await client.post(
                    f"{self.api_base}/audio/speech",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model, "input": text, "voice": self.voice},
                )
                r.raise_for_status()
                output_path.write_bytes(r.content)
                return output_path
        except Exception as e:
            logger.error(f"OpenAI TTS synthesis failed: {e}")
            return None


class GPTSoVITSProvider(TTSProvider):
    """TTS using a local GPT-SoVITS server for voice cloning."""

    name = "gptsovits"

    def __init__(
        self,
        api_url: str = "http://localhost:9880",
        ref_audio_path: str = "",
        ref_text: str = "",
        language: str = "en",
    ):
        self.api_url = api_url.rstrip("/")
        self.ref_audio_path = ref_audio_path
        self.ref_text = ref_text
        self.language = language

    async def synthesize(self, text: str, output_path: Path) -> Path | None:
        try:
            payload: dict[str, Any] = {
                "text": text,
                "text_lang": self.language,
            }
            if self.ref_audio_path:
                payload["ref_audio_path"] = self.ref_audio_path
            if self.ref_text:
                payload["prompt_text"] = self.ref_text
                payload["prompt_lang"] = self.language

            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.post(f"{self.api_url}/tts", json=payload)
                r.raise_for_status()
                output_path.write_bytes(r.content)
                return output_path
        except Exception as e:
            logger.error(f"GPT-SoVITS synthesis failed: {e}")
            return None


class DashScopeTTSProvider(TTSProvider):
    """TTS using Alibaba DashScope CosyVoice (cloud, low latency).

    Uses the websockets library directly (async) to avoid a binary
    compatibility bug in websocket-client on macOS ARM.
    """

    name = "dashscope"

    WS_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/inference"

    def __init__(
        self,
        api_key: str = "",
        model: str = "cosyvoice-v3-flash",
        voice: str = "longshu",
    ):
        self.api_key = api_key
        self.model = model
        self.voice = voice

    async def synthesize(self, text: str, output_path: Path) -> Path | None:
        if not self.api_key:
            logger.error("DashScope API key not configured for TTS")
            return None
        try:
            import websockets
        except ImportError:
            logger.error("websockets not installed. Run: pip install websockets")
            return None

        import json
        import uuid

        task_id = uuid.uuid4().hex
        headers = {"Authorization": f"Bearer {self.api_key}"}
        audio_chunks = bytearray()

        try:
            async with websockets.connect(
                self.WS_URL, additional_headers=headers, close_timeout=5,
            ) as ws:
                # run-task
                await ws.send(json.dumps({
                    "header": {
                        "action": "run-task",
                        "task_id": task_id,
                        "streaming": "duplex",
                    },
                    "payload": {
                        "model": self.model,
                        "task_group": "audio",
                        "task": "tts",
                        "function": "SpeechSynthesizer",
                        "input": {},
                        "parameters": {
                            "text_type": "PlainText",
                            "voice": self.voice,
                            "format": "mp3",
                            "sample_rate": 22050,
                        },
                    },
                }))

                # continue-task (send text)
                await ws.send(json.dumps({
                    "header": {
                        "action": "continue-task",
                        "task_id": task_id,
                        "streaming": "duplex",
                    },
                    "payload": {"input": {"text": text}},
                }))

                # finish-task
                await ws.send(json.dumps({
                    "header": {
                        "action": "finish-task",
                        "task_id": task_id,
                        "streaming": "duplex",
                    },
                    "payload": {"input": {}},
                }))

                # Collect audio frames
                async for msg in ws:
                    if isinstance(msg, bytes):
                        audio_chunks.extend(msg)
                    else:
                        data = json.loads(msg)
                        event = data.get("header", {}).get("event", "")
                        if event == "task-failed":
                            err = data["header"].get("error_message", "unknown")
                            logger.error(f"DashScope TTS failed: {err}")
                            return None
                        if event == "task-finished":
                            break

            if audio_chunks:
                output_path.write_bytes(audio_chunks)
                return output_path
            return None
        except Exception as e:
            logger.error(f"DashScope TTS synthesis failed: {e}")
            return None


class Qwen3TTSProvider(TTSProvider):
    """TTS using Qwen3-TTS local model with voice cloning on Apple Silicon (MPS)."""

    name = "qwen3"

    def __init__(
        self,
        model_path: str = "",
        ref_audio: str = "",
        ref_text: str = "",
        language: str = "Japanese",
    ):
        self.model_path = str(Path(model_path).expanduser()) if model_path else ""
        self.ref_audio = str(Path(ref_audio).expanduser()) if ref_audio else ""
        self.ref_text = ref_text
        self.language = language
        self._model = None
        self._prompt_items = None

    def _load_model(self) -> None:
        """Lazy-load model on first call."""
        if self._model is not None:
            return
        try:
            import torch
            from qwen_tts import Qwen3TTSModel

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            logger.info(f"Loading Qwen3-TTS from {self.model_path} on {device}...")
            self._model = Qwen3TTSModel.from_pretrained(
                self.model_path,
                dtype=torch.float32,
                attn_implementation="sdpa",
                device_map=device,
            )
            # Pre-compute voice clone prompt for efficiency
            if self.ref_audio:
                self._prompt_items = self._model.create_voice_clone_prompt(
                    ref_audio=self.ref_audio,
                    ref_text=self.ref_text or None,
                )
                logger.info("Voice clone prompt cached")
            logger.info("Qwen3-TTS model loaded")
        except Exception as e:
            logger.error(f"Failed to load Qwen3-TTS: {e}")
            self._model = None

    async def synthesize(self, text: str, output_path: Path) -> Path | None:
        try:
            import asyncio

            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, self._synthesize_sync, text, output_path)
            return result
        except Exception as e:
            logger.error(f"Qwen3-TTS synthesis failed: {e}")
            return None

    def _synthesize_sync(self, text: str, output_path: Path) -> Path | None:
        """Synchronous synthesis (run in executor to avoid blocking event loop)."""
        import soundfile as sf

        self._load_model()
        if self._model is None:
            return None

        if self._prompt_items:
            wavs, sr = self._model.generate_voice_clone(
                text=text,
                language=self.language,
                voice_clone_prompt=self._prompt_items,
            )
        elif self.ref_audio:
            wavs, sr = self._model.generate_voice_clone(
                text=text,
                language=self.language,
                ref_audio=self.ref_audio,
                ref_text=self.ref_text or None,
            )
        else:
            logger.error("Qwen3-TTS: no reference audio configured")
            return None

        # Write as WAV (change extension)
        wav_path = output_path.with_suffix(".wav")
        sf.write(str(wav_path), wavs[0], sr)
        return wav_path


class FishAudioTTSProvider(TTSProvider):
    """TTS using Fish Audio S1 cloud voice cloning API."""

    name = "fish"
    API_URL = "https://api.fish.audio/v1/tts"

    def __init__(
        self,
        api_key: str = "",
        ref_audio: str = "",
        ref_text: str = "",
        model: str = "s1",
        api_base: str = "",
        proxy: str = "",
    ):
        self.api_key = api_key
        self.api_url = f"{api_base.rstrip('/')}/v1/tts" if api_base else self.API_URL
        self.ref_text = ref_text
        self.model = model
        self.proxy = proxy or None
        self._ref_audio_bytes: bytes | None = None
        if ref_audio:
            p = Path(ref_audio).expanduser()
            if p.is_file():
                self._ref_audio_bytes = p.read_bytes()
                logger.info(f"Fish Audio: cached reference audio ({len(self._ref_audio_bytes)} bytes)")
            else:
                logger.warning(f"Fish Audio: reference audio not found: {p}")

    async def synthesize(self, text: str, output_path: Path) -> Path | None:
        if not self.api_key:
            logger.error("Fish Audio API key not configured")
            return None
        try:
            import ormsgpack
        except ImportError:
            logger.error("ormsgpack not installed. Run: pip install ormsgpack")
            return None

        try:
            payload: dict[str, Any] = {
                "text": text,
                "format": "mp3",
            }
            if self._ref_audio_bytes:
                ref: dict[str, Any] = {"audio": self._ref_audio_bytes}
                if self.ref_text:
                    ref["text"] = self.ref_text
                payload["references"] = [ref]

            body = ormsgpack.packb(payload)
            async with httpx.AsyncClient(timeout=120.0, proxy=self.proxy) as client:
                r = await client.post(
                    self.api_url,
                    content=body,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/msgpack",
                        "model": self.model,
                    },
                )
                r.raise_for_status()
                output_path.write_bytes(r.content)
                return output_path
        except Exception as e:
            logger.error(f"Fish Audio TTS synthesis failed: {type(e).__name__}: {e}")
            return None


def create_tts_provider(config: Any) -> TTSProvider | None:
    """Factory: create a TTS provider from config."""
    if not getattr(config, "enabled", False):
        return None

    provider = getattr(config, "provider", "edge")

    if provider == "edge":
        return EdgeTTSProvider(
            voice=config.voice,
            rate=config.rate,
            pitch=config.pitch,
        )
    elif provider == "openai":
        return OpenAITTSProvider(
            api_key=config.openai_api_key,
            model=config.openai_model,
            voice=config.openai_voice,
        )
    elif provider == "gptsovits":
        return GPTSoVITSProvider(
            api_url=config.gptsovits_api_url,
            ref_audio_path=config.gptsovits_ref_audio,
            ref_text=config.gptsovits_ref_text,
        )
    elif provider == "dashscope":
        return DashScopeTTSProvider(
            api_key=config.dashscope_api_key,
            model=config.dashscope_model,
            voice=config.dashscope_voice,
        )
    elif provider == "qwen3":
        return Qwen3TTSProvider(
            model_path=config.qwen3_model_path,
            ref_audio=config.qwen3_ref_audio,
            ref_text=config.qwen3_ref_text,
            language=config.qwen3_language,
        )
    elif provider == "fish":
        return FishAudioTTSProvider(
            api_key=config.fish_api_key,
            ref_audio=config.fish_ref_audio,
            ref_text=config.fish_ref_text,
            model=config.fish_model,
            api_base=config.fish_api_base,
            proxy=config.fish_proxy,
        )
    else:
        logger.warning(f"Unknown TTS provider: {provider}")
        return None
