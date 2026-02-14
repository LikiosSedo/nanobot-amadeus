"""Voice channel: microphone input (VAD + STT) → agent → speaker output (TTS audio)."""

from __future__ import annotations

import asyncio
import wave
from pathlib import Path
from typing import Any

from loguru import logger

from nanobot.bus.events import OutboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.channels.base import BaseChannel
from nanobot.config.schema import VoiceConfig

FRAME_DURATION_MS = 30  # webrtcvad requires 10/20/30 ms frames


class VoiceChannel(BaseChannel):
    """
    Real-time voice channel using local microphone and speaker.

    Pipeline:
        mic → VAD → STT (Groq Whisper) → agent → TTS audio → speaker
    """

    name = "voice"

    def __init__(self, config: VoiceConfig, bus: MessageBus, groq_api_key: str = ""):
        super().__init__(config, bus)
        self.config: VoiceConfig = config
        self.groq_api_key = groq_api_key
        self._audio_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._stream: Any = None

    async def start(self) -> None:
        """Start listening on the microphone."""
        try:
            import sounddevice as sd  # noqa: F401
        except ImportError:
            logger.error("sounddevice not installed. Run: pip install sounddevice")
            return

        self._running = True
        sample_rate = self.config.sample_rate
        frame_samples = int(sample_rate * FRAME_DURATION_MS / 1000)
        # 16-bit mono PCM
        blocksize = frame_samples

        def _audio_callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            if status:
                logger.debug(f"sounddevice status: {status}")
            # indata is numpy int16 array — convert to raw bytes
            self._audio_queue.put_nowait(bytes(indata))

        import sounddevice as sd

        self._stream = sd.RawInputStream(
            samplerate=sample_rate,
            blocksize=blocksize,
            dtype="int16",
            channels=1,
            callback=_audio_callback,
            device=self.config.input_device,
        )
        self._stream.start()
        logger.info(f"Voice channel listening (rate={sample_rate}, frame={FRAME_DURATION_MS}ms)")

        await self._vad_loop()

    async def stop(self) -> None:
        """Stop the voice channel."""
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    async def send(self, msg: OutboundMessage) -> None:
        """Play attached audio files through the speaker."""
        for media_path in msg.media:
            if media_path.endswith((".mp3", ".ogg", ".wav")):
                await self._play_audio(Path(media_path))

    # ------------------------------------------------------------------
    # VAD loop
    # ------------------------------------------------------------------

    async def _vad_loop(self) -> None:
        """Consume audio frames, detect speech boundaries, trigger STT."""
        vad = self._create_vad()
        if vad is None:
            logger.error("No VAD backend available (install webrtcvad or torch)")
            return

        sample_rate = self.config.sample_rate
        frame_bytes = int(sample_rate * FRAME_DURATION_MS / 1000) * 2  # 16-bit = 2 bytes/sample
        silence_limit = self.config.vad_silence_ms
        min_speech_ms = self.config.vad_min_speech_ms

        speech_buf: bytearray = bytearray()
        is_speaking = False
        silence_ms = 0

        while self._running:
            try:
                chunk = await asyncio.wait_for(self._audio_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            # Pad/trim to exact frame size
            if len(chunk) < frame_bytes:
                chunk = chunk + b"\x00" * (frame_bytes - len(chunk))
            elif len(chunk) > frame_bytes:
                chunk = chunk[:frame_bytes]

            voiced = vad(chunk)

            if voiced:
                speech_buf.extend(chunk)
                silence_ms = 0
                is_speaking = True
            elif is_speaking:
                silence_ms += FRAME_DURATION_MS
                speech_buf.extend(chunk)
                if silence_ms >= silence_limit:
                    duration_ms = len(speech_buf) / 2 * 1000 / sample_rate
                    if duration_ms >= min_speech_ms:
                        asyncio.create_task(self._process_utterance(bytes(speech_buf)))
                    speech_buf = bytearray()
                    is_speaking = False
                    silence_ms = 0

    def _create_vad(self) -> Any:
        """Create a VAD callable: chunk(bytes) → bool. Prefers Silero, falls back to webrtcvad."""
        # Try Silero (needs torch)
        try:
            import torch  # noqa: F401
            model, utils = torch.hub.load(
                "snakers4/silero-vad", "silero_vad", trust_repo=True
            )
            (get_speech_ts, *_rest) = utils
            threshold = self.config.vad_threshold
            sr = self.config.sample_rate

            def _silero_vad(chunk: bytes) -> bool:
                audio = torch.frombuffer(chunk, dtype=torch.int16).float() / 32768.0
                prob = model(audio, sr).item()
                return prob >= threshold

            logger.info("Using Silero VAD (torch detected)")
            return _silero_vad
        except Exception:
            pass

        # Fallback: webrtcvad
        try:
            import webrtcvad
            v = webrtcvad.Vad(2)  # aggressiveness 0-3
            sr = self.config.sample_rate

            def _webrtc_vad(chunk: bytes) -> bool:
                return v.is_speech(chunk, sr)

            logger.info("Using webrtcvad")
            return _webrtc_vad
        except ImportError:
            logger.error("No VAD: install webrtcvad (pip install webrtcvad)")
            return None

    # ------------------------------------------------------------------
    # STT
    # ------------------------------------------------------------------

    async def _process_utterance(self, audio_bytes: bytes) -> None:
        """Write utterance to WAV → transcribe → publish to bus."""
        wav_path = Path.home() / ".nanobot" / "media" / "voice_input.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_wav(wav_path, audio_bytes)

        from nanobot.providers.transcription import GroqTranscriptionProvider
        transcriber = GroqTranscriptionProvider(api_key=self.groq_api_key)
        text = await transcriber.transcribe(wav_path)
        if not text or not text.strip():
            return

        logger.info(f"Voice STT: {text[:80]}")
        await self._handle_message(
            sender_id="voice_user",
            chat_id="voice",
            content=text,
        )

    def _write_wav(self, path: Path, pcm: bytes) -> None:
        """Write raw PCM bytes as a WAV file."""
        sr = self.config.sample_rate
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm)

    # ------------------------------------------------------------------
    # Audio playback
    # ------------------------------------------------------------------

    async def _play_audio(self, path: Path) -> None:
        """Play an audio file through the system speaker."""
        if not path.is_file():
            return

        try:
            import numpy as np
            import sounddevice as sd
        except ImportError:
            logger.error("sounddevice/numpy not installed")
            return

        try:
            # Decode mp3/ogg via pydub if needed, WAV via wave
            if path.suffix in (".mp3", ".ogg"):
                try:
                    from pydub import AudioSegment
                    seg = AudioSegment.from_file(str(path))
                    seg = seg.set_channels(1).set_frame_rate(24000).set_sample_width(2)
                    raw = seg.raw_data
                    sr = seg.frame_rate
                except ImportError:
                    logger.error("pydub not installed for mp3/ogg playback")
                    return
            else:
                with wave.open(str(path), "rb") as wf:
                    sr = wf.getframerate()
                    raw = wf.readframes(wf.getnframes())

            audio = np.frombuffer(raw, dtype=np.int16)
            sd.play(audio, samplerate=sr, device=self.config.output_device)
            sd.wait()
        except Exception as e:
            logger.error(f"Audio playback failed: {e}")
