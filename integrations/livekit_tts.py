"""LiveKit Agents TTS plugin backed by Kuih TTS.

Usage:

    from livekit_tts import KuihTTS

    tts = KuihTTS(voice="yeeling", size="fast")
    stream = tts.synthesize("Selamat pagi, saya dari Kuala Lumpur.")
    async for audio in stream:
        play(audio.frame.data)  # 24 kHz mono PCM16 frames

Requires `livekit-agents` (see requirements-livekit.txt). The model for
the chosen voice and size downloads from Hugging Face on first use and
then synthesizes locally on CPU.
"""
import asyncio
import uuid

import numpy as np
from livekit import rtc
from livekit.agents.tts import TTSCapabilities, TTS, ChunkedStream

from kuih_tts import SAMPLE_RATE, load_tts


class _KuihChunkedStream(ChunkedStream):
    def __init__(self, *, tts, input_text, conn_options):
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._kuih = tts

    async def _run(self, output_emitter) -> None:
        output_emitter.initialize(
            request_id=str(uuid.uuid4()),
            sample_rate=SAMPLE_RATE,
            num_channels=1,
            mime_type="audio/pcm",
        )
        audio = await asyncio.to_thread(self._kuih._speak_sync, self._input_text)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        frame_bytes = 960  # 20 ms at 24 kHz mono PCM16
        for i in range(0, len(pcm), frame_bytes):
            chunk = pcm[i:i + frame_bytes]
            output_emitter.push_frame(
                rtc.AudioFrame(
                    data=chunk,
                    sample_rate=SAMPLE_RATE,
                    num_channels=1,
                    samples_per_channel=len(chunk) // 2,
                )
            )


class KuihTTS(TTS):
    """LiveKit Agents TTS plugin using a local Kuih voice."""

    def __init__(
        self,
        voice: str = "yeeling",
        size: str = "fast",
        *,
        speed: float = 1.0,
        pitch: float = None,
        volume: float = 1.0,
        hf_token: str = None,
        model: str = None,
        file: str = None,
    ):
        super().__init__(
            capabilities=TTSCapabilities(streaming=False),
            sample_rate=SAMPLE_RATE,
            num_channels=1,
        )
        self._voice = voice
        self._size = size
        self._speed = speed
        self._pitch = pitch
        self._volume = volume
        self._hf_token = hf_token
        self._model_override = model
        self._file_override = file
        self._tts = None

    @property
    def model(self) -> str:
        return f"{self._voice}-{self._size}"

    @property
    def provider(self) -> str:
        return "kuih"

    def _load(self):
        if self._tts is None:
            self._tts = load_tts(
                voice=self._voice,
                size=self._size,
                model=self._model_override,
                file=self._file_override,
                hf_token=self._hf_token,
            )
        return self._tts

    def _speak_sync(self, text: str):
        kwargs = {"speed": self._speed, "volume": self._volume}
        if self._pitch is not None:
            kwargs["pitch"] = self._pitch
        audio, _sr = self._load().speak(text, **kwargs)
        return audio

    def synthesize(self, text: str, *, conn_options=None):
        from livekit.agents.types import APIConnectOptions

        return _KuihChunkedStream(
            tts=self,
            input_text=text,
            conn_options=conn_options or APIConnectOptions(),
        )
