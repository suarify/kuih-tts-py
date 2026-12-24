"""Pipecat TTS service backed by Kuih TTS.

Usage:

    from pipecat.pipeline.pipeline import Pipeline
    from pipecat_tts import KuihTTSService

    tts = KuihTTSService(voice="yeeling", size="fast")
    pipeline = Pipeline([stt, llm, tts, transport_out])

Requires `pipecat-ai` (see requirements-pipecat.txt). The model for the
chosen voice and size downloads from Hugging Face on first use and then
synthesizes locally on CPU at 24 kHz mono.
"""
import asyncio

import numpy as np
from pipecat.frames.frames import TTSAudioRawFrame
from pipecat.services.tts_service import TTSService

from kuih_tts import SAMPLE_RATE, load_tts


class KuihTTSService(TTSService):
    """Pipecat TTS service using a local Kuih voice."""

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
        sample_rate: int = SAMPLE_RATE,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate, **kwargs)
        self._voice = voice
        self._size = size
        self._speed = speed
        self._pitch = pitch
        self._volume = volume
        self._hf_token = hf_token
        self._model_override = model
        self._file_override = file
        self._sample_rate = sample_rate
        self._tts = None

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

    async def run_tts(self, text: str, context_id: str):
        audio = await asyncio.to_thread(self._speak_sync, text)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        frame_bytes = 960  # 20 ms at 24 kHz mono PCM16
        for i in range(0, len(pcm), frame_bytes):
            yield TTSAudioRawFrame(
                audio=pcm[i:i + frame_bytes],
                sample_rate=self._sample_rate,
                num_channels=1,
                context_id=context_id,
            )
