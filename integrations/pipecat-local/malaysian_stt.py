"""Pipecat STT service using the local Tiny Malaysian STT transducer.

The model is the INT8 sherpa-onnx export from
your own model folder (encoder,
decoder and joiner ONNX files plus tokens). Recognition is offline per
utterance: Pipecat hands this service one VAD segment of PCM16 audio
at 16 kHz, and the service returns one TranscriptionFrame.

    from malaysian_stt import MalaysianTransducerSTTService

    stt = MalaysianTransducerSTTService()  # uses ASR_MODEL_DIR / ASR_MODEL_REPO
"""
import asyncio
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sherpa_onnx
from pipecat.frames.frames import TranscriptionFrame
from pipecat.services.stt_service import STTService

try:
    from pipecat.utils.time import time_now_iso8601
except Exception:  # pragma: no cover - older/newer pipecat layouts
    def time_now_iso8601() -> str:
        return datetime.now(timezone.utc).isoformat()

REPO_ID = os.getenv("ASR_MODEL_REPO", "")
MODEL_FILES = ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]
SAMPLE_RATE = 16000


class MalaysianTransducerSTTService(STTService):
    """Malaysian speech-to-text with the local tiny transducer model."""

    def __init__(self, model_dir=None, *, num_threads: int = 2, provider: str = "cpu", **kwargs):
        kwargs.pop("sample_rate", None)
        super().__init__(sample_rate=SAMPLE_RATE, **kwargs)
        self._model_dir = Path(model_dir).expanduser() if model_dir else None
        self._num_threads = num_threads
        self._provider = provider
        self._recognizer = None

    def _resolve_model_dir(self) -> Path:
        if self._model_dir is not None:
            return self._model_dir
        env_dir = os.getenv("ASR_MODEL_DIR")
        if env_dir:
            return Path(env_dir).expanduser()
        local = Path(__file__).resolve().parent / "models" / "malaysian-transducer"
        if local.exists():
            return local
        if REPO_ID:
            from huggingface_hub import snapshot_download

            return Path(
                snapshot_download(
                    repo_id=REPO_ID,
                    allow_patterns=MODEL_FILES,
                )
            )
        raise FileNotFoundError(
            "Malaysian ASR transducer files not found. Place encoder.int8.onnx, "
            "decoder.int8.onnx, joiner.int8.onnx and tokens.txt in "
            "models/malaysian-transducer/, or set ASR_MODEL_DIR to that folder, "
            "or ASR_MODEL_REPO to your model repo id."
        )

    def _load(self):
        if self._recognizer is None:
            base = self._resolve_model_dir()
            missing = [f for f in MODEL_FILES if not (base / f).exists()]
            if missing:
                raise FileNotFoundError(
                    f"ASR model files missing in {base}: {missing}. "
                    "Run download_models.py in this folder first."
                )
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(base / "encoder.int8.onnx"),
                decoder=str(base / "decoder.int8.onnx"),
                joiner=str(base / "joiner.int8.onnx"),
                tokens=str(base / "tokens.txt"),
                num_threads=self._num_threads,
                provider=self._provider,
            )
        return self._recognizer

    def _recognize_sync(self, audio: bytes) -> str:
        samples = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0
        stream = self._load().create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._load().decode_stream(stream)
        return stream.result.text.strip()

    async def run_stt(self, audio: bytes):
        text = await asyncio.to_thread(self._recognize_sync, audio)
        if text:
            yield TranscriptionFrame(text, "", time_now_iso8601())
