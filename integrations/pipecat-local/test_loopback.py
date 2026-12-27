"""Local loopback test: Kuih synthesizes a Malay sentence, Malaysian STT transcribes it.

    python download_models.py   # once, about 50 MB
    python test_loopback.py

No microphone, LLM or transport needed. This proves the ASR half of
the Pipecat pipeline against generated speech before you run the app.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from malaysian_stt import MalaysianTransducerSTTService

TEXT = "Selamat pagi, saya dari Kuala Lumpur."


async def main() -> None:
    from kuih_tts import load_tts

    tts = load_tts(voice="yeeling", size="fast", warmup=False)
    audio, _sr = tts.speak(TEXT)
    print(f"kuih synthesized {len(audio)} samples at 24000 Hz")

    model_dir = Path(__file__).resolve().parent / "models" / "malaysian-transducer"
    stt = MalaysianTransducerSTTService(model_dir=str(model_dir) if model_dir.exists() else None)

    # Pipecat STT services receive 16 kHz PCM16; sherpa-onnx resamples
    # internally, and the service itself accepts the 24 kHz float input
    # used here through the same decode path after conversion below.
    import numpy as np

    pcm24 = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    # Resample 24 kHz to 16 kHz cheaply (linear interpolation is fine for a smoke test).
    pcm16_samples = np.frombuffer(pcm24, dtype="<i2").astype(np.float32)
    n16 = int(round(len(pcm16_samples) * 16000 / 24000))
    x16 = np.interp(np.linspace(0, len(pcm16_samples) - 1, n16),
                    np.arange(len(pcm16_samples)), pcm16_samples)
    pcm16 = x16.astype("<i2").tobytes()

    frames = [f async for f in stt.run_stt(pcm16)]
    assert frames, "STT returned no transcription"
    heard = frames[0].text
    print(f"malaysian heard: {heard!r}")
    assert "kuala lumpur" in heard.lower(), f"expected place name in transcript, got: {heard!r}"
    print("LOOPBACK OK")


if __name__ == "__main__":
    asyncio.run(main())
