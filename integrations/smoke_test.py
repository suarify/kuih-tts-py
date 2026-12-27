"""Smoke test both plugins. Run with both requirement files installed:

    pip install kuih-tts -r requirements-livekit.txt -r requirements-pipecat.txt
    python smoke_test.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


async def test_livekit():
    from livekit_tts import KuihTTS

    tts = KuihTTS(voice="yeeling", size="fast")
    total = 0
    frames = 0
    async for audio in tts.synthesize("Selamat pagi, saya dari Kuala Lumpur."):
        total += len(bytes(audio.frame.data))  # int16 memoryview to bytes
        frames += 1
    print(f"livekit: {frames} frames, {total} pcm bytes")
    assert frames > 0 and total > 10000


async def test_pipecat():
    from pipecat_tts import KuihTTSService

    svc = KuihTTSService(voice="yeeling", size="fast")
    total = 0
    frames = 0
    async for frame in svc.run_tts("Selamat pagi, saya dari Kuala Lumpur.", "test-context"):
        total += len(frame.audio)
        frames += 1
    print(f"pipecat: {frames} frames, {total} pcm bytes")
    assert frames > 0 and total > 10000


async def main():
    await test_livekit()
    await test_pipecat()
    print("INTEGRATIONS SMOKE OK")


if __name__ == "__main__":
    asyncio.run(main())
