"""Minimal Pipecat pipeline skeleton using Kuih TTS.

The Kuih service itself is tested (see smoke_test.py). Transport, STT
and LLM wiring below follows the Pipecat Daily example shape and needs
a Daily account plus the matching pipecat extras to run:

    pip install "pipecat-ai[daily,openai]" kuih-tts
    export DAILY_API_KEY=... OPENAI_API_KEY=...
    python example_pipecat_pipeline.py
"""
import os

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask, PipelineTaskParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.transports.daily.transport import DailyParams, DailyTransport

from pipecat_tts import KuihTTSService


async def main() -> None:
    transport = DailyTransport(
        os.environ["DAILY_ROOM_URL"],
        os.environ["DAILY_API_KEY"],
        "Kuih Pipecat bot",
        DailyParams(audio_out_enabled=True, transcription_enabled=True),
    )
    stt = OpenAISTTService(api_key=os.environ["OPENAI_API_KEY"])
    llm = OpenAILLMService(api_key=os.environ["OPENAI_API_KEY"])
    tts = KuihTTSService(voice="yeeling", size="fast")

    pipeline = Pipeline([transport.input(), stt, llm, tts, transport.output()])
    task = PipelineTask(pipeline, params=PipelineTaskParams(create_heartbeats=True))
    await task.run(PipelineRunner())


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
