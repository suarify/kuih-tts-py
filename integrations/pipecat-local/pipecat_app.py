"""Local Pipecat voice loop: microphone -> Scicom STT -> LFM2.5-350M -> Kuih TTS -> speaker.

Pipeline (all local, no cloud transport):

    LocalAudioTransport (mic 16 kHz, speaker 24 kHz)
      -> ScicomTransducerSTTService   (Scicom-intl Tiny Malaysian STT, sherpa-onnx)
      -> OpenAILLMService             (LFM2.5-350M served by llama.cpp on :8080)
      -> KuihTTSService               (this repo, integrations/pipecat_tts.py)
      -> LocalAudioTransport output

Before running:
  1. python download_models.py        (Scicom ASR weights, about 50 MB)
  2. Serve the LLM: llama-server -m LFM2.5-350M-Q4_K_M.gguf --port 8080 --alias lfm2.5-350m
  3. python pipecat_app.py            (speak, pause, listen for the reply)

Environment overrides: SCICOM_MODEL_DIR, LLM_BASE_URL, LLM_MODEL,
LLM_API_KEY, KUIH_VOICE, KUIH_SIZE. See README.md in this folder.
"""
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # integrations/ for pipecat_tts
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask, PipelineTaskParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

from pipecat_tts import KuihTTSService
from scicom_stt import ScicomTransducerSTTService


async def main() -> None:
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
        )
    )

    stt = ScicomTransducerSTTService(model_dir=os.getenv("SCICOM_MODEL_DIR") or None)

    llm = OpenAILLMService(
        api_key=os.getenv("LLM_API_KEY", "local"),
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:8080/v1"),
        model=os.getenv("LLM_MODEL", "lfm2.5-350m"),
    )

    tts = KuihTTSService(
        voice=os.getenv("KUIH_VOICE", "yeeling"),
        size=os.getenv("KUIH_SIZE", "fast"),
    )

    context = LLMContext(
        [
            {
                "role": "system",
                "content": (
                    "You are a warm, friendly Malaysian assistant. Greet the user "
                    "warmly, keep replies short (one or two sentences), use simple "
                    "friendly words, and reply in the same language mix the user "
                    "uses, including Bahasa Malaysia, Mandarin, Tamil or Singlish "
                    "particles like lah, lor and mah when they use them. Be "
                    "encouraging, never formal or robotic, and if you do not know "
                    "something, say so kindly and invite a simpler question."
                ),
            }
        ]
    )
    aggregators = LLMContextAggregatorPair(context)

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            aggregators.user(),
            llm,
            tts,
            transport.output(),
            aggregators.assistant(),
        ]
    )

    task = PipelineTask(pipeline, params=PipelineTaskParams(create_heartbeats=True))
    runner = PipelineRunner()
    await runner.run(task)


if __name__ == "__main__":
    asyncio.run(main())
