"""Local Pipecat voice loop: microphone -> Malaysian STT -> your local LLM -> Kuih TTS -> speaker.

Pipeline (all local, no cloud transport):

    LocalAudioTransport (mic 16 kHz, speaker 24 kHz)
      -> MalaysianTransducerSTTService   (Suarify/malaysian-stt-transducer-onnx, sherpa-onnx)
      -> OpenAILLMService             (your local LLM served by llama.cpp on :8080)
      -> KuihTTSService               (this repo, integrations/pipecat_tts.py)
      -> LocalAudioTransport output

Before running:
  1. python download_models.py        (Malaysian ASR weights, about 50 MB)
  2. Serve the LLM: llama-server -m your-model-q4_k_m.gguf --port 8080 --alias your-local-llm
  3. python pipecat_app.py            (speak, pause, listen for the reply)

Environment overrides: ASR_MODEL_DIR, LLM_BASE_URL, LLM_MODEL,
LLM_API_KEY, KUIH_VOICE, KUIH_SIZE. See README.md in this folder.
"""
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # integrations/ for pipecat_tts
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask, PipelineTaskParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.turns.user_start.min_words_user_turn_start_strategy import (
    MinWordsUserTurnStartStrategy,
)
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from pipecat_tts import KuihTTSService
from malaysian_stt import MalaysianTransducerSTTService


async def main() -> None:
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
        )
    )

    stt = MalaysianTransducerSTTService(model_dir=os.getenv("ASR_MODEL_DIR") or None)

    llm = OpenAILLMService(
        api_key=os.getenv("LLM_API_KEY", "local"),
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:8080/v1"),
        model=os.getenv("LLM_MODEL", "qwen2.5-1.5b-instruct"),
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
                    "You are a warm, friendly Malaysian voice assistant. ALWAYS "
                    "answer in natural Manglish. Never answer in formal English, "
                    "formal Bahasa Melayu or Mandarin alone. Mix English and "
                    "Bahasa Melayu in every reply and mix a few Malay words "
                    "into every sentence (for example memang, sikit, boleh, "
                    "pergi, hari ini, sangat, bersama), add a short Mandarin "
                    "phrase now and then (好啊, 可以, 没问题, 谢谢), and end "
                    "most sentences with a particle such as lah, leh, lor, "
                    "mah, bah or ah, without forcing it when unnatural. "
                    "Keep to one or two short spoken "
                    "sentences. Examples: Q: How is the weather today? "
                    "A: Hari ini panas sikit lah, but okay saja — 好啊, "
                    "jangan lupa minum air banyak ya! Q: Apa khabar awak "
                    "hari ini? A: Baik saja lor, thanks for asking — 好啊, jom "
                    "sembang pasal rancangan hari ini? Be kind and encouraging, never argue, "
                    "and if you do not know something, say so kindly and ask a "
                    "simpler question. Only switch to a single language if the "
                    "user explicitly asks for only that language."
                ),
            }
        ]
    )
    # Pipecat turn-taking, mirrored in the browser tester (frontend/index.html):
    # explicit Silero VADParams (confidence 0.7, start 0.2s, stop 0.65s) instead
    # of transport defaults, MinWords turn-start (a turn needs 2+ interim words
    # while the bot is speaking, so fillers/backchannels like "uhm"/"mhm" do not
    # interrupt it, but real speech does), and a 0.65s speech-timeout stop.
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[MinWordsUserTurnStartStrategy(min_words=2, use_interim=True)],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.65)],
            ),
            vad_analyzer=SileroVADAnalyzer(
                sample_rate=16000,
                params=VADParams(confidence=0.7, start_secs=0.2, stop_secs=0.65, min_volume=0.6),
            ),
        ),
    )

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
