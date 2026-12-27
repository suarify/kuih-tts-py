"""Minimal LiveKit Agents example using Kuih TTS.

Skeleton only: speech recognition and the language model plugin are
left to the provider of your choice (the OpenAI plugin below is the
common default). The Kuih part is fully working.

    pip install kuih-tts livekit-agents livekit-plugins-openai
    export LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
    export OPENAI_API_KEY=...
    python example_livekit_agent.py dev
"""
from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli
from livekit.plugins import openai as lk_openai
from livekit.plugins import silero

from livekit_tts import KuihTTS


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a helpful assistant. Reply in the same language mix "
                "the user uses, including Bahasa Malaysia, Mandarin, Tamil "
                "or Singlish particles when they use them."
            ),
            stt=lk_openai.STT(),
            llm=lk_openai.LLM(),
            tts=KuihTTS(voice="yeeling", size="fast"),
            vad=silero.VAD.load(),
        )


async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession()
    await session.start(agent=Assistant(), room=ctx.room)
    await session.generate_reply(
        instructions="Greet the user in Malay and ask what they need."
    )


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
