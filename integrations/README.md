# LiveKit and Pipecat integrations

Plug Kuih TTS into a real-time voice agent pipeline. Both integrations
in this folder wrap the same local Python library, `kuih-tts`, and
synthesize at 24 kHz mono on CPU. Models download from Hugging Face on
first use for each voice and size.

| Folder file | Framework | Entry point |
| --- | --- | --- |
| `livekit_tts.py` | LiveKit Agents 1.x | `KuihTTS` TTS plugin (`synthesize`) |
| `pipecat_tts.py` | Pipecat 1.x | `KuihTTSService` (`run_tts`) |
| `example_livekit_agent.py` | LiveKit Agents | Minimal agent skeleton |
| `example_pipecat_pipeline.py` | Pipecat | Minimal pipeline skeleton |
| `smoke_test.py` | Both | Tested synthesis smoke test |

## Install

```bash
pip install kuih-tts
pip install -r requirements-livekit.txt   # LiveKit only
pip install -r requirements-pipecat.txt   # Pipecat only
```

The requirement files pin the framework majors these plugins were
tested against: `livekit-agents` 1.9.x and `pipecat-ai` 1.19.x.
Provider plugins for speech-to-text and language models are separate
packages and are not pulled in by these files.

Verify an install with the smoke test, which synthesizes one sentence
through each plugin and prints frame counts:

```bash
python smoke_test.py
```

## Parameters (both integrations)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `voice` | `"yeeling"` | Kuih voice key, see the voice table below |
| `size` | `"fast"` | `fast`, `1m`, `2m` or `9m`, subject to per-voice availability |
| `speed` | `1.0` | Synthesis speed passed to the voice |
| `pitch` | voice default | Semitone shift, or `None` for the voice default |
| `volume` | `1.0` | Gain multiplier, peak-safe in the synthesizer |
| `hf_token` | `None` | Optional Hugging Face token. Models are public |
| `model`, `file` | `None` | Override the Hugging Face repo id and ONNX filename |

Voices and sizes (43 combinations): `yeeling`, `yiklun`, `yamini`,
`yogesh`, `yana`, `yazir`, `yashini` and `yogeshan` in fast, 1m, 2m and
9m; `yeelian` and `yeelinghk` in fast, 1m and 9m; `yiklung` in fast, 1m
and 9m; `yiklunghk` in fast and 9m only. The full voice table with
model ids is in [`../docker/README.md`](../docker/README.md#voices),
which both integrations share.

## LiveKit Agents

`KuihTTS` implements the LiveKit `TTS` interface as a non-streaming
plugin: the framework calls `synthesize(text)` per sentence, and the
plugin returns 20 ms PCM16 frames through a `ChunkedStream`. Use it
anywhere a LiveKit TTS plugin goes:

```python
from livekit_tts import KuihTTS

tts = KuihTTS(voice="yeeling", size="fast")

# Direct use
async for audio in tts.synthesize("Selamat pagi, saya dari Kuala Lumpur."):
    frame = audio.frame  # 24 kHz mono PCM16, 20 ms per frame

# In an agent (see example_livekit_agent.py)
agent = Agent(
    instructions="Reply in the language mix the user uses.",
    stt=...,
    llm=...,
    tts=KuihTTS(voice="yashini", size="fast"),
    vad=...,
)
```

Notes:
- `stream()` is not implemented. AgentSession falls back to per-sentence
  `synthesize()` calls, which is how this plugin is meant to be used.
- The example agent needs `LIVEKIT_URL`, `LIVEKIT_API_KEY` and
  `LIVEKIT_API_SECRET` for a LiveKit room, plus whatever STT and LLM
  provider keys you wire in. The OpenAI plugin in the example is a
  placeholder for your provider of choice.
- Warm the voice before a live session if first-token latency matters:
  one short `synthesize()` call loads the model in that process.

## Pipecat

`KuihTTSService` implements Pipecat's `TTSService`: `run_tts(text,
context_id)` synthesizes the text and yields `TTSAudioRawFrame` items
in 20 ms PCM16 chunks at 24 kHz.

```python
from pipecat_tts import KuihTTSService

tts = KuihTTSService(voice="yeeling", size="fast")
async for frame in tts.run_tts("Selamat pagi, saya dari Kuala Lumpur.", "turn-1"):
    play(frame.audio)  # PCM16 bytes, frame.sample_rate is 24000
```

In a pipeline it sits where any Pipecat TTS service sits:

```python
pipeline = Pipeline([transport.input(), stt, llm, tts, transport.output()])
```

The example pipeline uses Daily transport and OpenAI STT/LLM as
replaceable placeholders. Running it needs the matching Pipecat extras
(`pipecat-ai[daily,openai]`) and provider keys. The Kuih service
itself needs none of those.

## Which one should you pick

Pick LiveKit if your agent already runs on LiveKit rooms and worker
scaling. Pick Pipecat if you are assembling a custom pipeline with
your own transport. The voice, sizes, speed figures and language
limits are identical either way, because both plugins call the same
local synthesizer.

## Limits inherited from the voices

Mandarin tone 2 may not rise enough. Tamil script support is
experimental. Hokkien and Cantonese raise on characters outside their
dictionaries, and Cantonese is not mixed into rojak voices. Synthesis
is CPU-bound in-process: scale by running more agent workers, not by
raising threads inside one worker. Disclose synthetic speech to your
callers.
