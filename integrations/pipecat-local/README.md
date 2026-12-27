# Local Pipecat voice loop (Malaysian STT + your local LLM + Kuih TTS)

A fully local Pipecat project that tests the Kuih Pipecat service in a
real voice loop on one machine. No cloud transport and no API keys for
the speech parts.

```text
microphone 16 kHz
  -> MalaysianTransducerSTTService   local `models/malaysian-transducer/` folder or `ASR_MODEL_REPO` (sherpa-onnx, offline INT8)
  -> OpenAILLMService             your local LLM served by local LLM server on :8080
  -> KuihTTSService               this repo, integrations/pipecat_tts.py (24 kHz out)
  -> speaker
```

## Model choices and why

- **ASR: `ASR_MODEL_REPO`.** The INT8 ONNX
  export (encoder, decoder, joiner, tokens; about 50 MB) from the local
  tiny Malaysian STT collection. In the public benchmark of these
  models on the Revolab set, the shipped transducer INT8 scored WER
  9.44% and CER 4.24% at 44.1x realtime on 1 CPU core, ahead of the CTC
  sibling on accuracy (benchmark repo: `wanadzhar913/tiny-malaysian-stt-bench`,
  figures as published there, Dec 2026). The same models already power
  the live demo at asr-manglish.suarify.my via sherpa-onnx.
- **LLM: your local LLM GGUF.** Served locally with local LLM server
  (`your-llm-server`) behind its OpenAI-compatible endpoint, so Pipecat
  talks to it through `OpenAILLMService` with `base_url`. Default file
  `your-model-q4_k_m.gguf`; use `Q8_0` for higher quality at roughly
  double the size. A 350M model is a wiring test, not a smart
  conversationalist: keep prompts and expectations small.
- **TTS: Kuih** via `../pipecat_tts.py`, default voice `yeeling`, size
  `fast`, 24 kHz mono out to match the transport output rate.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; source .venv/bin/activate on Linux/Mac
pip install -r requirements.txt
python download_models.py     # Malaysian ASR weights into ./models/malaysian-transducer
```

Serve the LLM in a second terminal (local LLM server binary required):

```bash
hf download <your-llm-model-repo> <your-model.gguf> --local-dir models/llm
your-llm-server -m models/llm/<your-model.gguf> --port 8080 --alias <your-model-alias>
```

The local audio transport needs a microphone and speakers, plus the
Pipecat local extra (PyAudio; on macOS also `brew install portaudio`).
On Windows the PyAudio wheel bundles PortAudio.

## Run

```bash
python pipecat_app.py
```

Speak Malay or a rojak sentence, pause for the turn to end, and listen
for the reply. Ctrl+C stops the pipeline.

Environment overrides:

| Variable | Default | Effect |
| --- | --- | --- |
| `ASR_MODEL_DIR` | `./models/malaysian-transducer`, else HF cache | Where the sherpa-onnx transducer files live |
| `LLM_BASE_URL` | `http://localhost:8080/v1` | OpenAI-compatible LLM endpoint (local LLM server above) |
| `LLM_MODEL` | `your-local-llm` | Model name sent to that endpoint; match `--alias` |
| `LLM_API_KEY` | `local` | API key sent to the LLM endpoint; local LLM server ignores it |
| `KUIH_VOICE` | `yeeling` | Any Kuih voice key from the main voice table |
| `KUIH_SIZE` | `fast` | `fast`, `1m`, `2m` or `9m` where available |

Ignore the PyAudio hardware warnings on machines without devices; the
loopback test below works without a microphone.

## Test without a microphone

`test_loopback.py` synthesizes one Malay sentence with Kuih, feeds it
through the Malaysian STT service, and asserts the place name survives
the round trip:

```bash
python test_loopback.py
```

Expected: synthesis line, the heard transcript containing
`Kuala Lumpur`, then `LOOPBACK OK`.

## Files

| File | Role |
| --- | --- |
| `malaysian_stt.py` | Pipecat `STTService` over sherpa-onnx offline transducer |
| `pipecat_app.py` | Local transport pipeline wiring STT, LLM and Kuih TTS |
| `download_models.py` | Downloads the Malaysian ASR INT8 files into `./models/` |
| `test_loopback.py` | Kuih TTS to Malaysian STT round-trip test |
| `requirements.txt` | `kuih-tts`, `pipecat-ai[local]`, `sherpa-onnx` |
| `fe_server.py` | Browser tester server: transcribe/chat/speak/warmup endpoints |
| `frontend/index.html` | The cascade tester page (live conversation, settings modal) |
| `start-local.ps1` | Windows one-command local start (local LLM + tester, `-Stop` to quit) |
| `DUPLEX.md` | Exploration: offline duplex options vs the segmented cascade |
| `docker-compose.yml` | Self-hosted bundle: `bot` tester + `llm` local LLM services |

## Browser cascade tester frontend

`frontend/index.html` plus `fe_server.py` give a browser test page for
the cascade without a microphone pipeline. Start the tester server
from this folder:

```bash
pip install -r requirements.txt
uvicorn fe_server:app --host 127.0.0.1 --port 8001
```

On Windows, `start-local.ps1` does the whole local start in one command
(it finds Python/a local LLM server/a GGUF, starts both servers detached, waits
for health, and opens the page; `-Stop` shuts them down):

```powershell
powershell -ExecutionPolicy Bypass -File .\start-local.ps1
```

Open http://127.0.0.1:8001/ . Dropdowns choose every hop:

- **Test mode:** full cascade, TTS only, or STT only.
- **ASR engine:** Malaysian Transducer (default) or Malaysian CTC. Both load
  through sherpa-onnx; the CTC export uses the Zipformer CTC path.
- **LLM provider:** Friendly bot (built-in warm Malaysian-mixed replies,
  no LLM server needed), Echo (repeats the transcript),
  your local LLM via your local LLM server, or a custom OpenAI-compatible base URL
  and model name (the Qwen2.5-1.5B preset is selected by default on
  load). The LFM and custom hops use the always-Manglish system prompt
  (edit it in Settings): English and Bahasa Melayu mixed in every
  reply, Malay words in every sentence, a little Mandarin now and
  then, and most sentences ending with lah/leh/lor/mah/bah/ah. Except for the
  built-in Friendly bot, the LLM hop is a plain HTTP chat call from the
  tester server, so the browser never needs provider keys beyond what
  you type into the LLM key field.
- **Kuih voice and size:** all 12 voices from `/api/options`, sizes
  filtered per voice, plus format, speed, pitch and volume.

Input can come from the microphone recorder, an uploaded audio file,
typed seed text synthesized by Kuih, or the one-click generated test
clip. **Run full cascade** then walks generated clip (or your
recording) through transcription, the LLM reply, and Kuih playback,
logging each stage. Individual Transcribe, Ask LLM and Speak buttons
test one hop at a time. Speak results can be downloaded, and playback
can be captured with MediaRecorder while it plays.

**Live conversation** mode turns the same hops into a continuous
voice loop. Pressing Start first preloads the selected models (Kuih
voice, ASR engine, LLM reachability) behind a loading spinner, then
listens. Speak and pause: the browser segments your speech on silence
(adaptive level threshold, 500 ms pre-roll, 750 ms pause endpoint,
live level meter, status line, and interim transcript updates while
you speak), transcribes the segment with the selected ASR engine,
sends it plus the last few turns as history to the selected LLM
provider, and streams the reply — tokens appear as generated and each
sentence is spoken as soon as it is synthesized (gapless pre-decoded
playback) — then listening resumes. You can interrupt while the reply
is playing: sustained speech with at least two real words (from the
interim transcript) stops playback and becomes your turn, while
fillers alone ("uhm", "ah") do not interrupt. Use headphones so
speaker output is not picked up as your next turn, and stop with the
same button. This
browser loop is a testing convenience; the Pipecat pipeline in
`pipecat_app.py` is the realtime path when you need true streaming
transports.

If an LFM/custom LLM endpoint is unreachable, the tester server falls
back to the built-in friendly reply and flags `fallback: true` in the
response, so a live conversation never dies on a missing local LLM server. Live turns
also stream: `/api/chat/stream` forwards LLM tokens as server-sent
events, and the frontend speaks each completed sentence as soon as it
lands, prefetching and pre-decoding the next sentence during playback
(gapless, with short fades at clip edges). Long replies are read to
the end: the server caps (220 tokens, 900 chars / 8 sentences, broken
at sentence boundaries) are anti-loop safety only, and every chat
request is logged as a `[llm-request]` line in the server output so
you can see exactly what was sent.

Tester endpoints: `GET /api/options`, `POST /api/warmup` (preload the
selected STT engine, Kuih voice, and LLM reachability; called when
Start is pressed), `POST /api/transcribe`
(multipart audio plus `engine`), `POST /api/chat`
(`text`, `provider`, `model`, `base_url`, `api_key`, optional
`history`), `POST /api/chat/stream` (SSE tokens), and
`POST /api/speak` (`text`, `voice`, `size`, `format`, `speed`,
`pitch`, `volume`). The tester server is for local testing only; the
Docker OpenAI server in `../docker/` is the deployment surface.

## Small LLM presets (up to about 1 GB)

The tester dropdown presets set the provider and model fields for
local LLM server. Serve the matching GGUF with `--alias` set to the preset
model name. File sizes are the published GGUF sizes checked Dec 2026.
The default switched from Qwen2.5-0.5B to Qwen2.5-1.5B because the
0.5B model was too weak at following the Manglish style prompt.

| Preset model name | Source repo | File | Size |
| --- | --- | --- | --- |
| `small-instruct` (default preset) | `<your-llm-model-repo>` | `your-model-q4_k_m.gguf` | 1,117,320,736 bytes (~1.12 GB; `q3_k_m` is 924,455,968 bytes if you need strictly under 1 GB) |
| `gemma-3-1b-it` | `ggml-org/gemma-3-1b-it-GGUF` | `gemma-3-1b-it-Q4_K_M.gguf` | 806,058,240 bytes |
| `small-instruct` | `<your-llm-model-repo>` | `your-model-q8_0.gguf` | 639,446,688 bytes |
| `your-local-llm` | `<your-llm-model-repo>` | `your-model-q4_k_m.gguf` | under 500 MB |
| `small-instruct` | `<your-llm-model-repo>` | `your-model-q4_k_m.gguf` | 491 MB |
| `smollm2-360m-instruct` | `HuggingFaceTB/SmolLM2-360M-Instruct-GGUF` | `smollm2-360m-instruct-q8_0.gguf` | under 500 MB |
| `gemma-3-270m-it` | `ggml-org/gemma-3-270m-it-GGUF` | `gemma-3-270m-it-Q8_0.gguf` | 292 MB |

Example for the Gemma option:

```bash
hf download ggml-org/gemma-3-270m-it-GGUF gemma-3-270m-it-Q8_0.gguf --local-dir models/llm
your-llm-server -m models/llm/gemma-3-270m-it-Q8_0.gguf --port 8080 --alias gemma-3-270m-it
```

Qwen3-0.6B is included again now that the budget is about 1 GB: its
only published GGUF in the official repo is Q8_0 at 639,446,688 bytes.
The default
system prompt in the tester, the tester server fallback, and
`pipecat_app.py` asks the model to always answer in natural Manglish:
English and Bahasa Melayu mixed in every reply, Malay words mixed into
every sentence, a little Mandarin now and then, and most sentences
ending with a particle such as lah, leh, lor, mah, bah or ah.
Edit it in Settings before testing a preset.

## Bundle everything with Docker Compose

One-command voice bot for inspiration and local testing: the cascade
tester frontend, Malaysian STT, local LLM options and Kuih TTS, all
containerized. From this folder:

```bash
mkdir -p models/llm
curl -L "https://huggingface.co/<your-llm-model-repo>/resolve/main/your-model-q4_k_m.gguf" \
  -o models/llm/your-model-q4_k_m.gguf
docker compose up -d --build
```

Then open http://localhost:8001/ and start a live conversation. The
services are:

| Service | Image | Role |
| --- | --- | --- |
| `bot` | built from `Dockerfile.bot` | Tester server plus frontend on port 8001; Malaysian STT and Kuih TTS run inside it |
| `llm` | `ghcr.io/ggml-org/local LLM server:server` | your local LLM GGUF (default) on port 8080, mounted read-only from `./models/llm` |

The bot image pre-downloads the Malaysian transducer weights at build
time (see `download_models.py` in the build). Kuih models download on
first use into the `kuih-cache` volume. The bot advertises
`LLM_BASE_URL=http://llm:8080/v1` through `/api/options`, and the
frontend fills that into the LLM base URL field automatically, so the
browser talks to the bot and the bot talks to the LLM service by its
Compose DNS name. Swap the GGUF file and `LLM_MODEL` together to try
Gemma 3 270M or your local LLM instead (see the preset table above).

Everything is self-hosted: no WebGPU and no cloud LLM are needed. To
serve a bigger GGUF (for example Gemma 4 E2B, a multi-GB download with
smarter but slower replies), put that GGUF in `models/llm/` and point
Compose at it with two environment variables, then in the tester pick
the matching model preset and the “Docker Compose (llm:8080)” endpoint:

```bash
# example only: use a real Gemma 4 E2B GGUF filename you downloaded
LLM_MODEL_FILE=gemma-4-e2b-it-Q4_K_M.gguf LLM_ALIAS=gemma-4-e2b-it \
  docker compose up -d --build
```

With no variables set, Compose serves the Qwen2.5-1.5B default above
(1,117,320,736 bytes; use the `qwen2.5-1.5b-instruct-q3_k_m.gguf`
Q3_K_M file at 924,455,968 bytes with
`LLM_MODEL_FILE=qwen2.5-1.5b-instruct-q3_k_m.gguf` if you need strictly
under 1 GB).

Verify the stack from the host:

```bash
curl http://localhost:8001/health
curl http://localhost:8001/api/options
curl -X POST http://localhost:8001/api/chat/stream -H 'Content-Type: application/json' \
  -d '{"text":"Where is the best chicken rice in KL?","provider":"custom","model":"qwen2.5-1.5b-instruct","base_url":"http://llm:8080/v1"}'
docker compose down        # add -v to also delete the model cache volume
```

Note on realtime: this bundle serves the segmented cascade tester
(browser VAD segments, then STT, LLM, TTS per turn), which is the
simple voice bot example. The Pipecat pipeline in `pipecat_app.py`
uses the local audio transport for direct microphone/speaker use on
the host. A browser realtime version over Pipecat's WebSocket server
transport (protobuf serializer plus a WebSocket audio client) is the
natural next step and intentionally not bundled here yet.

## Limits

- STT is offline per utterance: the browser VAD segments the
  microphone stream and this service transcribes each segment (interim
  partials are polled while you speak; a suspiciously short transcript
  automatically retries with the other ASR engine). The streaming
  transducer exports in the same HF repo are the upgrade path for true
  word-by-word partials.
- The default Qwen2.5-1.5B (Q4_K_M, 1,117,320,736 bytes) is a capable
  small CPU model, but Bahasa Melayu generation is still imperfect
  and generation is roughly 8–13 tokens/s on a typical desktop CPU.
  Swap `LLM_BASE_URL` and `LLM_MODEL` — or the GGUF plus
  `LLM_MODEL_FILE`/`LLM_ALIAS` in Compose — for any OpenAI-compatible
  local server to upgrade it; see `DUPLEX.md` for why true duplex
  speech-to-speech models were not adopted.
- Everything is CPU-bound in one Python process. Close other heavy
  applications while testing latency.
