# Local Pipecat voice loop (Scicom STT + LFM2.5-350M + Kuih TTS)

A fully local Pipecat project that tests the Kuih Pipecat service in a
real voice loop on one machine. No cloud transport and no API keys for
the speech parts.

```text
microphone 16 kHz
  -> ScicomTransducerSTTService   Scicom-intl/Tiny-Malaysian-STT-Transducer (sherpa-onnx, offline INT8)
  -> OpenAILLMService             LiquidAI/LFM2.5-350M served by llama.cpp on :8080
  -> KuihTTSService               this repo, integrations/pipecat_tts.py (24 kHz out)
  -> speaker
```

## Model choices and why

- **ASR: Scicom-intl/Tiny-Malaysian-STT-Transducer.** The INT8 ONNX
  export (encoder, decoder, joiner, tokens; about 50 MB) from Scicom's
  tiny Malaysian STT collection. In the public benchmark of these
  models on the Revolab set, the shipped transducer INT8 scored WER
  9.44% and CER 4.24% at 44.1x realtime on 1 CPU core, ahead of the CTC
  sibling on accuracy (benchmark repo: `wanadzhar913/tiny-malaysian-stt-bench`,
  figures as published there, Dec 2026). The same models already power
  the live demo at asr-manglish.suarify.my via sherpa-onnx.
- **LLM: LiquidAI/LFM2.5-350M GGUF.** Served locally with llama.cpp
  (`llama-server`) behind its OpenAI-compatible endpoint, so Pipecat
  talks to it through `OpenAILLMService` with `base_url`. Default file
  `LFM2.5-350M-Q4_K_M.gguf`; use `Q8_0` for higher quality at roughly
  double the size. A 350M model is a wiring test, not a smart
  conversationalist: keep prompts and expectations small.
- **TTS: Kuih** via `../pipecat_tts.py`, default voice `yeeling`, size
  `fast`, 24 kHz mono out to match the transport output rate.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; source .venv/bin/activate on Linux/Mac
pip install -r requirements.txt
python download_models.py     # Scicom ASR weights into ./models/scicom-transducer
```

Serve the LLM in a second terminal (llama.cpp binary required):

```bash
hf download LiquidAI/LFM2.5-350M-GGUF LFM2.5-350M-Q4_K_M.gguf --local-dir models/llm
llama-server -m models/llm/LFM2.5-350M-Q4_K_M.gguf --port 8080 --alias lfm2.5-350m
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
| `SCICOM_MODEL_DIR` | `./models/scicom-transducer`, else HF cache | Where the sherpa-onnx transducer files live |
| `LLM_BASE_URL` | `http://localhost:8080/v1` | OpenAI-compatible LLM endpoint (llama.cpp above) |
| `LLM_MODEL` | `lfm2.5-350m` | Model name sent to that endpoint; match `--alias` |
| `LLM_API_KEY` | `local` | API key sent to the LLM endpoint; llama.cpp ignores it |
| `KUIH_VOICE` | `yeeling` | Any Kuih voice key from the main voice table |
| `KUIH_SIZE` | `fast` | `fast`, `1m`, `2m` or `9m` where available |

Ignore the PyAudio hardware warnings on machines without devices; the
loopback test below works without a microphone.

## Test without a microphone

`test_loopback.py` synthesizes one Malay sentence with Kuih, feeds it
through the Scicom STT service, and asserts the place name survives
the round trip:

```bash
python test_loopback.py
```

Expected: synthesis line, the heard transcript containing
`Kuala Lumpur`, then `LOOPBACK OK`.

## Files

| File | Role |
| --- | --- |
| `scicom_stt.py` | Pipecat `STTService` over sherpa-onnx offline transducer |
| `pipecat_app.py` | Local transport pipeline wiring STT, LLM and Kuih TTS |
| `download_models.py` | Downloads the Scicom INT8 files into `./models/` |
| `test_loopback.py` | Kuih TTS to Scicom STT round-trip test |
| `requirements.txt` | `kuih-tts`, `pipecat-ai[local]`, `sherpa-onnx` |

## Limits

- STT is offline per utterance: Pipecat VAD segments the microphone
  stream and this service transcribes each segment. The streaming
  transducer exports in the same HF repo are the upgrade path if you
  need partials.
- LFM2.5-350M is a 350M class model. It proves wiring and latency,
  not open-domain chat quality. Swap `LLM_BASE_URL` and `LLM_MODEL`
  for any OpenAI-compatible local server to upgrade it.
- Everything is CPU-bound in one Python process. Close other heavy
  applications while testing latency.
