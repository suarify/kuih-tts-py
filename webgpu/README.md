# Kuih WebGPU — pure in-browser voice bot (no server)

A second version of the Pipecat cascade tester that runs **entirely in the
browser**: no Python server, no llama.cpp, nothing to install locally
beyond a static file server. Everything runs on your machine:

| Stage | Implementation |
| --- | --- |
| LLM (conversational) | Two engines, chosen in Settings: **LFM2 custom kernels** (default) — the hand-written WGSL runtime from [webml-community/lfm2-webgpu-kernels](https://huggingface.co/spaces/webml-community/lfm2-webgpu-kernels) running LFM2.5-230M Q4_0 GGUF (~53 kernels incl. a forward megakernel, fp32 shaders so no shader-f16 needed, fast even on old GPUs; weaker answers). After warmup a sanity probe generation runs; GPUs where the kernels produce blank output (tested: Intel gen-9 without subgroups) automatically fall back to WebLLM in the same Load press. Or **WebLLM** models: Qwen3-1.7B, Gemma 4 E2B, Gemma 3 1B, Qwen2.5-0.5B (q4f16/f32 variant auto-picked from shader-f16 support; bigger models can lose the device on small/shared GPUs, with automatic fallback to Qwen2.5-0.5B). Load runs a **streaming** warmup generation so first-reply shader compile happens at Load, not on your first question; a streaming watchdog (65 s to first token on slow/old GPUs) interrupts truly stalled generations and auto-rebuilds the engine once. |
| ASR | **Scicom Transducer** (default) and **Scicom CTC** — the same INT8 sherpa-onnx graphs as the server tester, run via onnxruntime-web with a hand-rolled kaldi fbank frontend (povey window, pre-emphasis, 80 mel, snip_edges) and greedy RNN-T/CTC decoding, validated to match the server's sherpa output on identical audio (including “pukul 3” correctly). Both engines load (~90 MB); the non-selected one rescues empty short-clip results, and short clips also get a repeat-decode retry (same tricks as the server). Isolated single words (“Hi.”) can still miss — short phrases (2+ words) decode reliably. Whisper-small/base (Transformers.js, Malay-forced) remain selectable fallbacks. |
| TTS | Kuih 1MB Fast voices via `@suarify/kuih-tts` (onnxruntime-web **WASM** provider). The WebGPU EP creates sessions on this Intel iGPU + ORT 1.20.1 but fails at runtime (`[Mul]` kernel shape error), while WASM is proven — WebGPU is used by the LLM instead. The earlier console line “provider webgpu failed: no available backend found” was that harmless fallback; it no longer occurs because `wasm` is requested directly. |
| Live loop | Continuous mic capture in the page: 500 ms pre-roll, VAD start hysteresis, 750 ms endpoint, live interim transcript while speaking, and talk-over-the-bot interruption gated on interim-transcript words (echo of the bot's own sentence is rejected). |

First load downloads the models into the browser cache (LLM up to a few
GB depending on the model you pick — the progress bar shows it); after
that it works fully offline. Audio never leaves your machine.

## Run it

Serve this folder statically and open it on `localhost` (a secure
context is required for the microphone and WebGPU):

```powershell
# Windows, from this folder:
powershell -ExecutionPolicy Bypass -File .\serve.ps1
```

```bash
# or any static server, e.g.:
python3 -m http.server 8020
# then open http://localhost:8020/
```

## What this experiment proves

The hypothesis: a **1MB Kuih TTS voice can hold a natural real-time
conversation in Malay** (mixing English and Mandarin, plain spoken replies
with no Markdown) when the LLM, ASR and TTS all run locally in the browser
on WebGPU — no server, no API key, no uploads — including on weak or older
GPUs via hand-written LFM2 WGSL kernels. The ⓘ button shows the detected
device and the models actually loaded, never hardcoded strings.

Source and self-hosting:
- `https://github.com/suarify/kuih-tts` — this `webgpu/` tool, the main
  demo, and the `@suarify/kuih-tts` npm package.
- `https://github.com/suarify/kuih-tts-py` — self-hosted Pipecat server
  tester with Docker Compose (Qwen2.5-1.5B + Scicom ASR + Kuih TTS) for
  higher-quality conversational replies.

Use a recent Chrome/Edge with WebGPU enabled and a GPU with enough VRAM
for the model you pick (the header badge shows the detected adapter).
Pick **Load models**, wait for the progress bar to finish (it includes
a short warmup generation so first-reply shader compilation happens
here, not on your first question), then press
**Start live conversation** (or click the kuih) and talk — headphones
recommended so the bot's voice is not picked up as your next turn. The
**⌨ Type a message instead** toggle under the live card reveals the text
box to test LLM→TTS without a microphone (hidden by default). Changing the
kuih avatar in Settings previews live and saves without reloading models.

## Notes and limits (v1)

- **Thinking mode:** the checkbox (off by default) passes
  `enable_thinking` to WebLLM. Thinking models (Qwen3/Gemma 4) otherwise
  burn the token budget on reasoning — Qwen3-0.6B returned empty replies
  with thinking on in our tests — so leave it off for fast voice replies.
  The server tester likewise sends `chat_template_kwargs:
  {"enable_thinking": false}` to llama.cpp.
- **ASR accuracy:** Scicom transducer/CTC run in-browser via
  onnxruntime-web (hand-rolled kaldi fbank + greedy decoding, matched
  against the server's sherpa-onnx output in Python prototyping before
  porting). Upstream sherpa-onnx WASM builds bake in a specific demo
  model and cannot load these files, which is why the frontend and
  decoder are implemented in this page. Whisper options remain for
  comparison/fallback; Mesolitica's Malay Whisper checkpoints are
  PyTorch-only (no ONNX export).
- **Interim transcripts:** while you speak, the current segment is
  re-transcribed about once a second and written live into the
  conversation bubble (fast with Scicom; Whisper snapshots are
  heavier), then finalized into the same bubble at the segment end —
  long utterances appear and keep appending as you talk.
- **Interruption / echo / queue:** while audio is playing, talk-over
  uses the interim-transcript min-words gate (≥350 ms loud + ≥2 real
  words from interim ASR, or ≥900 ms loud with no interim yet) plus an
  echo guard (interim matching the bot's current sentence = speaker
  bleed, ignored). While the LLM is still *thinking* (no audio yet),
  speech is only captured — no interim ASR runs (it would steal CPU
  from generation and delay first tokens) and generation is never
  cancelled; the captured speech is queued and processed as the next
  turn right after the current reply finishes. Headphones still help
  a lot with echo.
- **GPU memory / device lost:** bigger models (Qwen3-1.7B q4f32,
  Gemma 4) can exhaust a small/shared GPU (“Device was lost… less
  resource-intensive model”). The loader detects device-lost/OOM
  failures and automatically falls back to Qwen2.5-0.5B instead of
  failing the load; close other GPU-heavy tabs/apps if it repeats.
- **Download hiccups:** individual model-file fetches can fail
  transiently (HF rate limits under parallel shard downloads), the
  Cache API can wedge after partial multi-GB downloads, and some GPUs
  lack `shader-f16` (required by q4f16 builds). The loader therefore
  picks q4f32 when shader-f16 is absent, retries each variant up to
  3 times reusing already-cached shards, and clears the browser model
  caches automatically after cache/quota errors before retrying. It
  also probes the WebGPU adapter before loading (logging vendor,
  shader-f16, and storage-buffer limits, waiting/retrying while the
  GPU process recovers) and falls back to the default adapter when
  WebLLM's internal high-performance request returns null — otherwise
  it throws “Unable to find a compatible GPU”. If a load still fails,
  refresh the page and try again, fully restart Chrome if the adapter
  stays null, or pick a lighter model (Gemma 3 1B / Qwen2.5-0.5B).
- **Model size is the trade-off knob:** Gemma 4 E2B is the smartest
  option but needs ~3.4 GB VRAM and a multi-GB first download; Gemma 3
  1B (~0.7 GB VRAM) and Qwen3-1.7B (~2.0 GB) are lighter fallbacks in
  the same dropdown.
- The segmented server tester remains the reference implementation;
  see `../integrations/pipecat-local/DUPLEX.md` for why true duplex
  speech-to-speech models (Moshi-class) were not adopted.
