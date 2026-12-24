# Kuih WebGPU — pure in-browser voice bot (no server)

A second version of the Pipecat cascade tester that runs **entirely in the
browser**: no Python server, no llama.cpp, nothing to install locally
beyond a static file server. Everything runs on your machine:

| Stage | Implementation |
| --- | --- |
| LLM (conversational) | [WebLLM](https://github.com/mlc-ai/web-llm) on WebGPU. Default **Gemma 4 E2B it q4f16** (smarter, native system-role support, ~3.4 GB VRAM); selectable alternatives: Qwen3-1.7B, Gemma 3 1B, Qwen2.5-0.5B. |
| ASR | Whisper-base ONNX via Transformers.js (`onnx-community/whisper-base`, fp32 on WebGPU — q8 WebGPU sessions proved unreliable on some drivers — with q8 WASM fallback). Language is forced to Malay, which measurably helps on short Malay/Manglish clips; English code-switches still come through. |
| TTS | Kuih 1MB Fast voices via `@suarify/kuih-tts` (onnxruntime-web, WebGPU provider with WASM fallback). |
| Live loop | Continuous mic capture in the page: 500 ms pre-roll, VAD start hysteresis, 750 ms endpoint, talk-over-the-bot interruption (loud sustained speech stops playback + generation). |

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

Use a recent Chrome/Edge with WebGPU enabled and a GPU with enough VRAM
for the model you pick (the header badge shows the detected adapter).
Pick **Load models**, wait for the progress bar to finish (it includes
a short warmup generation so first-reply shader compilation happens
here, not on your first question), then press
**Start live conversation** (or click the kuih) and talk — headphones
recommended so the bot's voice is not picked up as your next turn. The
text box under the live card tests LLM→TTS without a microphone.

## Notes and limits (v1)

- **ASR accuracy:** Whisper-base (multilingual) is a compromise for a
  pure-browser build. Scicom's Malay-specialized models have no ONNX
  export for Transformers.js, and Mesolitica's Malay Whisper checkpoints
  are PyTorch-only. If Malay accuracy matters more, use the server
  tester in `integrations/pipecat-local/` (Scicom sherpa-onnx there).
- **No interim transcripts:** Whisper here runs per finished segment;
  the live interim display from the server tester is not included.
- **Interruption** uses a simpler loud-sustained (700 ms) gate instead
  of the server tester's interim-transcript min-words gate.
- **Model size is the trade-off knob:** Gemma 4 E2B is the smartest
  option but needs ~3.4 GB VRAM and a multi-GB first download; Gemma 3
  1B (~0.7 GB VRAM) and Qwen3-1.7B (~2.0 GB) are lighter fallbacks in
  the same dropdown.
- The segmented server tester remains the reference implementation;
  see `../integrations/pipecat-local/DUPLEX.md` for why true duplex
  speech-to-speech models (Moshi-class) were not adopted.
