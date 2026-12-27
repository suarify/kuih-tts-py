# kuih-tts (Python)

Malaysian rojak text-to-speech in Python. Runs Suarify's Kuih TTS ONNX
voices locally (24 kHz mono): Singlish, Bahasa Malaysia, Mandarin, code
switching, experimental Tamil on Yashini/Yogeshan, Singapore Singlish on
Yvonne (English, BM, Mandarin and Singlish; `fast`, `1m`, `9m`), pure-Hokkien
Yeelian/Yiklung, and pure-Cantonese Yeeling HK/Yiklung HK. No server; models are public on Hugging Face and download
automatically on first use.

This is the Python package. The JavaScript/browser package with the same
voices and API is `@suarify/kuih-tts` (npm).

## Install

```bash
pip install kuih-tts
python -m spacy download en_core_web_sm   # English frontend model (one-time)
```

Python ≥3.10. Synthesis runs on CPU via onnxruntime.

## Quick start

```python
from kuih_tts import speak, stream, list_voices

print([v["key"] for v in list_voices()])

audio, sample_rate = speak(
    "我帮你check一下，kalau boleh, I call you back later lah.",
    voice="yana", size="1m",
)
# audio: float32 numpy array, mono @ 24000 Hz

for chunk in stream("Kalau hujan nanti, saya ambil awak dekat stesen.",
                    voice="yeeling", size="1m"):
    ...  # one float32 array per sentence, ready to play/append
```

Class API (mirrors the JavaScript package):

```python
from kuih_tts import KuihTTS

tts = KuihTTS.load(voice="yashini", size="2m")
audio, sr = tts.speak("வணக்கம், நீங்க எப்படி இருக்கீங்க?")
wav_bytes = tts.speak_wav("Selamat pagi.")
ids = tts.phonemize("Saya ambil awak dekat stesen.")  # token chunks for the graph
```

CLI:

```bash
kuih-tts "Already close meh? Can wait lah." --voice yamini --size 1m -o out.wav
kuih-tts --list
```

## Voices and sizes

Every voice also comes in a **1MB Fast 0.1** graph at `size="fast"` (987,449
bytes per voice, same pitch/EQ behaviour as its 1M graph), listed first below
as Fast. For long text on Yeeling Fast, `early_stream` starts playback from
the opening sentence while the rest is generated.

| Voice | Sizes | Graph RTF / speed* |
| --- | --- | --- |
| Yeeling | Fast · 1M · 2M · 9M | 0.033 · 30.4× · 0.039 · 25.9× · 0.047 · 21.4× realtime |
| Yiklun | Fast · 1M · 2M · 9M | 0.040 · 24.8× · 0.047 · 21.2× · 0.049 · 20.4× |
| Yamini | Fast · 1M · 2M · 9M | 0.032 · 31.6× · 0.041 · 24.6× · 0.043 · 23.5× |
| Yogesh | Fast · 1M · 2M · 9M | 0.040 · 25.1× · 0.047 · 21.3× · 0.051 · 19.8× |
| Yana | Fast · 1M · 2M · 9M | 0.034 · 29.9× · 0.043 · 23.2× · 0.043 · 23.2× |
| Yazir | Fast · 1M · 2M · 9M | 0.040 · 24.8× · 0.047 · 21.4× · 0.050 · 20.1× |
| Yashini (+ Tamil) | Fast · 1M · 2M · 9M | 0.033 · 30.4× · 0.039 · 25.8× · 0.042 · 24.1× |
| Yogeshan (+ Tamil) | Fast · 1M · 2M · 9M | 0.041 · 24.3× · 0.054 · 18.6× · 0.054 · 18.6× |
| Yeelian (+ Hokkien) | Fast · 1M · 9M | 0.045 · 22.5× · 0.044 · 22.9× realtime |
| Yiklung (+ Hokkien) | Fast · 1M · 9M | 0.056 · 17.8× · 0.076 · 13.2× realtime |
| Yeeling HK (+ Cantonese) | Fast · 1M · 9M | 0.033 · 30.1× · 0.046 · 21.8× realtime |
| Yiklung HK (+ Cantonese) | Fast · 9M | 0.053 · 18.7× realtime |

\*Local graph inference on 1 CPU thread (median), excluding frontend, EQ
post-filter and startup.

Controls: `speed` 0.5–1.5, `pitch` −4…+4 semitones (default +1 Yeeling, 0
otherwise), `range` 0.5–1.5, `eq` (`match`/`bright`/`off`, where the voice
publishes an EQ curve). Hokkien dictionary data downloads once from
Hugging Face on first Hokkien use and caches under `~/.cache/kuih_tts/`
(override with `KUIH_TTS_CACHE`).

## OpenAI-compatible server (Docker)

Serve these voices behind the OpenAI speech API with the image in
[`docker/`](docker/README.md):

```bash
docker build -f docker/Dockerfile -t kuih-tts-server .
docker run -p 8000:8000 kuih-tts-server
```

That exposes `POST /v1/audio/speech` and `GET /v1/models` in the
OpenAI shape. Full parameters, every voice and model id, formats,
streaming, auth and run options are documented in
[`docker/README.md`](docker/README.md).

For real-time voice agents, [`integrations/`](integrations/README.md)
adds a LiveKit Agents TTS plugin and a Pipecat TTS service on top of
this same library, with examples and a tested smoke test.

## Limits

- Mandarin tone 2 may not rise enough; check numbers, negation and language switches by ear.
- Tamil script support on Yashini/Yogeshan is experimental (script romanized into Malay letter rules); in this Python package Tamil-script romanization also applies to the other rojak voices.
- Yeelian/Yiklung take Hokkien in Hanzi; simplified-only characters missing from the dictionary raise an error (same as the reference synth scripts).
- Yeeling HK/Yiklung HK take Cantonese in Hanzi (OpenCC s2hk + ToJyutping); unknown Han characters raise an error. Cantonese is not mixed into the rojak voices.
- Synthetic speech should be disclosed to listeners.

## Licence

Code is Apache-2.0 (see `LICENSE`). No warranty: all models and outputs in this repository are provided AS IS, without warranty of any kind, express or implied. Suarify gives no warranty or liability cover for any use of these models. 
