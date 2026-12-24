# Kuih TTS as an OpenAI-compatible server

Run Kuih TTS behind the OpenAI speech API shape, so existing OpenAI
clients can point at it by changing only the base URL.

## Run with Docker

Build from the repository root (the build context needs `pyproject.toml`
and `src/`):

```bash
docker build -f docker/Dockerfile -t kuih-tts-server .
docker run -p 8000:8000 kuih-tts-server
```

Models are public on Hugging Face and download automatically on first
use for each voice and size. They cache in `/data/cache`, declared as a
volume so downloads survive container restarts. No token is needed. To
require one, set the `API_KEY` environment variable and send it as a
Bearer token, matching the OpenAI client convention.

## Run without Docker

```bash
pip install kuih-tts fastapi "uvicorn[standard]"
uvicorn app:app --host 0.0.0.0 --port 8000
```

Run that from this folder after installing the server requirements, or
use the Docker image above.

## Endpoints

- `GET /health` returns `{"status": "ok", "service": "kuih-tts"}`.
- `GET /v1/models` lists every voice and size combination as a model id
  such as `yana-fast` or `yeelinghk-9m`.
- `POST /v1/audio/speech` accepts the OpenAI speech fields `model`,
  `input`, `voice`, `response_format` and `speed`, and returns audio
  bytes. Supported formats are `wav`, `mp3`, `flac`, `opus` and `pcm`
  (16-bit little-endian). Set `stream: true` to receive the encoded
  audio in chunks.

Model values: `kuih-tts` and `tts-1` use Yeeling Fast, `tts-1-hd` uses
Yeeling 9M, a bare voice key such as `yana` uses that voice at its
default size, and `<voice>-<size>` selects both. Voice values accept
Kuih voice keys, plus the OpenAI names `alloy`, `echo`, `fable`,
`onyx`, `nova` and `shimmer` mapped to Kuih voices.

## Example with the OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
audio = client.audio.speech.create(
    model="tts-1",
    voice="alloy",
    input="Selamat pagi, saya dari Kuala Lumpur.",
)
audio.write_to_file("out.mp3")
```

Errors follow the OpenAI shape: an `error` object with message, type
and code. Unknown voices, models and formats return 400. A wrong or
missing API key returns 401 when `API_KEY` is set.

## Notes and limits

Synthesis runs on CPU through onnxruntime in the container. Warm up a
voice with one short request before timing it. Speed figures, size
figures and language limits are documented in the main README. This
server synthesizes speech; it does not transcribe audio and makes no
naturalness claim beyond the measured figures in the main docs.
