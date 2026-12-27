"""OpenAI-compatible speech endpoint for Kuih TTS.

Run with the Docker image in this folder, or locally:

    pip install kuih-tts fastapi "uvicorn[standard]"
    uvicorn app:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health              liveness probe
    GET  /v1/models           voice/size combinations as models
    POST /v1/audio/speech     OpenAI speech shape, returns audio bytes

Model field accepts "kuih-tts" (default voice/size), a voice key such as
"yana", or "<voice>-<size>" such as "yana-fast" or "yeelinghk-9m".
OpenAI aliases "tts-1" and "tts-1-hd" map to Yeeling Fast and Yeeling 9M.
Voice field accepts Kuih voice keys, or OpenAI voice names (alloy, echo,
fable, onyx, nova, shimmer) mapped to Kuih voices. If the API_KEY env var
is set, requests must send it as a Bearer token.
"""
import io
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from kuih_tts import SAMPLE_RATE, list_voices, load_tts, resolve_voice
from kuih_tts.voices import VOICES

app = FastAPI(title="Kuih TTS OpenAI-compatible server")

# Local tester UIs commonly run on another port or from a file, so allow
# cross-origin calls by default. Set API_KEY before exposing the server.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_OPENAI_VOICES = {
    "alloy": "yeeling",
    "echo": "yiklun",
    "fable": "yashini",
    "onyx": "yogesh",
    "nova": "yana",
    "shimmer": "yamini",
}

_FORMAT_MEDIA = {
    "wav": ("audio/wav", "WAV", "PCM_16"),
    "mp3": ("audio/mpeg", "MP3", None),
    "flac": ("audio/flac", "FLAC", None),
    "opus": ("audio/ogg", "OGG", "OPUS"),
}


def _error(status: int, message: str, code: str = "invalid_request_error"):
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": code, "param": None, "code": code}},
    )


def _authed(request: Request) -> bool:
    key = os.environ.get("API_KEY", "").strip()
    if not key:
        return True
    return request.headers.get("authorization", "") == f"Bearer {key}"


def _parse_model(model):
    """Return (voice_key, size_key) or raise ValueError."""
    raw = str(model or "kuih-tts").strip().lower()
    if raw in ("kuih-tts", "tts-1"):
        return "yeeling", "fast"
    if raw == "tts-1-hd":
        return "yeeling", "9m"
    if raw.startswith("kuih-tts-"):
        raw = raw[len("kuih-tts-"):]
    for size in ("fast", "1m", "2m", "9m"):
        suffix = f"-{size}"
        if raw.endswith(suffix) and raw[: -len(suffix)] in VOICES:
            return raw[: -len(suffix)], size
    if raw in VOICES:
        return raw, None
    raise ValueError(f"Unknown model '{model}'. Use kuih-tts, a voice key, or <voice>-<size>.")


def _parse_voice(voice):
    raw = str(voice or "yeeling").strip().lower()
    if raw in _OPENAI_VOICES:
        return _OPENAI_VOICES[raw]
    key = raw.replace(" ", "").replace("_", "")
    if key in VOICES:
        return key
    raise ValueError(f"Unknown voice '{voice}'. Use a Kuih voice key or one of {', '.join(_OPENAI_VOICES)}.")


def _model_id(key, size_key):
    return f"{key}-{size_key}"


@app.get("/ui")
def ui():
    page = Path(__file__).resolve().parent / "frontend" / "index.html"
    if not page.exists():
        return _error(404, "Frontend tester not found in this deployment.", "not_found")
    return FileResponse(page)


@app.get("/health")
def health():
    return {"status": "ok", "service": "kuih-tts"}


@app.get("/")
def root():
    return {"service": "kuih-tts", "openai_compatible": True, "docs": "/docs", "health": "/health"}


@app.get("/v1/models")
def list_models(request: Request):
    if not _authed(request):
        return _error(401, "Incorrect API key provided.", "invalid_api_key")
    data = []
    for v in list_voices():
        for size_key in v["sizes"]:
            data.append({
                "id": _model_id(v["key"], size_key),
                "object": "model",
                "created": 0,
                "owned_by": "suarify",
            })
    return {"object": "list", "data": data}


@app.get("/v1/models/{model_id}")
def retrieve_model(model_id: str, request: Request):
    if not _authed(request):
        return _error(401, "Incorrect API key provided.", "invalid_api_key")
    for v in list_voices():
        for size_key in v["sizes"]:
            if _model_id(v["key"], size_key) == model_id:
                return {"id": model_id, "object": "model", "created": 0, "owned_by": "suarify"}
    return JSONResponse(
        status_code=404,
        content={"error": {
            "message": f"The model '{model_id}' does not exist",
            "type": "invalid_request_error",
            "param": None,
            "code": "model_not_found",
        }},
    )


@app.post("/v1/audio/speech")
def speech(payload: dict, request: Request):
    if not _authed(request):
        return _error(401, "Incorrect API key provided.", "invalid_api_key")
    text = str(payload.get("input") or "").strip()
    if not text:
        return _error(400, "Missing 'input' text.")
    if len(text) > 4096:
        return _error(400, "Input exceeds the 4096 character limit.")
    fmt = str(payload.get("response_format") or "wav").strip().lower()
    if fmt != "pcm" and fmt not in _FORMAT_MEDIA:
        return _error(400, f"Unsupported response_format '{fmt}'. Use wav, mp3, flac, opus, or pcm.")
    try:
        voice_key, size_from_model = _parse_model(payload.get("model"))
        if payload.get("voice"):
            voice_key = _parse_voice(payload.get("voice"))
        # resolve_voice fills the default size (and the yiklunghk fallback)
        _key, _info, size_key, _cfg = resolve_voice(voice_key, size_from_model)
    except (ValueError, KeyError) as e:
        return _error(400, str(e))

    speed = payload.get("speed", 1)
    try:
        speed = float(speed)
    except (TypeError, ValueError):
        return _error(400, "Invalid 'speed' value.")
    speed = min(max(speed, 0.25), 4.0)

    # Kuih-specific optional synthesis controls (not part of the OpenAI
    # schema; OpenAI clients can send them via extra_body).
    synth_kwargs = {"speed": min(max(speed, 0.25), 4.0)}
    for param, lo, hi in (("pitch", -4.0, 4.0), ("volume", 0.0, 2.0)):
        if payload.get(param) is not None:
            try:
                value = float(payload[param])
            except (TypeError, ValueError):
                return _error(400, f"Invalid '{param}' value.")
            synth_kwargs[param] = min(max(value, lo), hi)

    tts = load_tts(voice=voice_key, size=size_key)
    audio, _sr = tts.speak(text, **synth_kwargs)
    if fmt == "pcm":
        body = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        media = "audio/pcm"
    else:
        media, sf_format, subtype = _FORMAT_MEDIA[fmt]
        import soundfile as sf

        buf = io.BytesIO()
        kwargs = {"format": sf_format}
        if subtype:
            kwargs["subtype"] = subtype
        sf.write(buf, audio, SAMPLE_RATE, **kwargs)
        body = buf.getvalue()

    if payload.get("stream"):
        def gen():
            for i in range(0, len(body), 8192):
                yield body[i:i + 8192]

        return StreamingResponse(gen(), media_type=media)
    return Response(content=body, media_type=media)
