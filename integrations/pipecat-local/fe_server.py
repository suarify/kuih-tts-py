"""Local tester server for the Pipecat cascade frontend.

Serves frontend/index.html and three small endpoints that mirror the
Pipecat pipeline stages so you can test each hop in a browser:

    POST /api/transcribe   audio upload -> Scicom STT text (transducer or CTC)
    POST /api/chat         text -> LLM reply (echo, or any OpenAI-compatible
                           local server such as llama.cpp serving LFM2.5-350M)
    POST /api/speak        text -> Kuih audio bytes (wav/mp3/flac/opus/pcm)

Run from this folder:

    uvicorn fe_server:app --host 127.0.0.1 --port 8001

Then open http://127.0.0.1:8001/
"""
import io
import os
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from kuih_tts import SAMPLE_RATE, list_voices, load_tts, resolve_voice
from scicom_stt import ScicomTransducerSTTService

HERE = Path(__file__).resolve().parent
CTC_REPO = "Scicom-intl/Tiny-Malaysian-STT-CTC"

app = FastAPI(title="Kuih Pipecat cascade tester")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_transducer = None
_ctc_recognizer = None


def _get_transducer() -> ScicomTransducerSTTService:
    global _transducer
    if _transducer is None:
        local = HERE / "models" / "scicom-transducer"
        env_dir = os.getenv("SCICOM_MODEL_DIR")
        model_dir = env_dir or (str(local) if local.exists() else None)
        _transducer = ScicomTransducerSTTService(model_dir=model_dir)
    return _transducer


def _get_ctc():
    global _ctc_recognizer
    if _ctc_recognizer is None:
        from huggingface_hub import snapshot_download

        base = Path(
            snapshot_download(
                repo_id=CTC_REPO,
                allow_patterns=["model.int8.onnx", "tokens.txt"],
            )
        )
        # The Scicom CTC export is a Zipformer CTC model in sherpa-onnx terms.
        _ctc_recognizer = sherpa_onnx.OfflineRecognizer.from_zipformer_ctc(
            model=str(base / "model.int8.onnx"),
            tokens=str(base / "tokens.txt"),
            num_threads=2,
            provider="cpu",
        )
    return _ctc_recognizer


def _decode_upload(data: bytes) -> np.ndarray:
    """Decode any libsndfile-supported audio to mono float32 at 16 kHz."""
    audio, sr = sf.read(io.BytesIO(data), always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if sr != 16000 and len(audio):
        n16 = int(round(len(audio) * 16000 / sr))
        xp = np.linspace(0, len(audio) - 1, n16)
        audio = np.interp(xp, np.arange(len(audio)), audio).astype(np.float32)
    return audio


@app.get("/")
def root():
    page = HERE / "frontend" / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(page)


@app.get("/health")
def health():
    return {"status": "ok", "service": "pipecat-local-tester"}


@app.get("/api/options")
def options():
    return {
        "asr_engines": [
            {"id": "transducer", "label": "Scicom Transducer (default)"},
            {"id": "ctc", "label": "Scicom CTC"},
        ],
        "llm_providers": [
            {"id": "echo", "label": "Echo (no LLM, repeats transcript)"},
            {"id": "lfm", "label": "LFM2.5-350M via llama.cpp"},
            {"id": "custom", "label": "Custom OpenAI-compatible"},
        ],
        "formats": ["wav", "mp3", "flac", "opus", "pcm"],
        "voices": [
            {"key": v["key"], "name": v["name"], "sizes": list(v["sizes"].keys())}
            for v in list_voices()
        ],
    }


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...), engine: str = Form("transducer")):
    data = await file.read()
    try:
        samples = _decode_upload(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {e}")
    if engine == "ctc":
        rec = _get_ctc()
        stream = rec.create_stream()
        stream.accept_waveform(16000, samples)
        rec.decode_stream(stream)
        text = stream.result.text.strip()
    elif engine == "transducer":
        pcm16 = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        text = _get_transducer()._recognize_sync(pcm16)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown ASR engine '{engine}'.")
    return {"text": text, "engine": engine}


@app.post("/api/chat")
async def chat(payload: dict):
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'text'.")
    provider = str(payload.get("provider") or "echo").lower()
    if provider == "echo":
        return {"reply": text, "provider": provider}
    base_url = str(payload.get("base_url") or os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")).rstrip("/")
    model = str(payload.get("model") or os.getenv("LLM_MODEL", "lfm2.5-350m"))
    api_key = str(payload.get("api_key") or os.getenv("LLM_API_KEY", "local"))
    import httpx

    body = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Reply in the same language "
                    "mix the user uses, including Bahasa Malaysia, Mandarin, "
                    "Tamil or Singlish when they use them. Keep replies to "
                    "one or two short sentences."
                ),
            },
            {"role": "user", "content": text},
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                f"{base_url}/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {api_key}"},
            )
            r.raise_for_status()
            data = r.json()
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"LLM endpoint unreachable at {base_url}: {e}",
        )
    try:
        reply = data["choices"][0]["message"]["content"].strip()
    except Exception:
        raise HTTPException(status_code=502, detail=f"Unexpected LLM response shape: {str(data)[:300]}")
    return {"reply": reply, "provider": provider, "model": model}


_FORMATS = {
    "wav": ("audio/wav", "WAV", "PCM_16"),
    "mp3": ("audio/mpeg", "MP3", None),
    "flac": ("audio/flac", "FLAC", None),
    "opus": ("audio/ogg", "OGG", "OPUS"),
}


@app.post("/api/speak")
async def speak(payload: dict):
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'text'.")
    voice = str(payload.get("voice") or "yeeling")
    size = payload.get("size") or "fast"
    fmt = str(payload.get("format") or payload.get("response_format") or "wav").lower()
    if fmt != "pcm" and fmt not in _FORMATS:
        raise HTTPException(status_code=400, detail=f"Unsupported format '{fmt}'.")
    try:
        _key, _info, size_key, _cfg = resolve_voice(voice, size)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    kwargs = {}
    for param, lo, hi in (("speed", 0.25, 4.0), ("pitch", -4.0, 4.0), ("volume", 0.0, 2.0)):
        if payload.get(param) is not None:
            try:
                kwargs[param] = min(max(float(payload[param]), lo), hi)
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"Invalid '{param}' value.")
    tts = load_tts(voice=voice, size=size_key)
    audio, _sr = tts.speak(text, **kwargs)
    if fmt == "pcm":
        body = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        return Response(content=body, media_type="audio/pcm")
    media, sf_format, subtype = _FORMATS[fmt]
    buf = io.BytesIO()
    kw = {"format": sf_format}
    if subtype:
        kw["subtype"] = subtype
    sf.write(buf, audio, SAMPLE_RATE, **kw)
    return Response(content=buf.getvalue(), media_type=media)
