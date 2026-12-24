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
    return FileResponse(page, headers={"Cache-Control": "no-store"})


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
            {"id": "friendly", "label": "Friendly bot (built-in, no LLM server)"},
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


def _friendly_reply(text: str) -> str:
    """Built-in warm replies in a Malaysian mix, no LLM server needed."""
    t = text.lower()

    def pick(options):
        return options[sum(t.encode("utf-8", "ignore")) % len(options)]

    if any(w in t for w in ("selamat pagi", "selamat petang", "selamat malam", "selamat datang", "hello", "hai", "vanakkam", "வணக்கம்", "你好", "早上好")):
        return pick([
            "Selamat pagi! Senang jumpa awak. Apa khabar hari ini?",
            "Hai! Terima kasih datang bersembang dengan saya. Apa yang awak nak buat hari ini?",
            "Hello! Bestnya dapat dengar suara awak. Ada apa saya boleh tolong?",
        ])
    if any(w in t for w in ("apa khabar", "how are you", "khabar baik", "sihat")):
        return pick([
            "Khabar baik, terima kasih tanya! Awak sihat? Ada apa-apa nak cerita hari ini?",
            "Baik-baik saja, terima kasih! Semoga awak pun sihat dan ceria hari ini.",
        ])
    if any(w in t for w in ("terima kasih", "thanks", "thank you", "谢谢")):
        return pick([
            "Sama-sama! Senang dapat bantu. Kalau ada lagi nak tanya, cakap saja ya.",
            "You are most welcome! Gembira saya dapat tolong awak hari ini.",
        ])
    if any(w in t for w in ("selamat tinggal", "jumpa lagi", "bye", "再见")):
        return pick([
            "Jumpa lagi! Take care, ya. Terima kasih singgah bersembang dengan saya.",
            "Bye! Jaga diri baik-baik, nanti kita sembang lagi.",
        ])
    if any(w in t for w in ("nama awak", "who are you", "siapa awak", "your name")):
        return "Saya bot Kuih, kawan sembang suara awak. Saya jawab guna suara Kuih Malaysian supaya bunyinya mesra dan tempatan."
    if any(w in t for w in ("apa ", "bila", "di mana", "kenapa", "bagaimana", "boleh", "how", "what", "where", "why", "?")):
        return pick([
            "Soalan yang bagus, terima kasih tanya! Saya masih belajar untuk jawab soalan macam tu dengan tepat. Cuba pendekkan sekali lagi, saya cuba sebaiknya.",
            "Hmm, soalan menarik! Saya belum pandai jawab semuanya, tapi saya dengar awak dengan baik. Cuba tanya dengan ayat yang lebih ringkas?",
        ])
    topic = text if len(text) <= 120 else text[:120] + "..."
    return pick([
        f"Menarik tu: {topic} Terima kasih berkongsi dengan saya. Ada lagi yang awak nak tanya?",
        f"Faham, bunyinya best: {topic} Cerita lagilah, saya dengar dengan senang hati.",
    ])


@app.post("/api/chat")
async def chat(payload: dict):
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'text'.")
    provider = str(payload.get("provider") or "friendly").lower()
    if provider == "friendly":
        return {"reply": _friendly_reply(text), "provider": provider}
    if provider == "echo":
        return {"reply": text, "provider": provider}
    base_url = str(payload.get("base_url") or os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")).rstrip("/")
    model = str(payload.get("model") or os.getenv("LLM_MODEL", "lfm2.5-350m"))
    api_key = str(payload.get("api_key") or os.getenv("LLM_API_KEY", "local"))
    import httpx

    system_prompt = str(payload.get("system_prompt") or "").strip() or (
        "You are a warm, friendly Malaysian assistant. Answer in natural "
        "Singlish and Manglish style, switching between English, Melayu and "
        "Mandarin the way the user does. Keep replies short (one or two "
        "sentences), simple and friendly, with a little lah, lor or mah when "
        "it fits. Be encouraging, never formal or robotic. If you do not "
        "know something, say so kindly in the same mix and invite a simpler question."
    )
    body = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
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
        # Live conversation must not die because llama.cpp is not up yet:
        # answer with the built-in friendly responder and flag the fallback.
        return {
            "reply": _friendly_reply(text),
            "provider": provider,
            "fallback": True,
            "llm_error": f"LLM endpoint unreachable at {base_url}: {e}"[:300],
        }
    try:
        reply = data["choices"][0]["message"]["content"].strip()
    except Exception:
        return {
            "reply": _friendly_reply(text),
            "provider": provider,
            "fallback": True,
            "llm_error": f"Unexpected LLM response shape: {str(data)[:300]}",
        }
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
