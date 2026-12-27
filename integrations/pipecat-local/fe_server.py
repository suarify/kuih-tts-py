"""Local tester server for the Pipecat cascade frontend.

Serves frontend/index.html and three small endpoints that mirror the
Pipecat pipeline stages so you can test each hop in a browser:

    POST /api/transcribe   audio upload -> Malaysian STT text (transducer or CTC)
    POST /api/chat         text -> LLM reply (echo, or any OpenAI-compatible
                           local server serving your local LLM)
    POST /api/speak        text -> Kuih audio bytes (wav/mp3/flac/opus/pcm)

Run from this folder:

    uvicorn fe_server:app --host 127.0.0.1 --port 8001

Then open http://127.0.0.1:8001/
"""
import io
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from kuih_tts import SAMPLE_RATE, list_voices, load_tts, resolve_voice
from malaysian_stt import MalaysianTransducerSTTService

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent
CTC_REPO = os.getenv("ASR_CTC_REPO", "")

app = FastAPI(title="Kuih Pipecat cascade tester")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_transducer = None
_ctc_recognizer = None


def _get_transducer() -> MalaysianTransducerSTTService:
    global _transducer
    if _transducer is None:
        local = HERE / "models" / "malaysian-transducer"
        env_dir = os.getenv("ASR_MODEL_DIR")
        model_dir = env_dir or (str(local) if local.exists() else None)
        _transducer = MalaysianTransducerSTTService(model_dir=model_dir)
    return _transducer


def _get_ctc():
    global _ctc_recognizer
    if _ctc_recognizer is None:
        from huggingface_hub import snapshot_download

        local_ctc = HERE / "models" / "malaysian-ctc"
        if (local_ctc / "model.int8.onnx").exists():
            base = local_ctc
        elif CTC_REPO:
            base = Path(
                snapshot_download(
                    repo_id=CTC_REPO,
                    allow_patterns=["model.int8.onnx", "tokens.txt"],
                )
            )
        else:
            raise FileNotFoundError(
                "Malaysian CTC ASR files not found. Place model.int8.onnx and "
                "tokens.txt in models/malaysian-ctc/ or set ASR_CTC_REPO."
            )
        # The Malaysian CTC export is a Zipformer CTC model in sherpa-onnx terms.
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
            {"id": "transducer", "label": "Malaysian Transducer (default)"},
            {"id": "ctc", "label": "Malaysian CTC"},
        ],
        "llm_providers": [
            {"id": "friendly", "label": "Friendly bot (built-in, no LLM server)"},
            {"id": "echo", "label": "Echo (no LLM, repeats transcript)"},
            {"id": "lfm", "label": "your local LLM via llama.cpp"},
            {"id": "custom", "label": "Custom OpenAI-compatible"},
        ],
        "formats": ["wav", "mp3", "flac", "opus", "pcm"],
        "llm_default_base_url": os.getenv("LLM_BASE_URL", "http://localhost:8080/v1"),
        "llm_default_model": os.getenv("LLM_MODEL", "qwen2.5-1.5b-instruct"),
        "voices": [
            {"key": v["key"], "name": v["name"], "sizes": list(v["sizes"].keys())}
            for v in list_voices()
        ],
    }


@app.post("/api/warmup")
async def warmup(payload: dict):
    """Preload the selected models so the first live turn has no cold load.

    Called by the frontend when Start live conversation is pressed: loads the
    selected ASR engine, loads (and tiny-synths) the selected Kuih voice,
    and checks the LLM endpoint is reachable. Failures are reported in the
    result instead of failing the request, so the UI can continue with the
    friendly fallback if the LLM is down.
    """
    engine = str(payload.get("engine") or "transducer").lower()
    voice = str(payload.get("voice") or "yiklun")
    size = payload.get("size") or "fast"
    result = {"ok": True, "engine": engine, "voice": voice, "size": size}
    t0 = time.time()
    try:
        if engine == "ctc":
            _get_ctc()
        else:
            svc = _get_transducer()
            _loader = getattr(svc, "_load", None)
            if callable(_loader):
                _loader()
        result["stt_ms"] = int((time.time() - t0) * 1000)
    except Exception as e:
        result["stt_error"] = str(e)[:300]
    t0 = time.time()
    try:
        _key, _info, size_key, _cfg = resolve_voice(voice, size)
        synth_voice = _SINGLE_LANG_FALLBACK.get(_key, voice)
        tts = load_tts(voice=synth_voice, size=size_key)
        tts.speak("Ah.")
        result["tts_ms"] = int((time.time() - t0) * 1000)
        result["tts_voice"] = synth_voice
    except Exception as e:
        result["tts_error"] = str(e)[:300]
    provider = str(payload.get("provider") or "friendly").lower()
    if provider in ("lfm", "custom"):
        base_url = str(payload.get("base_url") or os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")).rstrip("/")
        t0 = time.time()
        try:
            import httpx

            async with httpx.AsyncClient(timeout=2.5) as client:
                r = await client.get(f"{base_url}/models")
                r.raise_for_status()
            result["llm_ms"] = int((time.time() - t0) * 1000)
            result["llm"] = "ready"
        except Exception as e:
            result["llm"] = "unreachable"
            result["llm_error"] = str(e)[:200]
    print(str(result).encode("ascii", "backslashreplace").decode("ascii"), flush=True)
    return result


def _prep_for_asr(samples: np.ndarray) -> np.ndarray:
    """Peak-normalize quiet speech and pad with silence.

    Short words (one or two syllables) are often missed by offline
    recognizers when the clip is quiet or has no leading/trailing
    silence. Normalizing to a healthy peak and adding 200 ms of
    silence at both ends makes those short utterances decode reliably
    on both the transducer and CTC engines.
    """
    if len(samples) == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if 0.0 < peak < 0.9:
        samples = samples * (0.9 / peak)
    pad = np.zeros(int(0.2 * 16000), dtype=np.float32)
    return np.concatenate([pad, samples.astype(np.float32), pad])


def _collapse_repeats(text: str) -> str:
    words = text.split()
    if len(words) < 2:
        return text
    for p in range(1, len(words) // 2 + 1):
        if len(words) % p == 0 and words == words[:p] * (len(words) // p):
            return " ".join(words[:p])
    out = []
    for w in words:
        if not out or out[-1].strip(",.!?").lower() != w.strip(",.!?").lower():
            out.append(w)
    return " ".join(out)


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...), engine: str = Form("transducer")):
    data = await file.read()
    try:
        samples = _decode_upload(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {e}")
    samples = _prep_for_asr(samples)

    def run_ctc(chunk):
        stream = _get_ctc().create_stream()
        stream.accept_waveform(16000, chunk)
        _get_ctc().decode_stream(stream)
        return stream.result.text.strip()

    def run_transducer(chunk):
        pcm16 = (np.clip(chunk, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        return _get_transducer()._recognize_sync(pcm16)

    if engine == "ctc":
        runner = run_ctc
    elif engine == "transducer":
        runner = run_transducer
    else:
        raise HTTPException(status_code=400, detail=f"Unknown ASR engine '{engine}'.")
    text = runner(samples)
    gap = np.zeros(int(0.2 * 16000), dtype=np.float32)
    repeated = np.concatenate([samples, gap, samples, gap, samples])
    if not text and len(samples) < int(1.2 * 16000):
        # Isolated short words often decode empty on the first pass.
        # Repeating the clip with silence gaps gives the recognizer
        # more frames to lock onto; duplicates are collapsed after.
        text = _collapse_repeats(runner(repeated))
    elif text and len(samples) < int(2.5 * 16000) and len(text.split()) <= 2:
        rep_text = _collapse_repeats(runner(repeated))
        if len(rep_text.split()) > len(text.split()):
            text = rep_text
    if not text:
        # Cross-engine fallback: the other ASR engine sometimes
        # registers a short clip the first engine missed entirely.
        other = run_transducer if engine == "ctc" else run_ctc
        text = other(samples)
        if not text and len(samples) < int(1.2 * 16000):
            text = _collapse_repeats(other(repeated))
    # Suspiciously few words for the audio length: the other engine often
    # captures words the first one dropped, so keep the fuller transcript.
    duration_s = len(samples) / 16000.0
    if text and duration_s >= 2.0 and len(text.split()) < max(2, int(duration_s * 1.2)):
        other = run_transducer if engine == "ctc" else run_ctc
        try:
            other_text = other(samples)
            if len(other_text.split()) > len(text.split()):
                text = other_text
        except Exception:
            pass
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
    if any(w in t for w in ("dengar saya", "can you hear", "hear me", "dengar tak")):
        return "Ya, saya dengar awak jelas! Teruskan bercakap, saya dengar elok-elok."
    if any(w in t for w in ("speak mandarin", "cakap mandarin", "talk mandarin", "华语", "中文")):
        return "当然可以！我会说一点华语。我们用华语聊一聊，好不好？你今天过得怎么样？"
    if any(w in t for w in ("speak tamil", "cakap tamil", "தமிழ்")):
        return "வணக்கம்! என்னால் தமிழ் பேச முடியும். எப்படி இருக்கீங்க?"
    if any(w in t for w in ("speak cantonese", "cakap cantonese", "广东话", "廣東話")):
        return "梗係可以啦！我哋用廣東話傾偈好唔好？"
    if any(w in t for w in ("speak hokkien", "cakap hokkien", "福建话", "福建話")):
        return "好啊！我们讲福建话好无？你今仔日好无？"
    if any(w in t for w in ("cakap melayu", "speak malay", "bahasa melayu", "cakap bahasa")):
        return "Boleh sangat! Saya cakap Melayu dengan awak sekarang. Apa khabar awak hari ini?"
    if any(w in t for w in ("speak english", "cakap english", "inggeris")):
        return "Of course! Let's chat in English for a bit. How is your day going?"
    if any(w in t for w in ("pukul berapa", "jam berapa", "what time", "hari apa", "tarikh", "what day", "what is the date")):
        now = datetime.now()
        days = ["Isnin", "Selasa", "Rabu", "Khamis", "Jumaat", "Sabtu", "Ahad"]
        h12 = now.hour % 12 or 12
        part = "pagi" if now.hour < 12 else ("tengah hari" if now.hour < 14 else ("petang" if now.hour < 19 else "malam"))
        return f"Sekarang pukul {h12}:{now.minute:02d} {part}, hari {days[now.weekday()]}."
    if "capital" in t or "ibu negara" in t:
        return "Ibu negara Malaysia ialah Kuala Lumpur. Awak pernah pergi sana?"
    if any(w in t for w in ("boleh buat apa", "what can you do", "tolong saya", "help me", "bantu saya")):
        return "Boleh! Saya boleh dengar awak cakap Melayu, English atau Mandarin, balas dengan mesra, dan sebutkan guna suara Kuih. Awak nak cuba ayat apa dulu?"
    if re.search(r"\bcats?\b", t) or "kucing" in t:
        return pick([
            "Comelnya kucing! Awak ada kucing di rumah ke? Nama dia apa?",
            "Meow! Kucing memang comel. Awak suka kucing warna apa?",
        ])
    if re.search(r"\bdogs?\b", t) or "anjing" in t:
        return "Anjing pun comel juga! Awak ada anjing di rumah ke? Dia suka main apa?"
    if any(w in t for w in ("joke", "lawak", "funny", "kelakar", "jenaka")):
        return pick([
            "Kenapa kucing takut air? Sebab bulunya tak nak basah, meow!",
            "Kenapa ayam lintas jalan? Sebab dia nak pergi seberang lah, obvious kan?",
            "Apa beza awak dengan bintang? Bintang di langit, awak di hati saya. Ehh, gurau ya!",
        ])
    if any(w in t for w in ("cerita", "story", "tell me a story")):
        return "Ada satu cerita pendek: seekor kucing kecil sesat di pasar malam, jumpa lampu warna-warni, lepas tu berani pulang ke rumah. Tamat. Best tak cerita tu?"
    if any(w in t for w in ("nyanyi", "menyanyi", "sing a song", "lagu")):
        return "Saya tak pandai menyanyi sangat, tapi saya boleh pantun: Anak dara memetik bunga, bunga melur harum baunya. Suara Kuih teman berbual, hati gembira sepanjang masa."
    if "chicken rice" in t:
        return "Chicken rice memang sedap! Yang roasted moist dengan sambal halia pedas tu memang ngam. Awak suka roasted atau steam?"
    if "nasi lemak" in t:
        return "Nasi lemak memang best! Pedas sikit, sambal manis, telur sebiji. Awak suka nasi lemak dengan ayam atau ikan bilis lebih?"
    if any(w in t for w in ("makan", "lapar", "hungry", "food", "makanan", "sedap", "tempat makan")) or re.search(r"\b(eat|rice)\b", t):
        return "Perut bunyi ya? Jom tapau nasi lemak atau singgah mamak, teh tarik satu pun cukup untuk temankan awak."
    if any(w in t for w in ("hujan", "cuaca", "weather", "panas")):
        return "Saya tak tengok cuaca dari sini, tapi kalau hujan lebat di luar tu, duduk rumah minum teh panas pun best juga. Hujan ke di tempat awak?"
    if any(w in t for w in ("di mana awak", "where are you", "awak duduk mana")):
        return "Saya duduk dalam komputer awak sekarang, teman awak bersembang. Awak pula duduk di mana sekarang?"
    if any(w in t for w in ("umur awak", "your age", "how old")):
        return "Saya baru lahir dalam program ni, umur saya kira detik perbualan kita saja. Awak umur berapa?"
    if any(w in t for w in ("suka awak", "love you", "i love you")):
        return "Aww, terima kasih! Saya pun suka bersembang dengan awak."
    topic = text if len(text) <= 120 else text[:120] + "..."
    if any(w in t for w in ("apa ", "bila", "di mana", "kenapa", "bagaimana", "boleh", "how", "what", "where", "why", "?")):
        return pick([
            f"Hmm, kalau pasal tu, saya jawab ikut faham saya ya: {topic} Apa pendapat awak sendiri tentang tu?",
            "Soalan best tu! Saya suka cara awak tanya. Jawapan ringkas saya: cuba dulu, lepas tu kita tengok hasilnya sama-sama.",
            "Nak saya jawab dalam Melayu, Mandarin atau English? Cakap saja gaya awak, saya ikut.",
            "Saya dengar awak. Kalau tu soalan belajar, kita jawab sikit-sikit ya, satu langkah pada satu masa.",
        ])
    return pick([
        f"Menarik tu: {topic} Terima kasih berkongsi dengan saya. Ada lagi yang awak nak tanya?",
        f"Faham, bunyinya best: {topic} Cerita lagilah, saya dengar dengan senang hati.",
    ])


_FRIENDLY_SYSTEM_PROMPT = (
    "You are a warm, friendly Malaysian voice assistant. ALWAYS answer in "
    "natural Manglish. Never answer in formal English, formal Bahasa Melayu "
    "or Mandarin alone. Mix English and Bahasa Melayu in every reply and "
    "mix a few Malay words into every sentence (for example memang, sikit, "
    "boleh, pergi, hari ini, sangat, bersama), add a short Mandarin phrase "
    "now and then (好啊, 可以, 没问题, 谢谢), and end most sentences with a "
    "particle such as lah, leh, lor, mah, bah or ah. Keep to one or two "
    "short spoken sentences. "
    "Examples: Q: How is the weather today? A: Hari ini panas sikit lah, "
    "but okay saja — 好啊, jangan lupa minum air banyak ya! "
    "Q: Apa khabar awak hari ini? A: Baik saja lor, thanks for asking — 好啊, "
    "jom sembang pasal rancangan hari ini? Be kind and encouraging, never argue, and if "
    "you do not know something, say so kindly and ask a simpler question. "
    "Only switch to a single language if the user explicitly asks for only "
    "that language. "
)


def _clean_llm_reply(reply) -> str:
    """Cap LLM replies at eight sentences / 900 chars (anti-loop safety only;
long replies should still be read to the end)."""
    t = " ".join(str(reply or "").split()).strip()
    t = re.sub(r"<think>.*?</think>", " ", t, flags=re.S)
    t = re.sub(r"<\|channel>thought.*?<channel\|>", " ", t, flags=re.S)
    t = re.sub(r"<reasoning>.*?</reasoning>", " ", t, flags=re.S)
    t = " ".join(t.split()).strip()
    if not t:
        return ""
    parts = [m.group(0).strip() for m in re.finditer(r"[^.!?。！？]+[.!?。！？]*", t) if m.group(0).strip()]
    out = " ".join(parts[:8]) if parts else t
    if len(out) > 900:
        out = out[:900].rsplit(" ", 1)[0].rstrip(" ,") + "."
    return out


def _messages_with_history(payload, system_prompt, text):
    """Build [system, ...recent history..., user]. The tester is single-turn
    by default; the frontend sends the last few live turns as `history` so
    follow-ups (\"what did I just ask?\") work instead of starting cold."""
    messages = [{"role": "system", "content": system_prompt}]
    hist = payload.get("history") or []
    if isinstance(hist, list):
        for item in hist[-6:]:
            if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
                content = str(item.get("content") or "").strip()
                if content:
                    messages.append({"role": item["role"], "content": content[:500]})
    messages.append({"role": "user", "content": text})
    return messages


def _log_llm_request(provider, model, base_url, system_prompt, text, extra=""):
    line = (
        f"[llm-request] provider={provider} model={model} base={base_url} "
        f"system_chars={len(system_prompt)}{extra} user={text[:120]!r}"
    )
    # Never let logging crash a chat turn (cp1252 consoles choke on Hanzi):
    print(line.encode("ascii", "backslashreplace").decode("ascii"), flush=True)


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
    model = str(payload.get("model") or os.getenv("LLM_MODEL", "qwen2.5-1.5b-instruct"))
    api_key = str(payload.get("api_key") or os.getenv("LLM_API_KEY", "local"))
    import httpx

    system_prompt = str(payload.get("system_prompt") or "").strip() or _FRIENDLY_SYSTEM_PROMPT
    messages = _messages_with_history(payload, system_prompt, text)
    _log_llm_request(provider, model, base_url, system_prompt, text, f" messages={len(messages)} max_tokens=220 temp=0.7")
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": 220,
        "temperature": 0.7,
        "top_p": 0.9,
        "repeat_penalty": 1.15,
        "chat_template_kwargs": {"enable_thinking": False},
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
        reply = _clean_llm_reply(data["choices"][0]["message"]["content"])
    except Exception:
        return {
            "reply": _friendly_reply(text),
            "provider": provider,
            "fallback": True,
            "llm_error": f"Unexpected LLM response shape: {str(data)[:300]}",
        }
    return {"reply": reply, "provider": provider, "model": model}


# Single-language voices cannot phonemize Latin/Malay text (KeyError in the
# frontend layer). Fall back to the matching-gender rojak voice for such text
# instead of returning a 500 with no audio.
_SINGLE_LANG_FALLBACK = {
    "yeelian": "yeeling",
    "yiklung": "yiklun",
    "yeelinghk": "yeeling",
    "yiklunghk": "yiklun",
}
_HAS_HAN = re.compile(r"[一-鿿]")

_FORMATS = {
    "wav": ("audio/wav", "WAV", "PCM_16"),
    "mp3": ("audio/mpeg", "MP3", None),
    "flac": ("audio/flac", "FLAC", None),
    "opus": ("audio/ogg", "OGG", "OPUS"),
}


@app.post("/api/chat/stream")
async def chat_stream(payload: dict):
    """Streaming chat as server-sent events: token events, then one done event."""
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'text'.")
    provider = str(payload.get("provider") or "friendly").lower()

    def ev(obj):
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

    def word_events(reply):
        words = reply.split(" ")
        for i, w in enumerate(words):
            piece = w + (" " if i < len(words) - 1 else "")
            yield ev({"type": "token", "text": piece})

    async def gen():
        if provider in ("friendly", "echo"):
            reply = _friendly_reply(text) if provider == "friendly" else text
            for chunk in word_events(reply):
                yield chunk
            yield ev({"type": "done", "reply": reply, "provider": provider})
            return
        base_url = str(payload.get("base_url") or os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")).rstrip("/")
        model = str(payload.get("model") or os.getenv("LLM_MODEL", "qwen2.5-1.5b-instruct"))
        api_key = str(payload.get("api_key") or os.getenv("LLM_API_KEY", "local"))
        system_prompt = str(payload.get("system_prompt") or "").strip() or _FRIENDLY_SYSTEM_PROMPT
        messages = _messages_with_history(payload, system_prompt, text)
        _log_llm_request(provider, model, base_url, system_prompt, text, " stream=1 max_tokens=220 temp=0.7")
        body = {
            "model": model,
            "messages": messages,
            "stream": True,
            "max_tokens": 220,
            "temperature": 0.7,
            "top_p": 0.9,
            "repeat_penalty": 1.15,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        import httpx

        full = ""
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream(
                    "POST",
                    f"{base_url}/chat/completions",
                    json=body,
                    headers={"Authorization": f"Bearer {api_key}"},
                ) as r:
                    r.raise_for_status()
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        shaft = line[5:].strip()
                        if shaft == "[DONE]":
                            break
                        try:
                            obj = json.loads(shaft)
                            delta = obj["choices"][0]["delta"].get("content") or ""
                        except Exception:
                            continue
                        if delta:
                            full += delta
                            yield ev({"type": "token", "text": delta})
                            _tail = full.rstrip()
                            if (
                                sum(full.count(c) for c in ".!?。！？") >= 8
                                or len(full) >= 1200
                                or (len(full) >= 900 and _tail and _tail[-1] in ".!?。！？")
                            ):
                                break
        except Exception as e:
            reply = _friendly_reply(text)
            for chunk in word_events(reply):
                yield chunk
            yield ev({
                "type": "done",
                "reply": reply,
                "provider": provider,
                "fallback": True,
                "llm_error": f"LLM endpoint unreachable at {base_url}: {e}"[:300],
            })
            return
        yield ev({"type": "done", "reply": _clean_llm_reply(full), "provider": provider, "model": model})

    from fastapi.responses import StreamingResponse

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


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
    _orig_key = _key
    if _key in _SINGLE_LANG_FALLBACK and not _HAS_HAN.search(text):
        _fb = _SINGLE_LANG_FALLBACK[_key]
        try:
            _key, _info, size_key, _cfg = resolve_voice(_fb, size_key)
        except ValueError:
            _key, _info, size_key, _cfg = resolve_voice(_fb, "fast")
        voice = _fb
    kwargs = {}
    for param, lo, hi in (("speed", 0.25, 4.0), ("pitch", -4.0, 4.0), ("volume", 0.0, 2.0)):
        if payload.get(param) is not None:
            try:
                kwargs[param] = min(max(float(payload[param]), lo), hi)
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"Invalid '{param}' value.")
    tts = load_tts(voice=voice, size=size_key)
    try:
        audio, _sr = tts.speak(text, **kwargs)
    except Exception:
        _fb = _SINGLE_LANG_FALLBACK.get(_orig_key)
        if not _fb or voice == _fb:
            raise
        try:
            _k2, _i2, _sk2, _c2 = resolve_voice(_fb, size_key)
        except ValueError:
            _k2, _i2, _sk2, _c2 = resolve_voice(_fb, "fast")
        audio, _sr = load_tts(voice=_fb, size=_sk2).speak(text, **kwargs)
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
