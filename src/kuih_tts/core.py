"""Kuih TTS core: model download, frontend loading, ONNX inference, EQ.

Mirrors the JS package (src/engine.js + src/index.js): rojak voices use
the bundled Python rojak frontend (spoken_text double pass + local_layer),
Hokkien voices use the bundled hokkien layer with dictionary data cached
from Hugging Face. Synthesis runs locally; nothing is uploaded.
"""
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from .voices import DEFAULT_SIZE, DEFAULT_VOICE, resolve_voice

SAMPLE_RATE = 24000
FRONTEND = Path(__file__).resolve().parent / "frontend"
_EQ = json.loads((Path(__file__).resolve().parent / "eq_data.json").read_text(encoding="utf-8"))


def _cache_root() -> Path:
    env = os.environ.get("KUIH_TTS_CACHE")
    root = Path(env) if env else Path.home() / ".cache" / "kuih_tts"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _load_module(name, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_rojak_mod = None
_local_mod = None
_hokkien_mod = None
_cantonese_mod = None


def _rojak_modules():
    global _rojak_mod, _local_mod
    if _rojak_mod is None:
        _local_mod = _load_module("kuih_local_layer", FRONTEND / "local_layer.py")
        _rojak_mod = _load_module("kuih_rojak_g2p", FRONTEND / "rojak_g2p.py")
    return _rojak_mod, _local_mod


def _hokkien_module():
    global _hokkien_mod
    if _hokkien_mod is None:
        _ensure_hokkien_dicts()
        _hokkien_mod = _load_module("kuih_hokkien_layer", FRONTEND / "hokkien_layer.py")
    return _hokkien_mod


def _cantonese_module():
    global _cantonese_mod
    if _cantonese_mod is None:
        _cantonese_mod = _load_module("kuih_cantonese_layer", FRONTEND / "cantonese_layer.py")
    return _cantonese_mod


def _ensure_hokkien_dicts(token=None):
    """Download the MoE Minnan dictionaries (from the public Yeelian repo)
    into the cache and point the vendored layer at them."""
    data_dir = _cache_root() / "hokkien-data"
    env_dir = data_dir
    os.environ.setdefault("KUIH_HOKKIEN_DATA", str(env_dir))
    need = ["dict-twblg.json", "dict-twblg-ext.json"]
    if all((env_dir / n).is_file() for n in need):
        return
    from huggingface_hub import hf_hub_download
    for n in need:
        hf_hub_download(repo_id="Suarify/kuih-tts-yeelian-hokkien-1mb-v0.1",
                        filename=f"frontend/data/hokkien/{n}", local_dir=str(data_dir),
                        token=token)
    # hf_hub_download with local_dir preserves the repo-relative path; flatten
    moved = data_dir / "frontend" / "data" / "hokkien"
    if moved.is_dir():
        for n in need:
            src = moved / n
            if src.is_file():
                src.replace(env_dir / n)


def _ensure_model(cfg, token=None):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=cfg.repo, filename=cfg.file, token=token)


def _apply_eq(samples, mode, table):
    if mode == "off" or not table:
        return np.asarray(samples, dtype=np.float32)
    a = np.asarray(samples, dtype=np.float64)
    hz, db = table["hz"], table["db"]
    freqs = np.fft.rfftfreq(len(a), 1 / 24000)
    lf = np.log2(np.maximum(freqs, 1))
    gain_db = np.interp(lf, np.log2(hz), db)
    if mode == "bright":
        gain_db = gain_db + 3.0 * np.exp(-0.5 * ((lf - np.log2(3200)) / 0.55) ** 2)
    y = np.fft.irfft(np.fft.rfft(a) * 10 ** (gain_db / 20), len(a))
    pk = np.abs(y).max()
    if pk > 0.97:
        y = y * (0.97 / pk)
    return y.astype(np.float32)


def _split_sentences(text):
    parts = re.split(r"(?<=[.!?…。！？])\s+|\n+", str(text or ""))
    return [p.strip() for p in parts if p.strip()]


def _chunk_ids(ids, vocab):
    """Split >510-token sequences at space/comma/dot boundaries (720-cap safe)."""
    if len(ids) <= 510:
        return [ids]
    out, start = [], 1
    space_id = vocab.get(" ")
    while start < len(ids) - 1:
        end = min(start + 500, len(ids) - 1)
        if end < len(ids) - 1:
            for k in range(end, start + 100, -1):
                if ids[k] == space_id or ids[k] == vocab.get(",") or ids[k] == vocab.get("."):
                    end = k + 1
                    break
        out.append([0] + ids[start:end] + [0])
        start = end
    return out


class KuihTTS:
    """One loaded Kuih voice (frontend + ONNX session)."""

    def __init__(self, key, info, size_key, cfg, session, frontend, hokkien=None, cantonese=None):
        self.voice = key
        self.size = size_key
        self.cfg = cfg
        self.info = info
        self.session = session
        self.frontend = frontend      # RojakG2P instance (rojak) or None
        self.hokkien = hokkien        # (HokkienG2P, module, vocab) or None
        self.cantonese = cantonese    # (CantoneseG2P, module, vocab) or None
        self.sample_rate = SAMPLE_RATE

    @classmethod
    def load(cls, voice=DEFAULT_VOICE, size=DEFAULT_SIZE, *, model=None, file=None,
             hf_token=None, local_path=None, warmup=True):
        import onnxruntime as ort
        key, info, size_key, cfg = resolve_voice(voice, size)
        if model:
            from dataclasses import replace
            cfg = replace(cfg, repo=model, file=file or cfg.file)
        path = local_path or _ensure_model(cfg, token=hf_token)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        if info.get("cantonese"):
            cl = _cantonese_module()
            vocab = cl.extend_vocab(
                json.loads((FRONTEND / "vocab_v11.json").read_text(encoding="utf-8"))["vocab"])
            frontend = cl.CantoneseG2P()
            inst = cls(key, info, size_key, cfg, session, None, None, cantonese=(frontend, cl, vocab))
        elif info["hokkien"]:
            hl = _hokkien_module()
            vocab = hl.extend_vocab(
                json.loads((FRONTEND / "vocab_v11.json").read_text(encoding="utf-8"))["vocab"])
            frontend = hl.HokkienG2P()
            inst = cls(key, info, size_key, cfg, session, None, (frontend, hl, vocab))
        else:
            rojak_mod, local_mod = _rojak_modules()
            g = rojak_mod.RojakG2P()
            inst = cls(key, info, size_key, cfg, session, g, None)
        if warmup:
            try:
                warm = "你今日食咗飯未呀？" if info.get("cantonese") else "汝食飽未？" if info["hokkien"] else "Selamat pagi."
                inst.synth_chunk(inst.phonemize(warm)[0])
            except Exception as e:  # noqa: BLE001 - warm-up is best-effort
                print(f"KuihTTS: warm-up synthesis failed: {e}", file=sys.stderr)
        return inst

    @classmethod
    def from_pretrained(cls, model, **kwargs):
        return cls.load(model=model, **kwargs)

    # -- tokenisation -----------------------------------------------------
    def phonemize(self, text):
        """Text -> list of token-id chunks (one per sentence, <=512 tokens)."""
        if self.cantonese:
            return self._phonemize_units(text, self.cantonese)
        if self.hokkien:
            return self._phonemize_hokkien(text)
        _, local_mod = _rojak_modules()
        out = []
        for sentence in _split_sentences(text) or [""]:
            spoken, _ = self.frontend.spoken_text(sentence)
            o = self.frontend.g2p(spoken)
            ids, _lg = local_mod.localize(o["ids"], o["lang_ids"], local_mod.ALL)
            out.extend(_chunk_ids(ids, local_mod._V))
        return [c for c in out if len(c) > 2]

    def _phonemize_hokkien(self, text):
        return self._phonemize_units(text, self.hokkien)

    def _phonemize_units(self, text, bundle):
        frontend, hl, vocab = bundle
        _, local_mod = _rojak_modules()
        out = []
        for sentence in _split_sentences(text) or [""]:
            ids, lang, prev = [0], [0], ""
            for ch, ipa, tt, _ in frontend.units(sentence):
                if ipa is None:
                    p = hl.PUNCT_MAP.get(ch, ch if ch in ",.!?;:" else "")
                    if p in vocab:
                        ids.append(vocab[p]); lang.append(0); prev = p
                    continue
                if len(ids) > 1 and prev not in ",.!?;:":
                    ids.append(vocab["/"]); lang.append(0)
                for c in ipa + tt:
                    ids.append(vocab[c]); lang.append(3); prev = c
            ids.append(0); lang.append(0)
            loc_ids, _ = local_mod.localize(ids, lang, local_mod.ALL)
            out.extend(_chunk_ids(loc_ids, vocab))
        return [c for c in out if len(c) > 2]

    # -- synthesis --------------------------------------------------------
    def synth_chunk(self, ids, speed=1.0, pitch=None, range_=1.0, eq="match", volume=1.0):
        if pitch is None:
            pitch = self.cfg.pitch
        f = lambda v: np.array([v], dtype=np.float32)  # noqa: E731
        # Some graphs declare fewer inputs (e.g. Yeeling 9M v0.2 has no
        # pitch/range); only feed the controls the session declares.
        names = {i.name for i in self.session.get_inputs()}
        feeds = {"input_ids": np.array([ids], dtype=np.int64), "speed": f(speed)}
        if not names or "pitch" in names:
            feeds["pitch"] = f(pitch)
        if not names or "range" in names:
            feeds["range"] = f(range_)
        out = self.session.run(None, feeds)[0].squeeze()
        if not out.size or not np.isfinite(out).all():
            raise RuntimeError("Invalid waveform from model")
        eq_key = "1m" if self.size == "fast" else self.size
        table = _EQ.get(f"{self.voice}-{eq_key}") if self.cfg.eq else None
        audio = _apply_eq(out, eq, table)
        v = float(volume) if volume is not None else 1.0
        if v != 1.0:
            audio = (audio * max(0.0, v)).astype(np.float32)
            pk = float(np.abs(audio).max()) if audio.size else 0.0
            if pk > 0.99:
                audio = (audio * (0.99 / pk)).astype(np.float32)
        return audio

    def stream(self, text, speed=1.0, pitch=None, range_=1.0, eq="match", volume=1.0, pause=0.12):
        """Yield one float32 array per sentence, with a short gap between."""
        gap = np.zeros(int(round(pause * SAMPLE_RATE)), dtype=np.float32)
        emitted = False
        for ids in self.phonemize(text):
            if emitted:
                yield gap.copy()
            yield self.synth_chunk(ids, speed=speed, pitch=pitch, range_=range_, eq=eq, volume=volume)
            emitted = True

    def speak(self, text, **kwargs):
        """Synthesize the whole text. Returns (audio_float32, sample_rate)."""
        parts = list(self.stream(text, **kwargs))
        audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        return audio, SAMPLE_RATE

    def speak_wav(self, text, **kwargs):
        """Synthesize and return a complete WAV as bytes."""
        import io
        import soundfile as sf
        audio, _sr = self.speak(text, **kwargs)
        buf = io.BytesIO()
        sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return buf.getvalue()


_instances = {}


def load_tts(voice=DEFAULT_VOICE, size=DEFAULT_SIZE, **kwargs):
    """Load (and cache) a KuihTTS instance for a voice/size."""
    key, _info, size_key, _cfg = resolve_voice(voice, size)
    cache_key = (key, size_key, kwargs.get("model"), kwargs.get("local_path"))
    inst = _instances.get(cache_key)
    if inst is None:
        inst = KuihTTS.load(voice=key, size=size_key, **kwargs)
        _instances[cache_key] = inst
    return inst


def speak(text, voice=DEFAULT_VOICE, size=DEFAULT_SIZE, **kwargs):
    """One-shot synthesis. Returns (audio_float32, sample_rate)."""
    return load_tts(voice, size, **{k: kwargs.pop(k) for k in list(kwargs) if k in ("model", "file", "hf_token", "local_path")}).speak(text, **kwargs)


def stream(text, voice=DEFAULT_VOICE, size=DEFAULT_SIZE, **kwargs):
    """Streaming synthesis: yields one float32 chunk per sentence."""
    load_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in ("model", "file", "hf_token", "local_path")}
    yield from load_tts(voice, size, **load_kw).stream(text, **kwargs)


def speak_wav(text, voice=DEFAULT_VOICE, size=DEFAULT_SIZE, **kwargs):
    """One-shot synthesis returning WAV bytes."""
    load_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in ("model", "file", "hf_token", "local_path")}
    return load_tts(voice, size, **load_kw).speak_wav(text, **kwargs)
