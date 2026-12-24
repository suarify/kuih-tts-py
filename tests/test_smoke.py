"""Smoke tests (no model downloads except the Hokkien dictionary).

Run with:  PYTHONPATH=python/src python python/tests/test_smoke.py
or under pytest from the python/ directory.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kuih_tts import early_stream, first_boundary, list_voices, resolve_model, resolve_voice
from kuih_tts.core import _rojak_modules


def test_registry():
    voices = list_voices()
    assert len(voices) == 12
    assert resolve_voice("lenglui")[2] == "2m"
    assert resolve_voice("yeeling")[2] == "1m"
    assert resolve_voice("yeelian")[2] == "1m"
    assert resolve_voice("yiklung", "9m")[3].file == "yiklung_v1_int8.onnx"
    assert resolve_model("yeeling", size="9m")["repo"].endswith("9mb-v0.2")
    assert resolve_model("yeeling", size="9m")["file"] == "yeeling_v0.2_int8.onnx"
    assert resolve_voice("yeelinghk")[2] == "1m"
    assert resolve_voice("yiklunghk")[2] == "9m"
    assert resolve_model("yeelinghk", size="9m")["file"] == "yeeling-hk_v1_int8.onnx"
    assert resolve_model("yiklunghk")["repo"].endswith("cantonese-9mb-v0.1")
    assert resolve_model("yana", size="9m")["file"] == "yana_v1_int8.onnx"
    # 1MB Fast 0.1 on every voice
    for v in voices:
        assert list(v["sizes"].keys())[0] == "fast", v["key"]
        assert v["sizes"]["fast"]["bytes"] == 987449
        assert v["sizes"]["fast"]["file"].endswith("-1mb-fast-0.1.onnx")
    assert resolve_voice("yeeling", "fast")[3].repo == "Suarify/kuih-tts-yeeling-rojak-1mb-fast-0.1"
    assert resolve_voice("yiklunghk", "fast")[3].file == "kuih-tts-yiklung-cantonese-1mb-fast-0.1.onnx"
    # early playback splitting (mirror of JS src/early.mjs)
    long_text = "我帮你check一下，kalau boleh, I call you back later lah. " + "Tambah satu lagi ayat untuk ujian. " * 3
    parts = first_boundary(long_text)
    assert len(parts) == 2 and parts[0].endswith("lah.") and parts[1].strip()
    assert first_boundary("Pendek.") == ["Pendek."]


def test_rojak_phonemize():
    rojak_mod, local_mod = _rojak_modules()
    g = rojak_mod.RojakG2P()
    spoken, _ = g.spoken_text("Kalau hujan nanti, saya ambil awak dekat stesen.")
    o = g.g2p(spoken)
    ids, _lg = local_mod.localize(o["ids"], o["lang_ids"], local_mod.ALL)
    assert len(ids) > 20 and ids[0] == 0 and ids[-1] == 0


def test_hokkien_phonemize():
    from kuih_tts.core import _ensure_hokkien_dicts, _hokkien_module
    _ensure_hokkien_dicts()
    hl = _hokkien_module()
    import json
    from pathlib import Path as _P
    vocab = hl.extend_vocab(
        json.loads((_P(hl.__file__).parent / "vocab_v11.json").read_text(encoding="utf-8"))["vocab"])
    g = hl.HokkienG2P()
    units = g.units("汝食飽未？")
    assert units and all(u[1] for u in units if u[1] is not None)
    assert vocab["₄"] == 26


if __name__ == "__main__":
    test_registry()
    test_rojak_phonemize()
    test_hokkien_phonemize()
    print("python smoke OK")
