"""Kuih TTS voice registry (mirror of the JS package's src/voices.js).

Repositories are public on Hugging Face, named
kuih-tts-<voice>-<rojak|rojak-tamil|hokkien|cantonese>-<1mb|2mb|9mb>-v0.1.
Standardized local names are kuih-tts-<size>-<voice>-<version>.
RTF/speed are local graph-inference measurements (1 thread, median).
Every voice also has a "fast" size: the 1MB Fast 0.1 graph (987,449 bytes),
same pitch/EQ behaviour as its 1m graph.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SizeCfg:
    repo: str
    file: str
    bytes: int
    pitch: float
    eq: bool
    rtf: Optional[float]
    speed_x: Optional[float]

    @property
    def card(self) -> str:
        return f"https://huggingface.co/{self.repo}/tree/main"


def _repo(name: str, kind: str, size: str, ver: str = "0.1") -> str:
    return f"Suarify/kuih-tts-{name}-{kind}-{size}-v{ver}"


_BYTES_2M = {
    "yeeling": 1998285, "yiklun": 1998759, "yamini": 1998267, "yogesh": 1998395,
    "yana": 1998239, "yazir": 1998413, "yashini": 1998267, "yogeshan": 1998395,
}
_BYTES_1M = {
    "yeeling": 986120, "yiklun": 986248, "yamini": 986120, "yogesh": 986248,
    "yana": 986120, "yazir": 986248, "yashini": 986120, "yogeshan": 986248,
    "yeelian": 986120, "yiklung": 986248,
}
_BYTES_9M = {
    "yeeling": 9270946, "yiklun": 9271074, "yamini": 9270946, "yogesh": 9271074,
    "yana": 9270946, "yazir": 9271074, "yashini": 9270946, "yogeshan": 9271074,
    "yeelian": 9270946, "yiklung": 9271074,
}


def _rojak(name, kind, file2, file9, r1, s1, r2, s2, r9, s9, eq, pitch=0.0, repo9=None):
    return {
        "1m": SizeCfg(_repo(name, kind, "1mb"), f"kuih-tts-1mb-{name}-v0.1.onnx",
                      _BYTES_1M[name], pitch, eq, r1, s1),
        "2m": SizeCfg(_repo(name, kind, "2mb"), file2,
                      _BYTES_2M[name], pitch, eq, r2, s2),
        "9m": SizeCfg(repo9 or _repo(name, kind, "9mb"), file9,
                      _BYTES_9M[name], pitch, eq, r9, s9),
    }


VOICES = {
    "yeeling": {"name": "Yeeling", "gender": "female", "tamil": False, "hokkien": False,
                "sizes": {
                    "fast": SizeCfg("Suarify/kuih-tts-yeeling-rojak-1mb-fast-0.2", "kuih-tts-yeeling-rojak-1mb-fast-0.2.onnx",
                                    991590, 1.0, False, None, None),
                    "1m": SizeCfg(_repo("yeeling", "rojak", "1mb", "0.2"), "kuih-tts-yeeling-rojak-1mb-v0.2.onnx",
                                  984950, 1.0, False, 0.033, 30.4),
                    "2m": SizeCfg(_repo("yeeling", "rojak", "2mb"), "kuih-tts-2m-lenglui-0.1.onnx",
                                  1998285, 1.0, False, 0.039, 25.9),
                    "9m": SizeCfg(_repo("yeeling", "rojak", "9mb", "0.3"), "yeeling_v0.3_int8.onnx",
                                  9270946, 1.0, False, 0.047, 21.4),
                }},
    "yiklun": {"name": "Yiklun", "gender": "male", "tamil": False, "hokkien": False,
                "sizes": {
                    "fast": SizeCfg("Suarify/kuih-tts-yiklun-rojak-1mb-fast-0.2", "kuih-tts-yiklun-rojak-1mb-fast-0.2.onnx",
                                    991590, 0.0, False, None, None),
                    "1m": SizeCfg(_repo("yiklun", "rojak", "1mb", "0.2"), "kuih-tts-yiklun-rojak-1mb-v0.2.onnx",
                                  985216, 0.0, False, 0.040, 24.8),
                    "2m": SizeCfg(_repo("yiklun", "rojak", "2mb"), "kuih-tts-2m-lengchai-0.1.onnx",
                                  1998759, 0.0, False, 0.047, 21.2),
                    "9m": SizeCfg(_repo("yiklun", "rojak", "9mb"), "yeelun_v1_int8.onnx",
                                  9271074, 0.0, False, 0.049, 20.4),
                }},
    "yamini": {"name": "Yamini", "gender": "female", "tamil": False, "hokkien": False,
                "sizes": {
                    "fast": SizeCfg("Suarify/kuih-tts-yamini-rojak-1mb-fast-0.2", "kuih-tts-yamini-rojak-1mb-fast-0.2.onnx",
                                    991590, 0.0, True, None, None),
                    "1m": SizeCfg(_repo("yamini", "rojak", "1mb", "0.2"), "kuih-tts-yamini-rojak-1mb-v0.2.onnx",
                                  984950, 0.0, True, 0.032, 31.6),
                    "2m": SizeCfg(_repo("yamini", "rojak", "2mb"), "kuih-tts-2m-yamini-0.1.onnx",
                                  1998267, 0.0, True, 0.041, 24.6),
                    "9m": SizeCfg(_repo("yamini", "rojak", "9mb"), "yamini_v1_int8.onnx",
                                  9270946, 0.0, True, 0.043, 23.5),
                }},
    "yogesh": {"name": "Yogesh", "gender": "male", "tamil": False, "hokkien": False,
                "sizes": {
                    "fast": SizeCfg("Suarify/kuih-tts-yogesh-rojak-1mb-fast-0.2", "kuih-tts-yogesh-rojak-1mb-fast-0.2.onnx",
                                    991590, 0.0, True, None, None),
                    "1m": SizeCfg(_repo("yogesh", "rojak", "1mb", "0.2"), "kuih-tts-yogesh-rojak-1mb-v0.2.onnx",
                                  985216, 0.0, True, 0.040, 25.1),
                    "2m": SizeCfg(_repo("yogesh", "rojak", "2mb"), "kuih-tts-2m-yogesh-0.1.onnx",
                                  1998395, 0.0, True, 0.047, 21.3),
                    "9m": SizeCfg(_repo("yogesh", "rojak", "9mb"), "yogesh_v1_int8.onnx",
                                  9271074, 0.0, True, 0.051, 19.8),
                }},
    "yana": {"name": "Yana", "gender": "female", "tamil": False, "hokkien": False,
                "sizes": {
                    "fast": SizeCfg("Suarify/kuih-tts-yana-rojak-1mb-fast-0.2", "kuih-tts-yana-rojak-1mb-fast-0.2.onnx",
                                    991590, 0.0, True, None, None),
                    "1m": SizeCfg(_repo("yana", "rojak", "1mb", "0.2"), "kuih-tts-yana-rojak-1mb-v0.2.onnx",
                                  984950, 0.0, True, 0.034, 29.9),
                    "2m": SizeCfg(_repo("yana", "rojak", "2mb"), "kuih-tts-2m-yana-0.1.onnx",
                                  1998239, 0.0, True, 0.043, 23.2),
                    "9m": SizeCfg(_repo("yana", "rojak", "9mb"), "yana_v1_int8.onnx",
                                  9270946, 0.0, True, 0.043, 23.2),
                }},
    "yazir": {"name": "Yazir", "gender": "male", "tamil": False, "hokkien": False,
                "sizes": {
                    "fast": SizeCfg("Suarify/kuih-tts-yazir-rojak-1mb-fast-0.2", "kuih-tts-yazir-rojak-1mb-fast-0.2.onnx",
                                    991590, 0.0, True, None, None),
                    "1m": SizeCfg(_repo("yazir", "rojak", "1mb", "0.2"), "kuih-tts-yazir-rojak-1mb-v0.2.onnx",
                                  985216, 0.0, True, 0.040, 24.8),
                    "2m": SizeCfg(_repo("yazir", "rojak", "2mb"), "kuih-tts-2m-yazir-0.1.onnx",
                                  1998413, 0.0, True, 0.047, 21.4),
                    "9m": SizeCfg(_repo("yazir", "rojak", "9mb"), "yazir_v1_int8.onnx",
                                  9271074, 0.0, True, 0.050, 20.1),
                }},
    "yashini": {"name": "Yashini", "gender": "female", "tamil": True, "hokkien": False,
                "sizes": {
                    "fast": SizeCfg("Suarify/kuih-tts-yashini-rojak-tamil-1mb-fast-0.2", "kuih-tts-yashini-rojak-tamil-1mb-fast-0.2.onnx",
                                    991590, 0.0, True, None, None),
                    "1m": SizeCfg(_repo("yashini", "rojak-tamil", "1mb", "0.2"), "kuih-tts-yashini-rojak-tamil-1mb-v0.2.onnx",
                                  984950, 0.0, True, 0.033, 30.4),
                    "2m": SizeCfg(_repo("yashini", "rojak-tamil", "2mb"), "kuih-tts-2m-yashini-0.1.onnx",
                                  1998267, 0.0, True, 0.039, 25.8),
                    "9m": SizeCfg(_repo("yashini", "rojak-tamil", "9mb"), "yashini_v1_int8.onnx",
                                  9270946, 0.0, True, 0.042, 24.1),
                }},
    "yogeshan": {"name": "Yogeshan", "gender": "female", "tamil": True, "hokkien": False,
                "sizes": {
                    "fast": SizeCfg("Suarify/kuih-tts-yogeshan-rojak-tamil-1mb-fast-0.2", "kuih-tts-yogeshan-rojak-tamil-1mb-fast-0.2.onnx",
                                    991590, 0.0, True, None, None),
                    "1m": SizeCfg(_repo("yogeshan", "rojak-tamil", "1mb", "0.2"), "kuih-tts-yogeshan-rojak-tamil-1mb-v0.2.onnx",
                                  984950, 0.0, True, 0.041, 24.3),
                    "2m": SizeCfg(_repo("yogeshan", "rojak-tamil", "2mb"), "kuih-tts-2m-yogeshan-0.1.onnx",
                                  1998395, 0.0, True, 0.054, 18.6),
                    "9m": SizeCfg(_repo("yogeshan", "rojak-tamil", "9mb"), "yogeshan_v1_int8.onnx",
                                  9271074, 0.0, True, 0.054, 18.6),
                }},
    "yeelian": {"name": "Yeelian", "gender": "female", "tamil": False, "hokkien": True,
                "sizes": {
                    "fast": SizeCfg("Suarify/kuih-tts-yeelian-hokkien-1mb-fast-0.2", "kuih-tts-yeelian-hokkien-1mb-fast-0.2.onnx",
                                    991590, 0.0, False, None, None),
                    "1m": SizeCfg(_repo("yeelian", "hokkien", "1mb", "0.2"), "kuih-tts-yeelian-hokkien-1mb-v0.2.onnx",
                                  984950, 0.0, False, 0.045, 22.5),
                    "9m": SizeCfg(_repo("yeelian", "hokkien", "9mb"), "yeelian_v1_int8.onnx",
                                  9270946, 0.0, False, 0.044, 22.9),
                }},
    "yiklung": {"name": "Yiklung", "gender": "male", "tamil": False, "hokkien": True,
                "sizes": {
                    "fast": SizeCfg("Suarify/kuih-tts-yiklung-hokkien-1mb-fast-0.2", "kuih-tts-yiklung-hokkien-1mb-fast-0.2.onnx",
                                    991590, 0.0, False, None, None),
                    "1m": SizeCfg(_repo("yiklung", "hokkien", "1mb", "0.2"), "kuih-tts-yiklung-hokkien-1mb-v0.2.onnx",
                                  985216, 0.0, False, 0.056, 17.8),
                    "9m": SizeCfg(_repo("yiklung", "hokkien", "9mb"), "yiklung_v1_int8.onnx",
                                  9271074, 0.0, False, 0.076, 13.2),
                }},
    "yeelinghk": {"name": "Yeeling HK", "gender": "female", "tamil": False, "hokkien": False, "cantonese": True,
                  "sizes": {
                      "fast": SizeCfg("Suarify/kuih-tts-yeeling-cantonese-1mb-fast-0.2", "kuih-tts-yeeling-cantonese-1mb-fast-0.2.onnx",
                                      991590, 0.0, False, None, None),
                      "1m": SizeCfg(_repo("yeeling", "cantonese", "1mb", "0.2"), "kuih-tts-yeeling-cantonese-1mb-v0.2.onnx",
                                    984950, 0.0, False, 0.033, 30.1),
                      "9m": SizeCfg(_repo("yeeling", "cantonese", "9mb"), "yeeling-hk_v1_int8.onnx",
                                    9270946, 0.0, False, 0.046, 21.8),
                  }},
    "yiklunghk": {"name": "Yiklung HK", "gender": "male", "tamil": False, "hokkien": False, "cantonese": True,
                  "sizes": {
                      "fast": SizeCfg("Suarify/kuih-tts-yiklung-cantonese-1mb-fast-0.2", "kuih-tts-yiklung-cantonese-1mb-fast-0.2.onnx",
                                      991590, 0.0, False, None, None),
                      "1m": SizeCfg(_repo("yiklung", "cantonese", "1mb", "0.2"), "kuih-tts-yiklung-cantonese-1mb-v0.2.onnx",
                                    985216, 0.0, False, None, None),
                      "9m": SizeCfg(_repo("yiklung", "cantonese", "9mb"), "yiklung-hk_v1_int8.onnx",
                                    9271074, 0.0, False, 0.053, 18.7),
                  }},
    "yvonne": {"name": "Yvonne", "gender": "female", "tamil": False, "hokkien": False, "cantonese": False,
                  "sizes": {
                      "fast": SizeCfg("Suarify/kuih-tts-yvonne-singlish-1mb-fast-0.2", "kuih-tts-yvonne-singlish-1mb-fast-0.2.onnx",
                                      991590, 0.0, False, None, None),
                      "1m": SizeCfg(_repo("yvonne", "singlish", "1mb", "0.2"), "kuih-tts-yvonne-singlish-1mb-v0.2.onnx",
                                    984950, 0.0, False, None, None),
                      "9m": SizeCfg(_repo("yvonne", "singlish", "9mb", "0.2"), "yvonne_v2_int8.onnx",
                                    9270946, 0.0, False, None, None),
                  }},
    "yvonneta": {"name": "Yvonetta", "gender": "female", "tamil": True, "hokkien": False, "cantonese": False,
                  "sizes": {
                      "fast": SizeCfg("Suarify/kuih-tts-yvonneta-singlish-1mb-fast-0.2", "kuih-tts-yvonneta-singlish-1mb-fast-0.2.onnx",
                                      991590, 0.0, False, None, None),
                      "1m": SizeCfg(_repo("yvonneta", "singlish", "1mb", "0.2"), "kuih-tts-yvonneta-singlish-1mb-v0.2.onnx",
                                    984950, 0.0, False, None, None),
                      "9m": SizeCfg(_repo("yvonneta", "singlish", "9mb", "0.2"), "yvonneta_int8.onnx",
                                    9270946, 0.0, False, None, None),
                  }},
    "yvonne-hokkien": {"name": "Yvonne", "gender": "female", "tamil": False, "hokkien": True, "cantonese": False,
                  "sizes": {
                      "fast": SizeCfg("Suarify/kuih-tts-yvonne-hokkien-1mb-fast-0.1", "kuih-tts-yvonne-hokkien-1mb-fast-0.1.onnx",
                                      991590, 0.0, False, None, None),
                      "1m": SizeCfg(_repo("yvonne", "hokkien", "1mb"), "kuih-tts-yvonne-hokkien-1mb-v0.1.onnx",
                                    984950, 0.0, False, None, None),
                      "9m": SizeCfg(_repo("yvonne", "hokkien", "9mb"), "yvonne-hokkien_v1_int8.onnx",
                                    9271042, 0.0, False, None, None),
                  }},
    "yvonne-cantonese": {"name": "Yvonne", "gender": "female", "tamil": False, "hokkien": False, "cantonese": True,
                  "sizes": {
                      "fast": SizeCfg("Suarify/kuih-tts-yvonne-cantonese-1mb-fast-0.1", "kuih-tts-yvonne-cantonese-1mb-fast-0.1.onnx",
                                      991590, 0.0, False, None, None),
                      "1m": SizeCfg(_repo("yvonne", "cantonese", "1mb"), "kuih-tts-yvonne-cantonese-1mb-v0.1.onnx",
                                    984950, 0.0, False, None, None),
                      "9m": SizeCfg(_repo("yvonne", "cantonese", "9mb"), "yvonne-cantonese_v1_int8.onnx",
                                    9271042, 0.0, False, None, None),
                  }},
}

FAST_NAMES = {
    "yazir": "kuih-tts-yazir-rojak-1mb-fast-0.1",
    "yeelian": "kuih-tts-yeelian-hokkien-1mb-fast-0.1",
    "yeelinghk": "kuih-tts-yeeling-cantonese-1mb-fast-0.1",
    "yeeling": "kuih-tts-yeeling-rojak-1mb-fast-0.1",
    "yiklun": "kuih-tts-yiklun-rojak-1mb-fast-0.1",
    "yiklunghk": "kuih-tts-yiklung-cantonese-1mb-fast-0.1",
    "yiklung": "kuih-tts-yiklung-hokkien-1mb-fast-0.1",
    "yogesh": "kuih-tts-yogesh-rojak-1mb-fast-0.1",
    "yogeshan": "kuih-tts-yogeshan-rojak-tamil-1mb-fast-0.1",
}

for _key, _info in VOICES.items():
    _name = FAST_NAMES.get(_key)
    if _name:
        _src = _info["sizes"].get("1m") or _info["sizes"]["9m"]
        _fast = SizeCfg("Suarify/" + _name, _name + ".onnx", 987449,
                        _src.pitch, _src.eq, None, None)
        _info["sizes"] = {"fast": _fast, **_info["sizes"]}

VOICE_ALIASES = {"lenglui": "yeeling", "lengchai": "yiklun"}
DEFAULT_VOICE = "yeeling"
DEFAULT_SIZE = "1m"


def resolve_voice(voice=DEFAULT_VOICE, size=None):
    """Return (key, info, size_key, cfg). Legacy keys lenglui/lengchai map to 2m."""
    raw = str(voice).lower()
    aliased = VOICE_ALIASES.get(raw)
    key = aliased or raw
    size_key = "2m" if (aliased and size is None) else str(size or DEFAULT_SIZE).lower()
    info = VOICES.get(key)
    if info is None:
        raise ValueError(f'Unknown voice "{voice}". Choose one of: {", ".join(VOICES)}')
    cfg = info["sizes"].get(size_key)
    if cfg is None and len(info["sizes"]) == 1:
        size_key = next(iter(info["sizes"]))
        cfg = info["sizes"][size_key]
    if cfg is None and size is None:
        # Default size unavailable for this voice (e.g. yiklunghk has no 1m):
        # fall back to 9m, matching the pre-Fast default, else the first size.
        size_key = "9m" if "9m" in info["sizes"] else next(iter(info["sizes"]))
        cfg = info["sizes"][size_key]
    if cfg is None:
        raise ValueError(f'Unknown size "{size}" for {info["name"]}. Available: {", ".join(info["sizes"])}')
    return key, info, size_key, cfg


def list_voices():
    out = []
    for key, info in VOICES.items():
        out.append({
            "key": key, "name": info["name"], "gender": info["gender"],
            "tamil": info["tamil"], "hokkien": info["hokkien"], "cantonese": info.get("cantonese", False),
            "sizes": {s: {"repo": c.repo, "file": c.file, "bytes": c.bytes, "pitch": c.pitch,
                          "eq": c.eq, "rtf": c.rtf, "speed_x": c.speed_x, "card": c.card}
                      for s, c in info["sizes"].items()},
        })
    return out


def resolve_model(voice=DEFAULT_VOICE, size=None, model=None, file=None):
    key, info, size_key, cfg = resolve_voice(voice, size)
    _v02_1m = ("yamini", "yana", "yashini", "yvonne", "yvonneta", "yeeling", "yiklun", "yogesh", "yazir", "yogeshan", "yeelian", "yiklung", "yeelinghk", "yiklunghk")
    standard = ("kuih-tts-9m-yeeling-0.3" if key == "yeeling" and size_key == "9m"
                else f"kuih-tts-1m-{key}-0.2" if size_key == "1m" and key in _v02_1m
                else f"kuih-tts-{size_key}-{key}-{'1.0' if size_key == '9m' else '0.1'}")
    return {"voice": key, "size": size_key, "repo": model or cfg.repo,
            "file": file or cfg.file, "card": cfg.card, "standard": standard}
