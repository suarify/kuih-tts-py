# -*- coding: utf-8 -*-
"""rojak_g2p -- trilingual (EN / MS / ZH) text frontend for Kokoro-82M-v1.1-zh vocab (Kecil-Rojak).

    from rojak_g2p import g2p
    r = g2p("我等下confirm了proposal就send给你。")
    r["ids"]        # [0, ..., 0]  Kokoro-v1.1 token ids (pad at both ends)
    r["lang_ids"]   # same length: 0 pad/punct/space, 1 EN, 2 MS, 3 ZH
    r["phonemes"]   # human-readable phoneme string
    r["spans"]      # [{lang, text, phonemes, ids, particle?, ...}]
    r["trace"]      # every decision (normalisation, classification, ZH syllables+tones, overrides)
    r["errors"]     # anything that could not be phonemised.  NEVER silently dropped, NO silent English fallback.
    r["warnings"]   # non-fatal notes (ignored symbols, OOV Latin word routed to the Malay rule G2P, ...)

Design rules (PLAN.md stage 0b):
  * target vocab = Kokoro-82M-v1.1-zh config.json (vocab_v11.json); EN IPA ids == v1.0 ids; Mandarin = zhuyin + tone digits 1-5.
  * ZH  : misaki ZHG2P(version="1.1") frontend (this is the string that gives zhuyin+tone-digit output; the default
          ZHG2P() = legacy IPA+tone-arrow output, NOT v1.1).
  * EN  : misaki.en.G2P(british=False, fallback=None) -> no espeak, unknown words are reported.
  * MS  : Kecil Malay G2P (vendor/ms_g2p.py), best variant: stress=False, r='r', diph='glide'; final -k -> glottal stop.
  * Singlish particles / local words: fixed phoneme strings, span marked particle=True.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import sys
import types
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, "vendor")
DATA = os.path.join(HERE, "data")

LANG_PAD, LANG_EN, LANG_MS, LANG_ZH = 0, 1, 2, 3
LANG_NAME = {LANG_EN: "EN", LANG_MS: "MS", LANG_ZH: "ZH"}
UNK = "\u2753"  # misaki's unknown marker

# --------------------------------------------------------------------------------------
# environment shims / loading
# --------------------------------------------------------------------------------------
PYPINYIN_DICT_SHIM = False


def _ensure_pypinyin_dict():
    """misaki.zh_frontend imports pypinyin_dict (large phrase dictionary).  It is not installed in this
    sandbox and no network is allowed, so install a NO-OP stand-in.  Polyphone accuracy for rare phrases is
    slightly lower than the real Kokoro v1.1 front end; `pip install pypinyin-dict` on Kaggle removes the shim."""
    global PYPINYIN_DICT_SHIM
    try:
        from pypinyin_dict.phrase_pinyin_data import large_pinyin  # noqa: F401
        return
    except Exception:
        pass
    for n in ("pypinyin_dict", "pypinyin_dict.phrase_pinyin_data", "pypinyin_dict.phrase_pinyin_data.large_pinyin"):
        sys.modules[n] = types.ModuleType(n)
    sys.modules["pypinyin_dict.phrase_pinyin_data"].large_pinyin = sys.modules["pypinyin_dict.phrase_pinyin_data.large_pinyin"]
    sys.modules["pypinyin_dict.phrase_pinyin_data.large_pinyin"].load = lambda: None
    PYPINYIN_DICT_SHIM = True


def _load_vendor(name):
    path = os.path.join(VENDOR, name + ".py")
    spec = importlib.util.spec_from_file_location("rojak_vendor_" + name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_json(path):
    with io.open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_words(path):
    with io.open(path, encoding="utf-8") as f:
        return set(w.strip() for w in f if w.strip())


VOCAB = _read_json(os.path.join(HERE, "vocab_v11.json"))["vocab"]
ID2SYM = {v: k for k, v in VOCAB.items()}
SPACE_ID = VOCAB[" "]

_ms_mod = _load_vendor("ms_g2p")
_msn_mod = _load_vendor("ms_norm")
_enn_mod = _load_vendor("en_norm")
LETTERS = _ms_mod.LETTERS

BM_LEXICON = _read_words(os.path.join(DATA, "bm_lexicon.txt"))
BM_AMBIGUOUS = _read_words(os.path.join(DATA, "bm_ambiguous.txt"))
try:  # Tamil (Yogeshan): Tamil script -> romanized, romanized Tamil words read with MS rules
    from tamil_layer import romanize as _ta_romanize, TAMIL_WORDS
except ImportError:
    import importlib.util as _ilu
    _sp = _ilu.spec_from_file_location("tamil_layer", os.path.join(os.path.dirname(os.path.abspath(__file__)), "tamil_layer.py"))
    _tl = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_tl); _ta_romanize, TAMIL_WORDS = _tl.romanize, _tl.TAMIL_WORDS
BM_LEXICON = set(BM_LEXICON) | set(TAMIL_WORDS)
ACCENT_MAP_B = _read_json(os.path.join(DATA, "accent_map_B.json"))["map"]

# --------------------------------------------------------------------------------------
# lexicons
# --------------------------------------------------------------------------------------
# Singlish discourse particles: fixed short phoneme strings, {lang:"EN", particle:True}
PARTICLES = {
    "lah": "lˈa", "leh": "lˈɛ", "lor": "lˈɔ", "meh": "mˈe", "ah": "ˈa", "hor": "hˈɔ", "wor": "wˈɔ",
    "mah": "mˈa", "wah": "wˈa", "aiyo": "ˈIjˈɔ", "aiyah": "ˈIjˈa", "alamak": "ˌalamˈaʔ", "dah": "dˈa",
}
PARTICLE_RE = [  # elongated spellings -> canonical
    (re.compile(r"^la+h*$", re.I), "lah"), (re.compile(r"^le+h+$", re.I), "leh"), (re.compile(r"^lo+r+h*$", re.I), "lor"),
    (re.compile(r"^me+h+$", re.I), "meh"), (re.compile(r"^a+h+$", re.I), "ah"), (re.compile(r"^ho+r+$", re.I), "hor"),
    (re.compile(r"^wo+r+$", re.I), "wor"), (re.compile(r"^ma+h+$", re.I), "mah"), (re.compile(r"^wa+h+$", re.I), "wah"),
    (re.compile(r"^aiy(?:o(?:yo)*|a)h?$", re.I), None), (re.compile(r"^alamak$", re.I), "alamak"), (re.compile(r"^dah$", re.I), "dah"),
]
ONE_PARTICLE = "wˈan"            # sentence-final "one" (B accent map); only when not preceded by a determiner
ONE_BLOCK_PREV = set("this that the a an which no any every each another only just last next first second one "
                     "which whose my your his her our their its who what".split())
CAN_OR_NOT = ("can", "or", "not")
CAN_OR_NOT_PH = "kˈæn ɔ nˈɑt"
# Local (non-particle) Singlish/Manglish words.  Hand-written, native-speaker review pending.
LOCAL_EN = {
    "sian": "sjˈɛn", "shiok": "ʃjˈɔʔ", "kiasu": "kjˈasu", "kiasi": "kjˈasi", "paiseh": "pˈIsˈe", "walao": "wˈalˈW",
    "sibeh": "sˈibˈe", "chope": "ʧˈop", "steady": "stˈɛdi", "sia": "sˈja",
    "ringgit": "ɹˈɪŋɡɪt", "sen": "sˈɛn",
    "wifi": "wˈIfˌI", "sanitiser": "sˈænɪtˌIzəɹ", "sanitizer": "sˈænɪtˌIzəɹ", "whatsapp": "wˈɑtsˌæp", "aircond": "ˈɛɹkˌɑnd", "ms": "mˈɪz", "mr": "mˈɪstəɹ", "grab": "ɡɹˈæb",
    "tv": "tˌivˈi", "shopee": "ʃˈɑpi", "foodpanda": "fˈudpˌændə", "carpark": "kˈɑɹpˌɑɹk", "maybank": "mˈAbˌæŋk", "lazada": "lɑzˈɑdɑ",
}
MS_WORD_OVERRIDES = {  # Malay-lexicon words that keep a real /k/ (English loans) instead of the final glottal stop
    "mee": "mi", "bank": "baŋk", "klik": "klik", "stok": "stok", "trak": "trak", "plak": "plak", "poster": "postər",
}
ACCENT_PARTICLE_KEYS = {"ah", "lah", "leh", "lor", "meh", "dah", "one"}

ZH_UNIT_CHARS = set("点分秒个人次年月日号块元岁天周楼倍位只条张本件岁万千百亿度号％%")
ZH_LIANG_NEXT = set("个位张次天只条块点件本")

# --------------------------------------------------------------------------------------
# punctuation / symbol tables
# --------------------------------------------------------------------------------------
PUNCT_MAP = {
    "。": ".", "．": ".", "、": ",", "，": ",", "；": ";", "：": ":", "？": "?", "！": "!",
    "「": "“", "」": "”", "『": "“", "』": "”", "《": "“", "》": "”", "【": "“", "】": "”", "（": "(", "）": ")",
    "“": "“", "”": "”", "‘": "'", "’": "'", "—": "—", "–": "—", "…": "…", "⋯": "…", "·": ",", "､": ",", "｡": ".",
    ".": ".", ",": ",", ";": ";", ":": ":", "?": "?", "!": "!", '"': '"', "(": "(", ")": ")", "[": "(", "]": ")",
}
VOCAB_PUNCT = set(";:,.!?—…\"“”()")
SYMBOL_WORDS = {  # char -> (EN, MS, ZH)
    "&": ("and", "dan", "和"), "+": ("plus", "campur", "加"), "@": ("at", "di", "在"), "=": ("equals", "sama dengan", "等于"),
    "%": ("percent", "peratus", "百分之"),
}
IGNORED_SYMBOLS = set("#*~_|\\<>{}^`")

TOKEN_RE = re.compile(
    r"""
    (?P<money>(?:RM|rm|Rm|US\$|USD|SGD|S\$|\$)\s?\d[\d,]*(?:\.\d+)?)
   |(?P<time>(?<![\d:.])\d{1,2}:\d{2}(?::\d{2})?\s?(?:[AaPp]\.[Mm]\.|[AaPp][Mm])?(?![A-Za-z\d])|(?<![\d:.])\d{1,2}\s?(?:[AaPp]\.[Mm]\.|[AaPp][Mm])(?![A-Za-z]))
   |(?P<date>(?<!\d)\d{1,2}/\d{1,2}/\d{2,4}(?!\d)|(?<!\d)\d{4}-\d{2}-\d{2}(?!\d))
   |(?P<phone>(?<![\d.])\+?\d{2,4}[- ]\d{3,4}[- ]\d{3,5}(?![\d])|(?<![\d.])\+?\d{2,4}-\d{6,9}(?![\d]))
   |(?P<pct>\d[\d,]*(?:\.\d+)?\s?%)
   |(?P<ord>\d+(?:st|nd|rd|th)(?![A-Za-z]))
   |(?P<range>\d+(?:\.\d+)?\s?[-–]\s?\d+(?:\.\d+)?(?![\d]))
   |(?P<num>\d[\d,]*(?:\.\d+)?(?:km/h|km|kg|cm|mm|ml|mg)?)
   |(?P<han>[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+)
   |(?P<word>[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff]+(?:['’][A-Za-z]+)*)
   |(?P<space>\s+)
   |(?P<other>.)
    """,
    re.X,
)

# --------------------------------------------------------------------------------------
# Mandarin number reading
# --------------------------------------------------------------------------------------
ZH_DIG = "零一二三四五六七八九"


def _zh_under_10000(n, first, liang_units=True):
    d = [n // 1000, n // 100 % 10, n // 10 % 10, n % 10]
    units = ["千", "百", "十", ""]
    out, started, zero = [], False, False
    for x, u in zip(d, units):
        if x == 0:
            if started:
                zero = True
            continue
        if zero:
            out.append("零")
            zero = False
        if x == 1 and u == "十" and not started and first:
            out.append("十")
        elif x == 2 and u in ("千", "百") and liang_units:
            out.append("两" + u)
        else:
            out.append(ZH_DIG[x] + u)
        started = True
    return "".join(out)


def zh_int(n, liang=False):
    n = int(n)
    if n == 0:
        return "零"
    if n >= 10 ** 12:
        return zh_digits(str(n))
    yi, wan, ge = n // 10 ** 8, n // 10 ** 4 % 10 ** 4, n % 10 ** 4
    out = ""
    if yi:
        out += ("两" if yi == 2 else _zh_under_10000(yi % 10000, True) if yi < 10000 else zh_int(yi)) + "亿"
    if wan:
        if out and wan < 1000:
            out += "零"
        out += ("两" if wan == 2 else _zh_under_10000(wan, not out)) + "万"
    if ge:
        if out and (ge < 1000 or not wan):
            out += "零" if (ge < 1000 or (yi and not wan)) else ""
        out += _zh_under_10000(ge, not out)
    if n == 2 and liang:
        return "两"
    return out


def zh_digits(s):
    return "".join(ZH_DIG[int(c)] for c in s if c.isdigit())


def zh_number(s, nxt=""):
    """Plain number (may contain , and .) -> Mandarin."""
    s = s.replace(",", "")
    if "." in s:
        a, b = s.split(".", 1)
        return zh_int(a or "0") + "点" + zh_digits(b)
    if (len(s) > 1 and s[0] == "0") or len(s) >= 8:
        return zh_digits(s)
    return zh_int(s, liang=(nxt[:1] in ZH_LIANG_NEXT))


def zh_money(m_text, nxt=""):
    t = m_text.strip()
    cur = re.match(r"(RM|rm|Rm|US\$|USD|SGD|S\$|\$)", t).group(1).upper()
    amt = re.sub(r"[^\d.]", "", t[len(re.match(r"(RM|rm|Rm|US\$|USD|SGD|S\$|\$)", t).group(1)):])
    unit, sub = {"RM": ("令吉", "仙"), "US$": ("美元", "美分"), "USD": ("美元", "美分"), "SGD": ("新币", "仙"),
                 "S$": ("新币", "仙"), "$": ("元", "分")}[cur]
    if "." in amt:
        w, f = amt.split(".", 1)
        w, sen = int(w or "0"), int((f + "00")[:2])
    else:
        w, sen = int(amt or "0"), 0
    out = ""
    if w:
        out += zh_int(w, liang=True) + unit
    if sen:
        if w and sen < 10:
            out += "零"
        out += zh_int(sen) + sub
    if not out:
        out = "零" + unit
    return out


def zh_time(m_text):
    t = m_text.strip()
    m = re.match(r"(\d{1,2})(?::(\d{2}))?(?::\d{2})?\s?([AaPp])?\.?[Mm]?\.?", t)
    h, mi = int(m.group(1)), int(m.group(2) or 0)
    ap = (m.group(3) or "").lower()
    pre = ""
    if ap == "a":
        pre = "凌晨" if (h == 12 or h < 6) else "早上"
    elif ap == "p":
        pre = "中午" if h == 12 else ("下午" if h < 6 else "晚上")
    out = pre + zh_int(h, liang=True) + "点"
    if mi == 30:
        out += "半"
    elif mi:
        out += ("零" if mi < 10 else "") + zh_int(mi) + "分"
    return out


def zh_date(t):
    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", t)
    if m:
        d, mo, y = m.groups()
    else:
        y, mo, d = t.split("-")
    y = y if len(y) == 4 else "20" + y
    return zh_digits(y) + "年" + zh_int(int(mo)) + "月" + zh_int(int(d)) + "日"


# --------------------------------------------------------------------------------------
# the engine
# --------------------------------------------------------------------------------------
class RojakG2P:
    """accent_layer: 'particles' (default; B-map entries for ah/lah/leh/lor/meh/dah/one only),
                     'all' (whole B accent map from render_spec.json), 'none'.
       strict_oov : if True an unknown Latin word is an *error* instead of a warning + Malay-rule G2P."""

    def __init__(self, accent_layer="particles", strict_oov=False, zh_ge4=False, ms_final_k="glottal"):
        self.accent_layer = accent_layer
        self.strict_oov = strict_oov
        self.zh_ge4 = zh_ge4
        self.ms_final_k = ms_final_k
        self._en = None
        self._zh = None
        self._ms = None
        self.zh_version = "1.1"

    # ---- lazy engines -----------------------------------------------------------------
    @property
    def en(self):
        if self._en is None:
            from misaki import en as misaki_en
            self._en = misaki_en.G2P(british=False, fallback=None)  # fallback=None: NO espeak, NO spelling garbage
            g = self._en.lexicon
            self._en_known_cache = {}
            self._en_golds, self._en_silvers = g.golds, g.silvers
        return self._en

    def en_known(self, w):
        """Is `w` (lowercase, no apostrophe-stripping) an English dictionary word incl. regular inflections?"""
        self.en
        c = self._en_known_cache
        if w in c:
            return c[w]
        G, S = self._en_golds, self._en_silvers
        def hit(x):
            return x in G or x in S
        cands = [w]
        def dbl(x):
            return [x[:-1]] if len(x) >= 3 and x[-1] == x[-2] else []
        if w.endswith("s") and len(w) > 3:
            cands += [w[:-2], w[:-1]] if w.endswith("es") else [w[:-1]]
        if w.endswith("ed") and len(w) > 4:
            st = w[:-2]
            cands += [st, st + "e"] + dbl(st)
        if w.endswith("ing") and len(w) > 5:
            st = w[:-3]
            cands += [st, st + "e"] + dbl(st)
        if w.endswith("ly") and len(w) > 4:
            cands += [w[:-2]]
        if w.endswith("er") and len(w) > 4:
            st = w[:-2]
            cands += [st, st + "e"] + dbl(st)
        if w.endswith("'s") or w.endswith("’s"):
            cands += [w[:-2]]
        r = any(hit(x) for x in cands if x)
        c[w] = r
        return r

    def _us_variant(self, w):
        for a, b in (("isation", "ization"), ("ise", "ize"), ("iser", "izer"), ("ised", "ized"), ("ising", "izing"),
                     ("ises", "izes"), ("our", "or"), ("ours", "ors"), ("tre", "ter"), ("ogue", "og"), ("lled", "led"), ("lling", "ling")):
            if w.endswith(a) and len(w) > len(a) + 1:
                v = w[: -len(a)] + b
                if self.en_known(v):
                    return v
        return None

    @property
    def zh(self):
        if self._zh is None:
            _ensure_pypinyin_dict()
            from misaki.zh import ZHG2P
            self._zh = ZHG2P(version=self.zh_version, en_callable=lambda x: "")
        return self._zh

    @property
    def ms(self):
        if self._ms is None:
            self._ms = _ms_mod.G2P(stress=False, r="r", diph="glide", final_a="a")
        return self._ms

    # ---- helpers ----------------------------------------------------------------------
    def _particle_of(self, w):
        lw = w.lower()
        if lw in PARTICLES:
            return lw
        if lw == "la":
            return "lah"
        for rx, canon in PARTICLE_RE:
            if rx.match(lw):
                if canon is None:
                    return "aiyo" if lw.startswith("aiyo") else "aiyah"
                return canon
        return None

    def _ms_affix_hit(self, w):
        for suf in ("", "kan", "an", "i", "nya", "lah", "kah"):
            if suf and not w.endswith(suf):
                continue
            base = w[: len(w) - len(suf)]
            for pre in ("", "me", "mem", "men", "meng", "meny", "ber", "di", "ter", "pe", "pem", "pen", "peng", "se", "ke", "per"):
                if pre and not base.startswith(pre):
                    continue
                root = base[len(pre):]
                if len(root) >= 4 and root in BM_LEXICON and (pre or suf):
                    return root
                if pre.startswith("me") or pre.startswith("pe"):
                    for add in ("k", "p", "t", "s"):
                        r2 = add + root
                        if len(r2) >= 4 and r2 in BM_LEXICON and (pre or suf):
                            return r2
        return None

    def _classify_word(self, tok):
        """first pass -> (label, why).  labels: PART, LOCAL, MS, EN, AMB, UNK"""
        lw = tok.lower().replace("’", "'")
        base = lw.strip("'")
        if _strip(base) in PARTICLES or self._particle_of(base):
            return "PART", "particle"
        if base in LOCAL_EN or (base.endswith("s") and base[:-1] in LOCAL_EN):
            return "LOCAL", "singlish-lex"
        if base in BM_AMBIGUOUS:
            return "AMB", "ambiguous-ms/en"
        if base in BM_LEXICON:
            return "MS", "bm-lexicon"
        if self.en_known(base):
            return "EN", "en-dict"
        if self._us_variant(base):
            return "EN", "en-dict(us-spelling %s)" % self._us_variant(base)
        r = self._ms_affix_hit(base)
        if r:
            return "MS", "bm-affix(%s)" % r
        return "UNK", "unknown"

    # ---- main -------------------------------------------------------------------------
    def __call__(self, text):
        return self.g2p(text)

    def g2p(self, text):
        trace, errors, warnings = [], [], []
        res = {"text": text, "trace": trace, "errors": errors, "warnings": warnings}
        raw = text or ""
        # 1. unicode: full-width -> ASCII where compatible, keep han; record punctuation conversions
        norm = _ta_romanize(unicodedata.normalize("NFKC", raw))
        if norm != raw:
            trace.append({"step": "nfkc", "from": raw, "to": norm})
        items = self._tokenize(norm, warnings, trace)
        self._resolve_langs(items, trace, warnings)
        spans_segments = self._expand_and_segment(items, trace, errors, warnings)
        out = self._render(spans_segments, trace, errors, warnings)
        res.update(out)
        return res

    def spoken_text(self, text):
        """Exactly the words the model will speak (numbers/RM/symbols expanded per span language),
        with original punctuation and spacing. Feed THIS to the teacher TTS so audio == ids."""
        trace, errors, warnings = [], [], []
        items = self._tokenize(_ta_romanize(unicodedata.normalize("NFKC", text or "")), warnings, trace)
        self._resolve_langs(items, trace, warnings)
        self._expand_and_segment(items, trace, errors, warnings)
        out, prev = [], None
        for f in self._last_flat:
            t = f["t"]
            if t == "sp":
                out.append(" ")
            elif t == "punct":
                out.append(f["text"])
            else:
                if prev == "word" and t == "word" and out and out[-1] != " ":
                    out.append(" ")  # words produced by number expansion need spaces
                out.append(f["text"])
            prev = t
        s = re.sub(r" {2,}", " ", "".join(out)).strip()
        # NFKC turned Chinese punctuation into ASCII; restore full-width after Han for the teacher TTS
        s = re.sub(r"(?<=[\u4e00-\u9fff]) ?([,.?!;:])", lambda m: "，。？！；：".__getitem__(",.?!;:".index(m.group(1))), s)
        return s, errors

    # ---- stage 1: tokenise ------------------------------------------------------------
    def _tokenize(self, s, warnings, trace):
        items = []
        for m in TOKEN_RE.finditer(s):
            k = m.lastgroup
            t = m.group(0)
            if k == "space":
                items.append({"kind": "space", "text": " "})
            elif k == "han":
                items.append({"kind": "han", "text": t, "lang": LANG_ZH})
            elif k == "word":
                items.append({"kind": "word", "text": t})
            elif k in ("money", "time", "date", "phone", "pct", "ord", "range", "num"):
                items.append({"kind": "num", "sub": k, "text": t})
            else:
                ch = t
                if ch in PUNCT_MAP:
                    p = PUNCT_MAP[ch]
                    if ch not in VOCAB_PUNCT and ch != p:
                        trace.append({"step": "punct_map", "from": ch, "to": p})
                    if p == "'":
                        warnings.append({"type": "apostrophe_ignored", "text": ch})
                        continue
                    items.append({"kind": "punct", "text": p})
                elif ch in "-/":
                    items.append({"kind": "space", "text": " "})
                elif ch in SYMBOL_WORDS:
                    items.append({"kind": "symbol", "text": ch})
                elif ch in IGNORED_SYMBOLS or not ch.isprintable() or unicodedata.category(ch)[0] in "SC":
                    warnings.append({"type": "ignored_symbol", "text": ch, "codepoint": "U+%04X" % ord(ch)})
                elif unicodedata.category(ch)[0] == "P":
                    warnings.append({"type": "ignored_punct", "text": ch, "codepoint": "U+%04X" % ord(ch)})
                else:
                    warnings.append({"type": "ignored_char", "text": ch, "codepoint": "U+%04X" % ord(ch)})
        # collapse runs of identical punctuation ("..." -> "…", "!!" -> "!")
        out = []
        for it in items:
            if it["kind"] == "punct" and out and out[-1]["kind"] == "punct":
                a, b = out[-1]["text"], it["text"]
                if a == b and a in ".!?,":
                    out[-1]["run"] = out[-1].get("run", 1) + 1
                    continue
                if a == "…" and b == ".":
                    continue
            out.append(it)
        for it in out:
            if it["kind"] == "punct" and it.get("run", 1) >= 3 and it["text"] == ".":
                it["text"] = "…"
        return out

    # ---- stage 2: word languages, then number/symbol contexts ----------------------------
    def _resolve_langs(self, items, trace, warnings):
        n = len(items)
        words = [i for i, it in enumerate(items) if it["kind"] == "word"]
        # first pass labels
        for i in words:
            it = items[i]
            tok = it["text"]
            lw = tok.lower()
            # RM / ALLCAPS / single letter
            if lw == "rm":
                it["label"], it["why"] = "RM", "ringgit-abbrev"
            elif len(tok) >= 2 and tok.isupper() and tok.isalpha() and not self._particle_of(tok) \
                    and lw not in BM_LEXICON and not self.en_known(lw) and lw not in LOCAL_EN:
                it["label"], it["why"] = "ACR", "acronym-letters"
            elif len(tok) == 1 and lw not in ("a", "i") and tok.isalpha():
                it["label"], it["why"] = "ACR", "single-letter"
            else:
                it["label"], it["why"] = self._classify_word(tok)
        # sentence-final "one" and "can or not" phrase
        for idx, i in enumerate(words):
            it = items[i]
            if it["text"].lower() == "one" and it["label"] != "PART":
                nxt = items[i + 1] if i + 1 < n else None
                j = i + 1
                while j < n and items[j]["kind"] == "space":
                    j += 1
                final = j >= n or items[j]["kind"] == "punct"
                prev = items[words[idx - 1]]["text"].lower() if idx > 0 else ""
                if final and prev and prev not in ONE_BLOCK_PREV and not prev.isdigit() and words[idx - 1] == self._prev_nonspace(items, i):
                    it["label"], it["why"], it["particle_key"] = "PART", "sentence-final-one", "one"
        for idx in range(len(words) - 2):
            a, b, c = (items[words[idx + k]] for k in range(3))
            if (a["text"].lower(), b["text"].lower(), c["text"].lower()) == CAN_OR_NOT \
                    and words[idx + 1] == self._next_nonspace(items, words[idx]) and words[idx + 2] == self._next_nonspace(items, words[idx + 1]):
                a["label"], a["why"], a["phrase"] = "PHRASE", "can-or-not", 3
                b["label"], b["skip"] = "SKIP", True
                c["label"], c["skip"] = "SKIP", True
        # smoothing for AMB / UNK
        for it_i in words:
            it = items[it_i]
            if it["label"] not in ("AMB", "UNK"):
                continue
            nb = []
            for step in (-1, 1):
                j = it_i + step
                while 0 <= j < n and items[j]["kind"] in ("space", "num", "symbol"):
                    j += step
                if 0 <= j < n and items[j]["kind"] == "word":
                    nb.append(items[j].get("label"))
                else:
                    nb.append(None)
            if "MS" in nb:
                it["label"], it["why"] = "MS", it["why"] + "->ms(context %s)" % nb
            elif it["label"] == "AMB":
                it["label"], it["why"] = "EN", it["why"] + "->en(context %s)" % nb
            else:
                it["label"], it["why"] = "OOV", "unknown-word(context %s)" % nb
        for i in words:
            it = items[i]
            if it.get("skip"):
                continue
            trace.append({"step": "classify", "word": it["text"], "label": it["label"], "why": it["why"]})
        # number / symbol language by context
        for i, it in enumerate(items):
            if it["kind"] not in ("num", "symbol"):
                continue
            it["lang"], why = self._ctx_lang(items, i)
            trace.append({"step": "number_lang", "text": it["text"], "lang": LANG_NAME[it["lang"]], "why": why})

    @staticmethod
    def _prev_nonspace(items, i):
        j = i - 1
        while j >= 0 and items[j]["kind"] == "space":
            j -= 1
        return j

    @staticmethod
    def _next_nonspace(items, i):
        j = i + 1
        while j < len(items) and items[j]["kind"] == "space":
            j += 1
        return j

    def _item_lang(self, it):
        if it["kind"] == "han":
            return LANG_ZH
        if it["kind"] == "word":
            lab = it.get("label")
            if lab in ("MS",):
                return LANG_MS
            return LANG_EN if lab != "OOV" else LANG_MS
        return None

    def _ctx_lang(self, items, i):
        n = len(items)
        prv = items[i - 1] if i > 0 else None
        nxt = items[i + 1] if i + 1 < n else None
        if nxt is not None and nxt["kind"] == "han" and nxt["text"][0] in ZH_UNIT_CHARS:
            return LANG_ZH, "followed-by-zh-unit"
        if prv is not None and prv["kind"] == "han":
            return LANG_ZH, "adjacent-to-han"
        for step in (-1, 1):
            j = i + step
            while 0 <= j < n:
                k = items[j]["kind"]
                if k == "punct" and items[j]["text"] in ".!?;,:…":
                    break
                lg = self._item_lang(items[j])
                if lg is not None and not (items[j]["kind"] == "word" and items[j].get("label") in ("PART",) and False):
                    return lg, "nearest-%s" % ("prev" if step < 0 else "next")
                j += step
        return LANG_EN, "default-en"

    # ---- stage 3: number expansion + segmentation -------------------------------------
    def _expand_num(self, it, nxt_text, lang):
        t, sub = it["text"], it["sub"]
        if lang == LANG_ZH:
            if sub == "money":
                return zh_money(t, nxt_text)
            if sub == "time":
                return zh_time(t)
            if sub == "date":
                return zh_date(t)
            if sub == "phone":
                return zh_digits(re.sub(r"\D", "", t))
            if sub == "pct":
                return "百分之" + zh_number(t.rstrip("% ").strip())
            if sub == "ord":
                return "第" + zh_number(re.sub(r"\D", "", t))
            if sub == "range":
                a, b = re.split(r"\s?[-–]\s?", t)
                return zh_number(a) + "到" + zh_number(b)
            m = re.match(r"([\d,]*\.?\d+)(km/h|km|kg|cm|mm|ml|mg)?$", t)
            val, unit = (m.group(1), m.group(2)) if m else (t, None)
            units = {"km": "公里", "kg": "公斤", "cm": "厘米", "mm": "毫米", "ml": "毫升", "mg": "毫克", "km/h": "公里每小时"}
            if re.fullmatch(r"\d{4}", val) and nxt_text[:1] == "年":
                return zh_digits(val)
            return zh_number(val, nxt_text) + units.get(unit or "", "")
        # EN / MS
        if sub == "time" and ":" not in t:
            t = re.sub(r"^(\d{1,2})", r"\1:00", t)
        if sub == "phone" or (sub == "num" and re.fullmatch(r"0\d+|\d{8,}", t.replace(",", ""))):
            digs = re.sub(r"\D", "", t)
            if lang == LANG_MS:
                names = ["kosong", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "lapan", "sembilan"]
            else:
                names = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
            return " ".join(names[int(c)] for c in digs)
        if sub == "range":
            a, b = re.split(r"\s?[-–]\s?", t)
            w = "hingga" if lang == LANG_MS else "to"
            return self._norm_text(a, lang) + " " + w + " " + self._norm_text(b, lang)
        return self._norm_text(t, lang)

    @staticmethod
    def _norm_text(t, lang):
        if lang == LANG_MS:
            return _msn_mod.normalize(t)
        return _enn_mod.en_normalize(t)

    def _expand_and_segment(self, items, trace, errors, warnings):
        """-> list of segments: {'type':'span','lang','words':[{text,label,...}]} / {'type':'punct','text'} """
        n = len(items)
        flat = []  # (kind, lang, payload)
        for i, it in enumerate(items):
            k = it["kind"]
            if k == "space":
                flat.append({"t": "sp"})
            elif k == "punct":
                flat.append({"t": "punct", "text": it["text"]})
            elif k == "han":
                flat.append({"t": "han", "text": it["text"]})
            elif k in ("num", "symbol"):
                lang = it["lang"]
                nxt_text = items[i + 1]["text"] if i + 1 < n and items[i + 1]["kind"] == "han" else ""
                if k == "symbol":
                    en, ms, zh = SYMBOL_WORDS[it["text"]]
                    txt = {LANG_EN: en, LANG_MS: ms, LANG_ZH: zh}[lang]
                else:
                    try:
                        txt = self._expand_num(it, nxt_text, lang)
                    except Exception as e:  # noqa
                        errors.append({"type": "number_parse", "text": it["text"], "detail": repr(e)})
                        continue
                trace.append({"step": "number_expand", "text": it["text"], "lang": LANG_NAME[lang], "to": txt})
                if lang == LANG_ZH:
                    flat.append({"t": "han", "text": txt})
                else:
                    for w in re.findall(r"[A-Za-z\u00c0-\u00ff]+(?:['’][A-Za-z]+)?", txt):
                        flat.append({"t": "word", "text": w, "label": "MS" if lang == LANG_MS else ("LOCAL" if w.lower() in LOCAL_EN else "EN"),
                                     "why": "number-expansion", "forced": True})
            elif k == "word":
                if it.get("skip"):
                    continue
                flat.append({"t": "word", "text": it["text"], "label": it["label"], "why": it["why"],
                             "particle_key": it.get("particle_key"), "phrase": it.get("phrase")})
        # RM word resolved by context needs neighbours: replace here
        for j, f in enumerate(flat):
            if f["t"] == "word" and f["label"] == "RM":
                lg = LANG_EN
                for step in (-1, 1):
                    q = j + step
                    found = None
                    while 0 <= q < len(flat):
                        ff = flat[q]
                        if ff["t"] == "punct":
                            break
                        if ff["t"] == "han":
                            found = LANG_ZH
                            break
                        if ff["t"] == "word" and ff["label"] != "RM":
                            found = LANG_MS if ff["label"] == "MS" else LANG_EN
                            break
                        q += step
                    if found:
                        lg = found
                        break
                if lg == LANG_ZH:
                    flat[j] = {"t": "han", "text": "令吉"}
                else:
                    flat[j] = {"t": "word", "text": "ringgit", "label": "LOCAL", "why": "RM", "forced": True}
        self._last_flat = flat
        # merge into segments
        segs = []
        cur = None

        def close():
            nonlocal cur
            if cur is not None:
                segs.append(cur)
                cur = None

        for f in flat:
            t = f["t"]
            if t == "sp":
                if cur is not None and cur["type"] == "span" and cur["lang"] != LANG_ZH:
                    cur["gap"] = True
                continue
            if t == "punct":
                close()
                segs.append({"type": "punct", "text": f["text"]})
                continue
            if t == "han":
                if cur is not None and cur["type"] == "span" and cur["lang"] == LANG_ZH:
                    cur["text"] += f["text"]
                    continue
                close()
                cur = {"type": "span", "lang": LANG_ZH, "text": f["text"]}
                continue
            # word
            lab = f["label"]
            if lab in ("PART", "PHRASE"):
                close()
                segs.append({"type": "span", "lang": LANG_EN, "particle": True, "words": [f]})
                continue
            lang = LANG_MS if lab in ("MS", "OOV") else LANG_EN
            if lab == "OOV" and self.strict_oov:
                errors.append({"type": "oov_word", "text": f["text"], "detail": "unknown Latin word (strict_oov)"})
            if cur is not None and cur["type"] == "span" and cur["lang"] == lang and not cur.get("particle"):
                cur["words"].append(f)
            else:
                close()
                cur = {"type": "span", "lang": lang, "words": [f]}
        close()
        return segs

    # ---- stage 4: phonemise spans, map to ids -------------------------------------------
    def _render(self, segs, trace, errors, warnings):
        spans = []
        pieces = []  # (text, langid, kind) kind in 'span','punct'
        open_q = False
        for s in segs:
            if s["type"] == "punct":
                p = s["text"]
                kind = "punct"
                if p == '"':
                    kind = "close" if open_q else "open"
                    open_q = not open_q
                elif p in ("“", "("):
                    kind = "open"
                elif p in ("”", ")"):
                    kind = "close"
                pieces.append((p, LANG_PAD, kind))
                continue
            if s["lang"] == LANG_ZH:
                ph, extra = self._phon_zh(s["text"], trace, errors)
                text = s["text"]
                rec = {"lang": "ZH", "text": text, "phonemes": ph}
                rec.update(extra)
            elif s.get("particle"):
                w = s["words"][0]
                ph = self._phon_particle(w, trace, errors)
                rec = {"lang": "EN", "text": w["text"], "phonemes": ph, "particle": True}
            elif s["lang"] == LANG_MS:
                ph, words = self._phon_ms(s["words"], trace, errors, warnings)
                rec = {"lang": "MS", "text": " ".join(w["text"] for w in s["words"]), "phonemes": ph, "words": words}
            else:
                ph, words = self._phon_en(s["words"], trace, errors, warnings)
                rec = {"lang": "EN", "text": " ".join(w["text"] for w in s["words"]), "phonemes": ph, "words": words}
            ids = []
            for c in ph:
                if c in VOCAB:
                    ids.append(VOCAB[c])
                elif c == " ":
                    ids.append(SPACE_ID)
                elif c == UNK:
                    continue  # already reported as en_unk / zh_unk
                else:
                    errors.append({"type": "unmapped_symbol", "symbol": c, "codepoint": "U+%04X" % ord(c),
                                   "span": rec["text"], "lang": rec["lang"]})
            rec["ids"] = ids
            spans.append(rec)
            pieces.append((ph, {"EN": LANG_EN, "MS": LANG_MS, "ZH": LANG_ZH}[rec["lang"]], "span"))
        # assemble
        all_ids, lang_ids, buf = [0], [0], []
        prev_kind = None
        for text, lg, kind in pieces:
            need_space = False
            if prev_kind is not None:
                if kind in ("span", "open"):
                    need_space = prev_kind != "open"
                # punct/close: no space
            if need_space:
                buf.append(" ")
                all_ids.append(SPACE_ID)
                lang_ids.append(0)
            if kind == "span":
                buf.append(text)
                for c in text:
                    if c in VOCAB:
                        all_ids.append(VOCAB[c])
                        lang_ids.append(lg)
            else:
                buf.append(text)
                if text in VOCAB:
                    all_ids.append(VOCAB[text])
                    lang_ids.append(0)
                else:
                    errors.append({"type": "unmapped_symbol", "symbol": text, "span": text, "lang": "PUNCT"})
            prev_kind = kind
        all_ids.append(0)
        lang_ids.append(0)
        if len(all_ids) > 512:
            warnings.append({"type": "too_long", "n_ids": len(all_ids), "detail": "exceeds Kokoro 512 context; chunk by clause"})
        return {"ids": all_ids, "lang_ids": lang_ids, "phonemes": "".join(buf), "spans": spans}

    # -- particles
    def _phon_particle(self, w, trace, errors):
        if w.get("label") == "PHRASE":
            trace.append({"step": "particle", "text": "can or not", "phonemes": CAN_OR_NOT_PH})
            return CAN_OR_NOT_PH
        key = w.get("particle_key") or self._particle_of(w["text"])
        if key == "one":
            ph = ONE_PARTICLE
        else:
            ph = PARTICLES[key]
        trace.append({"step": "particle", "text": w["text"], "key": key, "phonemes": ph})
        return ph

    # -- ZH
    def _phon_zh(self, text, trace, errors):
        fe = self.zh.frontend
        try:
            result, tokens = fe(text)
        except Exception as e:  # noqa
            errors.append({"type": "zh_frontend_exception", "text": text, "detail": repr(e)})
            return "", {"tones": []}
        syl = []
        covered = "".join(tk.text for tk in tokens)
        if covered != text:
            errors.append({"type": "zh_not_covered", "text": text, "covered": covered})
        chars_done = 0
        for tk in tokens:
            ph = tk.phonemes
            if ph is None or UNK in ph:
                errors.append({"type": "zh_unk", "text": tk.text, "phonemes": ph})
                trace.append({"step": "zh_word", "text": tk.text, "phonemes": ph, "error": True})
                continue
            tones = [int(c) for c in ph if c in "12345"]
            nhan = len(tk.text)
            erhua = "R" in ph
            expect = nhan - (1 if erhua and tk.text.endswith("儿") else 0)
            if not ph or len(tones) != expect:
                errors.append({"type": "zh_syllable_mismatch", "text": tk.text, "phonemes": ph, "tones": tones, "chars": nhan})
            if self.zh_ge4 and tk.text.endswith("个") and tones and tones[-1] == 5:
                ph = ph[:-1] + "4" if ph.endswith("5") else ph
                tones[-1] = 4
                tk.phonemes = ph
                trace.append({"step": "zh_ge4", "text": tk.text, "note": "个 neutral->4 per spec (yi2 ge4)"})
            syl.append({"word": tk.text, "phonemes": ph, "tones": tones})
            trace.append({"step": "zh_word", "text": tk.text, "phonemes": ph, "tones": tones})
        out = "".join((tk.phonemes or UNK) + tk.whitespace for tk in tokens)
        out = out.replace(chr(0), "")
        return out, {"tones": [t for w in syl for t in w["tones"]], "zh_words": syl}

    # -- EN
    def _phon_en(self, words, trace, errors, warnings):
        parts, plain = [], []
        applied = {}
        for w in words:
            tx = w["text"]
            lw = tx.lower().replace("’", "'")
            ph = None
            why = None
            if w["label"] == "ACR":
                ph = " ".join(LETTERS[c] for c in lw if c in LETTERS)
                why = "letters"
            elif lw in LOCAL_EN:
                ph, why = LOCAL_EN[lw], "singlish-lex"
            elif lw.endswith("s") and lw[:-1] in LOCAL_EN:
                ph, why = LOCAL_EN[lw[:-1]] + "z", "singlish-lex(plural)"
            elif self.accent_layer == "all" and lw in ACCENT_MAP_B and lw not in PARTICLES:
                ph, why = ACCENT_MAP_B[lw], "accent_B"
            if ph is not None:
                applied[tx] = (ph, why)
                parts.append("[%s](/%s/)" % (tx, ph))
            elif not self.en_known(lw) and self._us_variant(lw):
                applied[tx] = (None, "us-spelling:" + self._us_variant(lw))
                parts.append(self._us_variant(lw))
            else:
                parts.append(tx)
            plain.append(tx)
        src = " ".join(parts)
        try:
            ps, toks = self.en(src)
        except Exception as e:  # noqa
            errors.append({"type": "en_exception", "text": " ".join(plain), "detail": repr(e)})
            return "", []
        wl = []
        for tk in toks:
            if tk.phonemes is None or UNK in (tk.phonemes or ""):
                errors.append({"type": "en_unk", "text": tk.text, "detail": "misaki en has no pronunciation (no fallback)"})
            wl.append({"w": tk.text, "ph": tk.phonemes})
        ps = ps.strip()
        trace.append({"step": "en_span", "text": " ".join(plain), "phonemes": ps, "overrides": {k: v[1] for k, v in applied.items()}})
        return ps, wl

    # -- MS
    def _phon_ms(self, words, trace, errors, warnings):
        g = self.ms
        out, wl = [], []
        for idx, w in enumerate(words):
            tx = w["text"]
            lw = tx.lower().replace("’", "'").strip("'")
            why = "kecil-ms-g2p"
            if w["label"] == "ACR":
                ph = " ".join(LETTERS[c] for c in lw if c in LETTERS)
                why = "letters"
            elif self.accent_layer == "all" and lw in ACCENT_MAP_B and lw not in PARTICLES:
                ph, why = ACCENT_MAP_B[lw], "accent_B"
            elif lw in MS_WORD_OVERRIDES:
                ph, why = MS_WORD_OVERRIDES[lw], "ms-override(keeps k)"
            else:
                try:
                    ph = g.word(_strip(tx).lower(), first=(idx == 0))
                except Exception as e:  # noqa
                    errors.append({"type": "ms_exception", "text": tx, "detail": repr(e)})
                    ph = ""
                if self.ms_final_k == "k":
                    ph = ph.replace("ʔ", "k")
            if w["label"] == "OOV":
                warnings.append({"type": "oov_to_ms", "text": tx,
                                 "detail": "not in BM lexicon nor English dictionary; Malay rule G2P used"})
            if not ph:
                errors.append({"type": "ms_empty", "text": tx})
            out.append(ph)
            wl.append({"w": tx, "ph": ph, "why": why + ("(oov)" if w["label"] == "OOV" else "")})
        ps = " ".join(p for p in out if p)
        trace.append({"step": "ms_span", "text": " ".join(w["text"] for w in words), "phonemes": ps})
        return ps, wl


def _strip(s):
    return _ms_mod.strip_accents(s)


_default = None


def g2p(text, **kw):
    global _default
    if kw:
        return RojakG2P(**kw).g2p(text)
    if _default is None:
        _default = RojakG2P()
    return _default.g2p(text)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*")
    a = ap.parse_args()
    for t in a.text or ["我等下confirm了proposal就send给你。", "Saya baru makan，现在要去meeting了。"]:
        r = g2p(t)
        print(json.dumps({k: r[k] for k in ("phonemes", "errors", "warnings")}, ensure_ascii=False, indent=1))
        for sp in r["spans"]:
            print("  ", sp["lang"], sp["text"], "->", sp["phonemes"])
