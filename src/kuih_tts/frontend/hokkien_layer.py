"""hokkien_layer -- pure Singapore/Malaysian Hokkien frontend for the Kuih student (Yeelian).

Hanzi -> Tai-lo syllables (MoE Minnan dictionary + SG colloquial exceptions, lookup code vendored from
sivasub987/paradee-hokkien-tts, Apache-2.0; lexicon CC BY-SA 4.0) -> tokens in OUR vocab_v11 space.

Own syllable parser (Paradee's leaks POJ 'ch', keeps coda h as /h/, splits ng into n+g):
  * initial + rime + TONE (tone after the syllable, same slot the base model already uses for Mandarin tones)
  * tone tokens reuse trained Mandarin tone rows where the contour matches:
        H1 44 -> '1' (55) | H2 53 -> '4' (51) | H3 21 -> '3' | H5 24 -> '2' (35)
        H4 checked-low -> '₄' | H7 22 mid-level -> '₇' | H8 checked-high -> '₈'   (new ids 26/27/28)
  * coda h -> ʔ ; nasal rime 'nn' -> vowel(s) + U+0303 ; SG ing -> eng ; ir -> u, er -> e (SG merger)
  * ts/tsh/s/j before i -> ʨ/ʨʰ/ɕ/ʥ, else ʦ/ʦʰ/s/ʣ ; o -> o, oo -> ɔ
"""
import os, re, sys, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor", "paradee_hokkien"))
import hokkien_g2p as _PH  # noqa: E402

TONE_TOK = {"1": "1", "2": "4", "3": "3", "5": "2", "4": "₄", "7": "₇", "8": "₈", "9": "2", "6": "2"}
NEW_TOKENS = {"₄": 26, "₇": 27, "₈": 28}
TONE_DONOR = {"₄": "3", "₇": "3", "₈": "1"}      # embedding rows to copy when initialising the new ids

def extend_vocab(vocab):
    for k, v in NEW_TOKENS.items():
        assert vocab.get(k, v) == v and v not in [x for kk, x in vocab.items() if kk != k], (k, v)
        vocab[k] = v
    return vocab

INITIALS = ["tsh", "ph", "th", "kh", "ng", "ts", "p", "b", "t", "k", "g", "h", "s", "j", "l", "m", "n"]
INI = {"p": "p", "ph": "pʰ", "b": "b", "t": "t", "th": "tʰ", "k": "k", "kh": "kʰ", "g": "ɡ", "h": "h",
       "s": "s", "ts": "ʦ", "tsh": "ʦʰ", "j": "ʣ", "l": "l", "m": "m", "n": "n", "ng": "ŋ"}
PAL = {"s": "ɕ", "ts": "ʨ", "tsh": "ʨʰ", "j": "ʥ"}
MARK_TONE = {"\u0301": "2", "\u0300": "3", "\u0302": "5", "\u0304": "7", "\u030d": "8", "\u030c": "6", "\u0306": "9"}
VOW = {"a": "a", "e": "e", "i": "i", "o": "o", "u": "u", "oo": "ɔ"}
NAS = "\u0303"

def syllable(s):
    """Tai-lo/POJ syllable -> (ipa_without_tone, tone_tok, mms_letters) or None."""
    nfd = unicodedata.normalize("NFD", s.lower())
    tone = None
    for c in nfd:
        if c in MARK_TONE: tone = MARK_TONE[c]
    base = "".join(c for c in nfd if not unicodedata.combining(c) or c == "\u0358")
    base = base.replace("o\u0358", "oo").replace("ch", "ts").replace("tsh", "tsh")
    base = re.sub(r"[^a-z]", "", base)
    if base.startswith("tsh") is False and base.startswith("ts") and False: pass
    if not base: return None
    letters = base
    nas = False
    if "nn" in base and not base.endswith("nn") and base.endswith("nnh"):
        base, nas = base.replace("nnh", "h"), True
    elif base.endswith("nn"):
        base, nas = base[:-2], True
    ini = next((c for c in INITIALS if base.startswith(c)), "")
    rest = base[len(ini):]
    if rest == "" and ini in ("m", "ng"):                       # syllabic m / ng
        ipa = "m" if ini == "m" else "ŋ"
        coda = ""
        if tone is None: tone = "1"
        return ipa, TONE_TOK[tone], letters
    coda = ""
    for cd in ("ng", "m", "n", "p", "t", "k", "h"):
        if rest.endswith(cd) and len(rest) > len(cd):
            rest, coda = rest[:-len(cd)], cd; break
    if rest.endswith("ng") and not coda:                        # e.g. 'sng', 'tng' (rime = syllabic ng)
        rest, coda = "", "ng"
    if tone is None: tone = "4" if coda in ("p", "t", "k", "h") else "1"
    rest = rest.replace("ir", "u").replace("er", "e")
    if rest == "i" and coda in ("ng", "k"): rest = "e"          # SG ing/ik -> eng/ek
    if ini in PAL and rest.startswith("i"): ini_ipa = PAL[ini]
    else: ini_ipa = INI.get(ini, "")
    v, i = [], 0
    while i < len(rest):
        if rest[i:i+2] == "oo": v.append("ɔ"); i += 2
        elif rest[i] in VOW: v.append(VOW[rest[i]]); i += 1
        else: return None
    if not v and coda == "ng": nuc = "ŋ"; coda = ""
    elif not v and coda == "m": nuc = "m"; coda = ""
    elif not v: return None
    else: nuc = "".join(v) + (NAS if nas else "")
    cod = {"ng": "ŋ", "h": "ʔ"}.get(coda, coda)
    return ini_ipa + nuc + cod, TONE_TOK[tone], letters

SG_EXTRA = {   # Singapore/Malaysia Hokkien words missing from the MoE dictionary (own additions)
    "巴剎": "pa-sat", "剎": "sat", "罗厘": "lo-li", "啰厘": "lo-li", "咖啡": "ko-pi", "咖啡乌": "ko-pi-oo",
    "红毛": "âng-mô͘", "峇峇": "bá-bá", "娘惹": "niû-liá", "沙爹": "sa-te", "叻沙": "la̍k-sa", "榴梿": "liû-liân",
    "马来西亚": "Má-lâi-se-a", "新加坡": "Sin-ka-pho", "槟城": "Pin-siânn", "吉隆坡": "Kiat-lông-pho",
}

class HokkienG2P:
    def __init__(self):
        _data_dir = os.environ.get("KUIH_HOKKIEN_DATA") or os.path.join(HERE, "data", "hokkien")
        wd, cd = _PH.load_lexicon(__import__("pathlib").Path(_data_dir))
        cd["真"] = "tsin"                                        # vendored exception table uses POJ 'chin'
        for k, v in SG_EXTRA.items():
            (cd if len(k) == 1 else wd)[k] = v
        self.g = _PH.HokkienG2P(wd, cd)

    def units(self, text):
        """-> list of (chunk_text, ipa, tone_tok, mms_letters) per syllable; punctuation as ('，',None,None,None).
        Raises KeyError on an unknown character (strict, never silently dropped)."""
        out = []
        for part in re.split(r"([，。！？、,.!?；;：:…\s]+)", text):
            if not part: continue
            if re.fullmatch(r"[，。！？、,.!?；;：:…\s]+", part):
                p = part.strip()
                out.append((p[:1] if p else " ", None, None, None)); continue
            syls, unk = self.g._syllables_poj(part)
            if syls is None: raise KeyError(unk)
            for s in syls:
                if re.fullmatch(r"[A-Za-z]+", s) and not any(ch in s for ch in "̀́̂̄̍"):
                    r = syllable(s)                              # loan in plain letters (suka) -> read as toneless syllables
                if True:
                    r = syllable(s)
                if r is None: raise KeyError(s)
                out.append((s,) + r)
        return out

PUNCT_MAP = {"，": ",", "、": ",", "。": ".", "！": "!", "？": "?", "；": ";", "：": ":", "…": "…"}

def tokens(g, text):
    """-> phoneme string: syllables separated by '/', tone after each, ASCII punctuation kept."""
    buf = []
    for ch, ipa, tt, _ in g.units(text):
        if ipa is None:
            p = PUNCT_MAP.get(ch, ch if ch in ",.!?;:" else "")
            if p: buf.append(p + " ")
            continue
        buf.append(ipa + tt + "/")
    return "".join(buf).replace("/,", ",").replace("/.", ".").replace("/!", "!").replace("/?", "?").rstrip("/ ")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    g = HokkienG2P()
    for t in sys.argv[1:] or ["今仔日早起我去巴剎买菜，阿婆讲鱼仔真新鲜，我就买两尾转来煮汤，囡仔食甲真欢喜，讲明仔载阁欲食。",
                              "汝食飽未？", "我 suka 食炒粿条！", "下晡真凉，我出门记得带雨傘，免着湿。"]:
        print(t); print("  ", [(u[0], u[1], u[2]) for u in g.units(t)]); print("  ", tokens(g, t))
