"""cantonese_layer -- pure Cantonese frontend for the Kuih student (Yiklung-HK).

Hanzi (traditional or simplified) -> Jyutping via ToJyutping (opencc s2hk first) -> tokens in OUR vocab_v11 space.
  * initial + final + TONE (tone after the syllable, same slot the base model uses for Mandarin tones)
  * tones reuse trained Mandarin rows where the contour matches:
        T1 55 -> '1' | T2 25 -> '2' | T4 21 -> '3'
        T3 33 -> '₃' | T5 23 -> '₅' | T6 22 -> '₆'   (new ids 26/27/28)
  * unreleased finals p/t/k kept as p t k; gw/kw -> kw/kʰw; eo -> ø (no ɵ in vocab)
"""
import re
NEW_TOKENS = {"₃": 26, "₅": 27, "₆": 28}
TONE_DONOR = {"₃": "1", "₅": "2", "₆": "3"}
TONE_TOK = {"1": "1", "2": "2", "3": "₃", "4": "3", "5": "₅", "6": "₆"}
PUNCT_MAP = {"，": ",", "、": ",", "。": ".", "！": "!", "？": "?", "；": ";", "：": ":", "…": "…",
             ",": ",", ".": ".", "!": "!", "?": "?", ";": ";", ":": ":"}

def extend_vocab(vocab):
    for k, v in NEW_TOKENS.items():
        assert vocab.get(k, v) == v and v not in [x for kk, x in vocab.items() if kk != k], (k, v)
        vocab[k] = v
    return vocab

INITIALS = ["ng", "gw", "kw", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "w", "z", "c", "s", "j"]
INI = {"b": "p", "p": "pʰ", "m": "m", "f": "f", "d": "t", "t": "tʰ", "n": "n", "l": "l", "g": "k", "k": "kʰ",
       "ng": "ŋ", "h": "h", "gw": "kw", "kw": "kʰw", "w": "w", "z": "ʦ", "c": "ʦʰ", "s": "s", "j": "j"}
NUC = [("aa", "aː"), ("oe", "œ"), ("eo", "ø"), ("yu", "y"), ("a", "ɐ"), ("e", "ɛ"), ("i", "i"), ("o", "ɔ"), ("u", "u")]
SPECIAL = {"ing": "ɪŋ", "ik": "ɪk", "ung": "ʊŋ", "uk": "ʊk", "ei": "ei", "ou": "ou", "eoi": "øy", "oi": "ɔy", "ui": "uy"}
CODA = {"i": "i", "u": "u", "m": "m", "n": "n", "ng": "ŋ", "p": "p", "t": "t", "k": "k", "": ""}

def syllable(j):
    m = re.fullmatch(r"([a-z]+)([1-6])", j)
    if not m: return None
    s, tone = m.groups()
    if s in ("m", "ng"): return ("m" if s == "m" else "ŋ"), TONE_TOK[tone], s
    ini = next((i for i in INITIALS if s.startswith(i) and len(s) > len(i)), "")
    fin = s[len(ini):]
    if fin in SPECIAL: rime = SPECIAL[fin]
    else:
        nuc = next(((k, v) for k, v in NUC if fin.startswith(k)), None)
        if not nuc: return None
        cod = fin[len(nuc[0]):]
        if cod not in CODA: return None
        rime = nuc[1] + CODA[cod]
    return INI.get(ini, "") + rime, TONE_TOK[tone], s

class CantoneseG2P:
    def __init__(self):
        import ToJyutping, opencc
        self.tj = ToJyutping; self.cv = opencc.OpenCC("s2hk")

    def units(self, text):
        """-> [(chunk, ipa|None, tone_tok|None, letters|None)]; raises KeyError on an unreadable Han char."""
        out = []
        for ch, jp in self.tj.get_jyutping_list(self.cv.convert(text)):
            if jp:
                sy = syllable(jp.split()[0])
                if sy is None: raise KeyError(f"{ch}:{jp}")
                out.append((ch, *sy))
            elif re.match(r"[\u3400-\u9fff]", ch): raise KeyError(ch)
            elif ch.strip(): out.append((ch, None, None, None))
        return out
