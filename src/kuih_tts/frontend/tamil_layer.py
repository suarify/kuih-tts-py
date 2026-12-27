"""Tamil support for the rojak frontend (Yogeshan).

Two jobs, both before tokenising:
1. Tamil script -> Malaysian-chat romanization (Malay-style spelling), so the existing MS G2P can read it.
   e.g. "என்ன மச்சான்" -> "enna machan", "சாப்பாடு" -> "sapadu".
2. TAMIL_WORDS (data/tamil_lexicon.txt): romanized Tamil words the frontend should label MS
   (Malay letter-to-sound rules fit romanized Tamil far better than English rules do).

No new language id: Tamil rides on LANG_MS, so the model and vocab are unchanged.
"""
import os
import re

H = os.path.dirname(os.path.abspath(__file__))

# independent vowels
V = {"அ": "a", "ஆ": "a", "இ": "i", "ஈ": "i", "உ": "u", "ஊ": "u", "எ": "e", "ஏ": "e", "ஐ": "ai",
     "ஒ": "o", "ஓ": "o", "ஔ": "au"}
# vowel signs (long vowels written single: Malay G2P reads "aa" as two syllables)
S = {"ா": "a", "ி": "i", "ீ": "i", "ு": "u", "ூ": "u", "ெ": "e", "ே": "e", "ை": "ai", "ொ": "o", "ோ": "o", "ௌ": "au"}
VIRAMA = "்"
# consonant: (word-initial / after stop, between vowels or after nasal)
C = {"க": ("k", "g"), "ங": ("ng", "ng"), "ச": ("s", "s"), "ஞ": ("ny", "ny"), "ட": ("t", "d"), "ண": ("n", "n"),
     "த": ("t", "d"), "ந": ("n", "n"), "ப": ("p", "b"), "ம": ("m", "m"), "ய": ("y", "y"), "ர": ("r", "r"),
     "ல": ("l", "l"), "வ": ("v", "v"), "ழ": ("l", "l"), "ள": ("l", "l"), "ற": ("r", "r"), "ன": ("n", "n"),
     "ஜ": ("j", "j"), "ஷ": ("sh", "sh"), "ஸ": ("s", "s"), "ஹ": ("h", "h")}
NASAL = {"ங", "ஞ", "ண", "ந", "ம", "ன"}
TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]+")


def _syllables(w):
    """[(consonant or None, vowel string or '' for virama)] for one Tamil word."""
    out, i = [], 0
    while i < len(w):
        ch = w[i]
        if ch in V:
            out.append((None, V[ch])); i += 1; continue
        if ch == "ஃ":
            out.append(("h_", "")); i += 1; continue
        if ch in C:
            nxt = w[i + 1] if i + 1 < len(w) else ""
            if nxt == VIRAMA:
                out.append((ch, "")); i += 2
            elif nxt in S:
                out.append((ch, S[nxt])); i += 2
            else:
                out.append((ch, "a")); i += 1
            continue
        i += 1  # stray sign / unknown: drop
    return out


def romanize_word(w):
    syl = _syllables(w)
    res = []
    for j, (c, v) in enumerate(syl):
        if c is None:
            res.append(v); continue
        if c == "h_":
            res.append("h"); continue
        prev = syl[j - 1] if j else None
        prev_c, prev_v = (prev if prev else (None, None))
        geminate = prev is not None and prev_c == c and prev_v == ""
        if c == "ற" and geminate:
            res[-1] = "t"; res.append("r" + v); continue          # ற்ற -> "tr"
        if c == "ச" and geminate:
            res[-1] = ""; res.append("ch" + v); continue          # ச்ச -> "ch"
        if c == "ச" and prev_c == "ஞ" and prev_v == "":
            res[-1] = "n"; res.append("j" + v); continue           # ஞ்ச -> "nj"
        if geminate:
            res.append(C[c][0] + v); continue                      # க்க -> "kk", ன்ன -> "nn" (length kept)
        nxt = syl[j + 1] if j + 1 < len(syl) else (None, None)
        if v == "" and nxt[0] == c:
            res.append(C[c][0]); continue                          # first half of a doubled stop: hard
        soft = prev is not None and (prev_v != "" or prev_c in NASAL)
        res.append(C[c][1 if soft else 0] + v)
    s = "".join(res)
    return s


def romanize(text):
    """Replace every Tamil-script run in text with its romanization; everything else unchanged."""
    return TAMIL_RE.sub(lambda m: romanize_word(m.group(0)), text)


def _read(p):
    try:
        return {l.strip().lower() for l in open(p, encoding="utf-8") if l.strip() and not l.startswith("#")}
    except FileNotFoundError:
        return set()


TAMIL_WORDS = _read(os.path.join(H, "data", "tamil_lexicon.txt"))

if __name__ == "__main__":
    for t in ["என்ன மச்சான்", "சாப்பாடு", "தமிழ்", "நல்லா இருக்கு", "வாங்க", "சொல்லு", "காப்பி", "பஞ்சம்", "அப்பா", "ரொம்ப நல்லா"]:
        print(t, "->", romanize(t))
