"""Inference-time Malaysian/Singlish phoneme layer on rojak_g2p output ids (v1.1 vocab).

Applied AFTER g2p, BEFORE the model. Training stays on standard ids (they match the reference audio, see
probe/phoneme_rules_stock.json); at inference the local ids reuse sounds the model learnt where they genuinely occur.
"""
import json, os
_V = json.load(open(os.path.join(os.path.dirname(__file__), "vocab_v11.json"), encoding="utf-8"))
_V = _V.get("vocab", _V)
I = lambda c: _V[c]
ZH, EN = 3, 1
VOW = {I(c) for c in "aeiouɑɐɒæɔəɛɜɪʊʌᵻAIOQWYᵊɨ"}
STRESS = {I("ˈ"), I("ˌ"), I("ː")}

EN_SUB = {
    "th": {"θ": "t", "ð": "d"},
    "flap": {"T": "t", "ɾ": "t"},
    "mono": {"A": "e", "O": "o"},
    "ae": {"æ": "ɛ"},
    "strut": {"ʌ": "a", "ɑ": "a"},
}
ZH_SUB = {"eng": {"ㄥ": "ㄣ", "应": "阴"}}
ALL = ["zh_deretro", "zh_eng", "en_nonrhotic", "en_th", "en_flap", "en_mono", "en_ae", "en_strut"]


def localize(ids, lang_ids, rules=ALL):
    ids, lg = list(ids), list(lang_ids)
    def sub(table, lang):
        tab = {I(a): I(b) for a, b in table.items()}
        for i, t in enumerate(ids):
            if lg[i] == lang and t in tab: ids[i] = tab[t]
    if "zh_deretro" in rules:
        tab = {I("ㄓ"): I("ㄗ"), I("ㄔ"): I("ㄘ"), I("ㄕ"): I("ㄙ")}
        for i, t in enumerate(list(ids)):
            if lg[i] == ZH and t in tab:
                ids[i] = tab[t]
                if i + 1 < len(ids) and ids[i + 1] == I("十"): ids[i + 1] = I("ㄭ")
    if "zh_eng" in rules: sub(ZH_SUB["eng"], ZH)
    for k in ("th", "flap", "mono", "ae", "strut"):
        if "en_" + k in rules: sub(EN_SUB[k], EN)
    if "en_nonrhotic" in rules:
        o, ol = [], []
        for i, t in enumerate(ids):
            if lg[i] == EN and t == I("ɹ"):
                j = len(o) - 1
                while j >= 0 and o[j] in STRESS: j -= 1
                k = i + 1
                while k < len(ids) and ids[k] in STRESS: k += 1
                if j >= 0 and o[j] in VOW and not (k < len(ids) and ids[k] in VOW):
                    continue
            o.append(t); ol.append(lg[i])
        ids, lg = o, ol
    return ids, lg


# ---- inference entry point (owner choice 19 Dec: "Local English + Mandarin" = ALL rules) -----------------------------
DEFAULT_RULES = ALL
_G = None


def speak_ids(text, rules=DEFAULT_RULES, g2p=None):
    """text -> (ids, lang_ids, g2p_output) with the local layer applied. Use this for inference / teacher renders for
    distillation; keep plain rojak_g2p.g2p() for alignment and training manifests (standard ids match the reference audio)."""
    global _G
    if g2p is None:
        if _G is None:
            from rojak_g2p import RojakG2P
            _G = RojakG2P()
        g2p = _G
    o = g2p.g2p(text)
    ids, lg = localize(o["ids"], o["lang_ids"], rules) if rules else (o["ids"], o["lang_ids"])
    return ids, lg, o
