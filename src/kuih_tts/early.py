"""Opt-in early playback for Kuih rojak (mirror of JS src/early.mjs).

For long text on the Yeeling 1MB Fast graph, the opening sentence is
synthesised and yielded first so playback can start while the rest is
still being generated. Short or ambiguous inputs are kept intact.
"""
import re

import numpy as np

_CUTS = re.compile(r"[!?。！？]+(?:\s+|(?=[\u3400-\u9fff]))|\.\s+")
_ABBR = re.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|no|jr|sr|sgt|st|encik|pn|en|bt|jln|etc|[a-z])|\d|\.)\.$", re.I)


def first_boundary(text):
    """Split text into [opening, rest] at the first safe sentence cut."""
    s = str(text)
    if len(s) < 50 or re.search(r"https?://|www\.|@", s, re.I):
        return [s]
    for m in _CUTS.finditer(s):
        end = m.end()
        lead = s[:end].rstrip()
        if end > 90 or len(s) - end < 12:
            break
        if len(lead) < 12 or not any(c.isalpha() for c in lead):
            continue
        if lead.endswith(".") and _ABBR.search(lead):
            continue
        return [lead, s[end:]]
    return [s]


def early_stream(tts, text, pause=0.12, **kwargs):
    """Yield PCM chunks like tts.stream, but start the opening sentence
    early when tts is the Yeeling Fast voice."""
    parts = first_boundary(text) if (tts.size == "fast" and tts.voice == "yeeling") else [text]
    emitted = False
    for part in parts:
        first = True
        for pcm in tts.stream(part, pause=pause, **kwargs):
            if first and emitted:
                gap = int(round(pause * tts.sample_rate))
                if gap > 0:
                    yield np.zeros(gap, dtype=np.float32)
            first = False
            emitted = True
            yield pcm
