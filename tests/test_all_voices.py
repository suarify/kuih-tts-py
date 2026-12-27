"""Manual all-voices check: every voice/size loads and synthesizes.

Run:  PYTHONPATH=python/src python python/tests/test_all_voices.py
Downloads each model once from the public HF repos (cached afterwards).
Exits non-zero if any combination fails.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from kuih_tts import list_voices, speak

ROJAK = "我帮你check一下，kalau boleh, I call you back later lah."
HOKKIEN = "汝今仔日欲去佗位？"
CANTONESE = "你今日食咗飯未呀？我哋聽日一齊去飲茶，好唔好？"

passed = failed = 0
for v in list_voices():
    text = CANTONESE if v.get("cantonese") else HOKKIEN if v["hokkien"] else ROJAK
    for size in v["sizes"]:
        t0 = time.time()
        try:
            audio, sr = speak(text, voice=v["key"], size=size)
            peak = float(np.abs(audio).max()) if audio.size else 0.0
            secs = len(audio) / sr
            ok = np.isfinite(audio).all() and peak > 0.05 and secs > 0.8
            print(f"{'PASS' if ok else 'FAIL'}  {v['key']}-{size:<3} {secs:.2f}s peak={peak:.3f} {int((time.time()-t0)*1000)}ms")
            passed += ok
            failed += (not ok)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {v['key']}-{size:<3} {type(e).__name__}: {e}")
print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
