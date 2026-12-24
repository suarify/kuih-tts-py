"""Kuih TTS for Python: Malaysian rojak text-to-speech, locally.

    from kuih_tts import speak, list_voices

    audio, sr = speak("Saya ambil awak dekat stesen.", voice="yana", size="1m")
    print(list_voices())
"""
from .core import SAMPLE_RATE, KuihTTS, load_tts, speak, speak_wav, stream
from .early import early_stream, first_boundary
from .voices import (
    DEFAULT_SIZE,
    DEFAULT_VOICE,
    FAST_NAMES,
    VOICES,
    VOICE_ALIASES,
    list_voices,
    resolve_model,
    resolve_voice,
)

__version__ = "0.1.5"

__all__ = [
    "KuihTTS", "load_tts", "speak", "speak_wav", "stream", "early_stream", "first_boundary",
    "list_voices", "resolve_voice", "resolve_model",
    "VOICES", "VOICE_ALIASES", "FAST_NAMES", "DEFAULT_VOICE", "DEFAULT_SIZE", "SAMPLE_RATE", "__version__",
]
