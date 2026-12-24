"""CLI: python -m kuih_tts "text" --voice yana --size 1m -o out.wav"""
import argparse
import sys

from .core import speak_wav
from .voices import DEFAULT_SIZE, DEFAULT_VOICE, VOICES


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kuih-tts", description="Kuih TTS: Malaysian multilingual text-to-speech")
    ap.add_argument("text", nargs="?", help="Text to speak")
    ap.add_argument("--voice", default=DEFAULT_VOICE, choices=list(VOICES), help="Voice (default: yeeling)")
    ap.add_argument("--size", default=DEFAULT_SIZE, choices=["fast", "1m", "2m", "9m"], help="Model size (default: 1m)")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--pitch", type=float, default=None, help="Semitones up/down (default: voice default)")
    ap.add_argument("--range", type=float, default=1.0, dest="range_")
    ap.add_argument("--eq", default="match", choices=["match", "bright", "off"])
    ap.add_argument("--volume", type=float, default=1.0, help="Volume gain multiplier (default: 1.0)")
    ap.add_argument("-o", "--output", default="kuih-out.wav")
    ap.add_argument("--list", action="store_true", help="List voices and exit")
    args = ap.parse_args(argv)
    if args.list:
        for key, info in VOICES.items():
            print(f"{key:10} {info['name']:10} sizes: {', '.join(info['sizes'])}")
        return 0
    if not args.text:
        ap.error("text is required (or use --list)")
    wav = speak_wav(args.text, voice=args.voice, size=args.size,
                    speed=args.speed, pitch=args.pitch, range_=args.range, eq=args.eq, volume=args.volume)
    with open(args.output, "wb") as f:
        f.write(wav)
    print(f"wrote {args.output} ({len(wav)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
