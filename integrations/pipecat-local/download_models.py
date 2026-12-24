"""Download the Scicom transducer ASR weights for the local Pipecat project.

    python download_models.py

Files land in ./models/scicom-transducer (gitignored). The LLM weights
are not downloaded here: serve LFM2.5-350M GGUF with llama.cpp instead
(see README.md in this folder for the exact commands).
"""
from pathlib import Path

from huggingface_hub import snapshot_download

from scicom_stt import MODEL_FILES, REPO_ID

HERE = Path(__file__).resolve().parent
DEST = HERE / "models" / "scicom-transducer"


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(DEST),
        allow_patterns=MODEL_FILES,
    )
    print(f"Scicom transducer model ready in {path}")
    for name in MODEL_FILES:
        f = DEST / name
        print(f"  {name}: {f.stat().st_size} bytes" if f.exists() else f"  {name}: MISSING")
    print()
    print("Next, serve the LLM locally (llama.cpp, OpenAI-compatible):")
    print("  hf download LiquidAI/LFM2.5-350M-GGUF LFM2.5-350M-Q4_K_M.gguf --local-dir models/llm")
    print("  llama-server -m models/llm/LFM2.5-350M-Q4_K_M.gguf --port 8080 --alias lfm2.5-350m")


if __name__ == "__main__":
    main()
