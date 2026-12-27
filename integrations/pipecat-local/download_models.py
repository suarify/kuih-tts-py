"""Download the Malaysian transducer ASR weights for the local Pipecat project.

    python download_models.py

Files land in ./models/malaysian-transducer (gitignored). The LLM weights
are not downloaded here: serve your local LLM GGUF with llama.cpp instead
(see README.md in this folder for the exact commands).
"""
from pathlib import Path

from huggingface_hub import snapshot_download

import os

from malaysian_stt import MODEL_FILES

HERE = Path(__file__).resolve().parent
DEST = HERE / "models" / "malaysian-transducer"


def main() -> None:
    repo_id = os.getenv("ASR_MODEL_REPO", "")
    if not repo_id:
        print("ASR_MODEL_REPO is not set. Place the Malaysian transducer files")
        print(f"(encoder/decoder/joiner .int8.onnx + tokens.txt) in {DEST}")
        print("or set ASR_MODEL_REPO=<your-model-repo-id> and re-run.")
        return
    DEST.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(DEST),
        allow_patterns=MODEL_FILES,
    )
    print(f"Malaysian transducer model ready in {path}")
    for name in MODEL_FILES:
        f = DEST / name
        print(f"  {name}: {f.stat().st_size} bytes" if f.exists() else f"  {name}: MISSING")
    print()
    print("Next, serve the LLM locally (OpenAI-compatible):")
    print("  hf download <your-llm-model-repo> <your-model.gguf> --local-dir models/llm")
    print("  your-llm-server -m models/llm/<your-model.gguf> --port 8080 --alias <your-model-alias>")


if __name__ == "__main__":
    main()
