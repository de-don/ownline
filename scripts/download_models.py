#!/usr/bin/env python3
"""Download the speech models once, before the first call. No weights are part of this repository.

    .venv/bin/python scripts/download_models.py                # speech recognition + English voice
    .venv/bin/python scripts/download_models.py --ru           # + Russian voice (Silero: NON-COMMERCIAL licence)
    .venv/bin/python scripts/download_models.py --local-llm    # + local reply model for offline experiments (~3 GB)
"""
import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SILERO_URL = "https://models.silero.ai/models/tts/ru/v5_6_ru.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ru", action="store_true", help="Silero Russian voice, licensed for non-commercial use only")
    parser.add_argument("--local-llm", action="store_true", help="Qwen3.5 4B, 4-bit MLX")
    args = parser.parse_args()

    from ownline.llm import LOCAL_MODEL
    from ownline.speech import KOKORO_MODEL, SILERO_MODEL, STT_MODEL
    from huggingface_hub import snapshot_download

    for repo in (STT_MODEL, KOKORO_MODEL):
        print(f"{repo} ...", flush=True)
        snapshot_download(repo)
    if args.ru and not SILERO_MODEL.exists():
        print(f"{SILERO_URL} (non-commercial licence) ...", flush=True)
        SILERO_MODEL.parent.mkdir(parents=True, exist_ok=True)
        part = SILERO_MODEL.with_suffix(".part")
        urllib.request.urlretrieve(SILERO_URL, part)
        part.rename(SILERO_MODEL)
    if args.local_llm:
        snapshot_download("mlx-community/Qwen3.5-4B-MLX-4bit", local_dir=LOCAL_MODEL)
    print("Done.")


if __name__ == "__main__":
    main()
