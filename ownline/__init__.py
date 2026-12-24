"""Voice pipeline for supervised outgoing phone calls made through the iPhone (Continuity)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("OWNLINE_MODELS", ROOT / "models")).expanduser()

# Set before any Hugging Face import
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.umask(0o077)  # transcripts of calls are private
