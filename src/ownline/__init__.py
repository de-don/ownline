"""Voice pipeline for supervised outgoing phone calls made through the iPhone (Continuity)."""
import os
import sys

from .paths import MODELS, PYDEPS

__version__ = "0.2.0"

# Set before any Hugging Face import. Weights live with the other models, unless a Hugging Face variable says otherwise.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
if not (os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE")):
    os.environ["HF_HUB_CACHE"] = str(MODELS / "hub")
if PYDEPS.is_dir() and str(PYDEPS) not in sys.path:
    sys.path.append(str(PYDEPS))
os.umask(0o077)  # transcripts of calls are private
