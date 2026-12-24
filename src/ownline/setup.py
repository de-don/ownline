"""`ownline setup`: download the models and compile the Swift helpers. Safe to run again."""
import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from .paths import BUILD, DATA, MODELS, PYDEPS, private_directory

SILERO_URL = "https://models.silero.ai/models/tts/ru/v5_6_ru.pt"
SILERO_NOTICE = """
LICENCE NOTICE: Silero Russian voice (v5_6_ru)
  These weights are not part of ownline and are NOT under its MIT licence. Silero publishes them under
  CC BY-NC-SA 4.0: NON-COMMERCIAL use only. For commercial use get a licence from the authors.
  Terms: https://github.com/snakers4/silero-models/blob/master/LICENSE
"""
# spaCy's English model, needed by the English voice. It is not on PyPI, so it cannot be a dependency (MIT).
SPACY_URL = ("https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/"
             "en_core_web_sm-3.8.0-py3-none-any.whl")
SPACY_SHA256 = "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"
LOCAL_REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"


def fetch(url: str, target: Path, sha256: str = "") -> None:
    print(f"{url} ...", flush=True)
    private_directory(target.parent)
    part = target.with_name(target.name + ".part")
    urllib.request.urlretrieve(url, part)
    if sha256 and hashlib.sha256(part.read_bytes()).hexdigest() != sha256:
        part.unlink()
        raise RuntimeError(f"checksum mismatch for {url}")
    part.rename(target)


def has_spacy_model() -> bool:
    import importlib.util

    return importlib.util.find_spec("en_core_web_sm") is not None


def has_snapshot(repo: str) -> bool:
    from huggingface_hub import snapshot_download

    try:
        folder = Path(snapshot_download(repo, local_files_only=True))
    except Exception:
        return False
    return any(folder.rglob("*.safetensors"))


def missing_models(russian: bool = False) -> list[str]:
    """What a call needs and is not there. The Russian voice is checked only when asked for."""
    from .speech import KOKORO_MODEL, SILERO_MODEL, STT_MODEL

    missing = [repo for repo in (STT_MODEL, KOKORO_MODEL) if not has_snapshot(repo)]
    if not has_spacy_model():
        missing.append("en_core_web_sm")
    if russian and not SILERO_MODEL.exists():
        missing.append("Silero Russian voice (`ownline setup --ru`)")
    return missing


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ru", action="store_true", help="also the Silero Russian voice: NON-COMMERCIAL licence")
    parser.add_argument("--local-llm", action="store_true", help="also Qwen3.5 4B (MLX 4-bit, ~3 GB)")
    parser.add_argument("--no-models", action="store_true", help="only compile the Swift helpers")
    parser.add_argument("--no-build", action="store_true", help="only download the models")


def build_helpers() -> None:
    from . import calltap, callui

    if not shutil.which("swiftc"):
        raise RuntimeError("swiftc not found: run `xcode-select --install`, then `ownline setup` again")
    print("Compiling the Swift helpers ...", flush=True)
    calltap.build()
    callui.build()


def download_models(russian: bool, local_llm: bool) -> None:
    from huggingface_hub import snapshot_download

    from .llm import LOCAL_MODEL
    from .speech import KOKORO_MODEL, SILERO_MODEL, STT_MODEL

    for repo in (STT_MODEL, KOKORO_MODEL):
        if not has_snapshot(repo):
            print(f"{repo} ...", flush=True)
            snapshot_download(repo)
    if not has_spacy_model():
        wheel = DATA / "en_core_web_sm-3.8.0-py3-none-any.whl"
        fetch(SPACY_URL, wheel, SPACY_SHA256)
        with zipfile.ZipFile(wheel) as z:
            z.extractall(private_directory(PYDEPS))
        wheel.unlink()
        if str(PYDEPS) not in sys.path:
            sys.path.append(str(PYDEPS))
    if russian:
        print(SILERO_NOTICE, flush=True)
        if not SILERO_MODEL.exists():
            fetch(SILERO_URL, SILERO_MODEL)
    if local_llm and not (LOCAL_MODEL / "config.json").exists():
        print(f"{LOCAL_REPO} ...", flush=True)
        snapshot_download(LOCAL_REPO, local_dir=LOCAL_MODEL)


def main(args: argparse.Namespace) -> int:
    private_directory(DATA)
    private_directory(BUILD)
    try:
        if not args.no_models:
            private_directory(MODELS)
            download_models(args.ru, args.local_llm)
        if not args.no_build:
            build_helpers()
    except Exception as e:
        print(f"setup failed: {e}", file=sys.stderr)
        return 1
    print(f"Done. Models in {MODELS}. Next: `ownline doctor`.")
    return 0
