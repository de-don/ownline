"""Where things live: XDG-style user directories, each one overridable by an environment variable."""
import os
from pathlib import Path


def _directory(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable) or default).expanduser().resolve()


def _xdg(variable: str, default: str) -> Path:
    value = os.environ.get(variable, "")
    return (Path(value) if os.path.isabs(value) else Path.home() / default) / "ownline"   # XDG: ignore relative values


DATA = _directory("OWNLINE_DATA", _xdg("XDG_DATA_HOME", ".local/share"))
MODELS = _directory("OWNLINE_MODELS", DATA / "models")
CALLS = _directory("OWNLINE_CALLS", DATA / "calls")
TASKS = _directory("OWNLINE_TASKS", _xdg("XDG_CONFIG_HOME", ".config") / "tasks")
BUILD = DATA / "build"              # the compiled Swift helpers
PYDEPS = DATA / "pydeps"            # the spaCy model, which PyPI does not carry
OUT = DATA / "out"                  # offline runs

PACKAGE = Path(__file__).resolve().parent
NATIVE = PACKAGE / "native"
EXAMPLES = PACKAGE / "examples"


def private_directory(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def task_file(name: str | Path) -> Path:
    """A task given as a path, or by name from the tasks directory (then from the bundled examples)."""
    path = Path(name).expanduser()
    if path.exists() or path.suffix == ".toml" or len(path.parts) > 1:
        return path
    for directory in (TASKS, EXAMPLES):
        if (found := directory / f"{path}.toml").exists():
            return found
    return path
