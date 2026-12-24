"""Compile the bundled Swift sources. A stamp with the hash of the source decides whether to build again: a new
signature of CallTap makes macOS ask for its permission again, so reinstalling the package must not rebuild it."""
import hashlib
import subprocess
from pathlib import Path


def stale(source: Path, binary: Path, stamp: Path) -> str | None:
    """The hash to record after building, or None when `binary` is already built from `source`."""
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if binary.exists() and stamp.exists() and stamp.read_text() == digest:
        return None
    return digest


def swiftc(source: Path, binary: Path) -> None:
    binary.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["swiftc", "-O", "-o", str(binary), str(source)], check=True)
    except FileNotFoundError:
        raise RuntimeError("swiftc not found: run `xcode-select --install`") from None
