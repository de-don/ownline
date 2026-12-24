"""The CallTap helper (native/calltap.swift): build it, start it, read what it sends."""
import json
import os
import plistlib
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
from pathlib import Path

from .swift import stale, swiftc
from .paths import BUILD, NATIVE

SOURCE = NATIVE / "calltap.swift"
APP = BUILD / "CallTap.app"

# Processes that can carry a Continuity call. avconferenced opened the call's devices in the system log of this Mac.
CALL_PROCESSES = ("avconferenced", "callservicesd", "facetime", "phone")


def build() -> Path:
    """Compile and ad-hoc sign the app, only when the source changed: a new signature asks for permission again."""
    binary, stamp = APP / "Contents" / "MacOS" / "CallTap", BUILD / "calltap.sha256"
    if not (digest := stale(SOURCE, binary, stamp)):
        return APP
    binary.parent.mkdir(parents=True, exist_ok=True)
    with open(APP / "Contents" / "Info.plist", "wb") as f:
        plistlib.dump({"CFBundleIdentifier": "local.ownline.calltap", "CFBundleName": "CallTap",
                       "CFBundleExecutable": "CallTap", "CFBundlePackageType": "APPL", "LSUIElement": True,
                       "NSAudioCaptureUsageDescription": "ownline listens to the call audio to reply to the other side."}, f)
    swiftc(SOURCE, binary)
    subprocess.run(["codesign", "--force", "--sign", "-", str(APP)], check=True)
    stamp.write_text(digest)
    return APP


def call_processes(status: dict) -> list[dict]:
    return [p for p in status.get("processes", []) if p["name"].lower() in CALL_PROCESSES]


class CallTap:
    """A running helper. `on_audio(bytes of float32 mono)` and `on_status(dict)` are called on a reader thread."""

    def __init__(self, on_audio, on_status=None, include: str = "", meter: bool = False, timeout: float = 20) -> None:
        build()
        self._on_audio, self._on_status = on_audio, on_status or (lambda status: None)
        self.rate, self.permission, self.error = 0, "", ""
        self._ready = threading.Event()
        directory = tempfile.mkdtemp(prefix="ct", dir="/tmp")     # a socket path has to be short
        path = os.path.join(directory, "s")
        server = socket.socket(socket.AF_UNIX)
        try:
            server.bind(path)
            server.listen(1)
            server.settimeout(20)
            # Own process excluded: the monitor and test tones must not come back as the other side's voice
            options = ["--socket", path, "--exclude", str(os.getpid())]
            options += (["--include", include] if include else []) + (["--meter"] if meter else [])
            subprocess.run(["/usr/bin/open", "-n", "-g", str(APP), "--args", *options], check=True)
            self._socket, _ = server.accept()
        finally:
            server.close()
            shutil.rmtree(directory, ignore_errors=True)
        self._socket.settimeout(None)
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout) or not self.permission:
            self.close()
            raise RuntimeError(f"the audio tap did not start: {self.error or 'no answer'}")

    def _read(self) -> None:
        stream = self._socket.makefile("rb")
        try:
            while len(head := stream.read(5)) == 5:
                kind, length = struct.unpack("<cI", head)
                payload = stream.read(length)
                if len(payload) < length:
                    break
                if kind == b"A":
                    self._on_audio(payload)
                elif kind == b"S":
                    status = json.loads(payload)
                    self.permission = status["permission"]
                    self._on_status(status)
                elif kind == b"H":
                    header = json.loads(payload)
                    self.rate, self.permission = int(header["rate"]), header["permission"]
                    self._ready.set()
                elif kind == b"E":
                    self.error = payload.decode(errors="replace")
                    print(f"CallTap: {self.error}", flush=True)
        except (OSError, ValueError):
            pass
        finally:
            self._ready.set()

    def close(self) -> None:
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._thread.join(timeout=2)
        self._socket.close()
