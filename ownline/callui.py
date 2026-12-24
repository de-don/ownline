"""The callui helper (native/callui.swift) and what its answers mean."""
import json
import re
import subprocess

from . import ROOT
from .calltap import CALL_PROCESSES

SOURCE = ROOT / "native" / "callui.swift"
BINARY = ROOT / "build" / "callui"

# Labels of the macOS UI; English and Russian
CONFIRM_TEXTS = ("Click to Call", "Нажмите, чтобы позвонить")
CALL_LABELS = ("Call", "Позвонить")
CANCEL_LABELS = ("Cancel", "Отменить", "Отмена")
END_LABELS = ("End", "End Call", "Hang Up", "Завершить", "Отбой")


def build() -> None:
    if BINARY.exists() and BINARY.stat().st_mtime >= SOURCE.stat().st_mtime:
        return
    BINARY.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["swiftc", "-O", "-o", str(BINARY), str(SOURCE)], check=True)


def run(*args: str) -> dict:
    """One command of the helper. A failure is an answer with ok = False, never an exception."""
    try:
        done = subprocess.run([str(BINARY), *args], capture_output=True, text=True, timeout=20)
        return json.loads(done.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def end_button(state: dict) -> str | None:
    return next((b for w in state.get("windows", []) for b in w["buttons"] if b in END_LABELS), None)


def call_audio(state: dict) -> bool:
    return any(p["name"].lower() in CALL_PROCESSES for p in state.get("audio", []))


def in_call(state: dict) -> bool:
    return call_audio(state) or end_button(state) is not None


def confirmations(state: dict) -> list[dict]:
    return [w for w in state.get("windows", []) if any(t in CONFIRM_TEXTS for t in w["texts"])]


def confirmation(state: dict, number: str) -> tuple[str, str, str] | None:
    """(text of the banner, call label, cancel label) of the one banner that asks to call `number`.

    A banner for a saved contact shows a name instead of a number: that one is accepted, as the caller has checked
    that there was no banner before it opened tel:. A different number is refused.
    """
    found = confirmations(state)
    if len(found) != 1:
        return None
    window, digits = found[0], re.sub(r"\D", "", number)
    for text in window["texts"]:
        shown = re.sub(r"\D", "", text)
        if len(shown) >= 7 and not (shown.endswith(digits[-8:]) or digits.endswith(shown[-8:])):
            return None
    call = next((b for b in window["buttons"] if b in CALL_LABELS), None)
    cancel = next((b for b in window["buttons"] if b in CANCEL_LABELS), None)
    ask = next(t for t in window["texts"] if t in CONFIRM_TEXTS)
    return (ask, call, cancel) if call and cancel else None
