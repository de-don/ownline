"""The callui helper (native/callui.swift) and what its answers mean."""
import json
import re
import subprocess

from .calltap import CALL_PROCESSES
from .swift import stale, swiftc
from .paths import BUILD, NATIVE

SOURCE = NATIVE / "callui.swift"
BINARY = BUILD / "callui"

# Labels of the macOS UI; English and Russian
CONFIRM_TEXTS = ("Click to Call", "Нажмите, чтобы позвонить")
CALL_LABELS = ("Call", "Позвонить")
CANCEL_LABELS = ("Cancel", "Отменить", "Отмена")
END_LABELS = ("End", "End Call", "Hang Up", "Завершить", "Отбой")
# NOT VERIFIED: guesses. The banner of an incoming call on macOS 15.7 has no buttons for Accessibility at all: it is
# read from its picture instead, see `find_incoming`. These are for a macOS that does expose them.
ANSWER_LABELS = ("Accept", "Answer", "Принять", "Ответить")
DECLINE_LABELS = ("Decline", "Отклонить")

ALLOW_SCREEN = ("allow the app that runs `ownline` in System Settings > Privacy & Security > Screen & System Audio "
                "Recording, then restart that app")


def build() -> None:
    stamp = BUILD / "callui.sha256"
    if digest := stale(SOURCE, BINARY, stamp):
        swiftc(SOURCE, BINARY)
        stamp.write_text(digest)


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


def incoming(state: dict) -> dict | None:
    """The one banner of an incoming iPhone call: its `answer` and `decline` labels and `texts` (who is calling).

    Both buttons have to be there, so that no other window with an "Accept" is ever pressed. A banner that mentions
    FaceTime is left alone: accepting a FaceTime video call would turn the camera on. None during a call.
    """
    if end_button(state):
        return None
    found = []
    for window in state.get("windows", []):
        answer, decline = (next((b for b in window["buttons"] if b in labels), None)
                           for labels in (ANSWER_LABELS, DECLINE_LABELS))
        if answer and decline and not any("facetime" in t.lower() for t in window["texts"]):
            found.append({"answer": answer, "decline": decline, "texts": window["texts"]})
    return found[0] if len(found) == 1 else None


class NoScreenRecording(RuntimeError):
    def __init__(self) -> None:
        super().__init__("a call card is on screen, but it can only be read from its picture and there is no Screen "
                         "Recording access: " + ALLOW_SCREEN)


def opaque_card(state: dict) -> bool:
    """One card of a call app in Notification Center that shows Accessibility nothing to press."""
    cards = [w for w in state.get("windows", []) if w.get("card")]
    return len(cards) == 1 and not cards[0]["buttons"] and end_button(state) is None


def find_incoming(ui, state: dict) -> dict | None:
    """As `incoming`; a card without buttons is read from its picture, and that banner has a `card`: what was seen.

    When the picture is not beyond doubt an incoming iPhone call, the reason is left in `state["card_error"]`.
    """
    if banner := incoming(state):
        return banner
    if not opaque_card(state):
        return None
    if state.get("screen_recording") is False:
        raise NoScreenRecording
    seen = ui("read-card")
    if not seen.get("ok"):
        state["card_error"] = seen.get("error", "unknown")
        return None
    return {"texts": [seen["caller"], seen["kind"]], "answer": "green button", "card": seen}


def press_answer(ui, banner: dict) -> dict:
    """Accept the call of `banner`. The helper looks again and presses only if that same banner is still there."""
    if "card" in banner:
        return ui("click-card", "--require", banner["card"]["caller"])
    same = ["--require", banner["texts"][0]] if banner["texts"] else []
    return ui("press", banner["answer"], "--beside", banner["decline"], *same)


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
