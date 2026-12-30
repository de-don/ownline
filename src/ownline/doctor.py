"""`ownline doctor`: what is missing for a call, and what to do about it. Places no call, switches no device."""
import argparse
import importlib.util
import platform
import shutil
import subprocess
from pathlib import Path

from .paths import CALLS, MODELS, TASKS

OK, WARN, FAIL = "ok", "warn", "FAIL"
BREW = "brew install blackhole-2ch blackhole-16ch switchaudio-osx"
PRIVACY = "System Settings > Privacy & Security >"


def mac() -> tuple[str, str, str]:
    release, machine = platform.mac_ver()[0], platform.machine()
    good = machine == "arm64" and tuple(int(x) for x in (release or "0").split(".")[:2]) >= (14, 2)
    return (OK if good else FAIL), "Mac", f"macOS {release or '?'} on {machine}" + \
        ("" if good else ": Apple Silicon and macOS 14.2 or later are needed")


def tools() -> list[tuple[str, str, str]]:
    from .record import FFMPEG

    found = []
    for name, fix, level in (("swiftc", "xcode-select --install", FAIL), ("SwitchAudioSource", BREW, FAIL),
                             ("say", "part of macOS", FAIL)):
        path = shutil.which(name)
        found.append((OK, name, path) if path else (level, name, f"not found: {fix}"))
    found.append((OK, "ffmpeg", FFMPEG) if FFMPEG else
                 (WARN, "ffmpeg", "not found: recordings stay WAV (brew install ffmpeg, or set OWNLINE_FFMPEG)"))
    return found


def devices() -> list[tuple[str, str, str]]:
    import sounddevice as sd

    names = [d["name"] for d in sd.query_devices()]
    return [(OK, device, "installed") if device in names else
            (FAIL, device, f"missing: {BREW}, then restart the Mac") for device in ("BlackHole 2ch", "BlackHole 16ch")]


def voices() -> tuple[str, str, str]:
    listed = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    missing = [v for v in ("Samantha", "Milena") if v not in listed]
    if missing:
        return FAIL, "system voices", f"add {', '.join(missing)} in System Settings > Accessibility > Spoken Content"
    return OK, "system voices", "Samantha, Milena"


def models() -> list[tuple[str, str, str]]:
    from .setup import missing_models
    from .speech import SILERO_MODEL

    missing = missing_models()
    return [(FAIL, "models", f"missing {', '.join(missing)}: run `ownline setup`") if missing
            else (OK, "models", str(MODELS)),
            (OK, "Russian voice", f"{SILERO_MODEL} (non-commercial licence)") if SILERO_MODEL.exists()
            else (WARN, "Russian voice", "not downloaded: `ownline setup --ru` (non-commercial licence)")]


def llm() -> tuple[str, str, str]:
    from .llm import check_llm, llm_name

    if error := check_llm():
        return FAIL, "LLM", error
    name = llm_name()
    if name == "claude":
        done = subprocess.run(["claude", "auth", "status"], capture_output=True, text=True, timeout=30)
        if done.returncode:
            return FAIL, "LLM", "claude CLI is not logged in: run `claude` and /login (CLAUDE_CONFIG_DIR picks the account)"
        return OK, "LLM", "claude CLI, logged in (the usage limit is not checked)"
    detail = {"anthropic": "Anthropic API, key set (not tried)", "local": "local MLX model",
              "openai": "OpenAI-compatible endpoint configured (not tried)"}
    return OK, "LLM", detail[name]


def permissions() -> list[tuple[str, str, str]]:
    from . import calltap, callui

    if not shutil.which("swiftc") and not callui.BINARY.exists():
        return [(FAIL, "Accessibility", "cannot be checked: no Swift helpers (install the command line tools)")]
    callui.build()
    state = callui.run("state")
    accessibility = (OK, "Accessibility", "allowed for this app") if state.get("trusted") else \
        (FAIL, "Accessibility", f"allow the app that runs `ownline` in {PRIVACY} Accessibility")
    screen = (OK, "screen recording", "allowed for this app") if callui.run("ask-screen").get("ok") else \
        (WARN, "screen recording", f"`ownline answer` reads the incoming call card from the screen: {callui.ALLOW_SCREEN}")
    try:
        tap = calltap.CallTap(lambda data: None, timeout=15)
        permission = tap.permission
        tap.close()
        audio = (OK, "system audio recording", "allowed for CallTap") if permission == "granted" else \
            (FAIL, "system audio recording", f"{permission}: press Allow, or enable CallTap in {PRIVACY} "
                                             "Screen & System Audio Recording")
    except Exception as e:
        audio = (FAIL, "system audio recording", f"CallTap did not start: {e}")
    return [accessibility, screen, audio, microphone()]


def microphone() -> tuple[str, str, str]:
    from .transport import check_devices, find_device

    try:
        source, sink = find_device("BlackHole 2ch", "input"), find_device("BlackHole 2ch", "output")
    except SystemExit:
        return WARN, "microphone", "not checked: no BlackHole 2ch"
    if error := check_devices(source, sink, seconds=10):
        return WARN, "microphone", f"this app cannot record ({error}). The call agent runs in Terminal: allow it in " \
                                   f"{PRIVACY} Microphone"
    return OK, "microphone", "this app may record (the call agent runs in Terminal, which asks on its own)"


def iphone() -> list[tuple[str, str, str]]:
    app = any(Path(p).exists() for p in ("/System/Applications/FaceTime.app", "/Applications/FaceTime.app"))
    return [(OK, "FaceTime", "installed") if app else (FAIL, "FaceTime", "not found: tel: links need it"),
            (WARN, "iPhone calling", "cannot be checked from here. On the iPhone: Settings > Apps > Phone > Calls on "
             "Other Devices > this Mac. In FaceTime > Settings: 'Calls from iPhone' on. Same Apple Account and Wi-Fi. "
             "`ownline call TASK --dry-run` checks that macOS offers the call, without calling")]


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--no-permissions", action="store_true",
                        help="skip the permission checks (they may open a macOS dialog)")


def main(args: argparse.Namespace) -> int:
    checks = [mac, tools, devices, voices, models, llm, iphone]
    if not args.no_permissions:
        checks.append(permissions)
    failed = 0
    for check in checks:
        try:
            result = check()
        except Exception as e:      # one broken check must not hide the others
            result = (FAIL, check.__name__, f"{type(e).__name__}: {e}")
        for level, name, detail in result if isinstance(result, list) else [result]:
            failed += level == FAIL
            print(f"{level:4}  {name:24} {detail}", flush=True)
    print(f"\nTasks: {TASKS}\nCalls: {CALLS}")
    print(f"{failed} problem(s) to fix before a call." if failed else "Nothing is missing that can be checked.")
    return 1 if failed else 0
