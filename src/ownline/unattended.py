"""`ownline call`: one call from start to end with nobody at the Mac.

This process drives the screen (Accessibility) and the audio devices; the agent itself (`ownline agent`) runs in a Terminal
window, which has the microphone permission, and reports through a file of JSON lines.
"""
import fcntl
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from . import callui
from .llm import check_llm
from .paths import BUILD, CALLS, DATA, MODELS, TASKS, private_directory
from .task import load_task

MIC, CALL_OUTPUT = "BlackHole 2ch", "BlackHole 16ch"
READY_SECS = 240        # loading the models, the first time with a permission dialog
BANNER_SECS = 15
STARTS_SECS = 15        # from the green button to a call
ANSWER_SECS = 45        # ringing longer than this: nobody will answer
MAX_SECS = 300          # of an answered call
GONE_SECS = 2.5         # no End button and no call audio for this long: the call is over
GOODBYE_SECS = 1.0      # for the goodbye to get through the line before hanging up
SAVE_SECS = 120         # summary and recording after the call
POLL_SECS = 0.5


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class Events:
    """The JSON lines the agent writes; `poll` takes in the new ones."""

    def __init__(self, path: Path) -> None:
        self.path, self._at, self.seen = path, 0, {}

    def poll(self) -> dict:
        try:
            with open(self.path, "rb") as f:
                f.seek(self._at)
                data = f.read()
        except FileNotFoundError:
            return self.seen
        data = data[:data.rfind(b"\n") + 1]        # a line may be half written
        self._at += len(data)
        for line in data.splitlines():
            event = json.loads(line)
            self.seen[event.pop("event")] = event
        return self.seen


def they_spoke(directory: str | None) -> bool:
    """A line of theirs in the transcript: answered, even if the tap did not notice the pick-up."""
    if not directory:
        return False
    try:
        return '"who": "them"' in (Path(directory) / "transcript.jsonl").read_text()
    except FileNotFoundError:
        return False


def watch(ui, events: Events, clock=time.monotonic, sleep=time.sleep, answer_secs: float = ANSWER_SECS,
          max_secs: float = MAX_SECS, record=lambda state: None) -> tuple[str, float | None]:
    """Wait, from the green button on, until the call has to end. Returns (outcome, when it was answered)."""
    dialled = clock()
    started = answered = gone = None
    while True:
        seen = events.poll()
        state = ui("state")
        record(state)
        now = clock()
        if answered is None and ("answered" in seen or they_spoke(seen.get("ready", {}).get("dir"))):
            answered = now
            log("Answered")
        if "over" in seen:
            reason = seen["over"]["reason"]
            return {"goodbye": "completed", "voicemail": "voicemail"}.get(reason, "agent_failed"), answered
        if "exit" in seen:
            return "agent_failed", answered
        if "busy" in seen:
            return "busy", answered
        if "trusted" in state:          # not a failed helper run: that says nothing about the call
            if callui.in_call(state):
                started, gone = started or now, None
            elif started is None:
                if now - dialled > STARTS_SECS:
                    return "call_not_started", answered
            else:
                gone = gone or now
                if now - gone >= GONE_SECS:
                    return ("remote_hangup" if answered is not None else "not_answered"), answered
        if answered is not None and now - answered > max_secs:
            return "max_duration", answered
        if answered is None and now - dialled > answer_secs:
            return "no_answer", answered
        sleep(POLL_SECS)


def hang_up(ui, clock=time.monotonic, sleep=time.sleep) -> bool:
    """End the call and check that it is gone. True only when seen: no End button and no call audio."""
    def gone(secs: float) -> bool:
        since, until = None, clock() + secs
        while True:
            state = ui("state")
            if "trusted" in state and not callui.in_call(state):
                since = clock() if since is None else since
                if clock() - since >= 1.5:
                    return True
            else:
                since = None
            if clock() >= until and since is None:
                return False
            sleep(POLL_SECS)

    for _ in range(3):
        label = callui.end_button(ui("state"))
        if label:
            log(f"Hanging up: {label} -> {ui('press', label)}")
        if gone(4):
            return True
    log("The End button did not work: quitting FaceTime")
    ui("quit-facetime")
    return gone(6)


def switch(kind: str, name: str | None = None) -> str:
    """The default audio device of `kind`; with `name`, set it."""
    command = [shutil.which("SwitchAudioSource") or "/opt/homebrew/bin/SwitchAudioSource", "-t", kind]
    done = subprocess.run(command + (["-s", name] if name else ["-c"]), capture_output=True, text=True, check=True)
    return done.stdout.strip()


# What the agent in Terminal needs from this environment
FORWARDED = ("OWNLINE_", "XDG_", "HF_", "ANTHROPIC_", "OPENAI_")


def agent_script(mark: str, work: Path, task: Path, monitor: str | None, extra: list[str]) -> str:
    """The .command file Terminal runs. The environment, which may hold API keys, goes through a private file that
    the script deletes as soon as it has read it."""
    q = shlex.quote
    keep = {k: v for k, v in os.environ.items()
            if k in ("PATH", "CLAUDE_CONFIG_DIR") or k.startswith(FORWARDED)}
    # absolute, as the agent runs in another directory
    keep.update(OWNLINE_DATA=str(DATA), OWNLINE_MODELS=str(MODELS), OWNLINE_CALLS=str(CALLS), OWNLINE_TASKS=str(TASKS))
    environment = work / "env.sh"
    environment.touch(mode=0o600)
    environment.write_text("".join(f"export {k}={q(v)}\n" for k, v in keep.items()))
    args = [sys.executable, "-m", "ownline", "agent", "--task", str(task), "--output", MIC,
            "--events", str(work / "events.jsonl"), *(["--monitor", monitor] if monitor else []), *extra]
    return "\n".join([
        "#!/bin/sh", f"printf '\\033]0;{mark}\\007'", f". {q(str(environment))}; rm -f {q(str(environment))}",
        f"cd {q(str(work))}", f"{shlex.join(args)} 2>&1 | tee -i {q(str(work / 'agent.log'))}",
        f"""echo '{{"event": "exit"}}' >> {q(str(work / 'events.jsonl'))}""", ""])


def wait_for(events: Events, done, secs: float) -> bool:
    until = time.monotonic() + secs
    while not done(events.poll()):
        if time.monotonic() > until or "exit" in events.seen:
            return done(events.poll())
        time.sleep(POLL_SECS)
    return True


def result_of(directory: str | None) -> dict:
    """The files of the call that exist."""
    if not directory:
        return {}
    d = Path(directory)
    found = {key: str(d / name) for key, names in (("transcript", ["transcript.txt", "transcript.jsonl"]),
                                                   ("summary_path", ["summary.md"]),
                                                   ("recording", ["call.mp3", "call.wav"]))
             for name in names[::-1] if (d / name).exists()}
    if "summary_path" in found:
        found["summary"] = Path(found["summary_path"]).read_text().strip()
    return {"call_dir": str(d), **found}


def preflight(russian: bool = False) -> str | None:
    """Why no call can be made now, or None."""
    from .setup import missing_models

    if missing := missing_models(russian):
        return f"not set up ({', '.join(missing)}): run `ownline setup`"
    if error := check_llm():
        return error
    state = callui.run("state")
    if not state.get("trusted"):
        return ("no Accessibility access: allow the app that runs `ownline` in System Settings > "
                f"Privacy & Security > Accessibility ({state.get('error', 'not trusted')})")
    if callui.in_call(state):
        return "a call (or FaceTime audio) is already going on"
    if callui.confirmations(state):
        return "a 'Click to Call' banner is already on screen"
    for kind, name in (("input", MIC), ("output", CALL_OUTPUT)):
        devices = subprocess.run([shutil.which("SwitchAudioSource") or "/opt/homebrew/bin/SwitchAudioSource",
                                  "-a", "-t", kind], capture_output=True, text=True).stdout.splitlines()
        if name not in devices:
            return f"no {kind} device {name!r} (brew install blackhole-2ch blackhole-16ch switchaudio-osx)"
    return None


def call(task: Path, number: str, answer_secs: float, max_secs: float, dry_run: bool = False) -> dict:
    callui.build()
    private_directory(BUILD)
    lock = open(BUILD / "call.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return {"outcome": "refused", "error": "another `ownline call` is running"}
    try:
        error = preflight(load_task(task).language == "ru")
    except FileNotFoundError as e:
        error = f"{e.filename} not found: run `ownline doctor`"
    if error:
        return {"outcome": "refused", "error": error}

    mark = f"ownline-{uuid.uuid4().hex[:8]}"
    work = Path(tempfile.mkdtemp(prefix=mark + "-"))
    events = Events(work / "events.jsonl")
    old = {"input": switch("input"), "output": switch("output")}
    monitor = None if old["output"].startswith("BlackHole") else old["output"]
    pressed, banner, outcome, answered, hung = False, None, "failed", None, None
    error = None

    def restore() -> None:
        for kind, name in old.items():
            try:
                switch(kind, name)
            except subprocess.CalledProcessError as e:
                log(f"Could not restore the {kind} device {name!r}: {e.stderr}")

    def record(state: dict, last=[None]) -> None:
        """What the screen showed, each time it changed: for when a call goes wrong."""
        directory = events.seen.get("ready", {}).get("dir")
        if directory and state != last[0]:
            last[0] = state
            with open(Path(directory) / "callui.jsonl", "a") as f:
                f.write(json.dumps({"t": time.time(), **state}, ensure_ascii=False) + "\n")

    def interrupt(*_):
        raise KeyboardInterrupt

    previous = {s: signal.signal(s, interrupt) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        switch("input", MIC)
        switch("output", CALL_OUTPUT)       # otherwise Apple's voice processing silences the uplink
        script = work / f"{mark}.command"
        script.write_text(agent_script(mark, work, task.resolve(), monitor, ["--no-summary"] if dry_run else []))
        script.chmod(0o700)
        subprocess.run(["/usr/bin/open", "-a", "Terminal", str(script)], check=True)
        log("Agent starting in Terminal...")
        def ready(e: dict) -> bool:        # a dry run goes on without the tap permission and reports it
            return "ready" in e and "tap" in e and (dry_run or e["tap"]["permission"] == "granted")

        if not wait_for(events, ready, READY_SECS):
            raise RuntimeError(f"the agent did not get ready. System audio recording for CallTap: "
                               f"{events.seen.get('tap', {}).get('permission', 'unknown')}; see the agent log")
        log(f"Agent ready. Opening tel:{number}")
        subprocess.run(["/usr/bin/open", f"tel://{number}"], check=True)
        until = time.monotonic() + BANNER_SECS
        while not (banner := callui.confirmation(callui.run("state"), number)):
            if time.monotonic() > until:
                raise RuntimeError("no 'Click to Call' banner for this number")
            time.sleep(POLL_SECS)
        ask, call_label, cancel_label = banner
        if dry_run:
            log(f"Dry run: found '{call_label}', pressing '{cancel_label}' instead")
            if not callui.run("press", cancel_label, "--require", ask).get("ok"):
                raise RuntimeError("could not press Cancel on the banner")
            banner, outcome = None, "dry_run"
        else:
            pressed = True      # before the press: from here on the call is hung up whatever happens
            done = callui.run("press", call_label, "--require", ask)
            if not done.get("ok"):
                raise RuntimeError(f"could not press the call button: {done.get('error')}")
            log("Calling")
            outcome, answered = watch(callui.run, events, answer_secs=answer_secs, max_secs=max_secs, record=record)
    except KeyboardInterrupt:
        outcome = "interrupted"
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        log(error)
    finally:
        for s in previous:
            signal.signal(s, signal.SIG_IGN)        # cleaning up must not be cut short
        previous_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        ended = time.monotonic()
        if pressed:
            if outcome == "completed":
                time.sleep(GOODBYE_SECS)
            hung = hang_up(callui.run)
            if not hung:
                log("\a*** THE CALL MAY STILL BE ON: HANG UP ON THE IPHONE ***")
                subprocess.run(["/usr/bin/say", "Hang up the call now"], check=False)
        if banner:
            callui.run("press", banner[2], "--require", banner[0])      # no banner left to click by accident
        if "ready" in events.seen or "pid" in events.poll():
            if "exit" not in events.seen and "done" not in events.seen and "pid" in events.seen:
                try:
                    os.kill(events.seen["pid"]["pid"], signal.SIGTERM)
                except ProcessLookupError:
                    pass
        restore()
        finished = "pid" not in events.seen or wait_for(events, lambda e: "exit" in e, SAVE_SECS)
        if finished:
            time.sleep(1)       # for the shell to exit, or Terminal asks before closing
            if not callui.run("close-window", mark).get("ok"):
                log("The Terminal window was not closed")
        for s, handler in previous.items():
            signal.signal(s, handler)
        signal.signal(signal.SIGINT, previous_int)

    directory = events.seen.get("ready", {}).get("dir")
    log_path = work / "agent.log"
    if directory and log_path.exists():
        log_path = Path(shutil.copy(log_path, Path(directory) / "agent.log"))
    return {"outcome": outcome, "answered": answered is not None, "hangup_verified": hung,
            "duration_secs": round(ended - answered) if answered is not None else 0,
            "tap_permission": events.seen.get("tap", {}).get("permission"),
            **({"error": error} if error else {}), **result_of(directory), "agent_log": str(log_path)}
