"""A whole `ownline call` and `ownline answer` around a stand-in screen, audio switch and agent."""
import json
import subprocess
from pathlib import Path

import pytest

from ownline import callui, unattended
from test_unattended import LIVE, NUMBER, banner, state


@pytest.fixture
def mac(monkeypatch, tmp_path):
    """Everything that would touch the Mac, written down in order."""
    did, devices = [], {"input": "Mic", "output": "Speakers"}
    screen = {"now": state(), "after_open": state(banner())}

    def switch(kind, name=None):
        if name:
            did.append(("switch", kind, name))
            devices[kind] = name
        return devices[kind]

    def run(command, **kw):
        if command[:3] == ["/usr/bin/open", "-a", "Terminal"]:
            script = Path(command[3])
            did.append(("agent", "--incoming" in script.read_text(), "--no-summary" in script.read_text()))
            (tmp_path / "calls").mkdir()
            events = [{"event": "pid", "pid": 1}, {"event": "ready", "dir": str(tmp_path / "calls")},
                      {"event": "tap", "permission": "granted"}]
            screen["events"] = script.parent / "events.jsonl"
            screen["events"].write_text("".join(json.dumps(e) + "\n" for e in events))
        else:
            did.append(("open", command[1]))
            screen["now"] = screen["after_open"]
        return subprocess.CompletedProcess(command, 0, "", "")

    def say(*events):
        with open(screen["events"], "a") as f:
            f.write("".join(json.dumps(e) + "\n" for e in events))

    def ui(command, *args):
        if command == "state":
            return screen["now"]
        did.append((command, *(["MARK"] if command == "close-window" else args)))
        if args[:1] in (("Call",), ("Accept",)):
            screen["now"] = state(LIVE)
            say({"event": "answered"}, {"event": "over", "reason": "goodbye"})
        elif args[:1] in (("End",), ("Cancel",)):
            screen["now"] = state()
        return {"ok": True}

    def kill(pid, sig):
        did.append(("kill",))
        say({"event": "exit"})

    monkeypatch.setattr(callui, "build", lambda: None)
    monkeypatch.setattr(callui, "run", ui)
    monkeypatch.setattr(unattended, "preflight", lambda russian=False: None)
    monkeypatch.setattr(unattended, "switch", switch)
    monkeypatch.setattr(unattended.subprocess, "run", run)
    monkeypatch.setattr(unattended.os, "kill", kill)
    task = tmp_path / "t.toml"
    task.write_text('language = "en"\ngoal = "x"\n')
    return did, screen, task


ROUTE = [("switch", "input", "BlackHole 2ch"), ("switch", "output", "BlackHole 16ch")]
RESTORE = [("switch", "input", "Mic"), ("switch", "output", "Speakers")]
CLEAN_UP = [("kill",), *RESTORE, ("close-window", "MARK")]


def test_a_call_from_dialling_to_restored_devices(mac):
    did, screen, task = mac
    result = unattended.call(task, NUMBER, 45, 300)
    assert did == [*ROUTE, ("agent", False, False), ("open", f"tel://{NUMBER}"),
                   ("press", "Call", "--require", "Click to Call"), ("press", "End"),
                   ("press", "Cancel", "--require", "Click to Call"),       # in case the banner is still there
                   *CLEAN_UP]
    assert result["outcome"] == "completed" and result["answered"] and result["hangup_verified"]
    assert "caller_id" not in result and "error" not in result


def test_a_dry_run_cancels(mac):
    did, screen, task = mac
    result = unattended.call(task, NUMBER, 45, 300, dry_run=True)
    assert did == [*ROUTE, ("agent", False, True), ("open", f"tel://{NUMBER}"),
                   ("press", "Cancel", "--require", "Click to Call"), *CLEAN_UP]
    assert result["outcome"] == "dry_run" and result["hangup_verified"] is None


def test_an_answered_call_from_ringing_to_restored_devices(mac):
    did, screen, task = mac
    screen["now"] = state({"texts": ["Sam"], "buttons": ["Decline", "Accept"]})
    result = unattended.answer(task, 5, 300)
    assert did == [("agent", True, False), *ROUTE, ("press", "Accept", "--beside", "Decline", "--require", "Sam"),
                   ("press", "End"), *CLEAN_UP]
    assert result["outcome"] == "completed" and result["answered"] and result["hangup_verified"]
    assert result["caller_id"] == "Sam"


def test_when_nobody_calls_nothing_is_switched_or_hung_up(mac):
    did, screen, task = mac
    result = unattended.answer(task, 0, 300)
    assert did == [("agent", True, False), ("kill",), ("close-window", "MARK")]
    assert result["outcome"] == "no_incoming_call" and not result["answered"] and result["hangup_verified"] is None
