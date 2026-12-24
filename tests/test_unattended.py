import json

import numpy as np

from ownline import callui, unattended
from ownline.ringback import BusyDetector
from ownline.rules import is_voicemail

NUMBER = "+12025550123"


def state(*windows, audio=()):
    return {"trusted": True, "windows": list(windows), "audio": [{"name": n} for n in audio]}


def banner(shown="+1 (202) 555-0123"):
    # as dumped from macOS 15.7
    return {"texts": [shown, "Phone", "Click to Call"], "buttons": ["Call", "Cancel"]}


LIVE = {"texts": ["+1 (202) 555-0123"], "buttons": ["Mute", "End"]}


def test_confirmation_banner():
    assert callui.confirmation(state(banner()), NUMBER) == ("Click to Call", "Call", "Cancel")
    assert callui.confirmation(state(banner("Some Salon")), NUMBER)           # a saved contact
    assert callui.confirmation(state(banner("+1 (202) 555-9999")), NUMBER) is None
    assert callui.confirmation(state(banner(), banner()), NUMBER) is None
    assert callui.confirmation(state(LIVE), NUMBER) is None
    assert not callui.in_call(state(banner()))


def test_in_call():
    assert callui.in_call(state(LIVE))
    assert callui.in_call(state(audio=["avconferenced"]))
    assert not callui.in_call(state(audio=["Music"]))


class World:
    """A clock, and a screen and agent that change with it."""

    def __init__(self, tmp_path, screen, events=()):
        self.now, self.screen, self.pending = 0.0, screen, list(events)
        self.events = unattended.Events(tmp_path / "events.jsonl")
        self.pressed = []

    def clock(self):
        return self.now

    def sleep(self, secs):
        self.now += secs

    def ui(self, command, *args):
        while self.pending and self.pending[0][0] <= self.now:
            with open(self.events.path, "a") as f:
                f.write(json.dumps(self.pending.pop(0)[1]) + "\n")
        if command != "state":
            self.pressed.append((command, *args))
            return {"ok": True}
        return self.screen(self)

    def watch(self, **kw):
        return unattended.watch(self.ui, self.events, self.clock, self.sleep, **kw)


def ringing(world):
    return state(LIVE)


def test_goodbye(tmp_path):
    world = World(tmp_path, ringing, [(5, {"event": "answered"}), (20, {"event": "over", "reason": "goodbye"})])
    assert world.watch()[0] == "completed"


def test_voicemail_busy_and_agent_death(tmp_path):
    for event, outcome in (({"event": "over", "reason": "voicemail"}, "voicemail"), ({"event": "busy"}, "busy"),
                           ({"event": "exit"}, "agent_failed")):
        (tmp_path / "events.jsonl").unlink(missing_ok=True)
        assert World(tmp_path, ringing, [(3, event)]).watch()[0] == outcome


def test_no_answer_and_max_duration(tmp_path):
    world = World(tmp_path, ringing)
    assert world.watch(answer_secs=30)[0] == "no_answer" and 30 < world.now < 32
    world = World(tmp_path, ringing, [(5, {"event": "answered"})])
    assert world.watch(max_secs=60)[0] == "max_duration" and 65 < world.now < 67


def test_call_gone_or_never_started(tmp_path):
    screen = lambda w: state(LIVE) if w.now < 10 else state()
    assert World(tmp_path, screen).watch()[0] == "not_answered"
    assert World(tmp_path, screen, [(2, {"event": "answered"})]).watch()[0] == "remote_hangup"
    (tmp_path / "events.jsonl").unlink()
    assert World(tmp_path, lambda w: state()).watch()[0] == "call_not_started"


def test_a_failing_helper_does_not_count_as_hung_up(tmp_path):
    broken = World(tmp_path, lambda w: {"ok": False, "error": "timeout"})
    assert not unattended.hang_up(broken.ui, broken.clock, broken.sleep)


def test_hang_up_presses_end(tmp_path):
    world = World(tmp_path, lambda w: state() if w.pressed else state(LIVE))
    assert unattended.hang_up(world.ui, world.clock, world.sleep)
    assert world.pressed == [("press", "End")]


def test_hang_up_falls_back_to_quitting_facetime(tmp_path):
    world = World(tmp_path, lambda w: state() if ("quit-facetime",) in w.pressed else state(audio=["avconferenced"]))
    assert unattended.hang_up(world.ui, world.clock, world.sleep)
    assert world.pressed == [("quit-facetime",)]
    world = World(tmp_path, lambda w: state(audio=["avconferenced"]))
    assert not unattended.hang_up(world.ui, world.clock, world.sleep)


def test_events_wait_for_whole_lines(tmp_path):
    path = tmp_path / "e"
    events = unattended.Events(path)
    path.write_text('{"event": "ready", "dir": "d"}\n{"event": "ans')
    assert events.poll() == {"ready": {"dir": "d"}}
    with open(path, "a") as f:
        f.write('wered"}\n')
    assert "answered" in events.poll()


def test_result_files(tmp_path):
    for name in ("transcript.txt", "summary.md", "call.mp3"):
        (tmp_path / name).write_text("x\n")
    found = unattended.result_of(str(tmp_path))
    assert found["recording"].endswith("call.mp3") and found["summary"] == "x"
    assert found["transcript"].endswith("transcript.txt")


def blocks(pattern, rate=16000, seconds=12):
    on, off = pattern
    t = np.arange(rate * seconds) / rate
    audio = (0.1 * np.sin(2 * np.pi * 425 * t) * (t % (on + off) < on)).astype(np.float32)
    return [audio[i:i + rate // 5] for i in range(0, len(audio), rate // 5)]


def test_busy_tone_is_not_ringback():
    for pattern, expected in (((0.4, 0.4), True), ((0.6, 0.6), True), ((1.0, 4.0), False), ((2.0, 4.0), False)):
        detector = BusyDetector()
        assert any([detector.feed(b, 16000) for b in blocks(pattern)]) is expected, pattern


def test_voicemail_phrases():
    assert is_voicemail("Оставьте сообщение после сигнала")
    assert is_voicemail("Please leave a message after the tone.")
    assert not is_voicemail("Да, есть время на девятнадцать тридцать.")


def test_agent_script_runs_the_installed_package_with_events(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/tmp/a b")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-key")
    script = unattended.agent_script("ownline-x", tmp_path, tmp_path / "t.toml", None, [])
    assert "-m ownline agent" in script and "--events" in script and "--monitor" not in script
    assert "secret-key" not in script                      # it goes through a private file the script deletes
    env = tmp_path / "env.sh"
    assert env.stat().st_mode & 0o777 == 0o600 and f"rm -f {env}" in script
    text = env.read_text()
    assert "export CLAUDE_CONFIG_DIR='/tmp/a b'" in text and "secret-key" in text and "export OWNLINE_MODELS=" in text
