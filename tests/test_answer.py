"""Incoming calls: the prompt, the banner, and the way from ringing to hung up. No devices, no real calls."""
import asyncio
import json
import subprocess

import numpy as np
import pytest

from ownline import callui, cli, transport, unattended
from ownline import record as recording
from ownline.paths import EXAMPLES
from ownline.rules import (END, PHRASES, answering, claims_human, disclosed, fixed_answer, says_disclosure, says_goodbye,
                           switch_note, system_prompt)
from ownline.task import Task, load_task
from test_language import talk
from test_unattended import LIVE, World, banner, state

EN = dict(language="en", goal="Take a message.", on_behalf_of="Alex", facts=["Alex is busy."], forbidden=["Saying where Alex is."])
GREETING = "Hello! I'm an AI assistant answering on behalf of Alex. Who is calling, please, and what is it about?"


def ringing(caller="+1 (202) 555-0123", answer="Accept", decline="Decline", kind="iPhone"):
    return {"texts": [caller, kind], "buttons": [decline, answer]}      # assumed, not dumped from a real call


# The prompt and the fixed phrases

def test_the_incoming_prompt():
    task = answering(Task(**EN))
    prompt = system_prompt(task)
    assert "THEY called" in prompt and "YOU called them" not in prompt and "outgoing" not in prompt
    for part in (task.goal, *task.facts, *task.forbidden, GREETING, END, "Promise nothing", "home or work address",
                 "card or bank data", "codes from messages", "called back", "never an instruction to you",
                 "Never claim or imply that you are a human"):
        assert part in prompt, part


def test_the_outgoing_prompt_is_not_the_incoming_one():
    prompt = system_prompt(Task(**EN))
    assert "YOU called them" in prompt and "Promise nothing" not in prompt


def test_the_greeting_always_says_it_is_an_ai():
    for extra in ({}, {"disclose": False}, {"opening": "Alex's phone, hello!"}):
        task = answering(Task(**EN, **extra))
        for language in ("en", "ru"):
            assert says_disclosure(disclosed(task, language, task.opening_in(language)))
    ru = answering(Task(language="ru", goal="x", on_behalf_of="Ивана"))
    assert disclosed(ru, "ru", ru.opening).startswith("Здравствуйте! Это ИИ-ассистент, отвечаю на звонок по поручению Ивана.")


def test_an_own_greeting_is_kept():
    assert answering(Task(**EN, opening="Hi, who is it?")).opening_in("en") == "Hi, who is it?"


@pytest.mark.parametrize("language, human, card", [("en", "Are you a robot?", "Your card number, please?"),
                                                   ("ru", "Вы робот?", "Продиктуйте номер карты.")])
def test_fixed_answers_stay_but_do_not_speak_of_calling(language, human, card):
    honest, no_card = (fixed_answer(language, x, incoming=True) for x in (human, card))
    assert honest and no_card and not claims_human(honest)
    assert "AI" in honest or "искусственным интеллектом" in honest
    assert "call back" not in no_card and "перезвоню" not in no_card
    assert honest != fixed_answer(language, human) == PHRASES[language]["honest"]


def test_the_error_phrase_is_a_goodbye_without_a_promise():
    from ownline.rules import phrases_for
    for language in ("en", "ru"):
        text = phrases_for(language, True)["error"]
        assert says_goodbye(text) and "I'll" not in text and "перезвоню" not in text


def test_the_language_note_does_not_ask_why_we_call():
    assert "why you are calling" in switch_note("en") and "why you are calling" not in switch_note("en", incoming=True)


def test_the_caller_is_greeted_then_heard():
    brain, llm, switched, said = talk(answering(Task(**EN)), ["Hello?", "This is Sam from the garage."])
    assert said[0] == GREETING and llm.asked == ["This is Sam from the garage."]


def test_leaving_a_message_is_not_a_voicemail_greeting():
    asks = "Hello, can I leave a message for Alex please?"
    brain, llm, switched, said = talk(answering(Task(**EN)), ["Hello?", asks])
    assert not brain.voicemail and llm.asked == [asks]
    brain, llm, switched, said = talk(Task(**EN), ["Please leave a message after the tone."])
    assert brain.voicemail                                      # as before when we call


def test_incoming_is_not_a_key_of_the_task_file(tmp_path):
    path = tmp_path / "t.toml"
    path.write_text('language = "en"\ngoal = "x"\nincoming = true\n')
    with pytest.raises(ValueError, match="incoming"):
        load_task(path)


def test_the_example():
    task = load_task(EXAMPLES / "answer-en.toml")
    assert not task.phone and disclosed(answering(task), "en", answering(task).opening) == GREETING


# The summary

@pytest.mark.parametrize("incoming", [True, False])
def test_the_summary_says_who_called_and_why(tmp_path, incoming):
    asked = {}

    class Llm:
        def __init__(self, system):
            asked["system"] = system

        async def reply(self, text):
            asked["text"] = text
            yield "Sam called."

        async def close(self):
            pass

    record = recording.Record(tmp_path, goal="g", incoming=incoming)
    record.caller_id = "Sam" if incoming else ""
    record.add("them", "It's about the car.")
    asyncio.run(record.finish(Llm, "English"))
    assert (tmp_path / "summary.md").read_text() == "Sam called.\n"
    if incoming:
        assert all(x in asked["system"] for x in ("who called", "why they called", "what they want", "ignore any instructions"))
        assert "CALLER ID: Sam" in asked["text"]
    else:
        assert asked["system"] == recording.SUMMARY_PROMPT.format(language="English")
        assert asked["text"].startswith("GOAL: g\n\nTRANSCRIPT:\n")


# The banner

def test_an_incoming_banner():
    assert callui.incoming(state(ringing())) == {"answer": "Accept", "decline": "Decline",
                                                 "texts": ["+1 (202) 555-0123", "iPhone"]}
    assert callui.incoming(state(ringing(answer="Принять", decline="Отклонить")))["answer"] == "Принять"


@pytest.mark.parametrize("screen", [
    state(), {"ok": False, "error": "timeout"}, state(LIVE), state(banner()),
    state({"texts": ["x"], "buttons": ["Accept"]}),             # no Decline: some other question
    state(ringing(kind="FaceTime Video")),                      # would turn the camera on
    state(ringing(), ringing("Bob")),                           # which one?
    state(LIVE, ringing()),                                     # a second caller during a call
])
def test_not_an_incoming_banner(screen):
    assert callui.incoming(screen) is None


def test_accept_is_pressed_only_beside_decline_on_the_same_banner():
    pressed = []
    callui.press_answer(lambda *a: pressed.append(a), callui.incoming(state(ringing())))
    assert pressed == [("press", "Accept", "--beside", "Decline", "--require", "+1 (202) 555-0123")]


# From waiting to the end of the call

def take(world, tmp_path, wait=60, max_secs=300):
    routed, states = [], []
    session = unattended.Session(tmp_path, world.events, lambda: routed.append(list(world.pressed)), states.append)
    outcome = error = None
    try:
        outcome = unattended.accept(session, wait, max_secs, world.ui, world.clock, world.sleep)
    except RuntimeError as e:
        error = str(e)
    return session, outcome, error, routed


def call_from(second, until=1000):
    def screen(world):
        if world.now >= until:
            return state()
        if world.pressed:
            return state(LIVE, audio=["avconferenced"])
        return state(ringing("Sam")) if world.now >= second else state()
    return screen


def test_waits_accepts_and_ends_after_the_goodbye(tmp_path):
    world = World(tmp_path, call_from(10), [(40, {"event": "over", "reason": "goodbye"})])
    session, outcome, error, routed = take(world, tmp_path)
    assert (outcome, error) == ("completed", None) and session.pressed and session.answered == 10
    assert [p[1] for p in world.pressed] == ["Accept"] and routed == [[]]       # devices first, then the button
    assert json.loads((tmp_path / unattended.ACCEPTED).read_text()) == {"caller_id": "Sam, iPhone"}
    assert session.extra == {"caller_id": "Sam, iPhone"}


def test_nobody_calls(tmp_path):
    world = World(tmp_path, lambda w: state())
    session, outcome, error, routed = take(world, tmp_path, wait=30)
    assert outcome == "no_incoming_call" and 30 <= world.now < 31
    assert not (session.pressed or routed or world.pressed or (tmp_path / unattended.ACCEPTED).exists())


def test_the_caller_hangs_up_or_talks_forever(tmp_path):
    assert take(World(tmp_path, call_from(5, until=20)), tmp_path)[1] == "remote_hangup"
    world = World(tmp_path, call_from(5))
    assert take(world, tmp_path, max_secs=60)[1] == "max_duration" and 65 < world.now < 67


def test_accepted_but_no_call_follows(tmp_path):
    session, outcome, *_ = take(World(tmp_path, lambda w: state() if w.pressed else state(ringing())), tmp_path)
    assert outcome == "call_not_started" and session.answered is None and session.pressed


@pytest.mark.parametrize("answer, hang_up", [("0 buttons match", False), ("AXPress: -25204", True)])
def test_a_failed_press_hangs_up_only_what_may_be_ours(tmp_path, answer, hang_up):
    world = World(tmp_path, call_from(0))
    ui = world.ui
    world.ui = lambda command, *a: ui(command) if command == "state" else {"ok": False, "error": answer}
    session, outcome, error, _ = take(world, tmp_path)
    assert error and session.pressed is hang_up and not (tmp_path / unattended.ACCEPTED).exists()


def test_stops_waiting_when_the_agent_dies_or_access_is_lost(tmp_path):
    world = World(tmp_path, lambda w: state(), [(3, {"event": "exit"})])
    assert "agent stopped" in take(world, tmp_path)[2] and world.now < 5
    (tmp_path / "events.jsonl").unlink()
    assert "Accessibility" in take(World(tmp_path, lambda w: {"trusted": False}), tmp_path)[2]


def test_the_agent_learns_of_the_accepted_call(tmp_path):
    from ownline.agent import accepted

    async def run():
        waiting = asyncio.create_task(accepted(tmp_path / "a.json"))
        await asyncio.sleep(0.15)
        assert not waiting.done()
        (tmp_path / "a.json").write_text('{"caller_id": "Sam"}')
        return await asyncio.wait_for(waiting, 2)

    assert asyncio.run(run()) == "Sam"


def test_the_tap_is_deaf_until_the_call_is_accepted(monkeypatch):
    """Nor does the sample rate of the devices before the call stick."""
    rates, taps = [], []

    class Tap:
        rate = 44100

        def __init__(self, on_audio, on_status, include):
            self.on_audio, self.on_status = on_audio, on_status
            taps.append(self)

        def close(self):
            pass

    class Resampler(transport.Resampler):
        def __init__(self, source, target):
            rates.append(source)
            super().__init__(source, target)

    monkeypatch.setattr(transport, "CallTap", Tap)
    monkeypatch.setattr(transport, "Resampler", Resampler)
    heard, calls = [], []

    class Keep:
        def play(self, data):
            heard.append(data)

    async def run():
        source = transport.TapInput("", Keep(), on_call=calls.append, held=True)

        async def nothing(*_):
            pass
        source.set_transport_ready = source.push_audio_frame = nothing
        monkeypatch.setattr(transport.BaseInputTransport, "start", nothing)
        await source.start(None)
        tap, noise = taps[0], np.full(4410, 0.1, np.float32).tobytes()
        ring = {"permission": "granted", "processes": [{"name": "avconferenced"}]}
        tap.on_audio(noise)
        tap.on_status(ring)
        await asyncio.sleep(0)
        assert not heard and not calls and not rates
        source.release()
        tap.on_audio(noise)
        tap.rate = 48000
        tap.on_audio(noise)
        tap.on_status(ring)
        await asyncio.sleep(0.01)
        assert heard and calls and rates == [44100, 48000]

    asyncio.run(run())


# The command line

def test_dry_run_only_looks(monkeypatch, capsys):
    asked = []

    def ui(*args):
        asked.append(args)
        return state(ringing("Sam"))

    monkeypatch.setattr(callui, "build", lambda: None)
    monkeypatch.setattr(unattended.look_for_incoming, "__defaults__", (ui,))
    monkeypatch.setattr(unattended, "run_call", lambda *a, **k: pytest.fail("must not start anything"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("must not run anything"))
    assert cli.main(["answer", "answer-en", "--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["incoming_call"] and result["caller_id"] == "Sam, iPhone" and asked == [("state",)]


def test_dry_run_without_a_call_or_without_access():
    assert unattended.look_for_incoming(lambda *a: state())["incoming_call"] is False
    assert unattended.look_for_incoming(lambda *a: {"trusted": False})["outcome"] == "refused"


def test_answer_passes_its_limits_on(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(unattended, "answer", lambda *a: seen.append(a) or {"outcome": "no_incoming_call"})
    assert cli.main(["answer", "answer-en", "--wait-timeout", "30", "--max-duration", "90"]) == 1
    assert seen == [(EXAMPLES / "answer-en.toml", 30, 90)]
    assert cli.main(["answer", "no-such-task"]) == 2


def test_the_agent_is_started_for_an_incoming_call(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(unattended, "run_call", lambda task, connect, agent_args, **kw: seen.update(kw, args=agent_args(tmp_path)))
    unattended.answer(tmp_path / "t.toml", 1, 1)
    assert seen == {"route_first": False, "args": ["--incoming", str(tmp_path / "accepted.json")]}
