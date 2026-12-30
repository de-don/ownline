"""The incoming call card that Accessibility shows as an empty element: read from a picture, clicked only when certain.
Nothing here captures the screen or moves the mouse."""
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from ownline import callui, unattended
from test_answer import ringing, take
from test_unattended import LIVE, World, state

REAL = Path(__file__).parent / "data" / "incoming-card.png"     # macOS 15.7, with an invented number painted in
GREEN, RED = (43, 209, 66), (255, 60, 51)
ACCEPT, DECLINE = (560, 40, 700, 80), (560, 96, 700, 136)       # left, top, right, bottom

EMPTY = {"app": "com.apple.notificationcenterui", "texts": ["iOSContentGroup"], "buttons": [], "card": [1543, 39, 378, 96]}
SEEN = {"ok": True, "caller": "Sam", "kind": "from your iPhone", "image": [756, 192], "accept": [558, 42, 140, 40],
        "decline": [558, 94, 140, 40]}


# Reading the picture, by the real helper

@pytest.fixture(scope="module")
def read():
    if not shutil.which("swiftc"):
        pytest.skip("no swiftc")
    callui.build()
    return lambda path: callui.run("read-card", str(path))


def draw(path, title="Sam Example", subtitle="from your iPhone", boxes=((ACCEPT, GREEN), (DECLINE, RED)), scale=1.0):
    image = Image.new("RGB", (756, 192), (45, 48, 46))
    pen = ImageDraw.Draw(image)
    for y, text in ((58, title), (92, subtitle)):
        pen.text((148, y), text, font=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26), fill=(235, 235, 235))
    for box, colour in boxes:
        pen.rounded_rectangle(box, 12, fill=colour)
        x, y = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        pen.rectangle((x - 12, y - 4, x + 12, y + 4), fill="white")
    image.resize((round(756 * scale), round(192 * scale))).save(path)
    return path


def inside(box, target):
    x, y = box[0] + box[2] / 2, box[1] + box[3] / 2
    return target[0] < x < target[2] and target[1] < y < target[3]


def test_the_real_card(read):
    seen = read(REAL)
    assert seen["ok"] and seen["caller"] == "(202) 555-0123" and seen["kind"] == "from your iPhone"
    assert inside(seen["accept"], (558, 42, 698, 82)) and inside(seen["decline"], (558, 94, 698, 134))


def test_the_real_card_on_a_screen_that_is_not_retina(read, tmp_path):
    with Image.open(REAL) as image:
        image.resize((378, 96)).save(tmp_path / "small.png")
    seen = read(tmp_path / "small.png")
    assert seen["ok"] and "555" in seen["caller"] and inside(seen["accept"], (279, 21, 349, 41))


def test_a_drawn_card_wherever_its_buttons_are(read, tmp_path):
    seen = read(draw(tmp_path / "a.png"))
    assert seen["ok"] and seen["caller"] == "Sam Example" and inside(seen["accept"], ACCEPT)
    moved = (440, 20, 540, 70), (440, 90, 540, 140)
    seen = read(draw(tmp_path / "b.png", boxes=((moved[0], GREEN), (moved[1], RED))))
    assert seen["ok"] and inside(seen["accept"], moved[0]) and inside(seen["decline"], moved[1])


@pytest.mark.parametrize("card, error", [
    (dict(subtitle="FaceTime Video"), "FaceTime"),
    (dict(subtitle="FaceTime from your iPhone"), "FaceTime"),
    (dict(subtitle="wants to connect"), "iPhone"),
    (dict(title=""), "no caller"),
    (dict(boxes=()), "0 pairs"),
    (dict(boxes=((ACCEPT, GREEN),)), "0 pairs"),
    (dict(boxes=((DECLINE, RED),)), "0 pairs"),
    (dict(boxes=((ACCEPT, RED), (DECLINE, GREEN))), "0 pairs"),                         # red above green
    (dict(boxes=(((400, 60, 540, 100), GREEN), ((560, 60, 700, 100), RED))), "0 pairs"),    # side by side
    (dict(boxes=(((560, 40, 570, 50), GREEN), (DECLINE, RED))), "0 pairs"),             # a green dot
    (dict(boxes=((ACCEPT, (128, 128, 128)), (DECLINE, RED))), "0 pairs"),
    (dict(boxes=((ACCEPT, GREEN), (DECLINE, RED), ((400, 40, 540, 80), GREEN), ((400, 96, 540, 136), RED))), "2 pairs"),
])
def test_anything_else_is_refused(read, tmp_path, card, error):
    seen = read(draw(tmp_path / "x.png", **card))
    assert seen["ok"] is False and error in seen["error"]


def test_click_card_needs_a_caller(read):
    assert callui.run("click-card")["ok"] is False      # only the usage: it never gets to the screen


# What is done with it

def screen(*windows, allowed=True):
    return {**state(*windows), "screen_recording": allowed}


def helper(answer, asked):
    return lambda *args: asked.append(args) or answer


def test_the_buttons_of_accessibility_come_first():
    banner = callui.find_incoming(lambda *a: pytest.fail("no picture needed"), screen(ringing("Sam"), allowed=False))
    assert banner["answer"] == "Accept" and "card" not in banner


@pytest.mark.parametrize("windows", [(), (LIVE,), (EMPTY, EMPTY), (EMPTY, LIVE), ({"texts": [], "buttons": []},),
                                     ({**EMPTY, "buttons": ["Call", "Cancel"]},)])
def test_no_picture_without_one_empty_card(windows):
    assert callui.find_incoming(lambda *a: pytest.fail("must not look"), screen(*windows)) is None


def test_an_empty_card_is_read_then_clicked():
    asked = []
    banner = callui.find_incoming(helper(SEEN, asked), screen(EMPTY))
    assert banner["texts"] == ["Sam", "from your iPhone"]
    callui.press_answer(helper({"ok": True}, asked), banner)
    assert asked == [("read-card",), ("click-card", "--require", "Sam")]


class CardWorld(World):
    """An empty card from second 5 on; `click` is the answer of the helper to the click."""

    def __init__(self, tmp_path, seen=SEEN, click=None, allowed=True, events=()):
        super().__init__(tmp_path, self.show, events)
        self.seen, self.click, self.allowed = seen, click or {"ok": True, "clicked": True}, allowed

    def show(self, _):
        if self.pressed:
            return state(LIVE, audio=["avconferenced"])
        return screen(*([EMPTY] if self.now >= 5 else []), allowed=self.allowed)

    def ui(self, command, *args):
        if command == "read-card":
            return dict(self.seen)
        answer = super().ui(command, *args)
        return self.click if command == "click-card" else answer


def test_a_call_accepted_by_its_picture(tmp_path):
    world = CardWorld(tmp_path, events=[(40, {"event": "over", "reason": "goodbye"})])
    session, outcome, error, routed = take(world, tmp_path)
    assert (outcome, error) == ("completed", None) and world.pressed == [("click-card", "--require", "Sam")]
    assert routed == [[]] and session.pressed
    assert json.loads((tmp_path / unattended.ACCEPTED).read_text()) == {"caller_id": "Sam, from your iPhone"}


def test_a_card_that_fails_a_check_is_never_clicked(tmp_path):
    world = CardWorld(tmp_path, seen={"ok": False, "error": "a FaceTime call, not an iPhone call"})
    recorded = []
    session = unattended.Session(tmp_path, world.events, lambda: pytest.fail("no call"), recorded.append)
    assert unattended.accept(session, 20, 300, world.ui, world.clock, world.sleep) == "no_incoming_call"
    assert not world.pressed and not session.pressed
    assert recorded[-1]["card_error"] == "a FaceTime call, not an iPhone call"      # to find out why afterwards


@pytest.mark.parametrize("click, hang_up", [({"ok": False, "clicked": False, "error": "the card moved"}, False),
                                            ({"ok": False, "error": "TimeoutExpired"}, True)])
def test_a_failed_click_hangs_up_only_what_may_be_ours(tmp_path, click, hang_up):
    session, outcome, error, _ = take(CardWorld(tmp_path, click=click), tmp_path)
    assert click["error"] in error and session.pressed is hang_up and not (tmp_path / unattended.ACCEPTED).exists()


def test_no_screen_recording_access_is_said_clearly(tmp_path, capsys):
    world = CardWorld(tmp_path, allowed=False)
    session, outcome, error, routed = take(world, tmp_path)
    assert "Screen Recording" in error and "System Settings" in error and not (world.pressed or routed or session.pressed)
    assert "Warning: no Screen Recording" in capsys.readouterr().err        # already before the call
    result = unattended.look_for_incoming(helper(screen(EMPTY, allowed=False), []))
    assert result["outcome"] == "refused" and "Screen Recording" in result["error"]


def test_dry_run_reports_what_it_recognised():
    answers = {"state": screen(EMPTY), "read-card": SEEN}
    result = unattended.look_for_incoming(lambda command: answers[command])
    assert result["incoming_call"] and result["caller_id"] == "Sam, from your iPhone" and result["card"] == SEEN
    answers = {"state": screen(EMPTY), "read-card": {"ok": False, "error": "no caller on the card"}}
    result = unattended.look_for_incoming(lambda command: answers[command])
    assert result["incoming_call"] is False and result["card_error"] == "no caller on the card"
