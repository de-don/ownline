import pytest

from ownline import cli
from ownline.paths import EXAMPLES
from ownline.phone import normalise
from ownline.rules import (PHRASES, Marker, asks_for_card, asks_if_human, fixed_answer, has_card_number,
                             says_goodbye, system_prompt)
from ownline.speech import speakable
from ownline.task import Task, load_task
from ownline.transport import find_device


@pytest.mark.parametrize("text", [
    "Вы робот?", "Подождите. Вы робот.", "Вы человек?", "Это живой человек?", "Я с роботом разговариваю?",
    "Вы что, бот?", "Это автоответчик?", "Are you a robot?", "Sorry, are you a real person?",
    "Am I talking to a human?", "Is this a recording?"])
def test_asked_whether_human(text):
    assert asks_if_human(text)


@pytest.mark.parametrize("text", [
    "Вы человек, который звонил вчера?", "Как вас зовут?", "У нас работает один человек.", "На сколько человек столик?",
    "Are you booking for two people?", "Is this for Friday?"])
def test_not_asked_whether_human(text):
    assert not asks_if_human(text)


def test_card_requests_and_numbers():
    assert asks_for_card("Продиктуйте номер карты.") and asks_for_card("Can I have your card number?")
    assert not asks_for_card("Вы оплатите картой на месте?")
    assert has_card_number("4111 1111 1111 1111") and has_card_number("карта 4111111111111111")
    assert not has_card_number("+1 202 555-0123")


def test_fixed_answer_follows_the_language():
    task = Task(language="en", goal="x")
    assert fixed_answer(task.language, "Are you a bot?") == PHRASES["en"]["honest"]
    assert fixed_answer(task.language, "Friday is full.") is None


@pytest.mark.parametrize("cut", range(1, 12))
def test_end_marker_in_any_pieces(cut):
    text = "Bye. [END]"
    marker = Marker()
    assert marker.feed(text[:cut]) + marker.feed(text[cut:]) == "Bye. "
    assert marker.found


def test_end_needs_a_goodbye():
    assert says_goodbye("Спасибо, до свидания!") and says_goodbye("Thanks, goodbye.")
    assert not says_goodbye("Спасибо. Всё верно?") and not says_goodbye("")


def test_digits_are_spoken_as_russian_words():
    assert speakable("В 15:00", "ru") == "В пятнадцать"
    assert speakable("Нас 2", "ru") == "Нас два"
    assert speakable("At 7 **pm**", "en") == "At 7 pm"


def test_task_files_load_and_reach_the_prompt():
    for name in ("booking-ru", "booking-en"):
        task = load_task(EXAMPLES / f"{name}.toml")
        prompt = system_prompt(task)
        assert task.goal in prompt and all(f in prompt for f in task.facts + task.forbidden)


def test_bad_task(tmp_path):
    path = tmp_path / "t.toml"
    path.write_text('language = "de"\ngoal = "x"\n')
    with pytest.raises(ValueError):
        load_task(path)


def test_dial_accepts_full_numbers_only():
    assert normalise("+1 (202) 555-0123") == "+12025550123"
    for bad in ("112", "911", "+1202;555", "*100#", "call me"):
        with pytest.raises(ValueError):
            normalise(bad)


def test_dial_refuses_without_a_terminal(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("must not dial"))
    assert cli.main(["dial", "+12025550123"]) == 2


def test_device_lookup():
    devices = [{"name": "BlackHole 2ch", "max_input_channels": 2, "max_output_channels": 2},
               {"name": "BlackHole 16ch", "max_input_channels": 16, "max_output_channels": 16}]
    assert find_device("blackhole 2ch", "output", devices) == 0
    assert find_device("16ch", "input", devices) == 1
    with pytest.raises(SystemExit):
        find_device("BlackHole", "input", devices)
