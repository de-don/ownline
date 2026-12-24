"""Noise is ignored, short words are not, and "please repeat" is said once."""
import numpy as np

from ownline.gate import Gate
from ownline.speech import UNCLEAR
from test_short_answers import heard, run


def tone(db, secs):
    return (np.full(int(secs * 16000), 10 ** (db / 20)) * 32767).astype(np.int16)


def test_quiet_unintelligible_sound_is_noise_and_raises_the_gate():
    gate = Gate()
    gate.segment(tone(-32, 0.3), True)
    before = gate.threshold
    assert not gate.segment(tone(-49, 1.0), False)
    assert before < gate.threshold <= -40


def test_loud_unintelligible_speech_is_reported():
    assert Gate().segment(tone(-35, 0.4), False)


def test_it_takes_more_to_interrupt_us():
    gate = Gate()
    quiet = gate.threshold
    gate.bot_speaking = True
    assert gate.threshold > quiet


def test_repeat_is_asked_once():
    assert run([heard(UNCLEAR), heard(UNCLEAR), heard(UNCLEAR)]).count("Извините, повторите, пожалуйста.") == 1
