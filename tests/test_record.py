"""The recording of a call: both sides on one timeline, the quiet side made audible."""
import numpy as np
import pytest

from ownline import record
from ownline.record import MIX_RATE, Track, mix_call, first_sound, save_recording, trim_start


def tone(rate, secs, amplitude):
    return (amplitude * 32767 * np.sin(2 * np.pi * 440 * np.arange(int(rate * secs)) / rate)).astype(np.int16).tobytes()


def feed(track, at, secs, amplitude):
    """20 ms chunks heard from `at` seconds after the start of the call."""
    for i in range(round(secs * 50)):
        track.add(tone(track.rate, 0.02, amplitude), now=track.start + at + (i + 1) * 0.02)


def db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)


def test_gaps_are_padded_and_jitter_is_not():
    track = Track(16000, 100.0)
    feed(track, 2.0, 1.0, 0.1)
    track.add(tone(16000, 0.02, 0.1), now=103.15)       # 130 ms late: still contiguous
    assert len(track.samples()) == 16000 * 3 + 320
    feed(track, 5.0, 1.0, 0.1)
    audio = track.samples()
    assert len(audio) == 16000 * 6
    assert not audio[:32000].any() and not audio[16000 * 4:16000 * 5].any() and audio[16000 * 5:].any()


def test_both_sides_are_in_place_and_equally_loud():
    agent, them = Track(24000, 0.0), Track(16000, 0.0)
    feed(agent, 0.0, 1.0, 0.3)
    feed(them, 2.0, 1.0, 0.015)                          # about -40 dBFS, as on the real call
    mixed = mix_call([agent, them])
    assert len(mixed) == MIX_RATE * 3
    first, gap, last = mixed[:MIX_RATE], mixed[MIX_RATE:MIX_RATE * 2], mixed[MIX_RATE * 2:]
    assert abs(db(first) - record.LEVEL_DB) < 1 and abs(db(last) - record.LEVEL_DB) < 1
    assert not gap.any()


def test_silence_and_an_empty_side():
    them = Track(16000, 0.0)
    them.add(bytes(32000), now=1.0)
    mixed = mix_call([Track(24000, 0.0), them])
    assert len(mixed) == MIX_RATE and not mixed.any()


@pytest.mark.skipif(not record.FFMPEG, reason="no ffmpeg")
def test_files_are_written(tmp_path):
    agent, them = Track(24000, 0.0), Track(16000, 0.0)
    feed(agent, 0.0, 0.5, 0.3)
    feed(them, 1.0, 0.5, 0.02)
    save_recording(tmp_path, agent, them)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["call.mp3", "them.wav", "uplink.wav"]


def test_dialling_is_cut_off_both_sides_alike():
    agent, them = Track(24000, 0.0), Track(16000, 0.0)
    ring = (3000 * np.sin(2 * np.pi * 425 * np.arange(16000) / 16000)).astype(np.int16).tobytes()
    them.add(ring, now=4.0)                              # ringback from 3 to 4 s
    noise = (np.random.default_rng(1).normal(0, 0.05, 16000) * 32767).astype(np.int16).tobytes()
    them.add(noise, now=9.0)                             # they speak from 8 to 9 s
    feed(agent, 10.0, 1.0, 0.3)
    assert abs(first_sound(them) - 8.0) < 0.15
    trim_start([agent, them])
    assert abs(len(them.samples()) / 16000 - 2.0) < 0.15
    assert abs(len(agent.samples()) / 24000 - 4.0) < 0.15       # 7..11 s
    assert abs(np.nonzero(agent.samples())[0][0] / 24000 - 3.0) < 0.15
