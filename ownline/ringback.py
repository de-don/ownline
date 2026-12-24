"""What is done to the tapped audio: bring it to the STT rate, and notice a ringback tone (nobody picked up yet)."""
import numpy as np
from scipy.signal import firwin, lfilter

# 400/425/440/450 Hz and the US 440+480 Hz pair
_LOW, _HIGH = 380.0, 500.0


def is_ringback(samples: np.ndarray, rate: int, floor: float = 0.003, high: float = _HIGH) -> bool:
    """True when nearly all the energy of an audible block sits in the ringback band. Speech spreads wider."""
    if len(samples) < rate // 10 or np.sqrt(np.mean(samples ** 2)) < floor:
        return False
    power = np.abs(np.fft.rfft(samples * np.hanning(len(samples)))) ** 2
    hz = np.fft.rfftfreq(len(samples), 1 / rate)
    return bool(power[(hz >= _LOW) & (hz <= high)].sum() > 0.9 * power.sum())


# Before the answer the tap gives zeros (or under -95 dBFS); an answered line has noise at -30 ... -85 dBFS
_LIVE = 10 ** (-90 / 20)


class AnswerDetector:
    """Notices that the call was picked up: line sound that is not a ringback tone. An answered line may fall back to
    exact zeros between words, so a few live blocks within two seconds are enough; they need not be in a row."""

    def __init__(self) -> None:
        self._recent: list[bool] = []

    def feed(self, block: np.ndarray, rate: int) -> bool:
        """`block`: 200 ms. True once the last 2 s held 0.6 s of line sound."""
        live = bool(np.sqrt(np.mean(block ** 2)) > _LIVE)
        if live and is_ringback(block, rate, floor=_LIVE):
            self._recent.clear()          # still ringing; the tone's faint tail must not add up
            return False
        self._recent = [*self._recent, live][-10:]
        return sum(self._recent) >= 3


class BusyDetector:
    """A busy tone: short tones and short pauses in turn (about 0.5 s each). Ringback pauses for seconds."""

    def __init__(self) -> None:
        self._runs: list[list] = []          # [tone?, blocks], newest last

    def feed(self, block: np.ndarray, rate: int) -> bool:
        """`block`: 200 ms. True after about 4 s of the busy rhythm."""
        tone = is_ringback(block, rate, high=650.0)          # up to the US 480+620 Hz
        if not tone and np.sqrt(np.mean(block ** 2)) >= 0.003:
            self._runs.clear()               # some other sound
            return False
        if self._runs and self._runs[-1][0] == tone:
            self._runs[-1][1] += 1
        else:
            self._runs.append([tone, 1])
        if self._runs[-1][1] > 4:            # a second of tone or silence is not busy
            self._runs.clear()
        return sum(t for t, _ in self._runs) >= 4 and sum(n for _, n in self._runs) >= 20


class Resampler:
    """Block-by-block resampling to a lower rate: low-pass, then pick points; both keep their state."""

    def __init__(self, source: int, target: int) -> None:
        self._taps = firwin(97, 0.45 * target, fs=source)
        self._state = np.zeros(len(self._taps) - 1)
        self._step, self._next, self._last = source / target, 0.0, 0.0

    def feed(self, samples: np.ndarray) -> np.ndarray:
        if not len(samples):
            return samples
        filtered, self._state = lfilter(self._taps, 1.0, samples, zi=self._state)
        joined = np.concatenate([[self._last], filtered])       # index -1 is the last sample of the block before
        at = np.arange(self._next, len(filtered) - 1 + 1e-9, self._step)
        self._next = (at[-1] + self._step if len(at) else self._next) - len(filtered)
        self._last = filtered[-1]
        return np.interp(at + 1, np.arange(len(joined)), joined).astype(np.float32)
