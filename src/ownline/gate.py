"""A loudness gate in front of the VAD, so that background noise is not taken for the other side speaking.

Silero alone is sure that murmur and clatter are speech (confidence 0.8-0.99 on a recorded noisy line). On the phone
the difference is loudness: words reached -31 ... -47 dBFS there, the noise stayed mostly under -50. The gate follows
the caller's own speech level and the noise that turned out to be nothing."""
import numpy as np
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADState

MIN_DB = -55.0           # nothing quieter is ever speech
BELOW_SPEECH_DB = 18.0   # how far under the caller's words the gate sits
MAX_DB = -45.0           # ... but a loud first word must not shut out a quieter voice
BOT_EXTRA_DB = 5.0       # while we speak, it takes more to cut us off
NOISE_EXTRA_DB = 3.0     # over the last noise that the VAD let through
UNCLEAR_DB = -45.0       # "please repeat" only for something this loud ...
UNCLEAR_BELOW_DB = 12.0  # ... or this close to the caller's words,
UNCLEAR_SECS = 0.25      # for at least this long
HOLD_DB = 6.0            # once a word has started, its quieter parts may go this far under the gate
FRAME = 512              # 32 ms at 16 kHz


def frame_db(pcm: np.ndarray) -> np.ndarray:
    frames = pcm[:len(pcm) // FRAME * FRAME].reshape(-1, FRAME).astype(np.float32) / 32768
    return 10 * np.log10((frames ** 2).mean(axis=1) + 1e-14)


class Gate:
    def __init__(self) -> None:
        self.speech: float | None = None    # dBFS of the caller's words
        self.noise: float | None = None     # dBFS of the last thing that was not words
        self.bot_speaking = False

    @property
    def threshold(self) -> float:
        level = MIN_DB
        if self.speech is not None:
            level = max(level, min(self.speech - BELOW_SPEECH_DB, MAX_DB))
        if self.noise is not None:          # never closer than 8 dB to their words
            cap = self.speech - 8 if self.speech is not None else UNCLEAR_DB
            level = max(level, min(self.noise + NOISE_EXTRA_DB, cap))
        return level + (BOT_EXTRA_DB if self.bot_speaking else 0)

    def segment(self, pcm: np.ndarray, understood: bool) -> bool:
        """Learn from a transcribed segment (int16, 16 kHz). False: noise, to be ignored without a word."""
        db = np.sort(frame_db(pcm))
        if not len(db):
            return understood
        level = float(db[-min(5, len(db))])     # what its loudest 160 ms reach
        if understood:
            self.speech = level if self.speech is None else (self.speech + level) / 2
            return True
        needed = UNCLEAR_DB if self.speech is None else min(UNCLEAR_DB, self.speech - UNCLEAR_BELOW_DB)
        if (db > needed).sum() * FRAME / 16000 >= UNCLEAR_SECS:
            return True
        self.noise = level
        return False


class GatedSilero(SileroVADAnalyzer):
    def __init__(self, gate: Gate, **kwargs) -> None:
        super().__init__(**kwargs)
        self.gate = gate

    def voice_confidence(self, buffer) -> float:
        confidence = super().voice_confidence(buffer)      # always run: the model keeps state
        db = frame_db(np.frombuffer(buffer, np.int16))
        held = HOLD_DB if self._vad_state in (VADState.SPEAKING, VADState.STOPPING) else 0.0
        return confidence if len(db) and db[0] >= self.gate.threshold - held else 0.0
