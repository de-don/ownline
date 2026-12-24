"""Local speech: Parakeet TDT v3 in, Kokoro (en) or Silero (ru) out."""
import asyncio
import os
import re
import subprocess
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import MODELS
from .language import phrase_language

SILERO_MODEL = Path(os.environ.get("OWNLINE_SILERO_MODEL", MODELS / "v5_6_ru.pt")).expanduser()

STT_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"
KOKORO_MODEL = "mlx-community/Kokoro-82M-bf16"
VOICES = {"en": "am_michael", "ru": "eugene"}
TTS_RATE = 24000
STT_RATE = 16000

# Parakeet v3 picks the language by itself and has no switch for it. Two things hold it to Russian and English:
# letters of other alphabets (Polish, Ukrainian, German ...) can not be decoded at all, and a result without a single
# Cyrillic letter is decoded again after a spoken English sentence, which makes the model go on in English.
_OTHER_LETTER = re.compile(r"(?![A-Za-zА-Яа-яЁё])[^\W\d_]")
_PRIMER = "Hello, yes, I speak English. Go ahead, please."
# A short Russian word on a phone line often comes out in Latin letters ("Da", "Yeah") and the English primer then
# loses it. In a Russian call a short clip is first decoded after a spoken Russian sentence instead.
_PRIMER_RU = "Алло, да, я вас слушаю. Говорите."
SHORT_SECS = 2.5                   # the segment holds about a second of audio from before the speech
UNCLEAR = "(unintelligible)"       # there was speech, but neither Russian nor English could be made of it

# MLX streams belong to the thread that made them: everything that uses MLX runs on this one thread.
_mlx = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
_torch = ThreadPoolExecutor(max_workers=1, thread_name_prefix="silero")


async def on_mlx(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(_mlx, fn, *args)


class Parakeet:
    def __init__(self) -> None:
        self._model = None
        self.language = "ru"           # spoken in the call right now; follows a switch

    def _load(self) -> None:
        from parakeet_mlx import from_pretrained

        self._model = from_pretrained(STT_MODEL)
        self._restrict()
        self._primer = spoken_primer("Samantha", _PRIMER)
        self._primer_ru = spoken_primer("Milena", _PRIMER_RU)
        self._run(np.zeros(STT_RATE, dtype=np.float32))

    def _restrict(self) -> None:
        """A huge negative bias on the last layer of the joint network: those tokens never win."""
        import mlx.core as mx

        last, vocabulary = self._model.joint.joint_net[-1], self._model.vocabulary
        bias = np.array(last.bias.astype(mx.float32))
        for i, token in enumerate(vocabulary):
            if token == "<unk>" or token.startswith("<|") or _OTHER_LETTER.search(token):
                bias[i] = -1e9
        last.bias = mx.array(bias).astype(last.bias.dtype)

    def _decode(self, audio: np.ndarray):
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        return self._model.generate(get_logmel(mx.array(audio), self._model.preprocessor_config))[0]

    def _after(self, primer: np.ndarray, audio: np.ndarray) -> str:
        """What `audio` says when decoded after the primer, without the primer's own words."""
        result = self._decode(np.concatenate([primer, audio]))
        start = (len(primer) - STT_RATE // 4) / STT_RATE     # half of the pause after the primer
        text = "".join(t.text for s in result.sentences for t in s.tokens if t.start >= start)
        return text.lstrip(" .,!?").strip()

    def _run(self, audio: np.ndarray) -> str:
        """Never empty for audio that was taken for speech: then it is UNCLEAR."""
        text = self._decode(audio).text.strip()
        if re.search("[А-Яа-яЁё]", text):
            return text
        # a full English phrase needs no Russian re-decode, which could garble it and hide a switch of language
        if (self.language == "ru" and len(audio) <= SHORT_SECS * STT_RATE and text.strip(" .!?,").lower() != "yes"
                and phrase_language(text) != "en"):
            russian = self._after(self._primer_ru, audio)
            if russian.strip(" .!").lower() in ("я", "яс") and text.lower().startswith("ye"):
                return "Yes."                       # an English "yes" heard through the Russian sentence
            if re.search("[А-Яа-яЁё]", russian):
                return russian
        if re.search("[A-Za-z]", text):
            text = self._after(self._primer, audio)
        if self.language == "ru" and text.strip(" .!?,").lower() == "english":
            return UNCLEAR                  # noise: the model only carried on the primer's own words
        return text if any(c.isalnum() for c in text) else UNCLEAR

    async def load(self) -> None:
        await on_mlx(self._load)

    async def transcribe(self, audio: np.ndarray) -> str:
        """`audio`: mono float32 at 16 kHz."""
        return await on_mlx(self._run, audio)


def spoken_primer(voice: str, sentence: str) -> np.ndarray:
    """A sentence put before unclear audio, from a system voice, with half a second of pause."""
    with tempfile.TemporaryDirectory() as directory:
        path = f"{directory}/primer.wav"
        subprocess.run(["/usr/bin/say", "-v", voice, "-o", path, "--data-format=LEI16@16000", sentence], check=True)
        with wave.open(path) as w:
            audio = from_pcm16(w.readframes(w.getnframes()))
    return np.concatenate([audio, np.zeros(STT_RATE // 2, np.float32)])


def _number_words(match: re.Match) -> str:
    from num2words import num2words

    hours, minutes, number = match.group(1), match.group(2), match.group(3)
    if number is not None:
        return num2words(int(number), lang="ru") if len(number) < 7 else " ".join(num2words(int(d), lang="ru") for d in number)
    words = num2words(int(hours), lang="ru")
    return words if minutes == "00" else f"{words} {num2words(int(minutes), lang='ru')}"


def speakable(text: str, language: str) -> str:
    """Drop what must not be read aloud; Silero cannot read digits at all."""
    text = re.sub(r"https?://\S+|[*_`#>\[\]]", "", text).strip()
    if language == "ru":
        text = re.sub(r"(\d{1,2}):(\d{2})|(\d+)", _number_words, text)
    return text


def trim_lead(audio: np.ndarray) -> np.ndarray:
    """Cut the silence a model puts before the first sound (~0.2 s for Kokoro): it is pure delay on a call."""
    loud = np.nonzero(np.abs(audio) > 0.01)[0]
    return audio[max(0, loud[0] - TTS_RATE // 50):] if len(loud) else audio


class Voice:
    """Text to mono float32 audio at 24 kHz."""

    def __init__(self, language: str, voice: str | None = None) -> None:
        self.language, self.voice = language, voice or VOICES[language]
        self._model = None

    def _load(self) -> None:
        if self.language == "en":
            from mlx_audio.tts.utils import load_model

            self._model = load_model(KOKORO_MODEL)
        else:
            import torch

            if not SILERO_MODEL.exists():
                raise FileNotFoundError(f"no Russian voice at {SILERO_MODEL}: run scripts/download_models.py --ru "
                                        "(Silero weights are licensed for non-commercial use)")
            self._model = torch.package.PackageImporter(SILERO_MODEL).load_pickle("tts_models", "model")
            self._model.to(torch.device("cpu"))
        self._run("Hello, this is a test." if self.language == "en" else "Здравствуйте, это проверка.")

    def _run(self, text: str) -> np.ndarray:
        return trim_lead(self._synthesise(text))

    def _synthesise(self, text: str) -> np.ndarray:
        text = speakable(text, self.language)
        if not re.search(r"\w", text):
            return np.zeros(0, dtype=np.float32)
        if self.language == "en":
            parts = [np.asarray(r.audio, dtype=np.float32).reshape(-1)
                     for r in self._model.generate(text=text, voice=self.voice, lang_code="a")]
            return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        try:
            return self._model.apply_tts(text=text, speaker=self.voice, sample_rate=TTS_RATE).numpy().astype(np.float32)
        except ValueError:  # Silero rejects text with nothing it can pronounce, e.g. Latin only
            return np.zeros(0, dtype=np.float32)

    @property
    def _pool(self) -> ThreadPoolExecutor:
        return _mlx if self.language == "en" else _torch

    async def load(self) -> None:
        await asyncio.get_running_loop().run_in_executor(self._pool, self._load)

    async def synth(self, text: str) -> np.ndarray:
        return await asyncio.get_running_loop().run_in_executor(self._pool, self._run, text)


def to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def from_pcm16(audio: bytes) -> np.ndarray:
    return np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768
