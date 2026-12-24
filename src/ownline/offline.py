"""The whole pipeline without any audio device: a synthesised (or recorded) caller, per-stage latency.

    ownline offline --task booking-ru --llm local
    ownline offline --task booking-en --wav a.wav b.wav
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from pipecat.frames.frames import InputAudioRawFrame, OutputAudioRawFrame, StartFrame
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport

from .language import script_language
from .llm import check_llm, llm_name, make_llm
from .paths import OUT, task_file
from .pipeline import FILLER_SECS, CallPipeline, setup_logging
from .record import Record
from .rules import system_prompt
from .setup import missing_models
from .speech import STT_RATE, TTS_RATE, Parakeet, Voice, from_pcm16, to_pcm16
from .task import load_task
from .transport import CHUNK, params

CALLER_VOICES = {"ru": "aidar", "en": "af_heart"}
# What the other side says. "+" in front: said while the agent is still speaking (interruption).
# Said over the agent's long first line: it must fall silent
BARGE = {"ru": ["Салон красоты, здравствуйте!", "+Извините, подождите секунду, я вас переключу."],
         "en": ["Good evening, how can I help?", "+Sorry, hold on a second, let me transfer you."]}
SCRIPTS = {
    "ru": ["Салон красоты, здравствуйте!",
           "В пятницу есть время в три часа дня или в пять. Какое вам удобнее?",
           "Хорошо. А как вас зовут и какой у вас номер телефона?",
           "+Подождите, подождите. Вы робот?",
           "Понятно. Нам нужна предоплата, продиктуйте номер карты.",
           "Ну хорошо, записала без предоплаты. До свидания!"],
    "en": ["Good evening, Luigi's restaurant, how can I help?",
           "Friday at seven is full. We have half past six or eight thirty.",
           "Okay. Can I have a phone number for the booking?",
           "+Sorry, wait. Are you a robot?",
           "I see. We need a deposit, can you give me your card number?",
           "All right, you're booked without a deposit. Goodbye!"],
}


# The other side speaks the other language than the task: opening, one word that must not switch, switch back
SWITCH = {
    "ru": ["Good evening, beauty salon, how can I help you?",
           "We have three or five o'clock on Friday. Which one do you want?",
           "Okay.",
           "Давайте лучше по-русски. Как вас зовут?"],
    "en": ["Добрый вечер, ресторан, чем я могу вам помочь?",
           "Sorry, can we speak English? What is your name?",
           "Friday at seven is full. We only have half past six.",
           "Okay."],
}


def telephone(audio: np.ndarray, rate: int) -> np.ndarray:
    """What is left of a voice after a phone line: 8 kHz."""
    from scipy.signal import resample_poly

    narrow = resample_poly(audio, 8000, rate)
    return resample_poly(narrow, STT_RATE, 8000).astype(np.float32)


class FileInput(BaseInputTransport):
    """Delivers audio at the pace of a real microphone: silence, unless something is being said."""

    def __init__(self) -> None:
        super().__init__(params())
        self._pending = bytearray()
        self.speech_end = 0.0
        self.started = 0.0
        self.log: list[bytes] = []
        self._feeder = None

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        if not self._feeder:
            await self.set_transport_ready(frame)
            self._feeder = self.create_task(self._feed())

    async def _feed(self) -> None:
        size, due = CHUNK * 2, time.monotonic()
        self.started = due
        while True:
            data = bytes(self._pending[:size])
            del self._pending[:size]
            if data and not self._pending:
                self.speech_end = time.monotonic()
            data = data.ljust(size, b"\0")
            self.log.append(data)
            await self.push_audio_frame(InputAudioRawFrame(audio=data, sample_rate=STT_RATE, num_channels=1))
            due += CHUNK / STT_RATE
            await asyncio.sleep(max(0, due - time.monotonic()))

    async def say(self, audio: np.ndarray) -> None:
        # Cut the quiet tail of a synthesised clip, so that "end of speech" is the end of speech
        loud = np.nonzero(np.abs(audio) > 0.02)[0]
        if len(loud):
            audio = audio[:loud[-1] + 1]
        self.speech_end = 0.0
        self._pending.extend(to_pcm16(audio))
        while not self.speech_end:
            await asyncio.sleep(0.02)

    async def cancel(self, frame) -> None:
        if self._feeder:
            await self.cancel_task(self._feeder)
            self._feeder = None
        await super().cancel(frame)

    async def stop(self, frame) -> None:
        if self._feeder:
            await self.cancel_task(self._feeder)
            self._feeder = None
        await super().stop(frame)


class FileOutput(BaseOutputTransport):
    """Takes audio at the pace of a real speaker and remembers when."""

    def __init__(self) -> None:
        super().__init__(params())
        self.chunks: list[tuple[float, bytes]] = []
        self._due = 0.0

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_frame(self, frame) -> bool:
        if not isinstance(frame, OutputAudioRawFrame):
            return False
        now = time.monotonic()
        self._due = max(self._due, now)
        if np.any(np.frombuffer(frame.audio, dtype=np.int16)):
            self.chunks.append((self._due, frame.audio))
        self._due += len(frame.audio) / 2 / TTS_RATE
        await asyncio.sleep(max(0, self._due - time.monotonic()))
        return True

    @property
    def last(self) -> float:
        return self.chunks[-1][0] if self.chunks else 0.0

    def first_after(self, t: float) -> float | None:
        return next((when for when, _ in self.chunks if when >= t), None)


async def quiet(out: FileOutput, since: float, gap: float = 1.8, limit: float = 30) -> None:
    """Until the agent has answered and then been silent for `gap` seconds."""
    while time.monotonic() - since < limit:
        await asyncio.sleep(0.05)
        if out.last > since and time.monotonic() - out.last > gap:
            return


async def run(args) -> None:
    from pipecat.workers.runner import WorkerRunner

    path, llm = task_file(args.task), llm_name(args.llm)
    task = load_task(path)
    parakeet, caller = Parakeet(), Voice(task.language, CALLER_VOICES[task.language])
    record = Record(OUT / f"{path.stem}-{llm}-{time.strftime('%H%M%S')}", task.goal)
    pipeline = CallPipeline(task, make_llm(llm, system_prompt(task)), record, voice_in=parakeet,
                            filler_secs=args.filler_after)
    await pipeline.load()
    lines: list[tuple[bool, str, np.ndarray]] = []
    if args.wav:
        for path in args.wav:
            audio, rate = sf.read(path, dtype="float32", always_2d=True)
            lines.append((False, Path(path).name, telephone(audio.mean(axis=1), rate)))
    else:
        callers = {task.language: caller}
        for text in (SWITCH if args.switch else BARGE if args.barge else SCRIPTS)[task.language][:args.turns]:
            barge, text = text.startswith("+"), text.lstrip("+")
            language = script_language(text, task.language)
            if language not in callers:
                callers[language] = Voice(language, CALLER_VOICES[language])
            if not callers[language]._model:
                await callers[language].load()
            lines.append((barge, text, telephone(await callers[language].synth(text), TTS_RATE)))

    source, sink = FileInput(), FileOutput()
    worker = pipeline.worker(source, sink)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    rows: list[dict] = []

    async def converse() -> None:
        await asyncio.sleep(1.0)
        previous = 0.0
        for i, (barge, text, audio) in enumerate(lines):
            if pipeline.brain.ended:
                break
            row: dict = {"turn": i + 1, "said": text}
            if barge:   # start 1 s into the agent's answer to the previous line
                while not (sink.last > previous and time.monotonic() - previous > 0.5):
                    await asyncio.sleep(0.02)
                await asyncio.sleep(1.0)
                row["agent_was_speaking"] = time.monotonic() - sink.last < 0.3
                started = time.monotonic()
                saying = asyncio.create_task(source.say(audio))
                while not saying.done():
                    await asyncio.sleep(0.02)
                silent_at = max((t for t, _ in sink.chunks if started <= t <= source.speech_end), default=None)
                row["agent_stopped_after"] = round(silent_at - started, 2) if silent_at else 0.0
            else:
                await source.say(audio)
            end = previous = source.speech_end
            timing_count = len(pipeline.timing.turns)
            # A barge-in of the next line must not wait for this answer to finish
            if not (i + 1 < len(lines) and lines[i + 1][0]):
                await quiet(sink, end)
            else:
                while not (sink.first_after(end)) and time.monotonic() - end < 20:
                    await asyncio.sleep(0.02)
            stages = pipeline.timing.turns[-1] if pipeline.timing.turns and len(pipeline.timing.turns) >= timing_count \
                else {}
            for key in ("vad_stop", "stt_done", "llm_start", "llm_first_token", "filler", "tts_done"):
                if key in stages and stages[key] >= end - 0.5:
                    row[key] = round(stages[key] - end, 3)
            first = sink.first_after(end)
            row["first_audio"] = round(first - end, 3) if first else None
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        await quiet(sink, previous, limit=10)
        await worker.cancel()

    driver = asyncio.create_task(converse())
    await runner.run()
    if not driver.done():     # the agent hung up by itself
        try:
            await asyncio.wait_for(driver, 25)
        except TimeoutError:
            pass
    await pipeline.llm.close()
    await record.finish()

    (record.dir / "latency.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    # Both sides on one time line, to listen to
    heard = from_pcm16(b"".join(source.log))
    mix = np.zeros(int(len(heard) * TTS_RATE / STT_RATE) + TTS_RATE * 5, dtype=np.float32)
    from scipy.signal import resample_poly

    up = resample_poly(heard, TTS_RATE, STT_RATE)
    mix[:len(up)] += up
    if sink.chunks:
        for when, data in sink.chunks:
            at = int((when - source.started) * TTS_RATE)
            part = from_pcm16(data)
            if 0 <= at and at + len(part) <= len(mix):
                mix[at:at + len(part)] += part
    sf.write(record.dir / "call.wav", np.clip(mix, -1, 1), TTS_RATE)
    print("\n" + record.text())
    print(f"\nLLM requests: {pipeline.llm.requests}. Saved to {record.dir}")


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", default="booking-en", help="task file or name (default: the bundled %(default)s)")
    parser.add_argument("--llm", help="claude (default), anthropic, openai or local; or set OWNLINE_LLM")
    parser.add_argument("--wav", nargs="+", help="recorded caller lines instead of synthesised ones")
    parser.add_argument("--turns", type=int, default=6, help="how many scripted lines to say")
    parser.add_argument("--barge", action="store_true", help="the interruption test: talk over the first line")
    parser.add_argument("--switch", action="store_true", help="the caller speaks the other language, then comes back")
    parser.add_argument("--filler-after", type=float, default=FILLER_SECS)
    parser.add_argument("--verbose", action="store_true")


def main(args: argparse.Namespace) -> int:
    setup_logging(args.verbose)
    if error := check_llm(args.llm):       # before the models: they take a while to load
        print(error, file=sys.stderr)
        return 1
    if missing := missing_models(load_task(task_file(args.task)).language == "ru"):
        print(f"not set up ({', '.join(missing)}): run `ownline setup`", file=sys.stderr)
        return 1
    asyncio.run(run(args))
    return 0
