"""Short replies are answered, unclear ones are asked again, silence gets one prompt; answer detection."""
import asyncio
import glob
import os
import wave

import numpy as np
import pytest
from pipecat.frames.frames import (BotStoppedSpeakingFrame, LLMContextFrame, TTSSpeakFrame,
                                   VADUserStartedSpeakingFrame)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from ownline.pipeline import Brain, Timing
from ownline.ringback import AnswerDetector, is_ringback
from ownline.speech import UNCLEAR
from ownline.task import Task


class Llm:
    def remember(self, heard, said):
        pass


class Record:
    def add(self, who, text, **extra):
        pass


class Sink(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.said = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSSpeakFrame):
            self.said.append(frame.text)
        await self.push_frame(frame, direction)


def run(frames, opening=""):
    brain = Brain(Task(language="ru", goal="x", opening=opening, disclose=False), Llm(), Record(), Timing(), nudge_secs=0.2)
    sink = Sink()

    async def go():
        worker = PipelineWorker(Pipeline([brain, sink]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        task = asyncio.create_task(runner.run())
        await asyncio.sleep(0.3)
        for frame in frames:
            await worker.queue_frame(frame)
            await asyncio.sleep(0.5)
        await worker.cancel()
        await asyncio.wait_for(task, 5)

    asyncio.run(go())
    return sink.said


def heard(text):
    return LLMContextFrame(LLMContext([{"role": "user", "content": text}]))


def test_unclear_speech_is_asked_again():
    assert run([heard(UNCLEAR)]) == ["Извините, повторите, пожалуйста."]


def test_unclear_first_words_get_the_opening():
    assert run([heard(UNCLEAR)], opening="Здравствуйте!") == ["Здравствуйте!"]


def test_silence_after_our_words_gets_one_prompt():
    assert run([BotStoppedSpeakingFrame(), BotStoppedSpeakingFrame()]) == ["Алло, вы меня слышите?"]


def test_their_speech_stops_the_prompt():
    async def quick():
        pass

    brain_frames = [BotStoppedSpeakingFrame(), VADUserStartedSpeakingFrame()]
    brain = Brain(Task(language="ru", goal="x", disclose=False), Llm(), Record(), Timing(), nudge_secs=1.0)
    sink = Sink()

    async def go():
        worker = PipelineWorker(Pipeline([brain, sink]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        task = asyncio.create_task(runner.run())
        await asyncio.sleep(0.3)
        for frame in brain_frames:
            await worker.queue_frame(frame)
            await asyncio.sleep(0.2)
        await asyncio.sleep(1.2)
        await worker.cancel()
        await asyncio.wait_for(task, 5)

    asyncio.run(go())
    assert sink.said == []


def detect(blocks):
    detector = AnswerDetector()
    return next((i for i, block in enumerate(blocks) if detector.feed(block, 16000)), None)


def test_ringing_and_digital_silence_are_not_an_answer():
    t = np.arange(3200) / 16000
    tone = (0.012 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    faint = np.random.default_rng(1).normal(0, 1e-5, 3200)          # -100 dBFS
    assert detect([np.zeros(3200)] * 20 + [tone] * 8 + [faint] * 20 + [np.zeros(3200)] * 20) is None


def test_gated_line_noise_is_an_answer():
    noise = np.random.default_rng(1).normal(0, 3e-4, 3200)          # -70 dBFS
    assert detect([np.zeros(3200)] * 10 + [noise, np.zeros(3200), noise, noise]) == 13


# Recordings of real calls are private and not in the repository: point OWNLINE_RECORDINGS at a folder of calls/
RECORDINGS = os.environ.get("OWNLINE_RECORDINGS", "")


@pytest.mark.parametrize("path", sorted(glob.glob(f"{RECORDINGS}/*/them.wav") if RECORDINGS else []) or [None])
def test_recorded_calls_are_answered_only_after_the_ringback(path):
    if path is None:
        pytest.skip("no recordings: set OWNLINE_RECORDINGS")
    with wave.open(path) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    blocks = audio[:len(audio) // 3200 * 3200].reshape(-1, 3200)
    ringing = [i for i, b in enumerate(blocks[:150]) if np.sqrt(np.mean(b ** 2)) > 0.005]
    if not ringing or not is_ringback(blocks[ringing[0]], 16000):
        pytest.skip("this recording does not start with a ringback tone")
    at = detect(blocks)
    assert at is not None and at > ringing[0] + 6                    # not before or during the 1.5 s tone
