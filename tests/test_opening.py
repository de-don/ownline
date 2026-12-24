"""The opening line when nobody speaks, and telling ringback from speech."""
import asyncio

import numpy as np
import pytest
from pipecat.frames.frames import TTSSpeakFrame, VADUserStartedSpeakingFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from ownline.pipeline import Brain, Timing
from ownline.ringback import Resampler, is_ringback
from ownline.task import Task


class Llm:
    def remember(self, heard, said):
        self.said = said


class Sink(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.said = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSSpeakFrame):
            self.said.append(frame.text)
        await self.push_frame(frame, direction)


def spoken(speaks_first: bool) -> list[str]:
    brain = Brain(Task(language="ru", goal="x", opening="Здравствуйте!", disclose=False), Llm(), None, Timing())
    sink = Sink()

    async def run():
        worker = PipelineWorker(Pipeline([brain, sink]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        task = asyncio.create_task(runner.run())
        await asyncio.sleep(0.3)
        brain.answered(0.2)
        if speaks_first:
            await worker.queue_frame(VADUserStartedSpeakingFrame())
        await asyncio.sleep(0.6)
        brain.answered(0.0)        # once only
        await asyncio.sleep(0.2)
        await worker.cancel()
        await asyncio.wait_for(task, 5)

    asyncio.run(run())
    return sink.said


def test_opening_is_said_into_silence_once():
    assert spoken(speaks_first=False) == ["Здравствуйте!"]


def test_no_unprompted_opening_when_they_speak_first():
    assert spoken(speaks_first=True) == []


def test_ringback_is_a_tone_and_speech_is_not():
    t = np.arange(9600) / 48000
    assert is_ringback(0.2 * np.sin(2 * np.pi * 425 * t), 48000)
    assert is_ringback(0.1 * (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 480 * t)), 48000)
    assert not is_ringback(np.random.default_rng(1).normal(0, 0.1, 9600), 48000)
    assert not is_ringback(np.zeros(9600), 48000)


@pytest.mark.parametrize("rate", [48000, 44100])
def test_resampling_in_blocks_keeps_length_and_tone(rate):
    tone = 0.5 * np.sin(2 * np.pi * 1000 * np.arange(rate) / rate).astype(np.float32)
    r = Resampler(rate, 16000)
    out = np.concatenate([r.feed(block) for block in np.array_split(tone, 97)])
    assert abs(len(out) - 16000) <= 2
    assert np.argmax(np.abs(np.fft.rfft(out, 16000))) == 1000
    assert 0.45 < out[1000:].max() < 0.55
