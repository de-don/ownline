"""The device transport with a fake sounddevice: the callbacks and threads, without any hardware."""
import asyncio
import sys
import threading
import time
import types

from pipecat.frames.frames import InputAudioRawFrame, OutputAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.workers.runner import WorkerRunner

from ownline.transport import CHUNK, DeviceInput, DeviceOutput, check_devices


class FakeStream:
    written = bytearray()

    def __init__(self, callback=None, latency=None, **kwargs):
        self.callback, self.running = callback, False
        self.kwargs = kwargs

    def _render(self):
        while self.running:
            buffer = bytearray(960)
            self.callback(buffer, 480, None, None)
            FakeStream.written += buffer
            time.sleep(0.001)

    def _capture(self):
        # 50 chunks, counted rather than timed: macOS may stretch short sleeps of background threads many times
        for _ in range(50):
            if self.running:
                self.callback(b"\x01\x00" * CHUNK, CHUNK, None, None)
                time.sleep(0.001)

    def start(self):
        self.running = True
        if self.callback:
            target = self._render if self.callback.__name__ == "_render" else self._capture
            threading.Thread(target=target, daemon=True).start()

    def close(self, ignore_errors=True):
        self.running = False

    def read(self, n):
        return b"\0\0" * n, False

    def write(self, data):
        FakeStream.written += bytes(data)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def fake(monkeypatch, stream=FakeStream):
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(RawInputStream=stream, RawOutputStream=stream))


def test_audio_flows_in_and_out(monkeypatch):
    fake(monkeypatch)
    heard = []

    class Echo(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, InputAudioRawFrame):
                heard.append(frame.audio)
                if len(heard) <= 10:
                    await self.push_frame(OutputAudioRawFrame(audio=b"\x02\x00" * 960, sample_rate=24000, num_channels=1))
            else:
                await self.push_frame(frame, direction)

    async def run():
        worker = PipelineWorker(Pipeline([DeviceInput(0), Echo(), DeviceOutput(1)]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        task = asyncio.create_task(runner.run())
        for _ in range(200):
            if len(heard) == 50 and FakeStream.written:
                break
            await asyncio.sleep(0.05)
        await worker.cancel()
        await asyncio.wait_for(task, 5)

    asyncio.run(run())
    assert len(heard) == 50
    assert b"\x02\x00" * 100 in FakeStream.written


def test_a_hanging_device_is_reported(monkeypatch):
    class Stuck(FakeStream):
        def __enter__(self):
            time.sleep(5)
            return self

    fake(monkeypatch, Stuck)
    assert "did not open" in check_devices(0, 1, seconds=0.2)
    fake(monkeypatch)
    assert check_devices(0, 1) is None


def test_tap_audio_reaches_the_pipeline_and_the_call_is_noticed_once(monkeypatch):
    import numpy as np

    from ownline import transport

    class FakeTap:
        rate, permission = 48000, "granted"

        def __init__(self, on_audio, on_status, include=""):
            def feed():
                time.sleep(0.2)
                idle = {"permission": "granted", "processes": []}
                busy = {"permission": "granted", "processes": [{"name": "avconferenced", "input": True, "output": True}]}
                for state in (idle, busy, busy):
                    on_status(state)
                tone = (0.2 * np.sin(2 * np.pi * 425 * np.arange(48000) / 48000)).astype(np.float32)
                for block in np.split(tone, 100):
                    on_audio(block.tobytes())

            threading.Thread(target=feed, daemon=True).start()

        def close(self):
            pass

    monkeypatch.setattr(transport, "CallTap", FakeTap)
    heard, calls, rings = [], [], []

    class Count(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, InputAudioRawFrame):
                heard.append(len(frame.audio))
            await self.push_frame(frame, direction)

    async def run():
        source = transport.TapInput(on_call=calls.append, on_ringback=lambda: rings.append(1))
        worker = PipelineWorker(Pipeline([source, Count()]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        task = asyncio.create_task(runner.run())
        for _ in range(100):
            if len(heard) >= 49:
                break
            await asyncio.sleep(0.05)
        await worker.cancel()
        await asyncio.wait_for(task, 5)

    asyncio.run(run())
    assert len(heard) >= 49 and set(heard) == {CHUNK * 2}       # one second in 20 ms frames of 16 kHz
    assert len(calls) == 1 and len(rings) == 5
