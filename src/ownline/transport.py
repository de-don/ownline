"""Audio in and out of the pipeline: CoreAudio devices through sounddevice, or the other side from a process tap."""
import asyncio
import queue
import threading
import time

import numpy as np
from pipecat.frames.frames import InputAudioRawFrame, OutputAudioRawFrame, StartFrame
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams

from .calltap import CallTap, call_processes
from .ringback import AnswerDetector, BusyDetector, Resampler, is_ringback
from .speech import STT_RATE, TTS_RATE

CHUNK = STT_RATE // 50             # 20 ms
# The callback is Python and waits for the GIL while STT runs: with PortAudio's "low" latency it missed deadlines and the
# other side heard holes (measured: 91 gaps in 14 s of speech; 0 with this). The device then takes 200 ms at a time.
OUT_LATENCY = 0.1
OUT_AHEAD = TTS_RATE * 2 * 3 // 10   # bytes queued for the output device: 300 ms, more than one such block
STALL_SECS = 0.7                   # no callback for this long: the output stream is dead, open it again


def params() -> TransportParams:
    return TransportParams(audio_in_enabled=True, audio_in_sample_rate=STT_RATE,
                           audio_out_enabled=True, audio_out_sample_rate=TTS_RATE)


def find_device(name: str, kind: str, devices=None) -> int:
    """The index of the one `kind` ("input"/"output") device whose name is, or contains, `name`."""
    if devices is None:
        import sounddevice as sd

        devices = sd.query_devices()
    usable = [(i, d["name"]) for i, d in enumerate(devices) if d[f"max_{kind}_channels"] > 0]
    matches = [(i, n) for i, n in usable if n.lower() == name.lower()] or \
        [(i, n) for i, n in usable if name.lower() in n.lower()]
    if len(matches) != 1:
        what = "no" if not matches else "more than one"
        raise SystemExit(f"{what} {kind} device matches {name!r}. {kind} devices: {', '.join(n for _, n in usable)}")
    return matches[0][0]


def check_devices(source: int | None, sink: int, seconds: float = 60) -> str | None:
    """Open both call devices once, before anything is said to be ready. Returns what went wrong, or None.

    CoreAudio can block inside the open: capture needs the Microphone permission of the terminal, and while macOS
    waits for an answer the call never returns. So it happens on a thread that can be given up on.
    """
    import sounddevice as sd

    failed: list[str] = []

    def attempt() -> None:
        try:
            if source is not None:       # None: the other side comes from the tap, no input device
                with sd.RawInputStream(device=source, samplerate=STT_RATE, channels=1, dtype="int16") as stream:
                    stream.read(CHUNK)
            with sd.RawOutputStream(device=sink, samplerate=TTS_RATE, channels=1, dtype="int16") as stream:
                stream.write(bytes(CHUNK * 2))
        except Exception as e:
            failed.append(f"{type(e).__name__}: {e}")

    thread = threading.Thread(target=attempt, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        return f"the devices did not open within {seconds:.0f}s"
    return failed[0] if failed else None


class Monitor:
    """Lets the user listen: a copy of the call on another device. Never blocks the call; drops when behind."""

    def __init__(self, device: int, rate: int) -> None:
        import sounddevice as sd

        self._stream = sd.OutputStream(device=device, samplerate=rate, channels=1, dtype="int16")
        self._queue: queue.Queue = queue.Queue(maxsize=100)
        self._stream.start()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while (data := self._queue.get()) is not None:
            self._stream.write(np.frombuffer(data, dtype=np.int16))

    def play(self, data: bytes) -> None:
        try:
            self._queue.put_nowait(data)
        except queue.Full:
            pass

    def close(self) -> None:
        while True:
            try:
                self._queue.put_nowait(None)
                break
            except queue.Full:
                self._queue.get_nowait()
        self._thread.join(timeout=2)
        self._stream.close()


class DeviceInput(BaseInputTransport):
    def __init__(self, device: int, monitor: Monitor | None = None) -> None:
        super().__init__(params())
        self._device, self._monitor, self._stream = device, monitor, None

    async def start(self, frame: StartFrame) -> None:
        import sounddevice as sd

        await super().start(frame)
        if self._stream:
            return
        loop = asyncio.get_running_loop()

        def captured(data, frames, time_info, status) -> None:
            audio = bytes(data)
            if self._monitor:
                self._monitor.play(audio)
            frame = InputAudioRawFrame(audio=audio, sample_rate=STT_RATE, num_channels=1)
            asyncio.run_coroutine_threadsafe(self.push_audio_frame(frame), loop)

        await self.set_transport_ready(frame)
        self._stream = sd.RawInputStream(device=self._device, samplerate=STT_RATE, channels=1, dtype="int16",
                                         blocksize=CHUNK, latency="low", callback=captured)
        self._stream.start()

    async def cleanup(self) -> None:
        if self._stream:
            self._stream.close()
            self._stream = None
        await super().cleanup()


class TapInput(BaseInputTransport):
    """The other side of the call, from what the call process plays (CallTap), whatever device it plays on."""

    def __init__(self, include: str = "", monitor: Monitor | None = None, on_call=None, on_ringback=None,
                 on_answered=None, on_busy=None, on_permission=None, held: bool = False) -> None:
        super().__init__(params())
        self._held = held              # deaf until `release`: before an incoming call the tap hears the Mac, not a caller
        self._include, self._monitor, self._tap = include, monitor, None
        self._on_call, self._on_ringback = on_call, on_ringback      # called on the event loop
        self._on_answered = on_answered
        self._on_busy, self._on_permission = on_busy, on_permission
        self._in_call = False
        self.peak = 0.0

    def release(self) -> None:
        self._held = False

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        if self._tap:
            return
        loop = asyncio.get_running_loop()
        resampler, rate = None, 0
        pending = bytearray()
        block: list[np.ndarray] = []
        detector, answered = AnswerDetector(), False
        busy, told_busy = BusyDetector(), False

        def audio(data: bytes) -> None:
            nonlocal resampler, rate, answered, told_busy
            if self._held:
                return
            samples = np.frombuffer(data, dtype=np.float32)
            if not self._tap or not self._tap.rate:      # the constructor has not returned yet
                return
            if rate != self._tap.rate:                   # the first audio, or the output device was switched
                rate = self._tap.rate
                resampler = Resampler(rate, STT_RATE)
                block.clear()
            self.peak = max(self.peak, float(np.abs(samples).max(initial=0)))
            block.append(samples)
            if sum(map(len, block)) >= self._tap.rate // 5:     # 200 ms
                joined = np.concatenate(block)
                if is_ringback(joined, self._tap.rate) and self._on_ringback:
                    loop.call_soon_threadsafe(self._on_ringback)
                if self._in_call and not answered and detector.feed(joined, self._tap.rate):
                    answered = True
                    if self._on_answered:
                        loop.call_soon_threadsafe(self._on_answered)
                if self._in_call and not told_busy and busy.feed(joined, self._tap.rate):
                    told_busy = True
                    if self._on_busy:
                        loop.call_soon_threadsafe(self._on_busy)
                block.clear()
            pcm = (np.clip(resampler.feed(samples), -1, 1) * 32767).astype(np.int16)
            pending.extend(pcm.tobytes())
            while len(pending) >= CHUNK * 2:
                chunk = bytes(pending[:CHUNK * 2])
                del pending[:CHUNK * 2]
                if self._monitor:
                    self._monitor.play(chunk)
                frame = InputAudioRawFrame(audio=chunk, sample_rate=STT_RATE, num_channels=1)
                asyncio.run_coroutine_threadsafe(self.push_audio_frame(frame), loop)

        asked = ""

        def status(state: dict) -> None:
            nonlocal asked
            if state["permission"] != asked:
                asked = state["permission"]
                if asked != "granted":
                    print(f"\a*** System audio recording: {asked}. Without it the agent is deaf: press Allow in the "
                          "macOS dialog or enable CallTap in System Settings > Privacy & Security > Screen & System "
                          "Audio Recording. Do not dial before that. ***", flush=True)
                else:
                    print("System audio recording allowed.", flush=True)
                if self._on_permission:
                    loop.call_soon_threadsafe(self._on_permission, asked)
            if not self._held and not self._in_call and (found := call_processes(state)):
                self._in_call = True
                if self._on_call:
                    loop.call_soon_threadsafe(self._on_call, found)

        await self.set_transport_ready(frame)
        self._tap = await asyncio.to_thread(CallTap, audio, status, self._include)

    async def cleanup(self) -> None:
        if self._tap:
            self._tap.close()
            self._tap = None
        await super().cleanup()


class DeviceOutput(BaseOutputTransport):
    """Plays to one device from a callback. FaceTime reconfigures devices when a call starts, so a stream whose
    callbacks stop is opened again."""

    def __init__(self, device: int, monitor: Monitor | None = None) -> None:
        super().__init__(params())
        self._device, self._monitor, self._stream = device, monitor, None
        self._buffer, self._lock = bytearray(), threading.Lock()
        self._called = 0.0

    def _render(self, outdata, frames, time_info, status) -> None:
        self._called = time.monotonic()
        if status:
            print(f"Audio output: {status}", flush=True)
        with self._lock:
            size = min(len(outdata), len(self._buffer))
            outdata[:size] = self._buffer[:size]
            del self._buffer[:size]
        outdata[size:] = bytes(len(outdata) - size)

    def _open(self) -> None:
        import sounddevice as sd

        self._stream = sd.RawOutputStream(device=self._device, samplerate=TTS_RATE, channels=1, dtype="int16",
                                          latency=OUT_LATENCY, callback=self._render)
        self._stream.start()
        self._called = time.monotonic()

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        if self._stream:
            return
        self._open()
        await self.set_transport_ready(frame)

    async def write_frame(self, frame) -> bool:
        if not isinstance(frame, OutputAudioRawFrame) or not self._stream:
            return False
        if self._monitor:
            self._monitor.play(frame.audio)
        with self._lock:
            self._buffer.extend(frame.audio)
        while len(self._buffer) > OUT_AHEAD and self._stream:       # paced by the device, so it can be interrupted
            if time.monotonic() - self._called > STALL_SECS:
                print("Audio output stalled, reopening", flush=True)
                self._stream.close(ignore_errors=True)
                self._open()
            await asyncio.sleep(0.01)
        return True

    async def cleanup(self) -> None:
        await super().cleanup()
        if self._stream:
            self._stream.close()
            self._stream = None
