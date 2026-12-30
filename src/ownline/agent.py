"""Talk on a call that is already dialled: audio from one CoreAudio device, speech to another. Ctrl-C ends.

    ownline agent --task my-task

By default the other side is taken from a process tap (--input tap) and the agent speaks into BlackHole 2ch,
which has to be the call's microphone (see README). `ownline call` runs this for you.
"""
import argparse
import asyncio
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

from .llm import check_llm, make_llm
from .paths import task_file
from .pipeline import FILLER_SECS, CallPipeline, setup_logging
from .record import Record, Track, save_recording
from .rules import answering, system_prompt
from .setup import missing_models
from .speech import STT_RATE, TTS_RATE
from .task import load_task
from .transport import DeviceInput, DeviceOutput, Monitor, TapInput, check_devices, find_device


def emit(path: str | None, event: str, **data) -> None:
    """Tell `ownline call`, which waits for the call to end, what happens here."""
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"event": event, **data}) + "\n")


async def accepted(path: Path) -> str:
    """Wait until `ownline answer` has accepted the call and written `path`; what the banner said about the caller."""
    while not path.exists():
        await asyncio.sleep(0.1)
    return json.loads(path.read_text())["caller_id"]


async def call(args) -> None:
    import sounddevice as sd
    from pipecat.workers.runner import WorkerRunner

    emit(args.events, "pid", pid=os.getpid())
    task = load_task(task_file(args.task))
    if args.incoming:
        task = answering(task)
    tap = args.input == "tap"
    source, sink = None if tap else find_device(args.input, "input"), find_device(args.output, "output")
    names = ["call audio (tap)" if tap else sd.query_devices(source)["name"], sd.query_devices(sink)["name"]]
    if names[0] == names[1]:
        raise SystemExit("input and output are the same device: the agent would hear itself")
    print("Checking audio devices (if macOS asks about the microphone, press Allow)...", flush=True)
    if error := check_devices(source, sink):
        print(f"Devices did not open: {error}\nCheck System Settings > Privacy & Security > Microphone > your "
              "terminal.", file=sys.stderr, flush=True)
        os._exit(1)      # a thread may still be stuck inside CoreAudio
    monitors = []
    if args.monitor:
        device = find_device(args.monitor, "output")
        if sd.query_devices(device)["name"] in names:
            raise SystemExit("the monitor must not be one of the call devices")
        monitors = [None if tap else Monitor(device, STT_RATE), Monitor(device, TTS_RATE)]

    record = Record(goal=task.goal, incoming=task.incoming)
    pipeline = CallPipeline(task, make_llm(args.llm, system_prompt(task)), record, filler_secs=args.filler_after)
    print("Loading models...", flush=True)
    await pipeline.load()
    def call_started(processes) -> None:
        print("Call started: " + "; ".join(f"{p['name']} in {p['inputDevices']} out {p['outputDevices']}"
                                             for p in processes), flush=True)
        if any(p["input"] and names[1] not in p["inputDevices"] for p in processes):
            print(f"\a*** The call microphone is not '{names[1]}': the other side will not hear the agent ***", flush=True)

    def answered() -> None:
        print("Answered", flush=True)
        emit(args.events, "answered")
        pipeline.brain.answered()

    start = time.monotonic()                                    # both sides of the recording count from here
    them, uplink = Track(STT_RATE, start), Track(TTS_RATE, start)
    listen = monitors[0] if monitors else None
    live = threading.Event()                                    # nothing is recorded while waiting for a call
    if not args.incoming:
        live.set()

    class Keep:
        def play(self, data: bytes) -> None:
            them.add(data)
            if listen:
                listen.play(data)

    # Ringback, pick-up and busy tones are heard by the side that dials
    dialled = {} if args.incoming else dict(on_ringback=lambda: pipeline.brain.ringback(), on_answered=answered,
                                            on_busy=lambda: emit(args.events, "busy"))
    heard = TapInput(args.tap_process, Keep(), on_call=call_started, held=bool(args.incoming),
                     on_permission=lambda state: emit(args.events, "tap", permission=state), **dialled) if tap else \
        DeviceInput(source, Keep())
    worker = pipeline.worker(heard, DeviceOutput(sink, monitors[1] if monitors else None))
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: loop.create_task(worker.cancel()))

    async def pick_up() -> None:
        record.caller_id = await accepted(Path(args.incoming))
        them.start = uplink.start = time.monotonic()
        live.set()
        heard.release()
        answered()

    @worker.event_handler("on_pipeline_started")
    async def ready(*_):
        print(f"READY. Listening to '{names[0]}', speaking into '{names[1]}'. "
              f"{'Waiting for a call' if args.incoming else 'Dial now'}. Ctrl-C ends.", flush=True)
        emit(args.events, "ready", dir=str(record.dir))

    # What really reaches the call's microphone, to tell our own stutter from the line's
    # latency: it only records, so give its Python callback time to get the GIL
    probe = sd.RawInputStream(device=find_device(names[1], "input"), samplerate=TTS_RATE, channels=1, dtype="int16",
                              latency=0.3, callback=lambda data, *_: live.is_set() and uplink.add(bytes(data)))
    probe.start()
    waiting = asyncio.create_task(pick_up()) if args.incoming else None
    try:
        await runner.run()
    finally:
        if waiting:
            waiting.cancel()
        brain = pipeline.brain
        emit(args.events, "over", reason="voicemail" if brain.voicemail else "goodbye" if brain.ended else "stopped")
        probe.close()
        await pipeline.llm.close()
        for m in filter(None, monitors):
            m.close()
        if pipeline.brain.ended and not args.events:
            print("\a*** The agent said goodbye: HANG UP NOW (it cannot do that itself) ***")
        factory = None if args.no_summary else (lambda system: make_llm(args.llm, system))
        directory = await record.finish(factory, {"ru": "Russian", "en": "English"}[task.language])
        if live.is_set():
            save_recording(directory, uplink, them, mark=task.mark_recording)
        print(f"\nTranscript and summary: {directory}\n")
        print((directory / "summary.md").read_text())


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", help="task file (TOML), or the name of one in the tasks directory")
    parser.add_argument("--llm", help="claude (default), anthropic, openai or local; or set OWNLINE_LLM")
    parser.add_argument("--input", default="tap", help="\"tap\" (process tap) or a device with the other side's voice")
    parser.add_argument("--tap-process", default="", metavar="NAMES",
                        help="tap only these processes, e.g. avconferenced (default: everything except the agent)")
    parser.add_argument("--output", default="BlackHole 2ch", help="device the call app uses as its microphone")
    parser.add_argument("--monitor", help="also play the call here, for you to listen")
    parser.add_argument("--filler-after", type=float, default=FILLER_SECS, metavar="SECONDS")
    parser.add_argument("--no-summary", action="store_true", help="keep the transcript only (saves one LLM request)")
    parser.add_argument("--events", metavar="FILE", help="write what happens as JSON lines (for `ownline call`)")
    parser.add_argument("--incoming", metavar="FILE",
                        help="answer a call instead: deaf until FILE says it was accepted (for `ownline answer`)")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--verbose", action="store_true")


def main(args: argparse.Namespace) -> int:
    setup_logging(args.verbose)
    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return 0
    if not args.task:
        print("--task is required", file=sys.stderr)
        return 2
    if args.incoming and args.input != "tap":
        print("--incoming needs --input tap", file=sys.stderr)
        return 2
    if error := check_llm(args.llm):
        print(error, file=sys.stderr)
        return 1
    if missing := missing_models(load_task(task_file(args.task)).language == "ru"):
        print(f"not set up ({', '.join(missing)}): run `ownline setup`", file=sys.stderr)
        return 1
    asyncio.run(call(args))
    return 0
