#!/usr/bin/env python3
"""Run during a live call : who plays and records audio, what the tap and BlackHole carry, and a
test tone into the agent's output. Changes nothing: no devices are switched, nothing is dialled.

    .venv/bin/python diag.py               # from a terminal that has microphone access
"""
import argparse
import threading
import time

import numpy as np
import sounddevice as sd

from ownline.calltap import CallTap, call_processes
from ownline.ringback import is_ringback
from ownline.transport import find_device

RATE = 48000


def db(x: float) -> str:
    return f"{20 * np.log10(x):6.1f}" if x > 1e-6 else " quiet"


class Level:
    def __init__(self) -> None:
        self.lock, self.blocks, self.samples = threading.Lock(), [], 0
        self.overall = 0.0

    def add(self, samples: np.ndarray) -> None:
        with self.lock:
            self.blocks.append(samples.copy())

    def take(self) -> tuple[float, np.ndarray]:
        with self.lock:
            blocks, self.blocks = self.blocks, []
        data = np.concatenate(blocks) if blocks else np.zeros(0, np.float32)
        peak = float(np.abs(data).max(initial=0))
        self.overall = max(self.overall, peak)
        self.samples += len(data)
        return peak, data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--output", default="BlackHole 2ch", help="where the agent speaks")
    parser.add_argument("--tone-at", type=float, nargs="*", default=[5, 12], help="seconds; each tone lasts 2 s")
    parser.add_argument("--tap-process", default="")
    args = parser.parse_args()

    print(time.strftime("%F %T"), "devices:")
    print(sd.query_devices())
    levels = {"tap": Level()}
    state: dict = {}
    streams = []
    tone = (0.3 * np.sin(2 * np.pi * 1000 * np.arange(2 * RATE) / RATE)).astype(np.float32)
    position = [len(tone), len(tone)]              # next sample of the tone, its length: silent until it is due

    def play(out, frames) -> None:
        chunk = tone[position[0]:position[0] + frames]
        out[:] = 0
        out[:len(chunk), 0] = chunk                # one channel, as the agent writes
        position[0] += len(chunk)

    sink = find_device(args.output, "output")
    names = ["BlackHole 2ch", "BlackHole 16ch"]
    for name in names:
        level = levels[name] = Level()
        source = find_device(name, "input")

        def heard(d, level=level) -> None:
            level.add(np.abs(d).max(axis=1))

        if find_device(name, "output") == sink:
            # One full-duplex stream: PortAudio gets no input from two separate streams on one device
            def both(d, out, frames, *_, heard=heard) -> None:
                heard(d)
                play(out, frames)

            streams.append(sd.Stream(device=(source, sink), samplerate=RATE, channels=(2, 1), dtype="float32",
                                     callback=both))
        else:
            streams.append(sd.InputStream(device=source, samplerate=RATE, channels=2, dtype="float32",
                                          callback=lambda d, *_, heard=heard: heard(d)))
    if args.output not in names:
        streams.append(sd.OutputStream(device=sink, samplerate=RATE, channels=1, dtype="float32",
                                       callback=lambda out, frames, *_: play(out, frames)))
    for stream in streams:
        stream.start()

    tap = CallTap(lambda b: levels["tap"].add(np.frombuffer(b, np.float32)), state.update,
                  include=args.tap_process, meter=True)
    print(f"tap: system audio recording permission: {tap.permission}")
    if tap.permission != "granted":
        print("*** Press Allow in the macOS dialog (CallTap), then run the diagnostics again. ***")

    due = sorted(args.tone_at)
    played = 0.0
    start, seen_call, tap_sound, ringing = time.monotonic(), {}, 0, 0
    while (now := time.monotonic() - start) < args.seconds:
        time.sleep(1)
        sounding = False
        if due and now >= due[0]:
            due.pop(0)
            position[0] = 0
            sounding = True
            print(f"--- 2 s test tone at 1000 Hz into '{args.output}': the other side should hear it ---")
        line = [f"t={now:4.1f}"]
        for name, level in levels.items():
            peak, data = level.take()
            line.append(f"{name} {db(peak)} dB")
            if name == "tap":
                tap_sound += peak > 0.003
                if tap.rate and is_ringback(data, tap.rate):
                    ringing += 1
                    line.append("(ringback)")
            elif name == args.output and (position[0] < position[1] or sounding):
                played = max(played, peak)
        print(" | ".join(line))
        print(f"       default: in '{state.get('defaultInput')}', out '{state.get('defaultOutput')}'")
        for p in state.get("processes", []):
            level = f"peak {db(p['peak'])} dB" if "peak" in p else ""
            print(f"       {p['name']} [{p['pid']} {p['bundle']}] "
                  + (f"records from {p['inputDevices']} " if p["input"] else "")
                  + (f"plays to {p['outputDevices']} {level}" if p["output"] else ""))
        for p in call_processes(state):
            seen = seen_call.setdefault(p["name"], {"in": set(), "out": set(), "peak": 0.0})
            seen["in"].update(p["inputDevices"] if p["input"] else [])
            seen["out"].update(p["outputDevices"] if p["output"] else [])
            seen["peak"] = max(seen["peak"], p.get("peak", 0.0))
    tap.close()
    for stream in streams:
        stream.close()

    print("\n=== SUMMARY ===")
    if not seen_call:
        print("No call process with audio found: no call on this Mac (or the process has another name, see above).")
    for name, seen in seen_call.items():
        print(f"{name}: mic {sorted(seen['in']) or '-'}, output {sorted(seen['out']) or '-'}, peak {db(seen['peak'])} dB")
        if seen["in"] and args.output not in seen["in"]:
            print(f"  PROBLEM: the call microphone is not '{args.output}': the other side will not hear the agent.")
    print(f"system audio recording permission: {tap.permission}")
    print(f"tap: sound in {tap_sound} s of {args.seconds:.0f}, ringback in {ringing} s, overall peak {db(levels['tap'].overall)} dB")
    if not tap_sound:
        print("  The tap is silent. If a call or other sound was playing, CallTap lacks the system audio recording "
              "permission, or the call audio stayed on the iPhone.")
    print(f"tone on '{args.output}': peak {db(played)} dB (expected about -10)")


if __name__ == "__main__":
    main()
