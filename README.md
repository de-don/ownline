# ownline

An AI voice agent that talks on phone calls placed through **your own iPhone**, from your Mac (Continuity). Your number, your SIM, no telephony provider. `ownline call task.toml` dials, talks and hangs up; you can listen or walk away.

[Русская версия](README.ru.md)

> **Experimental.** A working prototype, tested on one Mac: macOS 15.7, Apple M1 Max. Live calls so far were short Russian booking conversations. English has been run offline only (synthesised caller, no phone line). Expect to debug audio routing on your setup.

```
call audio (CoreAudio process tap) -> loudness gate + Silero VAD + Smart Turn -> Parakeet TDT v3
  -> Claude Haiku (or a local Qwen) -> Kokoro (en) / Silero (ru) -> BlackHole 2ch (the call's microphone)
```

Built on [Pipecat](https://github.com/pipecat-ai/pipecat). Speech recognition and synthesis run on the Mac. **With Claude Haiku, the transcribed text of the conversation and your task are sent to Anthropic.** Audio is not sent.

## The finding that may save you a day

A call on macOS goes through Apple's VoiceProcessingIO. On the test Mac, with **BlackHole 2ch as the microphone** and speakers or a TV as system output, VoiceProcessingIO silenced it completely: the other side heard nothing, although the loopback itself carried sound. With **BlackHole 16ch as the system output**, the voice gets through. That is why `call.sh` switches both devices and plays the other side back to you through `--monitor`.

To check your own machine, run the probe from a terminal with microphone access, once with each output, and compare:

```sh
mkdir -p build && swiftc -O native/vpio_probe.swift -o build/vpio_probe && build/vpio_probe
```

## Limitations

- **Unattended mode is new**: dialling and finding the buttons are checked without a call; hanging up has not been run on a live call yet. Stay by the iPhone for the first one.
- It cannot press keypad buttons, so no voice menus. Busy tone and voicemail detection are heuristics.
- The tap hears everything the Mac plays except the agent. Close other sound sources, or pass `--tap-process avconferenced`.
- Languages: English and Russian. A task has a primary one; when the other side says a full phrase in the other one, the agent switches with them.
- Guardrails against invented facts and unwanted agreements are a prompt and a model. They can fail: listen to the call.

## Requirements

- Apple Silicon Mac, macOS 14.2 or later (only 15.7 tested), Xcode command line tools
- An iPhone with "Calls on Other Devices" enabled for this Mac, and FaceTime "Calls from iPhone" enabled
- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- `brew install blackhole-2ch blackhole-16ch switchaudio-osx ffmpeg` (ffmpeg is optional: without it the mixed recording stays a WAV)
- For Haiku replies: the [Claude Code](https://docs.anthropic.com/en/docs/claude-code) CLI, logged in. Every reply is one request against your plan.
- macOS system voices Samantha (English) and Milena (Russian), used internally to steer speech recognition

## Setup

```sh
uv sync
.venv/bin/python scripts/download_models.py        # add --ru for Russian, --local-llm for the offline model
```

Restart the Mac after installing BlackHole. The first run asks for **Microphone** access for your terminal and **System Audio Recording** for the small `CallTap.app` helper, which is compiled into `build/` on first use. Without the second permission the agent hears silence and no error is raised.

## Try it without a phone

```sh
.venv/bin/python offline.py --task tasks/booking-en.toml --llm haiku
.venv/bin/python offline.py --task tasks/booking-en.toml --llm local     # needs --local-llm
```

To talk to it yourself, wear headphones:

```sh
.venv/bin/python run.py --list-devices
.venv/bin/python run.py --task tasks/booking-en.toml --input "MacBook Pro Microphone" --output "<your headphones>"
```

## A call

1. Copy a task to `tasks/private-<name>.toml` (ignored by git): `goal`, the only `facts` it may state, `forbidden` things, `opening` (optionally `opening_ru` / `opening_en`), `phone`.
2. Call your own second phone first.
3. `bin/ownline call tasks/private-<name>.toml`. **This places a real call, with no confirmation.**

It switches the audio devices, starts the agent in a Terminal window (for the microphone permission), opens `tel:`, presses **Call** through the Accessibility API, hangs up after the goodbye (or on voicemail, busy, `--answer-timeout` 45 s, `--max-duration` 300 s), restores the devices, closes the window and prints JSON:

```json
{"outcome": "completed", "answered": true, "hangup_verified": true, "duration_secs": 62,
 "call_dir": "...", "transcript": "...", "summary_path": "...", "recording": "...", "summary": "..."}
```

Outcomes: `completed`, `remote_hangup`, `not_answered`, `no_answer`, `busy`, `voicemail`, `max_duration`, `call_not_started`, `agent_failed`, `interrupted`, `dry_run`, `refused`, `failed`. `--dry-run` does everything except the call: it finds the button and presses Cancel.

The app that runs `ownline` needs **Accessibility** access. Hanging up presses **End** on the FaceTime call banner; if that fails it quits the FaceTime app. No daemon is killed. It counts as hung up only when the button and the call audio are both gone; otherwise it says so aloud. Keep the screen unlocked. `kill -9` of `ownline` leaves the call on.

By hand: `./call.sh tasks/private-<name>.toml`, then `dial.py`, and hang up yourself.

Transcript, recording of both sides and summary go to `calls/<date>/`. During a call, `.venv/bin/python diag.py` shows which processes use which audio devices and plays a test tone into the agent's output (the other side hears it).

Use `--llm haiku` for real calls. In testing, the small local model invented an address and agreed to a forbidden service.

Settings (environment): `OWNLINE_MODELS`, `OWNLINE_SILERO_MODEL`, `OWNLINE_FFMPEG`, `CLAUDE_CONFIG_DIR`.

## Legal

**You are responsible for how you use this.** Laws on recording calls, on consent, and on disclosing that the caller is an AI or an automated system differ by country and state; some require the consent of all parties or disclosure at the start of the call. Every call made with `run.py` is recorded and transcribed, and there is no switch to turn the audio recording off. The agent says it is automated when it recognises the question, but it does not announce this by itself: put it in `opening` where required. Do not use it for spam, marketing robocalls or impersonation.

## Models and licences

The code is MIT. No model weights are included; each has its own licence, check it upstream.

| Model | Use | Licence |
|---|---|---|
| Parakeet TDT 0.6b v3 | speech recognition | CC BY 4.0 |
| Kokoro 82M | English voice | Apache-2.0 |
| Silero v5_6_ru | Russian voice | **CC BY-NC-SA 4.0, non-commercial** |
| Qwen3.5 4B (MLX 4-bit) | optional local replies | Apache-2.0 |

## Credits

Ideas only, no code copied:

- [sivelswhy/callbot](https://github.com/sivelswhy/callbot) (Apache-2.0): hearing a Continuity call through a process tap, keeping the two directions on separate virtual devices.
- [prestoj/phone-agent](https://github.com/prestoj/phone-agent) (MIT): after an interruption the model knows only what the other side actually heard.

## Tests

```sh
.venv/bin/python -m pytest -q
```

No calls, downloaded models or audio hardware needed. The test on real call recordings is skipped unless `OWNLINE_RECORDINGS` points at a folder of them.
