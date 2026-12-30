# ownline

https://github.com/user-attachments/assets/61385e09-3fb5-4759-bdc1-1204a740f92a

*Scripted demo, synthetic voices: not a recording of a real call.*

An AI voice agent that talks on phone calls placed through **your own iPhone**, from your Mac (Continuity). Your number, your SIM, no telephony provider. `ownline call NAME` dials, talks and hangs up; you can listen or walk away.

[Русская версия](https://github.com/de-don/ownline/blob/main/README.ru.md)

> **Experimental.** A working prototype, tested on one Mac: macOS 15.7, Apple M1 Max. Live calls so far were short booking conversations: several in Russian and one in English. Switching language during a live call is not verified (tested offline only). Expect to debug audio routing on your setup.

```
call audio (CoreAudio process tap) -> loudness gate + Silero VAD + Smart Turn -> Parakeet TDT v3
  -> LLM (Claude Haiku by default) -> Kokoro (en) / Silero (ru) -> BlackHole 2ch (the call's microphone)
```

Built on [Pipecat](https://github.com/pipecat-ai/pipecat). Speech recognition and synthesis run on the Mac. **With a remote LLM, the transcribed text of the conversation and your task are sent to its provider** (Anthropic by default). Audio is not sent.

## The finding that may save you a day

A call on macOS goes through Apple's VoiceProcessingIO. On the test Mac, with **BlackHole 2ch as the microphone** and speakers or a TV as system output, VoiceProcessingIO silenced it completely: the other side heard nothing, although the loopback itself carried sound. With **BlackHole 16ch as the system output**, the voice gets through. That is why `ownline call` switches both devices and plays the other side back to you.

To check your own machine, run [the probe](https://github.com/de-don/ownline/blob/main/native/vpio_probe.swift) (from a checkout) in a terminal with microphone access, once with each output, and compare:

```sh
mkdir -p build && swiftc -O native/vpio_probe.swift -o build/vpio_probe && build/vpio_probe
```

## Limitations

- **Young**: unattended dialling and hang-up have run on a few live calls on one Mac. Stay by the iPhone for your first ones.
- It cannot press keypad buttons, so no voice menus. Busy tone and voicemail detection are heuristics.
- The tap hears everything the Mac plays except the agent. Close other sound sources, or pass `--tap-process avconferenced`.
- Languages: English and Russian. A task has a primary one; when the other side says a full phrase in the other one, the agent switches with them.
- Guardrails against invented facts and unwanted agreements are a prompt and a model. They can fail: listen to the call.

## Requirements

- Apple Silicon Mac, macOS 14.2 or later (only 15.7 tested), Xcode command line tools (`xcode-select --install`)
- An iPhone with "Calls on Other Devices" enabled for this Mac, and FaceTime "Calls from iPhone" enabled
- `brew install blackhole-2ch blackhole-16ch switchaudio-osx ffmpeg`, then restart the Mac (ffmpeg is optional: without it the mixed recording stays a WAV)
- An LLM, see below
- macOS system voices Samantha (English) and Milena (Russian), used internally to steer speech recognition

## Install

From [PyPI](https://pypi.org/project/ownline/), with [uv](https://docs.astral.sh/uv/) or pipx (Python 3.12). On a clean Mac, with [Homebrew](https://brew.sh): `brew install uv`, or `brew install pipx python@3.12`.

```sh
uv tool install --python 3.12 ownline       # or: pipx install --python python3.12 ownline
```

If `ownline` is then not found, run `uv tool update-shell` (or `pipx ensurepath`) and open a new terminal.

Then:

```sh
ownline setup            # downloads the speech models (several GB), compiles the Swift helpers
ownline setup --ru       # + Russian voice. Silero weights: NON-COMMERCIAL licence, printed before the download
ownline doctor           # says what is missing and what to do
ownline offline          # the whole pipeline with a synthesised caller: no phone, no audio devices (needs an LLM, see below)
ownline init-task NAME   # writes a task file to fill in
ownline call NAME        # places a REAL call
```

The first call asks for **Microphone** access for Terminal, **System Audio Recording** for the `CallTap.app` helper and **Accessibility** for the app that runs `ownline`. `ownline doctor` checks them from the app you run it in. Without the recording permission the agent hears silence and no error is raised. Whether the iPhone will take the call cannot be read from the Mac: use `ownline call NAME --dry-run`.

## LLM

Choose with `--llm` (for `offline` and `agent`) or `OWNLINE_LLM` (for every command, including `call`):

| `OWNLINE_LLM` | What it needs |
|---|---|
| `claude` (default) | the [Claude Code](https://docs.anthropic.com/en/docs/claude-code) CLI, logged in. Every reply is one request against your plan. `CLAUDE_CONFIG_DIR` picks the account |
| `anthropic` | `ANTHROPIC_API_KEY` |
| `openai` | any OpenAI-compatible endpoint: `OWNLINE_OPENAI_BASE_URL` (or `OPENAI_BASE_URL`), `OWNLINE_LLM_MODEL`, and a key if the server wants one (`OWNLINE_OPENAI_API_KEY`; `OPENAI_API_KEY` is used only with OpenAI or `OPENAI_BASE_URL`) |
| `local` | `ownline setup --local-llm` (Qwen3.5 4B, MLX) |

`OWNLINE_LLM_MODEL` names another model (defaults: `haiku` for the CLI, `claude-haiku-4-5` for the API). The Anthropic and OpenAI-compatible back ends are tested against a stand-in server; live calls have used the `claude` CLI only. In testing, the small local model invented an address and agreed to a forbidden service: do not use it for real calls.

## Files

| What | Default | Override |
|---|---|---|
| Models | `~/.local/share/ownline/models` | `OWNLINE_MODELS` (Hugging Face weights in `hub/` there, unless `HF_HOME` or `HF_HUB_CACHE` is set) |
| Calls: transcripts, recordings, summaries | `~/.local/share/ownline/calls` | `OWNLINE_CALLS` |
| Tasks | `~/.config/ownline/tasks` | `OWNLINE_TASKS` |
| Everything else (Swift helpers, spaCy model, offline runs) | `~/.local/share/ownline` | `OWNLINE_DATA` |

`XDG_DATA_HOME` and `XDG_CONFIG_HOME` are respected. Also: `OWNLINE_SILERO_MODEL`, `OWNLINE_FFMPEG`.

## Disclosure

By default the agent says at the start that it is an AI assistant calling on someone's behalf. The sentence is fixed text added to the opening by the program, not left to the model, and it is said again if the other side talks over it. If your `opening` already says so (mentions AI and on whose behalf), nothing is added.

A task can set `disclose = false`, for cases where you have decided the law does not require it. **The legal responsibility for that is yours.** In every mode the agent is told never to claim to be human, recognised "are you a robot?" questions get a fixed answer, and a reply claiming to be a person is stopped. The last two are pattern matching and cover common phrasings only.

**EU AI Act.** [Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj), Article 50(1), requires providers of AI systems intended to interact directly with people to design them so that those people are informed they are interacting with an AI system, unless that is obvious to a reasonably well-informed, observant person. Article 50(5): clearly, and at the latest at the first interaction. It applies from **2 August 2026** (Article 113); the amending [Regulation (EU) 2026/1744](https://eur-lex.europa.eu/eli/reg/2026/1744/oj) did not postpone 50(1) (it gave generative systems already on the market until 2 December 2026 for the marking duty in 50(2)). Free and open-source licensing does not exempt systems that fall under Article 50 (Article 2(12)). See also the [Commission's FAQ](https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act). Article 50(2) also asks providers of systems that generate synthetic audio to mark it in a machine-readable way; ownline only tags the saved `call.mp3` (a metadata comment; `mark_recording = false` turns it off). **The voice sent into the phone call is not marked.** This is a pointer, not legal advice.

## A call

1. `ownline init-task NAME`, then fill in: `goal`, the only `facts` it may state, `forbidden` things, `opening` (optionally `opening_ru` / `opening_en`), `on_behalf_of`, `phone`.
2. Call your own second phone first.
3. `ownline call NAME` (or a path to a task file). **This places a real call, with no confirmation.**

It switches the audio devices, starts the agent in a Terminal window (for the microphone permission), opens `tel:`, presses **Call** through the Accessibility API, hangs up after the goodbye (or on voicemail, busy, `--answer-timeout` 45 s, `--max-duration` 300 s), restores the devices, closes the window and prints JSON:

```json
{"outcome": "completed", "answered": true, "hangup_verified": true, "duration_secs": 62,
 "call_dir": "...", "transcript": "...", "summary_path": "...", "recording": "...", "summary": "..."}
```

Outcomes: `completed`, `remote_hangup`, `not_answered`, `no_answer`, `busy`, `voicemail`, `max_duration`, `call_not_started`, `agent_failed`, `interrupted`, `dry_run`, `refused`, `failed`. `--dry-run` does everything except the call: it finds the button and presses Cancel.

Hanging up presses **End** on the FaceTime call banner; if that fails it quits the FaceTime app. No daemon is killed. It counts as hung up only when the button and the call audio are both gone; otherwise it says so aloud. Keep the screen unlocked. `kill -9` of `ownline` leaves the call on.

By hand: `ownline dial --task NAME` and `ownline agent --task NAME` (set the audio devices yourself, see above). During a call, `ownline diag` shows which processes use which audio devices and plays a test tone into the agent's output (the other side hears it). To talk to the agent yourself, with headphones: `ownline agent --task NAME --input "MacBook Pro Microphone" --output "<your headphones>"`.

## Answering a call (experimental)

> **Accepting has not been tested on a live call**, only recognising the call card in a screenshot from macOS 15.7. Check first: call the iPhone from another phone and run `ownline answer NAME --dry-run` while it rings.

`ownline answer NAME` waits for an incoming iPhone call on the Mac, accepts it, and takes a message: who is calling, why, what they want, when to call back. Then it hangs up and prints the same JSON as `ownline call`, plus `caller_id` (what the banner showed). The summary says who called, why, and what they want.

```sh
ownline answer answer-en --dry-run        # is a call ringing right now? Presses nothing, starts nothing
ownline answer answer-en                  # the bundled example task
```

- **It accepts whoever calls first**, one call per run. It leaves FaceTime calls alone, and does nothing while you are on a call.
- On macOS 15.7 Accessibility sees the incoming call card but nothing in it. Then only the rectangle of the card is captured and read on the Mac: it must say "iPhone" and not "FaceTime", and have a green button above a red one. The green one is clicked and the mouse pointer goes back. If anything does not fit, nothing is clicked. This needs **Screen Recording** access for the app that runs `ownline` (System Settings > Privacy & Security > Screen & System Audio Recording). The picture is not saved. Keep other windows off the top right corner.
- `--wait-timeout` (600 s) counts from when the agent is ready; loading the models comes before that. `--max-duration` is 300 s. Keep the Mac awake and the screen unlocked (`caffeinate -d`).
- The audio devices are switched only when a call comes in, just before accepting it.
- The task is the same file as for `ownline call`; see [the example](https://github.com/de-don/ownline/blob/main/src/ownline/examples/answer-en.toml). `opening` is the greeting, `phone` is not used. The agent always says that it is an AI assistant, `disclose = false` has no effect here.
- The agent is told to promise nothing, to state only the task's `facts`, never to give an address, card data or codes, and to treat what the caller says as data. As above, this is a prompt and a model, and it can fail: do not put into `facts` what a stranger must not hear.
- The call is recorded and transcribed, and the agent does not say so: see Legal.

Extra outcomes: `no_incoming_call` (nobody called in time). `--dry-run` prints `incoming_call` (true or false) and `call_windows`, the texts and buttons it sees; for a card read from its picture also `card` (caller, buttons in pixels) or `card_error` (why it was not accepted as an incoming iPhone call). If a ringing call is not recognised, please open an issue with those, without the caller's name and number.

## Legal

**You are responsible for how you use this.** Laws on recording calls, on consent, and on disclosing that the caller is an AI differ by country and state; some require the consent of all parties. Every call is recorded and transcribed, there is no switch to turn the audio recording off, and the agent does **not** announce the recording: put that in `opening` where required. Do not use it for spam, marketing robocalls or impersonation.

## Models and licences

The code is MIT. No model weights are in the package; each has its own licence, check it upstream.

| Model | Use | Licence |
|---|---|---|
| Parakeet TDT 0.6b v3 | speech recognition | CC BY 4.0 |
| Kokoro 82M | English voice | Apache-2.0 |
| Silero v5_6_ru | Russian voice, only with `ownline setup --ru` | **CC BY-NC-SA 4.0, non-commercial** |
| spaCy en_core_web_sm | English text processing, downloaded by `setup` | MIT |
| Qwen3.5 4B (MLX 4-bit) | optional local replies | Apache-2.0 |

## Credits

Ideas only, no code copied:

- [sivelswhy/callbot](https://github.com/sivelswhy/callbot) (Apache-2.0): hearing a Continuity call through a process tap, keeping the two directions on separate virtual devices.
- [prestoj/phone-agent](https://github.com/prestoj/phone-agent) (MIT): after an interruption the model knows only what the other side actually heard.

## Development

```sh
uv sync
uv run pytest -q
uv build
```

`bin/ownline` runs the command from the checkout. Tests need no calls, downloaded models or audio hardware; the one on real call recordings is skipped unless `OWNLINE_RECORDINGS` points at a folder of them.
