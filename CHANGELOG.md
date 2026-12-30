# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.3.0] - 2026-12-30

### Added
- `ownline answer TASK` (experimental: tested with one live call on macOS 15.7): waits for an incoming iPhone call, accepts it, says it is an AI assistant, takes a message and hangs up. The summary says who called, why, and what they want. `--dry-run` only reports whether a call is ringing.
- `ownline answer` reads the incoming call card from its picture (text recognition and button colours, on the Mac) when Accessibility shows no buttons in it, as on macOS 15.7, and clicks the green button. This needs the Screen Recording permission; `ownline doctor` checks it.
- Example task `answer-en`.

### Changed
- The agent decides small choices by itself (where to sit, a slot's length limit) instead of putting the call on hold.
- A time outside the task is declined, no name is left for it, and the summary reports the offer.
- With nothing free it asks once when there is a free time.
- The summary lists offers that were not taken and choices made on the person's behalf.

## [0.2.1] - 2026-12-24

### Fixed

- `ownline offline` and `ownline agent` without a usable LLM (no `claude` CLI, no API key) say what is missing instead of loading the models and ending in a traceback.
- `ownline offline` before `ownline setup` crashed with `NameError` instead of saying to run `setup`.
- README: how to get uv or pipx with Python 3.12 on a clean Mac, the PATH step, and that `offline` needs an LLM.

### Added

- A CI check of a fresh install from PyPI on a clean macOS runner (weekly and after each release).

- Demo video (scripted, synthetic voices) at the top of both READMEs.

## [0.2.0] - 2026-12-24

First release on PyPI.

### Changed (breaking)

- Installable package (src layout): one `ownline` command. `run.py`, `offline.py`, `diag.py`, `dial.py`, `call.sh` and `scripts/download_models.py` became `ownline agent / offline / diag / dial / setup`.
- Models, calls, tasks and build products moved from the repository to XDG-style user directories; example tasks ship inside the package.
- The agent now says at the start that it is an AI assistant calling on someone's behalf. `disclose = false` in a task turns that off.

### Added

- `call.mp3` is tagged as containing AI-generated speech; `mark_recording = false` turns it off.
- `ownline setup`, `ownline doctor`, `ownline init-task`.
- LLM back ends: Anthropic API and any OpenAI-compatible endpoint (`OWNLINE_LLM`).
- A reply that claims to be a human is replaced by the honest answer.
- GitHub Actions CI on macOS.

### Also

- Shorter Russian AI disclosure; the model decides how to end a call and no longer tacks the name onto the goodbye.
- An English call verified live (macOS 15.7); live language switching is not verified.
- The agent follows the other side from Russian to English and back: replies, fixed phrases, fillers, voice and speech recognition. Only a full phrase switches it, not a single word, a name or a recorded message. Both voices are loaded before the call.
- Optional `opening_ru` / `opening_en` in a task; without one the model translates `opening`.
- `ownline call`: unattended call with automatic dialling and hang-up, JSON result; busy and voicemail detection.
- Automatic hang-up verified on a live call (macOS 15.7).
- `ROADMAP.md`.
- The agent no longer proposes a day, time, place or price that is not in the task.

## [0.1.0] - 2026-12-24

First version.

- Supervised outgoing calls through an iPhone (Continuity), dialled by a person.
- Call audio capture with a CoreAudio process tap; the agent speaks into BlackHole.
- Local speech: Parakeet TDT v3, Kokoro (English), Silero (Russian); replies from Claude Haiku via the `claude` CLI or a local MLX model.
- Turn taking with Silero VAD, Smart Turn and a loudness gate; interruption; fixed answers for "are you a robot?" and card requests.
- Task files, transcripts, call recording and summary; offline run without audio devices.
