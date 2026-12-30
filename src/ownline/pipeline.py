"""audio in -> VAD / Smart Turn -> Parakeet -> LLM -> Kokoro or Silero -> audio out, on Pipecat."""
import asyncio
import random
import time
from collections.abc import AsyncGenerator

import numpy as np
from loguru import logger
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndWorkerFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import STTSettings, TTSSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.tts_service import TTSService
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.time import time_now_iso8601

from .gate import Gate, GatedSilero
from .language import LANGUAGES, phrase_language, script_language
from .record import Record
from .rules import (PHRASES, Marker, claims_human, disclosed, disclosure, fixed_answer, has_card_number, is_voicemail,
                    opening_note, phrases_for, says_disclosure, says_goodbye, switch_note, system_prompt)
from .speech import TTS_RATE, UNCLEAR, Parakeet, Voice, from_pcm16, to_pcm16
from .task import Task

FILLER_SECS = 1.3        # no word from the model by then: say a filler (Haiku usually answers in ~0.9 s)
LLM_TIMEOUT_SECS = 15
OPENING_AFTER_SECS = 2.0 # the call is answered and nobody speaks: say the opening anyway
NOISE_OPENING_SECS = 3.0 # their sound stopped and no transcript came: say the opening
RING_GAP_SECS = 4.5      # longer than the silence between two ringback tones
VAD_STOP_SECS = 0.2      # then Smart Turn judges whether the sentence is over ...
TURN_MAX_SECS = 1.2      # ... and this much silence ends the turn anyway
NUDGE_AFTER_SECS = 7.0   # no answer this long after our words: ask once whether they are there
# Short words ("да") on a quiet line: Pipecat's defaults (0.2 s, volume 0.6) missed half of them
VAD_START_SECS = 0.1
VAD_MIN_VOLUME = 0.2


class Timing:
    """When each stage of a turn happened, for the latency report."""

    def __init__(self) -> None:
        self.turns: list[dict] = []
        self.current: dict = {}

    def mark(self, stage: str) -> None:
        self.current.setdefault(stage, time.monotonic())

    def speech_stopped(self) -> None:
        if "llm_start" in self.current or not self.current:
            self.current = {}
            self.turns.append(self.current)
        self.current["vad_stop"] = time.monotonic()      # the last pause of the turn counts
        self.current.pop("stt_done", None)


class STT(SegmentedSTTService):
    wants_wav_segments = False
    segment_sample_rate = 16000

    def __init__(self, model: Parakeet, timing: Timing, gate: Gate) -> None:
        # ttfs_p99_latency: how long the end of a turn may wait for this transcript
        super().__init__(ttfs_p99_latency=2.0, settings=STTSettings(model="parakeet-tdt-0.6b-v3", language=None))
        self._parakeet, self._timing, self._gate = model, timing, gate

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self._timing.speech_stopped()
        await super().process_frame(frame, direction)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        text = await self._parakeet.transcribe(from_pcm16(audio))
        self._timing.mark("stt_done")
        text = text or UNCLEAR
        if not self._gate.segment(np.frombuffer(audio, dtype=np.int16), text != UNCLEAR):
            logger.info("noise, not speech: ignored")
            return
        # speech: an unclear result must still reach the brain, or the agent stays silent
        yield TranscriptionFrame(text, "", time_now_iso8601())


class TTS(TTSService):
    """Speaks each text with the voice that can read its letters, so a phrase queued before a switch stays right."""

    def __init__(self, voices: dict[str, Voice], language: str, timing: Timing) -> None:
        voice = voices[language]
        super().__init__(sample_rate=TTS_RATE, push_start_frame=True, push_stop_frames=True,
                         stop_frame_timeout_s=0.3,
                         settings=TTSSettings(model=voice.language, voice=voice.voice, language=None))
        self._voices, self._timing = voices, timing
        self.language = language               # of the call right now
        self.cache: dict[str, bytes] = {}

    def _voice(self, text: str) -> Voice:
        return self._voices.get(script_language(text, self.language)) or self._voices[self.language]

    async def prepare(self, phrases: list[str]) -> None:
        """Synthesise fixed phrases before the call, so they start at once."""
        for text in phrases:
            if text:
                self.cache[text] = to_pcm16(await self._voice(text).synth(text))

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        audio = self.cache.get(text.strip())
        filler = audio is not None and any(text.strip() in p["fillers"] for p in PHRASES.values())
        if audio is None:
            self._timing.mark("tts_start")
            audio = to_pcm16(await self._voice(text).synth(text))
        if audio:
            self._timing.mark("filler" if filler else "tts_done")
            yield TTSAudioRawFrame(audio=audio, sample_rate=TTS_RATE, num_channels=1, context_id=context_id)


class Brain(FrameProcessor):
    """Turns what the other side said into what to say: fixed answers first, otherwise the LLM."""

    def __init__(self, task: Task, llm, record: Record, timing: Timing, filler_secs: float = FILLER_SECS,
                 nudge_secs: float = NUDGE_AFTER_SECS, gate: Gate | None = None,
                 languages: tuple[str, ...] = tuple(LANGUAGES), on_language=None) -> None:
        super().__init__()
        self.gate = gate or Gate()
        self._asked_repeat = False     # once, until something intelligible arrives
        self.task, self.llm, self.record, self.timing = task, llm, record, timing
        self.filler_secs, self.nudge_secs = filler_secs, nudge_secs
        self._nudge_timer = None
        self._nudged = False           # once, until something intelligible arrives
        self._thinking = False         # a reply is on its way: the silence is ours
        self.ended = False
        self.voicemail = False
        self._heard = 0                # their intelligible turns
        self._seen = 0                 # messages of the context already dealt with
        self._opening = task.opening or (disclosure(task, task.language) if task.disclose else "")   # not said yet
        self._redisclose = False       # they cut in before the disclosure was out
        self._said_disclosure = False
        self.language = task.language  # spoken right now
        self.languages, self.on_language = languages, on_language
        self._fillers: list[str] = []
        self._opening_due: float | None = None      # None: the call has not started
        self._opening_timer = None
        self._someone_spoke = False

    def answered(self, after: float = OPENING_AFTER_SECS) -> None:
        """The call was picked up: say the opening if nobody has spoken `after` seconds from now."""
        if self._someone_spoke or not self._opening or self._opening_timer:
            return
        self._opening_due = time.monotonic() + after
        self._opening_timer = self.create_task(self._open_the_call())

    def ringback(self) -> None:
        """A ringback tone: not picked up after all, so the silence only counts after the last one."""
        if self._opening_due is not None:
            self._opening_due = max(self._opening_due, time.monotonic() + RING_GAP_SECS)

    async def _open_the_call(self) -> None:
        while (wait := self._opening_due - time.monotonic()) > 0:
            await asyncio.sleep(wait)
        if not self._someone_spoke and self._opening:
            await self._open_with("(silence)")

    async def _open_with(self, heard: str) -> None:
        """Say the opening in the language of the call: word for word if the task has it, else translated. The
        disclosure is in it, or is said first, in fixed words that do not depend on the model."""
        language = self.language
        if not self.task.opening:                   # nothing to open with but the disclosure
            self._opening = ""
            text = disclosure(self.task, language)
            if heard == "(silence)":
                self.llm.remember(heard, text)
                await self._say(text)
            else:
                await self._say(text)
                self.llm.note(f'You have just said: "{text}"')
                if heard != UNCLEAR:
                    await self._stream(heard, self._phrases(language))
        elif text := self.task.opening_in(language):
            text = disclosed(self.task, language, text)
            self._opening = ""
            self.llm.remember(heard, text)
            await self._say(text)
        else:
            if self.task.disclose:
                await self._say(disclosure(self.task, language))
            self.llm.note(opening_note(self.task, language))
            await self._stream(heard, self._phrases(language))
            self._opening = ""      # not reached if they cut in before a word of it: then it is still to be said

    def interrupted(self, heard: str) -> None:
        """Our words were cut off after `heard`."""
        self.llm.heard_only(heard)
        if self.task.disclose and not self._said_disclosure and not says_disclosure(heard):
            self._redisclose = True

    def spoke(self, text: str) -> None:
        """A turn of ours played to the end."""
        if says_disclosure(text):
            self._said_disclosure, self._redisclose = True, False

    def _phrases(self, language: str) -> dict:
        return phrases_for(language, self.task.incoming)

    def _is_voicemail(self, heard: str) -> bool:
        """Somebody who calls us is not a machine we reached: "can I leave a message?" is a person."""
        return not self.task.incoming and is_voicemail(heard)

    def _follow(self, heard: str) -> None:
        """Change the language when they clearly speak the other one."""
        language = phrase_language(heard)
        if language in (None, self.language) or language not in self.languages or self._is_voicemail(heard):
            return
        self.language = language
        self._fillers = []
        if self.on_language:
            self.on_language(language)
        self.llm.note(switch_note(language, self.task.incoming))
        self.record.add("system", f"language switched to {LANGUAGES[language]}")

    async def _stop_nudge(self) -> None:
        timer, self._nudge_timer = self._nudge_timer, None
        if timer:
            await self.cancel_task(timer)

    async def _nudge(self) -> None:
        await asyncio.sleep(self.nudge_secs)
        self._nudge_timer = None
        if self.ended or self._thinking:
            return
        self._nudged = True
        text = self._phrases(self.language)["nudge"]
        self.llm.remember("(silence)", text)
        self.record.add("agent", text)
        await self._say(text, in_context=False)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, (VADUserStartedSpeakingFrame, BotStartedSpeakingFrame, BotStoppedSpeakingFrame)):
            await self._stop_nudge()
        if isinstance(frame, (BotStartedSpeakingFrame, BotStoppedSpeakingFrame)):
            self.gate.bot_speaking = isinstance(frame, BotStartedSpeakingFrame)
        # also after their sound: if it turns out to be noise, nothing else would break the silence
        if isinstance(frame, (BotStoppedSpeakingFrame, VADUserStoppedSpeakingFrame)) and not (self.ended or self._nudged):
            await self._stop_nudge()
            self._nudge_timer = self.create_task(self._nudge())
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._someone_spoke = True
            if self._opening_timer and self._opening:     # they speak first: the opening is the reply to them
                await self.cancel_task(self._opening_timer)
        elif isinstance(frame, VADUserStoppedSpeakingFrame) and self._opening_timer and self._opening:
            self._someone_spoke, self._opening_timer = False, None   # noise gets no transcript: open anyway
            self.answered(NOISE_OPENING_SECS)
        if isinstance(frame, LLMContextFrame):
            messages = frame.context.get_messages()
            new = [m["content"] for m in messages[self._seen:] if m.get("role") == "user" and isinstance(m.get("content"), str)]
            self._seen = len(messages)
            self._thinking = True
            try:
                await self._answer(" ".join(new).strip())
            finally:
                self._thinking = False
        else:
            await self.push_frame(frame, direction)

    async def _say(self, text: str, in_context: bool = True) -> None:
        await self.push_frame(TTSSpeakFrame(text, append_to_context=in_context))

    async def _answer(self, heard: str) -> None:
        if self.ended:
            return
        clear = " ".join(heard.replace(UNCLEAR, " ").split())
        if not any(c.isalnum() for c in clear):
            self.record.add("them", UNCLEAR)
            if self._opening:        # most likely their "алло": answer with why we call
                await self._open_with(UNCLEAR)
            elif not self._asked_repeat:
                self._asked_repeat = True
                repeat = self._phrases(self.language)["repeat"]
                self.record.add("agent", repeat)
                await self._say(repeat, in_context=False)
            return
        heard = clear
        self._asked_repeat = self._nudged = False
        self.record.add("them", heard)
        self._heard += 1
        if self._heard <= 3 and self._is_voicemail(heard):     # later it is more likely a person talking about messages
            self.record.add("system", "voicemail or announcement: ending without a word")
            self.ended = self.voicemail = True
            await self.push_frame(EndWorkerFrame(), FrameDirection.DOWNSTREAM)
            return
        self._follow(heard)
        self.timing.mark("llm_start")
        fixed = fixed_answer(self.language, heard, self.task.incoming)
        if fixed:
            self.llm.remember(heard, fixed)
            await self._say(fixed)
        elif self._opening:
            await self._open_with(heard)
        else:
            if self._redisclose:
                self._redisclose = False
                await self._say(disclosure(self.task, self.language))
            await self._stream(heard, self._phrases(self.language))

    async def _fill(self) -> None:
        await asyncio.sleep(self.filler_secs)
        if not self._fillers:
            fillers = self._phrases(self.language)["fillers"]
            self._fillers = random.sample(fillers, len(fillers))
        await self._say(self._fillers.pop(), in_context=False)

    async def _stream(self, message: str, phrases: dict) -> None:
        marker, started, said, raw = Marker(), False, "", ""
        filler = self.create_task(self._fill())
        try:
            async with asyncio.timeout(LLM_TIMEOUT_SECS):
                async for piece in self.llm.reply(message):
                    self.timing.mark("llm_first_token")
                    raw += piece
                    piece = marker.feed(piece)
                    if not piece:
                        continue
                    if not started:
                        await self.cancel_task(filler)
                        await self.push_frame(LLMFullResponseStartFrame())
                        started = True
                    said += piece
                    if claims_human(said):
                        logger.error("the reply claimed to be a human and was stopped")
                        await self._say(phrases["honest"])
                        break
                    if has_card_number(said):
                        logger.error("the reply held a card-like number and was stopped")
                        await self._say(phrases["no_card"])
                        break
                    await self.push_frame(LLMTextFrame(piece))
        except asyncio.CancelledError:  # they spoke again before a word of the reply was out
            if not started:
                self.llm.heard_only("")
            raise
        except Exception as e:  # a call must not go silent because the model failed
            logger.error(f"LLM failed: {type(e).__name__}: {e}")
            self.record.add("system", f"LLM failed: {type(e).__name__}")
            await self._say(phrases["error"] if not said else phrases["repeat"])
        finally:
            await self.cancel_task(filler)
            self.record.debug({"to_llm": message, "from_llm": raw})
        if started:
            await self.push_frame(LLMFullResponseEndFrame())
        if marker.found and not says_goodbye(said):
            logger.warning("the model marked the end without saying goodbye: the call goes on")
            if not said.strip():
                await self._say(phrases["repeat"], in_context=False)
        elif marker.found:
            self.ended = True
            await self.push_frame(EndWorkerFrame(), FrameDirection.DOWNSTREAM)   # after the goodbye has played


class CallPipeline:
    """The models of a call, loaded before it starts, and the Pipecat worker that runs it."""

    def __init__(self, task: Task, llm, record: Record, voice_in: Parakeet | None = None,
                 voice_out: Voice | None = None, filler_secs: float = FILLER_SECS) -> None:
        self.task, self.llm, self.record = task, llm, record
        self.timing = Timing()
        self.parakeet = voice_in or Parakeet()
        self.parakeet.language = task.language
        self.voice = voice_out or Voice(task.language)
        self.voices = {task.language: self.voice}
        self.filler_secs = filler_secs

    async def load(self) -> None:
        await self.parakeet.load()
        await self.voice.load()
        other = Voice("en" if self.task.language == "ru" else "ru")
        try:                    # loaded now: there is no time for it in the middle of a call
            await other.load()
            self.voices[other.language] = other
        except Exception as e:  # the call still works, in one language
            logger.warning(f"no {LANGUAGES[other.language]} voice, the language will not switch: {e}")
        await self.llm.start()
        self.tts = TTS(self.voices, self.task.language, self.timing)
        await self.tts.prepare([text for language in self.voices for text in (
            *PHRASES[language]["fillers"],
            *(phrases_for(language, self.task.incoming)[k] for k in ("honest", "no_card", "repeat", "error", "nudge")),
            disclosure(self.task, language) if self.task.disclose else "",
            disclosed(self.task, language, self.task.opening_in(language)) if self.task.opening_in(language) else "")])

    def _switch(self, language: str) -> None:
        self.parakeet.language = self.tts.language = language

    def worker(self, source: FrameProcessor, sink: FrameProcessor) -> PipelineWorker:
        gate = Gate()
        brain = self.brain = Brain(self.task, self.llm, self.record, self.timing, self.filler_secs, gate=gate,
                                   languages=tuple(self.voices), on_language=self._switch)
        stop = TurnAnalyzerUserTurnStopStrategy(
            turn_analyzer=LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=TURN_MAX_SECS)))
        user, assistant = LLMContextAggregatorPair(LLMContext(), user_params=LLMUserAggregatorParams(
            vad_analyzer=GatedSilero(gate, params=VADParams(
                start_secs=VAD_START_SECS, stop_secs=VAD_STOP_SECS, min_volume=VAD_MIN_VOLUME)),
            user_turn_strategies=UserTurnStrategies(stop=[stop])))

        @assistant.event_handler("on_assistant_turn_stopped")
        async def spoken(_, message):
            interrupted = bool(getattr(message, "interrupted", False))
            if message.content or interrupted:        # cut off before its first sentence was out
                self.record.add("agent", message.content or "(interrupted mid-word)", **({"interrupted": True} if interrupted else {}))
            if interrupted:
                brain.interrupted(message.content or "")
            else:
                brain.spoke(message.content or "")

        return PipelineWorker(Pipeline([source, STT(self.parakeet, self.timing, gate), user, brain, self.tts, sink, assistant]),
                              enable_rtvi=False, idle_timeout_secs=None)


def setup_logging(verbose: bool = False) -> None:
    import sys

    logger.remove()
    logger.add(sys.stderr, filter={"": "INFO", "pipecat": "DEBUG" if verbose else "ERROR"},
               backtrace=False, diagnose=False)


__all__ = ["CallPipeline", "setup_logging", "system_prompt"]
