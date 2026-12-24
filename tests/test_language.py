"""Switching between Russian and English: what counts as proof, and what changes with it."""
import asyncio

import pytest
from pipecat.frames.frames import LLMContextFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.workers.runner import WorkerRunner

from ownline.language import phrase_language, script_language
from ownline.pipeline import TTS, Brain, Timing
from ownline.rules import PHRASES
from ownline.task import Task


@pytest.mark.parametrize("text", [
    "Good evening, how can I help you?", "Sorry, I don't speak Russian.", "We have three or five o'clock on Friday."])
def test_english_phrases(text):
    assert phrase_language(text) == "en"


@pytest.mark.parametrize("text", [
    "Салон красоты, здравствуйте, чем могу помочь?", "Подождите, пожалуйста, сейчас посмотрю.",
    "Давайте лучше по-русски."])
def test_russian_phrases(text):
    assert phrase_language(text) == "ru"


@pytest.mark.parametrize("text", [
    "Okay.", "Okay, okay, yes.", "Да, да, алло.", "Thank you.", "John Michael Smith.", "Luigi's Pizza Palace Nicosia",
    "Иван Петрович Сидоров", "(unintelligible)", "Mm hmm uh okay.", "Да, вот мой email john at mail dot com",
    "The subscriber cannot be reached, please try again later.", "Your call is important to us, please hold."])
def test_what_proves_nothing(text):
    assert phrase_language(text) is None


def test_voice_by_letters():
    assert (script_language("Мм.", "en"), script_language("Okay.", "ru"), script_language("7:30", "ru")) == \
        ("ru", "en", "ru")


class Llm:
    def __init__(self):
        self.notes, self.asked = [], []

    def remember(self, heard, said):
        pass

    def note(self, text):
        self.notes.append(text)

    def heard_only(self, heard):
        pass

    async def reply(self, text):
        self.asked.append(text)
        yield "Fine."


class Record:
    def add(self, who, text, **extra):
        pass

    def debug(self, data):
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


def talk(task, turns, **kwargs):
    llm, switched, sink = Llm(), [], Sink()
    brain = Brain(task, llm, Record(), Timing(), nudge_secs=30, on_language=switched.append, **kwargs)

    async def go():
        worker = PipelineWorker(Pipeline([brain, sink]), enable_rtvi=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        await asyncio.sleep(0.3)
        for text in turns:
            await worker.queue_frame(LLMContextFrame(LLMContext([{"role": "user", "content": text}])))
            await asyncio.sleep(0.3)
            brain._seen = 0
        await worker.cancel()
        await asyncio.wait_for(running, 5)

    asyncio.run(go())
    return brain, llm, switched, sink.said


RU = dict(language="ru", goal="x", opening="Здравствуйте!", disclose=False)
ENGLISH = "Good evening, how can I help you?"


def test_first_phrase_in_english_gets_the_english_opening():
    brain, llm, switched, said = talk(Task(**RU, opening_en="Hi!"), [ENGLISH])
    assert said == ["Hi!"] and switched == ["en"] and not llm.asked


def test_without_an_english_opening_the_model_translates_it():
    brain, llm, switched, said = talk(Task(**RU), [ENGLISH])
    assert llm.asked == [ENGLISH] and said == []
    assert "NOT been said" in llm.notes[-1] and "Здравствуйте!" in llm.notes[-1]


def test_one_word_and_voicemail_do_not_switch():
    brain, llm, switched, said = talk(Task(**RU), ["Okay.", "Please leave a message after the tone."])
    assert said == ["Здравствуйте!"] and switched == [] and brain.voicemail


def test_switch_stays_and_comes_back():
    robot = "Are you a robot?"
    brain, llm, switched, said = talk(Task(**RU), [
        "Алло", ENGLISH, "Да.", robot, "Давайте лучше по-русски, пожалуйста.", "Вы робот?"])
    assert switched == ["en", "ru"]
    assert said == ["Здравствуйте!", PHRASES["en"]["honest"], PHRASES["ru"]["honest"]]


def test_english_task_switches_to_russian():
    brain, llm, switched, said = talk(Task(language="en", goal="x", opening="Hi!", opening_ru="Привет!", disclose=False),
                                      ["Добрый вечер, чем я могу вам помочь?"])
    assert switched == ["ru"] and said == ["Привет!"]


def test_no_switch_without_the_other_voice():
    brain, llm, switched, said = talk(Task(**RU), [ENGLISH], languages=("ru",))
    assert switched == [] and said == ["Здравствуйте!"]


def test_tts_takes_the_voice_that_reads_the_text():
    class Fake:
        def __init__(self, language):
            self.language = self.voice = language

    tts = TTS({"ru": Fake("ru"), "en": Fake("en")}, "ru", Timing())
    assert [tts._voice(t).language for t in ("Так.", "Okay.", "15:00")] == ["ru", "en", "ru"]
    tts.language = "en"
    assert tts._voice("15:00").language == "en"
