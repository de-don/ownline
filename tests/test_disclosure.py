"""The agent says it is an AI unless the task turns that off, and never claims to be human."""
import pytest
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext

from ownline.paths import EXAMPLES
from ownline.rules import claims_human, disclosed, fixed_answer, says_disclosure, system_prompt
from ownline.task import Task, load_task
from test_language import talk

RU = dict(language="ru", goal="x", opening="Здравствуйте! Хочу записаться.", on_behalf_of="Ивана")
EN = dict(language="en", goal="x", opening="Hi! A table for two?", on_behalf_of="Alex")
SAID_RU = "Здравствуйте! Это ассистент с искусственным интеллектом, звоню по поручению Ивана. Хочу записаться."


def test_the_opening_discloses_by_default():
    assert disclosed(Task(**RU), "ru", RU["opening"]) == SAID_RU
    assert disclosed(Task(**EN), "en", EN["opening"]) == "Hi! I'm an AI assistant calling on behalf of Alex. A table for two?"
    brain, llm, switched, said = talk(Task(**RU), ["Алло"])
    assert said == [SAID_RU]


def test_a_name_the_voice_cannot_read_is_left_out():
    assert "someone's behalf" in disclosed(Task(**RU), "en", "Hi!")


def test_an_opening_that_already_says_it_is_not_doubled():
    text = "Hi, this is Alex's AI assistant. A table for two?"
    assert disclosed(Task(**EN), "en", text) == text
    # "assistant" alone does not say it is an AI
    assert disclosed(Task(**EN), "en", "Hi, I am Alex's assistant.") != "Hi, I am Alex's assistant."


def test_disclose_false_leaves_the_opening_alone():
    brain, llm, switched, said = talk(Task(**RU, disclose=False), ["Алло"])
    assert said == [RU["opening"]]


def test_without_an_opening_the_disclosure_comes_first():
    brain, llm, switched, said = talk(Task(language="en", goal="x"), ["Good evening, how can I help you?"])
    assert said == ["I'm an AI assistant calling on someone's behalf."]
    assert llm.asked == ["Good evening, how can I help you?"]


def test_a_translated_opening_follows_a_fixed_disclosure():
    brain, llm, switched, said = talk(Task(**RU), ["Good evening, how can I help you?"])
    assert said == ["I'm an AI assistant calling on someone's behalf."] and "NOT been said" in llm.notes[-1]


def test_cut_off_before_the_disclosure_it_is_said_again():
    brain, llm, switched, said = talk(Task(**RU), ["Алло"])
    brain.interrupted("Здравствуйте!")
    brain.llm.heard_only = lambda heard: None
    brain._seen = 0

    async def again():
        sent = []
        brain._say = lambda text, **kw: _record(sent, text)
        brain._stream = lambda message, phrases: _record([], message)
        await brain._answer("Что вы хотели?")
        await brain._answer("Ещё раз?")
        return sent

    import asyncio
    brain.record.debug = lambda data: None
    sent = asyncio.run(again())
    assert len(sent) == 1 and says_disclosure(sent[0])


async def _record(sent, text):
    sent.append(text)


@pytest.mark.parametrize("disclose", [True, False])
def test_never_claims_to_be_human_in_any_mode(disclose):
    task = Task(**EN, disclose=disclose)
    assert "Never claim or imply that you are a human" in system_prompt(task)
    assert "You are an AI assistant" in system_prompt(task)
    for language, question in (("en", "Are you a real person?"), ("ru", "Вы человек?")):
        answer = fixed_answer(language, question)
        assert ("AI" in answer or "искусственным интеллектом" in answer) and not claims_human(answer)


def test_a_claim_to_be_human_is_noticed():
    for text in ("Да, я человек.", "Я живой человек!", "Yes, I'm a real person.", "I am human."):
        assert claims_human(text), text
    for text in ("Нет, я не человек.", "I'm not a human.", "Я человека не знаю.", "I'm an AI assistant."):
        assert not claims_human(text), text


@pytest.mark.parametrize("value", ['"false"', "0"])
def test_disclose_must_be_a_boolean(tmp_path, value):
    path = tmp_path / "t.toml"
    path.write_text(f'language = "en"\ngoal = "x"\ndisclose = {value}\n')
    with pytest.raises(ValueError):
        load_task(path)


def test_the_examples_disclose():
    assert all(load_task(EXAMPLES / f"{n}.toml").disclose for n in ("booking-en", "booking-ru"))
