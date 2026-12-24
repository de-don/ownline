"""Which language the other side speaks, judged only from a full phrase that is certainly in it."""
import re

LANGUAGES = {"ru": "Russian", "en": "English"}
MIN_WORDS = 3          # not counting the words below that both sides of any call say
_FILLERS = set("okay ok yes yeah yep no hello hi hey bye um uh hmm mm ah oh so well "
               "да нет алло але ага угу ок окей мм эм ну так э а".split())
# Names, brands and addresses hold none of these, so a list of them is not a phrase
_COMMON = {
    "en": set("i you we they he she it is are am was be do does did have has had can could would will may the a an "
              "to of for on in at with and or but not this that what which who when where how there here my your our "
              "me us them please sorry thank thanks help want need like speak english hear understand call calling "
              "good morning afternoon evening time today tomorrow moment wait hold minute don't i'm it's we're "
              "you're we've i'll we'll can't".split()),
    "ru": set("я ты вы мы он она они это что как где когда кто какой какое какие не на в во у с со к по за для вам вас "
              "мне меня нам нас вами есть можно нужно могу можем хотите хотел будет будем был пожалуйста здравствуйте "
              "добрый доброе день вечер утро спасибо извините слушаю говорите подождите сейчас чем помочь время "
              "сегодня завтра давайте или но если уже ещё еще только очень хорошо вот там тут".split()),
}
_NEEDED = {"en": 2, "ru": 1}      # Cyrillic is by itself strong evidence, Latin letters are not
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[А-Яа-яЁё]+")
# Recorded network messages, often in another language than the person's. These only keep the language as it is.
_ANNOUNCEMENT = re.compile(
    r"cannot be (reached|connected)|try (again|your call) later|currently (unavailable|busy)|switched off"
    r"|your call (is|has|may|will)|please hold the line|press (one|two|zero|\d)|нажмите|ваш звонок|оставайтесь на линии"
    r"|аппарат абонента|перезвоните позже", re.IGNORECASE)


def phrase_language(text: str) -> str | None:
    """"ru" or "en" for a full intelligible phrase in it; None for anything that proves nothing."""
    if _ANNOUNCEMENT.search(text):
        return None
    words = _WORD.findall(text.lower().replace("\u2019", "'"))
    for language in LANGUAGES:
        own = [w for w in words if bool(re.match("[а-яё]", w)) == (language == "ru")]
        said = [w for w in own if w not in _FILLERS]
        if len(said) >= MIN_WORDS and len(own) >= 0.75 * len(words) \
                and len(set(said) & _COMMON[language]) >= _NEEDED[language]:
            return language
    return None


def script_language(text: str, default: str) -> str:
    """The voice that can read `text`: by its letters, `default` when it has none."""
    if re.search("[А-Яа-яЁё]", text):
        return "ru"
    return "en" if re.search("[A-Za-z]", text) else default
