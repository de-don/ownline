"""The task of one call: what to achieve, what may be said, what must not happen."""
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Task:
    language: str                      # "ru" or "en"
    goal: str
    on_behalf_of: str = ""             # who the agent calls for; empty: not named
    facts: list[str] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    opening: str = ""                  # said word for word after the other side's first words
    phone: str = ""                    # for `ownline call` and `ownline dial`
    opening_ru: str = ""               # the opening if they speak Russian; empty: the model translates `opening`
    opening_en: str = ""               # the same for English
    disclose: bool = True              # say up front that an AI assistant is calling; see README before turning off
    mark_recording: bool = True        # tag call.mp3 as containing AI-generated speech
    incoming: bool = False             # they called us: set by `ownline answer`, not a key of the task file

    def opening_in(self, language: str) -> str:
        """The exact opening line in `language`, or "" when the task has none for it."""
        return getattr(self, f"opening_{language}") or (self.opening if language == self.language else "")

    def __post_init__(self) -> None:
        if not isinstance(self.disclose, bool):
            raise ValueError("disclose must be true or false, without quotes")
        if not isinstance(self.mark_recording, bool):
            raise ValueError("mark_recording must be true or false, without quotes")
        if self.language not in ("ru", "en"):
            raise ValueError(f"language must be 'ru' or 'en', not {self.language!r}")
        if not self.goal.strip():
            raise ValueError("the task needs a goal")
        if not self.opening:           # opening_ru / opening_en alone is enough
            object.__setattr__(self, "opening", getattr(self, f"opening_{self.language}"))
        for name in ("facts", "forbidden"):
            if not all(isinstance(x, str) for x in getattr(self, name)):
                raise ValueError(f"{name} must be a list of strings")


def load_task(path: str | Path) -> Task:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    unknown = set(data) - (set(Task.__dataclass_fields__) - {"incoming"})
    if unknown:
        raise ValueError(f"unknown keys in the task file: {', '.join(sorted(unknown))}")
    return Task(**data)
