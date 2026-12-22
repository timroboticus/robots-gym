"""The robot's replies in words."""

from dataclasses import dataclass
from enum import StrEnum

from robots_gym.tasks import Question, Task

SORRY = "Sorry, I didn't understand that. What should I do?"


class Said(StrEnum):
    ON_IT = "on_it"
    DONE = "done"
    CANT_FIND = "cant_find"
    CANT_REACH = "cant_reach"
    TOO_HEAVY = "too_heavy"
    NEED_HELP = "need_help"
    QUESTION = "question"
    OK = "ok"


@dataclass(frozen=True)
class Reply:
    """What the robot says back."""

    kind: Said
    tasks: tuple[Task, ...] = ()
    what: str = ""
    """What it can't find, reach or lift, or what it needs help with."""
    question: Question | None = None

    @property
    def words(self) -> str:
        said = "; then ".join(t.words() for t in self.tasks)
        match self.kind:
            case Said.ON_IT:
                return f"On it: I'll {said}." if said else "On it."
            case Said.DONE:
                return f"Done: {said}." if said else "Done."
            case Said.CANT_FIND:
                return f"I can't find {self.what}."
            case Said.CANT_REACH:
                return f"I can't reach {self.what}."
            case Said.TOO_HEAVY:
                return f"{self.what[:1].upper()}{self.what[1:]} is too heavy for me."
            case Said.NEED_HELP:
                return f"I need help: {self.what}."
            case Said.QUESTION:
                return self.question.text if self.question else SORRY
            case Said.OK:
                return self.what or "Okay."
