"""From English sentences to tasks, and the robot's replies in words.

Rule-based: a fixed list of phrases for verbs, fillers and corrections (`words`), the words of
a `Vocabulary`, and a small grammar for a clause: verb, noun phrase, prepositional phrases
(`grammar`).
`Dialogue` turns clauses into tasks; `Reply` is what the robot says back.
"""

from robots_gym.language.dialogue import Dialogue, Heard
from robots_gym.language.reply import SORRY, Reply, Said

__all__ = ["SORRY", "Dialogue", "Heard", "Reply", "Said"]
