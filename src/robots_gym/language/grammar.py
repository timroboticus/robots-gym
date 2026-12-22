"""From a sentence to clauses: verb, noun phrase, prepositional phrases."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from robots_gym.language.words import (
    ANY,
    BELONGS,
    BOUNDARIES,
    CANCEL,
    CONTRACTIONS,
    COPULA,
    DEMONSTRATIVES,
    DETERMINERS,
    DIRT,
    EVERY,
    EVERYTHING,
    FLOOR,
    LEADING,
    MENTIONS,
    NEAREST,
    NEEDS,
    ORDINALS,
    OTHER,
    PARTICLES,
    POLITE,
    PREPS,
    REFS,
    ROOM,
    STATES,
    STOPWORDS,
    VERBS,
)
from robots_gym.vocabulary import COLOUR_WORDS, Vocabulary


def normalise(sentence: str) -> list[str]:
    text = sentence.lower().replace("\u2019", "'").replace("\u2018", "'")
    for long, short in CONTRACTIONS:
        text = text.replace(long, short)
    text = text.replace("t-shirt", "tshirt")
    text = re.sub(r"[\u2013\u2014]", " , ", text)
    text = re.sub(r"\b(?:go ahead|go|try|be a dear|do me a favour|do me a favor) and\b", " ", text)
    text = re.sub(
        r"\b(?:give|giving) (.+?) an? (?:quick |good |proper |little )?"
        r"(?:wipe down|wipe|clean|dust|polish|scrub)\b",
        r"wipe \1",
        text,
    )
    text = re.sub(
        r"\b(?:give|giving) (.+?) an? (?:quick |good |proper |little )?"
        r"(?:vacuum|hoover|sweep|once over)\b",
        r"vacuum \1",
        text,
    )
    text = re.sub(r"[,.;!?:()]", " , ", text)
    text = re.sub(r"[^a-z0-9, ]", " ", text)
    return text.split()


def _needs(chunk: str) -> str:
    """ "The table needs a wipe" to "wipe the table"."""
    for verb, words in NEEDS.items():
        found = re.match(
            rf"^(.*?)\b(?:needs?|could do with|wants?) (?:a |an |some )?(?:quick |good |proper )?"
            rf"(?:{words})\b(.*)$",
            chunk.strip(),
        )
        if found:
            return f"{verb} {found[1]} {found[2]}"
    return chunk


def _match(tokens: Sequence[str], at: int, table) -> tuple[int, object] | None:
    """The longest phrase of `table` (a set or a dict) at `at`: its length and value."""
    for n in range(min(6, len(tokens) - at), 0, -1):
        key = tuple(tokens[at : at + n])
        if key in table:
            return n, table[key] if isinstance(table, dict) else key
    return None


def split(tokens: Sequence[str]) -> list[list[str]]:
    clauses: list[list[str]] = [[]]
    i = 0
    while i < len(tokens):
        if tokens[i] == ",":
            clauses.append([])
            i += 1
            continue
        found = _match(tokens, i, BOUNDARIES)
        if found:
            clauses.append([])
            i += found[0]
            continue
        clauses[-1].append(tokens[i])
        i += 1
    return [c for c in clauses if c]


def _strip(tokens: list[str]) -> tuple[list[str], bool]:
    """Without politeness and filler, and whether it only says what there is."""
    mention = False
    while found := _match(tokens, 0, LEADING) or _match(tokens, 0, MENTIONS):
        if tokens[: found[0] + 1] == ["next", "to"]:
            break
        mention |= tuple(tokens[: found[0]]) in MENTIONS
        tokens = tokens[found[0] :]
    out, i = [], 0
    while i < len(tokens):
        if found := _match(tokens, i, POLITE):
            i += found[0]
        else:
            out.append(tokens[i])
            i += 1
    return out, mention


@dataclass
class Phrase:
    """A noun phrase, as said."""

    noun: str | None = None
    furniture: bool = False
    plural: bool = False
    colour: str | None = None
    other: bool = False
    nearest: bool = False
    every: bool = False
    any: bool = False
    ref: str | None = None
    ordinal: int | None = None
    dirt: bool = False
    area: str | None = None
    room: bool = False
    floor: bool = False

    def names_something(self) -> bool:
        return bool(self.noun or self.ref or self.every or self.other or self.any)


@dataclass
class PP:
    raw: tuple[str, ...]
    prep: str
    place: str
    """A class, kind or area, or `floor`, `room`, `me`, `there`."""


@dataclass
class Clause:
    verb: str | None = None
    negated: bool = False
    np: Phrase = field(default_factory=Phrase)
    pps: list[PP] = field(default_factory=list)
    particles: set[str] = field(default_factory=set)
    belongs: bool = False
    copula: bool = False
    state: bool = False
    cancel: str | None = None
    unknown: list[str] = field(default_factory=list)
    words: list[str] = field(default_factory=list)


class Grammar:
    def __init__(self, words: Vocabulary) -> None:
        self.words = words
        self.things = words.thing_words()
        self.places = words.place_words()
        colours = {c: c for c in words.colours} | COLOUR_WORDS
        self.colours = {tuple(k.split()): v for k, v in colours.items()}

    def place(self, tokens: Sequence[str], at: int) -> tuple[int, str] | None:
        """A place after a preposition: its length and name."""
        i = at
        while i < len(tokens) and (tokens[i] in DETERMINERS or tokens[i] in DEMONSTRATIVES):
            i += 1
        while i < len(tokens) and (tokens[i],) in self.colours:
            i += 1
        for table, name in ((FLOOR, "floor"), (ROOM, "room")):
            found = _match(tokens, i, table)
            if found:
                return i - at + found[0], name
        found = _match(tokens, i, self.places)
        if found:
            n, (cls, _) = found  # type: ignore[misc]
            return i - at + n, cls
        if i < len(tokens) and tokens[i] in ("me", "you", "here", "there"):
            return i - at + 1, {"you": "me"}.get(tokens[i], tokens[i])
        return None

    def clause(self, tokens: list[str], mention: bool = False) -> Clause:
        """`mention`: it says what there is, so it has no verb."""
        c = Clause(words=list(tokens))
        found = _match(tokens, 0, CANCEL)
        if found and (found[0] == len(tokens) or found[1] == "last"):
            c.cancel = str(found[1])
            tokens = tokens[found[0] :]
        elif tokens[:2] == ["do", "not"] or tokens[:1] in (["never"], ["not"]):
            c.negated = True
            tokens = tokens[2:] if tokens[0] == "do" else tokens[1:]
        found = None if mention else _match(tokens, 0, VERBS)
        if found:
            c.verb = str(found[1])
            c.particles |= {"away", "back"} & set(tokens[: found[0]])
            tokens = tokens[found[0] :]
        np, closed = c.np, False
        prefer_places = c.verb in ("wipe", "open", "close", "clean", "clear", "vacuum")
        i = 0
        while i < len(tokens):
            word = tokens[i]
            rest = tokens[i + 1] if i + 1 < len(tokens) else None
            if found := _match(tokens, i, BELONGS):
                c.belongs = True
                i += found[0]
                continue
            if word in COPULA and not c.verb:
                c.copula = True
                i += 1
                continue
            if word in STATES and not c.verb:
                c.state = True
                i += 1
                continue
            if (found := _match(tokens, i, PREPS)) and not (
                word == "in" and (rest is None or rest in PARTICLES)
            ):
                n, prep = found
                place = self.place(tokens, i + n)
                if place is not None:
                    raw = tuple(tokens[i : i + n])
                    c.pps.append(PP(raw, str(prep), place[1]))
                    closed = True
                    i += n + place[0]
                    continue
            if word in PARTICLES:
                c.particles.add(word)
                i += 1
                continue
            if not closed or not np.names_something():
                if found := _match(tokens, i, NEAREST):
                    np.nearest = True
                    i += found[0]
                    continue
                if found := _match(tokens, i, ANY):
                    np.any = True
                    i += found[0]
                    continue
                found = _match(tokens, i, REFS)
                # "that" alone is a reference; in "that cup" it is a determiner.
                determiner = word in DEMONSTRATIVES and rest and self._starts_noun(tokens, i + 1)
                if found and not (found[0] == 1 and determiner):
                    np.ref = str(found[1])
                    np.every |= np.ref == "them" and word in ("all", "both")
                    i += found[0]
                    continue
                if found := _match(tokens, i, EVERYTHING):
                    np.every = True
                    i += found[0]
                    continue
                if found := _match(tokens, i, EVERY):
                    np.every = True
                    i += found[0]
                    continue
                if found := _match(tokens, i, OTHER):
                    np.other = True
                    i += found[0]
                    continue
                if word in ORDINALS and rest is not None:
                    np.ordinal = ORDINALS[word]
                    i += 1
                    continue
                if found := _match(tokens, i, self.colours):
                    np.colour = str(found[1])
                    i += found[0]
                    continue
                if found := self._noun(tokens, i, prefer_places, np):
                    i += found
                    continue
                if found := _match(tokens, i, DIRT):
                    np.dirt = True
                    i += found[0]
                    continue
            if word not in STOPWORDS and word not in DETERMINERS:
                c.unknown.append(word)
            i += 1
        if c.verb == "leave" and not c.pps:
            c.verb, c.cancel = None, "last"
        return c

    def _starts_noun(self, tokens: Sequence[str], at: int) -> bool:
        return any(
            _match(tokens, at, table)
            for table in (self.things, self.places, self.colours, OTHER, ROOM, FLOOR, DIRT)
        ) or tokens[at] in ("one", "ones", *ORDINALS)

    def _noun(self, tokens: Sequence[str], i: int, prefer_places: bool, np: Phrase) -> int:
        if np.noun or np.area or np.room or np.floor:
            return 0
        for table, value in ((FLOOR, "floor"), (ROOM, "room")):
            if found := _match(tokens, i, table):
                setattr(np, value, True)
                return found[0]
        tables = [(self.things, False), (self.places, True)]
        if prefer_places:
            tables.reverse()
        best = None
        for table, furniture in tables:
            if (found := _match(tokens, i, table)) and (best is None or found[0] > best[0]):
                best = (*found, furniture)
        if best is None:
            return 0
        n, (name, many), furniture = best  # type: ignore[misc]
        if furniture and self.words.is_area(name):
            np.area = name
        else:
            np.noun, np.furniture, np.plural = name, furniture, many
            np.every = np.every or (many and not np.any)
        return n
