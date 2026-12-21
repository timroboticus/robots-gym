"""From English sentences to tasks, and the robot's replies in words.

Rule-based: a fixed list of phrases for verbs, fillers and corrections, the words of a
`Vocabulary`, and a small grammar for a clause: verb, noun phrase, prepositional phrases.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum

from robots_gym.tasks import (
    Kind,
    Option,
    Question,
    Relation,
    RoomView,
    Target,
    Task,
    candidates,
    distance,
    fits,
    phrase,
    which,
)
from robots_gym.vocabulary import COLOUR_WORDS, WORDS, Vocabulary

Phrases = dict[tuple[str, ...], str]


def _phrases(table: dict[str, Sequence[str]]) -> Phrases:
    return {tuple(p.split()): key for key, words in table.items() for p in words}


def _set(text: str) -> set[tuple[str, ...]]:
    """Phrases separated by `|`."""
    return {tuple(p.split()) for p in text.split("|") if p.strip()}


CONTRACTIONS = (
    ("can't", "can not"),
    ("cannot", "can not"),
    ("won't", "will not"),
    ("n't", " not"),
    ("let's", "let us"),
    ("'re", " are"),
    ("'ll", " will"),
    ("'d", " would"),
    ("'ve", " have"),
    ("'m", " am"),
    ("'s", " is"),
)

BOUNDARIES = {
    tuple(p.split())
    for p in (
        "and",
        "and then",
        "then",
        "and after that",
        "after that",
        "afterwards",
        "and also",
        "and finally",
        "but",
        "plus",
        "once you are done",
        "when you are done",
        "when you are finished",
        "after you are done",
        "once that is done",
    )
}

# Said before what matters, at the start of a clause.
LEADING = _set(
    """hey|hi|hello|robot|ok|okay|alright|all right|right|so|well|um|uh|erm|hmm|oh|now|then|
    also|first|firstly|next|finally|lastly|just|please|kindly|can you|could you|would you|will you|
    can you please|could you please|would you please|please could you|please can you|
    would you be able to|are you able to|could you possibly|do you think you could|would you mind|
    do you mind|mind|how about|i would like you to|i would like it if you could|
    i would like it if you|i would love it if you|i would love it if you could|i would love you to|
    it would be great if you could|it would be great if you|i want you to|i need you to|
    you need to|you should|you have to|you can|you could|you must|we need to|let us|go ahead and|
    go and|try and|try to|make sure to|remember to|be sure to|do not forget to|buddy|mate|yes|yeah|
    sure|great|good|perfect|thanks|thank you|cheers|nice|lovely|awesome|cool|excellent|good job|
    well done|nice one|it is time to|time to|quickly|if you can|i think|and|anyway|that is all|
    that is it|that is everything|all done|we are done|you are done|no problem|no worries|fine|
    got it|that is fine|that is great|also please|great thanks|ok so|okay so|right then"""
)

# They say what there is, not what to do.
MENTIONS = {
    tuple(p.split())
    for p in (
        "there is",
        "there are",
        "here is",
        "i see",
        "you see",
        "see",
        "do you see",
        "can you see",
        "look at",
        "look",
        "notice",
    )
}

# Politeness anywhere in a clause.
POLITE = _set(
    """please|for me|thanks|thank you|thanks a lot|cheers|if you can|if you could|
    if you would|if you do not mind|when you get a chance|when you have a moment|when you can|
    when you have a minute|right away|right now|asap|real quick|as well|too|a bit|again|yet|
    kindly|i think|after all|for now|a second|a sec|a minute|a moment|when you get a minute|
    while you are at it|if possible|while you are there"""
)

MARKERS: Phrases = {
    tuple(p.split()): p
    for p in (
        "no",
        "nope",
        "no no",
        "no wait",
        "sorry",
        "actually",
        "wait",
        "oops",
        "i meant",
        "i mean",
        "sorry i meant",
        "rather",
        "my mistake",
        "my bad",
        "on second thought",
        "on second thoughts",
        "change of plan",
        "hang on",
        "hold on",
        "not that one",
        "wrong one",
        "not that",
        "instead",
    )
}

CANCEL = _phrases(
    {
        "last": (
            "never mind",
            "nevermind",
            "forget it",
            "forget that",
            "forget about it",
            "forget about that",
            "forget about",
            "forget",
            "cancel",
            "cancel that",
            "scratch that",
            "do not bother",
            "do not worry about it",
            "do not worry about that",
            "do not worry",
            "leave it",
            "leave that",
            "leave it for now",
            "skip it",
            "skip that",
            "no need",
        ),
        "all": (
            "cancel everything",
            "forget everything",
            "forget all that",
            "forget all of that",
            "cancel all that",
            "cancel all of that",
            "never mind all that",
            "forget all of it",
            "cancel it all",
        ),
    }
)

VERBS = _phrases(
    {
        "pick": (
            "pick up",
            "pick",
            "grab",
            "get",
            "fetch",
            "lift",
            "lift up",
            "collect",
            "gather",
            "gather up",
            "hold",
        ),
        "take": ("take",),
        "put": (
            "put",
            "place",
            "set",
            "lay",
            "stick",
            "pop",
            "stash",
            "carry",
            "hang",
            "load",
            "stack",
            "shove",
            "bring back",
        ),
        "move": ("move", "shift", "relocate"),
        "drop": ("drop", "put down", "set down"),
        "leave": ("leave",),
        "away": (
            "put away",
            "tidy away",
            "clear away",
            "pack away",
            "hang up",
            "store",
            "return",
            "put back",
        ),
        "throw": (
            "throw",
            "throw away",
            "throw out",
            "chuck",
            "chuck out",
            "chuck away",
            "toss",
            "bin",
            "get rid of",
            "dispose of",
            "take out",
        ),
        "tidy": (
            "tidy",
            "tidy up",
            "straighten up",
            "straighten",
            "declutter",
            "sort out",
            "neaten up",
            "neaten",
            "organise",
            "organize",
        ),
        "clean": ("clean", "clean up", "clear up", "clean off", "clean down"),
        "clear": ("clear", "clear off"),
        "wipe": (
            "wipe",
            "wipe down",
            "wipe off",
            "wipe up",
            "dust",
            "dust off",
            "polish",
            "scrub",
            "wash",
            "mop",
            "mop up",
        ),
        "vacuum": (
            "vacuum",
            "vacuum up",
            "hoover",
            "hoover up",
            "sweep",
            "sweep up",
            "suck up",
            "run the vacuum",
            "run the vacuum cleaner",
            "run the hoover",
            "do the vacuuming",
            "do some vacuuming",
            "do the hoovering",
            "do the floor",
            "do the floors",
        ),
        "open": ("open", "open up", "pull out", "pull open", "pull"),
        "close": (
            "close",
            "close up",
            "shut",
            "push in",
            "push shut",
            "push closed",
            "close off",
            "push",
        ),
        "stop": (
            "stop",
            "halt",
            "freeze",
            "pause",
            "hold on",
            "hold it",
            "hang on",
            "stop it",
            "stop that",
            "that is enough",
            "enough",
            "wait",
            "stop everything",
        ),
        "come": (
            "come here",
            "come over here",
            "come over",
            "come back",
            "come back here",
            "come to me",
            "get over here",
            "over here",
            "come",
        ),
        "bring": (
            "bring",
            "bring me",
            "fetch me",
            "get me",
            "hand me",
            "pass me",
            "give me",
            "bring over",
        ),
    }
)

DOUBLED = {"put", "get", "set", "shut", "drop", "stop", "pop", "mop", "grab", "bin", "dip"}


def _ing(verb: str) -> str:
    if verb in DOUBLED:
        return verb + verb[-1] + "ing"
    if verb.endswith("e") and not verb.endswith("ee"):
        return verb[:-1] + "ing"
    return verb + "ing"


def _ed(verb: str) -> str:
    irregular = {"put": "put", "set": "set", "get": "got", "take": "took", "bring": "brought"}
    irregular |= {"sweep": "swept", "throw": "threw", "shut": "shut", "hang": "hung"}
    if verb in irregular:
        return irregular[verb]
    if verb in DOUBLED:
        return verb + verb[-1] + "ed"
    if verb.endswith("e"):
        return verb + "d"
    if verb.endswith("y") and verb[-2:-1] not in ("a", "e", "o", "u"):
        return verb[:-1] + "ied"
    return verb + "ed"


VERBS |= {
    (form(p[0]), *p[1:]): hint
    for p, hint in list(VERBS.items())
    for form in (_ing, _ed)
    if (form(p[0]), *p[1:]) not in VERBS
}

KINDS_OF_VERBS = {
    "vacuum": (Kind.VACUUM,),
    "wipe": (Kind.WIPE,),
    "open": (Kind.OPEN,),
    "close": (Kind.CLOSE,),
    "tidy": (Kind.TIDY, Kind.PUT_AWAY),
    "clean": (Kind.TIDY, Kind.PUT_AWAY, Kind.WIPE, Kind.VACUUM),
}

PREPS = _phrases(
    {
        "on": ("on", "on top of", "onto", "upon", "over"),
        "in": ("in", "into", "inside", "inside of", "within"),
        "to": ("to", "towards", "back to"),
        "by": (
            "by",
            "near",
            "nearby",
            "next to",
            "beside",
            "besides",
            "close to",
            "at",
            "around",
            "round",
            "behind",
            "in front of",
            "over by",
            "by the side of",
        ),
        "under": ("under", "underneath", "beneath", "below"),
        "from": ("from", "off", "off of", "out of", "away from"),
    }
)
TOWARDS = {("to",), ("towards",), ("into",), ("onto",), ("back", "to")}

DETERMINERS = {"the", "a", "an", "some", "my", "your", "our", "his", "her", "their", "its"}
DEMONSTRATIVES = {"this", "that", "these", "those"}
PARTICLES = {"up", "away", "back", "down", "out", "in"}

BELONGS = _set(
    """where it belongs|where they belong|where it goes|where they go|where it should be|
    where they should be|where it should go|where they should go|where it lives|where they live|
    in its place|in their place|in their places|in its spot|in the right place|in its proper place|
    in their proper place|in their proper places|to its place|to their place|to their places|
    to where it belongs|to where they belong|where it came from|where they came from|
    in the right places|where each one belongs|where they all belong|home"""
)

NEAREST = {
    tuple(p.split())
    for p in (
        "nearest",
        "closest",
        "nearest to you",
        "closest to you",
        "nearest you",
        "closest you",
    )
}
EVERY = {("all",), ("all", "of"), ("every",), ("each",), ("both",), ("all", "the")}
EVERYTHING = {
    tuple(p.split())
    for p in ("everything", "all the stuff", "stuff", "things", "all of it", "every thing")
}
ANY = {
    tuple(p.split())
    for p in (
        "any",
        "either",
        "whichever",
        "any one",
        "either one",
        "one of them",
        "either of them",
        "any of them",
        "it does not matter",
        "does not matter",
        "doesn't matter",
        "i do not mind",
        "i do not care",
        "you choose",
        "you pick",
        "whichever you like",
        "whichever one",
        "either is fine",
        "any is fine",
    )
}
OTHER = {("other",), ("another",), ("the", "other")}
ORDINALS = {"first": 0, "second": 1, "third": 2, "last": -1}
REFS = {
    ("it",): "it",
    ("this",): "it",
    ("that",): "it",
    ("this", "one"): "it",
    ("that", "one"): "it",
    ("them",): "them",
    ("they",): "them",
    ("those",): "them",
    ("these",): "them",
    ("all", "of", "them"): "them",
    ("both", "of", "them"): "them",
    ("those", "ones"): "them",
    ("these", "ones"): "them",
    ("one",): "one",
    ("ones",): "one",
}
DIRT = _set(
    """crumbs|crumb|dust|dirt|spill|spills|sand|mud|stain|stains|dust bunnies|sticky spot|
    muck|grime|fluff|hair|mess on the floor|dirty spot|dirty patch|patch|coffee|juice|water|
    milk|soil|cereal"""
)
ROOM = {
    tuple(p.split())
    for p in (
        "room",
        "the whole room",
        "whole room",
        "everywhere",
        "whole place",
        "place",
        "house",
        "in here",
        "this room",
        "mess",
        "this mess",
        "the mess",
        "whole house",
        "flat",
        "apartment",
    )
}
FLOOR = {("floor",), ("floors",), ("ground",), ("whole", "floor")}
COPULA = {"go", "goes", "belong", "belongs", "live", "lives"}
STATES = {"is", "are", "be"}

# Words that say nothing a task needs; others that the grammar doesn't know make it ask.
STOPWORDS = frozenset(
    """the a an is are be it of to with and some there here that this those these which who lying
    sitting left around about over up down out off in on at so very really too yet still all just
    please also dirty clean messy sticky open closed shut empty full used old new big small little
    large tiny wet dry again now then for me you i we my your one ones bit lot quick quickly
    properly thoroughly carefully gently later area spot corner side part pile piece pieces stuff
    whole place has have been was were got need needs should must can could would will do does did
    not sat thing things somewhere else more no yes as by from its their our his her what where
    when how why first second last next other another every each both any either""".split()  # noqa: SIM905
)

PUTS = {"put", "move", "drop", "leave", "away", "throw", "take", "bring"}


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


NEEDS = {
    "wipe": "wipe|wiping|clean|cleaning|dusting|wipe down",
    "vacuum": "vacuum|vacuuming|hoover|hoovering|sweep|sweeping",
    "close": "closing|shutting",
    "open": "opening",
    "put away": "putting away|tidying away|tidying up",
}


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


@dataclass(frozen=True)
class Heard:
    """What a sentence asks for."""

    tasks: tuple[Task, ...] = ()
    drop: tuple[Task, ...] = ()
    """Tasks given before that no longer count."""
    drop_all: bool = False
    question: Question | None = None
    understood: bool = True


@dataclass
class _Pending:
    task: Task
    question: Question
    rest: list[Task]


SORRY = "Sorry, I didn't understand that. What should I do?"


class Dialogue:
    """Turns what a person says into tasks, remembering what "it" and "the other one" are.

    With a `room`, it resolves what tasks are about, and asks when it can't tell which one is
    meant.
    """

    def __init__(self, room: RoomView | None = None, words: Vocabulary = WORDS) -> None:
        self.room = room
        self.words = words
        self.grammar = Grammar(words)
        self.last: Target | None = None
        self.group: list[Target] = []
        self.last_area: Relation | None = None
        self.last_sentence: list[Task] = []
        self.given: list[Task] = []
        self.pending: _Pending | None = None
        self._exclude: dict[Target, tuple[str, ...]] = {}
        self._ids: dict[Target, tuple[str, ...]] = {}

    def hear(self, sentence: str) -> Heard:
        tokens = normalise(sentence)
        marker = None
        while tokens:
            if tokens[0] == ",":
                tokens = tokens[1:]
            elif found := _match(tokens, 0, MARKERS):
                marker = marker or str(found[1])
                tokens = tokens[found[0] :]
            else:
                break
        if "instead" in tokens:
            marker = marker or "instead"
            tokens = [t for t in tokens if t != "instead"]
        clauses = []
        if self.pending is None:
            self._ids, self._exclude = {}, {}
        for raw in split(tokens):
            stripped, mention = _strip(raw)
            stripped = _needs(" ".join(stripped)).split()
            if stripped:
                clause = self.grammar.clause(stripped, mention)
                clause.state |= mention
                clauses.append(clause)
        if any(c.cancel for c in clauses):
            self.pending = None
        if self.pending and clauses and not any(c.verb for c in clauses):
            return self._answer(clauses)
        if self.pending and any(c.verb for c in clauses):
            pending, self.pending = self.pending, None
            heard = self._command(clauses)
            if (
                pending.question.slot == "where"
                and pending.task.target
                and any(
                    t.target and self._key(t.target) == self._key(pending.task.target)
                    for t in heard.tasks
                )
            ):
                rest = self._commit(pending.rest, [])
                heard = replace(heard, tasks=heard.tasks + rest.tasks, question=rest.question)
            return heard
        if not clauses:
            if marker == "no":
                return self._cancel_last()
            if marker in ("wait", "hold on", "hang on"):
                return self._commit([Task(Kind.STOP)], [])
            if marker in ("not that one", "wrong one", "not that"):
                return self._correct([Clause(np=Phrase(other=True))])
            return Heard()
        fragment = len(clauses) == 1 and not clauses[0].verb and not clauses[0].copula
        if marker or (fragment and (clauses[0].np.other or clauses[0].np.ref == "one")):
            return self._correct(clauses)
        return self._command(clauses)

    def _command(self, clauses: list[Clause]) -> Heard:
        tasks: list[Task] = []
        drop: list[Task] = []
        drop_all = False
        run: list[Clause] = []
        question: Question | None = None

        later: list[Task] = []
        asked: Target | None = None

        def flush() -> None:
            nonlocal question, asked
            if run:
                built = self._run(list(run))
                if isinstance(built, Question):
                    if question is None:
                        question = built
                        asked = self.pending.task.target if self.pending else None
                elif question is not None:
                    later.extend(built)
                elif run[0].negated:
                    drop.extend(t for t in self.given if self._same(t, built))
                else:
                    tasks.extend(built)
            run.clear()

        for c in clauses:
            if c.cancel:
                flush()
                if c.cancel == "all":
                    drop_all = True
                    drop += self.given
                else:
                    drop += self._cancelled(c)
            elif c.verb or c.copula or self._elided_put(c, run):
                c.copula |= not c.verb
                flush()
                run.append(c)
            elif c.state or not run or run[0].copula or not (c.np.names_something() or c.pps):
                flush()
                self._mention(c)
            elif c.np.ref == "one" or (not c.np.noun and not c.np.ref and c.np.colour):
                run[-1] = self._refine(run[-1], c)
            else:
                run.append(c)
        flush()
        if question is not None and self.pending is not None:
            self.pending.rest = later
            if asked is not None:
                self.last, self.group = asked, [asked]
        if not tasks and not drop and not drop_all:
            if question:
                return Heard(question=question)
            if any(c.unknown for c in clauses):
                return Heard(question=Question(SORRY, "what"), understood=False)
            return Heard()
        heard = self._commit(tasks, drop, drop_all)
        if question:
            heard = replace(heard, question=question)
        return heard

    def _elided_put(self, c: Clause, run: list[Clause]) -> bool:
        """ "Mugs in the sink": a thing and where it goes, without a verb."""
        np = c.np
        if c.state or not np.noun or np.furniture or (run and not run[0].copula):
            return False
        return any(p.prep in ("in", "on", "to") and p.place not in ("floor", "room") for p in c.pps)

    def _same(self, given: Task, like: list[Task]) -> bool:
        for t in like:
            if given.kind != t.kind:
                continue
            if t.target is None or given.target is None:
                return True
            if t.target.noun is None or given.target.noun == t.target.noun:
                return True
        return False

    def _cancelled(self, c: Clause) -> list[Task]:
        about = next((v for i in range(len(c.words)) if (v := _match(c.words, i, VERBS))), None)
        kinds = KINDS_OF_VERBS.get(str(about[1]) if about else "", ())
        if kinds:
            return [t for t in self.given if t.kind in kinds]
        if c.np.noun:
            return [
                t
                for t in self.given
                if t.target and t.target.noun and self.words.covers(c.np.noun, t.target.noun)
            ]
        return list(self.last_sentence)

    def _cancel_last(self) -> Heard:
        drop = list(self.last_sentence)
        self.last_sentence = []
        return Heard(drop=tuple(drop))

    def _refine(self, c: Clause, by: Clause) -> Clause:
        np = c.np
        np.colour = by.np.colour or np.colour
        np.other = np.other or by.np.other
        np.nearest = np.nearest or by.np.nearest
        c.pps = [*c.pps, *[PP(p.raw, "from", p.place) for p in by.pps]]
        return c

    def _mention(self, c: Clause) -> None:
        np = c.np
        if (np.dirt or np.floor) and c.pps:
            self.last_area = self._area(c.pps[0])
            place = c.pps[0].place
            if place in self.words.furniture or place in self.words.kinds_of:
                self.last = Target(noun=place)
                self.group = [self.last]
            return
        target = self._target(c, qualifiers=c.pps)
        if isinstance(target, list):
            self.group = target
        elif target is not None:
            self.last = target
            self.group = [target]

    def _area(self, pp: PP) -> Relation | None:
        if pp.place in ("floor", "room", "me", "there", "here"):
            return None
        prep = pp.prep
        if prep in ("to", "from"):
            prep = "on"
        if self.words.is_area(pp.place):
            prep = "in"
        return Relation(prep, pp.place)

    def _relation(self, pp: PP) -> Relation | None:
        if pp.place in ("room", "me", "there", "here"):
            return None
        if pp.place == "floor":
            return Relation("on", "floor")
        prep = pp.prep
        if prep in ("to", "from", "on", "in"):
            prep = "in" if self.words.is_area(pp.place) else self.words.prep_for(pp.place)
            if pp.prep in ("on", "in") and not self.words.is_area(pp.place):
                prep = pp.prep
        return Relation(prep, pp.place)

    def _target(self, c: Clause, qualifiers: Sequence[PP]) -> Target | list[Target] | None:
        np = c.np
        where = None
        for pp in qualifiers:
            where = where or self._relation(pp)
        if np.ref == "it" and not np.noun:
            if self.last is None:
                return None
            return self.last
        if np.ref == "them" and not np.noun:
            if not self.group:
                return None
            if len(self.group) == 1:
                return replace(self.group[0], every=True) if self.group[0].noun else self.group[0]
            return list(self.group)
        noun = np.noun
        if noun is None and (np.ref == "one" or np.other or np.colour or np.ordinal is not None):
            noun = self.last.noun if self.last else None
            if noun is None and not np.every:
                return None
        if noun is None and not np.every:
            return None
        target = Target(
            noun=noun,
            colour=np.colour,
            where=where,
            nearest=np.nearest or np.any,
            other=np.other,
            every=np.every and not np.any,
        )
        if np.other and self.last is not None:
            self._exclude[target] = self.last.ids or self._ids.get(self._key(self.last), ())
        return target

    def _run(self, run: list[Clause]) -> list[Task] | Question:
        head = run[0]
        last = run[-1]
        tasks: list[Task] = []
        targets: list[Target] = []
        for c in run:
            c.verb = head.verb
        for c in run:
            if c is not head:
                c.particles |= head.particles
                c.belongs = c.belongs or head.belongs
            if not any(self._is_destination(p, c) for p in c.pps) and c is not last:
                c.pps += [p for p in last.pps if self._is_destination(p, last)]
                c.particles |= last.particles
                c.belongs = c.belongs or last.belongs
            built = self._clause(c)
            if isinstance(built, Question):
                return built
            tasks += built
            targets += [t.target for t in built if t.target is not None]
        if targets:
            unique = list(dict.fromkeys(targets))
            self.group = unique
            self.last = unique[-1]
        return tasks

    def _is_destination(self, pp: PP, c: Clause) -> bool:
        if pp.prep == "from":
            return False
        if c.verb in ("pick", "take"):
            return pp.raw in TOWARDS
        if c.verb == "throw":
            return pp.raw in TOWARDS or self.words.covers(pp.place, "bin")
        return c.verb in PUTS or c.copula

    def _destination(self, c: Clause) -> tuple[PP | None, list[PP]]:
        dest = None
        if c.verb in PUTS or c.verb in ("pick", "take") or c.copula:
            for pp in reversed(c.pps):
                if self._is_destination(pp, c):
                    dest = pp
                    break
        return dest, [p for p in c.pps if p is not dest]

    def _ask(self, slot: str, text: str, task: Task) -> Question:
        question = Question(text, slot)
        self.pending = _Pending(task, question, [])
        return question

    def _clause(self, c: Clause) -> list[Task] | Question:
        np = c.np
        verb = c.verb
        dest, qualifiers = self._destination(c)
        if verb == "stop":
            return [Task(Kind.STOP)]
        if verb == "come":
            return [Task(Kind.COME_HERE)]
        area_like = np.area or np.room or np.floor or (np.dirt and not np.noun)
        target = None
        if np.names_something() or np.colour or np.ordinal is not None:
            target = self._target(c, qualifiers)
            if target is None:
                word = {"it": "it", "them": "them", "one": "that one"}.get(np.ref or "", "that")
                return self._ask("what", f"What do you mean by '{word}'?", Task(Kind.PICK_UP))
        targets = target if isinstance(target, list) else [target] if target else []
        furniture = bool(np.noun and np.furniture)
        if isinstance(target, Target) and np.ref and target.noun:
            furniture = target.noun in self.words.furniture or target.noun in self.words.kinds_of

        def each(kind: Kind, **kw) -> list[Task]:
            return [Task(kind, t, **kw) for t in targets]

        if verb == "vacuum" or (verb == "clean" and (np.floor or np.dirt) and not furniture):
            return [Task(Kind.VACUUM, area=self._vacuum_area(c))]
        if verb in ("wipe", "clean") and (furniture or (np.dirt and c.pps)):
            if np.noun == "rug" or (np.dirt and c.pps and c.pps[0].place in ("floor", "rug")):
                return [Task(Kind.VACUUM, area=self._vacuum_area(c))]
            if not targets:
                where = [p for p in c.pps if p.place not in ("floor", "room")]
                if not where:
                    return [Task(Kind.VACUUM, area=self._vacuum_area(c))]
                targets = [Target(noun=where[0].place)]
            return each(Kind.WIPE)
        if verb == "wipe":
            if np.floor:
                return [Task(Kind.VACUUM, area=self._vacuum_area(c))]
            if not targets:
                return self._ask("what", "What should I wipe?", Task(Kind.WIPE))
            return each(Kind.WIPE)
        if verb in ("open", "close"):
            kind = Kind.OPEN if verb == "open" else Kind.CLOSE
            if not targets:
                return self._ask("what", f"What should I {verb}?", Task(kind))
            return each(kind)
        if verb in ("tidy", "clean", "clear") or (verb == "pick" and not targets and area_like):
            if targets and not furniture:
                if dest is not None:
                    return self._put(targets, dest)
                return each(Kind.PUT_AWAY)
            if furniture and isinstance(target, Target):
                on = Relation(self.words.prep_for(target.noun or ""), target.noun or "")
                return [Task(Kind.PUT_AWAY, Target(every=True, where=on))]
            if np.floor:
                return [Task(Kind.PUT_AWAY, Target(every=True, where=Relation("on", "floor")))]
            return [Task(Kind.TIDY, area=self._tidy_area(c))]
        if verb == "bring":
            if dest is not None and dest.place not in ("me", "here"):
                return self._put(targets, dest)
            if not targets:
                return self._ask("what", "What should I bring?", Task(Kind.PICK_UP))
            return [*each(Kind.PICK_UP), Task(Kind.COME_HERE)]
        if verb in ("pick", "take") and not (
            verb == "take" and (c.particles & {"away", "out"} or c.belongs)
        ):
            if dest is not None:
                return self._put(targets, dest) if targets else self._what("pick up")
            if c.belongs or "away" in c.particles:
                return each(Kind.PUT_AWAY) if targets else self._what("put away")
            if not targets:
                return self._what("pick up")
            return each(Kind.PICK_UP)
        if verb in PUTS or c.copula:
            if not targets:
                if np.room or verb == "away":
                    return [Task(Kind.TIDY)]
                return self._what("put away" if verb == "away" else "move")
            if verb == "throw" and dest is None:
                return each(Kind.PUT, destination=Relation("in", "bin"))
            if (
                dest is not None
                and (c.belongs or "away" in c.particles)
                and dest.raw not in TOWARDS
            ):
                c.pps = qualifiers + [dest]
                if not isinstance(target, list):
                    target = self._target(c, c.pps)
                    targets = [target] if isinstance(target, Target) else targets
                dest = None
            if dest is not None:
                if dest.place == "there" and not c.belongs:
                    task = Task(Kind.PUT, targets[0])
                    return self._ask("where", "Where is 'there'?", task)
                if dest.place in ("me", "here"):
                    return [*each(Kind.PICK_UP), Task(Kind.COME_HERE)]
                return self._put(targets, dest)
            if c.belongs or verb in ("away", "take") or c.particles & {"away", "back"}:
                return each(Kind.PUT_AWAY)
            if verb == "drop" or "down" in c.particles:
                return each(Kind.PUT, destination=Relation("on", "floor"))
            self.last, self.group = targets[0], [targets[0]]
            first = Task(Kind.PUT, targets[0])
            name = phrase(targets[0], self.words) if targets[0].noun else "it"
            return self._ask("where", f"Where should I put {name}?", first)
        return Question(SORRY, "what")

    def _what(self, doing: str) -> Question:
        return self._ask("what", f"What should I {doing}?", Task(Kind.PICK_UP))

    def _put(self, targets: list[Target], dest: PP) -> list[Task]:
        relation = self._relation(dest) or Relation("on", "floor")
        return [Task(Kind.PUT, t, destination=relation) for t in targets]

    def _vacuum_area(self, c: Clause) -> Relation | None:
        np = c.np
        if np.ref and self.last_area is not None:
            return self.last_area
        if np.area:
            return Relation("in", np.area)
        if np.noun and np.furniture and not np.every:
            return Relation("on" if np.noun == "rug" else "by", np.noun)
        for pp in c.pps:
            area = self._area(pp)
            if area is not None:
                return area
        return None

    def _tidy_area(self, c: Clause) -> Relation | None:
        if c.np.area:
            return Relation("in", c.np.area)
        for pp in c.pps:
            area = self._area(pp)
            if area is not None:
                return area
        return None

    def _correct(self, clauses: list[Clause]) -> Heard:
        if self.pending and not any(c.verb for c in clauses):
            return self._answer(clauses)
        if any(c.verb or c.cancel or c.copula for c in clauses):
            before = list(self.last_sentence)
            heard = self._command(clauses)
            if heard.drop or not heard.tasks:
                return heard
            new = heard.tasks
            old = [t for t in before if any(self._replaces(n, t) for n in new) and t not in new]
            for t in old:
                if t in self.given:
                    self.given.remove(t)
            return replace(heard, drop=tuple(old))
        c = next((c for c in clauses if not c.negated), clauses[-1])
        last = [t for t in self.last_sentence if t.kind is not Kind.STOP]
        if not last:
            return self._command(clauses)
        dest_pp = next((p for p in c.pps if p.prep != "from"), None)
        puts = [t for t in last if t.kind in (Kind.PUT, Kind.PUT_AWAY)]
        said = self.grammar.place(c.words, 0)
        only_place = said is not None and said[0] == len(c.words)
        if puts and said is not None and only_place and not c.pps:
            dest_pp = PP(("to",), "to", said[1])
        if puts and dest_pp is not None and (only_place or not c.np.names_something()):
            old = puts[-1]
            new = Task(Kind.PUT, old.target, destination=self._relation(dest_pp))
            return self._commit([new], [old], replacing=True)
        areas = [t for t in last if t.kind in (Kind.VACUUM, Kind.TIDY)]
        if areas and (c.pps or c.np.area or c.np.noun and c.np.furniture):
            old = areas[-1]
            area = self._vacuum_area(c) if old.kind is Kind.VACUUM else self._tidy_area(c)
            return self._commit([replace(old, area=area)], [old], replacing=True)
        previous = self.last
        if previous is None:
            return self._command(clauses)
        np = c.np
        target = Target(
            noun=np.noun or previous.noun,
            colour=np.colour,
            where=self._relation(c.pps[0]) if c.pps else None,
            nearest=np.nearest,
            other=np.other or not (np.colour or c.pps or np.noun or np.nearest),
            every=np.every,
        )
        if target.other:
            self._exclude[target] = previous.ids or self._ids.get(self._key(previous), ())
        changed = [
            t for t in last if t.target is not None and self._key(t.target) == self._key(previous)
        ]
        if not changed:
            changed = [t for t in last if t.target is not None][-1:]
        new = [replace(t, target=target) for t in changed]
        self.last = target
        self.group = [target]
        return self._commit(new, changed, replacing=True)

    def _replaces(self, new: Task, old: Task) -> bool:
        if new.target is not None and old.target is not None:
            return self._key(new.target) == self._key(old.target) or (
                bool(new.target.ids) and new.target.ids == old.target.ids
            )
        return new.kind == old.kind

    @staticmethod
    def _key(target: Target) -> Target:
        return replace(target, ids=())

    def _answer(self, clauses: list[Clause]) -> Heard:
        pending = self.pending
        assert pending is not None
        self.pending = None
        c = clauses[0]
        for more in clauses[1:]:
            c = self._refine(c, more) if not more.np.names_something() else c
        task = pending.task
        question = pending.question
        if question.slot == "which":
            chosen = self._choose(c, question.options)
            if chosen is None:
                self.pending = pending
                return Heard(question=question)
            assert task.target is not None
            target = replace(task.target, ids=chosen)
            self._ids[self._key(task.target)] = chosen
            self.last = target
            self.group = [target]
            return self._commit([replace(task, target=target), *pending.rest], [], resolved=1)
        if question.slot == "where":
            dest = next((p for p in c.pps if p.prep != "from"), None)
            if dest is None and c.np.noun and c.np.furniture:
                dest = PP(("to",), "to", c.np.noun)
            if dest is None and c.np.floor:
                dest = PP(("on",), "on", "floor")
            if dest is not None and dest.place not in ("there", "here", "me", "room"):
                new = Task(Kind.PUT, task.target, destination=self._relation(dest))
            elif c.belongs or c.particles & {"away", "back"}:
                new = Task(Kind.PUT_AWAY, task.target)
            elif "down" in c.particles:
                new = Task(Kind.PUT, task.target, destination=Relation("on", "floor"))
            else:
                self.pending = pending
                return Heard(question=question)
            return self._commit([new, *pending.rest], [])
        target = self._target(c, c.pps)
        if not isinstance(target, Target):
            self.pending = pending
            return Heard(question=question)
        self.last = target
        self.group = [target]
        return self._commit([replace(task, target=target), *pending.rest], [])

    def _choose(self, c: Clause, options: Sequence[Option]) -> tuple[str, ...] | None:
        np = c.np
        if np.every:
            return tuple(i for o in options for i in o.ids)
        if np.ordinal is not None and -len(options) <= np.ordinal < len(options):
            return options[np.ordinal].ids
        if np.any and not np.colour and not c.pps:
            return options[0].ids
        if self.room is None:
            return None
        items = self.room.items()
        by_id = {i.id: i for i in items}
        among = [by_id[i] for o in options for i in o.ids if i in by_id]
        where = self._relation(c.pps[0]) if c.pps else None
        wanted = Target(colour=np.colour, where=where)
        found = [i for i in among if fits(i, wanted, items, self.words)]
        if np.noun:
            found = [i for i in found if self.words.covers(np.noun, i.cls)]
        if np.nearest and found:
            robot = self.room.robot_at()
            found = [min(found, key=lambda i: distance(i.at, robot))]
        if len(found) == 1:
            return (found[0].id,)
        return None

    def _commit(
        self,
        tasks: list[Task],
        drop: list[Task],
        drop_all: bool = False,
        replacing: bool = False,
        resolved: int = 0,
    ) -> Heard:
        done: list[Task] = []
        question = None
        for n, task in enumerate(tasks):
            if n < resolved:
                done.append(task)
                continue
            found = self._resolve(task)
            if isinstance(found, Question):
                question = found
                assert self.pending is not None
                self.pending.rest = tasks[n + 1 :]
                break
            done.append(found)
        if drop_all:
            self.given = []
        for t in drop:
            if t in self.given:
                self.given.remove(t)
        unique = list(dict.fromkeys(done))
        self.given += unique
        if unique or not replacing:
            self.last_sentence = (
                unique
                if not replacing
                else [
                    *[t for t in self.last_sentence if t not in drop],
                    *unique,
                ]
            )
        for t in unique:
            last = self.last
            if t.target and t.target.ids and last and self._key(t.target) == self._key(last):
                self.last = t.target
                self.group = [t.target if g == self._key(t.target) else g for g in self.group]
        return Heard(tuple(unique), tuple(drop), drop_all, question)

    def _resolve(self, task: Task) -> Task | Question:
        target = task.target
        if self.room is None or target is None or target.ids:
            return task
        if task.kind in (Kind.STOP, Kind.COME_HERE, Kind.TIDY, Kind.VACUUM):
            return task
        key = self._key(target)
        if key in self._ids:
            return replace(task, target=replace(target, ids=self._ids[key]))
        found = candidates(target, self.room, task.kind, self._exclude.get(key, ()), self.words)
        if target.every or len(found) <= 1:
            ids = tuple(i.id for i in found)
            self._ids[key] = ids
            return replace(task, target=replace(target, ids=ids))
        question = which(target.noun, found, self.room, self.words)
        if not question.options:
            ids = (found[0].id,)
            self._ids[key] = ids
            return replace(task, target=replace(target, ids=ids))
        self.pending = _Pending(task, question, [])
        return question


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
