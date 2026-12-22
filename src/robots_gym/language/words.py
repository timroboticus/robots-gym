"""The phrases the language knows: verbs, fillers, corrections, prepositions and references."""

from collections.abc import Sequence

from robots_gym.tasks import Kind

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


NEEDS = {
    "wipe": "wipe|wiping|clean|cleaning|dusting|wipe down",
    "vacuum": "vacuum|vacuuming|hoover|hoovering|sweep|sweeping",
    "close": "closing|shutting",
    "open": "opening",
    "put away": "putting away|tidying away|tidying up",
}
