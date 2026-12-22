"""The words for things, furniture and parts of a room that tasks use."""

from dataclasses import dataclass, field

THINGS: dict[str, tuple[str, ...]] = {
    "cup": ("cup", "mug", "coffee cup", "coffee mug", "teacup", "tea cup"),
    "bowl": ("bowl", "cereal bowl"),
    "plate": ("plate",),
    "glass": ("glass", "wine glass", "tumbler"),
    "spoon": ("spoon", "teaspoon"),
    "fork": ("fork",),
    "teapot": ("teapot", "tea pot"),
    "bottle": ("bottle", "water bottle"),
    "book": ("book", "paperback", "novel"),
    "magazine": ("magazine", "comic"),
    "remote": ("remote", "remote control", "tv remote", "clicker"),
    "phone": ("phone", "cell phone", "mobile", "mobile phone", "smartphone"),
    "laptop": ("laptop", "computer"),
    "keyboard": ("keyboard",),
    "mouse": ("mouse", "computer mouse"),
    "pen": ("pen", "pencil", "marker"),
    "teddy bear": ("teddy bear", "teddy", "bear", "stuffed animal", "soft toy", "plushie"),
    "sports ball": ("ball", "sports ball", "football", "soccer ball", "baseball", "tennis ball"),
    "toy car": ("toy car", "car", "toy truck"),
    "block": ("block", "toy block", "building block", "brick"),
    "doll": ("doll",),
    "sock": ("sock",),
    "shirt": ("shirt", "tshirt", "t shirt"),
    "sweater": ("sweater", "jumper", "hoodie", "sweatshirt"),
    "jacket": ("jacket", "coat"),
    "shoe": ("shoe", "sneaker", "trainer"),
    "boots": ("boots", "boot", "pair of boots"),
    "towel": ("towel",),
    "cushion": ("cushion", "pillow"),
    "blanket": ("blanket",),
    "backpack": ("backpack", "rucksack", "school bag", "schoolbag", "bag"),
    "banana": ("banana", "banana peel", "banana skin"),
    "apple": ("apple", "apple core"),
    "wrapper": ("wrapper", "sweet wrapper", "candy wrapper", "crisp packet", "chip bag"),
    "drink can": ("drink can", "soda can", "tin can", "empty can"),
    "paper": ("paper", "piece of paper", "scrap of paper", "tissue", "napkin"),
    "clock": ("clock", "alarm clock"),
    "vase": ("vase",),
    "scissors": ("scissors", "pair of scissors"),
    "hair drier": ("hair drier", "hair dryer", "hairdryer"),
}

FURNITURE: dict[str, tuple[str, ...]] = {
    "dining table": ("dining table", "kitchen table", "dinner table"),
    "coffee table": ("coffee table",),
    "side table": ("side table", "end table"),
    "desk": ("desk",),
    "couch": ("couch", "sofa", "settee"),
    "armchair": ("armchair",),
    "chair": ("chair",),
    "bed": ("bed",),
    "shelf": ("shelf", "bookshelf", "bookcase", "shelving"),
    "cupboard": ("cupboard", "cabinet", "kitchen cupboard"),
    "drawer": ("drawer",),
    "dresser": ("dresser", "chest of drawers"),
    "wardrobe": ("wardrobe", "closet"),
    "nightstand": ("nightstand", "bedside table", "night table"),
    "sink": ("sink", "kitchen sink"),
    "counter": ("counter", "kitchen counter", "worktop", "countertop"),
    "dishwasher": ("dishwasher",),
    "fridge": ("fridge", "refrigerator"),
    "toy box": ("toy box", "toybox", "toy chest", "toy basket"),
    "laundry basket": ("laundry basket", "laundry hamper", "hamper", "washing basket"),
    "bin": ("bin", "trash can", "trash", "garbage can", "rubbish bin", "waste bin", "dustbin"),
    "shoe rack": ("shoe rack",),
    "coat rack": ("coat rack", "coat hook", "coat stand"),
    "tv": ("tv", "telly", "television"),
    "door": ("door", "front door"),
    "window": ("window",),
    "rug": ("rug", "carpet", "mat"),
    "potted plant": ("plant", "potted plant"),
}

# Words that name several classes: (singular words, plural words, classes).
GROUPS: dict[str, tuple[tuple[str, ...], tuple[str, ...], frozenset[str]]] = {
    "toys": (
        ("toy",),
        ("toys",),
        frozenset({"teddy bear", "sports ball", "toy car", "block", "doll"}),
    ),
    "clothes": (
        ("piece of clothing",),
        ("clothes", "clothing", "laundry", "washing"),
        frozenset({"sock", "shirt", "sweater", "jacket", "towel"}),
    ),
    "shoes": ((), ("shoes", "footwear"), frozenset({"shoe", "boots"})),
    "dishes": (
        ("dish",),
        ("dishes", "dirty dishes", "crockery"),
        frozenset({"cup", "bowl", "plate", "glass", "spoon", "fork", "teapot"}),
    ),
    "rubbish": (
        (),
        ("rubbish", "trash", "garbage", "litter", "junk"),
        frozenset({"banana", "apple", "wrapper", "drink can", "paper"}),
    ),
}

# Words for any of several kinds of furniture.
KINDS_OF: dict[str, frozenset[str]] = {
    "table": frozenset({"dining table", "coffee table", "side table"}),
    "tables": frozenset({"dining table", "coffee table", "side table"}),
}

AREAS: dict[str, tuple[str, ...]] = {
    "kitchen": ("kitchen",),
    "living room": ("living room", "lounge", "sitting room", "front room"),
    "bedroom": ("bedroom",),
    "hallway": ("hallway", "hall", "corridor", "entrance"),
    "bathroom": ("bathroom",),
    "dining room": ("dining room",),
}

COLOURS = (
    "red",
    "blue",
    "green",
    "yellow",
    "white",
    "black",
    "grey",
    "brown",
    "pink",
    "orange",
    "purple",
    "silver",
    "gold",
)

# Words that mean the same colour.
COLOUR_WORDS = {"gray": "grey", "dark blue": "blue", "light blue": "blue"}

IRREGULAR = {
    "mouse": "mice",
    "shelf": "shelves",
    "boots": "boots",
    "scissors": "scissors",
    "clothes": "clothes",
    "laundry": "laundry",
    "chest of drawers": "chests of drawers",
    "piece of paper": "pieces of paper",
    "scrap of paper": "scraps of paper",
    "pair of boots": "pairs of boots",
    "pair of scissors": "pairs of scissors",
    "piece of clothing": "pieces of clothing",
    "paper": "papers",
    "tv": "tvs",
}


def plural(word: str) -> str:
    if word in IRREGULAR:
        return IRREGULAR[word]
    if word.endswith(("s", "x", "ch", "sh")):
        return word + "es"
    if word.endswith("y") and word[-2:-1] not in ("a", "e", "o", "u"):
        return word[:-1] + "ies"
    return word + "s"


@dataclass(frozen=True)
class Vocabulary:
    """Classes of things and furniture with the words people use for them.

    A class is the name a room generator or detector gives a kind of object, such as `"cup"` or
    `"dining table"`. Areas are parts of a room, such as `"kitchen"`.
    """

    things: dict[str, tuple[str, ...]] = field(default_factory=lambda: dict(THINGS))
    furniture: dict[str, tuple[str, ...]] = field(default_factory=lambda: dict(FURNITURE))
    groups: dict[str, tuple[tuple[str, ...], tuple[str, ...], frozenset[str]]] = field(
        default_factory=lambda: dict(GROUPS)
    )
    kinds_of: dict[str, frozenset[str]] = field(default_factory=lambda: dict(KINDS_OF))
    areas: dict[str, tuple[str, ...]] = field(default_factory=lambda: dict(AREAS))
    colours: tuple[str, ...] = COLOURS
    # One puts things in these, and on the rest.
    inside: frozenset[str] = frozenset(
        {
            "sink",
            "toy box",
            "laundry basket",
            "bin",
            "drawer",
            "cupboard",
            "wardrobe",
            "dishwasher",
            "fridge",
            "dresser",
        }
    )
    openable: frozenset[str] = frozenset(
        {"door", "window", "drawer", "cupboard", "wardrobe", "dishwasher", "fridge"}
    )
    # How to say a class, where its name isn't what people say.
    say: dict[str, str] = field(
        default_factory=lambda: {
            "sports ball": "ball",
            "potted plant": "plant",
            "hair drier": "hair dryer",
            "dining table": "table",
            "coffee table": "coffee table",
        }
    )

    def name(self, cls: str) -> str:
        return self.say.get(cls, cls)

    def plural_name(self, noun: str) -> str:
        if noun in self.groups or (noun in self.kinds_of and noun.endswith("s")):
            return noun
        return plural(self.name(noun))

    def singular_name(self, noun: str) -> str:
        if noun in self.groups and self.groups[noun][0]:
            return self.groups[noun][0][0]
        return self.name(noun)

    def covers(self, noun: str, cls: str) -> bool:
        """Whether `noun` (a class, group or kind of furniture) includes the class `cls`."""
        if noun == cls:
            return True
        if noun in self.groups:
            return cls in self.groups[noun][2]
        return cls in self.kinds_of.get(noun, ())

    def is_thing(self, noun: str) -> bool:
        return noun in self.things or noun in self.groups

    def is_area(self, place: str) -> bool:
        return place in self.areas

    def prep_for(self, cls: str) -> str:
        """`in` or `on`: how a thing is put on or in a piece of furniture or an area."""
        return "in" if cls in self.inside or cls in self.areas else "on"

    def thing_words(self) -> dict[tuple[str, ...], tuple[str, bool]]:
        """Words for things and groups, to (class or group, whether plural)."""
        words: dict[tuple[str, ...], tuple[str, bool]] = {}
        for cls, synonyms in self.things.items():
            for word in synonyms:
                words.setdefault(tuple(plural(word).split()), (cls, True))
            for word in synonyms:
                words[tuple(word.split())] = (cls, False)
        for group, (singular, many, _) in self.groups.items():
            for word in singular:
                words[tuple(word.split())] = (group, False)
            for word in (group, *many):
                words[tuple(word.split())] = (group, True)
        return words

    def place_words(self) -> dict[tuple[str, ...], tuple[str, bool]]:
        """Words for furniture, kinds of it and areas, to (class, kind or area, whether plural)."""
        words: dict[tuple[str, ...], tuple[str, bool]] = {}
        for cls, synonyms in self.furniture.items():
            for word in synonyms:
                words.setdefault(tuple(plural(word).split()), (cls, True))
            for word in synonyms:
                words[tuple(word.split())] = (cls, False)
        for kind in self.kinds_of:
            words[tuple(kind.split())] = (kind, kind.endswith("s"))
        for area, synonyms in self.areas.items():
            for word in synonyms:
                words[tuple(word.split())] = (area, False)
        return words


WORDS = Vocabulary()
