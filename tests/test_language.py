import pytest

from robots_gym.language import Dialogue
from robots_gym.tasks import Item, Kind, Room

# Sentences that the scripted operator never says, and what they mean.
SAID = [
    ("yo robot, chuck that banana skin in the bin", "put the banana in the bin"),
    ("the mugs need to go in the dishwasher", "put all the cups in the dishwasher"),
    (
        "could you possibly gather up the toys and put them in the toy chest",
        "pick up all the toys | put all the toys in the toy box",
    ),
    ("I'd love it if you hoovered the rug", "vacuum on the rug"),
    ("please take the dirty dishes to the sink", "put all the dishes in the sink"),
    (
        "pick up the shoes by the door and put them on the shoe rack",
        "pick up all the shoes by the door | put all the shoes by the door on the shoe rack",
    ),
    (
        "put the remote on the coffee table and then close the fridge",
        "put the remote on the coffee table | close the fridge",
    ),
    ("tidy up the kitchen", "tidy up in the kitchen"),
    ("clean the kitchen table", "wipe the table"),
    ("wipe down the counters", "wipe all the counters"),
    ("vacuum under the dining table", "vacuum under the table"),
    ("sweep up the crumbs under the table", "vacuum under the table"),
    ("hoover around the couch", "vacuum by the couch"),
    ("close all the drawers in the dresser", "close all the drawers in the dresser"),
    ("shut the cupboard door", "close the cupboard"),
    ("bring me the remote", "pick up the remote | come here"),
    ("fetch me my phone", "pick up the phone | come here"),
    ("come over here please", "come here"),
    ("stop what you are doing", "stop"),
    ("hang on a second", "stop"),
    ("put the book back where you found it", "put away the book"),
    ("pick up the closest toy", "pick up the nearest toy"),
    (
        "grab any cup and put it in the sink",
        "pick up the nearest cup | put the nearest cup in the sink",
    ),
    ("throw out the rubbish", "put all the rubbish in the bin"),
    ("get rid of the wrappers on the floor", "put all the wrappers on the floor in the bin"),
    ("put the sweater in the closet please mate", "put the sweater in the wardrobe"),
    ("can you pop the jumper in the wardrobe", "put the sweater in the wardrobe"),
    ("the laptop goes back on the desk", "put the laptop on the desk"),
    ("hang the jacket on the coat hook", "put the jacket on the coat rack"),
    ("put the pillows back on the sofa", "put all the cushions on the couch"),
    ("straighten up the living room", "tidy up in the living room"),
    (
        "there's a sock under the bed, could you put it in the hamper",
        "put the sock under the bed in the laundry basket",
    ),
    ("put both cups in the sink", "put all the cups in the sink"),
    ("put the cup on the table in the sink", "put the cup on the table in the sink"),
    ("move the cushion from the floor to the couch", "put the cushion on the floor on the couch"),
    ("place the teddy on the bed", "put the teddy bear on the bed"),
    ("put the ball down", "put the ball on the floor"),
    ("leave the book on the shelf", "put the book on the shelf"),
    ("let's get this room cleaned up", "tidy up the room"),
    ("can you clean up the floor", "vacuum the room"),
    ("clean up the spill by the fridge", "vacuum by the fridge"),
    ("dust the shelves", "wipe all the shelves"),
    ("give the coffee table a good clean", "wipe the coffee table"),
    (
        "pick up the stuffed animal and put it away, then come back here",
        "pick up the teddy bear | put away the teddy bear | come here",
    ),
    ("please close the window, it is cold", "close the window"),
    ("open the window a bit, it's stuffy in here", "open the window"),
    (
        "first tidy up, then vacuum the floor, and finally wipe the table",
        "tidy up the room | vacuum the room | wipe the table",
    ),
    ("put away everything on the floor", "put away everything on the floor"),
    ("clear the coffee table", "put away everything on the coffee table"),
    (
        "could you put the clothes in the laundry basket and the toys in the toy box",
        "put all the clothes in the laundry basket | put all the toys in the toy box",
    ),
    ("the kitchen table could do with a wipe", "wipe the table"),
    ("would you mind shutting the fridge", "close the fridge"),
    (
        "Mugs in the sink please, and the books on the shelf",
        "put all the cups in the sink | put all the books on the shelf",
    ),
]


@pytest.mark.parametrize(("sentence", "meaning"), SAID)
def test_sentences_the_operator_never_says(sentence, meaning):
    heard = Dialogue().hear(sentence)
    assert " | ".join(t.words() for t in heard.tasks) == meaning


def test_what_it_does_not_know_makes_it_ask():
    heard = Dialogue().hear("please defenestrate the zorb")
    assert not heard.understood
    assert heard.question is not None


def room() -> Room:
    return Room.of(
        [
            Item("table", "dining table", (1, 1)),
            Item("sink", "sink", (4, 4)),
            Item("shelf", "shelf", (5, 2)),
            Item("door", "door", (0, 4), open=True),
            Item("red", "cup", (1, 1), "red", on="table", belongs="sink"),
            Item("blue", "cup", (3, 1), "blue", belongs="sink"),
            Item("book", "book", (3, 3), "green", belongs="shelf"),
        ]
    )


def test_it_asks_which_one_and_understands_the_answer():
    talk = Dialogue(room())
    heard = talk.hear("put the cup away")
    assert heard.question is not None
    assert heard.question.text == "Which cup: the red one or the blue one?"
    heard = talk.hear("the one on the floor")
    assert [t.target.ids for t in heard.tasks if t.target] == [("blue",)]


def test_corrections_replace_what_was_asked():
    talk = Dialogue(room())
    said = "pick up the cup on the table and put it in the sink, then vacuum by the door"
    first = talk.hear(said)
    assert [t.kind for t in first.tasks] == [Kind.PICK_UP, Kind.PUT, Kind.VACUUM]
    heard = talk.hear("no, the other cup")
    assert set(heard.drop) == set(first.tasks[:2])
    assert {t.target.ids for t in heard.tasks if t.target} == {("blue",)}
    heard = talk.hear("actually, put it on the shelf")
    assert [t.words() for t in heard.tasks] == ["put the other cup on the shelf"]
    assert heard.drop


def test_a_new_destination_and_cancelling():
    talk = Dialogue(room())
    talk.hear("put the green book on the table")
    heard = talk.hear("sorry, I meant the shelf")
    assert [t.words() for t in heard.tasks] == ["put the green book on the shelf"]
    heard = talk.hear("never mind")
    assert heard.drop and not heard.tasks
    talk.hear("close the door and vacuum")
    heard = talk.hear("don't vacuum")
    assert [t.kind for t in heard.drop] == [Kind.VACUUM]


def test_where_it_should_go():
    talk = Dialogue(room())
    heard = talk.hear("move the book")
    assert heard.question is not None and heard.question.slot == "where"
    heard = talk.hear("on the shelf")
    assert [t.words() for t in heard.tasks] == ["put the book on the shelf"]
