"""A person types what the robot should do, in a terminal, alone or beside the viewer.

python -m robots_gym.chat            # with the stub robot in a generated room
python -m robots_gym.chat --seed 4
"""

import argparse
import queue
import sys
import threading
from collections.abc import Callable

from robots_gym.language import Reply
from robots_gym.operator import Conversation, Robot, StubRobot, judge, random_room
from robots_gym.tasks import Item, Room, in_place
from robots_gym.vocabulary import WORDS, Vocabulary

QUIT = {"quit", "exit", "/quit", "/exit", "bye"}


class Typed:
    """An operator who types. Lines are read on a thread, so a viewer keeps running meanwhile.

    With `wait`, `respond` waits for the next line whenever the robot has nothing to do; without,
    it returns None until a line has come. `commands` answer lines such as `/room` directly.
    """

    def __init__(
        self,
        wait: bool = True,
        commands: dict[str, Callable[[], str]] | None = None,
        read: Callable[[], str] = input,
        show: Callable[[str], None] = print,
    ) -> None:
        self.wait = wait
        self.commands = commands or {}
        self.show = show
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.closed = False

        def listen() -> None:
            while True:
                try:
                    line = read()
                except EOFError:
                    line = None
                self.lines.put(line)
                if line is None or line.strip().lower() in QUIT:
                    return

        threading.Thread(target=listen, daemon=True).start()

    def respond(self, reply: Reply | None) -> str | None:
        while not self.closed:
            try:
                line = self.lines.get(block=self.wait and reply is None)
            except queue.Empty:
                return None
            if line is None or line.strip().lower() in QUIT:
                self.closed = True
                return None
            line = line.strip()
            if line in self.commands:
                self.show(self.commands[line]())
            elif line:
                return line
        return None


def describe_room(room: Room, words: Vocabulary = WORDS) -> str:
    """What a person sees: things out of place, dirt, and what is open."""
    by_id = room.things

    def said(item: Item) -> str:
        colour = f"{item.colour} " if item.colour else ""
        piece = by_id.get(item.on or "")
        where = f"on the {words.name(piece.cls)}" if piece else "on the floor"
        return f"a {colour}{words.name(item.cls)} {where}"

    out = [said(i) for i in by_id.values() if i.belongs and not in_place(i, by_id)]
    opened = [words.name(i.cls) for i in by_id.values() if i.open]
    return (
        f"Out of place: {', '.join(out) or 'nothing'}.\n"
        f"Dirty spots: {len(room.stains)}. Open: {', '.join(opened) or 'nothing'}."
    )


def chat(robot: Robot, operator: Typed, show: Callable[[str], None] = print) -> None:
    """Talks until the person quits, showing what the robot understood and says."""
    talk = Conversation(operator, robot)
    while not talk.over:
        for who, words in talk.step():
            if who == "operator":
                heard = getattr(robot, "heard", None)
                if heard is not None and heard.tasks:
                    show("  (understood: " + "; ".join(t.words() for t in heard.tasks) + ")")
            else:
                show(f"robot> {words}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Type what the robot should do.")
    parser.add_argument("--seed", type=int, default=0, help="which generated room")
    args = parser.parse_args()
    room = random_room(args.seed)
    robot = StubRobot(room)
    dirt = sum(d.amount for d in room.dirt())
    wanted = {i.id: False for i in room.items() if i.open is not None and i.cls != "door"}
    commands = {
        "/room": lambda: describe_room(room),
        "/score": lambda: str(judge(room, dirt, wanted)),
    }
    print(describe_room(room))
    print("Tell the robot what to do. /room shows the room, /score the result, quit ends.")
    chat(robot, Typed(commands=commands, read=lambda: input("you> ")))
    print(judge(room, dirt, wanted))


if __name__ == "__main__":
    sys.exit(main())
