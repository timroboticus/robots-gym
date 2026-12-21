from robots_gym.language import Dialogue
from robots_gym.operator import ScriptedOperator, StubRobot, converse, exam, random_room
from robots_gym.tasks import Kind, Relation, Target, Task


def test_the_robot_understands_every_operator_sentence():
    seeds = range(3000)
    failed = [s for s in seeds if (e := exam(s)).misunderstood or e.unexpected]
    assert failed == []


def test_a_robot_that_does_everything_cleans_the_room():
    for seed in range(200):
        score = exam(seed).score
        assert (score.tidy, score.dirt, score.doors) == (1.0, 1.0, 1.0), seed


def test_an_exam_repeats():
    assert exam(7).log == exam(7).log
    assert exam(7).log != exam(8).log


def test_a_robot_that_does_nothing_fails():
    room = random_room(3)
    person = ScriptedOperator(room, 3)

    class Idle(StubRobot):
        def work(self):
            self.queue.clear()

    converse(person, Idle(room))
    assert person.score().total < 1.0


def test_task_words_mean_the_task():
    tasks = [
        Task(Kind.PUT, Target("cup", "red", Relation("on", "table")), Relation("in", "sink")),
        Task(Kind.PUT_AWAY, Target("toys", every=True)),
        Task(Kind.PICK_UP, Target("book", nearest=True)),
        Task(Kind.TIDY, area=Relation("in", "kitchen")),
        Task(Kind.VACUUM, area=Relation("by", "door")),
        Task(Kind.WIPE, Target("coffee table")),
        Task(Kind.CLOSE, Target("drawer", every=True)),
        Task(Kind.OPEN, Target("window")),
        Task(Kind.COME_HERE),
        Task(Kind.STOP),
    ]
    for task in tasks:
        assert Dialogue().hear(task.words()).tasks == (task,), task.words()
