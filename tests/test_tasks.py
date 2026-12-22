import random

from robots_gym.language import Dialogue
from robots_gym.operator import exam, random_room
from robots_gym.tasks import HAND, MOVE, Kind, TaskSampler, capabilities_from


def test_sampled_tasks_are_heard_as_they_were_meant():
    count, rooms = 0, 0
    while count < 10_000:
        room = random_room(rooms)
        sampler = TaskSampler(room, difficulty=rooms % 6 / 5)
        rng = random.Random(rooms)
        rooms += 1
        for _ in range(10):
            talk = Dialogue(room)
            for task in sampler.sample(rng):
                heard = talk.hear(task.words())
                assert heard.tasks == (task,), (rooms - 1, task.words(), heard)
                count += 1


def test_harder_names_things_in_more_ways():
    room = random_room(1)
    easy = TaskSampler(room, difficulty=0.0)
    hard = TaskSampler(room, difficulty=1.0)
    assert easy.rungs == ("noun",) and len(hard.rungs) == 6
    rng = random.Random(0)
    assert max(len(hard.sample(rng)) for _ in range(50)) == 3
    assert max(len(easy.sample(rng)) for _ in range(50)) == 1


def test_what_a_robot_can_do_follows_its_roles():
    arm = {"legs": [], "arms": [{"hand": {"joint": "x"}}]}
    assert capabilities_from(arm) == {HAND}
    assert capabilities_from(arm, wheels=True) == {HAND, MOVE}
    sampler = TaskSampler(random_room(2), capabilities_from(arm), difficulty=1.0)
    rng = random.Random(0)
    tasks = [t for _ in range(300) for t in sampler.sample(rng)]
    assert {t.kind for t in tasks} <= {Kind.PICK_UP, Kind.PUT, Kind.PUT_AWAY, Kind.WIPE}.union(
        {Kind.OPEN, Kind.CLOSE, Kind.STOP}
    )
    for t in tasks:
        assert t.destination is None or t.destination.place != "floor"
        assert t.target is None or all(room_item(sampler, i).on is not None for i in t.target.ids)


def room_item(sampler, id):
    return next(i for i in sampler.room.items() if i.id == id)


def test_a_robot_that_does_everything_does_a_sampled_chain():
    for seed in range(200):
        e = exam(seed, difficulty=seed % 6 / 5)
        assert e.misunderstood == [] and e.unexpected == [], (seed, e.log)
        assert e.chain_done == len(e.chain), (seed, e.log)
