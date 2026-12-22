"""The humanoid on a ninja course: sprint, hurdles, tilted slabs, boxes, gaps, ramps and a beam.

A script steers it (`robots_gym.LaneRule`): along the middle of the lane, 1.5 m/s on the sprint and
`--speed` elsewhere. It reads where the robot is in the lane from the `true_*` signals, which a real
robot doesn't have; the legs are a network's (`agility.bin`, or the walk without it), which only has
the robot's own senses.

python examples/ninja.py 3                         # course 3, all stations
python examples/ninja.py 3 --level 1               # as hard as it gets
python examples/ninja.py --station gaps            # one station only
python examples/ninja.py 3 --video ninja.mp4       # films one course (needs ffmpeg)
python examples/ninja.py --robot DIR/humanoid.ron  # its networks are in DIR/humanoid/
"""

import argparse
import os
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np

import robots_gym as gym

FPS = 25


class Run(gym.Task):
    """Ends at the goal or when time is up. Also the policy, and the caption."""

    observation_size = 1

    def __init__(self, rule: gym.LaneRule, seconds: float) -> None:
        self.rule, self.seconds = rule, seconds
        self.signals: gym.Signals = {}

    def bind(self, config, num_envs):
        pass

    def reset(self, signals, mask):
        self.signals, self.falls, self.fallen, self.done_s = signals, 0, False, None
        self.start_s = float(signals["time_s"][0, 0])
        self.track = [(self.start_s, float(signals["true_along_m"][0, 0]))]

    def observe(self, signals):
        return np.zeros((1, 1), np.float32)

    def step(self, signals, actions):
        self.signals = signals
        now, along = float(signals["time_s"][0, 0]), float(signals["true_along_m"][0, 0])
        self.track = [(t, a) for t, a in self.track if t > now - 1.0] + [(now, along)]
        fallen = signals["mode"][0, 0] in (1, 2)
        self.falls += fallen and not self.fallen
        self.fallen = fallen
        if self.done_s is None and along >= signals["true_lane_m"][0, 0]:
            self.done_s = now
        # A moment at the goal, for the film.
        over = now - self.start_s > self.seconds or (
            self.done_s is not None and now > self.done_s + 1.5
        )
        never = np.zeros(1, np.bool_)
        return gym.StepResult(np.zeros(1, np.float32), never, np.array([over]), {})

    def __call__(self, observation, first):
        return self.rule(self.signals)

    def caption(self) -> str:
        s = self.signals
        (then, was), (now, along) = self.track[0], self.track[-1]
        mps = (along - was) / max(now - then, 1e-3)
        station = gym.NINJA_STATIONS[int(s["true_station"][0, 0])]
        if self.done_s is not None:
            station = f"finished in {self.done_s - self.start_s:.1f} s"
        falls = f"{self.falls} fall{'' if self.falls == 1 else 's'}"
        return (
            f"{station}   {along:4.1f} of {s['true_lane_m'][0, 0]:.1f} m   "
            f"{now - self.start_s:5.1f} s   {mps:.1f} m/s   {falls}"
        )


def film(shots: Path, video: Path) -> None:
    frames = sorted(shots.glob("s*.png"))
    if not frames:
        print("No pictures were saved.")
        return
    # Numbered anew: a picture can be missing when the window was slow.
    for i, frame in enumerate(frames):
        frame.rename(shots / f"f{i:06}.png")
    # H.264 plays everywhere, but not every ffmpeg has the same encoder for it.
    listed = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    encoders = [["libx264", "-crf", "20"], ["libopenh264", "-b:v", "6M"]]
    encoder = next((["-c:v", *e] for e in encoders if f" {e[0]} " in listed.stdout), [])
    command = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS)]
    command += ["-i", str(shots / "f%06d.png"), *encoder, "-pix_fmt", "yuv420p"]
    command += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(video)]
    subprocess.run(command, check=True)
    print(f"{video}: {len(frames) / FPS:.0f} s")


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("course", nargs="?", type=int, default=1, help="number of the first course")
parser.add_argument("--level", type=float, default=0.5, help="difficulty, 0 to 1")
parser.add_argument("--station", choices=gym.NINJA_STATIONS, help="a course of only this station")
parser.add_argument("--speed", type=float, default=0.8, help="m/s off the sprint")
parser.add_argument("--seconds", type=float, default=120.0, help="time for a course")
parser.add_argument("--robot", type=Path, default=gym.HUMANOID, help="the robot's file")
parser.add_argument("--video", type=Path, help="film the course into this .mp4 and close")
args = parser.parse_args()
warnings.filterwarnings("ignore", module="robots_gym")
if not (args.robot.with_suffix("") / "agility.bin").exists():
    print(
        "It has no network for this yet (agility.bin), so it walks and climbs as it does elsewhere."
    )
world = gym.WorldConfig(
    robot=args.robot,
    ninja=(args.level, args.level),
    ninja_stations=(args.station,) if args.station else None,
    arena_size_m=36.0,
    obstacles=0,
    picture_px=None,
    battery_soc=(1.0, 1.0),
)
task = Run(gym.LaneRule(gym.full_speeds(args.robot), mps=args.speed), args.seconds)
if args.video is None:
    print("R runs this course again, N goes to the next one, P shoves the robot.", flush=True)
    gym.view(task, world, task, seeds=range(args.course, args.course + 100))
else:
    # Beside the film: a minute is over a gigabyte of pictures, too much for a /tmp in memory.
    with tempfile.TemporaryDirectory(dir=args.video.resolve().parent) as shots:
        os.environ.update(ROBOTS_SHOTS=shots, ROBOTS_SHOTS_EVERY=str(1 / FPS))
        gym.view(task, world, task, seeds=[args.course])
        film(Path(shots), args.video)
