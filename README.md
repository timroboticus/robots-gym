# robots-gym

[Gymnasium](https://gymnasium.farama.org) environments for robots built from real parts. Many
simulations run in parallel in Rust ([engine](https://github.com/timroboticus/engine),
[framework](https://github.com/timroboticus/framework)); Python decides what the robot should
learn.

The policy stands in for the program on the robot's onboard computer. It sees only what wired,
powered sensors measure, and its commands reach the microcontroller after the time the computer
needs for one inference.

## Public API

Everything other modules and users may rely on. If it's not listed here, it's internal.

### Environments
- `$ROBOTS_CPU=70` keeps a process that imports `robots_gym`, with all it starts, to 70% of the processor's
  threads, the same ones for every such process (on Linux; elsewhere only the simulation keeps to it).
  `robots_gym.capacity` has `cpu_share()`, `cpu_threads()` and `gpu_share()` (`$ROBOTS_GPU`) for your own code.
  `cpu_threads()` is never more than the process may use (`taskset`). `capacity.probe()` returns a `Probe` with
  `threads`, `ram_gb` free and `ram_total_gb`, and the graphics card PyTorch sees, if it is installed: `card` (`nvidia`,
  `amd`, `intel`, `apple` or None) and `card_gb` free on it.
- `RobotVectorEnv(num_envs, world=WorldConfig(), task=GoalTask(), threads=0)`: a Gymnasium
  `VectorEnv`. `threads=0` uses every core, or the share in `$ROBOTS_CPU`; the result doesn't depend on it. Finished
  environments restart within the same step (`AutoresetMode.SAME_STEP`): `info["final_obs"]` has
  their last observation, `info["outcome"]` why they ended, `info["signals"]` all signals.
  `reset(options={"episode_seeds": [...]})` picks exact arenas.
- `RobotEnv(world, task)`: a single environment, registered as `robots/Goal-v0`.
- `view(policy, world, task, seeds)`: opens a window and runs one episode per seed.
  `policy(observations, is_first_step)` gets and returns a batch of one. Arrow keys or WASD take over
  while held (on legs also `Q` and `E`, to step sideways), `H` lights the headlight, `R` restarts the
  episode, `N` goes to the next one and `V` hides the pictures. `SO101` and `LEKIWI` have keys of their own, see below.
  With `$ROBOTS_SHOTS` set to a folder it saves the window every 2 simulated seconds (`t0042.png`, with the caption in
  `captions.txt`), and with `$ROBOTS_SHOTS_S` closes after that many simulated seconds. `$ROBOTS_SHOTS_EVERY` is
  another interval in seconds. One that isn't whole seconds, such as 0.04, is for films: the pictures are then counted
  (`s000042.png`), and the simulation runs one update per drawn picture instead of in real time.
  A policy with a method `panels()` can show its own: `None` for no change, or a list of (title,
  height × width × 3 picture, marks), with marks of (left, top, right, bottom, label, wanted) as
  shares of the picture. A method `caption()` sets a text at the bottom of the window (`None`: no change).
- `env.reload_networks(changed=False)`, on both environments and on a `SimConfig` (`env.sim_config`): reads the files
  of the networks that the robot's own program runs again (the humanoid's `policy.bin` and those in the folder beside
  its file, the duck's `walk.bin`), in every simulation made from that config, without a reset: each robot decides
  with the new one from its next decision on, and keeps what it remembers. It returns each file with `None`, or with
  why it was refused: a file that is cut off, has other sizes or numbers that are not finite leaves the network as it
  was. `changed=True` reads only files that have changed and were then left alone for half a second, which is what
  to call again and again beside a training that writes them. `sim_config.replace_network("legs.bin", data)` takes
  the network from bytes instead. Nothing is read unless you call it, so a seed still gives the same rollout.
  `view(..., reload_s=2)` looks every 2 seconds and prints what it read. Other files that came into the folder
  later are not found; a robot's network that Python runs (`ArmPolicy`, a model of Stable-Baselines3) is yours to
  make anew.
- Actions are throttle and steer in [−1, 1] (positive steer turns right), and on a robot with a
  headlight a third one that switches it on above 0. `HUMANOID`, `OPEN_DUCK_MINI`, `SO101` and `LEKIWI` have their own, see below. Take their number from
  the action space, or from `action_size` in `Task.bind`, since it depends on the robot.

### Recording and replaying episodes
`robots_gym.record` saves episodes, of a scripted rule or a policy, to learn from them or to look at a failure again.

- `Recorder(env, folder, signals=("true_position", "joint_angles_rad"), only=None)`: wraps a `RobotVectorEnv`, with the same
  `reset`, `step` and `sim_config`, and writes each finished episode to `folder` as `<seed>.npz` (`<seed>-2.npz` if that exists). `signals`
  names the signals to keep; pictures only if named. `only="success"` keeps only the episodes with that outcome. `saved`
  lists the files. The environment gives the same bits with a recorder as without.
- `Episode`: `world` (the settings by name), `task` (the name of its class), `seed`, `observations` (one more than actions:
  the last is `final_obs`), `actions` (as the simulation got them, within −1 to 1), `rewards`, `signals` (after each
  action), `outcome`, `replayable` and the `version` of robots-gym.
- `load(folder)` gives every episode of a folder, `load_episode(file)` one, and `world_of(episode)` its `WorldConfig`.
- `replay(episode, world=None, threads=1)`: runs the actions again on the same seed and returns the first step after which a
  kept signal differs, or `None` if all are the same bit for bit. In another `world` it shows from where a changed setting
  matters. Episodes that went on with a worn robot (`keep_wear`) are not `replayable`, since the wear is not in the seed.
- `Replayed(episode)`: a policy for `view(Replayed(episode), world_of(episode), task, [episode.seed])`, to watch it.
- `RobotVectorEnv.episode_seeds`: the seed of the episode that each simulation is in now.
- A file is replayed bit for bit by the version of robots-gym that wrote it. Another may simulate differently.
- `examples/record.py` records the arm's `PickRule` on 20 tables, replays the folder and shows one episode.

### `WorldConfig`
The robot (a framework design file, default `ROVER_PI`), `parts_dirs` with your own parts,
`control_hz`, and `macs`: the multiply-accumulates of one policy inference, which set the onboard computer's delay,
power draw and heat. `max_steer` (0.3) is the wheel command at full steer; above about 0.3 the rover spins faster than
its tires hold. The arena is `arena_size_m` (4) across with `obstacles` (10) boxes of `obstacle_size_m` (0.1 to 0.4)
kept `spawn_clearance_m` (0.4) from the start; the goal lies `goal_distance_m` (1 to 2.5) away and
`goal_clearance_m` (0.25) from walls and obstacles. `ambient_c` (15 to 35 °C) and `battery_soc` (0.4 to 1) are drawn per
episode. For robots with a camera: `picture_px` (width, height), `lighting` (kinds of light to
draw from, out of `LIGHTING`; all of them by default), `floor` (`"vinyl-floor"` reflects lamps) and
`marker` (a red post at the goal).

`LIGHTING` is `office`, `home`, `flickering`, `dim`, `dark`, `sun_through_window` and `outdoors`. The
default includes `dark`, where a picture is nearly black unless the robot has its headlight on: use
`lighting=("office", "home")` for pictures you can see.

`furnished=True` gives a room with real furniture and things, from the folder in `$ROBOTS_OBJECTS`
(see the [objects](https://github.com/timroboticus/objects) module), with `room_size_m`, `things` on
the floor, `robot_radius_m` (space kept free for the robot), and a `target` that has to be there, such as
`"chair"`. It is always indoors. `vision_s` is the time that a
vision model takes per picture on the onboard computer.

`room_type` (with `furnished=True`) makes the room from one of the objects module's recipes instead:
`living`, `kitchen`, `bedroom`, `child`, `hall` or `office` (`ROOM_TYPES`), with doors and drawers
that open, things where they belong and out of place, clothes, and dirt as specks on the floor and on
furniture. `mess` sets how messy, 0 (tidy) to 3, or is drawn per room if `None`; `room_size_m` and
`things` don't apply. `RobotVectorEnv.room(index)` and `RobotEnv.room()` return a `GeneratedRoom`
with what is there now: `items()` (`Item(id, cls, at, on, belongs, area, open)`, with `on` the id of
the piece it is on, `None` on the floor and `robot` when held), `dirt()` (`Dirt(id, at, radius_m,
amount, on, area)`, one per zone, from the specks left) and `robot_at()`; `refresh()` reads it again.
Class names are those of the operator's vocabulary (`robots_gym.rooms.WORDS`).

`object_variety=True` (with `furnished=True`) varies the objects from room to room: each is one of
eight variants of it in size (within the real sizes of its kind), proportions and colour, and its
density and friction are drawn anew. Off by default, which gives the rooms of before.

`RobotVectorEnv.overlaps(index, depth_m=0.005)` and `RobotEnv.overlaps(depth_m=0.005)` list solid shapes
inside each other by more than `depth_m`, a robot or thing against furniture or another thing, deepest
first: `(shape, shape, depth_m, contact)`, `contact` saying whether the simulator had a contact between them.
Solid things must never pass through each other, so a test can check any world with it.
`RobotVectorEnv.penetrations(index, tolerance_m=0.001)` and `RobotEnv.penetrations(tolerance_m=0.001)` do the
same, and also check what the world is built of against itself: walls, steps and furniture that stand still. Ask
it right after `reset()` to check a generator. Fixed shapes are named `static/<name>/<number>`, such as
`static/wall/4294967301`. `go-task worlds:audit` in the root asks it of every kind of world with every robot.

`picture_px=None` takes no pictures, which is much faster; a depth camera still measures. `picture_hz` takes fewer than one
for every action. `fine_depth=True` lets the humanoid see small things on the floor when it goes to a place, as it
always does on a course; it takes three times as long to simulate. `fallen=True` drops a
robot that gets up again (the humanoid; others are refused), so that it starts lying somehow; never in the floor, and with its grippers outside the rest of it. The episode starts once it has landed (every body slower than 0.15 m/s for 0.1 s, at most 2 s), before its firmware begins to get up. `fallen_where` says what is around it then: `open` (nothing),
`wall`, `corner`, `gap` (between two objects), `table` (under it) or `steps`. `stairs_m=(0.04, 0.12)` puts a flight
of four steps of such a height ahead of the robot, up and down again, with the goal behind it. It needs an arena of
at least 12 m. In a furnished room the steps lead to a platform against a wall, and `fallen_where` can't be used.

`terrain=(0.0, 1.0)` makes the floor of an arena uneven, with a roughness drawn from the range for each episode: 0 is
flat, 1 has slopes of up to 9°, ground that rolls by 8 cm, bumps of 3 cm, ramps of 25 cm, kerbs of 12 cm and stones of
up to 6 cm (engine's `TerrainConfig::rough`). Robots, obstacles and the goal stand on it; the ground is level under
stairs and around the start. The roughness has its own seed, so with `None` (the default) a seed gives the same world
as before. Not with `furnished`, `course`, `fallen` or an arm.

`wind_mps=(0, 10)` lets the wind blow from a random side, with `wind_gusts` (standard deviation as a share of the wind,
0.2). It pushes the robot and light things and cools the computer. It is the wind at the robot: near the ground it is
well below what a weather report says, which is for a height of 10 m. `visibility_m=(5, 10)` fills the air with dust, so
that one sees that far: optical distance sensors and depth cameras reach less far, ultrasonic ones as far as ever, and
pictures are veiled. `floor_friction=(0.3, 0.5)` is a dusty, slippery floor. All are off by default, and a seed keeps its
arena and goal with and without them. A `course` can't have dust in the air, because its tags are found without pictures.

Real hardware is not perfect (ADR 0038). Each of these is off by default, and draws its random numbers apart from
everything else, so that a seed keeps its world with and without it. `bounce=True` makes things bounce as their materials'
`restitution` says. `sensor_bias=True` gives IMUs, distance sensors and encoders the offsets of their datasheets, which
drift with temperature, and lets the bias of IMUs wander. `bus_drop_rate=0.01` makes commands and readings take the time
that their bytes need on servo and CAN buses, one after the other, and loses that share of them; a lost one leaves the last
in place (0: only the time). `gear_play=True` gives servos the play of their gears, which grows as they wear.
`lens_dust=True` starts lenses and the windows of optical distance sensors with a smudge, and lets them gather dust from
the air in the wind: pictures get darker and veiled where it lies, and distance sensors reach less far and now and then
read something right in front of them.

Every world measures heat and damage (see [Heat, damage and life](#heat-damage-and-life)). With `damage=True` they also
change what the robot does. `wear=(0, 0.8)` then starts every part and link somewhat worn, `broken=(0, 2)` with up to
two parts broken that the robot can do without (sensors, lamps, motors of single joints), `broken_parts=("imu",)` with
those that you name, and with `keep_wear=True`
the next episode goes on with the same robot until something essential breaks.

`hands=True` gives `HUMANOID` a gripper on each arm, and arms that a policy can move (see [A humanoid that walks](#a-humanoid-that-walks)).

`course=True` is an agility course for robots with legs: a post with printed tags that the robot has to find and get to. In an arena
(at least 10 m) it stands behind rows of obstacles with gaps of 0.8 to 1.2 m, in a furnished room at least 3 m away.

`ninja=(0.3, 0.7)` is a lane of stations to run, jump and balance over, for robots that get up, with the difficulty of
each episode drawn from that range (0 to 1). The lane is 1.6 m wide and goes through the middle of the arena, any way
round, straight ahead of the robot, which starts 1 to 1.4 m before the first station. Between two stations is 1 m of
flat floor, and the goal (`goal`, between two yellow posts) is 1.2 m behind the last. The stations, as in
`NINJA_STATIONS`:

| Station | What it is, from level 0 to level 1 |
| --- | --- |
| `sprint` | 5 m of flat floor between two painted lines |
| `hurdles` | 3 bars across the lane, 4 cm deep and 2 to 12 cm high, 0.9 to 1.3 m apart |
| `slabs` | 5 rows of 3 slabs, 40 cm deep: level and 2 cm high, to each up to 6 cm higher and tilted by up to 8° along and across |
| `boxes` | 2 boxes, 4 to 16 cm high and 0.8 to 1.2 m long, 1 m apart |
| `gaps` | a step of 10 cm, 4 platforms of 20 cm that are 0.7 to 1 m long, with gaps of 5 to 30 cm between them, and a step down |
| `ramps` | up a slope of 3 to 15° that is 1.2 m long, 0.6 m level, and down again |
| `beam` | a platform of 10 cm, a beam as high that is 2 m long and 50 to 22 cm wide, and a platform again |

`ninja_stations=("gaps",)` is a lane of only those stations, in that order. All of them need `arena_size_m` of at least
34.4, a single one less; `build()` says how much. The boxes count as floor: stepping on them is no collision. Not with
`course`, `furnished`, `stairs_m`, `terrain` or `fallen`. `LaneRule(full_speeds(robot), mps=0.8)` is a script for
examining legs there: called with the signals, it returns actions that keep the robot in the middle of the lane and
heading along it, at 1.5 m/s on the sprint and `mps` elsewhere, and stop it at the goal. It steers by the `true_*`
signals of the lane, which a robot doesn't have. `full_speeds(robot)` is what an action of 1 means for that robot's
file there. `examples/ninja.py` shows it in a window, with `--level`, `--station` and `--video FILE.mp4` (needs ffmpeg).

`build()` raises `ValueError` listing every wiring problem, and gives a Python
warning for what works but is risky, such as a 6 V motor on an 8.4 V pack.

`world.at(level)` is the same world made harder, from itself at `level` 0 (the very same `WorldConfig`, so the same
bits) to hard bounds at 1: wind up to 12 m/s (not in furnished rooms, which are indoors), dust down to 3 m of sight (not on a course), a dusty floor of friction 0.3
to 0.5 (from 0.7), the messiest rooms from recipes, steps up to 18 cm (only if it has `stairs_m`), wear up to 0.3 (only
with `damage`), and above 0.5 dim, flickering and dark light (only if `lighting` is set). Ranges only grow with
`level`; what is already harder stays.

### Scenarios: worlds to examine on
`robots_gym.scenarios` keeps the seeds that examine apart from those that train. `is_test(seed)` is true for one seed
in 16, by a hash of it. `test_seeds(base)` yields them from `base` up; `train_seed(rng)` draws a 63-bit seed that is
none. `RobotVectorEnv(..., train_only=True)` starts its episodes on such seeds only (off by default, which keeps the
seeds it always drew).

`SCENARIOS` names a `Scenario(name, world, count, base)` for each kind of world here: `humanoid-getup`,
`humanoid-walk`, `humanoid-kneel`, `humanoid-step`, `humanoid-stairs`, `humanoid-rooms`, `humanoid-living-room`,
`humanoid-course`, `humanoid-ninja` (the whole lane at level 0.5), `rover-goal`, `arm-pick` and `lekiwi-fetch`. `episode_seeds` are its first `count` test seeds from
`base`, `seeds(n)` the first `n`, `reset_options()` `{"episode_seeds": [...]}` for `reset`, and `at(level)` the same
seeds in a harder world. Each scenario has seeds of its own.

`likely_range(hits, total)` is where a share likely is, 95 % sure (Wilson's interval), for exams of a few hundred
worlds: 17 of 20 gives 0.64 to 0.95.

`examples/worlds_report.py [SCENARIO...] [--worlds 20] [--level 0] [--check]` prints each scenario's settings and text
histograms of what was drawn: the way to the goal, wind, light, battery and, in rooms from recipes, the objects.
`--check` also builds the first worlds twice and compares them.

### Tasks
Subclass `Task` for your own; no Rust needed. Everything is vectorised: every signal has shape
(N, width) for N environments, also those of a single number. This one rewards speed:

```python
import numpy as np
from robots_gym import RobotVectorEnv, StepResult, Task


class SpeedTask(Task):
    def bind(self, config, num_envs):
        self.observation_size = len(config.range_max_m) + 1
        self.start_s = np.zeros(num_envs)

    def reset(self, signals, mask):  # new episodes began where mask is true
        self.start_s[mask] = signals["time_s"][mask, 0]

    def observe(self, signals):  # (N, observation_size)
        near = np.minimum(np.nan_to_num(signals["ranges_m"], nan=2.0), 2.0) / 2.0
        return np.column_stack([near, signals["gyro_rad_s"][:, 1] / 4.0]).astype(np.float32)

    def step(self, signals, actions):  # every array has shape (N,)
        crashed = signals["collided"][:, 0] > 0
        late = (signals["time_s"][:, 0] - self.start_s >= 20.0) & ~crashed
        reward = actions[:, 0] - 10.0 * crashed
        return StepResult(reward, crashed, late, {"crashed": crashed, "timeout": late})


env = RobotVectorEnv(8, task=SpeedTask())
observations, info = env.reset(seed=0)
observations, rewards, terminated, truncated, info = env.step(np.ones((8, 2)))
```

- `bind(config, num_envs)` runs once and must set `observation_size`, the numbers that `observe`
  returns per environment. `config` has the robot's `range_max_m`, `action_size` and
  `wheel_counts_per_rad` (signed, so that forward is positive on both sides; `None` without wheels).
- `step` returns a `StepResult(reward, terminated, truncated, outcome)`: arrays of shape (N,), and
  `outcome` with a mask for every reason an episode can end. Other shapes raise `ValueError`.
- `observe` may only use what the robot can measure, see Signals.

`GoalTask`: drive to a point without touching anything. It ends at the goal (within 0.2 m), on
collision, tipping over or power loss, and is truncated after 30 s. The goal's direction comes from
odometry (`estimated_goal`), which drifts as on a real robot.

`FindTask`: find the red post by sight and drive up to it (within 0.35 m). Observations are a dict of
`image` (height × width × 3, uint8) and `state` (turn rate, wheel speeds, last action). Nothing tells
the robot where the post is.

```python
world = WorldConfig(robot=ROVER_CAM, marker=True, floor="vinyl-floor")
env = RobotVectorEnv(64, world, FindTask())
```

`ObjectTask`: find an object of the kind `WorldConfig.target` in a furnished room and drive up to it
(within 0.4 m). `ROVER_VISION` has the camera, headlight and distance sensors for it. Observations are
a dict of `image`, `ranges_m`, `gyro_rad_s`, `accel_mps2`, `odometry`, `time_s`, and the numbers of the
newest `picture` (taken at `picture_s`), the one the vision model is `looking_at` and the last it has
`seen`. Use what a detector found in a picture only once that picture is `seen`.

A task with other observations than one row of numbers overrides `observation_space`.

### Families of designs
- `WorldConfig(variants=FILE)`: a file of framework's `Variants` (fields of the robot file and its body changed by path,
  as options or within ranges; see `examples/variants/`). Each variant is built and checked with framework's `check`
  (no errors, nothing solid inside anything else) and must keep the robot's signals; the rest are dropped. Every episode
  draws one of the others from its seed, on its own salted stream, so without `variants` nothing changes. With
  `keep_wear`, a robot keeps its design until it is new. `view()` shows the original.
- `SimConfig.variants`: labels of those kept; `dropped_variants`: label and reason of the others.
  `SimConfig.practice(variant=i)` exports variant `i` (one MJCF per kept variant).
- `_sim.design_choices(file)` (each choice with its options, the original first) and
  `_sim.design_variant(file, robot, picks, bodies)` (the robot file and body for one option of each choice) are for
  searches over designs, such as training's `generations`.

### Heat, damage and life
Every part and link has a temperature, and damage from 0 (new) to 1 (broken): by too much load, blows, shocks, wear
and heat. The numbers are estimates from datasheets and materials (see the engine's README for how): use them to compare
designs, or ways to drive one, not as a promise of hours.

- In a task, take the price of damage from `signals["true_harm"]`, the damage since the last action. `GoalTask(damage_penalty=...)` does so: it is the
  price of one whole part. `GoalTask(end_on_collision=False)` goes on after touching something. With `damage=True` an episode
  also ends with the outcome `broken`, when `true_broken` says that something essential is.
- What is broken gives NaN, like what is off: a task for `broken` worlds has to cope with that.
- `LifeMeter(config, control_hz)` compares robots: call `add(signals)` after every step, with a mask if only some
  environments count. `parts()` returns `PartLife(name, hours, broken_per_hour, hottest_c)`, the weakest first.

### Cameras
`ROVER_CAM` has a Raspberry Pi Camera Module 3 Wide and a headlight, and no range sensors. All
robots' pictures are computed together at the end of a step, on the graphics card. They show what
the camera saw a moment earlier, as on a real Pi, with blur, noise and exposure that takes time to
adapt; see engine's README for what is modelled. Pictures repeat exactly on the same graphics card
and driver, for any number of environments or threads, but may differ slightly on another. Robots
without a camera never use the graphics card.

### A humanoid that walks
`HUMANOID` is [Berkeley Humanoid Lite](https://lite.berkeley-humanoid.org): 0.8 m, 22 joints, with a head
of ours on top: 17.5 kg and 24 joints in all. It walks
with the policy that its designers trained, so nothing needs training. Get its body and policy once:

```sh
python -m robots_gym.get humanoid   # into ~/.cache/robots, or --folder FOLDER
```

They are not part of this package: the body is CC-BY-SA-4.0 and the policy MIT (`CREDITS.txt`). With
another folder, set `$ROBOTS_BODIES` to the one that `humanoid` is in. `robots_gym.config.bodies_folder()` says which
folder that is.

- Actions are walking ahead (1 is 1 m/s), turning right (1.5 rad/s), stepping to the right (0.5 m/s),
  finding its own way, and turning its head to the right and up. At 0 the head looks ahead and 30° down.
  Above 0 it roams and ignores the first three. Below 0 it goes to the post of a course, or to a place that the first three
  tell it: the direction (1 is 180° to the right), the distance (1 is 5 m) and how many seconds ago that was seen. It
  remembers the place, so tell it only when there is something new, and leave them at 0 otherwise.
  In the window, I/J/K/L move it.
  The policy turns them into 22 joint angles, 25 times per second of simulated time, whatever `control_hz`.
- Corrections of ours (`legs.bin`) make its walk faster and let it turn on the spot. Without that file, 1 means 0.5 m/s and it
  takes steps in a small circle instead.
- Its head turns 90° to both sides, and from 60° down to 30° up. Two servos turn it, ball bearings and brackets
  carry it, and a guard on the trunk takes the blow in a fall. The tilt servo sits 4 cm ahead of the pan axis, so that
  the chest stays out of the picture when it looks down; the servos' Position P Gain is 2550 (of 16383) instead of 800.
- While it walks, stands or kneels and you aim the head, a program of ours steadies the camera: it aims where you say
  from level and from the heading without the trunk's sway, whatever the trunk's tilt (from the IMU, 40 ms ahead from
  its gyro). Walking straight at 0.4 m/s the camera sways by 0.19° up and down and 0.45° sideways (standard deviation,
  over a second), instead of 0.37° and 1.28°. The pilot and climbing aim it as before. The picture still rolls with
  the trunk: the head has no axis for that.
- It has a RealSense D435i on its head: colour pictures, and depth (`depth_m`) from 0.3 to 3 m.
- After a fall it waits until it lies still and gets up by itself: `mode` is 0 while it walks, 1 while it lies
  and 2 while it gets up. If it isn't up after 5 s it tries another way.
- When it sees a step ahead, up or down, it climbs (`mode` 3) until 3.5 s after the last one. You still steer, but
  its head looks down by itself. It is made for steps of up to 12 cm;
  [training](https://github.com/timroboticus/training) has the results.
- For getting up and climbing, its motors may use up to 12 and 8 N·m instead of 4 and 6.
- In a `ninja` world, a sixth network runs the lane if it is in that folder (`agility.bin`): it sees and moves as the
  one that climbs does, and takes its place and the walk's whenever the robot is up (`mode` 3), at those torques, with
  the head looking down. An action of 1 then asks for 1.5 m/s ahead, 1.5 rad/s and 0.5 m/s to the right
  (`SimConfig.CONTRACT["humanoid"]["ninja_full"]`). Without it the robot walks and climbs there as elsewhere. To try
  another `agility.bin`, copy `robots/humanoid.ron` and the folder `robots/humanoid` somewhere, put it into the copied
  folder and give `robot=` the copied file.
- Those corrections, getting up, climbing, roaming and running a course are five networks of ours, trained with
  [training](https://github.com/timroboticus/training), in the folder named like the robot's file
  (`robots/humanoid/legs.bin`, `getup.bin`, `stairs.bin`, `pilot.bin` and `course.bin`; with hands `getup-hands.bin` and
  `kneel.bin`, `step.bin`). A robot file without such a folder only walks.
- With `hands=True` it has a gripper on each forearm: an aluminium jaw on two bearings that an STS3250 turns through a slip clutch of 1.8 N·m against a printed one, with rubber pads,
  on its own 12 V regulator and on the head's servo bus. The pads are parallel 8.1 cm apart, open to 10 cm and close at the tips.
  The action then has 29 numbers: the 6 above, the width of the left and of the right gripper (-1 closes and presses, 1 opens),
  whether the arms do as told (above 0) or as walking wants, the angles of the 10 joints of the arms (left shoulder pitch,
  roll, yaw, elbow pitch, roll, then the right), where -1 to 1 spans what each can do, 4 for kneeling, 2 for standing and 4 for looking at a place (below). A program of
  ours turns the arms there at up to 2 rad/s, whatever network moves the legs; only after a fall, while getting up and while
  kneeling are they the legs' network's. After a fall and while getting up the jaws are shut, tips together without pressing. `hand_width_m` (between the middles of the pads,
  from the jaw's angle) and `hand_load_nm` (what the servo tells, above 0 while it squeezes) are 2 wide, and the joint
  signals and `joint_temperatures_c` get the two grippers as their last columns. `walker::HOLDING` in `rust/src/walker.rs`
  is a pose that holds things in front. Its hands' and knees' roles come with them (`hands` and `knees` of `hands` in
  its file, ADR 0035). In the window, Z and X close or open the left and the right gripper and F holds
  the arms in front. `hands=True` also puts a knee pad of printed TPU on each shin, held by two cable ties, to kneel
  on. Without `hands`, everything is as before, to the last bit.
- Forearms held straight ahead make the designers' policy fall (13 of 20 walks at 0.4 m/s), elbows at 45° in 1 of 20;
  hanging they don't. A network practised with arms that an operator moves (training's `legs-arms-1`) didn't fall
  with them held out, but fell in furnished rooms, so `legs.bin` is still the earlier one.
  Its pads are finger pads of the engine (friction 0.5) and it squeezes with the servo's rated 1.57 N·m, about 13 to 18 N.
  With the arms hanging it carries a mug of 0.5 kg for 10 s of walking and it slips 1 mm; standing still it holds it for
  minutes, with the servo at 48 °C after 3. Before that `legs.bin`, with the elbows at 45° it carried 0.3 kg, but
  fell with 0.5 kg, and when it stopped; the mug hasn't been tried again.
  With hands it gets up with a network of its own, `getup-hands.bin`.
- **Kneeling** (`hands=True`): numbers 20 to 23 of the action are whether to kneel (above 0) and where the
  hand should go from the origin of the trunk: ahead and left as the trunk is turned (not tilted), and up, in metres. The hand
  on that side goes there. Above 0 it goes down onto its knee pads and holds the hand there (`mode` 4) while you close the
  gripper; at 0 or below it stands up again and walks on. If it leans over (trunk's up below 0.3) or isn't standing 6 s after
  it was told, it gets up as after a fall. `kneel.bin` does it: for things 0 to 4 cm high, 0.15 to 0.4 m ahead and
  0.15 to 0.3 m aside its hand was within 3 cm for 0.5 s in 45 of 100, none fell and all stood again; it bows rather
  than going down onto a knee. Without `kneel.bin` a program of ours tries the physicist's kneel (`rust/src/kneel.rs`),
  but it falls while it steps back.
- **Standing** (`hands=True`): number 24 above 0 makes it stand still on both feet (`mode` 5), its feet held where they
  are, balanced by a program of ours (`rust/src/stance.rs`) that feeds the joints the torque gravity asks of them. Up to
  0.5 the arms are yours. Above 0.5 its hand goes to the place in numbers 21 to 23 (as for kneeling), gripper pointing
  down: the hand on that side of the feet, the arm worked out every step from where the trunk is. At 1 it may also bend
  its knees, lean and turn its trunk toward the place, as far as its legs' motors hold it for long. Number 25 going above 0
  asks for a step: ahead and left in numbers 21 and 22 (m), and a turn to the right in 23 (rad); the program doesn't
  step well. `step.bin` steps instead, for as long as number 25 is above 0: the middle of the soles (`true_feet_m`)
  to the place in numbers 21 and 22 (from the trunk's origin, measured again every step), turned right by number 23
  (what is still to turn). How to drive it, as it was practised:
  1. Hold number 24 between 0 and 0.5 (stand still, arms yours) until `mode` is 5, with 25 at 0.
  2. Fix the goal once on the floor plan: the middle of `true_feet_m` (or your own estimate of the soles) plus the
     step, and the way the feet should face.
  3. Every step after that, give numbers 21 and 22 as that goal from the trunk's origin, ahead and left as the
     trunk is turned now (`true_position`, `true_heading`), 23 as the turn still to go, to the right (0 for none),
     and 25 at 1. Nothing else may write numbers 21 to 23 meanwhile, and 24 stays at or below 0.5: a hand's place
     there makes it step toward the hand. A goal given once in the trunk's frame and not measured again runs away
     as the trunk moves.
  4. When the soles are within 2 cm, or after 4 s, set 25 to 0 and keep 24 up for 1 to 2 s while the program
     takes over.
  Asked for 5 to 20 cm in any direction, turned by 0.3 rad or not, it ended within 2 cm 50
  times of 50, within 1 cm 38, and 0.02 rad off, without falling (`training`'s `humanoid step`). It only begins
  to stand still once its trunk is upright and still (up above 0.97, turning slower than 0.3 rad/s): begun at once
  after being put down, the program held 12 of 50 leaning, and they fell stepping.
  At 0 or below it walks again once it stands still. It reaches within 2 cm of 12 of 40 places 0.3 to 0.7 m ahead of
  the trunk and 0.45 to 0.9 m high upright, 16 leaning, without falling; `training`'s `humanoid reach` exam measures it.
- **Looking at a place** (`hands=True`): numbers 26 to 29 of the action are whether to keep the camera on a place
  (above 0), and where that is from the trunk's origin, ahead and left as the trunk is turned (not tilted), and up, in
  metres. It takes the place when the numbers change, and keeps the camera on it as it walks and turns, by its own
  reckoning (the gyro, and the speed it asks of its legs): within 1 to 3° of a point 1.5 m ahead while it walked 1.5 m
  ahead or turned 80°. The head turns no further than 90°: a place behind it is lost. `CleanRule` looks at what it
  works on.
- It can't see behind itself or anything nearer than 0.3 m.
- `python -m robots_gym.practice OUT.json [--hands]` writes the robot alone in MuJoCo's format (`mjcf`), with what each
  drive does (`joints`), to practise in another simulator. `SimConfig.practice()` returns the same.
  `robots_gym.practice.PART_NAMES` matches quoted names of the parts of the robots here, for a test that code finds
  parts by roles only.
- `SimConfig.CONTRACT` is what the programs here and the practices that train their networks must agree on (ADR 0049
  in the root), for the `humanoid` and the `duck` (a small robot on legs), as `rust/src/contract.rs` has it: the
  networks' `rate_hz` and `frames`; `action_rad` (walking and climbing) and `getup_rad` (getting up, kneeling,
  stepping) per action of 1; `most` and `getup_most`, the largest actions they see; `gyro_scale` and `speed_scale` in
  their rows; what an action of 1 asks of the walk, `full` and with `legs.bin` `legs_full` (ahead m/s, turning right
  rad/s, right m/s), and `turning_mps`; `ways` of getting up; `kneel_actions`, `stance_actions`, `look_actions`; the
  cameras' `depth_px`, `camera_px` (`finer` times as fine) and `pilot_px`; the pilot's `pilot_hz`, `pilot_frames`,
  `pilot_rest` (numbers beside the picture) and on a course `course_seen`, `course_far_m`, `course_ago_s`, `eye_m`,
  `tall_m`, `floor_m`; climbing's `stairs_pictures` and `stairs_ago_s`; `arm_rad_s`, `squeeze_m` and `holding` (the
  arms holding things in front, as actions). The duck's: `rate_hz`, `frames`, `action_rad`, `most`, `still` (the share
  of its fastest below which it stands) and `speed_scale`.
- `SimConfig.observation_row(network, **parts)` builds the row that a network of ours sees of a moment, as the program
  does: `still` (getting up, kneeling, stepping: `up`, `gyro`, `angles` from the start, `speeds`, `last`), `walk`
  (`legs.bin` and climbing: `wish` ahead, left and turning left, then `gyro`, `up`, `angles`, `speeds`, `last`) or
  `duck` (as `walk`, then `switches` and `rhythm`).
  `whole` is the row of a whole-body network, which moves every joint to bring a thing to a place: `thing` and `place`
  (each ahead and left of the trunk's origin as the trunk is turned but not as it is tilted, and how much higher, m),
  `gyro`, `up`, then of every joint, in the order of the body's, the head's and the jaws': `angles` from the start,
  `speeds`, `told` (what the program tells it, from the start) and `last` (the last action). In `CONTRACT`: it
  remembers `whole_frames` rows of `whole_rest` + 4 numbers per joint, then sees `whole_pictures` moments, the newest
  first and `stairs_ago_s` apart, each `whole_picture` numbers: the depth picture of `depth_px` and as large the
  middle of the one of `camera_px` (rows 18 to 35, columns 32 to 63), both as nearness (1 - m / 3, 0 where it sees
  nothing). Its actions for the legs are angles as a walking network's (`action_rad` for 1 from the start, within
  `most`). Its other actions move what each joint is told: within `whole_most`, by `whole_step_rad` for 1, a jaw no
  faster than its servo turns (3 rad/s, so 0.12 rad a decision); what a joint is told stays within its ends, a jaw's
  up to `whole_press_rad` past its closed end, so that it presses, and an arm's joint up to `whole_arm_press_rad` past
  either end, so that its motor can bear a load there. The thing and its place are told no farther than
  `whole_told_m` away: beyond that, their way and that distance. It begins at the angles that the joints have when
  the network takes over. Below `whole_fallen_up` of the trunk's up it has fallen. With the humanoid's 26 joints
  that is 5 x 116 + 2 x 1152 = 2884 inputs and 26 outputs. Only Rust programs can choose one so far (`Legs::Whole`,
  below).
- `SimConfig.action_at`: of the humanoid with hands, where each part of its action begins, as a dict: `hands`, `arms`
  (whether they do as told, then their angles), `kneel`, `stand` and `look`. `None` for other robots.
- Every robot's file has `roles` (framework's `roles`, ADR 0035): its legs with their feet and knees, its arms with
  their hands, its head with its camera. The programs here find the parts by them, and building the robot checks them
  against its body. `SimConfig.practice()` returns them too, as `roles`, with the names its `mjcf` gives: `legs` (each
  `joints`, the shapes of its `foot` and of its `knee` or `None`, and the joints that `bends` it at hip, knee and ankle or
  `None`), `arms` (each `joints` and a `hand` or `None`: its
  `joint`, `link`, `at_m`, `points`, `across`, the shapes of the fixed and the moving finger's `pads`, and `pad_m` and
  `face_m` of its width if it has one), `head` (`pan`, `tilt`, the `camera`'s body, or `None`) and `mirrors` (each
  joint of a left limb with the right one's).
- `WorldConfig(spread=...)` builds each robot slightly differently, from 0 (as designed) to 1 (by the full tolerance of
  its parts and materials, ADR 0039), drawn anew every episode. `SimConfig.practice()` returns the ranges at 1 as
  `spread`, with the names its `mjcf` gives: `shapes` (each `friction` and `mass_kg`, low and high; a mesh's pieces add
  `/` and their number), `bodies` (mass, low and high) and `joints` (each `strength` and `friction` as factors, low and
  high, and how far off its zero may be, `zero_offset_rad`).
- Use a `robot_radius_m` of 0.3 in a furnished room. Tasks of this package need wheels: write your own.

### A small robot that one can build
`OPEN_DUCK_MINI` is the [Open Duck Mini v2](https://github.com/apirrone/Open_Duck_Mini): two legs, 2 kg, 42 cm high with its legs
stretched, printed and moved by 14 servos. Nothing has to be downloaded. `robots/open-duck-mini.ron` lists its parts, and
`robots/open-duck-mini/body.ron` its links (Apache-2.0, see its first lines); their shapes are boxes of ours.

- Actions are walking ahead, turning right and stepping to the right, where 1 is 0.25 m/s, 1 rad/s and 0.15 m/s. `gait` in its file sets that.
- A network of ours (`walk.bin` in the folder named like the robot's file) turns them into angles of its ten leg joints, 50 times per second of
  simulated time. It gets what the robot measures: its gyro, which way is up, angles and speeds of those joints, the switches under its
  feet, its last answer and a rhythm, of the last 0.1 s. Without that file it stands still. It also does when it has fallen: it can't get up.
- `foot_switches` is 1 for the left and the right foot while something presses on it.
- Neck and head stay where they start. It has no camera, speaker or lights, and its antennas don't move.
- `course` and `fallen` don't go with it. `python -m robots_gym.practice OUT.json --robot open-duck-mini` writes it for another simulator.
- With `damage=True` it walks on without a servo of its neck or head, without one that turns a leg sideways (`walks_without` in its
  file), and without a foot switch. With any other servo or its IMU broken it stands still, because it would fall.
- `examples/duck.py` lets you steer it through furnished rooms.
- Not modelled: 0.5° of play in the gears, the servos' own protection, time on their bus, errors in how the servos' zeros are set.

### An arm on a table
`SO101` is the [SO-101](https://github.com/TheRobotStudio/SO-ARM100) follower arm with 12 V servos: five joints and a gripper,
0.63 kg, bolted to a table, with a D435i camera on a post at the opposite edge. Two wall adapters feed it, so `battery_soc` is 0. Nothing has to be downloaded. `robots/so101.ron` lists its parts, and `robots/so101/body.ron` its
links (Apache-2.0, see its first lines); their shapes are boxes of ours.

- `WorldConfig(robot=SO101, thing="block")` puts a 4 cm wooden block, or by its name one of the real objects in `$ROBOTS_OBJECTS`, on the table and a goal elsewhere on it, both `reach_m`
  (0.15 to 0.26 m) from the first joint and up to 60° to either side. Without a `thing`, the goal is in the air.
  `course`, `fallen`, `stairs_m` and `furnished` don't go with an arm.
- Its program finds the thing in the camera's depth picture (160 × 90 distances, 5 times a second, no graphics card needed): `thing_seen_m` is the
  middle and how many seconds ago it was seen, and `thing_seen_box` the box around it. Both stay as they were while the arm
  hides a part of the thing, such as when it holds it, and are NaN before the first time. The error for the block is 2 mm in the
  middle and 5 mm at most, for a baseball 7 and 10 mm. The camera never takes colour pictures, whatever `picture_px` is.
- An action is one angle per joint, in the order of the robot file: -1 to 1 spans what the joint can do, and the last one opens the gripper.
  A program on the computer turns the joints there no faster than their `max_speed_rad_s`. Zeros are therefore the middle of
  every range; `SimConfig.rest_action` keeps the arm as it starts.
- `SimConfig.reach(angles_rad, at_m, points, across=None, *, side=None, margin_rad=0.0, either_way=False, starts=None)`:
  angles that bring the hand to a place, searched from `angles_rad`, and how far from the place the hand stays. The place
  counts first; then the fingers point along `points` and close along `across` as near as they can, and without `across`
  the hand doesn't roll. It is the one solver for every arm: without `side` the robot's arm (also LeKiwi's), with `side`
  0 or 1 the humanoid's left or right hand in the frame of its trunk. `margin_rad` keeps the joints that far from their
  ends as long as the hand still gets there; `either_way` lets the jaw close against `across` too; `starts` are more
  angles to search from where `angles_rad` don't get there, such as `SimConfig.hand_starts_rad[side]`, the humanoid's arm
  held out (its standing reach starts from them too). `arm_hand(angles_rad)` is the other way round, and
  `arm_action(angles_rad)` and `arm_angles(action)` convert between angles and actions.
- `ReachTask`: bring the hand within 1.5 cm of `goal_m` for 0.5 s without touching the table. Ends with `success`, `collision`,
  `power_lost` or `timeout`.
- `PickTask`: bring the thing within 3 cm of `goal_m`, on the table and let go. Ends with `success`, `dropped` (off the table),
  `power_lost` or `timeout`.
- `PickRule(config, place=True, lift_m=0.1)`: a scripted rule that does it with what the robot measures and sees, or with `place=False` only lifts.
  On 50 unseen tables it placed the block 50 times, `baseball` 48, `clock_alarm` 32 and `clock` 26 times: high things fall over.
- `robots_gym.network`: the file of a trained network, in one place. `load(file or bytes)` gives the layers as
  `(weights, biases)`, `save(layers, header=True)` the bytes. A file is the count of layers, then each layer's rows,
  columns, weights and biases, little-endian; since this version it may begin with a header (`RBNN`, version 1, the
  activation), and the robots' programs read both. Write files without a header (`header=False`) as long as programs
  built before this version have to read them. In Rust: `Network::load`, `save` and `run`, and `NETWORK_VERSION`.
- `ArmPolicy(config, file)`: a network from `go-task gpu:train ROBOT=arm` in training, as `observations -> actions` for `PickTask`, with its `macs`.
  Ours is `robots/so101/pick.bin`; it practised with blocks of 3 to 5.5 cm, and in 40 % of its tries with a joint that failed: limp, or
  with a dead servo that says nothing. Where a silent joint leaves the hand unknown, `PickTask` gives the goal and the thing from the
  arm's base instead.
- `python -m robots_gym.practice OUT.json --robot so101` writes arm, table and block in MuJoCo's format, to practise in another
  simulator. `SimConfig.practice()` returns the same, with `hand` and `reach_m`.
- In the window, W/S, A/D and I/K move the hand, the arrow keys tilt and roll it, and E and Q close and open the gripper. Tab switches
  to turning joints one by one. The first key takes over from the policy until `R`.
- `examples/arm.py` has `play`, `watch` and `eval`, which also takes `--policy FILE`. Its window shows what the camera sees, brighter
  where higher, and where it last saw the whole thing.
- Not modelled: errors in where the camera is mounted, depth errors that neighbouring pixels share, 0.5 to 0.9° of play in the gears, the servos' own protection against overload, and time on their bus.

### An arm that drives
`LEKIWI` is [LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi): the arm above on a base with three omni wheels, which drives in any
direction and turns at the same time. `robots/lekiwi.ron` lists its parts, and `robots/lekiwi/body.ron` its base (Apache-2.0, see its
first lines).

- `WorldConfig(robot=LEKIWI, furnished=True, robot_radius_m=0.3)` puts it in a furnished room. It also drives in an arena. `course`,
  `fallen` and `stairs_m` don't go with it.
- An action has nine numbers: speed ahead, to the right, and turning to the right, where 1 is 0.2 m/s or 1.05 rad/s, then the six of the
  arm. All of them from -1 to 1. Where the wheels would have to turn faster than their servos can, it drives slower in the same direction.
  `SimConfig.rest_action` stands still with the arm as it starts. `arm_action`, `arm_angles`, `arm_hand` and `reach` are about the
  arm's six joints alone, and `arm_base_m` is where the arm's base is on the robot.
- It has no IMU: `odometry` comes from its three wheels alone. `images` is what the camera on its front sees, `wrist_images` the one at its
  hand.
- `thing="block"` puts a 4 cm wooden block on the floor of the room, 0.8 to 3 m from the start, with a straight way to it that is free.
  Instead of the block it can be a real object, such as `"baseball"` or `"apple"`, which is then the only one of its class in the room.
  `SimConfig.true_thing_size_m` is its size, for judging only. `goal` is then the start. `true_thing_m` is in the frame of the arm's base, as on a table, so it changes while the robot drives.
- `FetchTask`: bring the thing within 10 cm of the start and let go. Ends with `success`, `tipped`, `power_lost` or `timeout`.
- `FetchRule(config)`: a scripted rule that does it. It knows from `true_*` signals where the thing and the robot are: a test of driving and
  grasping, not a controller for a real robot.
- `FetchSeenRule(config, name)`: does it for one robot with what it measures itself. It looks around, explores, drives around what is
  in the way, looks at the thing from close by, grabs it, notices from the gripper's angle and current whether it holds it, brings it
  back by odometry and tries again if it lost it. Call it with the signals and, whenever there is news, a `View` of what a vision program saw: `things` on the floor (each with
  `name`, `score`, `at`, `wide_m`, `high_m` and `error_m`), and how far the floor is free (`floor_m`, `blocked`), all in the frame of the robot: x
  to the right, z back. `step` says what it is doing, `target` where it believes the thing is, `watching` whether its arm is up to look, and
  `cameras(time_s)` where its cameras were then. `reset()` it when an episode starts. `FloorWatcher` in
  [perception](https://github.com/timroboticus/perception) makes such views, and has the example and its results.
- `lekiwi_cameras(config, angles_rad)`: places of the front and the wrist camera above the floor, and the matrices from their frames to
  the robot's.
- In the window, W/S drive, A/D turn and Q/E go sideways. After Tab the keys move the arm, as above but without its second mode, and the
  robot stands. Tab again drives on, and the arm stays as it is.
- `examples/lekiwi.py` has `play`, `watch` and `eval`.
- Not modelled: friction in the rollers' bearings, and what the arm's section says.

### Tasks in words, and an operator who gives them
For cleaning a room: a person (scripted, or you at the keyboard) says what to do, and the robot understands
it. No language model: a vocabulary, a small grammar and keyword rules, so the same words always mean the same.

- `robots_gym.tasks.Task(kind, target, destination, area)`. `Kind` is `pick_up`, `put_away` (to where it belongs),
  `put` (to `destination`), `tidy` (everything out of place in `area`, or the room), `wipe`, `vacuum` (in `area`, or
  the whole floor), `open`, `close`, `stop` or `come_here`. A `Target` is a `noun` (a class such as `"cup"`, a group
  such as `"toys"`, or a kind of furniture such as `"table"`) with `colour`, `where` (a `Relation`), `nearest`, `other`
  (not the one meant before) and `every`; `ids` is what it was resolved to. A `Relation(prep, place)` is `on`, `in`,
  `by` or `under` a class of furniture, an area such as `"kitchen"`, or `"floor"`. `task.words()` says it in English.
- A task names classes and places, never objects of one room. What the robot knows of a room is any `RoomView`:
  `items()` (`Item(id, cls, at, colour, on, belongs, area, open)`: `at` is x and z on the floor, `on` the id of the
  piece it is on or in, `belongs` the class of furniture where it belongs, `open` None if it can't be opened),
  `dirt()` (`Dirt(id, at, radius_m, amount, on, area)`) and `robot_at()`. A room generator gives the truth, perception
  what it has seen. `Room.of(items, dirt)` is one from lists.
  `candidates(target, room, kind)` is what a target may mean, those that the task would change first (things out of
  place, closed doors to open, dirty tables to wipe); `describe(item, room, kind)` the plainest target that means it
  alone.
- `robots_gym.vocabulary.Vocabulary`: the classes of things and furniture, groups, areas and colours, with the words
  for each (`"mug"` for `cup`, `"sofa"` and `"settee"` for `couch`, `"telly"` for `tv`), and whether things go in or on
  a piece. `WORDS` is the default; pass your own where the room generator has other classes.
- `robots_gym.language.Dialogue(room=None).hear(sentence)` returns `Heard(tasks, drop, drop_all, question,
  understood)`. It understands several tasks in a sentence ("pick up the cup and put it in the sink, then vacuum by the
  door"), plurals and groups ("all the toys"), synonyms, "it", "them", "that one" and "the other one" from what was
  said before, corrections ("no, the other cup", "sorry, I meant the shelf": the new tasks replace those in `drop`),
  "never mind", "don't vacuum", "stop", politeness and filler. With a `room` it resolves targets and asks when it
  can't tell which is meant ("Which cup: the red one or the one on the floor?"), and understands the answer. What it
  doesn't know makes it ask, with `understood` false.
- `Reply(kind, tasks, what, question)` is what the robot says back, `reply.words` in English. `Said` is `on_it`,
  `done`, `cant_find`, `cant_reach`, `too_heavy`, `need_help`, `question` or `ok`.
- `robots_gym.operator.ScriptedOperator(room, seed)`: a person standing in the room. It decides which doors and
  windows it wants open, asks for the biggest visible mess first (things on the floor, then on furniture), then
  doors and drawers, wiping and last vacuuming, and words it in many ways: casual and polite, several tasks at once,
  sometimes too vague so that the robot has to ask (`vague`), sometimes with a correction or a change of mind
  (`changes`). It answers the robot's questions, waits for its reports, and gives up on what the robot can't do.
  `score()` is a `Score(tidy, dirt, doors)`: the share of things where they belong, of the dirt removed, and of
  doors, windows and drawers as it wants them. The same seed gives the same exam. `misunderstood` lists what it
  said that the robot did differently, and `unexpected` questions it didn't provoke.
- `StubRobot(room)` does every task at once in a `Room` and reports, until the robot has skills; `random_room(seed)`
  makes such a room. `converse(operator, robot)` lets them talk to the end, `Conversation` one `step()` at a time,
  with a `caption()` for the window. `exam(seed)` is all of it for one room. Your robot needs `hear(sentence) ->
  Reply` (at once) and `work() -> Reply | None` (a report, or None when it has nothing to do); an operator
  `respond(reply) -> str | None`.
- `robots_gym.tasks.TaskSampler(room, capabilities, difficulty)` draws tasks for any `RoomView`:
  `sample(rng)` (a `random.Random`) returns a chain of 1 to 3 tasks, longer with `difficulty` (0 to 1), of every
  `Kind` that the robot can do. Each means one thing of the room alone, or all of a class ("all the cups"), and has
  its `ids` resolved; `Dialogue(room)` hears `task.words()` as that very task, one sentence after another. Difficulty
  opens ways of naming things in this order: the noun, its colour, where it is, the nearest, "the other one" (after a
  task about one of its class) and "all the". Tasks of a chain are about different classes, and `tidy`, `come_here`
  and `stop` only end one, so that doing a task doesn't change what the next means.
  `capabilities_from(roles, wheels=False)` takes the roles of `SimConfig.practice()`: `HAND` if an arm has a hand,
  `MOVE` with legs or wheels. Without a hand it asks for nothing but `stop` and `come_here`; without moving, for no
  `tidy`, `vacuum` or `come_here` and nothing on or to the floor (`NEEDS` has what each kind needs).
  `ScriptedOperator(room, seed, sampler=...)` says such a chain one task at a time instead of its own script, and
  `done` says for each whether it was done when the robot fell quiet; `exam(seed, difficulty=0.5,
  capabilities=...)` does that in a `random_room`, with `chain` and `chain_done` in the `Exam`. `achieved(task,
  room)` is whether a room is as a resolved task wants it.
- `robots_gym.chat.Typed()` is an operator who types, on a thread so that a window keeps running;
  `python -m robots_gym.chat` talks to the stub robot in the terminal.
- `examples/clean.py --operator script|human` runs either with the stub robot, in the terminal or with `--view` beside the viewer, which
  shows what was said, the task and the robot's last reply.
- In 3000 exams the stub robot understood every sentence of the script, and a list of sentences that it never says is
  in `tests/test_language.py`. Not understood yet: "the second drawer", "the big one", times ("in five minutes") and
  anything without a verb that isn't an answer, a correction or "mugs in the sink".

### Cleaning on spoken tasks
The humanoid with hands cleans a room as an operator asks, with a rule and no training (ADR 0032 in the root
repository). It is a first version: most tasks end in a report of what it can't do.

- `WorldConfig(clean=True)` (with `HUMANOID`, `hands=True`, `furnished=True`) is a room to clean. With `room_type`
  it is a room from a recipe; without, a simple one with tables, a shelf, a toy box, a bin, a cupboard with a door,
  a chest of drawers and `dirt_specks` specks of dirt (100 000). Either has a bench by a wall with a cordless stick
  vacuum (1.5 kg, 50 air watts, 20 minutes, a 0.6 m wand with the engine's `Nozzle`) and a microfibre cloth (the
  engine's `Wiper`). The humanoid doesn't climb there, so that the edges of furniture don't look like steps to it,
  and while the operator holds its arms (action number 8 above 0) its joints may give their peak torque.
- `WorldConfig(clean=True, rig=...)` (without `room_type`) bolts the humanoid's trunk where it would stand, to try
  its hands without its walk: `rig="mug_ace"` (any object's id) puts that thing on a table 0.55 m wide and 0.4 to
  0.78 m high, 10 to 20 cm in from the edge, which is 0.31 m ahead of the robot's middle; `"cloth"` and `"vacuum"`
  put the bench with the tools before it (with crumbs on the bench); `"door"` a cupboard with its door open 0.55 m ahead and
  `"drawer"` a dresser 0.42 m ahead with a drawer out.
- `signals["true_room"]` (only with `clean`) has one dict per simulation with the truth: `robot_at`, `robot_turn`,
  `touches`, `fixtures`, `free` (the floor clear of furniture, 5 cm cells), `things` (with their `home`), `moving`
  (doors and drawers with `handle`, `state`, `open` and `force_n`), `vacuum`, `cloth`, `dirt`, and `view`, what
  `GeneratedRoom.read` takes, in a room from a recipe.
- `robots_gym.clean.CleanRule(config)` is a `Robot` for `Conversation`: `bind(room)`, then `hear` and `work` when
  `ready`, and call it with the signals for the action of the first simulation. It picks things up to 0.9 kg from
  0.12 to 0.90 m high by their shape (`robots_gym.grasp`: plates under the lip, bowls by the rim, cups by the body
  away from the handle, the rest across their narrowest side, 1 to 9.3 cm), or else standing still with the hand
  pointing down onto it (mode 5, only with `from_above = True`); off the floor it kneels (`kneel.bin`). With
  `stepping = True` it steps in to furniture with `step.bin` instead of its walk. It puts them where they belong or where it
  is told, and opens and closes doors and drawers by the handle, pushing them shut with its closed hand. Each skill
  checks the grip with `hand_width_m` and `hand_load_nm` and tries again or reports. It answers `need_help` for
  clothes, wiping and vacuuming, `too_heavy` and `cant_find`. `records` has each task, how it ended and how long it took.
- The humanoid's hands: `SimConfig.hand_grip(angles)`, `hand_limits_rad`, and `reach(..., side=)` for its arms'
  kinematics. `robots_gym.reach`: `Floor(true_room["free"])` with
  `path(start, goal, radius)`, and `wrap(angle)`, an angle in radians brought to -π to π (floats or arrays).
- Known issue: the cleaning rule's reach is alpha. In 200 rooms it falls while reaching as often as before the one
  solver (ADR 0051), but such a fall breaks a part in 10 rooms against 3 (5.0 % [2.8, 9.0] against 1.5 % [0.5, 4.3]).
- `Cleaning(operator=None, seed=0)` is a task and policy at once for `view`: the operator (scripted by default)
  talks whenever the robot is free, and the caption shows it. `clean_room(world, seed)` does the same without a
  window and returns an `Outcome` with the score, records, whether it fell and what it was doing then
  (`fell_doing`), damage and time.
- `examples/clean_room.py [type] [seed] [--operator human|script]` shows it; `--exam 20` cleans 20 rooms and tells the
  processor time per simulated second.

### Signals
Arrays of shape (N, width). `gyro_rad_s`, `accel_mps2`, `odometry` and `true_position` are 3 wide,
`wheel_counts` (left, right) and `goal` (x, z) 2, or 3 (left, back, right) with omni wheels, and `ranges_m` has one column per range sensor, in the
order of the robot file. `joint_angles_rad` and `joint_speeds_rad_s` have one per driven joint, also in that
order (NaN while its drive is off), like `joint_currents_a`, what their motors draw. `joint_temperatures_c` has one for every servo that tells it, so none for
`HUMANOID` without hands. `true_temperatures_c` (motors at their winding), `true_damage`, `true_harm` and `true_load` have one column per name in
`SimConfig.health_names`: the parts, then the links as `link:NAME`. `depth_m` has 32 × 18 distances along
the depth camera's axis, row by row from the top left (NaN: nothing in range), and 160 × 90 for an arm. Without joints, wheels or depth, their
signals are 0 wide, and so are `tag` without a course (NaN: not seen yet), `true_wind_mps` (x, z) without wind and the signals of a lane without `ninja`. `mode` is
there only for `HUMANOID`, and `foot_switches` (left, right) only on a robot that has them. The wheels of `LEKIWI` are not among its joints. Signals of an arm are 0 wide on other robots, and `goal_m`
exists only on a table. Positions are in the frame of its base: x to the right, y
up from the table, z back. `hand_m`, `hand_points`, `goal_m` and `true_thing_m` are 3 wide, `true_thing_turn` 4 (a
quaternion: x, y, z, w) and `true_held` 1; `thing_seen_m` is 4 wide (place, and seconds since it was seen) and `thing_seen_box` 5
(x and z of the direction across the thing's narrower side, the lengths of that side and of the other one, and its height, m), both only on a
table. Those about the thing need a `thing`. `images` is N × height × width × 3
(uint8), and so is `wrist_images`, which only robots with a second camera have. The others are 1 wide.

| Robot can measure | Onboard computer | Truth, only for rewards and evaluation |
| --- | --- | --- |
| `ranges_m` (NaN: nothing in range) | `computer_c` | `true_position`, `true_heading`, `true_up`, `true_view` (where a humanoid's camera looks, a unit vector, 3 wide), `true_hands_m` (between the pads of each gripper of a humanoid with hands, left then right, 6 wide), `true_feet_m` (the middle of each sole of the humanoid, left then right, 6 wide) |
| `gyro_rad_s`, `accel_mps2` | `computer_utilisation` | `goal` (in the frame odometry starts in) |
| `wheel_counts`, `joint_angles_rad`, `joint_speeds_rad_s`, `foot_switches` | `computer_latency_s` | `collided`, `powered` |
| `odometry` (x, z, heading) | `computer_speed` (0 when off) | `battery_soc` (0 without a battery), `time_s`, `true_wind_mps` (with gusts) |
| `depth_m`, `tag` (where the robot believes the post of a course is: rad to the right, m, and seconds since it saw it) | `mode` (what its program does) | `true_way_m` (shortest way to the post of a course, from the start), `touching_s` (time touching anything but the floor), `true_airborne_s` (of a robot on legs: for how long nothing of it has touched anything, counted in every update of the physics; 0 while something touches), `true_ground_m` (height of the floor, terrain, step or box of a `ninja` lane below the robot), on a `ninja` lane `true_station` (the station at hand, an index into `NINJA_STATIONS`; each also has half of the flat floor before and after it), `true_station_m` (where that one begins and ends along the lane, from the robot's start, 2 wide), `true_along_m` and `true_aside_m` (how far the robot is along the lane, and to the right of its middle), `true_lane_m` (from the start to the goal) and `true_lane_heading` (the `true_heading` of a robot that faces along the lane), `true_explored` (share of a furnished room's reachable floor it has been to) |
| `joint_currents_a`, `hand_m` (between the fingers) and `hand_points`, worked out from the joints' angles, `hand_width_m` and `hand_load_nm` (of a humanoid's grippers), `goal_m` (told to it), `thing_seen_m` and `thing_seen_box` (by its camera) | | `true_thing_m`, `true_thing_turn` (how it is turned), `true_held` (both fingers touch it, and nothing else does) |
| `joint_temperatures_c` | | `true_temperatures_c`, `true_damage` (0 to 1), `true_harm` (damage since the last action), `true_load` (highest since the last action, as a share of what breaks or burns it), `true_broken` (something is that the robot can't do without) |
| `images`, `wrist_images`, `picture`, `picture_s` (only with a camera) | `looking_at`, `seen` (only with `vision_s`) | `true_distance_m` (to the target of a furnished room), `lighting` (index into `LIGHTING`, or −1) |

## The humanoid from Rust

Without its default feature `python`, the crate is a plain Rust library. The key names it, because the library itself
is called `_sim`:

```toml
robots_gym = { package = "robots-gym", git = "https://github.com/timroboticus/robots-gym", tag = "v0.16.0", default-features = false }
```

- `Legged::load(&robots().join("humanoid.ron"), bodies)` reads a robot on two legs with its networks; `bodies` is the
  folder with its body, which `python -m robots_gym.get humanoid` makes. `spawn(&mut commands, at)` puts it into any
  world of `engine`, with a `Brain`.
- `Brain::choose(&Legs)` switches the network that moves the legs, also while it walks: `Own` (it walks, and climbs
  where it sees steps), `Walk`, `Stairs`, `Agility` or `File(path)`, a student's `policy.bin` from the training module,
  which is read when it is first chosen and again when it is chosen after it has changed.
  Fallen, it gets up with its own network and then goes on with the chosen one. The time that its computer needs is
  always that of the built-in networks.
- `Legs::Whole(path)` is a whole-body network (`whole` under `SimConfig.observation_row` above), for a robot with
  hands: it alone moves every joint, the head's and the jaws' too, at peak torque; a file of another size is refused
  with the sizes it needs. It is told
  `Orders { goal: Some(Goal { thing_m, place_m }), .. }`: where a thing is and where it should end, ahead, left and
  up from the trunk's origin, level, as the robot stands then (`Goal::from_trunk(&trunk, place)` makes that from the
  simulator's truth); nothing else in `Orders` counts. Told once, the robot reckons both from then on: it turns as
  its gyroscope says, and moves over the lower of its feet, whose place it knows from its joints. Told other
  numbers, it takes those. After a walk of 4 m with turns that reckoning was 8 to 23 cm off (`it_reckons_where_it_is`
  in `rust/src/legged.rs` prints it), so tell it again near the thing. `brain.goal()` is what it believes now, as its
  network sees it, and `brain.reckoned()` where it believes its trunk is. Its camera has to take the finer picture:
  `circuit.set_depth_format(legs.depth_format())` when you choose it. Until the first such picture has come it holds
  its joints where they are. A network that answers nothing holds them there, and the robot topples backwards
  after about a second: standing needs a network that balances. It has fallen when its trunk's up is below 0.3, not 0.6: it may bow to the floor.
  `brain.keep_ticks(true)` keeps every decision for `brain.ticks()`: `Tick { time_s, inputs, actions, targets }`,
  the targets being what each joint is told after it.
  `brain.whole_size()` is its numbers in and out.
- `legged.networks()`, or `brain.networks()` on a robot, is a `Networks`: every network that the robot read from a
  file, and every file chosen since with `Legs::File` or `Legs::Whole`. They can be replaced while the robots run,
  without spawning anything again:
  - `reload()` reads every file again now, `poll()` only those that have changed and were then left alone for
    `SETTLED` (half a second); both return a `Reload { file, result }` for each, which prints as a line.
  - `watch(every)` calls `poll()` on a thread of its own until what it returns is dropped; `watch.reloads()` is
    what it read or refused since you last asked. It is not on by itself: a run with a seed must not depend on what
    is on the disk. Looking costs one `stat` per file, so once a second is nothing.
  - `replace(Path::new("legs.bin"), &bytes)` takes the network from memory: the file's path or the end of it.
  - `files()` lists them.

  A file that is cut off, has other numbers in or out than its place needs, has bytes left over or numbers that are
  not finite is refused with the reason, and the robots go on with the network that they had. A decision uses one
  network from start to end; the next one uses the new. What the robot remembers (the last frames, its last action,
  where it told its joints) stays: the new network has the same inputs, and forgetting would jolt it mid-stride.
  `Brain::choose` still starts a network afresh. A network of another depth or width is taken, but the time that
  the robot's computer needs stays that of the one it was spawned with. Write a file beside its place and move it
  over (`rename`), as the training module does; a file written in place is read once it has been quiet for
  `SETTLED`, which a writer that pauses for longer in the middle of a file of the same length would get past.
  The same works for the duck from Python (`reload_networks` above); files that were not there when the robot was
  loaded are not found later.
- `Circuit::send_command(Brain::command(&legs, [ahead m/s, turning right rad/s, to the right m/s]))` drives it.
  `Brain::mode()` is what it is doing.
- `Legged::with_hands(file, bodies)` is the same robot with what its design's `hands` adds, as `hands=True` does in
  Python: grippers and knee pads. Its arms may give their peak torque while it is told their angles.
- `brain.orders(&legs, &Orders { .. })` is a command for all of it at once: `speeds` as above, `head` (to the right and
  up, each -1 to 1), `grippers_m` (between the pads of each, left first; below 0 presses), `arms_rad` (an angle for
  each joint of the arms, left arm first; `None` leaves them to the network that walks), `look_m` (a place that the
  camera stays on) and `pose`: `Pose::Walk`, `Still` (`Mode::Standing`: on its feet, balanced, once it is upright and
  calm; out of a walk at speed it may fall, so stop first), `Reach(place)` (still, with the hand of that side at a place), `Lean(place)` (the same, leaning and bending
  the knees to get further), `Step([ahead, left, turned left])` and `Kneel(place)`. Places are ahead, left and up from
  the trunk's origin in metres. Without hands, only `speeds` and `head` count.
- `brain.hands()` is `Some(&Hands)` for a robot with hands: `arm_joints(&circuit)` and `gripper_joints(&circuit)`
  (each joint's angle, speed and temperature, left first; `arm_drives` and `gripper_drives()` are their names),
  `arm_start_rad`, `arm_ends_rad`, `widths_m(side)` (the least and most a gripper can be told), `width_m(side, angle)`
  (between the pads at a jaw's angle), `places(world, robot)`: where each gripper is in the world, and
  `touching(world, robot, thing)`: whether the links of its fixed and of its moving pad touch a thing; both are the
  simulator's truth.
- What is hot or broken, the engine tells: `Circuit::health` has every part and link with its temperature and damage;
  see its README.
- `Ninja::course(seed, level, stations)` gives a course and the side of an arena that holds it; `spawn`, `start_pose`,
  `along_aside`, `length_m`, and `LANE_M`, its width. A seed gives other courses than `WorldConfig.ninja` does.

[`examples/humanoid`](https://github.com/timroboticus/robots/tree/main/examples/humanoid) is a whole program.

## Bring your own robot

The design needs `drive_pins`, encoders on both wheel motors, a computer (such as `raspberry-pi-5`)
wired to the microcontroller, and ideally an IMU for heading. Its firmware is framework's
`PolicyDrive`.

```python
env = RobotVectorEnv(64, WorldConfig(robot="my_robot.ron", parts_dirs=("my-parts",)))
```

## Usage

On Linux x86_64, install the wheel (built on Ubuntu 24.04, so it needs glibc 2.39 or newer, and
`libwayland-client`):

```sh
uv add https://github.com/timroboticus/robots-gym/releases/download/v0.16.0/robots_gym-0.16.0-cp312-abi3-manylinux_2_35_x86_64.whl
```

Elsewhere, install from source. That compiles the Rust extension, which needs a Rust toolchain and
[Bevy's Linux packages](https://github.com/bevyengine/bevy/blob/main/docs/linux_dependencies.md):

```sh
uv add "robots-gym @ git+https://github.com/timroboticus/robots-gym@v0.16.0"
```

## Development

```sh
go-task sync    # install dependencies and build the extension
go-task check   # Rust and Python: format, lint, types, tests
```

`SO101`, `LEKIWI` and `OPEN_DUCK_MINI` come from framework (`framework::robots`): building the extension writes
them into `src/robots_gym/robots/`, with a `.gitignore` that names them, so they are never committed here.

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
