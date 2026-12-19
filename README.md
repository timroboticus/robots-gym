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
- `RobotVectorEnv(num_envs, world=WorldConfig(), task=GoalTask(), threads=0)`: a Gymnasium
  `VectorEnv`. `threads=0` uses every core; the result doesn't depend on it. Finished
  environments restart within the same step (`AutoresetMode.SAME_STEP`): `info["final_obs"]` has
  their last observation, `info["outcome"]` why they ended, `info["signals"]` all signals.
  `reset(options={"episode_seeds": [...]})` picks exact arenas.
- `RobotEnv(world, task)`: a single environment, registered as `robots/Goal-v0`.
- `view(policy, world, task, seeds)`: opens a window and runs one episode per seed.
  `policy(observations, is_first_step)` gets and returns a batch of one. Arrow keys or WASD take over
  while held, `H` lights the headlight, `N` goes to the next episode and `V` hides the pictures.
  A policy with a method `panels()` can show its own: `None` for no change, or a list of (title,
  height × width × 3 picture, marks), with marks of (left, top, right, bottom, label, wanted) as
  shares of the picture.
- Actions are throttle and steer in [−1, 1] (positive steer turns right), and on a robot with a
  headlight a third one that switches it on above 0. Take their number from
  the action space, or from `action_size` in `Task.bind`, since it depends on the robot.

### `WorldConfig`
The robot (a framework design file, default `ROVER_PI`), `parts_dirs` with your own parts,
`control_hz`, arena and goal settings, ambient temperature and battery charge ranges, and `macs`:
the multiply-accumulates of one policy inference, which set the onboard computer's delay, power
draw and heat. For robots with a camera: `picture_px` (width, height), `lighting` (kinds of light to
draw from, out of `LIGHTING`; all of them by default), `floor` (`"vinyl-floor"` reflects lamps) and
`marker` (a red post at the goal).

`furnished=True` gives a room with real furniture and things, from the folder in `$ROBOTS_OBJECTS`
(see the [objects](https://github.com/timroboticus/objects) module), with `room_size_m`, `things` on
the floor, and a `target` that has to be there, such as `"chair"`. It is always indoors. `vision_s` is the time that a
vision model takes per picture on the onboard computer.

`build()` raises `ValueError` listing every wiring problem, and gives a Python
warning for what works but is risky, such as a 6 V motor on an 8.4 V pack.

### Tasks
Subclass `Task` (`bind`, `reset`, `observe`, `step`) for your own; no Rust needed. Everything is
vectorised: arrays have one row per environment. `bind` gets the robot's `range_max_m`, `action_size`
and `wheel_counts_per_rad` (signed, so that forward is positive on both sides).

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

### Cameras
`ROVER_CAM` has a Raspberry Pi Camera Module 3 Wide and a headlight, and no range sensors. All
robots' pictures are computed together at the end of a step, on the graphics card. They show what
the camera saw a moment earlier, as on a real Pi, with blur, noise and exposure that takes time to
adapt; see engine's README for what is modelled. Pictures repeat exactly on the same graphics card
and driver, for any number of environments or threads, but may differ slightly on another. Robots
without a camera never use the graphics card.

### Signals
| Robot can measure | Onboard computer | Truth, only for rewards and evaluation |
| --- | --- | --- |
| `ranges_m` (NaN: nothing in range) | `computer_c` | `true_position`, `true_heading`, `true_up` |
| `gyro_rad_s`, `accel_mps2` | `computer_utilisation` | `goal` (in the frame odometry starts in) |
| `wheel_counts` | `computer_latency_s` | `collided`, `powered` |
| `odometry` (x, z, heading) | `computer_speed` (0 when off) | `battery_soc`, `time_s` |
| `images`, `picture`, `picture_s` (only with a camera) | `looking_at`, `seen` (only with `vision_s`) | `true_distance_m` (to the target of a furnished room), `lighting` (index into `LIGHTING`, or −1) |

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
uv add https://github.com/timroboticus/robots-gym/releases/download/v0.4.0/robots_gym-0.4.0-cp312-abi3-linux_x86_64.whl
```

Elsewhere, install from source. That compiles the Rust extension, which needs a Rust toolchain and
[Bevy's Linux packages](https://github.com/bevyengine/bevy/blob/main/docs/linux_dependencies.md):

```sh
uv add "robots-gym @ git+https://github.com/timroboticus/robots-gym@v0.4.0"
```

## Development

```sh
go-task sync    # install dependencies and build the extension
go-task check   # Rust and Python: format, lint, types, tests
```

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
