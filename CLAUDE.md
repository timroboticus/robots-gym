# robots-gym (Python + Rust module)

Gymnasium environments over the simulator: between `framework` and `training` in the root
`docs/architecture.md`.

This module follows the root `CLAUDE.md` (outside-in rule, conventions). Rules here add to it.

## Commands

- `go-task sync`: install dependencies and build the extension (maturin, release build).
- `go-task check`: must pass before every commit (cargo fmt, clippy, ruff, pyright, pytest).
- `go-task fmt`: format and autofix.
- Run anything with `uv run ...`; it rebuilds the extension when `rust/` changed.

## Rules

- The public API is what `README.md` documents. Update it in the same change as the code.
- `rust/` steps simulations and returns signals; `src/robots_gym/` holds tasks and the Gymnasium
  API. No per-entity simulation logic in Python, no rewards in Rust.
- Observations may only use what the robot can measure. `true_*`, `collided` and similar signals
  are for rewards and evaluation.
- Same seed, same rollout, for any number of threads.
- A new signal = an entry of `SIGNALS` in `rust/src/signals.rs` + the README table.
- A new setting = a field of `WorldConfig` + one of the same name in `Settings` in
  `rust/src/config.rs` + the README.
- Keep the `engine`, `framework`, `objects` and `parts` tags in `rust/Cargo.toml` matching each other.
- A kind of robot implements the `Machine` trait (`rust/src/machine.rs`, ADR 0050) in its own file: `wheeled.rs`,
  `walker.rs` (the humanoid, with its parts in `walker/`), `duck.rs` (a small robot on legs), `arm.rs` (with `table.rs`
  and, for its camera, `look.rs`), `kiwi.rs` (an arm on wheels). A new kind adds a file and an entry in
  `machine::JOINTED`. Elsewhere, ask what a robot can do (`gets_up()`, `arm()`, `hands()`), never which kind it is.
