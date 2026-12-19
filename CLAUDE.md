# robots-gym (Python + Rust module)

Gymnasium environments over the simulator: between `framework` and `training` in the root
`docs/architecture.md`.

This module follows the root `CLAUDE.md` (outside-in rule, conventions). Rules here add to it.

## Commands

- `task sync`: install dependencies and build the extension (maturin, release build).
- `task check`: must pass before every commit (cargo fmt, clippy, ruff, pyright, pytest).
- `task fmt`: format and autofix.
- Run anything with `uv run ...`; it rebuilds the extension when `rust/` changed.

## Rules

- The public API is what `README.md` documents. Update it in the same change as the code.
- `rust/` steps simulations and returns signals; `src/robots_gym/` holds tasks and the Gymnasium
  API. No per-entity simulation logic in Python, no rewards in Rust.
- Observations may only use what the robot can measure. `true_*`, `collided` and similar signals
  are for rewards and evaluation.
- Same seed, same rollout, for any number of threads.
- A new signal = a column in `rust/src/signals.rs` (`columns` and `write`) + the README table.
- Keep the `engine`, `framework`, `objects` and `parts` tags in `rust/Cargo.toml` matching each other.
