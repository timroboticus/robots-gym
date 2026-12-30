//! Robots in generated worlds. For Rust: [`Legged`] and [`Ninja`]. For Python, with the feature `python`: many
//! headless simulations stepped in parallel, and a viewer for one.

// Without Python nothing reads the signals, nor most of what a world can be.
#![cfg_attr(not(feature = "python"), allow(dead_code, unused_imports))]

mod arm;
#[cfg(feature = "python")]
mod bindings;
mod body;
mod clean;
mod config;
mod contract;
mod course;
mod duck;
mod episode;
mod explored;
mod kiwi;
mod kneel;
mod legged;
mod look;
mod machine;
mod network;
mod ninja;
mod places;
#[cfg(feature = "python")]
mod room_view;
mod signals;
mod skeleton;
mod stance;
mod table;
mod variety;
#[cfg(feature = "python")]
mod viewer;
mod walker;
mod wheeled;

pub use legged::{Brain, Goal, Hands, Legged, Legs, Orders, Pose, robots};
pub use network::{Network, Networks, Reload, SETTLED, VERSION as NETWORK_VERSION, Watch};
pub use ninja::{LANE_M, Ninja, STATIONS as NINJA_STATIONS};
pub use walker::{Mode, Tick};
