//! A family of designs of the robot (framework's `variants`): each one built and checked, the failing ones
//! dropped with the reason, and one drawn for every episode.

use std::path::{Path, PathBuf};

use framework::check::{RobotFile, check};
use framework::variants::Variants;

use crate::config::Settings;
use crate::episode::EpisodeConfig;
use crate::machine::{Kind, OwnBody};
use crate::signals;

/// Of the variant that an episode gets.
const VARIANT_SALT: u64 = 0x5641_5249_414e_5453;

pub struct Variety {
    /// Each with its label.
    pub kept: Vec<(String, EpisodeConfig)>,
    /// Label and reason.
    pub dropped: Vec<(String, String)>,
}

impl Variety {
    /// Draws the variants of a file for the robot `design` (the text of `world.robot`), and builds each with
    /// `make(design, body)`. `original` is the robot itself, whose signals every variant has to share.
    pub fn new(
        file: &Path,
        design: &str,
        world: &Settings,
        bodies: &Path,
        original: &EpisodeConfig,
        make: impl Fn(&str, Option<&str>) -> Result<EpisodeConfig, String>,
    ) -> Result<Self, String> {
        let variants = Variants::read(file)?;
        let own = Own::find(&world.robot, design, bodies)?;
        let body = own.body_text()?;
        let mut catalog = parts::catalog();
        for dir in &world.parts_dirs {
            catalog
                .load_dir(dir.as_ref())
                .map_err(|e| format!("{dir}: {e}"))?;
        }
        let columns = signals::columns(original);
        let (mut kept, mut dropped) = (Vec::new(), Vec::new());
        for variant in variants.draw() {
            let label = variant.label.clone();
            let outcome = variant
                .apply(design, body.as_deref())
                .and_then(|(text, body)| {
                    let robot = own.robot_file(&text, body.as_deref())?;
                    let report = check(&robot, &catalog);
                    if let Some(reason) = report.reason() {
                        return Err(reason);
                    }
                    let config = make(&text, body.as_deref())?;
                    if signals::columns(&config) != columns {
                        return Err("its signals differ from the robot's".into());
                    }
                    Ok(config)
                });
            match outcome {
                Ok(config) => kept.push((label, config)),
                Err(reason) => dropped.push((label, reason)),
            }
        }
        if kept.is_empty() {
            let reasons: Vec<String> = dropped.iter().map(|(l, r)| format!("{l}: {r}")).collect();
            return Err(format!(
                "{}: no variant can be built:\n{}",
                file.display(),
                reasons.join("\n")
            ));
        }
        Ok(Self { kept, dropped })
    }

    /// The variant of an episode.
    pub fn pick(&self, seed: u64) -> usize {
        let mut z = seed ^ VARIANT_SALT;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % self.kept.len() as u64) as usize
    }
}

impl EpisodeConfig {
    /// That of variant `index`, or this one without variants.
    pub fn variant(&self, index: usize) -> &EpisodeConfig {
        match &self.variety {
            Some(variety) => &variety.kept[index].1,
            None => self,
        }
    }

    /// The variant for an episode with this seed: always 0 without variants.
    pub fn pick(&self, seed: u64) -> usize {
        self.variety.as_ref().map_or(0, |v| v.pick(seed))
    }
}

/// Where the robot's own body is, as its kind finds it.
enum Own {
    Wheeled,
    Jointed(OwnBody),
}

impl Own {
    fn find(file: &Path, design: &str, bodies: &Path) -> Result<Self, String> {
        let kind = Kind::of(design)?;
        let (Some(jointed), Some(name)) = (kind.jointed(), &kind.body) else {
            return Ok(Self::Wheeled);
        };
        let extras = file.with_extension("");
        Ok(Self::Jointed((jointed.own_body)(
            &kind, name, &extras, bodies,
        )))
    }

    fn body_text(&self) -> Result<Option<String>, String> {
        match self {
            Self::Wheeled => Ok(None),
            Self::Jointed(OwnBody { body, .. }) => std::fs::read_to_string(body)
                .map(Some)
                .map_err(|e| format!("{}: {e}", body.display())),
        }
    }

    fn robot_file(&self, design: &str, body: Option<&str>) -> Result<RobotFile, String> {
        let Self::Jointed(OwnBody { looks, carried, .. }) = self else {
            let design = framework::prelude::RobotDesign::from_ron(design)?;
            return Ok(RobotFile::Wheeled(design));
        };
        let mut extra = Vec::new();
        if let Some((folder, at_m)) = carried {
            let read = std::fs::read_to_string(folder.join("body.ron"));
            let text = read.map_err(|e| format!("{}: {e}", folder.display()))?;
            let mut link = framework::prelude::Link::from_ron(&text)?;
            let name = folder.file_name().unwrap_or_default().to_string_lossy();
            link.name = format!("{name}_base");
            link.position_m = *at_m;
            extra.push((link, looks.clone()));
        }
        RobotFile::jointed(design, body.unwrap_or_default(), looks, extra)
    }
}

#[cfg(feature = "python")]
/// Choices of a file of variants, each with the names of its options, the original first.
#[pyo3::pyfunction]
pub fn design_choices(variants: PathBuf) -> pyo3::PyResult<Vec<(String, Vec<String>)>> {
    let variants = Variants::read(&variants).map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(variants.options())
}

#[cfg(feature = "python")]
/// The robot file and its body (or `None`) with one option of each choice of a file of variants, 0 for the
/// original.
#[pyo3::pyfunction]
pub fn design_variant(
    variants: PathBuf,
    robot: PathBuf,
    picks: Vec<usize>,
    bodies: PathBuf,
) -> pyo3::PyResult<(String, Option<String>)> {
    let made = || {
        let variant = Variants::read(&variants)?.pick(&picks)?;
        let design =
            std::fs::read_to_string(&robot).map_err(|e| format!("{}: {e}", robot.display()))?;
        let body = Own::find(&robot, &design, &bodies)?.body_text()?;
        variant.apply(&design, body.as_deref())
    };
    made().map_err(pyo3::exceptions::PyValueError::new_err)
}
