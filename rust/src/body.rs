//! Reading the bodies of robots with joints, for every kind.

use std::collections::BTreeMap;
use std::path::Path;

use engine::bevy::math::Vec3;
use framework::check::read_meshes;
use framework::prelude::*;

/// The text `given`, or else the body in `folder`.
pub fn own_body(folder: &Path, given: Option<&str>) -> Result<Link, String> {
    match given {
        Some(text) => Link::from_ron(text).map_err(|e| format!("the body: {e}")),
        None => read_body(folder),
    }
}

pub fn read_body(folder: &Path) -> Result<Link, String> {
    let file = folder.join("body.ron");
    let wrong = |e: String| format!("{}: {e}", file.display());
    let body = std::fs::read_to_string(&file).map_err(|e| wrong(e.to_string()))?;
    Link::from_ron(&body).map_err(wrong)
}

/// Without its looks, if they aren't all there.
pub fn with_meshes(body: Link, folder: &Path) -> (Link, Meshes) {
    let mut meshes = Meshes::new();
    if read_meshes(&body, folder, &mut meshes).is_err() {
        return (body.without_looks(), meshes);
    }
    (body, meshes)
}

pub fn joint_limits(link: &Link, limits: &mut BTreeMap<String, (f32, f32)>) {
    if let Some(joint) = &link.joint {
        limits.extend(joint.limits_rad.map(|ends| (joint.name.clone(), ends)));
    }
    for child in &link.children {
        joint_limits(child, limits);
    }
}

/// From x right, y up, z back to the policy's x ahead, y left, z up.
pub fn ahead_left_up(v: Vec3) -> [f32; 3] {
    [-v.z, -v.x, v.y]
}
