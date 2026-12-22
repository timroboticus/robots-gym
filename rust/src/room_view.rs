//! A room from a recipe as it is now, for `robots_gym.rooms.GeneratedRoom`.

use std::collections::HashMap;

use bevy::prelude::*;
use engine::prelude::{ClothShape, Dirt, Physics};
use objects::{Listed, Look, Motion, Objects};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::episode::Episode;

/// Dirt left in a patch, kg/m², that counts as fully dirty.
const DIRTY_KG_M2: f32 = 0.005;

/// Furniture, things and dirt where they are now, or `None` outside a room from a recipe.
pub fn room<'py>(
    py: Python<'py>,
    world: &World,
    objects: &Objects,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let episode = world.resource::<Episode>();
    let Some(layout) = &episode.room else {
        return Ok(None);
    };
    let Some(interior) = &layout.interior else {
        return Ok(None);
    };
    let objects = layout.objects(objects);
    let mut now: HashMap<String, (Entity, Vec3)> = HashMap::new();
    let listed = world.try_query::<(Entity, &Listed, &Transform, Option<&ClothShape>)>();
    if let Some(mut query) = listed {
        for (entity, listed, pose, cloth) in query.iter(world) {
            // Cloth has its points in the world and an identity pose.
            let at = cloth.map_or(pose.translation, |c| {
                let (low, _) = c.bounds();
                c.center_of_mass().with_y(low.y)
            });
            now.insert(listed.0.clone(), (entity, at));
        }
    }
    let physics = world.get_resource::<Physics>();
    let items = PyList::empty(py);
    for mut entry in layout.entries(objects) {
        if let Some(&(entity, at)) = now.get(&entry.id) {
            let moved = at.xz().distance(entry.at) > 0.03 || (at.y - entry.height_m).abs() > 0.03;
            if moved && !entry.id.starts_with('f') {
                entry.on = layout.support_at(at);
                if entry.on.is_none() && at.y > 0.08 {
                    entry.on = Some("robot".into());
                }
            }
            entry.at = at.xz();
            let index = entry.id[1..].parse::<usize>().ok();
            let built = index.and_then(|i| match &interior.furniture.get(i)?.look {
                Look::Built(b) if entry.id.starts_with('f') => Some(b),
                _ => None,
            });
            if let (Some(built), Some(physics)) = (built, physics) {
                let open = built.moving.iter().any(|m| {
                    let (by, wide) = match m.motion {
                        Motion::Hinge { .. } => (physics.hinge(entity, &m.name), 0.17f32),
                        Motion::Slide { .. } => (physics.slide(entity, &m.name), 0.05),
                    };
                    by.is_some_and(|(by, _)| by > wide.min(m.limits.1 / 2.0))
                });
                entry.open = Some(open);
            }
        }
        let item = PyDict::new(py);
        item.set_item("id", &entry.id)?;
        item.set_item("cls", &entry.class)?;
        item.set_item("at", (entry.at.x, entry.at.y))?;
        item.set_item("height_m", entry.height_m)?;
        item.set_item("on", entry.on)?;
        item.set_item("belongs", entry.belongs)?;
        item.set_item("mess", entry.mess)?;
        item.set_item("open", entry.open)?;
        items.append(item)?;
    }
    let specks = world.get_resource::<Dirt>().filter(|d| d.count() > 0);
    let dirt = PyList::empty(py);
    for patch in layout.dirt_patches() {
        let kg = match specks {
            Some(specks) => {
                let left = specks.count_in(patch.low, patch.high) as f32 / patch.specks as f32;
                patch.kg * left.min(1.0)
            }
            None => patch.kg,
        };
        let one = PyDict::new(py);
        one.set_item("id", &patch.id)?;
        one.set_item("name", &patch.name)?;
        one.set_item("at", (patch.at.x, patch.at.y))?;
        one.set_item("radius_m", patch.radius_m)?;
        one.set_item("kg", kg)?;
        let amount = (kg / patch.area_m2.max(0.01) / DIRTY_KG_M2).min(1.0);
        one.set_item("amount", amount)?;
        one.set_item("on", patch.on)?;
        dirt.append(one)?;
    }
    let robot = world
        .get::<Transform>(episode.robot)
        .map_or(Vec2::ZERO, |p| p.translation.xz());
    let view = PyDict::new(py);
    view.set_item("kind", &interior.kind)?;
    view.set_item("mess", interior.mess)?;
    view.set_item("items", items)?;
    view.set_item("dirt", dirt)?;
    view.set_item("robot_at", (robot.x, robot.y))?;
    view.set_item("specks", specks.map_or(0, Dirt::count))?;
    Ok(Some(view))
}
