//! Python bindings: many headless simulations stepped in parallel, and a viewer for one.

mod episode;
mod signals;
mod viewer;
mod wheeled;

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use engine::camera::{Renderer, Shot, deliver, take_shots};
use engine::prelude::{ArenaConfig, LightingConfig, LightingKind, TIMESTEP_HZ};
use numpy::PyReadonlyArray2;
use numpy::ndarray::Array2;
use objects::{Objects, RoomConfig};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use episode::{EpisodeConfig, Furnished, HeadlessSim, RobotLayout, load_robot};
use wheeled::Wheeled;

/// Every world shares one copy of the objects, which take a second to load.
fn load_objects(folder: PathBuf) -> PyResult<Arc<Objects>> {
    static LOADED: Mutex<Option<(PathBuf, Arc<Objects>)>> = Mutex::new(None);
    let mut loaded = LOADED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((from, objects)) = &*loaded
        && *from == folder
    {
        return Ok(objects.clone());
    }
    let objects = Arc::new(Objects::load(&folder).map_err(PyValueError::new_err)?);
    *loaded = Some((folder, objects.clone()));
    Ok(objects)
}

/// Everything about a simulation except its seed.
#[pyclass(frozen, from_py_object)]
#[derive(Clone)]
struct SimConfig {
    inner: EpisodeConfig,
}

#[pymethods]
impl SimConfig {
    #[new]
    #[pyo3(signature = (robot_ron, parts_dirs, *, updates_per_action, macs, max_steer, arena_size_m,
        obstacles, obstacle_size_m, spawn_clearance_m, goal_distance_m, goal_clearance_m, ambient_c,
        battery_soc, floor, picture_px, lighting, marker, vision_s, objects, room_size_m, things, target))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        robot_ron: &str,
        parts_dirs: Vec<String>,
        updates_per_action: usize,
        macs: f64,
        max_steer: f32,
        arena_size_m: f32,
        obstacles: usize,
        obstacle_size_m: (f32, f32),
        spawn_clearance_m: f32,
        goal_distance_m: (f32, f32),
        goal_clearance_m: f32,
        ambient_c: (f32, f32),
        battery_soc: (f32, f32),
        floor: &str,
        picture_px: (u32, u32),
        lighting: Option<Vec<String>>,
        marker: bool,
        vision_s: Option<f32>,
        objects: Option<PathBuf>,
        room_size_m: (f32, f32),
        things: (usize, usize),
        target: Option<String>,
    ) -> PyResult<Self> {
        let build = load_robot(robot_ron, &parts_dirs).map_err(PyValueError::new_err)?;
        let catalog = parts::catalog();
        let wheeled = Wheeled::new(&build, max_steer).map_err(PyValueError::new_err)?;
        let layout = RobotLayout::new(&build).map_err(PyValueError::new_err)?;
        if layout.camera.is_some() && (picture_px.0 < 32 || picture_px.1 < 18) {
            return Err(PyValueError::new_err("pictures must be at least 32 x 18"));
        }
        let kind = |name: &String| {
            let names = || LightingKind::ALL.map(LightingKind::name).join(", ");
            LightingKind::from_name(name).ok_or_else(|| {
                PyValueError::new_err(format!("unknown lighting `{name}`; there is {}", names()))
            })
        };
        let lighting = match lighting {
            Some(names) => Some(names.iter().map(kind).collect::<PyResult<Vec<_>>>()?),
            None if layout.camera.is_some() => Some(LightingKind::ALL.to_vec()),
            None => None,
        };
        // Outdoors has no walls, and a room's floor ends there.
        let mut indoors = lighting.clone().unwrap_or(LightingKind::ALL.to_vec());
        indoors.retain(|kind| *kind != LightingKind::Outdoors);
        if objects.is_some() && indoors.is_empty() {
            let message = "a furnished room needs a kind of light other than `outdoors`";
            return Err(PyValueError::new_err(message));
        }
        let room = match objects {
            Some(folder) => Some(Furnished {
                objects: load_objects(folder)?,
                config: RoomConfig {
                    size_m: room_size_m,
                    things,
                    target,
                    lighting: LightingConfig {
                        kinds: indoors,
                        margin_m: 0.0,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            }),
            None => None,
        };
        let arena = ArenaConfig {
            size: arena_size_m,
            wall_height: 0.2,
            wall_thickness: 0.05,
            obstacle_count: obstacles,
            obstacle_min_size: obstacle_size_m.0,
            obstacle_max_size: obstacle_size_m.1,
            spawn_clearance: spawn_clearance_m,
            lighting: lighting.map(|kinds| LightingConfig {
                kinds,
                ..Default::default()
            }),
            ..Default::default()
        }
        .with_materials(&catalog, floor, "plywood")
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: EpisodeConfig {
                build,
                wheeled,
                layout,
                arena,
                room,
                vision_s,
                updates_per_action: updates_per_action.max(1),
                macs,
                goal_distance_m,
                goal_clearance_m,
                ambient_c,
                battery_soc,
                picture_px,
                marker,
            },
        })
    }

    /// Warnings from the wiring and mechanical checks.
    #[getter]
    fn report(&self) -> String {
        self.inner.build.report.to_string()
    }

    #[getter]
    fn range_max_m(&self) -> Vec<f32> {
        self.inner.layout.range_max_m.clone()
    }

    /// Numbers in one action.
    #[getter]
    fn action_size(&self) -> usize {
        self.inner.wheeled.actions().len()
    }

    /// Height and width of the pictures in `images`, or `None` without a camera.
    #[getter]
    fn picture_shape(&self) -> Option<(u32, u32)> {
        let (width, height) = self.inner.picture_px;
        self.inner.layout.camera.map(|_| (height, width))
    }

    /// Whether the goal is marked by a red post.
    #[getter]
    fn marker(&self) -> bool {
        self.inner.marker
    }

    /// Whether the robot is in a room with real objects.
    #[getter]
    fn furnished(&self) -> bool {
        self.inner.room.is_some()
    }

    /// Left and right, per radian of driving forward: negative on a mirrored side.
    #[getter]
    fn wheel_counts_per_rad(&self) -> [f32; 2] {
        self.inner.wheeled.base.counts_per_rad
    }

    /// Name and width of every array that a step returns.
    #[getter]
    fn columns(&self) -> Vec<(&'static str, usize)> {
        signals::columns(&self.inner)
    }
}

#[pyclass]
struct VecSim {
    config: EpisodeConfig,
    sims: Vec<HeadlessSim>,
    pool: rayon::ThreadPool,
    /// Opened for robots with a camera only.
    renderer: Option<Renderer>,
}

impl VecSim {
    /// Computes the pictures that the robots have taken, all at once.
    fn take_pictures(&mut self) {
        let Some(renderer) = &mut self.renderer else {
            return;
        };
        let sims = &mut self.sims;
        let shots: Vec<Vec<Shot>> = self.pool.install(|| {
            sims.par_iter_mut()
                .map(|sim| take_shots(sim.world_mut()))
                .collect()
        });
        let counts: Vec<usize> = shots.iter().map(Vec::len).collect();
        let shots: Vec<Shot> = shots.into_iter().flatten().collect();
        let mut photos = renderer.render(&shots).into_iter();
        for (sim, count) in sims.iter_mut().zip(counts) {
            deliver(sim.world_mut(), photos.by_ref().take(count));
        }
    }
}

#[pymethods]
impl VecSim {
    /// One simulation per seed. `threads` = 0 uses every core.
    #[new]
    #[pyo3(signature = (config, seeds, threads = 0))]
    fn new(py: Python, config: SimConfig, seeds: Vec<u64>, threads: usize) -> PyResult<Self> {
        let config = config.inner;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let sims = py.detach(|| {
            pool.install(|| {
                seeds
                    .par_iter()
                    .map(|&seed| HeadlessSim::new(&config, seed))
                    .collect::<Result<_, _>>()
            })
        });
        let sims = sims.map_err(PyValueError::new_err)?;
        let renderer = match config.layout.camera {
            Some(_) => Some(Renderer::new().map_err(PyRuntimeError::new_err)?),
            None => None,
        };
        let mut this = Self {
            config,
            sims,
            pool,
            renderer,
        };
        py.detach(|| this.take_pictures());
        Ok(this)
    }

    /// Advances every simulation by one action (one row each).
    fn step(&mut self, py: Python, actions: PyReadonlyArray2<f32>) -> PyResult<()> {
        let actions = actions.as_array();
        let expected = (self.sims.len(), self.config.wheeled.actions().len());
        if actions.dim() != expected {
            return Err(PyValueError::new_err(format!(
                "actions must have shape {expected:?}, got {:?}",
                actions.dim()
            )));
        }
        let actions: Vec<Vec<f32>> = actions.rows().into_iter().map(|r| r.to_vec()).collect();
        py.detach(|| {
            let Self {
                config, sims, pool, ..
            } = self;
            pool.install(|| {
                sims.par_iter_mut()
                    .zip(actions)
                    .for_each(|(sim, action)| sim.step(config, &action));
            });
            self.take_pictures();
        });
        Ok(())
    }

    /// Starts a new episode in some of the simulations: (index, seed) pairs.
    fn reset(&mut self, py: Python, episodes: Vec<(usize, u64)>) -> PyResult<()> {
        let mut seeds = vec![None; self.sims.len()];
        for (i, seed) in episodes {
            seeds[i] = Some(seed);
        }
        py.detach(|| {
            let Self {
                config, sims, pool, ..
            } = self;
            pool.install(|| {
                sims.par_iter_mut()
                    .zip(seeds)
                    .try_for_each(|(sim, seed)| seed.map_or(Ok(()), |s| sim.reset(config, s)))
            })?;
            self.take_pictures();
            Ok::<_, String>(())
        })
        .map_err(PyValueError::new_err)
    }

    /// The current state of every simulation, as arrays with one row each.
    fn signals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let columns = signals::columns(&self.config);
        let width: usize = columns.iter().map(|c| c.1).sum();
        let mut rows = Array2::<f32>::zeros((self.sims.len(), width));
        for (sim, mut row) in self.sims.iter().zip(rows.rows_mut()) {
            signals::write(
                sim.world(),
                &self.config,
                row.as_slice_mut().expect("rows are contiguous"),
            );
        }
        let dict = signals::to_dict(py, rows, &columns)?;
        signals::add_images(&dict, &self.config, self.sims.iter().map(|s| s.world()))?;
        Ok(dict)
    }
}

/// Opens a window and runs episodes on `seeds` with `policy(signals, is_first_step) -> (actions,
/// done)`. Returns when the window is closed or the seeds run out.
#[pyfunction]
fn view(config: SimConfig, seeds: Vec<u64>, policy: Py<PyAny>) -> PyResult<()> {
    viewer::run(config.inner, seeds, policy)
}

#[pymodule]
fn _sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("UPDATE_HZ", TIMESTEP_HZ as u32)?;
    m.add(
        "LIGHTING",
        LightingKind::ALL.map(LightingKind::name).to_vec(),
    )?;
    m.add_class::<SimConfig>()?;
    m.add_class::<VecSim>()?;
    m.add_function(wrap_pyfunction!(view, m)?)?;
    Ok(())
}
