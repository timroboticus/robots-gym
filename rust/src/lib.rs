//! Python bindings: many headless simulations stepped in parallel, and a viewer for one.

mod arm;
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
mod look;
mod machine;
mod network;
mod ninja;
mod places;
mod room_view;
mod signals;
mod skeleton;
mod stance;
mod table;
mod variety;
mod viewer;
mod walker;
mod wheeled;

use engine::camera::{Renderer, Shot, deliver, take_shots};
use engine::prelude::LightingKind;
use numpy::PyReadonlyArray2;
use numpy::ndarray::Array2;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use config::SimConfig;
use episode::{EpisodeConfig, HeadlessSim};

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
        let expected = (self.sims.len(), self.config.machine.action_size());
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

    /// Starts a new episode in some of the simulations: (index, seed) pairs. With `keep`, their robots stay as worn as
    /// they are, unless they are unusable.
    #[pyo3(signature = (episodes, keep = false))]
    fn reset(&mut self, py: Python, episodes: Vec<(usize, u64)>, keep: bool) -> PyResult<()> {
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
                    .try_for_each(|(sim, seed)| seed.map_or(Ok(()), |s| sim.reset(config, s, keep)))
            })?;
            self.take_pictures();
            Ok::<_, String>(())
        })
        .map_err(PyValueError::new_err)
    }

    /// The room of simulation `index` as it is now, if it is made from a recipe: a dict with
    /// `kind`, `mess`, `items`, `dirt` and `robot_at`. See `robots_gym.rooms`.
    fn room<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Option<Bound<'py, PyDict>>> {
        let sim = self
            .sims
            .get(index)
            .ok_or_else(|| PyValueError::new_err("no simulation of that index"))?;
        match &self.config.room {
            Some(furnished) => room_view::room(py, sim.world(), &furnished.objects),
            None => Ok(None),
        }
    }

    /// Solid shapes of simulation `index` inside each other by more than `depth_m`, robot or thing
    /// against furniture or another thing: (shape, shape, depth in m, whether they have a contact),
    /// deepest first.
    #[pyo3(signature = (index, depth_m = 0.005))]
    fn overlaps(
        &mut self,
        index: usize,
        depth_m: f64,
    ) -> PyResult<Vec<(String, String, f64, bool)>> {
        let sim = self
            .sims
            .get_mut(index)
            .ok_or_else(|| PyValueError::new_err("no simulation of that index"))?;
        let mut physics = sim.world_mut().resource_mut::<engine::prelude::Physics>();
        Ok(physics.overlaps(depth_m))
    }

    /// Like `overlaps`, and also what the world was built of, such as walls, steps and furniture
    /// that stands still, inside each other by more than `tolerance_m`.
    #[pyo3(signature = (index, tolerance_m = 0.001))]
    fn penetrations(
        &mut self,
        index: usize,
        tolerance_m: f64,
    ) -> PyResult<Vec<(String, String, f64, bool)>> {
        let sim = self
            .sims
            .get_mut(index)
            .ok_or_else(|| PyValueError::new_err("no simulation of that index"))?;
        let mut physics = sim.world_mut().resource_mut::<engine::prelude::Physics>();
        Ok(physics.penetrations(tolerance_m))
    }

    /// The current state of every simulation, as arrays with one row each.
    fn signals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let columns = signals::columns(&self.config);
        let width: usize = columns.iter().map(|c| c.1).sum();
        let mut rows = Array2::<f32>::zeros((self.sims.len(), width));
        for (sim, mut row) in self.sims.iter().zip(rows.rows_mut()) {
            signals::write(
                sim.world(),
                sim.config(&self.config),
                row.as_slice_mut().expect("rows are contiguous"),
            );
        }
        let dict = signals::to_dict(py, rows, &columns)?;
        signals::add_images(&dict, &self.config, self.sims.iter().map(|s| s.world()))?;
        clean::add_room(&dict, &self.config, self.sims.iter().map(|s| s.world()))?;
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
    m.add(
        "LIGHTING",
        LightingKind::ALL.map(LightingKind::name).to_vec(),
    )?;
    m.add("NINJA_STATIONS", ninja::STATIONS.to_vec())?;
    m.add("ROOM_TYPES", objects::ROOM_TYPES.to_vec())?;
    m.add_class::<SimConfig>()?;
    m.add_class::<VecSim>()?;
    m.add_function(wrap_pyfunction!(view, m)?)?;
    m.add_function(wrap_pyfunction!(variety::design_choices, m)?)?;
    m.add_function(wrap_pyfunction!(variety::design_variant, m)?)?;
    Ok(())
}
