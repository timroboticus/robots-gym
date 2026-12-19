//! Python bindings: many headless simulations stepped in parallel, and a viewer for one.

mod episode;
mod signals;
mod viewer;
mod wheeled;

use engine::prelude::{ArenaConfig, TIMESTEP_HZ};
use numpy::PyReadonlyArray2;
use numpy::ndarray::Array2;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use episode::{EpisodeConfig, HeadlessSim, RobotLayout, load_robot};
use wheeled::{ACTIONS, Wheeled};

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
        battery_soc))]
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
    ) -> PyResult<Self> {
        let build = load_robot(robot_ron, &parts_dirs).map_err(PyValueError::new_err)?;
        let wheeled = Wheeled::new(&build, max_steer).map_err(PyValueError::new_err)?;
        let layout = RobotLayout::new(&build).map_err(PyValueError::new_err)?;
        let arena = ArenaConfig {
            size: arena_size_m,
            wall_height: 0.2,
            wall_thickness: 0.05,
            obstacle_count: obstacles,
            obstacle_min_size: obstacle_size_m.0,
            obstacle_max_size: obstacle_size_m.1,
            spawn_clearance: spawn_clearance_m,
            ..Default::default()
        }
        .with_materials(&parts::catalog(), "concrete", "plywood")
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: EpisodeConfig {
                build,
                wheeled,
                layout,
                arena,
                updates_per_action: updates_per_action.max(1),
                macs,
                goal_distance_m,
                goal_clearance_m,
                ambient_c,
                battery_soc,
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
        ACTIONS.len()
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
        Ok(Self { config, sims, pool })
    }

    /// Advances every simulation by one action (one row each).
    fn step(&mut self, py: Python, actions: PyReadonlyArray2<f32>) -> PyResult<()> {
        let actions = actions.as_array();
        let expected = (self.sims.len(), ACTIONS.len());
        if actions.dim() != expected {
            return Err(PyValueError::new_err(format!(
                "actions must have shape {expected:?}, got {:?}",
                actions.dim()
            )));
        }
        let actions: Vec<Vec<f32>> = actions.rows().into_iter().map(|r| r.to_vec()).collect();
        let Self { config, sims, pool } = self;
        py.detach(|| {
            pool.install(|| {
                sims.par_iter_mut()
                    .zip(actions)
                    .for_each(|(sim, action)| sim.step(config, &action));
            });
        });
        Ok(())
    }

    /// Starts a new episode in some of the simulations: (index, seed) pairs.
    fn reset(&mut self, py: Python, episodes: Vec<(usize, u64)>) -> PyResult<()> {
        let mut seeds = vec![None; self.sims.len()];
        for (i, seed) in episodes {
            seeds[i] = Some(seed);
        }
        let Self { config, sims, pool } = self;
        py.detach(|| {
            pool.install(|| {
                sims.par_iter_mut()
                    .zip(seeds)
                    .try_for_each(|(sim, seed)| seed.map_or(Ok(()), |s| sim.reset(config, s)))
            })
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
        signals::to_dict(py, rows, &columns)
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
    m.add_class::<SimConfig>()?;
    m.add_class::<VecSim>()?;
    m.add_function(wrap_pyfunction!(view, m)?)?;
    Ok(())
}
