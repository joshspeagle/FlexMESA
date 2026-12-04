// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` callback adapters and RSP/GYRE helpers bridging Python test-side
//! extras (`run_star_extras` / `run_binary_extras` implementations) into
//! `StarExtras` and `BinaryExtras` (`#148`).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use spyres_binary::{
    BinaryCompanion, BinaryExtras, BinaryExtrasAction, BinarySystem,
    DefaultBinaryExtras, separation_from_period,
};
use spyres_chem::NuclideCatalog;
use spyres_const::{
    CLIGHT, CRAD, LN10, LSUN, M_SUN, PI, RSUN, SECDAY, SECYER,
};
use spyres_eos::{
    I_DE_DRHO, I_FRAC_CMS, I_FRAC_FREE_EOS, I_FRAC_HELM, I_FRAC_IDEAL,
    I_FRAC_OPAL_SCVH, I_FRAC_PC, I_FRAC_SKYE, I_LN_PGAS, eos_dt_get,
    HelmTable,
};
use spyres_star::state::hydro_state::{
    OtherAdjustMltGradtFractionHandle, OtherAdjustMltGradtFractionHook,
    OtherBeforeStructBurnMix, OtherBeforeStructBurnMixHandle,
    OtherOvershootingSchemeHandle, OtherOvershootingSchemeHook,
    OtherSurfacePtHandle, OtherSurfacePtHook, StarModelHook,
    StarModelHookHandle,
};
use spyres_star::inlist::runner::{
    DefaultStarExtras, ExtrasDirective, RspBuildOutcome, StarExtras,
    install_star_aux_hooks,
};
use spyres_star::mix::overshoot::{
    OverBdyAnchorCache, eval_conv_bdy_hp, eval_over_bdy_params,
};
use spyres_star::micro::other_hooks::{
    OtherKapGetHandle, OtherScreeningHandle, SetOpMonoFactorsHandle,
};
use spyres_star::mesh::remove_surface_cut::remove_surface_at_cell_k;
use spyres_star::io::report_utils::{eval_shock_info, surface_avg_x_slot};
use spyres_star::{
    cached_photosphere_info, center_avg_x_by_name, center_value,
    compute_core_masses, do_rsp_build_model_with_rng, eval_conv_and_mx_summary,
    eval_core_infall_and_rebound_cms, eval_surf_avg_rotation_info,
    export_gyre, get_or_load_net,
    parse_gyre_mesa_model, safe_log10, solve_bvp_eigenmodes, AtmTTauOpacity,
    AtmTTauRelation, InertiaNormKind, InlistBundle, MesaRanmar,
    OtherMeshDeltaCoeffFactorHandle, OtherMeshDeltaCoeffFactorHook,
    OtherMeshFunctionColumn, OtherMeshFunctionsHandle, OtherMeshFunctionsHook,
    OuterBoundKind, RspChemCache, StarControls, StarError, StarModel, SurfPt,
};
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::binary_astero::binary_py::PyBinarySystem;
use crate::star::extras_micro_hooks_py::{
    PyOtherKapGetHook, PyOtherScreeningHook, PySetOpMonoFactorsHook,
};
use crate::star::extras_ops_py::OpsRequest;
use crate::star::star_helpers_py::to_py_err;
use crate::star::star_py::PyStarModel;

/// Context passed into Python `other_rsp_build_model` hooks so test suites can
/// build static `RSP` envelopes and run linear `LINA` instability scans using
/// parsed inlist controls without embedding case logic in Rust (`#148`).
#[pyclass(module = "spyres._rust")]
pub struct PyRspBuildContext {
    bundle: InlistBundle,
    output_dir: Option<PathBuf>,
    /// Random-number generator state carried from one `eval_lina` build to
    /// the next, as upstream's `s% rand_*` fields carry it between
    /// `star_do1_rsp_build(s, ierr)` calls on one star
    /// (`star/test_suite/rsp_check_2nd_crossing/src/run_star_extras.f90:195`),
    /// including the draws of a build that failed (`:196-200`). It starts
    /// from the initial seed (`init_random`, `star/private/init.f90:773`).
    rsp_rng: std::sync::Mutex<MesaRanmar>,
}

impl PyRspBuildContext {
    /// Constructs a [`PyRspBuildContext`] from an already-loaded
    /// [`InlistBundle`].
    #[must_use]
    pub fn from_bundle(bundle: &InlistBundle) -> Self {
        Self::from_bundle_with_output_dir(bundle, None)
    }

    /// Constructs a [`PyRspBuildContext`] from an already-loaded
    /// [`InlistBundle`] and optional run output directory.
    #[must_use]
    pub fn from_bundle_with_output_dir(
        bundle: &InlistBundle,
        output_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            bundle: bundle.clone(),
            output_dir,
            rsp_rng: std::sync::Mutex::new(MesaRanmar::new()),
        }
    }

    /// The network an `other_build_initial_model` hook builds with when it
    /// names none. `model_builder` calls `do_micro_change_net(s,
    /// s% initial_model_new_net_name)` before `build_initial_model` when
    /// `initial_model_change_net` is set, and otherwise `set_net` on
    /// `s% net_name = s% default_net_name` (`star/private/init.f90:933,
    /// 950-960`; the flag is `change_net .or. change_initial_net`,
    /// `star/job/run_star_support.f90:1695`). An empty `new_net_name` under
    /// `change_net` is passed on as upstream does and fails to load.
    fn build_net_name(&self) -> &str {
        let job = &self.bundle.job;
        if job.change_net {
            job.new_net_name.trim()
        } else {
            "basic.net"
        }
    }
}

#[pymethods]
impl PyRspBuildContext {
    /// Staged case directory path for the active stage.
    #[getter]
    pub fn case_dir(&self) -> String {
        self.bundle.case_dir.to_string_lossy().into_owned()
    }

    /// Output directory path for auxiliary `RSP` outputs, falling back to
    /// `case_dir` when no separate output directory was configured.
    #[getter]
    pub fn output_dir(&self) -> String {
        self.output_dir
            .as_deref()
            .unwrap_or(self.bundle.case_dir.as_path())
            .to_string_lossy()
            .into_owned()
    }

    /// Alias for [`Self::output_dir`].
    #[getter]
    pub fn work_dir(&self) -> String {
        self.output_dir()
    }

    /// Envelope total mass (`RSP_mass`, $M_\odot$).
    #[getter]
    pub const fn rsp_mass(&self) -> f64 {
        self.bundle.controls.rsp_mass
    }

    /// Envelope hydrogen mass fraction (`RSP_X`).
    #[getter]
    pub const fn rsp_x(&self) -> f64 {
        self.bundle.controls.rsp_x
    }

    /// Envelope metallicity mass fraction (`RSP_Z`).
    #[getter]
    pub const fn rsp_z(&self) -> f64 {
        self.bundle.controls.rsp_z
    }

    /// Turbulent convective mixing-length parameter `RSP_alfam`.
    #[getter]
    pub const fn rsp_alfam(&self) -> f64 {
        self.bundle.controls.rsp.alfam
    }

    /// Eddy-viscosity parameter `RSP_alfap`.
    #[getter]
    pub const fn rsp_alfap(&self) -> f64 {
        self.bundle.controls.rsp.alfap
    }

    /// Turbulent-flux parameter `RSP_alfat`.
    #[getter]
    pub const fn rsp_alfat(&self) -> f64 {
        self.bundle.controls.rsp.alfat
    }

    /// Radiative-damping parameter `RSP_gammar`.
    #[getter]
    pub const fn rsp_gammar(&self) -> f64 {
        self.bundle.controls.rsp.gammar
    }

    /// Floating-point user control array `x_ctrl`.
    #[getter]
    pub fn x_ctrl(&self) -> Vec<f64> {
        self.bundle.controls.x_ctrl.clone()
    }

    /// Integer user control array `x_integer_ctrl`.
    #[getter]
    pub fn x_integer_ctrl(&self) -> Vec<i64> {
        self.bundle.controls.x_integer_ctrl.clone()
    }

    /// Logical user control array `x_logical_ctrl`.
    #[getter]
    pub fn x_logical_ctrl(&self) -> Vec<bool> {
        self.bundle.controls.x_logical_ctrl.clone()
    }

    /// String user control array `x_character_ctrl`.
    #[getter]
    pub fn x_character_ctrl(&self) -> Vec<String> {
        self.bundle.controls.x_character_ctrl.clone()
    }

    /// Evaluates linear non-adiabatic (`LINA`) periods (days) and growth rates
    /// at `(teff_k, l_lsun)` using the staged bundle's `RSP` parameters.
    #[pyo3(signature = (teff_k, l_lsun, n_modes = 3))]
    pub fn eval_lina(
        &self,
        py: Python<'_>,
        teff_k: f64,
        l_lsun: f64,
        n_modes: usize,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let mut ctrl = self.bundle.controls.clone();
        let mut job = self.bundle.job.clone();
        ctrl.rsp_teff = teff_k;
        ctrl.rsp_l = l_lsun;
        ctrl.rsp.nmodes = n_modes.clamp(1, 15);
        ctrl.rsp.use_other_rsp_build_model = false;
        ctrl.rsp.use_other_rsp_linear_analysis = false;
        ctrl.rsp.use_rsp_new_start_scheme = false;
        job.create_rsp_model = true;
        let eos_cfg = self.bundle.eos_config;
        let kap_cfg = self.bundle.kap_config.clone();

        let mut rng = self
            .rsp_rng
            .lock()
            .map_err(|_| {
                PyRuntimeError::new_err("RSP generator lock poisoned")
            })?
            .clone();
        let built = py.detach(|| {
            do_rsp_build_model_with_rng(
                ctrl, job, eos_cfg, kap_cfg, None, &mut rng,
            )
        });
        // Store the advanced state before looking at the result: a failed
        // build's draws stay consumed, as upstream's `s% rand_*` do
        // (`star/test_suite/rsp_check_2nd_crossing/src/run_star_extras.f90:196-200`).
        *self.rsp_rng.lock().map_err(|_| {
            PyRuntimeError::new_err("RSP generator lock poisoned")
        })? = rng;
        let (_model, lina_opt) = built.map_err(to_py_err)?;
        let lina = lina_opt.ok_or_else(|| {
            PyValueError::new_err("do_LINA returned no linear mode output")
        })?;
        let periods_days: Vec<f64> =
            lina.periods_sec.iter().map(|&p| p / SECDAY).collect();
        Ok((periods_days, lina.growth_rates))
    }

    /// Default initial reaction network name (`"basic.net"`).
    #[getter]
    pub const fn default_net_name(&self) -> &'static str {
        "basic.net"
    }

    /// Resolves `(chem_id, iso_names, net_iso)` for `net_name` (default: the
    /// network the build runs with, `new_net_name` under `change_net`,
    /// otherwise `"basic.net"`).
    #[pyo3(signature = (net_name = None))]
    pub fn net_info<'py>(
        &self,
        py: Python<'py>,
        net_name: Option<&str>,
    ) -> PyResult<(Vec<usize>, Vec<String>, Bound<'py, PyDict>)> {
        let name = net_name.unwrap_or(self.build_net_name());
        let net = get_or_load_net(name, Some(&self.bundle.case_dir))
            .map_err(to_py_err)?;
        let (iso_names, net_iso_map) = resolve_net_iso_names(&net.chem_id);
        let d = PyDict::new(py);
        for (iso, idx) in net_iso_map {
            d.set_item(iso, idx)?;
        }
        Ok((net.chem_id.clone(), iso_names, d))
    }

    /// Evaluates the staged bundle's `eosDT_get` cascade at `(rho, temp, xa)`.
    #[pyo3(signature = (rho, temp, xa, net_name = None))]
    pub fn eos_dt_get<'py>(
        &self,
        py: Python<'py>,
        rho: f64,
        temp: f64,
        xa: Vec<f64>,
        net_name: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let name = net_name.unwrap_or(self.build_net_name());
        let net = get_or_load_net(name, Some(&self.bundle.case_dir))
            .map_err(to_py_err)?;
        if xa.len() != net.chem_id.len() {
            return Err(PyValueError::new_err(format!(
                "xa length {} != network species {}",
                xa.len(),
                net.chem_id.len()
            )));
        }
        let ht = HelmTable::builtin()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let out = eos_dt_get(
            ht,
            rho,
            temp,
            &net.chem_id,
            &xa,
            &self.bundle.eos_config,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        let ln_pgas = out.res[I_LN_PGAS];
        d.set_item("ln_pgas", ln_pgas)?;
        d.set_item("pgas", spyres_math::exp(ln_pgas))?;
        d.set_item("res", out.res.to_vec())?;
        d.set_item("d_dlnd", out.d_dlnd.to_vec())?;
        d.set_item("d_dlnt", out.d_dln_t.to_vec())?;
        Ok(d)
    }

    /// Constructs and initializes a custom [`PyStarModel`] for
    /// `other_build_initial_model` hooks from profile arrays `(lnd, ln_t,
    /// ln_r, lum, dq, xa)` and boundary scalars.
    #[pyo3(signature = (
        lnd,
        ln_t,
        ln_r,
        lum,
        dq,
        xa,
        m_center = 0.0,
        r_center = 0.0,
        l_center = 0.0,
        v_center = 0.0,
        mstar = None,
        xmstar = None,
        dt_next = None,
        net_name = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn build_star_model(
        &self,
        lnd: Vec<f64>,
        ln_t: Vec<f64>,
        ln_r: Vec<f64>,
        lum: Vec<f64>,
        dq: Vec<f64>,
        xa: &Bound<'_, PyAny>,
        m_center: f64,
        r_center: f64,
        l_center: f64,
        v_center: f64,
        mstar: Option<f64>,
        xmstar: Option<f64>,
        dt_next: Option<f64>,
        net_name: Option<&str>,
    ) -> PyResult<PyStarModel> {
        let nz = lnd.len();
        if nz < 2 {
            return Err(PyValueError::new_err(
                "build_star_model requires nz >= 2",
            ));
        }
        for (label, len) in [
            ("ln_t", ln_t.len()),
            ("ln_r", ln_r.len()),
            ("lum", lum.len()),
            ("dq", dq.len()),
        ] {
            if len != nz {
                return Err(PyValueError::new_err(format!(
                    "{label} length {len} != nz {nz}"
                )));
            }
        }
        let name = net_name.unwrap_or(self.build_net_name());
        let net = get_or_load_net(name, Some(&self.bundle.case_dir))
            .map_err(to_py_err)?;
        let ns = net.chem_id.len();
        let xa_flat = extract_xa_flat(xa, nz, ns)?;

        let mut controls = self.bundle.controls.clone();
        if controls.initial_y < 0.0 {
            controls.initial_y =
                (0.24 + 2.0 * controls.initial_z).clamp(0.0, 1.0);
        }
        controls.v_flag = false;
        controls.u_flag = false;
        controls.rotation_flag = false;

        let mut job = self.bundle.job.clone();
        job.net_name.clone_from(&net.net_filename);

        let mut model = StarModel::new(nz, net.chem_id.clone(), job, controls);
        model.eos_config = self.bundle.eos_config;
        model.kap_config = self.bundle.kap_config.clone();
        model.m_center = m_center;
        model.r_center = r_center;
        model.l_center = l_center;
        model.v_center = v_center;
        let resolved_mstar =
            mstar.unwrap_or(model.controls.initial_mass * M_SUN);
        let resolved_xmstar = xmstar.unwrap_or(resolved_mstar - m_center);
        model.mstar = resolved_mstar;
        model.xmstar = resolved_xmstar;
        model.mstar_start = resolved_mstar;
        model.mstar_old = resolved_mstar;
        model.lnd = lnd;
        model.ln_t = ln_t;
        model.ln_r = ln_r;
        model.lum = lum;
        model.dq = dq;
        model.xa = xa_flat;
        model.model_number = 0;
        model.star_age = 0.0;
        let mut resolved_dt = dt_next.unwrap_or(1.0e-5 * SECYER);
        if model.controls.max_years_for_timestep > 0.0 {
            resolved_dt =
                resolved_dt.min(SECYER * model.controls.max_years_for_timestep);
        }
        (model.dt, model.dt_next, model.dt_old) =
            (resolved_dt, resolved_dt, 0.0);
        model.finish_init_model().map_err(to_py_err)?;
        Ok(PyStarModel { inner: model })
    }
}

fn resolve_net_iso_names(
    chem_id: &[usize],
) -> (Vec<String>, Vec<(String, usize)>) {
    let catalog = NuclideCatalog::builtin_ref();
    let mut iso_names = Vec::with_capacity(chem_id.len());
    let mut net_iso = Vec::with_capacity(chem_id.len());
    for (j, &cid) in chem_id.iter().enumerate() {
        let name = catalog
            .get_by_id(cid)
            .map_or_else(|| format!("iso_{cid}"), |n| n.name.clone());
        net_iso.push((name.to_ascii_lowercase(), j));
        iso_names.push(name);
    }
    (iso_names, net_iso)
}

fn extract_xa_flat(
    xa: &Bound<'_, PyAny>,
    nz: usize,
    species: usize,
) -> PyResult<Vec<f64>> {
    if let Ok(rows) = xa.extract::<Vec<Vec<f64>>>() {
        if rows.len() != nz {
            return Err(PyValueError::new_err(format!(
                "xa row count {} != nz {nz}",
                rows.len()
            )));
        }
        let mut flat = Vec::with_capacity(nz * species);
        for (k, row) in rows.iter().enumerate() {
            if row.len() != species {
                return Err(PyValueError::new_err(format!(
                    "xa[{k}] length {} != species {species}",
                    row.len()
                )));
            }
            flat.extend_from_slice(row);
        }
        return Ok(flat);
    }
    let flat: Vec<f64> = xa.extract()?;
    if flat.len() != nz * species {
        return Err(PyValueError::new_err(format!(
            "xa flat length {} != nz * species ({})",
            flat.len(),
            nz * species
        )));
    }
    Ok(flat)
}

/// Solves adiabatic `GYRE` MESA modes and returns eigenfunction radial profiles:
/// `(l, n_p, n_g, n_pg, freq_uhz, x_grid, xi_r)` per solved eigenmode.
#[pyfunction]
#[pyo3(signature = (gyre_content, l = 0, omega_min = 0.5, omega_max = 12.0, n_freq = 400))]
#[allow(clippy::type_complexity)]
pub fn star_solve_gyre_mesa_modes_full(
    py: Python<'_>,
    gyre_content: &str,
    l: usize,
    omega_min: f64,
    omega_max: f64,
    n_freq: usize,
) -> PyResult<Vec<(usize, i32, i32, i32, f64, Py<PyList>, Vec<f64>)>> {
    let (x_grid, raw_modes) = py.detach(|| {
        let bvp = parse_gyre_mesa_model(gyre_content);
        let x_grid: Vec<f64> = bvp.pts.iter().map(|pt| pt.x).collect();
        let n = n_freq.max(2);
        let grid: Vec<f64> = (0..n)
            .map(|i| {
                omega_min
                    + (omega_max - omega_min) * (i as f64) / ((n - 1) as f64)
            })
            .collect();
        let modes = solve_bvp_eigenmodes(
            &bvp,
            l,
            &grid,
            OuterBoundKind::Vacuum,
            InertiaNormKind::Both,
        );
        let solved: Vec<(usize, i32, i32, i32, f64, Vec<f64>)> = modes
            .into_iter()
            .map(|m| {
                let xi_r: Vec<f64> = x_grid
                    .iter()
                    .zip(m.y.iter())
                    .map(|(&x, y)| {
                        let scale = match m.l {
                            0 if x == 0.0 => 0.0,
                            0 => 1.0 / x,
                            1 => 1.0,
                            _ => spyres_math::powi_f90(x, (m.l as i32) - 1),
                        };
                        scale * y[0]
                    })
                    .collect();
                (m.l, m.n_p, m.n_g, m.n_pg, m.freq_uhz, xi_r)
            })
            .collect();
        (x_grid, solved)
    });
    let shared_x_grid = PyList::new(py, &x_grid)?.unbind();
    Ok(raw_modes
        .into_iter()
        .map(|(m_l, n_p, n_g, n_pg, freq_uhz, xi_r)| {
            (
                m_l,
                n_p,
                n_g,
                n_pg,
                freq_uhz,
                shared_x_grid.clone_ref(py),
                xi_r,
            )
        })
        .collect())
}

fn format_py_err(py: Python<'_>, err: &PyErr) -> String {
    err.value(py)
        .str()
        .map_or_else(|_| err.to_string(), |s| s.to_string_lossy().into_owned())
}

fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Default)]
struct PyAdapterState {
    staged_case_dir: Mutex<Option<(PathBuf, String)>>,
    output_dir: Mutex<Option<PathBuf>>,
    pending_err: Mutex<Option<String>>,
    /// The run writes no radial profiles, so `write_profile` ops are
    /// skipped ([`StarExtras::set_profile_output`]).
    skip_profile_writes: std::sync::atomic::AtomicBool,
    /// The stage's logs directory ([`StarExtras::set_logs_dir`]).
    logs_dir: Mutex<Option<PathBuf>>,
}

impl PyAdapterState {
    fn set_staged_case_dir(&self, case_dir: &Path) {
        let s = case_dir.to_string_lossy().into_owned();
        *lock_unpoisoned(&self.staged_case_dir) =
            Some((case_dir.to_path_buf(), s));
    }

    fn set_output_dir(&self, output_dir: Option<&Path>) {
        *lock_unpoisoned(&self.output_dir) = output_dir.map(Path::to_path_buf);
    }

    fn logs_dir_path(&self) -> Option<PathBuf> {
        lock_unpoisoned(&self.logs_dir).clone()
    }

    fn ops_run<'a>(
        &self,
        case_dir: &'a Path,
        logs_dir: Option<&'a Path>,
    ) -> crate::star::extras_ops_py::OpsRun<'a> {
        crate::star::extras_ops_py::OpsRun {
            case_dir,
            logs_dir,
            write_profiles: !self
                .skip_profile_writes
                .load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    fn output_dir_path(&self) -> Option<PathBuf> {
        lock_unpoisoned(&self.output_dir).clone()
    }

    fn staged_dir_path(&self) -> Option<PathBuf> {
        lock_unpoisoned(&self.staged_case_dir)
            .as_ref()
            .map(|(p, _)| p.clone())
    }

    fn staged_dir_string(&self) -> String {
        lock_unpoisoned(&self.staged_case_dir)
            .as_ref()
            .map_or_else(String::new, |(_, s)| s.clone())
    }

    fn record_py_err(&self, context: &str, err: String) {
        let mut slot = lock_unpoisoned(&self.pending_err);
        if slot.is_none() {
            *slot = Some(format!("{context}: {err}"));
        }
    }

    fn take_pending_msg(&self) -> Option<String> {
        lock_unpoisoned(&self.pending_err).take()
    }

    fn take_pending_py_err(&self) -> PyResult<()> {
        if let Some(msg) = self.take_pending_msg() {
            return Err(PyRuntimeError::new_err(msg));
        }
        Ok(())
    }

    fn take_pending_star_err(&self) -> Result<(), StarError> {
        if let Some(msg) = self.take_pending_msg() {
            return Err(StarError::InvalidInput(msg));
        }
        Ok(())
    }
}

fn set_user_controls(
    d: &Bound<'_, PyDict>,
    controls: &StarControls,
) -> PyResult<()> {
    let py = d.py();
    d.set_item("x_ctrl", PyList::new(py, &controls.x_ctrl)?)?;
    d.set_item("x_integer_ctrl", PyList::new(py, &controls.x_integer_ctrl)?)?;
    d.set_item("x_logical_ctrl", PyList::new(py, &controls.x_logical_ctrl)?)?;
    d.set_item(
        "x_character_ctrl",
        PyList::new(py, &controls.x_character_ctrl)?,
    )?;
    Ok(())
}

/// Surface-cell mass fraction `s% xa(net_iso(i<iso>), 1)`, or `None` when the
/// isotope is not in the net or the model has no cells. Callers leave the
/// snapshot key out in that case so a hook that reads it raises instead of
/// seeing a substituted value.
fn surface_iso_frac(model: &StarModel, iso_name: &str) -> Option<f64> {
    if model.nz == 0 {
        return None;
    }
    model
        .iso_names
        .iter()
        .position(|name| name.eq_ignore_ascii_case(iso_name))
        .and_then(|j| model.cell_xa(0).get(j).copied())
}

/// 0-based indices into `eps_nuc_categories` matching
/// `spyres_chem::CATEGORY_NAME` (`ipp`, `cno`, `tri_alpha`, and `c12_c12`).
const CATEGORY_PP: usize = 0;
const CATEGORY_CNO: usize = 1;
const CATEGORY_3ALF: usize = 2;
const CATEGORY_ICC: usize = 16;

/// Signed $\log_{10}$ matching `star/private/profile_getval.f90:475-477`
/// (`p_net_nuclear_energy`) and `spyres_star::io::mesa_profile::signed_log`.
#[inline]
fn signed_log(val: f64) -> f64 {
    let sgn = if val.is_sign_negative() { -1.0 } else { 1.0 };
    sgn * spyres_math::log10(val.abs().max(1.0))
}

/// Canonical upstream MESA string for [`AtmTTauRelation`].
const fn atm_t_tau_relation_name(rel: AtmTTauRelation) -> &'static str {
    match rel {
        AtmTTauRelation::Eddington => "Eddington",
        AtmTTauRelation::SolarHopf => "solar_Hopf",
        AtmTTauRelation::KrishnaSwamy => "Krishna_Swamy",
        AtmTTauRelation::TrampedachSolar => "Trampedach_solar",
    }
}

/// Parses an upstream MESA `atm_T_tau_relation` string, raising `ValueError`
/// on unrecognized names (`inlist_populate.rs:504-511`).
fn parse_atm_t_tau_relation(raw: &str) -> PyResult<AtmTTauRelation> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "eddington" => Ok(AtmTTauRelation::Eddington),
        "solar_hopf" => Ok(AtmTTauRelation::SolarHopf),
        "krishna_swamy" => Ok(AtmTTauRelation::KrishnaSwamy),
        "trampedach_solar" => Ok(AtmTTauRelation::TrampedachSolar),
        other => Err(PyValueError::new_err(format!(
            "unrecognized atm_t_tau_relation '{other}'"
        ))),
    }
}

/// Canonical upstream MESA string for [`AtmTTauOpacity`].
const fn atm_t_tau_opacity_name(op: AtmTTauOpacity) -> &'static str {
    match op {
        AtmTTauOpacity::Fixed => "fixed",
        AtmTTauOpacity::Iterated => "iterated",
        AtmTTauOpacity::Varying => "varying",
    }
}

/// Parses an upstream MESA `atm_T_tau_opacity` string, raising `ValueError`
/// on unrecognized names.
fn parse_atm_t_tau_opacity(raw: &str) -> PyResult<AtmTTauOpacity> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fixed" => Ok(AtmTTauOpacity::Fixed),
        "iterated" => Ok(AtmTTauOpacity::Iterated),
        "varying" => Ok(AtmTTauOpacity::Varying),
        other => Err(PyValueError::new_err(format!(
            "unrecognized atm_t_tau_opacity '{other}'"
        ))),
    }
}

/// The `extras_controls` state: the case directory, the controls and the
/// `x_*` user controls. Upstream calls `extras_controls` before the model is
/// loaded (`star/job/run_star_support.f90:430-459`).
fn build_pre_load_snapshot<'py>(
    py: Python<'py>,
    model: &StarModel,
    case_dir: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("case_dir", case_dir)?;
    set_star_control_scalars(&d, model)?;
    set_user_controls(&d, &model.controls)?;
    Ok(d)
}

/// Read-only state handed to `extras_controls`. Upstream runs
/// `extras_controls` after `star_setup` has read the controls and before
/// `do_load1_star` loads the model (`star/job/run_star_support.f90:430-459`),
/// so no loaded model state exists yet. SPYRES exposes the controls only
/// and raises `KeyError` for any other key, instead of returning the
/// allocation-time defaults upstream's `star_info` would hold.
#[pyclass(module = "spyres._rust")]
pub struct PreLoadStarState {
    d: Py<PyDict>,
}

#[pymethods]
impl PreLoadStarState {
    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        match self.d.bind(py).get_item(key)? {
            Some(v) => Ok(v.unbind()),
            None => Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "'{key}' is not set when extras_controls runs: upstream calls \
                 extras_controls before the model is loaded \
                 (star/job/run_star_support.f90:430-459)"
            ))),
        }
    }

    fn __contains__(&self, py: Python<'_>, key: &str) -> PyResult<bool> {
        self.d.bind(py).contains(key)
    }

    #[pyo3(signature = (key, default=None))]
    fn get(
        &self,
        py: Python<'_>,
        key: &str,
        default: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        match self.d.bind(py).get_item(key)? {
            Some(v) => Ok(v.unbind()),
            None => Ok(default.unwrap_or_else(|| py.None())),
        }
    }

    fn keys(&self, py: Python<'_>) -> Py<PyList> {
        self.d.bind(py).keys().unbind()
    }
}

/// The `s% add_center_point_to_pulse_data` and
/// `s% add_atmosphere_to_pulse_data` controls that extras pass to
/// `star_export_pulse_data` (`star/private/pulse.f90:43-86`).
fn set_pulse_data_controls(
    d: &Bound<'_, PyDict>,
    c: &StarControls,
) -> PyResult<()> {
    d.set_item(
        "add_center_point_to_pulse_data",
        c.add_center_point_to_pulse_data,
    )?;
    d.set_item(
        "add_atmosphere_to_pulse_data",
        c.add_atmosphere_to_pulse_data,
    )
}

fn set_star_control_scalars(
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let c = &model.controls;
    d.set_item("rsp_flag", c.rsp_flag)?;
    d.set_item("u_flag", c.u_flag)?;
    d.set_item("v_flag", c.v_flag)?;
    d.set_item("drag_coefficient", c.drag_coefficient)?;
    d.set_item("min_q_for_drag", c.min_q_for_drag)?;
    d.set_item("rotation_flag", c.rotation_flag)?;
    d.set_item(
        "create_pre_main_sequence_model",
        model.job.create_pre_ms_model,
    )?;
    d.set_item(
        "atm_t_tau_relation",
        atm_t_tau_relation_name(c.atm_t_tau_relation),
    )?;
    d.set_item(
        "atm_t_tau_opacity",
        atm_t_tau_opacity_name(c.atm_t_tau_opacity),
    )?;
    set_pulse_data_controls(d, c)?;
    d.set_item("log_l_upper_limit", c.log_l_upper_limit.unwrap_or(1.0e99))?;
    d.set_item("teff_lower_limit", c.teff_lower_limit.unwrap_or(-1.0e99))?;
    d.set_item("max_age", c.max_age)?;
    d.set_item("max_years_for_timestep", c.max_years_for_timestep)?;
    d.set_item(
        "reduction_factor_for_max_timestep",
        c.ts_stop.reduction_factor_for_max_timestep,
    )?;
    d.set_item("mixing_length_alpha", c.mixing_length_alpha)?;
    d.set_item("accretion_h1", c.accretion_h1)?;
    d.set_item("reimers_scaling_factor", c.reimers_scaling_factor)?;
    d.set_item("blocker_scaling_factor", c.blocker_scaling_factor)?;
    d.set_item("do_element_diffusion", c.do_element_diffusion)?;
    d.set_item("op_mono_data_path", c.op_mono.op_mono_data_path.trim_end())?;
    d.set_item("mass_change", c.mass_change)?;
    d.set_item("initial_mass", c.initial_mass)?;
    d.set_item("max_timestep", c.ts_stop.max_timestep)?;
    d.set_item("time_delta_coeff", c.ts_stop.time_delta_coeff)?;
    d.set_item(
        "delta_lgrho_cntr_hard_limit",
        c.ts_stop.delta_lgrho_cntr_hard_limit,
    )?;
    d.set_item(
        "dt_div_min_dr_div_cs_limit",
        c.ts_stop.dt_div_min_dr_div_cs_limit,
    )?;
    d.set_item("fe_core_infall_limit", c.fe_core_infall_limit)?;
    d.set_item(
        "use_other_timestep_limit",
        c.ts_stop.use_other_timestep_limit,
    )?;
    d.set_item("use_other_eval_fp_ft", false)?;
    d.set_item("center_avg_value_dq", c.output.center_avg_value_dq)?;
    d.set_item(
        "he_core_boundary_h1_fraction",
        c.ts_stop.he_core_boundary_h1_fraction,
    )?;
    d.set_item("zbase", c.zbase)?;
    d.set_item("use_other_cgrav", c.use_other_cgrav)?;
    d.set_item("use_other_alpha_mlt", c.use_other_alpha_mlt)?;
    d.set_item(
        "use_other_before_struct_burn_mix",
        c.use_other_before_struct_burn_mix,
    )?;
    d.set_item("use_other_wind", c.use_other_wind)?;
    d.set_item("use_other_adjust_mdot", c.use_other_adjust_mdot)?;
    d.set_item(
        "use_accreted_material_j",
        c.mix_wind.use_accreted_material_j,
    )?;
    d.set_item("accreted_material_j", c.mix_wind.accreted_material_j)?;
    d.set_item("use_other_torque", c.use_other_torque)?;
    d.set_item("use_other_torque_implicit", c.use_other_torque_implicit)?;
    d.set_item("use_other_energy", c.use_other_energy)?;
    d.set_item("use_other_kap", c.use_other_kap)?;
    d.set_item("use_other_screening", c.use_other_screening)?;
    d.set_item("use_other_surface_pt", c.use_other_surface_pt)?;
    d.set_item(
        "use_other_overshooting_scheme",
        c.use_other_overshooting_scheme,
    )?;
    d.set_item(
        "use_other_mesh_functions",
        c.mix_wind.use_other_mesh_functions,
    )?;
    d.set_item(
        "use_other_mesh_delta_coeff_factor",
        c.mix_wind.use_other_mesh_delta_coeff_factor,
    )?;
    // Upstream `controls.defaults` sets `use_other_remove_surface = .false.`,
    // and `StarControls` does not yet wire `other_remove_surface` (`#153`).
    d.set_item("use_other_remove_surface", false)?;
    d.set_item("min_d_mix", c.min_d_mix)?;
    d.set_item("overshoot_d_min", c.mix_wind.overshoot_d_min)?;
    set_star_overshoot_control_scalars(d, model)
}

fn set_star_overshoot_control_scalars(
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let py = d.py();
    let sets = &model.controls.mix_wind.overshoot_sets;
    d.set_item("overshoot_f", PyList::new(py, sets.iter().map(|s| s.f))?)?;
    d.set_item("overshoot_f0", PyList::new(py, sets.iter().map(|s| s.f0))?)?;
    d.set_item("overshoot_d0", PyList::new(py, sets.iter().map(|s| s.d0))?)?;
    d.set_item(
        "overshoot_delta0",
        PyList::new(py, sets.iter().map(|s| s.delta0))?,
    )?;
    d.set_item(
        "overshoot_mass_full_on",
        PyList::new(py, sets.iter().map(|s| s.mass_full_on))?,
    )?;
    d.set_item(
        "overshoot_mass_full_off",
        PyList::new(py, sets.iter().map(|s| s.mass_full_off))?,
    )?;
    Ok(())
}

/// `s% total_angular_momentum_old`: the value `new_generation` stored
/// (`star/private/evolve_support.f90:93`), which is on the mesh before
/// `do_mesh` (`star/private/evolve.f90:1773, 1884`). Before the first
/// `new_generation` it is rebuilt from the `*_old` arrays.
#[allow(clippy::manual_midpoint)]
fn eval_total_angular_momentum_old(model: &StarModel) -> f64 {
    if !model.controls.rotation_flag {
        return 0.0;
    }
    if let Some(j_old) = model.aux.step_hist.total_angular_momentum_old {
        return j_old;
    }
    let nz_old = model.dq_old.len();
    let xmstar_old = if model.xmstar_old > 0.0 {
        model.xmstar_old
    } else {
        (model.mstar_old - model.m_center_old).max(0.0)
    };
    if nz_old == 0 || xmstar_old == 0.0 || model.aux.j_rot_old.len() < nz_old {
        return 0.0;
    }
    let is_rsp = model.controls.rsp_flag || model.controls.rsp2_flag;
    (0..nz_old)
        .map(|k| {
            let dm_k = model.dq_old[k] * xmstar_old;
            let dm_bar_k = if k == 0 {
                0.5 * dm_k
            } else if k + 1 == nz_old && !is_rsp {
                let half_prev = 0.5 * (model.dq_old[nz_old - 2] * xmstar_old);
                half_prev + dm_k
            } else {
                let dm_prev = model.dq_old[k - 1] * xmstar_old;
                0.5 * (dm_prev + dm_k)
            };
            dm_bar_k * model.aux.j_rot_old[k]
        })
        .sum()
}

fn set_star_center_scalars(
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    for (key, iso) in [
        ("center_h1", "h1"),
        ("center_he4", "he4"),
        ("center_c12", "c12"),
    ] {
        d.set_item(key, center_avg_x_by_name(model, iso).map_err(to_py_err)?)?;
    }
    Ok(())
}

fn set_star_report_scalars(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    let cores = compute_core_masses(model);
    let (fe_core_infall, _, _) =
        eval_core_infall_and_rebound_cms(model, &cores);
    let powers =
        spyres_star::state::core_boundaries::compute_power_categories(model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    // During `finish_load_model`'s initial `set_vars` (`doing_finish_load_model`),
    // `do_report` -> `set_phot_info` (`read_model.f90:198`) has not run yet, so
    // `set_vars` hooks (`other_cgrav`, `other_alpha_mlt`) omit `l_phot` and
    // `photosphere_r` (`KeyError` if accessed); everywhere else `PyValueError`
    // propagates unconditionally if the cache is empty.
    let phot = if model.aux.doing_finish_load_model {
        None
    } else {
        Some(
            cached_photosphere_info(model)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        )
    };
    let mix = eval_conv_and_mx_summary(model);
    let surf_rot = eval_surf_avg_rotation_info(model);

    set_star_center_scalars(d, model)?;
    d.set_item("he_core_mass", cores.he_core_mass)?;
    d.set_item("co_core_mass", cores.co_core_mass)?;
    d.set_item("one_core_mass", cores.one_core_mass)?;
    d.set_item("fe_core_mass", cores.fe_core_mass)?;
    d.set_item("fe_core_infall", fe_core_infall)?;
    d.set_item("he_core_omega", cores.he_bdy.omega)?;
    d.set_item("power_nuc_burn", powers.power_nuc_burn)?;
    d.set_item("power_h_burn", powers.power_h_burn)?;
    d.set_item("power_he_burn", powers.power_he_burn)?;
    d.set_item("power_z_burn", powers.power_z_burn)?;
    d.set_item("power_photo", powers.power_photo)?;
    d.set_item("power_neutrinos", powers.power_neutrinos)?;
    d.set_item("l_by_category_icc", powers.l_by_category_lsun[CATEGORY_ICC])?;
    d.set_item(
        "l_by_category",
        PyArray1::from_slice(py, &powers.l_by_category_lsun),
    )?;
    if let Some(phot) = phot {
        d.set_item("l_phot", phot.l_lsun)?;
        d.set_item("photosphere_r", phot.r_rsun)?;
    }
    d.set_item("mass_conv_core", mix.mass_conv_core)?;
    d.set_item("conv_mx1_top", mix.conv_mx_q[0])?;
    d.set_item("conv_mx1_bot", mix.conv_mx_q[1])?;
    d.set_item("w_div_w_crit_avg_surf", surf_rot.w_div_w_crit)?;
    d.set_item("omega_avg_surf", surf_rot.omega)?;
    d.set_item("v_rot_avg_surf", surf_rot.v_rot_cm_s)?;
    for (key, arr, div_ln10) in [
        ("log_center_temperature", &model.ln_t[..], true),
        ("log_center_density", &model.lnd[..], true),
        ("center_omega", &model.omega[..], false),
    ] {
        let v = center_value(model, arr).map_err(to_py_err)?;
        d.set_item(key, if div_ln10 { v / LN10 } else { v })?;
    }
    d.set_item("log_dt", safe_log10(model.dt / SECYER))?;
    d.set_item("log_l", safe_log10(model.surface_l_lsun()))?;
    d.set_item("log_teff", safe_log10(model.teff))?;
    d.set_item("log_r", safe_log10(model.surface_r_rsun()))?;

    let total_j: f64 = if model.controls.rotation_flag {
        model
            .dm_bar
            .iter()
            .take(nz)
            .zip(model.j_rot.iter().take(nz))
            .map(|(&dm, &j)| dm * j)
            .sum()
    } else {
        0.0
    };
    d.set_item("total_angular_momentum", total_j)?;
    d.set_item(
        "total_angular_momentum_old",
        eval_total_angular_momentum_old(model),
    )?;

    set_star_isotope_report_scalars(py, d, model)
}

fn set_star_isotope_report_scalars(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    let net_iso = PyDict::new(py);
    let mut has_h1 = false;
    let mut has_he3 = false;
    let mut has_he4 = false;
    for (j, name) in model.iso_names.iter().enumerate() {
        let iso_lower = name.to_ascii_lowercase();
        let slot_1based = j + 1;
        match iso_lower.as_str() {
            "h1" => has_h1 = true,
            "he3" => has_he3 = true,
            "he4" => has_he4 = true,
            _ => {}
        }
        net_iso.set_item(&iso_lower, slot_1based)?;
        d.set_item(format!("net_iso_{iso_lower}"), slot_1based)?;
        if nz > 0 {
            d.set_item(
                format!("surface_{iso_lower}"),
                surface_avg_x_slot(model, Some(j)),
            )?;
        }
    }
    if nz > 0 {
        // Upstream `get_star_report_data` sets `surface_h1`, `surface_he3`,
        // and `surface_he4` unconditionally via `surface_avg_x` (returning
        // `0.0` when absent from net; `star/private/report.f90:260-264`).
        if !has_h1 {
            d.set_item("net_iso_h1", 0_usize)?;
            d.set_item("surface_h1", surface_avg_x_slot(model, None))?;
        }
        if !has_he3 {
            d.set_item("surface_he3", surface_avg_x_slot(model, None))?;
        }
        if !has_he4 {
            d.set_item("surface_he4", surface_avg_x_slot(model, None))?;
        }
    }
    d.set_item("net_iso", net_iso)?;
    Ok(())
}

fn set_star_eos_frac_arrays(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    if nz == 0 || model.eos_res.len() < nz {
        return Ok(());
    }
    let mut opal = Vec::with_capacity(nz);
    let mut helm = Vec::with_capacity(nz);
    let mut skye = Vec::with_capacity(nz);
    let mut pc = Vec::with_capacity(nz);
    let mut free_eos = Vec::with_capacity(nz);
    let mut cms = Vec::with_capacity(nz);
    let mut ideal = Vec::with_capacity(nz);
    for row in &model.eos_res[..nz] {
        opal.push(row[I_FRAC_OPAL_SCVH]);
        helm.push(row[I_FRAC_HELM]);
        skye.push(row[I_FRAC_SKYE]);
        pc.push(row[I_FRAC_PC]);
        free_eos.push(row[I_FRAC_FREE_EOS]);
        cms.push(row[I_FRAC_CMS]);
        ideal.push(row[I_FRAC_IDEAL]);
    }
    d.set_item("eos_frac_opal_scvh", PyArray1::from_vec(py, opal))?;
    d.set_item("eos_frac_helm", PyArray1::from_vec(py, helm))?;
    d.set_item("eos_frac_skye", PyArray1::from_vec(py, skye))?;
    d.set_item("eos_frac_pc", PyArray1::from_vec(py, pc))?;
    d.set_item("eos_frac_free_eos", PyArray1::from_vec(py, free_eos))?;
    d.set_item("eos_frac_cms", PyArray1::from_vec(py, cms))?;
    d.set_item("eos_frac_ideal", PyArray1::from_vec(py, ideal))?;
    Ok(())
}

fn set_star_species_arrays(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    let ns = model.species;
    if nz == 0
        || ns == 0
        || model.xa.len() < nz * ns
        || model.iso_names.len() < ns
    {
        return Ok(());
    }
    let mut cols: Vec<Vec<f64>> =
        (0..ns).map(|_| Vec::with_capacity(nz)).collect();
    for k in 0..nz {
        let row = &model.xa[k * ns..(k + 1) * ns];
        for (col, &val) in cols.iter_mut().zip(row.iter()) {
            col.push(val);
        }
    }
    for (name, col) in model.iso_names.iter().take(ns).zip(cols) {
        let key = format!("xa_{}", name.to_ascii_lowercase());
        d.set_item(key, PyArray1::from_vec(py, col))?;
    }
    d.set_item(
        "xa",
        PyArray1::from_slice(py, &model.xa[..nz * ns]).reshape([nz, ns])?,
    )?;
    Ok(())
}

fn set_star_f64_prefix(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    nz: usize,
    key: &str,
    slice: &[f64],
) -> PyResult<()> {
    if slice.len() >= nz {
        d.set_item(key, PyArray1::from_slice(py, &slice[..nz]))?;
    }
    Ok(())
}

fn set_star_energy_and_start_arrays(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    set_star_f64_prefix(py, d, nz, "energy_start", &model.energy_start)?;
    set_star_f64_prefix(py, d, nz, "cv", &model.cv)?;
    set_star_f64_prefix(py, d, nz, "cv_start", &model.aux.cv_start)?;
    set_star_f64_prefix(
        py,
        d,
        nz,
        "de_drho_start",
        &model.aux.de_drho_start,
    )?;
    set_star_f64_prefix(py, d, nz, "ergs_error", &model.aux.ergs_error)?;
    set_star_f64_prefix(py, d, nz, "dvdt_drag", &model.aux.dvdt_drag)?;
    set_star_f64_prefix(
        py,
        d,
        nz,
        "fdotv_drag_energy",
        &model.aux.fdotv_drag_energy,
    )?;
    set_star_f64_prefix(py, d, nz, "lnt_start", &model.ln_t_start)?;
    if model.ln_t_start.len() >= nz {
        let t_start: Vec<f64> = model.ln_t_start[..nz]
            .iter()
            .map(|&v| spyres_math::exp(v))
            .collect();
        d.set_item("t_start", PyArray1::from_vec(py, t_start))?;
    }
    if model.lnd_start.len() >= nz {
        let rho_start: Vec<f64> = model.lnd_start[..nz]
            .iter()
            .map(|&v| spyres_math::exp(v))
            .collect();
        d.set_item("rho_start", PyArray1::from_vec(py, rho_start))?;
    }
    // Upstream reads `s% dxh_lnT(k) = s% solver_dx(i_lnT, k)` and
    // `s% dxh_lnd(k) = s% solver_dx(i_lnd, k)`
    // (`star/private/solver_support.f90:1142, 1328`, zeroed in `unpack_xh`
    // at `star/private/hydro_vars.f90:301, 307`); reconstructing
    // `ln_t - ln_t_start` / `lnd - lnd_start` drops the low bits of
    // `solver_dx` (`crates/spyres-star/src/solver_support.rs:375, 506`).
    set_star_f64_prefix(py, d, nz, "dxh_lnt", &model.aux.dxh_lnt)?;
    set_star_f64_prefix(py, d, nz, "dxh_lnd", &model.aux.dxh_lnd)?;
    if model.eos_res.len() >= nz {
        let de_drho: Vec<f64> = model.eos_res[..nz]
            .iter()
            .map(|row| row[I_DE_DRHO])
            .collect();
        d.set_item("de_drho", PyArray1::from_vec(py, de_drho))?;
    }
    Ok(())
}

fn set_star_aux_radial_arrays(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    let set_f64_or_zeros = |key: &str, slice: &[f64]| -> PyResult<()> {
        if slice.len() >= nz {
            d.set_item(key, PyArray1::from_slice(py, &slice[..nz]))?;
        } else {
            d.set_item(key, PyArray1::from_vec(py, vec![0.0_f64; nz]))?;
        }
        Ok(())
    };
    set_f64_or_zeros("alpha_mlt", &model.aux.mixing.alpha_mlt)?;
    if model.aux.burn_num_iters.len() >= nz {
        let iters: Vec<i64> = model.aux.burn_num_iters[..nz]
            .iter()
            .map(|&n| n as i64)
            .collect();
        d.set_item("burn_num_iters", PyArray1::from_vec(py, iters))?;
    } else {
        d.set_item("burn_num_iters", PyArray1::from_vec(py, vec![0_i64; nz]))?;
    }
    set_f64_or_zeros("d_es", &model.aux.rotmix.d_es)?;
    set_f64_or_zeros("d_st", &model.aux.rotmix.d_st)?;
    set_f64_or_zeros("nu_st", &model.aux.rotmix.nu_st)?;
    set_f64_or_zeros("e_field", &model.aux.e_field)?;
    set_f64_or_zeros(
        "g_field_element_diffusion",
        &model.aux.g_field_element_diffusion,
    )?;
    if model.aux.eps_nuc_categories.len() >= nz {
        let mut eps_pp = Vec::with_capacity(nz);
        let mut eps_cno = Vec::with_capacity(nz);
        let mut eps_3alf = Vec::with_capacity(nz);
        for row in &model.aux.eps_nuc_categories[..nz] {
            eps_pp.push(row[CATEGORY_PP]);
            eps_cno.push(row[CATEGORY_CNO]);
            eps_3alf.push(row[CATEGORY_3ALF]);
        }
        d.set_item("eps_nuc_ipp", PyArray1::from_vec(py, eps_pp))?;
        d.set_item("eps_nuc_icno", PyArray1::from_vec(py, eps_cno))?;
        d.set_item("eps_nuc_i3alf", PyArray1::from_vec(py, eps_3alf))?;
    }
    Ok(())
}

fn set_star_radial_arrays(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    let set_f64 = |key: &str, slice: &[f64]| -> PyResult<()> {
        if slice.len() >= nz {
            d.set_item(key, PyArray1::from_slice(py, &slice[..nz]))?;
        }
        Ok(())
    };
    set_f64("r", &model.r)?;
    set_f64("m", &model.m)?;
    // `s% X` (`star/private/micro.f90:322`, `basic_composition_info`).
    set_f64("x", &model.xh_mass)?;
    // `s% Y` (`star/private/micro.f90:322`).
    set_f64("y", &model.yhe_mass)?;
    set_f64("q", &model.q)?;
    set_f64("dq", &model.dq)?;
    set_f64("dm", &model.dm)?;
    set_f64("dm_bar", &model.dm_bar)?;
    set_f64("t", &model.t)?;
    set_f64("rho", &model.rho)?;
    set_f64("lnd", &model.lnd)?;
    set_f64("lnt", &model.ln_t)?;
    set_f64("peos", &model.peos)?;
    set_f64("ln_peos", &model.ln_peos)?;
    set_f64("pgas", &model.pgas)?;
    set_f64("prad", &model.prad)?;
    set_f64("energy", &model.energy)?;
    set_f64("entropy", &model.entropy)?;
    set_f64("cp", &model.cp)?;
    set_f64("csound", &model.csound)?;
    set_f64("gamma1", &model.gamma1)?;
    set_f64("grada", &model.grada)?;
    set_f64("gradr", &model.gradr)?;
    set_f64("gradt", &model.gradt)?;
    set_f64("abar", &model.abar)?;
    set_f64("zbar", &model.zbar)?;
    set_f64("mu", &model.mu)?;
    set_f64("opacity", &model.opacity)?;
    set_f64("d_opacity_dlnd", &model.d_opacity_dlnd)?;
    set_f64("d_opacity_dlnt", &model.d_opacity_dlnt)?;
    set_f64("tau", &model.tau)?;
    set_f64("v", &model.v)?;
    set_f64("u", &model.u)?;
    set_f64("l", &model.lum)?;
    // `s% xh(s% i_u, :)`, which upstream hooks read beside `s% u`.
    if let Some(i_u) = model.layout.i_u {
        let nvar = model.layout.nvar_hydro;
        if model.xh.len() >= nz * nvar {
            let col: Vec<f64> = (0..nz).map(|k| model.xh[k * nvar + i_u]).collect();
            d.set_item("xh_u", PyArray1::from_slice(py, &col))?;
        }
    }
    set_f64("cgrav", &model.cgrav)?;
    set_f64("grav", &model.grav)?;
    set_f64("omega", &model.omega)?;
    set_f64("j_rot", &model.j_rot)?;
    set_f64("d_mix", &model.d_mix)?;
    set_f64(
        "adjust_mlt_gradt_fraction",
        &model.aux.mixing.adjust_mlt_gradt_fraction,
    )?;
    set_f64("conv_vel", &model.conv_vel)?;
    set_f64("mlt_vc", &model.mlt_vc)?;
    set_f64("eps_nuc", &model.eps_nuc)?;
    set_f64("non_nuc_neu", &model.non_nuc_neu)?;
    set_f64(
        "brunt_n2_composition_term",
        &model.aux.brunt_n2_composition_term,
    )?;
    set_f64("w_div_w_crit_roche", &model.aux.w_div_wc)?;

    if model.eps_nuc.len() >= nz && model.non_nuc_neu.len() >= nz {
        let net_nuc: Vec<f64> = (0..nz)
            .map(|k| signed_log(model.eps_nuc[k] - model.non_nuc_neu[k]))
            .collect();
        d.set_item("net_nuclear_energy", PyArray1::from_vec(py, net_nuc))?;
    }
    if model.mixing_type.len() >= nz {
        let mix_codes: Vec<i32> = model.mixing_type[..nz]
            .iter()
            .map(|&mt| mt as i32)
            .collect();
        d.set_item("mixing_type", PyArray1::from_vec(py, mix_codes))?;
    }
    set_star_aux_radial_arrays(py, d, model)?;
    set_star_energy_and_start_arrays(py, d, model)?;
    set_star_eos_frac_arrays(py, d, model)?;
    set_star_species_arrays(py, d, model)?;
    Ok(())
}

/// Evaluates `need_to_save_profiles_now` matching upstream `do_one_check_model`
/// (`star/private/do_one_utils.f90:1524-1535`), which clears at `finish_step`
/// (`star/private/evolve.f90:2318-2366`) after `extras_finish_step`
/// (`star/job/run_star_support.f90:733-744`).
fn eval_need_to_save_profiles_now(
    model: &StarModel,
    in_post_solve_checks: bool,
) -> bool {
    if !in_post_solve_checks || !model.controls.output.write_profiles_flag {
        return false;
    }
    let o = &model.controls.output;
    let mnum = model.model_number;
    let is_terminating = model.aux.step_hist.termination_code.is_some();
    let is_first_step = model.doing_first_model_of_run;
    let match_prof_model =
        o.profile_model >= 0 && (mnum as isize) == o.profile_model;
    is_terminating
        || match_prof_model
        || (o.profile_interval > 0
            && (is_first_step || mnum.is_multiple_of(o.profile_interval)))
}

/// Step state and controls an extras routine reads between `star_lib`
/// calls: energy accounting, the implicit-wind flag, the solver iteration,
/// `max_center_cell_dq` and the `&star_job` rotation-relax settings.
fn set_star_step_scalars(
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    d.set_item(
        "cumulative_extra_heating",
        model.aux.step_hist.cumulative_extra_heating,
    )?;
    d.set_item(
        "was_in_implicit_wind_limit",
        model.aux.step_hist.was_in_implicit_wind_limit,
    )?;
    d.set_item("solver_iter", model.aux.solver_iter)?;
    d.set_item(
        "max_center_cell_dq",
        model.controls.mix_wind.max_center_cell_dq,
    )?;
    d.set_item("change_rotation_flag", model.job.change_rotation_flag)?;
    d.set_item("new_rotation_flag", model.job.new_rotation_flag)?;
    d.set_item(
        "new_omega_div_omega_crit",
        model.job.new_omega_div_omega_crit,
    )?;
    d.set_item(
        "num_steps_to_relax_rotation",
        model.job.num_steps_to_relax_rotation,
    )?;
    Ok(())
}

fn build_star_snapshot<'py>(
    py: Python<'py>,
    model: &StarModel,
    case_dir: &str,
    include_history: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let surface_l = model.surface_l_lsun();
    d.set_item("model_number", model.model_number)?;
    d.set_item("star_age", model.star_age)?;
    d.set_item("star_age_old", model.star_age_old)?;
    d.set_item("time", model.time_sec)?;
    d.set_item("dt", model.dt)?;
    d.set_item("dt_next", model.dt_next)?;
    d.set_item("mstar", model.mstar)?;
    d.set_item("m_center", model.m_center)?;
    d.set_item("xmstar", model.xmstar)?;
    d.set_item("l_center", model.l_center)?;
    d.set_item("num_conv_boundaries", model.aux.mixing.conv_bdy_loc.len())?;
    d.set_item(
        "conv_bdy_loc",
        PyList::new(py, &model.aux.mixing.conv_bdy_loc)?,
    )?;
    d.set_item(
        "top_conv_bdy",
        PyList::new(py, &model.aux.mixing.top_conv_bdy)?,
    )?;
    d.set_item("generations", model.generations)?;
    d.set_item("num_retries", model.num_retries)?;
    d.set_item(
        "num_rotation_solver_steps",
        model.aux.step_hist.num_rotation_solver_steps,
    )?;
    d.set_item("star_mass", model.mstar / M_SUN)?;
    d.set_item("mstar_dot", model.mstar_dot)?;
    d.set_item("mstar_dot_old", model.aux.step_hist.mstar_dot_old)?;
    d.set_item("star_mdot", model.mstar_dot / (M_SUN / SECYER))?;
    d.set_item("teff", model.teff)?;
    d.set_item("surface_l_lsun", surface_l)?;
    d.set_item("log_surface_luminosity", safe_log10(surface_l))?;
    d.set_item("surface_r_rsun", model.surface_r_rsun())?;
    d.set_item("total_energy", model.aux.total_energy)?;
    d.set_item("total_energy_end", model.aux.step_hist.total_energy_end)?;
    d.set_item("cumulative_energy_error", model.aux.cumulative_energy_error)?;
    set_star_step_scalars(&d, model)?;
    d.set_item("nz", model.nz)?;
    d.set_item("species", model.species)?;
    d.set_item("case_dir", case_dir)?;
    set_star_control_scalars(&d, model)?;
    set_user_controls(&d, &model.controls)?;
    set_star_center_and_rti_scalars(&d, model)?;
    d.set_item("need_to_save_profiles_now", false)?;
    if model.controls.rsp_flag {
        d.set_item("rsp_num_periods", model.aux.rsp.num_periods)?;
        d.set_item("rsp_period", model.aux.rsp.period)?;
        d.set_item("rsp_period_lin", model.aux.rsp.period_lin)?;
        d.set_item("rsp_grekm", model.aux.rsp.grekm)?;
        d.set_item("rsp_grekm_avg_abs", model.aux.rsp.grekm_avg_abs)?;
        d.set_item("rsp_delta_r", model.aux.rsp.delta_r)?;
        d.set_item("rsp_delta_mag", model.aux.rsp.delta_mag)?;
        d.set_item(
            "rsp_lina_periods",
            PyList::new(py, model.aux.rsp.lina_periods)?,
        )?;
        d.set_item(
            "rsp_lina_growth_rates",
            PyList::new(py, model.aux.rsp.lina_growth_rates)?,
        )?;
        d.set_item("rsp_mass", model.controls.rsp_mass)?;
        d.set_item("rsp_l", model.controls.rsp_l)?;
        d.set_item("rsp_teff", model.controls.rsp_teff)?;
        d.set_item("rsp_nmodes", model.controls.rsp.nmodes)?;
    }
    if !model.controls.rsp_flag || include_history {
        set_star_report_scalars(py, &d, model)?;
        set_star_radial_arrays(py, &d, model)?;
    }
    if model.controls.use_other_wind && model.nz > 0 {
        if let Some(x) = surface_iso_frac(model, "h1") {
            d.set_item("surface_h1", x)?;
        }
        if let Some(y) = surface_iso_frac(model, "he4") {
            d.set_item("surface_he4", y)?;
        }
    }
    Ok(d)
}

/// Centre boundary, shock, `RTI` and EOS-limit scalars that a
/// `run_star_extras` reads from `star_info`: `s% v_center`, `s% R_center`,
/// `s% center_R_lower_limit` (upstream default `-1`,
/// `star/defaults/controls.defaults:1784`, when the inlist leaves it unset),
/// `s% shock_mass` in $M_\odot$ (`get_shock_info`,
/// `star/private/star_utils.f90:1328-1485`, which `do_report` calls before
/// `extras_finish_step`), `s% RTI_flag`, `s% RTI_C`,
/// `s% total_mass_for_inject_extra_ergs_sec`,
/// `s% eos_rq% logRho_min_OPAL_SCVH_limit` and the 1-based `s% i_lnd`.
fn set_star_center_and_rti_scalars(
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let c = &model.controls;
    d.set_item("v_center", model.v_center)?;
    d.set_item("r_center", model.r_center)?;
    d.set_item(
        "center_r_lower_limit",
        c.center_r_lower_limit.unwrap_or(-1.0),
    )?;
    d.set_item("shock_mass", eval_shock_info(model).mass_msun)?;
    d.set_item("rti_flag", c.rti_flag)?;
    d.set_item("rti_c", c.rti_c)?;
    d.set_item(
        "total_mass_for_inject_extra_ergs_sec",
        c.mix_wind.total_mass_for_inject_extra_ergs_sec,
    )?;
    d.set_item(
        "logrho_min_opal_scvh_limit",
        model.eos_config.opal_scvh.log_rho_min_opal_scvh_limit,
    )?;
    d.set_item("i_lnd", model.layout.i_lnd + 1)?;
    Ok(())
}

fn copy_prefix_slice<T: Clone>(dst: &mut [T], src: &[T]) {
    let n = src.len().min(dst.len());
    dst[..n].clone_from_slice(&src[..n]);
}

fn apply_user_ctrl_update(
    model: &mut StarModel,
    key: &str,
    val: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    match key {
        "x_ctrl" => {
            let xs: Vec<f64> = val.extract()?;
            copy_prefix_slice(&mut model.controls.x_ctrl, &xs);
        }
        "x_integer_ctrl" => {
            let xs: Vec<i64> = val.extract()?;
            copy_prefix_slice(&mut model.controls.x_integer_ctrl, &xs);
        }
        "x_logical_ctrl" => {
            let xs: Vec<bool> = val.extract()?;
            copy_prefix_slice(&mut model.controls.x_logical_ctrl, &xs);
        }
        "x_character_ctrl" => {
            let xs: Vec<String> = val.extract()?;
            copy_prefix_slice(&mut model.controls.x_character_ctrl, &xs);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn apply_overshoot_slot_0_update(
    model: &mut StarModel,
    val: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let sub = val.cast::<PyDict>().map_err(|_| {
        PyValueError::new_err("overshoot_slot_0 update must be a dict")
    })?;
    let slot = &mut model.controls.mix_wind.overshoot_sets[0];
    for (sub_k, sub_v) in sub.iter() {
        let field_name: String = sub_k.extract()?;
        match field_name.as_str() {
            "scheme" => slot.scheme = sub_v.extract::<String>()?,
            "zone_type" => slot.zone_type = sub_v.extract::<String>()?,
            "zone_loc" => slot.zone_loc = sub_v.extract::<String>()?,
            "bdy_loc" => slot.bdy_loc = sub_v.extract::<String>()?,
            "f" => slot.f = sub_v.extract::<f64>()?,
            "f0" => slot.f0 = sub_v.extract::<f64>()?,
            "d0" => slot.d0 = sub_v.extract::<f64>()?,
            "delta0" => slot.delta0 = sub_v.extract::<f64>()?,
            bad => {
                return Err(PyValueError::new_err(format!(
                    "unsupported overshoot_slot_0 field '{bad}'"
                )));
            }
        }
    }
    Ok(())
}

fn apply_star_job_or_overshoot_update(
    model: &mut StarModel,
    key: &str,
    val: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    match key {
        "dt" => model.dt = val.extract::<f64>()?,
        "timestep_hold" => {
            model.aux.step_hist.timestep_hold = val.extract::<usize>()?;
        }
        "max_years_for_timestep" => {
            model.controls.max_years_for_timestep = val.extract::<f64>()?;
        }
        "job_new_mass" => model.job.new_mass = val.extract::<f64>()?,
        "job_relax_initial_mass" => {
            model.job.relax_initial_mass = val.extract::<bool>()?;
        }
        "job_set_uniform_initial_composition" => {
            model.job.set_uniform_initial_composition =
                val.extract::<bool>()?;
        }
        "job_initial_h1" => model.job.initial_h1 = val.extract::<f64>()?,
        "job_initial_h2" => model.job.initial_h2 = val.extract::<f64>()?,
        "job_initial_he3" => model.job.initial_he3 = val.extract::<f64>()?,
        "job_initial_he4" => model.job.initial_he4 = val.extract::<f64>()?,
        "overshoot_slot_0" => apply_overshoot_slot_0_update(model, val)?,
        _ => return Ok(false),
    }
    Ok(true)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn apply_star_updates(
    model: &mut StarModel,
    updates: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let mut center_changed = false;
    let mut v_flag_changed = false;
    // Apply `v_flag` first so velocity layout updates match upstream
    // (`star_set_v_flag` before scalar edits in `extras_start_step`).
    if let Some(val) = updates.get_item("v_flag")? {
        let flag = val.extract::<bool>()?;
        if model.controls.v_flag != flag {
            model
                .set_v_flag(flag)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            v_flag_changed = true;
        }
    }
    for (key_obj, val) in updates.iter() {
        let key: String = key_obj.extract()?;
        if apply_user_ctrl_update(model, &key, &val)?
            || apply_star_job_or_overshoot_update(model, &key, &val)?
        {
            continue;
        }
        match key.as_str() {
            "dt_next" => model.dt_next = val.extract::<f64>()?,
            "atm_t_tau_relation" => {
                let raw: String = val.extract()?;
                model.controls.atm_t_tau_relation =
                    parse_atm_t_tau_relation(&raw)?;
            }
            "atm_t_tau_opacity" => {
                let raw: String = val.extract()?;
                model.controls.atm_t_tau_opacity =
                    parse_atm_t_tau_opacity(&raw)?;
            }
            "use_other_timestep_limit" => {
                model.controls.ts_stop.use_other_timestep_limit =
                    val.extract::<bool>()?;
            }
            "use_other_mesh_delta_coeff_factor" => {
                model.controls.mix_wind.use_other_mesh_delta_coeff_factor =
                    val.extract::<bool>()?;
            }
            "use_other_mesh_functions" => {
                model.controls.mix_wind.use_other_mesh_functions =
                    val.extract::<bool>()?;
            }
            "use_other_overshooting_scheme" => {
                model.controls.use_other_overshooting_scheme =
                    val.extract::<bool>()?;
            }
            "use_other_kap" => {
                model.controls.use_other_kap = val.extract::<bool>()?;
            }
            "use_other_screening" => {
                model.controls.use_other_screening = val.extract::<bool>()?;
            }
            "use_other_surface_pt" => {
                model.controls.use_other_surface_pt = val.extract::<bool>()?;
            }
            "use_other_alpha_mlt" => {
                model.controls.use_other_alpha_mlt = val.extract::<bool>()?;
            }
            "use_other_before_struct_burn_mix" => {
                model.controls.use_other_before_struct_burn_mix =
                    val.extract::<bool>()?;
            }
            "use_other_wind" => {
                model.controls.use_other_wind = val.extract::<bool>()?;
            }
            "use_fixed_vsurf_outer_bc" => {
                model.controls.use_fixed_vsurf_outer_bc = val.extract::<bool>()?;
            }
            "use_momentum_outer_bc" => {
                model.controls.use_momentum_outer_bc = val.extract::<bool>()?;
            }
            "fixed_vsurf" => model.controls.fixed_vsurf = val.extract::<f64>()?,
            "profile_interval" => {
                model.controls.output.profile_interval = val.extract()?;
            }
            "photo_interval" => {
                model.controls.output.photo_interval = val.extract()?;
            }
            "max_center_cell_dq" => {
                model.controls.mix_wind.max_center_cell_dq =
                    val.extract::<f64>()?;
            }
            "delta_lgl_nuc_limit" => {
                model.controls.ts_stop.delta_lgl_nuc_limit =
                    val.extract::<f64>()?;
            }
            "delta_lgl_nuc_hard_limit" => {
                model.controls.ts_stop.delta_lgl_nuc_hard_limit =
                    val.extract::<f64>()?;
            }
            "delta_lgl_power_photo_limit" => {
                model.controls.ts_stop.delta_lgl_power_photo_limit =
                    val.extract::<f64>()?;
            }
            "delta_lgl_power_photo_hard_limit" => {
                model.controls.ts_stop.delta_lgl_power_photo_hard_limit =
                    val.extract::<f64>()?;
            }
            "delta_lgrho_cntr_hard_limit" => {
                model.controls.ts_stop.delta_lgrho_cntr_hard_limit =
                    val.extract::<f64>()?;
            }
            "cumulative_energy_error" => {
                model.aux.cumulative_energy_error = val.extract::<f64>()?;
            }
            "cumulative_extra_heating" => {
                model.aux.step_hist.cumulative_extra_heating = val.extract::<f64>()?;
            }
            "was_in_implicit_wind_limit" => {
                model.aux.step_hist.was_in_implicit_wind_limit =
                    val.extract::<bool>()?;
            }
            "generations" => model.generations = val.extract()?,
            "xh_u" => apply_xh_u_update(model, &val)?,
            "reimers_scaling_factor" => {
                model.controls.reimers_scaling_factor = val.extract::<f64>()?;
            }
            "blocker_scaling_factor" => {
                model.controls.blocker_scaling_factor = val.extract::<f64>()?;
            }
            "do_element_diffusion" => {
                model.controls.do_element_diffusion = val.extract::<bool>()?;
            }
            "mass_change" => model.controls.mass_change = val.extract::<f64>()?,
            "mixing_length_alpha" => {
                model.controls.mixing_length_alpha = val.extract::<f64>()?;
            }
            "alpha_mlt" => {
                apply_alpha_mlt_py_value(model, &val, "alpha_mlt", false)?;
            }
            "tau_factor" => {
                model.controls.tau_factor = val.extract::<f64>()?;
            }
            "max_timestep" => {
                model.controls.ts_stop.max_timestep = val.extract::<f64>()?;
            }
            "delta_lgl_limit" => {
                model.controls.ts_stop.delta_lgl_limit = val.extract::<f64>()?;
            }
            "delta_lgl_hard_limit" => {
                model.controls.ts_stop.delta_lgl_hard_limit =
                    val.extract::<f64>()?;
            }
            "v_center" => model.v_center = val.extract::<f64>()?,
            // `s% xa(1:species,1:nz)` rewritten by a `run_star_extras`
            // routine (`ccsn_IIp`'s `set_nico_mass` and
            // `smooth_xa_by_boxcar_mass`); `do_boxcar_mixing` sets
            // `need_to_setvars` (`star/private/star_utils.f90:2025`).
            // Upstream's `set_nico_mass` alone does not; setting it here for
            // both is harmless, as `do_step_part1` sets it at the start of
            // every step anyway (`star/private/evolve.f90:319`).
            "xa" => {
                let rows: Vec<Vec<f64>> = val.extract()?;
                let (nz, ns) = (model.nz, model.species);
                if rows.len() != nz || rows.iter().any(|r| r.len() != ns) {
                    return Err(PyValueError::new_err(format!(
                        "xa update must be (nz, species) = ({nz}, {ns})"
                    )));
                }
                for (k, row) in rows.iter().enumerate() {
                    model.xa[k * ns..(k + 1) * ns].copy_from_slice(row);
                }
                model.aux.need_to_setvars = true;
            }
            "rti_c" => model.controls.rti_c = val.extract::<f64>()?,
            "rti_log_max_boost" => {
                model.controls.rti_log_max_boost = val.extract::<f64>()?;
            }
            "rti_m_full_boost" => {
                model.controls.rti_m_full_boost = val.extract::<f64>()?;
            }
            "rti_m_no_boost" => {
                model.controls.rti_m_no_boost = val.extract::<f64>()?;
            }
            "dedt_rti_diffusion_factor" => {
                model.controls.dedt_rti_diffusion_factor =
                    val.extract::<f64>()?;
            }
            "composition_rti_diffusion_factor" => {
                model.controls.composition_rti_diffusion_factor =
                    val.extract::<f64>()?;
            }
            "initial_mass" => {
                model.controls.initial_mass = val.extract::<f64>()?;
            }
            "log_l_upper_limit" => {
                model.controls.log_l_upper_limit =
                    val.extract::<Option<f64>>()?;
            }
            "teff_lower_limit" => {
                model.controls.teff_lower_limit =
                    val.extract::<Option<f64>>()?;
            }
            "accreted_material_j" => {
                model.controls.mix_wind.accreted_material_j =
                    val.extract::<f64>()?;
            }
            "mstar_dot" => model.mstar_dot = val.extract::<f64>()?,
            "v_flag" => {}
            "m_center" => {
                model.m_center = val.extract::<f64>()?;
                center_changed = true;
            }
            "xmstar" => {
                model.xmstar = val.extract::<f64>()?;
                center_changed = true;
            }
            "l_center" => {
                model.l_center = val.extract::<f64>()?;
                center_changed = true;
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported star extras update key '{other}'"
                )));
            }
        }
    }
    if center_changed || v_flag_changed {
        model.aux.need_to_setvars = true;
    }
    Ok(())
}

/// Writes `s% xh(s% i_u, :)` and `s% u` together (the hook writes both,
/// or relies on the next `unpack_xh`; `StarModel` keeps them separately).
fn apply_xh_u_update(
    model: &mut StarModel,
    val: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let vals: Vec<f64> = val.extract()?;
    let Some(i_u) = model.layout.i_u else {
        return Err(PyValueError::new_err(
            "xh_u update needs u_flag (no i_u variable)",
        ));
    };
    let nz = model.nz;
    if vals.len() != nz {
        return Err(PyValueError::new_err(format!(
            "xh_u update has {} values for nz = {nz}",
            vals.len()
        )));
    }
    let nvar = model.layout.nvar_hydro;
    for (k, &v) in vals.iter().enumerate() {
        model.xh[k * nvar + i_u] = v;
        model.u[k] = v;
    }
    Ok(())
}

fn apply_alpha_mlt_py_value(
    model: &mut StarModel,
    val: &Bound<'_, PyAny>,
    context: &str,
    update_scalar_control: bool,
) -> PyResult<()> {
    if val.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyValueError::new_err(format!(
            "{context} expected float or float sequence, got bool"
        )));
    }
    if let Ok(alpha) = val.extract::<f64>() {
        if !alpha.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{context} received non-finite scalar alpha_mlt"
            )));
        }
        if update_scalar_control {
            model.controls.mixing_length_alpha = alpha;
        }
        model.aux.mixing.alpha_mlt.resize(model.nz, alpha);
        model.aux.mixing.alpha_mlt.fill(alpha);
        return Ok(());
    }
    let vals: Vec<f64> = val.extract()?;
    if vals.len() != model.nz {
        return Err(PyValueError::new_err(format!(
            "{context} returned {} values for nz = {}",
            vals.len(),
            model.nz
        )));
    }
    if !vals.iter().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "{context} returned non-finite alpha_mlt value"
        )));
    }
    model.aux.mixing.alpha_mlt = vals;
    Ok(())
}

fn extract_rsp_vec3(
    d: &Bound<'_, PyDict>,
    key: &str,
    dst: &mut [f64; 3],
) -> PyResult<()> {
    if let Some(obj) = d.get_item(key)? {
        let vals: Vec<f64> = obj.extract()?;
        for (slot, val) in dst.iter_mut().zip(vals) {
            *slot = val;
        }
    }
    Ok(())
}

fn apply_rsp_linear_analysis_result(
    d: &Bound<'_, PyDict>,
    model: &mut StarModel,
) -> PyResult<bool> {
    let handled = d
        .get_item("handled")?
        .map_or(Ok(true), |v| v.extract::<bool>())?;
    if !handled {
        return Ok(false);
    }
    if let Some(v_obj) = d.get_item("v")? {
        let v_vec: Vec<f64> = v_obj.extract()?;
        if v_vec.len() != model.nz {
            return Err(PyValueError::new_err(format!(
                "other_rsp_linear_analysis returned v len {} != nz {}",
                v_vec.len(),
                model.nz
            )));
        }
        model.v = v_vec;
        if let Some(i_v) = model.layout.i_v {
            let nv = model.layout.nvar_hydro;
            for k in 0..model.nz {
                model.xh[k * nv + i_v] = model.v[k];
            }
        }
    }
    if let Some(vc) = d.get_item("v_center")? {
        model.v_center = vc.extract::<f64>()?;
    }
    if let Some(p) = d.get_item("rsp_period")? {
        let period_sec = p.extract::<f64>()?;
        model.aux.rsp.period = period_sec;
        model.aux.rsp.period_lin = period_sec;
    }
    extract_rsp_vec3(d, "lina_periods", &mut model.aux.rsp.lina_periods)?;
    extract_rsp_vec3(
        d,
        "lina_growth_rates",
        &mut model.aux.rsp.lina_growth_rates,
    )?;
    model.aux.rsp.have_set_velocities = true;
    Ok(true)
}

const VALID_XTRA_TERMINATION_SLOTS: [&str; 9] = [
    "t_xtra1", "t_xtra2", "t_xtra3", "t_xtra4", "t_xtra5", "t_xtra6",
    "t_xtra7", "t_xtra8", "t_xtra9",
];

fn extract_optional_non_none<'py>(
    d: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(obj) = d.get_item(key)? else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    Ok(Some(obj))
}

fn extract_str_field(obj: &Bound<'_, PyAny>, key: &str) -> PyResult<String> {
    obj.extract().map_err(|e| {
        let ty = obj
            .get_type()
            .name()
            .map_or_else(|_| String::from("?"), |n| n.to_string());
        PyValueError::new_err(format!(
            "hook returned '{key}' of type {ty}; expected str: {e}"
        ))
    })
}

fn extract_xtra_termination_code(
    d: &Bound<'_, PyDict>,
    allow_xtra_slots: bool,
) -> PyResult<Option<String>> {
    if extract_optional_non_none(d, "termination_code")?.is_some() {
        return Err(PyValueError::new_err(
            "free-form 'termination_code' is unsupported; specify \
             'termination_code_slot' ('t_xtra1'..'t_xtra9') and \
             'termination_code_str' (DECISIONS #77)",
        ));
    }
    let slot_obj = extract_optional_non_none(d, "termination_code_slot")?;
    let str_obj = extract_optional_non_none(d, "termination_code_str")?;
    if !allow_xtra_slots && (slot_obj.is_some() || str_obj.is_some()) {
        return Err(PyValueError::new_err(
            "t_xtra termination_code_slot is only supported by \
             extras_start_step, extras_check_model, and extras_finish_step \
             (DECISIONS #77)",
        ));
    }
    let Some(slot_val) = slot_obj else {
        if str_obj.is_some() {
            return Err(PyValueError::new_err(
                "'termination_code_str' requires 'termination_code_slot' \
                 ('t_xtra1'..'t_xtra9')",
            ));
        }
        return Ok(None);
    };
    let slot_raw = extract_str_field(&slot_val, "termination_code_slot")?;
    let slot = slot_raw.as_str();
    if !VALID_XTRA_TERMINATION_SLOTS.contains(&slot) {
        return Err(PyValueError::new_err(format!(
            "invalid termination_code_slot '{slot}'; expected one of \
             't_xtra1'..'t_xtra9'"
        )));
    }
    let Some(str_val) = str_obj else {
        return Ok(Some(format!(
            "customize by setting termination_code_str({slot})"
        )));
    };
    let msg_raw = extract_str_field(&str_val, "termination_code_str")?;
    // Fortran `trim()` and `character(len=128)` equality strip trailing
    // blanks while preserving leading spaces (`run_star_support.f90:837-838`,
    // `run_star_support.f90:872`). Blank strings (`len_trim == 0`) are
    // rejected loudly: `star_private_def.f90:225-236` requires non-empty init
    // strings and `ExtrasDirective::Terminate("")` collides with
    // `s% termination_code == 0` in `termination_code_string_okay`
    // (`run_star_support.f90:831`, `DECISIONS #77`).
    let trimmed = msg_raw.trim_end();
    if trimmed.is_empty() {
        return Err(PyValueError::new_err(
            "hook returned empty or whitespace-only 'termination_code_str'",
        ));
    }
    Ok(Some(trimmed.to_string()))
}

/// Converts a star hook's return value into an [`ExtrasDirective`].
///
/// By default the termination code is `default_terminate_code` (the hook's
/// upstream name: `star/job/standard_run_star_extras.inc:83`
/// `t_extras_check_model`, `:228` `t_extras_finish_step`; strings at
/// `star/private/star_private_def.f90:212-213`). When `allow_xtra_slots` is
/// `true` (`extras_start_step`, `extras_check_model`, `extras_finish_step`), a
/// hook returning `"action": "terminate"` may select an upstream `t_xtra` slot
/// (`"termination_code_slot"` in `"t_xtra1".."t_xtra9"`,
/// `star_data/public/star_data_def.inc:238-246`) and optional non-empty
/// `"termination_code_str"` (`star/private/star_private_def.f90:215-223`;
/// `DECISIONS #77`), defaulting to MESA's `"customize by setting
/// termination_code_str(t_xtraN)"`. Trailing whitespace is stripped and blank
/// strings are rejected (`star/job/run_star_support.f90:831-842,872`). A
/// message supplied via `"message"` or `("terminate", msg)` remains diagnostic
/// only and goes to stderr.
/// Key of a star directive result dict that asks the adapter to run
/// `star_remove_surface_at_cell_k` with that 1-based cell.
const SURFACE_CUT_KEY: &str = "remove_surface_at_cell_k";

/// Reads a `star_remove_surface_at_cell_k` request from a star hook result.
///
/// A hook asks for the removal by returning a dict with
/// `"remove_surface_at_cell_k": k`, the 1-based cell that upstream passes to
/// `star_remove_surface_at_cell_k(id, k, ierr)`. Upstream returns without
/// removing anything when `k <= 1` (`star/private/remove_shells.f90:738`),
/// so such a request reads as no request. Only `extras_finish_step`
/// requests are executed, so the key from any other hook is an error rather
/// than ignored (`DECISIONS #87`).
///
/// # Errors
/// Returns [`PyValueError`] when the key comes from a hook other than
/// `extras_finish_step`, or its value is not an integer.
fn extract_surface_cut_request(
    res: &Bound<'_, PyAny>,
    method: &str,
) -> PyResult<Option<usize>> {
    let Ok(d) = res.cast::<PyDict>() else {
        return Ok(None);
    };
    let Some(val) = d.get_item(SURFACE_CUT_KEY)? else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if method != "extras_finish_step" {
        return Err(PyValueError::new_err(format!(
            "'{SURFACE_CUT_KEY}' is only executed from extras_finish_step, \
             got it from {method}"
        )));
    }
    if val.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyValueError::new_err(format!(
            "'{SURFACE_CUT_KEY}' must be a 1-based cell index, got a bool"
        )));
    }
    let k: i64 = val.extract().map_err(|_| {
        PyValueError::new_err(format!(
            "'{SURFACE_CUT_KEY}' must be an integer cell index"
        ))
    })?;
    // `if (k <= 1) return` (`remove_shells.f90:738`).
    if k <= 1 {
        return Ok(None);
    }
    usize::try_from(k).map(Some).map_err(|_| {
        PyValueError::new_err(format!(
            "'{SURFACE_CUT_KEY}' = {k} does not fit a cell index"
        ))
    })
}

/// Directive of an `extras_finish_step` whose surface cut at the 1-based
/// cell `k_remove` returned `result` (`DECISIONS #87`).
///
/// An upstream `extras_finish_step` returns `terminate` when
/// `star_remove_surface_at_cell_k` sets `ierr`, so a failed cut ends the run
/// as any `extras_finish_step` terminate does, after the step's history row
/// (`star/job/run_star_support.f90:733-744`). A path that is not ported or has no
/// defined upstream behaviour ([`StarError::InvalidInput`], `#147`,
/// `DECISIONS #43`) stays an explicit error.
fn surface_cut_directive(
    dir: ExtrasDirective,
    k_remove: usize,
    result: Result<(), StarError>,
) -> ExtrasDirective {
    match result {
        Ok(()) => dir,
        Err(e @ StarError::InvalidInput(_)) => ExtrasDirective::Error(format!(
            "extras_finish_step: star_remove_surface_at_cell_k at cell \
             {k_remove}: {e}"
        )),
        Err(e) => {
            eprintln!(
                "failed in star_remove_surface_at_cell_k {k_remove}: {e}"
            );
            match dir {
                ExtrasDirective::Terminate(code) => {
                    ExtrasDirective::Terminate(code)
                }
                _ => ExtrasDirective::Terminate(String::from(
                    "extras_finish_step",
                )),
            }
        }
    }
}

fn parse_star_directive(
    res: &Bound<'_, PyAny>,
    default_terminate_code: &str,
    allow_xtra_slots: bool,
    model: &mut StarModel,
) -> PyResult<ExtrasDirective> {
    if res.is_none() {
        return Ok(ExtrasDirective::KeepGoing);
    }
    let mut dict_msg: Option<String> = None;
    let mut custom_code: Option<String> = None;
    let directive_str: String = if let Ok(tup) = res.cast::<PyTuple>() {
        if tup.len() != 2 {
            return Err(PyValueError::new_err(
                "expected 2-tuple from star extras hook",
            ));
        }
        let second = tup.get_item(1)?;
        if let Ok(updates) = second.cast::<PyDict>() {
            apply_star_updates(model, updates)?;
            tup.get_item(0)?.extract::<String>()?
        } else {
            let first: String = tup.get_item(0)?.extract()?;
            let msg: String = second.extract()?;
            match first.as_str() {
                "terminate" => dict_msg = Some(msg),
                "error" => return Ok(ExtrasDirective::Error(msg)),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported star directive tuple tag '{first}' \
                         from {default_terminate_code}"
                    )));
                }
            }
            first
        }
    } else if let Ok(d) = res.cast::<PyDict>() {
        custom_code = extract_xtra_termination_code(d, allow_xtra_slots)?;
        let act_str = if let Some(act) = d.get_item("action")? {
            act.extract::<String>()?
        } else {
            String::from("keep_going")
        };
        if custom_code.is_some() && act_str != "terminate" {
            return Err(PyValueError::new_err(format!(
                "'termination_code_slot' is only valid when \
                 action == 'terminate', got '{act_str}'"
            )));
        }
        if let Some(updates) = d.get_item("updates")? {
            if let Ok(udict) = updates.cast::<PyDict>() {
                apply_star_updates(model, udict)?;
            } else if !updates.is_none() {
                return Err(PyValueError::new_err(format!(
                    "hook returned 'updates' of type {}; expected a dict",
                    updates.get_type().name()?
                )));
            }
        }
        if let Some(msg_obj) = d.get_item("message")? {
            if !msg_obj.is_none() {
                dict_msg = Some(msg_obj.extract::<String>()?);
            }
        }
        act_str
    } else {
        res.extract::<String>()?
    };

    match directive_str.as_str() {
        "keep_going" => Ok(ExtrasDirective::KeepGoing),
        "redo" => Ok(ExtrasDirective::Redo),
        "retry" => Ok(ExtrasDirective::Retry),
        "error" => Ok(ExtrasDirective::Error(dict_msg.unwrap_or_else(|| {
            String::from("error returned by star extras hook")
        }))),
        "terminate" => {
            if let Some(msg) = dict_msg {
                eprintln!("{default_terminate_code}: {msg}");
            }
            let code = custom_code
                .unwrap_or_else(|| default_terminate_code.to_string());
            Ok(ExtrasDirective::Terminate(code))
        }
        other => Err(PyValueError::new_err(format!(
            "unrecognised directive '{other}' returned by \
             {default_terminate_code}"
        ))),
    }
}

fn read_optional_mutated_scalar(
    snap: &Bound<'_, PyDict>,
    key: &str,
    prev_bits: u64,
) -> PyResult<Option<f64>> {
    match snap.get_item(key)? {
        Some(v) if !v.is_none() => {
            let val = v.extract::<f64>()?;
            Ok((val.to_bits() != prev_bits).then_some(val))
        }
        _ => Ok(None),
    }
}

/// Parses a Python `other_adjust_mdot` return value and snapshot mutations.
///
/// Preserves legacy `float | None` hooks while allowing hooks to return
/// `{"mstar_dot": ..., "accreted_material_j": ..., "updates": ...}` or mutate
/// `snap["mstar_dot"]` / `snap["accreted_material_j"]` directly.
fn parse_adjust_mdot_result(
    res: &Bound<'_, PyAny>,
    snap: &Bound<'_, PyDict>,
    model: &mut StarModel,
    current_mdot: f64,
    pre_bits: (u64, u64),
) -> PyResult<Option<f64>> {
    let (pre_mdot_bits, pre_acc_j_bits) = pre_bits;
    let snap_mdot =
        read_optional_mutated_scalar(snap, "mstar_dot", pre_mdot_bits)?;
    let snap_acc_j = read_optional_mutated_scalar(
        snap,
        "accreted_material_j",
        pre_acc_j_bits,
    )?;

    if res.is_none() {
        if let Some(j) = snap_acc_j {
            model.controls.mix_wind.accreted_material_j = j;
        }
        if let Some(mdot) = snap_mdot {
            return Ok(Some(mdot));
        }
        if snap_acc_j.is_some() {
            return Ok(Some(current_mdot));
        }
        return Ok(None);
    }

    if let Ok(d) = res.cast::<PyDict>() {
        let mut ret_mdot: Option<f64> = None;
        let mut ret_acc_j: Option<f64> = None;
        let mut saw_updates = false;
        for (k_obj, v_obj) in d.iter() {
            let key: String = k_obj.extract()?;
            match key.as_str() {
                "mstar_dot" => {
                    if !v_obj.is_none() {
                        ret_mdot = Some(v_obj.extract::<f64>()?);
                    }
                }
                "accreted_material_j" => {
                    if !v_obj.is_none() {
                        ret_acc_j = Some(v_obj.extract::<f64>()?);
                    }
                }
                "updates" => {
                    if let Ok(udict) = v_obj.cast::<PyDict>() {
                        apply_star_updates(model, udict)?;
                        saw_updates = true;
                    } else if !v_obj.is_none() {
                        return Err(PyValueError::new_err(format!(
                            "hook returned 'updates' of type {}; expected a \
                             dict",
                            v_obj.get_type().name()?
                        )));
                    }
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported star adjust_mdot dict key '{other}'"
                    )));
                }
            }
        }
        if let Some(j) = ret_acc_j.or(snap_acc_j) {
            model.controls.mix_wind.accreted_material_j = j;
        }
        if let Some(mdot) = ret_mdot.or(snap_mdot) {
            return Ok(Some(mdot));
        }
        if ret_acc_j.is_some() || snap_acc_j.is_some() || saw_updates {
            return Ok(Some(model.mstar_dot));
        }
        return Ok(None);
    }

    let mdot = res.extract::<f64>()?;
    if let Some(j) = snap_acc_j {
        model.controls.mix_wind.accreted_material_j = j;
    }
    Ok(Some(mdot))
}

/// Callable attached to `other_overshooting_scheme` snapshots so Python hooks
/// can evaluate `eval_over_bdy_params(i_bdy, f0)` directly via
/// `OverBdyAnchorCache` for arbitrary tapered `f0` values.
#[pyclass]
struct PyOverBdyEvaluator {
    anchor: OverBdyAnchorCache,
}

#[pymethods]
impl PyOverBdyEvaluator {
    fn __call__(
        &self,
        i_bdy: usize,
        f0: f64,
    ) -> PyResult<(usize, f64, f64, f64)> {
        if i_bdy != self.anchor.boundary_index() {
            return Err(PyValueError::new_err(format!(
                "eval_over_bdy_params called for boundary {i_bdy} != active boundary {}",
                self.anchor.boundary_index()
            )));
        }
        self.anchor.eval_at(f0).map_err(to_py_err)
    }
}

struct PyOtherOvershootingSchemeHook {
    py_obj: Arc<Py<PyAny>>,
    state: Arc<PyAdapterState>,
}

impl OtherOvershootingSchemeHook for PyOtherOvershootingSchemeHook {
    fn eval_overshooting(
        &self,
        model: &StarModel,
        i: usize,
        j: usize,
        d_out: &mut [f64],
        vc_out: &mut [f64],
    ) -> Result<Option<(usize, usize)>, StarError> {
        self.state.take_pending_star_err()?;
        let anchor = OverBdyAnchorCache::from_model(model, i)?;
        let n_bdy = model.aux.mixing.conv_bdy_loc.len();
        let set_f0 = model
            .controls
            .mix_wind
            .overshoot_sets
            .get(j)
            .map_or(0.0, |s| s.f0);
        let mut conv_bdy_hp = Vec::with_capacity(n_bdy);
        let mut over_bdy_k = Vec::with_capacity(n_bdy);
        let mut over_bdy_r = Vec::with_capacity(n_bdy);
        let mut over_bdy_d = Vec::with_capacity(n_bdy);
        let mut over_bdy_vc = Vec::with_capacity(n_bdy);
        for b in 0..n_bdy {
            let hp = if b == i {
                anchor.hp_cb()
            } else {
                eval_conv_bdy_hp(model, b).unwrap_or(0.0)
            };
            let (k_ob, r_ob, d_ob, vc_ob) = if b == i {
                anchor.eval_at(set_f0)?
            } else {
                eval_over_bdy_params(model, b, set_f0)
                    .unwrap_or((0, 0.0, 0.0, 0.0))
            };
            conv_bdy_hp.push(hp);
            over_bdy_k.push(k_ob);
            over_bdy_r.push(r_ob);
            over_bdy_d.push(d_ob);
            over_bdy_vc.push(vc_ob);
        }

        let nz = model.nz;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let call_res = (|| -> PyResult<Option<(isize, isize, Vec<f64>, Vec<f64>)>> {
                let snap = build_star_snapshot(py, model, &case_dir, false)?;
                snap.set_item("conv_bdy_hp", PyList::new(py, &conv_bdy_hp)?)?;
                snap.set_item("over_bdy_k", PyList::new(py, &over_bdy_k)?)?;
                snap.set_item("over_bdy_r", PyList::new(py, &over_bdy_r)?)?;
                snap.set_item("over_bdy_d", PyList::new(py, &over_bdy_d)?)?;
                snap.set_item("over_bdy_vc", PyList::new(py, &over_bdy_vc)?)?;
                let eval_fn = Py::new(py, PyOverBdyEvaluator { anchor })?;
                snap.set_item("eval_over_bdy_params", eval_fn)?;
                let res = self.py_obj.bind(py).call_method1(
                    "other_overshooting_scheme",
                    (snap, i, j),
                )?;
                if res.is_none() {
                    return Ok(None);
                }
                Ok(Some(res.extract()?))
            })()
            .map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_overshooting_scheme: {}",
                    format_py_err(py, &e)
                ))
            })?;
            let Some((ka, kb, d_vec, vc_vec)) = call_res else {
                return Ok(None);
            };
            if ka < 0 || kb < 0 {
                return Err(StarError::InvalidInput(format!(
                    "other_overshooting_scheme returned negative index bounds (k_a={ka}, k_b={kb})"
                )));
            }
            if d_vec.len() != nz || vc_vec.len() != nz {
                return Err(StarError::InvalidInput(format!(
                    "other_overshooting_scheme returned arrays len ({}, {}) != nz={nz}",
                    d_vec.len(),
                    vc_vec.len()
                )));
            }
            d_out[..nz].copy_from_slice(&d_vec);
            vc_out[..nz].copy_from_slice(&vc_vec);
            Ok(Some((ka as usize, kb as usize)))
        })
    }
}

/// `other_before_struct_burn_mix(id, dt, res)` forwarded to the handler's
/// `other_before_struct_burn_mix(star, dt)`
/// (`star/private/struct_burn_mix.f90:64-67`). Its result is a directive
/// like an `extras_start_step` result, with `ops` and `continue_with`
/// (see [`crate::star::extras_ops_py`]); `relax_to_star_cut` is not available inside
/// the solve.
struct PyOtherBeforeStructBurnMixHook {
    py_obj: Arc<Py<PyAny>>,
    state: Arc<PyAdapterState>,
}

impl OtherBeforeStructBurnMix for PyOtherBeforeStructBurnMixHook {
    fn call(
        &self,
        model: &mut StarModel,
        dt: f64,
    ) -> Result<ExtrasDirective, StarError> {
        self.state.take_pending_star_err()?;
        let case_dir = self.state.staged_dir_string();
        let mut name = String::from("other_before_struct_burn_mix");
        loop {
            let (dir, req) = Python::attach(|py| {
                let wrap = |e: &PyErr| {
                    StarError::InvalidInput(format!(
                        "{name}: {}",
                        format_py_err(py, e)
                    ))
                };
                let snap = build_star_snapshot(py, model, &case_dir, false)
                    .map_err(|e| wrap(&e))?;
                let res = self
                    .py_obj
                    .bind(py)
                    .call_method1(name.as_str(), (snap, dt))
                    .map_err(|e| wrap(&e))?;
                let req = crate::star::extras_ops_py::extract_ops_request(
                    &res,
                    &name,
                    self.py_obj.bind(py),
                )
                .map_err(|e| wrap(&e))?;
                let dir = parse_star_directive(
                    &res,
                    "other_before_struct_burn_mix",
                    false,
                    model,
                )
                .map_err(|e| wrap(&e))?;
                Ok::<_, StarError>((dir, req))
            })?;
            let Some(req) = req else {
                return Ok(dir);
            };
            let case_path = self.state.staged_dir_path().ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "{name}: no staged case directory to resolve op file \
                     names against"
                ))
            })?;
            let logs_dir = self.state.logs_dir_path();
            let run = self.state.ops_run(&case_path, logs_dir.as_deref());
            crate::star::extras_ops_py::run_star_ops(req.ops, model, &run, &name, None)?;
            match req.continue_with {
                Some(next) => name = next,
                None => return Ok(dir),
            }
        }
    }
}

struct PyOtherCgravHook {
    py_obj: Arc<Py<PyAny>>,
    state: Arc<PyAdapterState>,
}

impl StarModelHook for PyOtherCgravHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_cgrav", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_cgrav: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(());
            }
            if let Ok(vals) = res.extract::<Vec<f64>>() {
                if vals.len() != model.nz {
                    return Err(StarError::InvalidInput(format!(
                        "other_cgrav returned {} values for nz = {}",
                        vals.len(),
                        model.nz
                    )));
                }
                model.cgrav = vals;
            } else {
                let scalar = res.extract::<f64>().map_err(|e| {
                    StarError::InvalidInput(format_py_err(py, &e))
                })?;
                model.cgrav.fill(scalar);
            }
            Ok(())
        })
    }
}

/// `other_alpha_mlt` returns `ierr` to `set_hydro_vars`
/// (`star/private/hydro_vars.f90:572-579`), so Python errors fail the
/// evaluation here.
struct PyOtherAlphaMltHook {
    py_obj: Arc<Py<PyAny>>,
    state: Arc<PyAdapterState>,
}

impl StarModelHook for PyOtherAlphaMltHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_alpha_mlt: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_alpha_mlt", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_alpha_mlt: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(());
            }
            apply_alpha_mlt_py_value(model, &res, "other_alpha_mlt", true)
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_alpha_mlt: {}",
                        format_py_err(py, &e)
                    ))
                })
        })
    }
}

/// `other_surface_PT` returns `ierr` to `set_Teff_info_for_eqns`
/// (`star/private/hydro_vars.f90:435-440`), so Python errors fail the
/// evaluation here. The Python method `other_surface_pt(state,
/// skip_partials)` returns a dict with the ten outputs of
/// `other_surface_PT_interface` (`star_data/public/star_data_def.inc:964-975`):
/// `lnT_surf`, `dlnT_dL`, `dlnT_dlnR`, `dlnT_dlnM`, `dlnT_dlnkap`, `lnP_surf`,
/// `dlnP_dL`, `dlnP_dlnR`, `dlnP_dlnM`, `dlnP_dlnkap`. A missing key is an
/// error: upstream's outputs are `intent(out)` and have no default.
struct PyOtherSurfacePtHook {
    py_obj: Arc<Py<PyAny>>,
    state: Arc<PyAdapterState>,
}

impl OtherSurfacePtHook for PyOtherSurfacePtHook {
    fn eval(
        &self,
        model: &StarModel,
        skip_partials: bool,
    ) -> Result<SurfPt, StarError> {
        self.state.take_pending_star_err()?;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let err = |e: &PyErr| {
                StarError::InvalidInput(format!(
                    "other_surface_PT: {}",
                    format_py_err(py, e)
                ))
            };
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| err(&e))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_surface_pt", (snap, skip_partials))
                .map_err(|e| err(&e))?;
            let d = res.cast::<PyDict>().map_err(|_| {
                StarError::InvalidInput(String::from(
                    "other_surface_PT: hook must return a dict",
                ))
            })?;
            let get = |key: &str| -> Result<f64, StarError> {
                let Some(v) = d.get_item(key).map_err(|e| err(&e))? else {
                    return Err(StarError::InvalidInput(format!(
                        "other_surface_PT: missing '{key}'"
                    )));
                };
                v.extract::<f64>().map_err(|e| err(&e))
            };
            Ok(SurfPt {
                ln_t: get("lnT_surf")?,
                dlnt_dl: get("dlnT_dL")?,
                dlnt_dlnr: get("dlnT_dlnR")?,
                dlnt_dlnm: get("dlnT_dlnM")?,
                dlnt_dlnkap: get("dlnT_dlnkap")?,
                ln_p: get("lnP_surf")?,
                dlnp_dl: get("dlnP_dL")?,
                dlnp_dlnr: get("dlnP_dlnR")?,
                dlnp_dlnm: get("dlnP_dlnM")?,
                dlnp_dlnkap: get("dlnP_dlnkap")?,
            })
        })
    }
}

struct PyOtherAdjustMltGradtFractionHook {
    py_obj: Arc<Py<PyAny>>,
    state: Arc<PyAdapterState>,
}

impl OtherAdjustMltGradtFractionHook for PyOtherAdjustMltGradtFractionHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let nz = model.nz;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_adjust_mlt_gradt_fraction", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_adjust_mlt_gradt_fraction: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(());
            }
            let vals: Vec<f64> = res.extract().map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_adjust_mlt_gradt_fraction: {}",
                    format_py_err(py, &e)
                ))
            })?;
            if vals.len() != nz {
                return Err(StarError::InvalidInput(format!(
                    "other_adjust_mlt_gradt_fraction returned {} values for nz = {nz}",
                    vals.len()
                )));
            }
            model.aux.mixing.adjust_mlt_gradt_fraction[..nz]
                .copy_from_slice(&vals);
            Ok(())
        })
    }
}

struct PyOtherMeshDeltaCoeffFactorHook {
    py_obj: Arc<Py<PyAny>>,
    state: Arc<PyAdapterState>,
}

impl OtherMeshDeltaCoeffFactorHook for PyOtherMeshDeltaCoeffFactorHook {
    fn eval_mesh_delta_coeff_factor(
        &self,
        model: &StarModel,
        mesh_delta_coeff_factor: &mut [f64],
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let nz = model.nz;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let current =
                PyList::new(py, mesh_delta_coeff_factor.iter().copied())
                    .map_err(|e| {
                        StarError::InvalidInput(format_py_err(py, &e))
                    })?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_mesh_delta_coeff_factor", (snap, current))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_mesh_delta_coeff_factor: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(());
            }
            let vals: Vec<f64> = res.extract().map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_mesh_delta_coeff_factor: {}",
                    format_py_err(py, &e)
                ))
            })?;
            if vals.len() != nz {
                return Err(StarError::InvalidInput(format!(
                    "other_mesh_delta_coeff_factor returned {} values for nz = {nz}",
                    vals.len()
                )));
            }
            if !vals.iter().all(|v| v.is_finite()) {
                return Err(StarError::InvalidInput(String::from(
                    "other_mesh_delta_coeff_factor returned non-finite factor",
                )));
            }
            mesh_delta_coeff_factor[..nz].copy_from_slice(&vals);
            Ok(())
        })
    }
}

struct PyOtherMeshFunctionsHook {
    py_obj: Arc<Py<PyAny>>,
    state: Arc<PyAdapterState>,
}

impl OtherMeshFunctionsHook for PyOtherMeshFunctionsHook {
    fn eval_other_mesh_functions(
        &self,
        model: &StarModel,
    ) -> Result<Vec<OtherMeshFunctionColumn>, StarError> {
        self.state.take_pending_star_err()?;
        let nz = model.nz;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_mesh_functions", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_mesh_functions: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(Vec::new());
            }
            let cols: Vec<(String, bool, Vec<f64>)> =
                res.extract().map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_mesh_functions: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            let mut out = Vec::with_capacity(cols.len());
            for (name, is_xa_function, vals) in cols {
                if vals.len() != nz {
                    return Err(StarError::InvalidInput(format!(
                        "other_mesh_functions column '{name}' has len {} != nz = {nz}",
                        vals.len()
                    )));
                }
                if !vals.iter().all(|v| v.is_finite()) {
                    return Err(StarError::InvalidInput(format!(
                        "other_mesh_functions column '{name}' contains non-finite values"
                    )));
                }
                out.push(OtherMeshFunctionColumn {
                    name,
                    is_xa_function,
                    vals,
                });
            }
            Ok(out)
        })
    }
}

fn parse_timestep_limit_result(
    res: &Bound<'_, PyAny>,
    model: &mut StarModel,
) -> PyResult<(ExtrasDirective, f64)> {
    if res.is_none() {
        return Ok((ExtrasDirective::KeepGoing, 0.0));
    }
    if let Ok(ratio) = res.extract::<f64>() {
        if !ratio.is_finite() {
            return Err(PyValueError::new_err(
                "other_timestep_limit returned non-finite dt_limit_ratio",
            ));
        }
        return Ok((ExtrasDirective::KeepGoing, ratio));
    }
    if let Ok(d) = res.cast::<PyDict>() {
        let ratio = if let Some(val) = d.get_item("dt_limit_ratio")? {
            if val.is_none() {
                0.0
            } else {
                let r = val.extract::<f64>()?;
                if !r.is_finite() {
                    return Err(PyValueError::new_err(
                        "other_timestep_limit returned non-finite dt_limit_ratio",
                    ));
                }
                r
            }
        } else {
            0.0
        };
        let dir =
            parse_star_directive(res, "other_timestep_limit", false, model)?;
        return Ok((dir, ratio));
    }
    let dir = parse_star_directive(res, "other_timestep_limit", false, model)?;
    Ok((dir, 0.0))
}

/// Thread-safe adapter forwarding [`StarExtras`] trait callbacks into a Python
/// test-side extras object while avoiding per-step whole-model clones (`#148`).
#[allow(clippy::struct_excessive_bools)]
pub struct PyStarExtrasAdapter {
    py_obj: Arc<Py<PyAny>>,
    has_controls: bool,
    has_startup: bool,
    has_start_step: bool,
    has_check_model: bool,
    has_other_timestep_limit: bool,
    has_finish_step: bool,
    has_after_evolve: bool,
    has_other_cgrav: bool,
    has_other_alpha_mlt: bool,
    has_other_before_struct_burn_mix: bool,
    has_other_screening: bool,
    has_other_kap_get: bool,
    has_set_op_mono_factors: bool,
    has_other_surface_pt: bool,
    has_other_wind: bool,
    has_other_adjust_mdot: bool,
    has_other_torque: bool,
    has_other_energy: bool,
    has_other_overshooting_scheme: bool,
    has_other_adjust_mlt_gradt_fraction: bool,
    has_other_mesh_delta_coeff_factor: bool,
    has_other_mesh_functions: bool,
    has_other_build_initial_model: bool,
    has_other_rsp_build_model: bool,
    has_other_rsp_linear_analysis: bool,
    has_extra_history_columns: bool,
    has_extra_profile_columns: bool,
    has_extra_history_header_items: bool,
    has_extra_profile_header_items: bool,
    /// The extras object sets `wants_star_model = True`: every snapshot
    /// then carries a `star_model` handle (a copy of the model).
    wants_star_model: bool,
    state: Arc<PyAdapterState>,
}

impl PyStarExtrasAdapter {
    /// Wraps a Python star extras object, caching available hook flags under the GIL.
    ///
    /// # Errors
    /// Returns [`PyErr`] if attribute inspection fails.
    pub fn new(py: Python<'_>, obj: Py<PyAny>) -> PyResult<Self> {
        let b = obj.bind(py);
        Ok(Self {
            has_controls: b.hasattr("extras_controls")?,
            has_startup: b.hasattr("extras_startup")?,
            has_start_step: b.hasattr("extras_start_step")?,
            has_check_model: b.hasattr("extras_check_model")?,
            has_other_timestep_limit: b.hasattr("other_timestep_limit")?,
            has_finish_step: b.hasattr("extras_finish_step")?,
            has_after_evolve: b.hasattr("extras_after_evolve")?,
            has_other_cgrav: b.hasattr("other_cgrav")?,
            has_other_alpha_mlt: b.hasattr("other_alpha_mlt")?,
            has_other_before_struct_burn_mix: b
                .hasattr("other_before_struct_burn_mix")?,
            has_other_screening: b.hasattr("other_screening")?,
            has_other_kap_get: b.hasattr("other_kap_get")?,
            has_set_op_mono_factors: b.hasattr("set_op_mono_factors")?,
            has_other_surface_pt: b.hasattr("other_surface_pt")?,
            has_other_wind: b.hasattr("other_wind")?,
            has_other_adjust_mdot: b.hasattr("other_adjust_mdot")?,
            has_other_torque: b.hasattr("other_torque")?,
            has_other_energy: b.hasattr("other_energy")?,
            has_other_overshooting_scheme: b
                .hasattr("other_overshooting_scheme")?,
            has_other_adjust_mlt_gradt_fraction: b
                .hasattr("other_adjust_mlt_gradt_fraction")?,
            has_other_mesh_delta_coeff_factor: b
                .hasattr("other_mesh_delta_coeff_factor")?,
            has_other_mesh_functions: b.hasattr("other_mesh_functions")?,
            has_other_build_initial_model: b
                .hasattr("other_build_initial_model")?,
            has_other_rsp_build_model: b.hasattr("other_rsp_build_model")?,
            has_other_rsp_linear_analysis: b
                .hasattr("other_rsp_linear_analysis")?,
            has_extra_history_columns: b.hasattr("extra_history_columns")?,
            has_extra_profile_columns: b.hasattr("extra_profile_columns")?,
            has_extra_history_header_items: b
                .hasattr("extra_history_header_items")?,
            has_extra_profile_header_items: b
                .hasattr("extra_profile_header_items")?,
            wants_star_model: b.hasattr("wants_star_model")?
                && b.getattr("wants_star_model")?.is_truthy()?,
            py_obj: Arc::new(obj),
            state: Arc::new(PyAdapterState::default()),
        })
    }

    /// Consumes any deferred error raised in non-`Result` [`StarExtras`] hooks.
    ///
    /// # Errors
    /// Returns [`PyRuntimeError`] if any callback previously raised a Python exception.
    pub fn take_pending_py_err(&self) -> PyResult<()> {
        self.state.take_pending_py_err()
    }

    fn add_model_handle<'py>(
        &self,
        py: Python<'py>,
        snap: Bound<'py, PyDict>,
        model: &StarModel,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.wants_star_model {
            snap.set_item(
                "star_model",
                Py::new(
                    py,
                    crate::binary_astero::astero_gyre_py::PyStarModelHandle::new(model),
                )?,
            )?;
        }
        Ok(snap)
    }

    fn call_directive_hook(
        &mut self,
        enabled: bool,
        method: &str,
        default_terminate: &str,
        model: &mut StarModel,
    ) -> ExtrasDirective {
        self.call_directive_hook_with_ops(
            enabled,
            method,
            default_terminate,
            model,
        )
        .0
    }

    /// Calls a directive hook, runs the `star_lib` calls its result lists
    /// in `ops` and, while it names a `continue_with` method, calls that
    /// method with a fresh snapshot and runs its ops in turn (see
    /// [`crate::star::extras_ops_py`]). Returns the last call's directive and any
    /// surface-cut request, which may not be combined with ops.
    fn call_directive_hook_with_ops(
        &mut self,
        enabled: bool,
        method: &str,
        default_terminate: &str,
        model: &mut StarModel,
    ) -> (ExtrasDirective, Option<usize>) {
        let mut name = method.to_string();
        let mut enabled = enabled;
        loop {
            let (dir, cut, req) = self.call_directive_hook_with_requests(
                enabled,
                &name,
                method,
                default_terminate,
                model,
            );
            let Some(req) = req else {
                return (dir, cut);
            };
            if matches!(dir, ExtrasDirective::Error(_)) {
                return (dir, None);
            }
            if cut.is_some() {
                return (
                    ExtrasDirective::Error(format!(
                        "{name}: a result with ops may not also request a \
                         surface cut; use a relax_to_star_cut op"
                    )),
                    None,
                );
            }
            let Some(case_dir) = self.state.staged_dir_path() else {
                return (
                    ExtrasDirective::Error(format!(
                        "{name}: no staged case directory to resolve op file \
                         names against"
                    )),
                    None,
                );
            };
            let logs_dir = self.state.logs_dir_path();
            let state = Arc::clone(&self.state);
            let run = state.ops_run(&case_dir, logs_dir.as_deref());
            if let Err(e) = crate::star::extras_ops_py::run_star_ops(
                req.ops,
                model,
                &run,
                &name,
                Some(self),
            ) {
                return (ExtrasDirective::Error(e.to_string()), None);
            }
            match req.continue_with {
                Some(next) => {
                    name = next;
                    enabled = true;
                }
                None => return (dir, None),
            }
        }
    }

    /// Calls a directive hook and also returns the 1-based cell of a
    /// `star_remove_surface_at_cell_k` request in its result (see
    /// [`extract_surface_cut_request`]). The removal itself is left to the
    /// caller, which owns the `&mut self` that the relaxes need as extras.
    fn call_directive_hook_with_requests(
        &self,
        enabled: bool,
        method: &str,
        hook: &str,
        default_terminate: &str,
        model: &mut StarModel,
    ) -> (ExtrasDirective, Option<usize>, Option<OpsRequest>) {
        if let Some(msg) = self.state.take_pending_msg() {
            return (ExtrasDirective::Error(msg), None, None);
        }
        if !enabled {
            return (ExtrasDirective::KeepGoing, None, None);
        }
        let case_dir = self.state.staged_dir_string();
        let in_post_solve_checks =
            matches!(hook, "extras_check_model" | "extras_finish_step");
        Python::attach(|py| {
            let snap = match build_star_snapshot(py, model, &case_dir, false)
                .and_then(|s| {
                    if in_post_solve_checks {
                        s.set_item(
                            "need_to_save_profiles_now",
                            eval_need_to_save_profiles_now(model, true),
                        )?;
                    }
                    self.add_model_handle(py, s, model)
                }) {
                Ok(s) => s,
                Err(e) => {
                    return (
                        ExtrasDirective::Error(format!(
                            "{method}: {}",
                            format_py_err(py, &e)
                        )),
                        None,
                        None,
                    );
                }
            };
            let as_error = |e: &PyErr| {
                (
                    ExtrasDirective::Error(format!(
                        "{method}: {}",
                        format_py_err(py, e)
                    )),
                    None,
                    None,
                )
            };
            match self.py_obj.bind(py).call_method1(method, (snap,)) {
                Ok(res) => {
                    let req = match crate::star::extras_ops_py::extract_ops_request(
                        &res,
                        method,
                        self.py_obj.bind(py),
                    ) {
                        Ok(req) => req,
                        Err(e) => return as_error(&e),
                    };
                    let cut = match extract_surface_cut_request(&res, hook) {
                        Ok(cut) => cut,
                        Err(e) => return as_error(&e),
                    };
                    match parse_star_directive(
                        &res,
                        default_terminate,
                        true,
                        model,
                    ) {
                        Ok(dir) => (dir, cut, req),
                        Err(e) => as_error(&e),
                    }
                }
                Err(e) => as_error(&e),
            }
        })
    }

    fn call_vec_hook(
        &self,
        enabled: bool,
        method: &str,
        model: &StarModel,
    ) -> Option<Vec<f64>> {
        if !enabled {
            return None;
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_star_snapshot(py, model, &case_dir, false) {
                Ok(s) => s,
                Err(e) => {
                    self.state.record_py_err(method, format_py_err(py, &e));
                    return None;
                }
            };
            match self.py_obj.bind(py).call_method1(method, (snap,)) {
                Ok(res) if res.is_none() => None,
                Ok(res) => match res.extract::<Vec<f64>>() {
                    Ok(v) => Some(v),
                    Err(e) => {
                        self.state.record_py_err(method, format_py_err(py, &e));
                        None
                    }
                },
                Err(e) => {
                    self.state.record_py_err(method, format_py_err(py, &e));
                    None
                }
            }
        })
    }

    fn call_star_snapshot_extract<T, F>(
        &self,
        enabled: bool,
        method: &str,
        model: &StarModel,
        extract: F,
    ) -> Result<Vec<T>, StarError>
    where
        F: FnOnce(&Bound<'_, PyAny>) -> PyResult<Vec<T>>,
    {
        if !enabled {
            return Ok(Vec::new());
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1(method, (snap,))
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            if res.is_none() {
                return Ok(Vec::new());
            }
            extract(&res)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))
        })
    }
}

impl StarExtras for PyStarExtrasAdapter {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.state.set_staged_case_dir(case_dir);
    }

    fn set_profile_output(&mut self, enabled: bool) {
        self.state
            .skip_profile_writes
            .store(!enabled, std::sync::atomic::Ordering::Relaxed);
    }

    fn set_logs_dir(&mut self, logs_dir: Option<&Path>) {
        *lock_unpoisoned(&self.state.logs_dir) = logs_dir.map(Path::to_path_buf);
    }

    fn set_output_dir(&mut self, output_dir: Option<&Path>) {
        self.state.set_output_dir(output_dir);
    }

    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        install_star_aux_hooks(self, model);
        if self.has_other_mesh_delta_coeff_factor {
            model.aux.other_mesh_delta_coeff_factor =
                Some(OtherMeshDeltaCoeffFactorHandle(Arc::new(
                    PyOtherMeshDeltaCoeffFactorHook {
                        py_obj: Arc::clone(&self.py_obj),
                        state: Arc::clone(&self.state),
                    },
                )));
        }
        if self.has_other_mesh_functions {
            model.aux.other_mesh_functions = Some(OtherMeshFunctionsHandle(
                Arc::new(PyOtherMeshFunctionsHook {
                    py_obj: Arc::clone(&self.py_obj),
                    state: Arc::clone(&self.state),
                }),
            ));
        }
        if !self.has_controls {
            return Ok(());
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            // Upstream calls `extras_controls` before the model is loaded
            // (`star/job/run_star_support.f90:430-459`), so the hook sees the
            // controls only; SPYRES raises `KeyError` for model state rather
            // than returning allocation-time defaults.
            let snap = build_pre_load_snapshot(py, model, &case_dir)
                .and_then(|snap| self.add_model_handle(py, snap, model))
                .and_then(|snap| {
                    Py::new(py, PreLoadStarState { d: snap.unbind() })
                })
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("extras_controls", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "extras_controls: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if let Ok(d) = res.cast::<PyDict>() {
                apply_star_updates(model, d).map_err(|e| {
                    StarError::InvalidInput(format_py_err(py, &e))
                })?;
            } else if !res.is_none() {
                return Err(StarError::InvalidInput(String::from(
                    "extras_controls: hook must return None or a dict of updates",
                )));
            }
            Ok(())
        })
    }

    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_startup {
            return Ok(());
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("extras_startup", (snap, restart))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "extras_startup: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if let Ok(d) = res.cast::<PyDict>() {
                apply_star_updates(model, d).map_err(|e| {
                    StarError::InvalidInput(format_py_err(py, &e))
                })?;
            } else if !res.is_none() {
                return Err(StarError::InvalidInput(String::from(
                    "extras_startup: hook must return None or a dict of updates",
                )));
            }
            Ok(())
        })
    }

    fn extras_start_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        self.call_directive_hook(
            self.has_start_step,
            "extras_start_step",
            "extras_start_step",
            model,
        )
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        self.call_directive_hook(
            self.has_check_model,
            "extras_check_model",
            "extras_check_model",
            model,
        )
    }

    fn other_timestep_limit(
        &mut self,
        model: &mut StarModel,
        skip_hard_limit: bool,
        dt: f64,
    ) -> (ExtrasDirective, f64) {
        if let Some(msg) = self.state.take_pending_msg() {
            return (ExtrasDirective::Error(msg), 0.0);
        }
        if !self.has_other_timestep_limit {
            return (ExtrasDirective::KeepGoing, 0.0);
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_star_snapshot(py, model, &case_dir, false)
                .and_then(|s| {
                    s.set_item(
                        "need_to_save_profiles_now",
                        eval_need_to_save_profiles_now(model, true),
                    )?;
                    self.add_model_handle(py, s, model)
                }) {
                Ok(s) => s,
                Err(e) => {
                    return (
                        ExtrasDirective::Error(format!(
                            "other_timestep_limit: {}",
                            format_py_err(py, &e)
                        )),
                        0.0,
                    );
                }
            };
            match self.py_obj.bind(py).call_method1(
                "other_timestep_limit",
                (snap, skip_hard_limit, dt),
            ) {
                Ok(res) => parse_timestep_limit_result(&res, model)
                    .unwrap_or_else(|e| {
                        (
                            ExtrasDirective::Error(format!(
                                "other_timestep_limit: {}",
                                format_py_err(py, &e)
                            )),
                            0.0,
                        )
                    }),
                Err(e) => (
                    ExtrasDirective::Error(format!(
                        "other_timestep_limit: {}",
                        format_py_err(py, &e)
                    )),
                    0.0,
                ),
            }
        })
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let (dir, cut) = self.call_directive_hook_with_ops(
            self.has_finish_step,
            "extras_finish_step",
            "extras_finish_step",
            model,
        );
        match (dir, cut) {
            (dir @ ExtrasDirective::Error(_), _) | (dir, None) => dir,
            (dir, Some(k_remove)) => {
                // The hook called `star_remove_surface_at_cell_k(id, k, ierr)`
                // (`star/public/star_lib.f90`, `do_remove_surface_at_cell_k`,
                // `star/private/remove_shells.f90:729-740`) before it
                // returned, so the removal runs here, before the runner
                // writes the step's history (`star_finish_step` follows
                // `extras_finish_step` in `after_step_loop`,
                // `star/job/run_star_support.f90:733-744`).
                let search_dir = self.state.staged_dir_path();
                let result = remove_surface_at_cell_k(
                    model,
                    k_remove,
                    search_dir.as_deref(),
                    self,
                );
                surface_cut_directive(dir, k_remove, result)
            }
        }
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_after_evolve {
            return Ok(());
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, true)
                .and_then(|s| self.add_model_handle(py, s, model))
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            self.py_obj
                .bind(py)
                .call_method1("extras_after_evolve", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "extras_after_evolve: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            Ok(())
        })
    }

    fn other_wind(
        &self,
        model: &StarModel,
        l: f64,
        ms: f64,
        r: f64,
        t: f64,
    ) -> Result<Option<f64>, StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_wind {
            return Ok(None);
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_wind", (snap, l, ms, r, t))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_wind: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(None);
            }
            res.extract::<f64>().map(Some).map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_wind: {}",
                    format_py_err(py, &e)
                ))
            })
        })
    }

    fn other_adjust_mdot(
        &mut self,
        model: &mut StarModel,
        current_mdot: f64,
    ) -> Result<Option<f64>, StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_adjust_mdot {
            return Ok(None);
        }
        let case_dir = self.state.staged_dir_string();
        let pre_mdot_bits = model.mstar_dot.to_bits();
        let pre_acc_j_bits =
            model.controls.mix_wind.accreted_material_j.to_bits();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_adjust_mdot", (&snap, current_mdot))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_adjust_mdot: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            parse_adjust_mdot_result(
                &res,
                &snap,
                model,
                current_mdot,
                (pre_mdot_bits, pre_acc_j_bits),
            )
            .map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_adjust_mdot: {}",
                    format_py_err(py, &e)
                ))
            })
        })
    }

    fn other_torque(&self, model: &StarModel) -> Option<Vec<f64>> {
        self.call_vec_hook(self.has_other_torque, "other_torque", model)
    }

    fn other_energy(&self, model: &StarModel) -> Option<Vec<f64>> {
        self.call_vec_hook(self.has_other_energy, "other_energy", model)
    }

    fn other_build_initial_model(
        &mut self,
        bundle: &InlistBundle,
    ) -> Result<Option<StarModel>, StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_build_initial_model {
            return Ok(None);
        }
        Python::attach(|py| {
            let ctx = PyRspBuildContext::from_bundle(bundle);
            let py_ctx = Py::new(py, ctx)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_build_initial_model", (py_ctx,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_build_initial_model: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(None);
            }
            let pm = res.extract::<PyRef<'_, PyStarModel>>().map_err(|e| {
                StarError::InvalidInput(format_py_err(py, &PyErr::from(e)))
            })?;
            Ok(Some(pm.inner.clone()))
        })
    }

    fn other_rsp_build_model(
        &mut self,
        bundle: &InlistBundle,
    ) -> Result<Option<RspBuildOutcome>, StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_rsp_build_model {
            return Ok(None);
        }
        Python::attach(|py| {
            let ctx = PyRspBuildContext::from_bundle_with_output_dir(
                bundle,
                self.state.output_dir_path(),
            );
            let py_ctx = Py::new(py, ctx)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_rsp_build_model", (py_ctx,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_rsp_build_model: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(None);
            }
            if let Ok(tup) = res.cast::<PyTuple>() {
                if tup.len() != 2 {
                    return Err(StarError::InvalidInput(
                        "expected 2-tuple from other_rsp_build_model"
                            .to_string(),
                    ));
                }
                let tag: String =
                    tup.get_item(0).and_then(|v| v.extract()).map_err(|e| {
                        StarError::InvalidInput(format_py_err(py, &e))
                    })?;
                let msg: String =
                    tup.get_item(1).and_then(|v| v.extract()).map_err(|e| {
                        StarError::InvalidInput(format_py_err(py, &e))
                    })?;
                // The hook's message is diagnostic only; the code is the
                // hook's name, as for `parse_star_directive`.
                return match tag.as_str() {
                    "terminate" => {
                        eprintln!("other_rsp_build_model: {msg}");
                        println!(" failed in other_rsp_build_model");
                        Ok(Some(RspBuildOutcome::Terminate(String::from(
                            "other_rsp_build_model",
                        ))))
                    }
                    "error" => Err(StarError::InvalidInput(msg)),
                    _ => Err(StarError::InvalidInput(format!(
                        "unsupported other_rsp_build_model tuple tag '{tag}'"
                    ))),
                };
            }
            if let Ok(code) = res.extract::<String>() {
                if code != "terminate" {
                    return Err(StarError::InvalidInput(format!(
                        "unrecognised directive '{code}' returned by \
                         other_rsp_build_model"
                    )));
                }
                println!(" failed in other_rsp_build_model");
                return Ok(Some(RspBuildOutcome::Terminate(String::from(
                    "other_rsp_build_model",
                ))));
            }
            let pm = res.extract::<PyRef<'_, PyStarModel>>().map_err(|e| {
                StarError::InvalidInput(format_py_err(py, &PyErr::from(e)))
            })?;
            Ok(Some(RspBuildOutcome::Model(Box::new(pm.inner.clone()))))
        })
    }

    fn other_rsp_linear_analysis(
        &mut self,
        model: &mut StarModel,
        _chem: &RspChemCache,
        log_dir: Option<&Path>,
    ) -> Result<bool, StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_rsp_linear_analysis {
            return Ok(false);
        }
        let case_dir = self.state.staged_dir_string();
        // `star_get_pulse_data(s%id, 'GYRE', .FALSE., .FALSE., .FALSE., ...)`
        // (`star/test_suite/rsp_gyre/src/run_star_extras.f90:112-116`).
        let gyre_str = export_gyre(model, false, false, false)
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let log_dir_opt = log_dir.map(|p| p.to_string_lossy().into_owned());
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .and_then(|s| self.add_model_handle(py, s, model))
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            snap.set_item(
                "mode_for_setting_periodlin",
                model.controls.rsp.mode_for_setting_periodlin,
            )
            .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1(
                    "other_rsp_linear_analysis",
                    (snap, gyre_str, case_dir, log_dir_opt),
                )
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_rsp_linear_analysis: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(false);
            }
            if let Ok(handled) = res.extract::<bool>() {
                return Ok(handled);
            }
            let d = res.cast::<PyDict>().map_err(|e| {
                StarError::InvalidInput(format_py_err(py, &PyErr::from(e)))
            })?;
            apply_rsp_linear_analysis_result(d, model)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))
        })
    }

    fn extra_history_columns(&self, model: &StarModel) -> Vec<(String, f64)> {
        if !self.has_extra_history_columns {
            return Vec::new();
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_star_snapshot(py, model, &case_dir, false) {
                Ok(s) => s,
                Err(e) => {
                    self.state.record_py_err(
                        "extra_history_columns",
                        format_py_err(py, &e),
                    );
                    return Vec::new();
                }
            };
            match self
                .py_obj
                .bind(py)
                .call_method1("extra_history_columns", (snap,))
            {
                Ok(res) => {
                    res.extract::<Vec<(String, f64)>>().unwrap_or_else(|e| {
                        self.state.record_py_err(
                            "extra_history_columns",
                            format_py_err(py, &e),
                        );
                        Vec::new()
                    })
                }
                Err(e) => {
                    self.state.record_py_err(
                        "extra_history_columns",
                        format_py_err(py, &e),
                    );
                    Vec::new()
                }
            }
        })
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        self.call_star_snapshot_extract(
            self.has_extra_profile_columns,
            "extra_profile_columns",
            model,
            |res| res.extract::<Vec<(String, Vec<f64>)>>(),
        )
    }

    fn extra_history_header_items(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        self.call_star_snapshot_extract(
            self.has_extra_history_header_items,
            "extra_history_header_items",
            model,
            |res| res.extract::<Vec<(String, f64)>>(),
        )
    }

    fn extra_profile_header_items(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        self.call_star_snapshot_extract(
            self.has_extra_profile_header_items,
            "extra_profile_header_items",
            model,
            |res| res.extract::<Vec<(String, f64)>>(),
        )
    }

    fn other_overshooting_scheme_handle(
        &self,
    ) -> Option<OtherOvershootingSchemeHandle> {
        self.has_other_overshooting_scheme.then(|| {
            OtherOvershootingSchemeHandle::new(PyOtherOvershootingSchemeHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_adjust_mlt_gradt_fraction_handle(
        &self,
    ) -> Option<OtherAdjustMltGradtFractionHandle> {
        self.has_other_adjust_mlt_gradt_fraction.then(|| {
            OtherAdjustMltGradtFractionHandle::new(
                PyOtherAdjustMltGradtFractionHook {
                    py_obj: Arc::clone(&self.py_obj),
                    state: Arc::clone(&self.state),
                },
            )
        })
    }

    fn other_cgrav_handle(&self) -> Option<StarModelHookHandle> {
        self.has_other_cgrav.then(|| {
            StarModelHookHandle::new(PyOtherCgravHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_before_struct_burn_mix_handle(
        &self,
    ) -> Option<OtherBeforeStructBurnMixHandle> {
        self.has_other_before_struct_burn_mix.then(|| {
            OtherBeforeStructBurnMixHandle::new(
                PyOtherBeforeStructBurnMixHook {
                    py_obj: Arc::clone(&self.py_obj),
                    state: Arc::clone(&self.state),
                },
            )
        })
    }

    fn other_alpha_mlt_handle(&self) -> Option<StarModelHookHandle> {
        self.has_other_alpha_mlt.then(|| {
            StarModelHookHandle::new(PyOtherAlphaMltHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_screening_handle(&self) -> Option<OtherScreeningHandle> {
        self.has_other_screening.then(|| {
            OtherScreeningHandle::new(PyOtherScreeningHook {
                py_obj: Arc::clone(&self.py_obj),
            })
        })
    }

    fn other_kap_get_handle(&self) -> Option<OtherKapGetHandle> {
        self.has_other_kap_get.then(|| {
            OtherKapGetHandle::new(PyOtherKapGetHook {
                py_obj: Arc::clone(&self.py_obj),
            })
        })
    }

    fn set_op_mono_factors_handle(&self) -> Option<SetOpMonoFactorsHandle> {
        self.has_set_op_mono_factors.then(|| {
            SetOpMonoFactorsHandle::new(PySetOpMonoFactorsHook {
                py_obj: Arc::clone(&self.py_obj),
            })
        })
    }

    fn other_surface_pt_handle(&self) -> Option<OtherSurfacePtHandle> {
        self.has_other_surface_pt.then(|| {
            OtherSurfacePtHandle::new(PyOtherSurfacePtHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }
}

fn set_binary_star_scalars(
    d: &Bound<'_, PyDict>,
    prefix: &str,
    star: &StarModel,
) -> PyResult<()> {
    let powers =
        spyres_star::state::core_boundaries::compute_power_categories(star)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cores = compute_core_masses(star);
    d.set_item(format!("{prefix}_star_age"), star.star_age)?;
    d.set_item(
        format!("{prefix}_log_lnuc"),
        safe_log10(powers.power_nuc_burn - powers.power_photo),
    )?;
    d.set_item(format!("{prefix}_log_l"), safe_log10(star.surface_l_lsun()))?;
    // `s% L_nuc_burn_total` (`star/private/report.f90:112`, in `Lsun`),
    // `s% L(1)` (`erg s^-1`) and `s% mstar_dot` (`g s^-1`) as read by
    // `binary/test_suite/double_bh/src/run_binary_extras.f90:172,197` and
    // `binary/test_suite/jdot_gr_check/src/run_binary_extras.f90:160`.
    d.set_item(format!("{prefix}_l_nuc_burn_total"), powers.power_nuc_burn)?;
    if let Some(&l_surf) = star.lum.first() {
        d.set_item(format!("{prefix}_l_surf"), l_surf)?;
    }
    d.set_item(format!("{prefix}_mstar_dot"), star.mstar_dot)?;
    d.set_item(
        format!("{prefix}_center_h1"),
        center_avg_x_by_name(star, "h1").map_err(to_py_err)?,
    )?;
    d.set_item(
        format!("{prefix}_center_he4"),
        center_avg_x_by_name(star, "he4").map_err(to_py_err)?,
    )?;
    d.set_item(
        format!("{prefix}_center_c12"),
        center_avg_x_by_name(star, "c12").map_err(to_py_err)?,
    )?;
    if let Some(y) = surface_iso_frac(star, "he4") {
        d.set_item(format!("{prefix}_surface_he4"), y)?;
    }
    d.set_item(format!("{prefix}_he_core_mass"), cores.he_core_mass)?;
    d.set_item(
        format!("{prefix}_omega_avg_surf"),
        eval_surf_avg_rotation_info(star).omega,
    )?;
    Ok(())
}

fn build_binary_snapshot<'py>(
    py: Python<'py>,
    bin: &BinarySystem,
    case_dir: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let initial_sep_cm = if bin.controls.initial_period_in_days > 0.0 {
        separation_from_period(
            bin.initial_mass_msun[0] * M_SUN,
            bin.initial_mass_msun[1] * M_SUN,
            bin.initial_binary_period_sec,
        )
    } else {
        bin.controls.initial_separation_in_rsuns * RSUN
    };
    let d = PyDict::new(py);
    d.set_item("model_number", bin.model_number)?;
    d.set_item("binary_age_yr", bin.binary_age_yr)?;
    d.set_item("separation", bin.separation)?;
    d.set_item("period", bin.period)?;
    d.set_item("eccentricity", bin.eccentricity)?;
    d.set_item("initial_period_sec", bin.initial_binary_period_sec)?;
    d.set_item("initial_separation_cm", initial_sep_cm)?;
    // The controls `b% initial_period_in_days` and
    // `b% initial_separation_in_Rsuns` exactly as set by the inlist; upstream
    // never rewrites them (`binary/private/binary_evolve.f90:106-108`).
    d.set_item(
        "initial_period_in_days",
        bin.controls.initial_period_in_days,
    )?;
    d.set_item(
        "initial_separation_in_rsuns",
        bin.controls.initial_separation_in_rsuns,
    )?;
    // The controls `b% m1` and `b% m2` (`Msun`) as set by the inlist, which
    // `jdot_gr_check` and `jdot_ml_check` read, as opposed to
    // `initial_mass_msun` (`binary_evolve.f90:73-85`).
    d.set_item("m1", bin.controls.m1_msun)?;
    d.set_item("m2", bin.controls.m2_msun)?;
    // `b% m(1:2)` in grams, ordered by star index.
    d.set_item("m", PyList::new(py, bin.star_masses_g())?)?;
    d.set_item("initial_mass_msun", PyList::new(py, bin.initial_mass_msun)?)?;
    d.set_item("initial_eccentricity", bin.controls.initial_eccentricity)?;
    d.set_item("angular_momentum_j", bin.angular_momentum_j)?;
    d.set_item("mtransfer_rate", bin.mtransfer_rate)?;
    d.set_item("step_mtransfer_rate", bin.step_mtransfer_rate)?;
    d.set_item("mass_transfer_alpha", bin.mass_transfer_alpha)?;
    d.set_item("mass_transfer_beta", bin.mass_transfer_beta)?;
    d.set_item("mass_transfer_delta", bin.mass_transfer_delta)?;
    d.set_item("mass_transfer_gamma", bin.mass_transfer_gamma)?;
    d.set_item("jdot", bin.jdot)?;
    d.set_item("rl", PyList::new(py, bin.rl_by_star())?)?;
    d.set_item(
        "rl_relative_gap",
        PyList::new(py, bin.rl_relative_gap_by_star())?,
    )?;
    d.set_item("point_mass_i", bin.point_mass_i)?;
    d.set_item("donor_i", bin.donor_i)?;
    d.set_item("ignore_rlof_flag", bin.ignore_rlof_flag)?;
    d.set_item("eq_initial_bh_mass", bin.eq_initial_bh_mass)?;
    let map_by_star = |pair: [f64; 2]| -> [f64; 2] {
        if bin.donor_i == 1 {
            pair
        } else {
            [pair[1], pair[0]]
        }
    };
    let mdot = &bin.last_mdot;
    d.set_item(
        "component_mdot",
        PyList::new(py, map_by_star(mdot.component_mdot))?,
    )?;
    d.set_item(
        "mdot_wind_transfer",
        PyList::new(py, map_by_star(mdot.mdot_wind_transfer))?,
    )?;
    d.set_item(
        "mdot_system_transfer",
        PyList::new(py, map_by_star(mdot.mdot_system_transfer))?,
    )?;
    d.set_item(
        "mdot_system_wind",
        PyList::new(py, map_by_star(mdot.mdot_system_wind))?,
    )?;
    d.set_item(
        "wind_xfer_fraction",
        PyList::new(py, map_by_star(mdot.wind_xfer_fraction))?,
    )?;
    d.set_item("mdot_edd", mdot.mdot_edd)?;
    d.set_item("mdot_edd_eta", mdot.mdot_edd_eta)?;
    d.set_item("accretion_luminosity", mdot.accretion_luminosity)?;
    d.set_item("donor_mass_msun", bin.donor.mstar / M_SUN)?;
    d.set_item("accretor_mass_msun", bin.accretor_mass_g() / M_SUN)?;
    d.set_item("case_dir", case_dir)?;
    set_user_controls(&d, &bin.donor.controls)?;
    if let Some(star1) = bin.star_slot_ref(1) {
        set_binary_star_scalars(&d, "s1", star1)?;
    }
    if let Some(star2) = bin.star_slot_ref(2) {
        set_binary_star_scalars(&d, "s2", star2)?;
    }
    Ok(d)
}

fn apply_binary_updates(
    bin: &mut BinarySystem,
    updates: &Bound<'_, PyDict>,
) -> PyResult<()> {
    if let Some(val) = updates.get_item("ignore_rlof_flag")? {
        bin.set_ignore_rlof_flag(val.extract::<bool>()?);
    }
    if let Some(val) = updates.get_item("point_mass_i")? {
        bin.set_point_mass_i(val.extract::<usize>()?)
            .map_err(to_py_err)?;
    }
    if let Some(val) = updates.get_item("eq_initial_bh_mass")? {
        bin.set_eq_initial_bh_mass(val.extract::<f64>()?);
    }
    if let Some(val) = updates.get_item("m1")? {
        bin.set_m1(val.extract::<f64>()?).map_err(to_py_err)?;
    }
    if let Some(val) = updates.get_item("m2")? {
        bin.set_m2(val.extract::<f64>()?).map_err(to_py_err)?;
    }
    if let Some(val) = updates.get_item("period_eccentricity")? {
        let (p_sec, ecc) = val.extract::<(f64, f64)>()?;
        bin.set_period_eccentricity(p_sec, ecc).map_err(to_py_err)?;
    }
    if let Some(val) = updates.get_item("separation_eccentricity")? {
        let (sep_cm, ecc) = val.extract::<(f64, f64)>()?;
        bin.set_separation_eccentricity(sep_cm, ecc)
            .map_err(to_py_err)?;
    }
    if let Some(val) = updates.get_item("max_implicit_abs_mdot")? {
        bin.controls.max_implicit_abs_mdot = val.extract::<f64>()?;
    }
    if let Some(val) = updates.get_item("terminate_if_l2_overflow")? {
        bin.controls.terminate_if_l2_overflow = val.extract::<bool>()?;
    }
    if let Some(val) = updates.get_item("delta_mdot_hard_limit")? {
        let lim = val.extract::<f64>()?;
        bin.donor.controls.mix_wind.delta_mdot_hard_limit = lim;
        if let BinaryCompanion::Star(s2) = &mut bin.companion {
            s2.controls.mix_wind.delta_mdot_hard_limit = lim;
        }
    }
    Ok(())
}

/// Converts a binary hook's return value into a [`BinaryExtrasAction`].
///
/// Binary hooks always use `default_terminate_code` (the hook's upstream
/// name), a message supplied with `terminate` is printed to stderr, and an
/// unrecognised action string is an error.
fn parse_binary_action(
    res: &Bound<'_, PyAny>,
    default_terminate_code: &str,
    bin: &mut BinarySystem,
) -> PyResult<BinaryExtrasAction> {
    if res.is_none() {
        return Ok(BinaryExtrasAction::KeepGoing);
    }
    let mut dict_msg: Option<String> = None;
    let action_str: String = if let Ok(tup) = res.cast::<PyTuple>() {
        if tup.len() != 2 {
            return Err(PyValueError::new_err(
                "expected 2-tuple from binary extras hook",
            ));
        }
        let second = tup.get_item(1)?;
        if let Ok(updates) = second.cast::<PyDict>() {
            apply_binary_updates(bin, updates)?;
            tup.get_item(0)?.extract::<String>()?
        } else {
            let first: String = tup.get_item(0)?.extract()?;
            let msg: String = second.extract()?;
            match first.as_str() {
                "terminate" => dict_msg = Some(msg),
                "error" => return Ok(BinaryExtrasAction::Error(msg)),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported binary action tuple tag '{first}' \
                         from {default_terminate_code}"
                    )));
                }
            }
            first
        }
    } else if let Ok(d) = res.cast::<PyDict>() {
        if let Some(updates) = d.get_item("updates")? {
            if let Ok(udict) = updates.cast::<PyDict>() {
                apply_binary_updates(bin, udict)?;
            } else if !updates.is_none() {
                return Err(PyValueError::new_err(format!(
                    "hook returned 'updates' of type {}; expected a dict",
                    updates.get_type().name()?
                )));
            }
        }
        if let Some(msg_obj) = d.get_item("message")? {
            if !msg_obj.is_none() {
                dict_msg = Some(msg_obj.extract::<String>()?);
            }
        }
        if let Some(act) = d.get_item("action")? {
            act.extract::<String>()?
        } else {
            String::from("keep_going")
        }
    } else {
        res.extract::<String>()?
    };

    match action_str.as_str() {
        "keep_going" => Ok(BinaryExtrasAction::KeepGoing),
        "redo" => Ok(BinaryExtrasAction::Redo),
        "retry" => Ok(BinaryExtrasAction::Retry),
        "error" => {
            Ok(BinaryExtrasAction::Error(dict_msg.unwrap_or_else(|| {
                String::from("error returned by binary extras hook")
            })))
        }
        "terminate" => {
            if let Some(msg) = dict_msg {
                eprintln!("{default_terminate_code}: {msg}");
            }
            Ok(BinaryExtrasAction::Terminate(
                default_terminate_code.to_string(),
            ))
        }
        other => Err(PyValueError::new_err(format!(
            "unrecognised action '{other}' returned by \
             {default_terminate_code}"
        ))),
    }
}

/// Thread-safe adapter forwarding [`BinaryExtras`] callbacks into a Python
/// test-side extras object while keeping per-step calls clone-free (`#148`).
#[allow(clippy::struct_excessive_bools)]
pub struct PyBinaryExtrasAdapter {
    py_obj: Py<PyAny>,
    startup_method: Option<&'static str>,
    after_evolve_method: Option<&'static str>,
    has_other_wind_msun_yr: bool,
    has_check_model: bool,
    has_finish_step: bool,
    has_extra_binary_history_columns: bool,
    has_extra_star_history_columns: bool,
    state: PyAdapterState,
}

impl PyBinaryExtrasAdapter {
    /// Wraps a Python binary extras object, caching available hook flags under the GIL.
    ///
    /// # Errors
    /// Returns [`PyErr`] if attribute inspection fails.
    pub fn new(py: Python<'_>, obj: Py<PyAny>) -> PyResult<Self> {
        let b = obj.bind(py);
        let startup_method = if b.hasattr("extras_binary_startup")? {
            Some("extras_binary_startup")
        } else if b.hasattr("startup")? {
            Some("startup")
        } else {
            None
        };
        let after_evolve_method = if b.hasattr("extras_binary_after_evolve")? {
            Some("extras_binary_after_evolve")
        } else if b.hasattr("after_evolve")? {
            Some("after_evolve")
        } else {
            None
        };
        Ok(Self {
            startup_method,
            after_evolve_method,
            has_other_wind_msun_yr: b.hasattr("other_wind_msun_yr")?,
            has_check_model: b.hasattr("check_model")?,
            has_finish_step: b.hasattr("finish_step")?,
            has_extra_binary_history_columns: b
                .hasattr("extra_binary_history_columns")?,
            has_extra_star_history_columns: b
                .hasattr("extra_star_history_columns")?,
            py_obj: obj,
            state: PyAdapterState::default(),
        })
    }

    /// Consumes any deferred error raised in non-`Result` [`BinaryExtras`] hooks.
    ///
    /// # Errors
    /// Returns [`PyRuntimeError`] if any callback previously raised a Python exception.
    pub fn take_pending_py_err(&self) -> PyResult<()> {
        self.state.take_pending_py_err()
    }

    fn call_action_hook(
        &mut self,
        enabled: bool,
        method: &str,
        default_terminate: &str,
        bin: &mut BinarySystem,
    ) -> BinaryExtrasAction {
        if let Some(msg) = self.state.take_pending_msg() {
            return BinaryExtrasAction::Error(msg);
        }
        if !enabled {
            return BinaryExtrasAction::KeepGoing;
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_binary_snapshot(py, bin, &case_dir) {
                Ok(s) => s,
                Err(e) => {
                    return BinaryExtrasAction::Error(format!(
                        "{method}: {}",
                        format_py_err(py, &e)
                    ));
                }
            };
            match self.py_obj.bind(py).call_method1(method, (snap,)) {
                Ok(res) => parse_binary_action(&res, default_terminate, bin)
                    .unwrap_or_else(|e| {
                        BinaryExtrasAction::Error(format!(
                            "{method}: {}",
                            format_py_err(py, &e)
                        ))
                    }),
                Err(e) => BinaryExtrasAction::Error(format!(
                    "{method}: {}",
                    format_py_err(py, &e)
                )),
            }
        })
    }
}

impl BinaryExtras for PyBinaryExtrasAdapter {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.state.set_staged_case_dir(case_dir);
    }

    fn startup(
        &mut self,
        bin: &mut BinarySystem,
        restart: bool,
    ) -> BinaryExtrasAction {
        if let Some(msg) = self.state.take_pending_msg() {
            return BinaryExtrasAction::Error(msg);
        }
        let Some(method) = self.startup_method else {
            return BinaryExtrasAction::KeepGoing;
        };
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_binary_snapshot(py, bin, &case_dir) {
                Ok(s) => s,
                Err(e) => {
                    return BinaryExtrasAction::Error(format!(
                        "{method}: {}",
                        format_py_err(py, &e)
                    ));
                }
            };
            match self.py_obj.bind(py).call_method1(method, (snap, restart)) {
                Ok(res) => {
                    parse_binary_action(&res, "extras_binary_startup", bin)
                        .unwrap_or_else(|e| {
                            BinaryExtrasAction::Error(format!(
                                "{method}: {}",
                                format_py_err(py, &e)
                            ))
                        })
                }
                Err(e) => BinaryExtrasAction::Error(format!(
                    "{method}: {}",
                    format_py_err(py, &e)
                )),
            }
        })
    }

    fn after_evolve(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let Some(method) = self.after_evolve_method else {
            return Ok(());
        };
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_binary_snapshot(py, bin, &case_dir)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            self.py_obj
                .bind(py)
                .call_method1(method, (snap,))
                .map(|_| ())
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "{method}: {}",
                        format_py_err(py, &e)
                    ))
                })
        })
    }

    fn other_wind_msun_yr(
        &mut self,
        star: &StarModel,
        star_idx: usize,
        ignore_rlof_flag: bool,
    ) -> Result<Option<f64>, StarError> {
        let l1 = cached_photosphere_info(star)?.l_lsun * LSUN;
        let m1 = star.mstar;
        let t1 = star.teff;
        let r1 = (l1 / (PI * CRAD * CLIGHT * t1 * t1 * t1 * t1)).sqrt();
        self.other_wind_msun_yr_with_surface(
            star,
            star_idx,
            ignore_rlof_flag,
            l1,
            m1,
            r1,
            t1,
        )
    }

    fn other_wind_msun_yr_with_surface(
        &mut self,
        star: &StarModel,
        star_idx: usize,
        ignore_rlof_flag: bool,
        l1: f64,
        m1: f64,
        r1: f64,
        t1: f64,
    ) -> Result<Option<f64>, StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_wind_msun_yr {
            return Ok(None);
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, star, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1(
                    "other_wind_msun_yr",
                    (snap, star_idx, ignore_rlof_flag, l1, m1, r1, t1),
                )
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_wind_msun_yr: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                Ok(None)
            } else {
                res.extract::<f64>()
                    .map(Some)
                    .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))
            }
        })
    }

    fn check_model(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        self.call_action_hook(
            self.has_check_model,
            "check_model",
            "extras_binary_check_model",
            bin,
        )
    }

    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        self.call_action_hook(
            self.has_finish_step,
            "finish_step",
            "extras_binary_finish_step",
            bin,
        )
    }

    fn extra_binary_history_columns(
        &self,
        bin: &BinarySystem,
    ) -> Vec<(String, f64)> {
        if !self.has_extra_binary_history_columns {
            return Vec::new();
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_binary_snapshot(py, bin, &case_dir) {
                Ok(s) => s,
                Err(e) => {
                    self.state.record_py_err(
                        "extra_binary_history_columns",
                        format_py_err(py, &e),
                    );
                    return Vec::new();
                }
            };
            match self
                .py_obj
                .bind(py)
                .call_method1("extra_binary_history_columns", (snap,))
            {
                Ok(res) => {
                    res.extract::<Vec<(String, f64)>>().unwrap_or_else(|e| {
                        self.state.record_py_err(
                            "extra_binary_history_columns",
                            format_py_err(py, &e),
                        );
                        Vec::new()
                    })
                }
                Err(e) => {
                    self.state.record_py_err(
                        "extra_binary_history_columns",
                        format_py_err(py, &e),
                    );
                    Vec::new()
                }
            }
        })
    }

    fn extra_star_history_columns(
        &self,
        bin: &BinarySystem,
        star_idx: usize,
    ) -> Vec<(String, f64)> {
        if !self.has_extra_star_history_columns {
            return Vec::new();
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_binary_snapshot(py, bin, &case_dir) {
                Ok(s) => s,
                Err(e) => {
                    self.state.record_py_err(
                        "extra_star_history_columns",
                        format_py_err(py, &e),
                    );
                    return Vec::new();
                }
            };
            match self
                .py_obj
                .bind(py)
                .call_method1("extra_star_history_columns", (snap, star_idx))
            {
                Ok(res) => {
                    res.extract::<Vec<(String, f64)>>().unwrap_or_else(|e| {
                        self.state.record_py_err(
                            "extra_star_history_columns",
                            format_py_err(py, &e),
                        );
                        Vec::new()
                    })
                }
                Err(e) => {
                    self.state.record_py_err(
                        "extra_star_history_columns",
                        format_py_err(py, &e),
                    );
                    Vec::new()
                }
            }
        })
    }
}

/// Runs `run` with the extras object adapted as [`StarExtras`].
///
/// The run proceeds with the GIL released: every adapter hook attaches to
/// Python itself, and the per-cell hooks (`other_screening`,
/// `other_kap_get`) are called from the parallel microphysics loops, whose
/// worker threads could not attach while this thread held the GIL.
pub(crate) fn run_with_star_extras<T, F>(
    py: Python<'_>,
    extras: Option<Py<PyAny>>,
    run: F,
) -> PyResult<T>
where
    F: FnOnce(&mut dyn StarExtras) -> Result<T, StarError> + Send,
    T: Send,
{
    let Some(obj) = extras else {
        let mut default = DefaultStarExtras;
        return run(&mut default).map_err(to_py_err);
    };
    let mut adapter = PyStarExtrasAdapter::new(py, obj)?;
    match py.detach(|| run(&mut adapter)) {
        Ok(val) => {
            adapter.take_pending_py_err()?;
            Ok(val)
        }
        Err(err) => {
            adapter.take_pending_py_err()?;
            Err(to_py_err(err))
        }
    }
}

pub(crate) fn run_with_binary_extras<T, F>(
    py: Python<'_>,
    extras: Option<Py<PyAny>>,
    run: F,
) -> PyResult<T>
where
    F: FnOnce(&mut dyn BinaryExtras) -> Result<T, StarError>,
{
    let Some(obj) = extras else {
        let mut default = DefaultBinaryExtras;
        return run(&mut default).map_err(to_py_err);
    };
    let mut adapter = PyBinaryExtrasAdapter::new(py, obj)?;
    match run(&mut adapter) {
        Ok(val) => {
            adapter.take_pending_py_err()?;
            Ok(val)
        }
        Err(err) => {
            adapter.take_pending_py_err()?;
            Err(to_py_err(err))
        }
    }
}

/// Builds the general MESA `star_info` extras snapshot dictionary for a
/// [`PyStarModel`] without running a full trace (`#148`, `#231`).
///
/// # Errors
/// Returns [`PyErr`] if Python dictionary or NumPy array construction fails.
#[pyfunction]
#[pyo3(signature = (model, case_dir = "", include_history = true))]
pub fn star_extras_snapshot<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyStarModel>,
    case_dir: &str,
    include_history: bool,
) -> PyResult<Bound<'py, PyDict>> {
    build_star_snapshot(py, &model.inner, case_dir, include_history)
}

/// Applies a general MESA star extras update dictionary onto a [`PyStarModel`]
/// in place (`#148`, `#231`).
///
/// # Errors
/// Returns [`PyValueError`] when `updates` contains an unrecognized key or an
/// invalid control value (such as an unknown `atm_t_tau_relation` string).
#[pyfunction]
pub fn star_apply_extras_updates(
    mut model: PyRefMut<'_, PyStarModel>,
    updates: &Bound<'_, PyDict>,
) -> PyResult<()> {
    apply_star_updates(&mut model.inner, updates)
}

/// Builds the general MESA `binary_info` extras snapshot dictionary for a
/// [`PyBinarySystem`] without running a full trace (`#148`, `#231`).
///
/// # Errors
/// Returns [`PyErr`] if Python dictionary construction fails.
#[pyfunction]
#[pyo3(signature = (bin, case_dir = ""))]
pub fn binary_extras_snapshot<'py>(
    py: Python<'py>,
    bin: PyRef<'_, PyBinarySystem>,
    case_dir: &str,
) -> PyResult<Bound<'py, PyDict>> {
    build_binary_snapshot(py, &bin.inner, case_dir)
}

/// Registers test-side extras context types and full `GYRE` mode helpers on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRspBuildContext>()?;
    m.add_class::<PreLoadStarState>()?;
    m.add_function(wrap_pyfunction!(star_solve_gyre_mesa_modes_full, m)?)?;
    m.add_function(wrap_pyfunction!(star_extras_snapshot, m)?)?;
    m.add_function(wrap_pyfunction!(star_apply_extras_updates, m)?)?;
    m.add_function(wrap_pyfunction!(binary_extras_snapshot, m)?)?;
    Ok(())
}

#[cfg(test)]
mod surface_cut_tests {
    use super::*;

    #[test]
    fn failed_surface_cut_terminates_like_an_extras_finish_step_terminate() {
        let dir = surface_cut_directive(
            ExtrasDirective::KeepGoing,
            514,
            Err(StarError::ConvergenceFailure(String::from("relax failed"))),
        );
        assert!(matches!(
            dir,
            ExtrasDirective::Terminate(ref code) if code == "extras_finish_step"
        ));
    }

    #[test]
    fn failed_surface_cut_keeps_the_hooks_own_terminate_code() {
        let dir = surface_cut_directive(
            ExtrasDirective::Terminate(String::from("xtra1")),
            514,
            Err(StarError::ConvergenceFailure(String::from("relax failed"))),
        );
        assert!(matches!(
            dir,
            ExtrasDirective::Terminate(ref code) if code == "xtra1"
        ));
    }

    #[test]
    fn unported_surface_cut_path_is_an_explicit_error_not_a_terminate() {
        let dir = surface_cut_directive(
            ExtrasDirective::KeepGoing,
            2,
            Err(StarError::InvalidInput(String::from("not ported (#153)"))),
        );
        assert!(matches!(
            dir,
            ExtrasDirective::Error(ref msg) if msg.contains("#153")
        ));
    }

    #[test]
    fn successful_surface_cut_returns_the_hooks_directive() {
        let dir =
            surface_cut_directive(ExtrasDirective::KeepGoing, 514, Ok(()));
        assert!(matches!(dir, ExtrasDirective::KeepGoing));
    }
}

#[cfg(test)]
mod need_to_save_profiles_tests {
    use super::*;
    use spyres_star::{load_zams_model, StarJobControls};

    /// `need_to_save_profiles_now` must follow `s% doing_first_model_of_run`
    /// (`star/private/do_one_utils.f90:1524-1535`) rather than falling back to
    /// `generations == 2 && model_number_old == init_model_number`, which would
    /// falsely trigger step-1 profile writes after a post-init relax cleared
    /// `doing_first_model_of_run` (`#1013`).
    #[test]
    fn eval_need_to_save_profiles_now_follows_doing_first_model_of_run_not_counters(
    ) {
        let mut model = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                initial_z: 0.02,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS");
        model.controls.output.write_profiles_flag = true;
        model.controls.output.profile_interval = 10;
        model.controls.output.profile_model = -1;
        model.init_model_number = 0;
        model.model_number_old = 0;
        model.model_number = 1;
        model.generations = 2;
        model.aux.step_hist.termination_code = None;

        model.doing_first_model_of_run = true;
        assert!(eval_need_to_save_profiles_now(&model, true));
        assert!(!eval_need_to_save_profiles_now(&model, false));

        model.doing_first_model_of_run = false;
        assert!(
            !eval_need_to_save_profiles_now(&model, true),
            "cleared doing_first_model_of_run must not fall back to generation/model counters"
        );

        model.model_number = 10;
        assert!(eval_need_to_save_profiles_now(&model, true));

        model.model_number = 3;
        model.controls.output.profile_model = 3;
        assert!(eval_need_to_save_profiles_now(&model, true));

        model.controls.output.profile_model = -1;
        model.aux.step_hist.termination_code = Some(String::from("max_age"));
        assert!(eval_need_to_save_profiles_now(&model, true));
    }
}
