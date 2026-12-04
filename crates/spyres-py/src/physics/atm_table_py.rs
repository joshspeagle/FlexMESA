// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` bindings for `spyres-atm` tabulated photosphere boundary conditions
//! and blending (`eval_table`, `eval_table_atm`, spline slices).

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_atm::{
    eval_table, eval_table_atm, get_table_alfa_beta, get_table_base,
    get_table_id, AtmTables, ATM_TABLE_PHOTOSPHERE,
};
use spyres_eos::{EosConfig, HelmTable};

use super::atm_t_tau_py::{
    eval_eos_callback, eval_kap_callback, make_kap_cfg, to_py_err,
    unpack_atm_eval, unpack_opt_comp, AtmEvalTuple,
};

type AtmSplineTuple<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    bool,
    bool,
    Bound<'py, PyArray2<f64>>,
);
/// Evaluates a tabulated model atmosphere (`eval_table`).
#[pyfunction]
pub fn atm_eval_table(
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    id: i32,
    z: f64,
    skip_partials: bool,
    teff: f64,
) -> PyResult<AtmEvalTuple> {
    let out = eval_table(l, r, m, cgrav, id, z, skip_partials, teff)
        .map_err(to_py_err)?;
    Ok(unpack_atm_eval(out))
}

/// Evaluates blending weights $(\alpha, \beta)$ between grey and table atmospheres.
#[pyfunction]
pub fn atm_get_table_alfa_beta(
    l: f64,
    teff: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    id: i32,
) -> PyResult<(f64, f64)> {
    get_table_alfa_beta(l, teff, r, m, cgrav, id).map_err(to_py_err)
}

/// Returns the base optical depth $\tau_{\mathrm{base}}$ of an atmosphere table ID.
#[pyfunction]
pub fn atm_get_table_base(id: i32) -> PyResult<f64> {
    get_table_base(id).map_err(to_py_err)
}
/// Evaluates `eval_table` across `n_zones` surface boundary conditions,
/// returning an `(n_zones, 11)` array.
#[pyfunction]
#[pyo3(signature = (l, r, m, cgrav, id, z, skip_partials, teff, parallel=true))]
pub fn atm_eval_table_zones<'py>(
    py: Python<'py>,
    l: PyReadonlyArray1<'py, f64>,
    r: PyReadonlyArray1<'py, f64>,
    m: PyReadonlyArray1<'py, f64>,
    cgrav: f64,
    id: i32,
    z: f64,
    skip_partials: bool,
    teff: PyReadonlyArray1<'py, f64>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let l_v = l.as_slice()?.to_vec();
    let r_v = r.as_slice()?.to_vec();
    let m_v = m.as_slice()?.to_vec();
    let t_v = teff.as_slice()?.to_vec();
    let nz = l_v.len();
    if r_v.len() != nz || m_v.len() != nz || t_v.len() != nz {
        return Err(PyValueError::new_err(
            "l, r, m, and teff must have equal length",
        ));
    }
    let out_arr =
        crate::eval_batch_2d::<11, _>(py, nz, parallel, 16, move |k| {
            match eval_table(
                l_v[k],
                r_v[k],
                m_v[k],
                cgrav,
                id,
                z,
                skip_partials,
                t_v[k],
            ) {
                Ok(out) => [
                    out.ln_t,
                    out.dln_t_dl,
                    out.dln_t_dln_r,
                    out.dln_t_dln_m,
                    out.dln_t_dln_kap,
                    out.ln_p,
                    out.dln_p_dl,
                    out.dln_p_dln_r,
                    out.dln_p_dln_m,
                    out.dln_p_dln_kap,
                    out.kap,
                ],
                Err(_) => [f64::NAN; 11],
            }
        })?;
    if out_arr.readonly().as_slice()?.iter().any(|v| v.is_nan()) {
        return Err(PyValueError::new_err("atm_eval_table_zones failed"));
    }
    Ok(out_arr)
}

/// Returns `(logg_array, teff_array, iling, ilint, pgas_coeffs)` for the solar
/// metallicity (`log_z == 0.0`) slice of `ATM_TABLE_PHOTOSPHERE`.
#[pyfunction]
pub fn atm_table_photosphere_zsol_spline<'py>(
    py: Python<'py>,
) -> PyResult<AtmSplineTuple<'py>> {
    let ai = AtmTables::builtin()
        .get_info(ATM_TABLE_PHOTOSPHERE)
        .map_err(to_py_err)?;
    let iz = ai
        .log_z
        .iter()
        .position(|&lz| lz.abs() < 1.0e-12)
        .ok_or_else(|| PyValueError::new_err("missing log_z == 0.0 slice"))?;
    let n_cells = ai.ng * ai.nt;
    let mut flat = Vec::with_capacity(n_cells * 4);
    for c4 in &ai.pgas_splines[iz] {
        flat.extend_from_slice(c4);
    }
    Ok((
        PyArray1::from_slice(py, &ai.logg_array),
        PyArray1::from_slice(py, &ai.teff_array),
        ai.iling,
        ai.ilint,
        PyArray1::from_vec(py, flat).reshape([n_cells, 4])?,
    ))
}
/// Maps an `atm_table` name (`'tau_100'`, `'tau_10'`, `'tau_1'`, `'tau_1m1'`,
/// `'photosphere'`, `'WD_tau_25'`, `'DB_WD_tau_25'`) to its integer ID.
#[pyfunction]
pub fn atm_get_table_id(name: &str) -> PyResult<i32> {
    get_table_id(name).map_err(to_py_err)
}
/// Evaluates a tabulated model atmosphere with upstream `atm_off_table_option`
/// blending (`eval_table_atm`), returning `(eval_tuple, tau_base)`.
#[pyfunction]
#[pyo3(signature = (
    l, r, m, cgrav, atm_table, z, tau_factor, atm_off_table_option,
    t_tau_relation, t_tau_opacity, kap_guess, pextra_factor,
    errtol, max_iters, max_steps, skip_partials, teff,
    chem_id=None, xa=None, zbase=0.02, low_t_option="low_t_fa05_gs98"
))]
pub fn atm_eval_table_atm(
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    atm_table: &str,
    z: f64,
    tau_factor: f64,
    atm_off_table_option: &str,
    t_tau_relation: &str,
    t_tau_opacity: &str,
    kap_guess: f64,
    pextra_factor: f64,
    errtol: f64,
    max_iters: usize,
    max_steps: usize,
    skip_partials: bool,
    teff: f64,
    chem_id: Option<Vec<usize>>,
    xa: Option<PyReadonlyArray1<'_, f64>>,
    zbase: f64,
    low_t_option: &str,
) -> PyResult<(AtmEvalTuple, f64)> {
    let (cid_vec, xa_vec) = unpack_opt_comp(chem_id, xa)?;
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let eos_cfg = EosConfig::default();
    let kap_cfg = make_kap_cfg(zbase, low_t_option)?;
    let (out, tau_base) = eval_table_atm(
        l,
        r,
        m,
        cgrav,
        atm_table,
        z,
        tau_factor,
        atm_off_table_option,
        t_tau_relation,
        t_tau_opacity,
        kap_guess,
        pextra_factor,
        |ln_p, ln_t| {
            eval_eos_callback(ht, &eos_cfg, &cid_vec, &xa_vec, ln_p, ln_t)
        },
        |ln_rho, ln_t, eos| {
            eval_kap_callback(&kap_cfg, &cid_vec, &xa_vec, ln_rho, ln_t, eos)
        },
        errtol,
        max_iters,
        max_steps,
        skip_partials,
        teff,
    )
    .map_err(to_py_err)?;
    Ok((unpack_atm_eval(out), tau_base))
}

/// Registers tabulated atmosphere boundary condition bindings on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(atm_eval_table, m)?)?;
    m.add_function(wrap_pyfunction!(atm_eval_table_atm, m)?)?;
    m.add_function(wrap_pyfunction!(atm_eval_table_zones, m)?)?;
    m.add_function(wrap_pyfunction!(atm_table_photosphere_zsol_spline, m)?)?;
    m.add_function(wrap_pyfunction!(atm_get_table_alfa_beta, m)?)?;
    m.add_function(wrap_pyfunction!(atm_get_table_base, m)?)?;
    m.add_function(wrap_pyfunction!(atm_get_table_id, m)?)?;
    Ok(())
}
