// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` bindings for `spyres-eos` (`eosDT_get` 7-level cascade, `eosPT_get`,
//! `eos_gamma_de_get`, and `DT`/`PT` inverse root solvers).

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_const::LN10;
use spyres_eos::{
    eos_dt_get, eos_dt_get_rho, eos_dt_get_t, eos_gamma_de_get, eos_pt_get,
    eos_pt_get_pgas, eos_pt_get_t, eos_pt_get_with_linear, EosConfig,
    HelmTable,
};

use crate::physics::eos_pc_skye_py::parse_mixing_rule;
use crate::physics::eos_py::{into_py_eos_tuple, PyEosTuple};

type PyPtTuple<'py> = (
    f64,
    f64,
    f64,
    f64,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

type PyInvTuple<'py> = (
    f64,
    f64,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

#[allow(clippy::too_many_arguments)]
fn build_eos_config(
    use_skye: bool,
    use_pc: bool,
    pc_use_gamma_limit: bool,
    skye_solid_mixing_rule: &str,
    use_cms: bool,
    use_free_eos: bool,
    use_opal_scvh: bool,
) -> PyResult<EosConfig> {
    let mut cfg = EosConfig {
        use_cms,
        use_skye,
        use_pc,
        use_free_eos,
        use_opal_scvh,
        ..EosConfig::default()
    };
    cfg.pc.pc_use_gamma_limit_instead_of_t = pc_use_gamma_limit;
    cfg.skye.skye_solid_mixing_rule =
        parse_mixing_rule(skye_solid_mixing_rule)?;
    Ok(cfg)
}

/// Evaluates the unified top-level `eosDT_get` 7-level cascade (`CMS -> Skye ->
/// PC -> FreeEOS -> OPAL/SCVH -> HELM -> ideal`) at `(rho, temp, chem_id, xa)`.
#[pyfunction]
#[pyo3(signature = (
    rho,
    temp,
    chem_id,
    xa,
    use_skye=true,
    use_pc=false,
    pc_use_gamma_limit=true,
    skye_solid_mixing_rule="PC",
    use_cms=false,
    use_free_eos=true,
    use_opal_scvh=true
))]
#[allow(clippy::too_many_arguments)]
pub fn eos_eval_dt_get<'py>(
    py: Python<'py>,
    rho: f64,
    temp: f64,
    chem_id: Vec<usize>,
    xa: PyReadonlyArray1<'py, f64>,
    use_skye: bool,
    use_pc: bool,
    pc_use_gamma_limit: bool,
    skye_solid_mixing_rule: &str,
    use_cms: bool,
    use_free_eos: bool,
    use_opal_scvh: bool,
) -> PyResult<PyEosTuple<'py>> {
    let xa_s = xa
        .as_slice()
        .map_err(|_| PyValueError::new_err("xa must be contiguous"))?;
    if !rho.is_finite() || rho <= 0.0 || !temp.is_finite() || temp <= 0.0 {
        return Err(PyValueError::new_err(
            "eos_eval_dt_get requires positive finite rho and temp",
        ));
    }
    let cfg = build_eos_config(
        use_skye,
        use_pc,
        pc_use_gamma_limit,
        skye_solid_mixing_rule,
        use_cms,
        use_free_eos,
        use_opal_scvh,
    )?;
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let out = eos_dt_get(ht, rho, temp, &chem_id, xa_s, &cfg)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(into_py_eos_tuple(py, &out))
}

/// Evaluates `eosPT_get` at `(pgas, temp, chem_id, xa)`.
#[pyfunction]
#[pyo3(signature = (
    pgas,
    temp,
    chem_id,
    xa,
    use_skye=true,
    use_pc=false,
    pc_use_gamma_limit=true,
    skye_solid_mixing_rule="PC",
    use_cms=false,
    use_free_eos=true,
    use_opal_scvh=true,
    log_pgas=None,
    log_t=None
))]
#[allow(clippy::too_many_arguments)]
pub fn eos_eval_pt_get<'py>(
    py: Python<'py>,
    pgas: f64,
    temp: f64,
    chem_id: Vec<usize>,
    xa: PyReadonlyArray1<'py, f64>,
    use_skye: bool,
    use_pc: bool,
    pc_use_gamma_limit: bool,
    skye_solid_mixing_rule: &str,
    use_cms: bool,
    use_free_eos: bool,
    use_opal_scvh: bool,
    log_pgas: Option<f64>,
    log_t: Option<f64>,
) -> PyResult<PyPtTuple<'py>> {
    let xa_s = xa
        .as_slice()
        .map_err(|_| PyValueError::new_err("xa must be contiguous"))?;
    if !pgas.is_finite()
        || pgas <= 0.0
        || !temp.is_finite()
        || temp <= 0.0
        || log_pgas.is_some_and(|v| !v.is_finite())
        || log_t.is_some_and(|v| !v.is_finite())
    {
        return Err(PyValueError::new_err(
            "eos_eval_pt_get requires positive finite pgas, temp, and finite log overrides",
        ));
    }
    let cfg = build_eos_config(
        use_skye,
        use_pc,
        pc_use_gamma_limit,
        skye_solid_mixing_rule,
        use_cms,
        use_free_eos,
        use_opal_scvh,
    )?;
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let pt = if log_pgas.is_none() && log_t.is_none() {
        eos_pt_get(
            ht,
            &chem_id,
            xa_s,
            spyres_math::log10(pgas),
            spyres_math::log10(temp),
            &cfg,
        )
    } else {
        eos_pt_get_with_linear(
            ht,
            &chem_id,
            xa_s,
            log_pgas.unwrap_or_else(|| spyres_math::log10(pgas)),
            log_t.unwrap_or_else(|| spyres_math::log10(temp)),
            Some(pgas),
            Some(temp),
            &cfg,
        )
    }
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (res, d_dlnd, d_dln_t) = into_py_eos_tuple(py, &pt.eos);
    Ok((
        pt.rho,
        pt.log10_rho,
        pt.dln_rho_dln_pgas_const_t,
        pt.dln_rho_dln_t_const_pgas,
        res,
        d_dlnd,
        d_dln_t,
    ))
}
/// Evaluates `eosDT_get_T` solving for `T` at fixed `rho` and
/// `res[which_other] == other_value`.
#[pyfunction]
#[pyo3(signature = (
    rho,
    which_other,
    other_value,
    chem_id,
    xa,
    log_t_guess=6.0,
    use_skye=true,
    use_pc=false,
    use_cms=false,
    use_free_eos=true,
    use_opal_scvh=true,
    logt_tol=None,
    other_tol=None
))]
#[allow(clippy::too_many_arguments)]
pub fn eos_eval_dt_get_t<'py>(
    py: Python<'py>,
    rho: f64,
    which_other: isize,
    other_value: f64,
    chem_id: Vec<usize>,
    xa: PyReadonlyArray1<'py, f64>,
    log_t_guess: f64,
    use_skye: bool,
    use_pc: bool,
    use_cms: bool,
    use_free_eos: bool,
    use_opal_scvh: bool,
    logt_tol: Option<f64>,
    other_tol: Option<f64>,
) -> PyResult<PyInvTuple<'py>> {
    let xa_s = xa
        .as_slice()
        .map_err(|_| PyValueError::new_err("xa must be contiguous"))?;
    if !rho.is_finite()
        || rho <= 0.0
        || !other_value.is_finite()
        || !log_t_guess.is_finite()
    {
        return Err(PyValueError::new_err(
            "eos_eval_dt_get_t requires positive finite rho and finite targets",
        ));
    }
    let cfg = build_eos_config(
        use_skye,
        use_pc,
        true,
        "PC",
        use_cms,
        use_free_eos,
        use_opal_scvh,
    )?;
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let inv = eos_dt_get_t(
        ht,
        &chem_id,
        xa_s,
        spyres_math::log10(rho),
        which_other,
        other_value,
        log_t_guess,
        logt_tol.unwrap_or(1.0e-12),
        other_tol.unwrap_or(1.0e-12),
        100,
        &cfg,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (res, d_dlnd, d_dln_t) = into_py_eos_tuple(py, &inv.eos);
    Ok((inv.linear_result, inv.log10_result, res, d_dlnd, d_dln_t))
}

/// Evaluates `eosDT_get_Rho` solving for `rho` at fixed `temp` and
/// `res[which_other] == other_value`.
#[pyfunction]
#[pyo3(signature = (
    temp,
    which_other,
    other_value,
    chem_id,
    xa,
    log_rho_guess=0.0,
    use_skye=true,
    use_pc=false,
    use_cms=false,
    use_free_eos=true,
    use_opal_scvh=true,
    logrho_tol=None,
    other_tol=None
))]
#[allow(clippy::too_many_arguments)]
pub fn eos_eval_dt_get_rho<'py>(
    py: Python<'py>,
    temp: f64,
    which_other: isize,
    other_value: f64,
    chem_id: Vec<usize>,
    xa: PyReadonlyArray1<'py, f64>,
    log_rho_guess: f64,
    use_skye: bool,
    use_pc: bool,
    use_cms: bool,
    use_free_eos: bool,
    use_opal_scvh: bool,
    logrho_tol: Option<f64>,
    other_tol: Option<f64>,
) -> PyResult<PyInvTuple<'py>> {
    let xa_s = xa
        .as_slice()
        .map_err(|_| PyValueError::new_err("xa must be contiguous"))?;
    if !temp.is_finite()
        || temp <= 0.0
        || !other_value.is_finite()
        || !log_rho_guess.is_finite()
    {
        return Err(PyValueError::new_err(
            "eos_eval_dt_get_rho requires positive finite temp and finite targets",
        ));
    }
    let cfg = build_eos_config(
        use_skye,
        use_pc,
        true,
        "PC",
        use_cms,
        use_free_eos,
        use_opal_scvh,
    )?;
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let inv = eos_dt_get_rho(
        ht,
        &chem_id,
        xa_s,
        spyres_math::log10(temp),
        which_other,
        other_value,
        log_rho_guess,
        logrho_tol.unwrap_or(1.0e-12),
        other_tol.unwrap_or(1.0e-12),
        100,
        &cfg,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (res, d_dlnd, d_dln_t) = into_py_eos_tuple(py, &inv.eos);
    Ok((inv.linear_result, inv.log10_result, res, d_dlnd, d_dln_t))
}

/// Evaluates `eosPT_get_T` solving for `T` at fixed `pgas` and
/// `res[which_other] == other_value`.
#[pyfunction]
#[pyo3(signature = (
    pgas,
    which_other,
    other_value,
    chem_id,
    xa,
    log_t_guess=6.0,
    use_skye=true,
    use_pc=false,
    use_cms=false,
    use_free_eos=true,
    use_opal_scvh=true
))]
#[allow(clippy::too_many_arguments)]
pub fn eos_eval_pt_get_t<'py>(
    py: Python<'py>,
    pgas: f64,
    which_other: usize,
    other_value: f64,
    chem_id: Vec<usize>,
    xa: PyReadonlyArray1<'py, f64>,
    log_t_guess: f64,
    use_skye: bool,
    use_pc: bool,
    use_cms: bool,
    use_free_eos: bool,
    use_opal_scvh: bool,
) -> PyResult<PyInvTuple<'py>> {
    let xa_s = xa
        .as_slice()
        .map_err(|_| PyValueError::new_err("xa must be contiguous"))?;
    if !pgas.is_finite()
        || pgas <= 0.0
        || !other_value.is_finite()
        || !log_t_guess.is_finite()
    {
        return Err(PyValueError::new_err(
            "eos_eval_pt_get_t requires positive finite pgas and finite targets",
        ));
    }
    let cfg = build_eos_config(
        use_skye,
        use_pc,
        true,
        "PC",
        use_cms,
        use_free_eos,
        use_opal_scvh,
    )?;
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let inv = eos_pt_get_t(
        ht,
        &chem_id,
        xa_s,
        spyres_math::log10(pgas),
        which_other,
        other_value,
        log_t_guess,
        1.0e-8,
        LN10 * 1.0e-8,
        100,
        &cfg,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (res, d_dlnd, d_dln_t) = into_py_eos_tuple(py, &inv.pt.eos);
    Ok((inv.linear_result, inv.log10_result, res, d_dlnd, d_dln_t))
}

/// Evaluates `eosPT_get_Pgas` solving for `pgas` at fixed `temp` and
/// `res[which_other] == other_value`.
#[pyfunction]
#[pyo3(signature = (
    temp,
    which_other,
    other_value,
    chem_id,
    xa,
    log_pgas_guess=10.0,
    use_skye=true,
    use_pc=false,
    use_cms=false,
    use_free_eos=true,
    use_opal_scvh=true
))]
#[allow(clippy::too_many_arguments)]
pub fn eos_eval_pt_get_pgas<'py>(
    py: Python<'py>,
    temp: f64,
    which_other: usize,
    other_value: f64,
    chem_id: Vec<usize>,
    xa: PyReadonlyArray1<'py, f64>,
    log_pgas_guess: f64,
    use_skye: bool,
    use_pc: bool,
    use_cms: bool,
    use_free_eos: bool,
    use_opal_scvh: bool,
) -> PyResult<PyInvTuple<'py>> {
    let xa_s = xa
        .as_slice()
        .map_err(|_| PyValueError::new_err("xa must be contiguous"))?;
    if !temp.is_finite()
        || temp <= 0.0
        || !other_value.is_finite()
        || !log_pgas_guess.is_finite()
    {
        return Err(PyValueError::new_err(
            "eos_eval_pt_get_pgas requires positive finite temp and finite targets",
        ));
    }
    let cfg = build_eos_config(
        use_skye,
        use_pc,
        true,
        "PC",
        use_cms,
        use_free_eos,
        use_opal_scvh,
    )?;
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let inv = eos_pt_get_pgas(
        ht,
        &chem_id,
        xa_s,
        spyres_math::log10(temp),
        which_other,
        other_value,
        log_pgas_guess,
        1.0e-8,
        LN10 * 1.0e-8,
        100,
        &cfg,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (res, d_dlnd, d_dln_t) = into_py_eos_tuple(py, &inv.pt.eos);
    Ok((inv.linear_result, inv.log10_result, res, d_dlnd, d_dln_t))
}

/// Evaluates the closed-form ideal $\gamma$-law $(\rho, E)$ inverse solver
/// `eos_gamma_DE_get(abar, zbar, rho, energy, gamma)`.
#[pyfunction]
#[pyo3(signature = (abar, zbar, rho, energy, gamma=1.666_666_666_666_666_7))]
pub fn eos_eval_gamma_de_get<'py>(
    py: Python<'py>,
    abar: f64,
    zbar: f64,
    rho: f64,
    energy: f64,
    gamma: f64,
) -> PyResult<PyInvTuple<'py>> {
    if !abar.is_finite()
        || abar <= 0.0
        || !zbar.is_finite()
        || !rho.is_finite()
        || rho <= 0.0
        || !energy.is_finite()
        || energy <= 0.0
        || !gamma.is_finite()
        || gamma <= 1.0
    {
        return Err(PyValueError::new_err(
            "eos_eval_gamma_de_get requires finite inputs with abar, rho, energy > 0 and gamma > 1",
        ));
    }
    let inv = eos_gamma_de_get(abar, zbar, rho, energy, gamma);
    Ok((
        inv.t,
        inv.log10_t,
        PyArray1::from_slice(py, &inv.res),
        PyArray1::from_slice(py, &inv.d_dlnd),
        PyArray1::from_slice(py, &inv.d_dln_t),
    ))
}

/// Registers `eosDT_get`, `eosPT_get`, and inverse solver bindings on
/// `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(eos_eval_dt_get, m)?)?;
    m.add_function(wrap_pyfunction!(eos_eval_pt_get, m)?)?;
    m.add_function(wrap_pyfunction!(eos_eval_dt_get_t, m)?)?;
    m.add_function(wrap_pyfunction!(eos_eval_dt_get_rho, m)?)?;
    m.add_function(wrap_pyfunction!(eos_eval_pt_get_t, m)?)?;
    m.add_function(wrap_pyfunction!(eos_eval_pt_get_pgas, m)?)?;
    m.add_function(wrap_pyfunction!(eos_eval_gamma_de_get, m)?)?;
    Ok(())
}
