// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` bindings for `spyres-atm` analytic $T(\tau)$ surface boundary
//! conditions, irradiated atmospheres, and EOS/opacity callback helpers.

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_atm::{
    eval_e2, eval_irradiated, eval_paczynski_gradr, eval_t_tau, eval_t_tau_atm,
    eval_t_tau_dq_dtau, eval_t_tau_uniform, eval_t_tau_varying, get_t_tau_base,
    get_t_tau_id, radiation_pressure, AtmEosCallbackResult, AtmError,
    AtmEvalOutput, AtmKapCallbackResult,
};
use spyres_const::LN10;
use spyres_eos::{
    eos_pt_get_with_linear, EosConfig, HelmTable, I_ETA, I_LN_FREE_E,
};
use spyres_kap::{kap_get, KapConfig, KapLowTOption};

pub(super) type AtmEvalTuple =
    (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64);
pub(super) fn to_py_err(e: AtmError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

pub(super) fn unpack_atm_eval(out: AtmEvalOutput) -> AtmEvalTuple {
    (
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
    )
}

fn parse_low_t_option(name: &str) -> PyResult<KapLowTOption> {
    if let Ok(opt) = KapLowTOption::from_prefix(name) {
        return Ok(opt);
    }
    match name.to_ascii_lowercase().as_str() {
        "low_t_fa05_gs98" | "lowt_fa05_gs98" | "default" => {
            Ok(KapLowTOption::LowTFa05Gs98)
        }
        "low_t_fa05_gn93" | "lowt_fa05_gn93" => Ok(KapLowTOption::LowTFa05Gn93),
        "low_t_fa05_a09p" | "lowt_fa05_a09p" => Ok(KapLowTOption::LowTFa05A09p),
        "low_t_freedman11" | "lowt_freedman11" | "freedman11" => {
            Ok(KapLowTOption::LowTFreedman11)
        }
        "kapcn" | "kap_cn" => Ok(KapLowTOption::KapCn),
        "aesopus" => Ok(KapLowTOption::Aesopus),
        other => Err(PyValueError::new_err(format!(
            "unknown kap low_t_option: {other}"
        ))),
    }
}

pub(super) fn eval_eos_callback(
    ht: &HelmTable,
    eos_cfg: &EosConfig,
    chem_id: &[usize],
    xa: &[f64],
    ln_p: f64,
    ln_t: f64,
) -> Result<AtmEosCallbackResult, AtmError> {
    let t = spyres_math::exp(ln_t);
    let p = spyres_math::exp(ln_p);
    let prad = radiation_pressure(t);
    let pgas = (p - prad).max(1.0e-99);
    let log_pgas = spyres_math::log10(pgas);
    let log_t = ln_t / LN10;
    let pt = eos_pt_get_with_linear(
        ht,
        chem_id,
        xa,
        log_pgas,
        log_t,
        Some(pgas),
        Some(t),
        eos_cfg,
    )
    .map_err(|e| AtmError::CallbackError {
        context: "eos_proc",
        detail: e.to_string(),
    })?;
    Ok(AtmEosCallbackResult {
        ln_rho: pt.log10_rho * LN10,
        res: pt.eos.res,
        dres_dln_rho: pt.eos.d_dlnd,
        dres_dln_t: pt.eos.d_dln_t,
    })
}

pub(super) fn eval_kap_callback(
    kap_cfg: &KapConfig,
    chem_id: &[usize],
    xa: &[f64],
    ln_rho: f64,
    ln_t: f64,
    eos: &AtmEosCallbackResult,
) -> Result<AtmKapCallbackResult, AtmError> {
    let out = kap_get(
        kap_cfg,
        chem_id,
        xa,
        ln_rho / LN10,
        ln_t / LN10,
        eos.res[I_LN_FREE_E],
        eos.dres_dln_rho[I_LN_FREE_E],
        eos.dres_dln_t[I_LN_FREE_E],
        eos.res[I_ETA],
        eos.dres_dln_rho[I_ETA],
        eos.dres_dln_t[I_ETA],
    )
    .map_err(|e| AtmError::CallbackError {
        context: "kap_proc",
        detail: e.to_string(),
    })?;
    Ok(AtmKapCallbackResult {
        kap: out.kap,
        dlnkap_dln_rho: out.dlnkap_dln_rho,
        dlnkap_dln_t: out.dlnkap_dln_t,
    })
}

/// Evaluates $\ln T(\tau, T_{\mathrm{eff}})$ for a $T(\tau)$ relation ID.
#[pyfunction]
pub fn atm_eval_t_tau(t_tau_id: i32, tau: f64, teff: f64) -> PyResult<f64> {
    eval_t_tau(t_tau_id, tau, teff).map_err(to_py_err)
}

/// Evaluates $dq/d\tau$ for a $T(\tau)$ relation ID at optical depth $\tau$.
#[pyfunction]
pub fn atm_eval_t_tau_dq_dtau(t_tau_id: i32, tau: f64) -> PyResult<f64> {
    eval_t_tau_dq_dtau(t_tau_id, tau).map_err(to_py_err)
}

/// Returns the base optical depth $\tau_{\mathrm{base}}$ of a $T(\tau)$ relation ID.
#[pyfunction]
pub fn atm_get_t_tau_base(t_tau_id: i32) -> PyResult<f64> {
    get_t_tau_base(t_tau_id).map_err(to_py_err)
}

/// Evaluates the second exponential integral $(E_2(x), dE_2/dx)$.
#[pyfunction]
pub fn atm_eval_e2(x: f64) -> PyResult<(f64, f64)> {
    eval_e2(x).map_err(to_py_err)
}

/// Evaluates the Paczynski (1969) optical-depth-diluted radiative gradient $\nabla_{\mathrm{rad}}$.
#[pyfunction]
pub fn atm_eval_paczynski_gradr(
    t: f64,
    p: f64,
    rho: f64,
    tau: f64,
    kap: f64,
    l: f64,
    m: f64,
    r: f64,
    cgrav: f64,
) -> f64 {
    eval_paczynski_gradr(t, p, rho, tau, kap, l, m, r, cgrav)
}
pub(super) fn make_kap_cfg(
    zbase: f64,
    low_t_option: &str,
) -> PyResult<KapConfig> {
    let low_t = parse_low_t_option(low_t_option)?;
    Ok(KapConfig {
        zbase,
        kap_low_t_option: low_t,
        ..KapConfig::default()
    })
}

pub(super) fn unpack_opt_comp(
    chem_id: Option<Vec<usize>>,
    xa: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<(Vec<usize>, Vec<f64>)> {
    let cid_vec = chem_id.unwrap_or_default();
    let xa_vec = xa
        .map(|a| a.as_slice().map(<[f64]>::to_vec))
        .transpose()?
        .unwrap_or_default();
    Ok((cid_vec, xa_vec))
}

/// Evaluates a grey $T(\tau)$ atmosphere with uniform opacity (`eval_t_tau_uniform`).
#[pyfunction]
#[pyo3(signature = (
    tau_surf, l, r, m, cgrav, kap_guess, pextra_factor, t_tau_id,
    errtol, max_iters, skip_partials, teff,
    chem_id=None, xa=None, zbase=0.02, low_t_option="low_t_fa05_gs98"
))]
pub fn atm_eval_t_tau_uniform(
    tau_surf: f64,
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    kap_guess: f64,
    pextra_factor: f64,
    t_tau_id: i32,
    errtol: f64,
    max_iters: usize,
    skip_partials: bool,
    teff: f64,
    chem_id: Option<Vec<usize>>,
    xa: Option<PyReadonlyArray1<'_, f64>>,
    zbase: f64,
    low_t_option: &str,
) -> PyResult<AtmEvalTuple> {
    let (cid_vec, xa_vec) = unpack_opt_comp(chem_id, xa)?;
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let eos_cfg = EosConfig::default();
    let kap_cfg = make_kap_cfg(zbase, low_t_option)?;
    let out = eval_t_tau_uniform(
        tau_surf,
        l,
        r,
        m,
        cgrav,
        kap_guess,
        pextra_factor,
        t_tau_id,
        |ln_p, ln_t| {
            eval_eos_callback(ht, &eos_cfg, &cid_vec, &xa_vec, ln_p, ln_t)
        },
        |ln_rho, ln_t, eos| {
            eval_kap_callback(&kap_cfg, &cid_vec, &xa_vec, ln_rho, ln_t, eos)
        },
        errtol,
        max_iters,
        skip_partials,
        teff,
    )
    .map_err(to_py_err)?;
    Ok(unpack_atm_eval(out))
}

/// Evaluates a $T(\tau)$ atmosphere with depth-varying opacity (`eval_t_tau_varying`).
#[pyfunction]
#[pyo3(signature = (
    tau_surf, l, r, m, cgrav, t_tau_id, errtol, max_steps,
    skip_partials, teff, chem_id, xa, zbase=0.02, low_t_option="low_t_fa05_gs98"
))]
pub fn atm_eval_t_tau_varying(
    tau_surf: f64,
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    t_tau_id: i32,
    errtol: f64,
    max_steps: usize,
    skip_partials: bool,
    teff: f64,
    chem_id: Vec<usize>,
    xa: PyReadonlyArray1<'_, f64>,
    zbase: f64,
    low_t_option: &str,
) -> PyResult<AtmEvalTuple> {
    let xa_slice = xa.as_slice()?;
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let eos_cfg = EosConfig::default();
    let kap_cfg = make_kap_cfg(zbase, low_t_option)?;
    let out = eval_t_tau_varying(
        tau_surf,
        l,
        r,
        m,
        cgrav,
        t_tau_id,
        |ln_p, ln_t| {
            eval_eos_callback(ht, &eos_cfg, &chem_id, xa_slice, ln_p, ln_t)
        },
        |ln_rho, ln_t, eos| {
            eval_kap_callback(&kap_cfg, &chem_id, xa_slice, ln_rho, ln_t, eos)
        },
        errtol,
        max_steps,
        skip_partials,
        teff,
    )
    .map_err(to_py_err)?;
    Ok(unpack_atm_eval(out))
}

/// Evaluates an irradiated grey atmosphere (`eval_irradiated`).
#[pyfunction]
#[pyo3(signature = (
    l, r, m, cgrav, t_eq, p_surf, kap_guess, kap_v, gamma,
    errtol, max_iters, skip_partials,
    chem_id=None, xa=None, zbase=0.02, low_t_option="low_t_fa05_gs98"
))]
pub fn atm_eval_irradiated(
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    t_eq: f64,
    p_surf: f64,
    kap_guess: f64,
    kap_v: f64,
    gamma: f64,
    errtol: f64,
    max_iters: usize,
    skip_partials: bool,
    chem_id: Option<Vec<usize>>,
    xa: Option<PyReadonlyArray1<'_, f64>>,
    zbase: f64,
    low_t_option: &str,
) -> PyResult<(f64, f64, f64, f64, f64, f64, f64)> {
    let (cid_vec, xa_vec) = unpack_opt_comp(chem_id, xa)?;
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let eos_cfg = EosConfig::default();
    let kap_cfg = make_kap_cfg(zbase, low_t_option)?;
    let out = eval_irradiated(
        l,
        r,
        m,
        cgrav,
        t_eq,
        p_surf,
        kap_guess,
        kap_v,
        gamma,
        |ln_p, ln_t| {
            eval_eos_callback(ht, &eos_cfg, &cid_vec, &xa_vec, ln_p, ln_t)
        },
        |ln_rho, ln_t, eos| {
            eval_kap_callback(&kap_cfg, &cid_vec, &xa_vec, ln_rho, ln_t, eos)
        },
        errtol,
        max_iters,
        skip_partials,
    )
    .map_err(to_py_err)?;
    Ok((
        out.kap,
        out.tau,
        out.ln_t,
        out.dln_t_dl,
        out.dln_t_dln_r,
        out.dln_t_dln_m,
        out.dln_t_dln_kap,
    ))
}
/// Maps an `atm_T_tau_relation` name (`'Eddington'`, `'solar_Hopf'`,
/// `'Krishna_Swamy'`, `'Trampedach_solar'`) to its integer ID.
#[pyfunction]
pub fn atm_get_t_tau_id(name: &str) -> PyResult<i32> {
    get_t_tau_id(name).map_err(to_py_err)
}
/// Dispatches $T(\tau)$ atmosphere evaluation across `'fixed'`, `'iterated'`,
/// and `'varying'` opacity modes with `Pextra_factor` (`eval_t_tau_atm`).
#[pyfunction]
#[pyo3(signature = (
    tau_surf, l, r, m, cgrav, kap_guess, pextra_factor,
    t_tau_relation, t_tau_opacity,
    errtol, max_iters, max_steps, skip_partials, teff,
    chem_id=None, xa=None, zbase=0.02, low_t_option="low_t_fa05_gs98"
))]
pub fn atm_eval_t_tau_atm(
    tau_surf: f64,
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    kap_guess: f64,
    pextra_factor: f64,
    t_tau_relation: &str,
    t_tau_opacity: &str,
    errtol: f64,
    max_iters: usize,
    max_steps: usize,
    skip_partials: bool,
    teff: f64,
    chem_id: Option<Vec<usize>>,
    xa: Option<PyReadonlyArray1<'_, f64>>,
    zbase: f64,
    low_t_option: &str,
) -> PyResult<AtmEvalTuple> {
    let (cid_vec, xa_vec) = unpack_opt_comp(chem_id, xa)?;
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let eos_cfg = EosConfig::default();
    let kap_cfg = make_kap_cfg(zbase, low_t_option)?;
    let out = eval_t_tau_atm(
        tau_surf,
        l,
        r,
        m,
        cgrav,
        kap_guess,
        pextra_factor,
        t_tau_relation,
        t_tau_opacity,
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
    Ok(unpack_atm_eval(out))
}

/// Registers analytic $T(\tau)$ and irradiated atmosphere bindings on
/// `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(atm_eval_t_tau, m)?)?;
    m.add_function(wrap_pyfunction!(atm_eval_t_tau_dq_dtau, m)?)?;
    m.add_function(wrap_pyfunction!(atm_get_t_tau_base, m)?)?;
    m.add_function(wrap_pyfunction!(atm_get_t_tau_id, m)?)?;
    m.add_function(wrap_pyfunction!(atm_eval_e2, m)?)?;
    m.add_function(wrap_pyfunction!(atm_eval_paczynski_gradr, m)?)?;
    m.add_function(wrap_pyfunction!(atm_eval_t_tau_atm, m)?)?;
    m.add_function(wrap_pyfunction!(atm_eval_t_tau_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(atm_eval_t_tau_varying, m)?)?;
    m.add_function(wrap_pyfunction!(atm_eval_irradiated, m)?)?;
    Ok(())
}
