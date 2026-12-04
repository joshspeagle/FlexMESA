// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` bindings for `spyres-eos` 4D tabulated equation-of-state evaluators
//! (`OPAL/SCVH`, `FreeEOS`, `CMS`) and bicubic table slice exports.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_eos::{
    eval_cms_eos, eval_free_eos, eval_opal_scvh_eos, get1_eosdt_results,
    CmsConfig, CmsTableSet, EosDtTableKind, EosDtTableSet, FreeEosConfig,
    OpalScvhConfig, I_FRAC_OPAL_SCVH, NUM_EOS_BASIC_RESULTS,
    NUM_EOS_TABLE_VALS,
};

use crate::eval_batch_2d;
use crate::physics::eos_py::{into_py_eos_tuple, PyEosTuple};

/// Evaluates `OPAL/SCVH` 4D tabulated EOS standalone at `(rho, temp, chem_id, xa)`.
#[pyfunction]
pub fn eos_eval_opal_scvh<'py>(
    py: Python<'py>,
    rho: f64,
    temp: f64,
    chem_id: Vec<usize>,
    xa: PyReadonlyArray1<'py, f64>,
) -> PyResult<PyEosTuple<'py>> {
    let xa_s = xa
        .as_slice()
        .map_err(|_| PyValueError::new_err("xa must be contiguous"))?;
    let out = eval_opal_scvh_eos(
        EosDtTableSet::builtin(),
        rho,
        temp,
        &chem_id,
        xa_s,
        &OpalScvhConfig::default(),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(into_py_eos_tuple(py, &out))
}

/// Evaluates `FreeEOS` 4D tabulated EOS standalone at `(rho, temp, chem_id, xa)`.
#[pyfunction]
pub fn eos_eval_free_eos<'py>(
    py: Python<'py>,
    rho: f64,
    temp: f64,
    chem_id: Vec<usize>,
    xa: PyReadonlyArray1<'py, f64>,
) -> PyResult<PyEosTuple<'py>> {
    let xa_s = xa
        .as_slice()
        .map_err(|_| PyValueError::new_err("xa must be contiguous"))?;
    let out = eval_free_eos(
        EosDtTableSet::builtin(),
        rho,
        temp,
        &chem_id,
        xa_s,
        &FreeEosConfig::default(),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(into_py_eos_tuple(py, &out))
}

/// Evaluates Chabrier, Mazevet & Soubiran (`CMS`) H/He EOS standalone.
#[pyfunction]
#[pyo3(signature = (rho, temp, chem_id, xa, include_radiation=true))]
pub fn eos_eval_cms<'py>(
    py: Python<'py>,
    rho: f64,
    temp: f64,
    chem_id: Vec<usize>,
    xa: PyReadonlyArray1<'py, f64>,
    include_radiation: bool,
) -> PyResult<PyEosTuple<'py>> {
    let xa_s = xa
        .as_slice()
        .map_err(|_| PyValueError::new_err("xa must be contiguous"))?;
    let cfg = CmsConfig {
        include_radiation,
        ..CmsConfig::default()
    };
    let out =
        eval_cms_eos(CmsTableSet::builtin(), &cfg, rho, temp, &chem_id, xa_s)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(into_py_eos_tuple(py, &out))
}
/// Evaluates `OPAL/SCVH` 4D tabulated EOS across `nz` zones at `(chem_id, xa)`,
/// returning an `(nz, 78)` array `[res[0..26], d_dlnd[0..26], d_dln_t[0..26]]`.
#[pyfunction]
#[pyo3(signature = (rho, temp, chem_id, xa, parallel=true))]
pub fn eos_eval_opal_scvh_zones<'py>(
    py: Python<'py>,
    rho: PyReadonlyArray1<'py, f64>,
    temp: PyReadonlyArray1<'py, f64>,
    chem_id: Vec<usize>,
    xa: PyReadonlyArray1<'py, f64>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let r_s = rho
        .as_slice()
        .map_err(|_| PyValueError::new_err("rho must be contiguous"))?
        .to_vec();
    let t_s = temp
        .as_slice()
        .map_err(|_| PyValueError::new_err("temp must be contiguous"))?
        .to_vec();
    let xa_v = xa
        .as_slice()
        .map_err(|_| PyValueError::new_err("xa must be contiguous"))?
        .to_vec();
    let nz = r_s.len();
    if t_s.len() != nz {
        return Err(PyValueError::new_err(
            "rho and temp must have equal length",
        ));
    }
    let cat = NuclideCatalog::builtin_ref();
    let comp = get_composition_info(cat, &chem_id, &xa_v, true)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dt = EosDtTableSet::builtin();
    let cfg = OpalScvhConfig::default();
    let out_arr = eval_batch_2d::<78, _>(py, nz, parallel, 8, move |k| {
        let mut row = [f64::NAN; 78];
        if let Ok((mut out, _, _)) = get1_eosdt_results(
            dt,
            EosDtTableKind::OpalScvh,
            comp.xz,
            comp.xh,
            spyres_math::log10(r_s[k]),
            spyres_math::log10(t_s[k]),
            cfg.use_linear_interp_for_x,
            cfg.tiny_fuzz,
        ) {
            out.set_single_component_fraction(I_FRAC_OPAL_SCVH);
            let n = NUM_EOS_BASIC_RESULTS;
            row[0..n].copy_from_slice(&out.res);
            row[n..2 * n].copy_from_slice(&out.d_dlnd);
            row[2 * n..3 * n].copy_from_slice(&out.d_dln_t);
        }
        row
    })?;
    if out_arr.readonly().as_slice()?.iter().any(|v| v.is_nan()) {
        return Err(PyValueError::new_err(
            "OPAL/SCVH evaluation failed in eos_eval_opal_scvh_zones",
        ));
    }
    Ok(out_arr)
}

type PySliceCoeffsTuple<'py> =
    (f64, f64, usize, f64, f64, usize, Bound<'py, PyArray1<f64>>);

/// Returns `(log_q_min, del_log_q, num_log_qs, log_t_min, del_log_t, num_log_ts, coeffs_flat)`
/// for a verified 4D `OPAL/SCVH` (`kind=0`) or `FreeEOS` (`kind=1`) slice (`ix_1b`, `iz_1b`).
#[pyfunction]
pub fn eos_dt_slice_coeffs<'py>(
    py: Python<'py>,
    kind: u8,
    ix_1b: usize,
    iz_1b: usize,
) -> PyResult<PySliceCoeffsTuple<'py>> {
    let dt_kind = match kind {
        0 => EosDtTableKind::OpalScvh,
        1 => EosDtTableKind::FreeEos,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unsupported 4D EOS table kind {kind}; expected 0 (OPAL/SCVH) or 1 (FreeEOS)"
            )));
        }
    };
    let tbl = EosDtTableSet::builtin()
        .get_table(dt_kind, ix_1b, iz_1b)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dense = tbl.dense.as_ref().ok_or_else(|| {
        PyValueError::new_err("loaded 4D EOS slice missing dense coefficients")
    })?;
    let mut flat = Vec::with_capacity(dense.len() * NUM_EOS_TABLE_VALS * 4);
    for v in dense {
        flat.extend_from_slice(&v.coeffs);
    }
    Ok((
        tbl.log_q_min,
        tbl.del_log_q,
        tbl.num_log_qs,
        tbl.log_t_min,
        tbl.del_log_t,
        tbl.num_log_ts,
        PyArray1::from_vec(py, flat),
    ))
}

/// Returns `(log_t_min, delta_log_t, num_log_ts, log_rho_min, delta_log_rho, num_log_rhos, coeffs_flat)`
/// for a verified 4D `CMS` slice (`ix_1b` in `1..=11`).
#[pyfunction]
pub fn eos_cms_slice_coeffs<'py>(
    py: Python<'py>,
    ix_1b: usize,
) -> PyResult<PySliceCoeffsTuple<'py>> {
    let tbl = CmsTableSet::builtin()
        .get_table(ix_1b)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dense = tbl.dense.as_ref().ok_or_else(|| {
        PyValueError::new_err("loaded CMS slice missing dense coefficients")
    })?;
    let mut flat = Vec::with_capacity(dense.len() * NUM_EOS_TABLE_VALS * 4);
    for v in dense {
        flat.extend_from_slice(&v.coeffs);
    }
    Ok((
        tbl.log_t_min,
        tbl.delta_log_t,
        tbl.num_log_ts,
        tbl.log_rho_min,
        tbl.delta_log_rho,
        tbl.num_log_rhos,
        PyArray1::from_vec(py, flat),
    ))
}

/// Registers 4D tabulated EOS evaluators and slice exporters on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(eos_eval_opal_scvh, m)?)?;
    m.add_function(wrap_pyfunction!(eos_eval_opal_scvh_zones, m)?)?;
    m.add_function(wrap_pyfunction!(eos_eval_free_eos, m)?)?;
    m.add_function(wrap_pyfunction!(eos_eval_cms, m)?)?;
    m.add_function(wrap_pyfunction!(eos_dt_slice_coeffs, m)?)?;
    m.add_function(wrap_pyfunction!(eos_cms_slice_coeffs, m)?)?;
    Ok(())
}
