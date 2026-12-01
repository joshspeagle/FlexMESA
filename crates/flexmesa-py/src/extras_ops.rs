// SPDX-License-Identifier: GPL-3.0-or-later
//! Ordered `star_lib` calls requested by a Python extras hook (`ops`), and
//! the handler method that continues the hook afterwards (`continue_with`).
//!
//! An upstream `run_star_extras.f90` routine can call `star_lib` routines
//! partway through and then read the state they changed. A Python hook
//! returns those calls as an ordered `ops` list, which runs after the hook
//! returns and before anything else; when the hook goes on to read the
//! changed state, it names the method holding the rest of the routine in
//! `continue_with`, which is called next with a fresh snapshot. Writes to
//! the star made between calls are `{"op": "updates", ...}` items, so the
//! order of every change is explicit.
//!
//! The ops are the `star_lib` calls the test cases make:
//!
//! | op | `star_lib` routine |
//! | :-- | :-- |
//! | `read_controls` | `star_read_controls` (`star/public/star_lib.f90:663-669`) |
//! | `set_u_flag` | `star_set_u_flag` (`star_lib.f90:883-889`) |
//! | `set_v_flag` | `star_set_v_flag` (`star_lib.f90:872-878`) |
//! | `relax_to_star_cut` | `star_relax_to_star_cut` (`star_lib.f90:2540-2550`) |
//! | `write_profile` | `star_write_profile_info` (`star_lib.f90:1748-1758`) |
//! | `write_model` | `star_write_model` (`star_lib.f90:483-489`) |
//! | `updates` | assignments to `s%` fields |
//!
//! Each routine returns `ierr`; a nonzero `ierr` here is an error that ends
//! the run, so no later op runs.

use std::path::Path;

use flexmesa_star::inlist_runner::StarExtras;
use flexmesa_star::{StarError, StarModel};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};

/// Key of the ordered `star_lib` calls in a hook's result dict.
pub(crate) const OPS_KEY: &str = "ops";
/// Key naming the handler method that continues the hook after its ops.
pub(crate) const CONTINUE_KEY: &str = "continue_with";

/// One `star_lib` call requested by a hook.
#[derive(Debug)]
pub(crate) enum StarOp {
    /// `star_read_controls(id, filename, ierr)`.
    ReadControls(String),
    /// `star_set_u_flag(id, value, ierr)`.
    SetUFlag(bool),
    /// `star_set_v_flag(id, value, ierr)`.
    SetVFlag(bool),
    /// `star_relax_to_star_cut(id, k_remove, do_jrot, do_entropy,
    /// turn_off_energy_sources_and_sinks, ierr)`; `k_remove` is 1-based.
    RelaxToStarCut {
        k_remove: usize,
        do_jrot: bool,
        do_entropy: bool,
        turn_off_energy_sources_and_sinks: bool,
    },
    /// `star_write_profile_info(id, filename, ierr)`.
    WriteProfile(String),
    /// `star_write_model(id, filename, ierr)`.
    WriteModel(String),
    /// Assignments to star fields, applied as a hook's `updates` dict.
    Updates(Py<PyDict>),
}

/// The ops of one hook call and the method that continues it.
#[derive(Debug, Default)]
pub(crate) struct OpsRequest {
    pub(crate) ops: Vec<StarOp>,
    pub(crate) continue_with: Option<String>,
}

fn op_err(method: &str, i: usize, msg: &str) -> PyErr {
    PyValueError::new_err(format!("{method}: ops[{i}]: {msg}"))
}

fn get_str(
    d: &Bound<'_, PyDict>,
    key: &str,
    method: &str,
    i: usize,
) -> PyResult<String> {
    let v = d
        .get_item(key)?
        .ok_or_else(|| op_err(method, i, &format!("missing '{key}'")))?;
    v.extract::<String>()
        .map_err(|_| op_err(method, i, &format!("'{key}' must be a string")))
}

fn get_bool(
    d: &Bound<'_, PyDict>,
    key: &str,
    method: &str,
    i: usize,
) -> PyResult<bool> {
    let v = d
        .get_item(key)?
        .ok_or_else(|| op_err(method, i, &format!("missing '{key}'")))?;
    if !v.is_instance_of::<PyBool>() {
        return Err(op_err(method, i, &format!("'{key}' must be a bool")));
    }
    v.extract::<bool>()
}

fn parse_op(
    item: &Bound<'_, PyAny>,
    method: &str,
    i: usize,
) -> PyResult<StarOp> {
    let d = item
        .cast::<PyDict>()
        .map_err(|_| op_err(method, i, "each op must be a dict"))?;
    let name = get_str(d, "op", method, i)?;
    let allowed: &[&str] = match name.as_str() {
        "read_controls" | "write_profile" | "write_model" => {
            &["op", "filename"]
        }
        "set_u_flag" | "set_v_flag" => &["op", "value"],
        "relax_to_star_cut" => &[
            "op",
            "k_remove",
            "do_jrot",
            "do_entropy",
            "turn_off_energy_sources_and_sinks",
        ],
        "updates" => &["op", "updates"],
        other => {
            return Err(op_err(method, i, &format!("unknown op '{other}'")));
        }
    };
    for key in d.keys() {
        let key: String = key
            .extract()
            .map_err(|_| op_err(method, i, "op keys must be strings"))?;
        if !allowed.contains(&key.as_str()) {
            return Err(op_err(
                method,
                i,
                &format!("unknown argument '{key}' for op '{name}'"),
            ));
        }
    }
    Ok(match name.as_str() {
        "read_controls" => {
            StarOp::ReadControls(get_str(d, "filename", method, i)?)
        }
        "write_profile" => {
            StarOp::WriteProfile(get_str(d, "filename", method, i)?)
        }
        "write_model" => StarOp::WriteModel(get_str(d, "filename", method, i)?),
        "set_u_flag" => StarOp::SetUFlag(get_bool(d, "value", method, i)?),
        "set_v_flag" => StarOp::SetVFlag(get_bool(d, "value", method, i)?),
        "relax_to_star_cut" => {
            let k = d
                .get_item("k_remove")?
                .ok_or_else(|| op_err(method, i, "missing 'k_remove'"))?;
            if k.is_instance_of::<PyBool>() {
                return Err(op_err(method, i, "'k_remove' must be an integer"));
            }
            let k: i64 = k.extract().map_err(|_| {
                op_err(method, i, "'k_remove' must be an integer")
            })?;
            let k_remove = usize::try_from(k)
                .ok()
                .filter(|&k| k >= 1)
                .ok_or_else(|| {
                    op_err(
                        method,
                        i,
                        &format!("'k_remove' = {k} is not a 1-based cell"),
                    )
                })?;
            StarOp::RelaxToStarCut {
                k_remove,
                do_jrot: get_bool(d, "do_jrot", method, i)?,
                do_entropy: get_bool(d, "do_entropy", method, i)?,
                turn_off_energy_sources_and_sinks: get_bool(
                    d,
                    "turn_off_energy_sources_and_sinks",
                    method,
                    i,
                )?,
            }
        }
        _ => {
            let u = d
                .get_item("updates")?
                .ok_or_else(|| op_err(method, i, "missing 'updates'"))?;
            let u = u
                .cast::<PyDict>()
                .map_err(|_| op_err(method, i, "'updates' must be a dict"))?;
            StarOp::Updates(u.clone().unbind())
        }
    })
}

/// Reads `ops` and `continue_with` from a hook's result `res`.
///
/// A result with `ops` may not also carry `updates` (an `updates` op says
/// where the assignments fall among the calls), and a result with
/// `continue_with` must keep going: its `action` is absent or
/// `keep_going`. `continue_with` must name a method of `handler`.
///
/// # Errors
/// Returns [`PyValueError`] for any malformed op, unknown op or argument,
/// or a `continue_with` naming no method of `handler`.
pub(crate) fn extract_ops_request(
    res: &Bound<'_, PyAny>,
    method: &str,
    handler: &Bound<'_, PyAny>,
) -> PyResult<Option<OpsRequest>> {
    let Ok(d) = res.cast::<PyDict>() else {
        return Ok(None);
    };
    let ops_obj = d.get_item(OPS_KEY)?;
    let cont_obj = d.get_item(CONTINUE_KEY)?;
    if ops_obj.is_none() && cont_obj.is_none() {
        return Ok(None);
    }
    let mut req = OpsRequest::default();
    if let Some(ops) = ops_obj {
        if d.get_item("updates")?.is_some() {
            return Err(PyValueError::new_err(format!(
                "{method}: a result with '{OPS_KEY}' must put its updates in \
                 an {{'op': 'updates'}} item, not in 'updates'"
            )));
        }
        let list = ops.cast::<PyList>().map_err(|_| {
            PyValueError::new_err(format!(
                "{method}: '{OPS_KEY}' must be a list"
            ))
        })?;
        for (i, item) in list.iter().enumerate() {
            req.ops.push(parse_op(&item, method, i)?);
        }
    }
    if let Some(next) = cont_obj {
        let next: String = next.extract().map_err(|_| {
            PyValueError::new_err(format!(
                "{method}: '{CONTINUE_KEY}' must be a method name"
            ))
        })?;
        let callable = handler.hasattr(next.as_str())?
            && handler.getattr(next.as_str())?.is_callable();
        if !callable {
            return Err(PyValueError::new_err(format!(
                "{method}: '{CONTINUE_KEY}' names '{next}', which the handler \
                 does not define"
            )));
        }
        if let Some(act) = d.get_item("action")? {
            let act: String = act.extract()?;
            if act != "keep_going" {
                return Err(PyValueError::new_err(format!(
                    "{method}: a result with '{CONTINUE_KEY}' must keep going, \
                     got action '{act}'"
                )));
            }
        }
        req.continue_with = Some(next);
    }
    Ok(Some(req))
}

/// Runs `ops` on `model` in order (`case_dir` resolves file names, as the
/// case's working directory does upstream). `extras` is the case's extras,
/// which the relaxation of `relax_to_star_cut` runs with and the extra
/// profile columns of `write_profile` come from; a hook that has none to
/// give (one called inside the solve) cannot request either.
///
/// # Errors
/// Returns the first op's [`StarError`] (upstream `ierr /= 0`); later ops
/// do not run.
pub(crate) fn run_star_ops(
    ops: Vec<StarOp>,
    model: &mut StarModel,
    case_dir: &Path,
    method: &str,
    mut extras: Option<&mut dyn StarExtras>,
) -> Result<(), StarError> {
    for (i, op) in ops.into_iter().enumerate() {
        let ctx = |e: StarError| -> StarError {
            StarError::InvalidInput(format!("{method}: ops[{i}]: {e}"))
        };
        match op {
            StarOp::ReadControls(f) => {
                flexmesa_star::read_controls::star_read_controls(
                    model, case_dir, &f,
                )
                .map_err(ctx)?;
            }
            StarOp::SetUFlag(v) => model.set_u_flag(v).map_err(ctx)?,
            StarOp::SetVFlag(v) => model.set_v_flag(v).map_err(ctx)?,
            StarOp::RelaxToStarCut {
                k_remove,
                do_jrot,
                do_entropy,
                turn_off_energy_sources_and_sinks,
            } => {
                let Some(ex) = extras.as_deref_mut() else {
                    return Err(ctx(StarError::InvalidInput(String::from(
                        "relax_to_star_cut is not available from this hook",
                    ))));
                };
                flexmesa_star::remove_surface_cut::do_relax_to_star_cut(
                    model,
                    k_remove,
                    do_jrot,
                    do_entropy,
                    turn_off_energy_sources_and_sinks,
                    Some(case_dir),
                    ex,
                )
                .map_err(ctx)?;
            }
            StarOp::WriteProfile(f) => {
                // The extra columns come from the extras, which a hook called
                // inside the solve does not give.
                let Some(ex) = extras.as_deref_mut() else {
                    return Err(ctx(StarError::InvalidInput(String::from(
                        "write_profile is not available from this hook",
                    ))));
                };
                let specs =
                    flexmesa_star::mesa_profile::resolve_star_profile_columns(
                        model,
                        Some(case_dir),
                    )
                    .map_err(ctx)?;
                let hdr = ex.extra_profile_header_items(model).map_err(ctx)?;
                let cols = ex.extra_profile_columns(model).map_err(ctx)?;
                let text = flexmesa_star::mesa_profile::format_star_profile_text_with_extras(
                    model, &specs, &hdr, &cols,
                )
                .map_err(ctx)?;
                let path = case_dir.join(&f);
                std::fs::write(&path, text).map_err(|e| {
                    ctx(StarError::IoError(format!(
                        "failed to write {}: {e}",
                        path.display()
                    )))
                })?;
            }
            StarOp::WriteModel(f) => {
                flexmesa_star::star_lib::star_write_model(
                    model,
                    &case_dir.join(&f),
                )
                .map_err(ctx)?;
            }
            StarOp::Updates(u) => {
                Python::attach(|py| {
                    crate::extras_py::apply_star_updates(model, u.bind(py))
                        .map_err(|e| StarError::InvalidInput(e.to_string()))
                })
                .map_err(ctx)?;
            }
        }
    }
    Ok(())
}
