// SPDX-License-Identifier: GPL-3.0-or-later
//! Tier A (`spyres-schema`) `PyO3` bindings: control literal parsing,
//! `.defaults` extraction, `*_columns.list` extraction, and `&namelist` parsing.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_schema::{ControlType, ControlValue};

/// Converts a [`ControlValue`] into a `(type_str, Py<PyAny>)` pair for Python.
///
/// Maps `Logical`, `Integer`, `Float`, and `String` variants to their native
/// Python counterparts (`bool`, `int`, `float`, `str`).
fn control_val_to_py(
    py: Python<'_>,
    val: &ControlValue,
) -> PyResult<(&'static str, Py<PyAny>)> {
    match val {
        ControlValue::Logical(b) => {
            let obj = b.into_pyobject(py)?.to_owned().into_any().unbind();
            Ok(("logical", obj))
        }
        ControlValue::Integer(i) => {
            Ok(("integer", i.into_pyobject(py)?.into_any().unbind()))
        }
        ControlValue::Float(f) => {
            Ok(("float", f.into_pyobject(py)?.into_any().unbind()))
        }
        ControlValue::String(s) => {
            Ok(("string", s.into_pyobject(py)?.into_any().unbind()))
        }
    }
}

/// Converts a [`ControlType`] enum into its lowercase string tag.
const fn control_type_str(ct: ControlType) -> &'static str {
    match ct {
        ControlType::Logical => "logical",
        ControlType::Integer => "integer",
        ControlType::Float => "float",
        ControlType::String => "string",
    }
}
/// Parses a single Fortran control literal into `(type_str, value)`.
///
/// Supports `.true.`/`.false.`, integers, Fortran `d`/`e` floats, and single-
/// or double-quoted strings.
#[pyfunction]
fn parse_control_value(
    py: Python<'_>,
    raw: &str,
) -> PyResult<(&'static str, Py<PyAny>)> {
    let val = spyres_schema::parse_control_value(raw, 1)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    control_val_to_py(py, &val)
}

/// Parses a MESA `.defaults` text into a list of tuples
/// `(name, type_str, default_val, is_array, overrides, section, doc, line_no)`.
#[pyfunction]
fn parse_defaults_text(
    py: Python<'_>,
    text: &str,
) -> PyResult<
    Vec<(
        String,
        &'static str,
        Py<PyAny>,
        bool,
        Vec<(String, Py<PyAny>)>,
        String,
        String,
        usize,
    )>,
> {
    let controls = spyres_schema::parse_defaults_text(text)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut out = Vec::with_capacity(controls.len());
    for c in controls {
        let (_, def_py) = control_val_to_py(py, &c.default_value)?;
        let mut ov_py = Vec::with_capacity(c.element_overrides.len());
        for (sub, v) in &c.element_overrides {
            let (_, vp) = control_val_to_py(py, v)?;
            ov_py.push((sub.clone(), vp));
        }
        out.push((
            c.name,
            control_type_str(c.control_type),
            def_py,
            c.is_array,
            ov_py,
            c.section,
            c.doc,
            c.line_number,
        ));
    }
    Ok(out)
}

/// Parses a MESA `*_columns.list` text into `(name, section, comment,
/// line_no)`.
#[pyfunction]
fn parse_columns_text(text: &str) -> Vec<(String, String, String, usize)> {
    spyres_schema::parse_columns_text(text)
        .into_iter()
        .map(|e| (e.name, e.section, e.comment, e.line_number))
        .collect()
}

/// Parses Fortran `&namelist ... /` text into a list of
/// `(block_name, Vec<(name, subscript, type_str, val, line_no)>)`.
#[pyfunction]
fn parse_namelist_text(
    py: Python<'_>,
    text: &str,
) -> PyResult<
    Vec<(
        String,
        Vec<(String, Option<String>, &'static str, Py<PyAny>, usize)>,
    )>,
> {
    let blocks = spyres_schema::parse_namelist_text(text)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut out = Vec::with_capacity(blocks.len());
    for b in blocks {
        let mut assigns = Vec::with_capacity(b.assignments.len());
        for a in b.assignments {
            let (t_str, v_py) = control_val_to_py(py, &a.value)?;
            assigns.push((a.name, a.subscript, t_str, v_py, a.line_number));
        }
        out.push((b.name, assigns));
    }
    Ok(out)
}

/// Registers Tier A `spyres-schema` functions on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_control_value, m)?)?;
    m.add_function(wrap_pyfunction!(parse_defaults_text, m)?)?;
    m.add_function(wrap_pyfunction!(parse_columns_text, m)?)?;
    m.add_function(wrap_pyfunction!(parse_namelist_text, m)?)?;
    Ok(())
}
