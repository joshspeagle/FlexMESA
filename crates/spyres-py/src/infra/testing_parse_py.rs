// SPDX-License-Identifier: GPL-3.0-or-later
//! Tier A (`spyres-testing`) `PyO3` bindings: Fortran float tokenization
//! and golden `test_output` file parsing.

use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Returns `True` if `token` is a Fortran floating-point literal.
///
/// Recognizes standard IEEE literals, Fortran `D`/`d` exponents, and
/// exponent-less `1.0-10` notation.
#[pyfunction]
fn is_fortran_float_token(token: &str) -> bool {
    spyres_testing::is_fortran_float_token(token)
}

/// Parses a Fortran or IEEE-754 floating-point literal into `f64`.
///
/// Raises `ValueError` if `token` is not a valid floating-point literal.
#[pyfunction]
fn parse_fortran_float(token: &str) -> PyResult<f64> {
    spyres_testing::parse_fortran_float(token)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Parses MESA golden `test_output` text into a list of tuples
/// `(line_number, section, label, indices, values_array)`.
#[pyfunction]
fn parse_golden_text<'py>(
    py: Python<'py>,
    text: &str,
) -> PyResult<Vec<(usize, String, String, Vec<i64>, Bound<'py, PyArray1<f64>>)>>
{
    let records = spyres_testing::parse_golden_text(text)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(records
        .into_iter()
        .map(|r| {
            (
                r.line_number,
                r.section,
                r.label,
                r.indices,
                PyArray1::from_vec(py, r.values),
            )
        })
        .collect())
}

/// Registers Tier A `spyres-testing` parser functions on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(is_fortran_float_token, m)?)?;
    m.add_function(wrap_pyfunction!(parse_fortran_float, m)?)?;
    m.add_function(wrap_pyfunction!(parse_golden_text, m)?)?;
    Ok(())
}
