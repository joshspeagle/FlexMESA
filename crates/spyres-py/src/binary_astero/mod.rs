// SPDX-License-Identifier: GPL-3.0-or-later
//! Interacting binary evolution, asteroseismology, `ADIPLS`, and `GYRE` `PyO3`
//! bindings (`spyres._rust`).

use pyo3::prelude::*;

/// PyO3 bindings for astero's ADIPLS interface (test-side extras).
pub mod astero_adipls_py;
/// PyO3 adapter for an `astero` case's own `set_param` (test-side extras).
pub mod astero_case_hooks_py;
/// PyO3 bindings for astero's GYRE interface (`astero/private/gyre_support.f90`).
pub mod astero_gyre_py;
/// Domain bindings for `astero` scaling relations, surface effects, and
/// optimization.
pub mod astero_py;
/// Domain bindings for `binary` orbital mechanics, RLOF, tides, and binary
/// evolution.
pub mod binary_py;
/// GYRE's `gyre_mesa_m` interface for test-side star extras (`#170`).
pub mod gyre_mesa_py;

/// Registers all binary evolution, asteroseismology, `ADIPLS`, and `GYRE`
/// bindings on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    binary_py::register(m)?;
    astero_py::register(m)?;
    astero_adipls_py::register(m)?;
    astero_gyre_py::register(m)?;
    gyre_mesa_py::register(m)?;
    Ok(())
}
