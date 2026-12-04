// SPDX-License-Identifier: GPL-3.0-or-later
//! 1D stellar structure, evolution, hydrodynamics, diffusion/rotation,
//! pulsation exports, E2E test-suite drivers, and test-side extras adapters
//! (`spyres._rust`).

use pyo3::prelude::*;

/// Per-cell `other_screening` and `other_kap_get` bridges for test-side extras.
pub mod extras_micro_hooks_py;
/// Ordered `star_lib` calls (`ops`) and continuations requested by
/// test-side extras hooks.
pub mod extras_ops_py;
/// PyO3 callback adapters and RSP/GYRE helpers for test-side extras.
pub mod extras_py;
/// Domain bindings for `star` diffusion, rotation, premix, predictive mixing,
/// and phase separation.
pub mod star_diffusion_rot_py;
/// PyO3 bindings for `star` end-to-end `inlist` parsing and `test_suite` runner.
pub mod star_e2e_py;
/// Internal helper routines for [`star_py::PyStarModel`].
pub mod star_helpers_py;
/// Domain bindings for `star` HLLC hydrodynamics, `RSP2`, and pulsation
/// exports.
pub mod star_hydro_rsp2_py;
/// `star_lib` subset for test-side model builders (`StarLibModel`).
pub mod star_lib_py;
/// Tier A/B/C bindings for `star` (stellar structure, ZAMS/pre-MS, I/O, microphysics).
pub mod star_py;

/// Registers all stellar structure and test-side extras bindings on
/// `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    star_py::register(m)?;
    star_lib_py::register(m)?;
    extras_py::register(m)?;
    star_e2e_py::register(m)?;
    star_diffusion_rot_py::register(m)?;
    star_hydro_rsp2_py::register(m)?;
    Ok(())
}
