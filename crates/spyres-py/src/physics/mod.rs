// SPDX-License-Identifier: GPL-3.0-or-later
//! Domain microphysics, equation-of-state, opacity, network, interpolation,
//! and numerical solver `PyO3` bindings (`spyres._rust`).

use pyo3::prelude::*;

/// Tier B bindings for `atm` analytic $T(\tau)$ and irradiated surface
/// boundary conditions.
pub mod atm_t_tau_py;
/// Tier B bindings for `atm` tabulated photosphere boundary conditions.
pub mod atm_table_py;
/// Tier A and Tier B bindings for `chem` (elements, nuclides, solar scales,
/// composition).
pub mod chem_py;
/// Tier B bindings for `colors` (Kurucz2003 SEDs, bolometric and synthetic
/// photometry).
pub mod colors_py;
/// Tier B bindings for `eos` (`eosDT_get` cascade, `eosPT_get`, and
/// `DT`/`PT`/`DE` inverse solvers).
pub mod eos_dt_pt_py;
/// Tier B bindings for `eos` (`HELM` equation of state).
pub mod eos_helm_py;
/// Tier B bindings for `eos` (`PC` and `Skye` equations of state).
pub mod eos_pc_skye_py;
/// Tier B bindings for `eos` (`ideal`, `gauss_fermi`, `ion_offset`).
pub mod eos_py;
/// Tier B bindings for `eos` 4D tabulated evaluators (`OPAL/SCVH`, `FreeEOS`,
/// `CMS`) and spline slice exporters.
pub mod eos_tables_4d_py;
/// Tier B bindings for 1D piecewise-monotonic and MP cubic interpolation.
pub mod interp_1d_py;
/// Tier B bindings for 2D bicubic and piecewise-monotonic interpolation.
pub mod interp_2d_py;
/// Tier B bindings for `ionization` (`Fe56` in `He4`, 4D tables,
/// `typical_charge`).
pub mod ionization_py;
/// Tier B bindings for `kap` (`kap` radiative, conductive, and Compton opacities).
pub mod kap_py;
/// Tier A/B/C bindings for `auto_diff`, `math`, and `mtx`.
pub mod math_solvers_py;
/// Tier B/C bindings for `net` (nuclear networks, analytical Jacobians, burners).
pub mod net_py;
/// Tier B bindings for `neu` (Itoh et al. 1996 thermal neutrino losses).
pub mod neu_py;
/// Tier B bindings for `rates` (nuclear reaction rates, screening, and weak rates).
pub mod rates_py;
/// Tier B bindings for `turb` (`MLT` and `TDC` convective transport).
pub mod turb_py;

/// Registers all physics and numerical solver bindings on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    math_solvers_py::register(m)?;
    interp_1d_py::register(m)?;
    interp_2d_py::register(m)?;
    neu_py::register(m)?;
    turb_py::register(m)?;
    chem_py::register(m)?;
    colors_py::register(m)?;
    ionization_py::register(m)?;
    eos_py::register(m)?;
    eos_helm_py::register(m)?;
    eos_pc_skye_py::register(m)?;
    eos_dt_pt_py::register(m)?;
    eos_tables_4d_py::register(m)?;
    kap_py::register(m)?;
    rates_py::register(m)?;
    atm_t_tau_py::register(m)?;
    atm_table_py::register(m)?;
    net_py::register(m)?;
    Ok(())
}
