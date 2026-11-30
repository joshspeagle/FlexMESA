// SPDX-License-Identifier: GPL-3.0-or-later
//! OP monochromatic opacities (`op_mono`, `#286`).
//!
//! Ported so far: the loader of the Mombarg master grid
//! (`kap/private/op_load_master.f90`, [`master_grid`]) and the Mombarg
//! opacity (`kap/private/op_eval_mombarg.f90`,
//! `kap/private/cubic_interpolator.f90` and the Mombarg routines of
//! `kap/public/kap_lib.f90`, [`mombarg`]), and the loader of the OP4STARS data
//! that `op_mono_method = 'hu'` evaluates (`kap/private/op_load.f`,
//! [`op4stars`]). The `'hu'` opacity and radiative accelerations follow in
//! later packages.

use std::fmt;

pub mod cubic_interpolator;
pub(crate) mod fortran_read;
pub(crate) mod fortran_unformatted;
pub mod master_grid;
pub mod mombarg;
pub mod op4stars;

pub use master_grid::{
    call_load_op_master, load_master_grid, loaded_master_grid, MasterGrid, NEL,
    NP, NPTOT, RECORD_LEN,
};
pub use mombarg::{mombarg_state, MombargBranch, MombargKap, MombargKapResult};
pub use op4stars::{load_op_mono_data, loaded_op4stars, Op4Stars};

/// Failure of an OP mono routine, classified by what upstream does there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpMonoError {
    /// Upstream returns this nonzero `ierr` before setting its outputs, so a
    /// caller that goes on to read them reads unset values.
    Ierr(i32, String),
    /// Upstream reads an unset variable or out of bounds; there is no defined
    /// behaviour to reproduce (`DECISIONS #43`).
    Unset(String),
    /// Upstream stops the run (`stop`, `mesa_error`).
    Stop(String),
}

impl fmt::Display for OpMonoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ierr(ierr, msg) => write!(f, "ierr = {ierr}: {msg}"),
            Self::Unset(msg) => write!(f, "upstream reads unset values: {msg}"),
            Self::Stop(msg) => write!(f, "upstream stops: {msg}"),
        }
    }
}

impl std::error::Error for OpMonoError {}
