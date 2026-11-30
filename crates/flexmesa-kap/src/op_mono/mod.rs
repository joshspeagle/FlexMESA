// SPDX-License-Identifier: GPL-3.0-or-later
//! OP monochromatic opacities (`op_mono`, `#286`).
//!
//! So far only the loader of the Mombarg master grid
//! (`kap/private/op_load_master.f90`) is ported; the Mombarg opacity
//! (`op_eval_mombarg.f90`) and the OP4STARS ('hu') code follow in later
//! packages.

pub(crate) mod fortran_read;
pub mod master_grid;

pub use master_grid::{
    call_load_op_master, load_master_grid, loaded_master_grid, MasterGrid, NEL,
    NP, NPTOT, RECORD_LEN,
};
