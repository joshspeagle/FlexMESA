// SPDX-License-Identifier: GPL-3.0-or-later
//! Minimal Safe Rust HDF5 reader (v0/v1/v2/v3 superblocks, v1/v2 object headers,
//! v1 symbol-table and v2 link groups, compact/contiguous/chunked layouts, and
//! DEFLATE/shuffle/fletcher32 filters) for MESA `AESOPUS` tables (`aesopus_h5`).
//!
//! Infrastructure, no upstream counterpart (upstream calls `hdf5_fortran`).

pub(super) mod file;
mod filters;
mod layout;

pub(crate) use file::{GroupChild, Hdf5File};
