// SPDX-License-Identifier: GPL-3.0-or-later
//! Evolution, job, and sub-physics control structs and defaults.

#[allow(clippy::module_inception)]
pub mod controls;
mod defaults;
pub mod diffusion;
pub mod job_controls;
pub(crate) mod job_rotation;
pub mod mix_wind;
pub mod op_mono;
pub mod output;
pub mod read_controls;
pub mod timestep_stop;
