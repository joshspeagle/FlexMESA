// SPDX-License-Identifier: GPL-3.0-or-later
//! Control-driven stellar winds, mass-change drivers, and mdot redo logic.

pub(crate) mod driver;
pub mod mdot_redo;
#[allow(clippy::module_inception)]
pub mod winds;
