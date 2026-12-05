// SPDX-License-Identifier: GPL-3.0-or-later
//! Asteroseismic optimization drivers, track execution, and suite runner.

pub(crate) mod best_report;
pub mod driver;
pub mod e2e;
pub(crate) mod methods;
pub mod powell_grid;
pub(crate) mod sample_io;
pub mod simplex;
pub(crate) mod track_extras;
