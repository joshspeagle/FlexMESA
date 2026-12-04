// SPDX-License-Identifier: GPL-3.0-or-later
//! Lagrangian staggered-grid geometry, adaptive remeshing, split/merge AMR, and mass adjustment.

pub mod accretion_xa;
pub mod adjust;
pub mod adjust_mass;
pub mod eps_mdot;
pub mod functions;
pub mod mass_utils;
#[allow(clippy::module_inception)]
pub mod mesh;
pub mod plan;
pub mod remap;
pub mod remove_center;
pub mod remove_surface_cut;
pub mod split_merge;
pub mod support;
