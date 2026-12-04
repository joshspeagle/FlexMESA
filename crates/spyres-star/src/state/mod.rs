// SPDX-License-Identifier: GPL-3.0-or-later
//! Canonical StarModel state, rollback buffer, auxiliary hooks, AD variables, and staging.

pub mod aux_hooks;
pub mod case_staging;
pub mod core_boundaries;
pub mod hydro_state;
pub mod model;
pub(crate) mod multi_stars;
pub mod primary_state;
pub mod star_ad;
pub mod star_lib;
pub mod star_utils;
