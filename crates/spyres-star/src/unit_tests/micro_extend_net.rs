// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `micro/extend_net.rs`.

use crate::controls::{StarControls, StarJobControls};
use crate::init::zams::load_zams_model;
use crate::micro::extend_net::*;
use crate::state::model::StarModel;
use spyres_chem::nuclides::NuclideCatalog;
use spyres_const::LN10;

fn basic_net_model(h1: f64, he4: f64, lg_tmax: f64) -> StarModel {
    let mut m =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("1 Msun ZAMS should load");
    assert_eq!(m.job.net_name.trim(), m.job.h_he_net.trim());
    let cat = NuclideCatalog::builtin_ref();
    let jh = m.net_iso[cat.get_nuclide_index("h1").unwrap()].unwrap();
    let jhe = m.net_iso[cat.get_nuclide_index("he4").unwrap()].unwrap();
    let k = m.nz - 1;
    let sp = m.species;
    let jc = m.net_iso[cat.get_nuclide_index("c12").unwrap()].unwrap();
    // Keep the centre cell normalised: the shortfall goes to c12.
    let others: f64 = (0..sp)
        .filter(|&j| j != jh && j != jhe && j != jc)
        .map(|j| m.xa[k * sp + j])
        .sum();
    m.xa[k * sp + jh] = h1;
    m.xa[k * sp + jhe] = he4;
    m.xa[k * sp + jc] = 1.0 - h1 - he4 - others;
    m.ln_t[k] = lg_tmax * LN10;
    m
}

#[test]
fn h_he_net_extends_to_co_net_when_center_h_and_he_exhausted_and_hot() {
    let mut m = basic_net_model(0.0, 1.0e-3, 8.31);
    let dt_next = m.dt_next;
    let dir = std::env::temp_dir();
    assert!(extend_net(&mut m, &dir).expect("extend_net"));
    assert_eq!(m.job.net_name.trim(), "co_burn.net");
    assert_eq!(m.dt_next, dt_next / 5.0);
}

#[test]
fn h_he_net_is_kept_while_center_h1_exceeds_1e_10() {
    let mut m = basic_net_model(2.0e-10, 1.0e-3, 8.31);
    let dir = std::env::temp_dir();
    assert!(!extend_net(&mut m, &dir).expect("extend_net"));
    assert_eq!(m.job.net_name.trim(), "basic.net");
}

#[test]
fn h_he_net_is_kept_below_both_temperature_and_density_thresholds() {
    let mut m = basic_net_model(0.0, 1.0e-3, 8.29);
    let dir = std::env::temp_dir();
    assert!(!extend_net(&mut m, &dir).expect("extend_net"));
    assert_eq!(m.job.net_name.trim(), "basic.net");
}
