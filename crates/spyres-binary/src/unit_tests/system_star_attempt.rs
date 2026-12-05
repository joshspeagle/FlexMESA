// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `system/star_attempt.rs`.

use crate::system::star_attempt::*;
use spyres_star::{load_zams_model, StarControls, StarJobControls};

#[test]
fn sync_vars_for_new_step_star_refreshes_rho_only_when_flagged() {
    let ctrl = StarControls {
        initial_mass: 5.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut star =
        load_zams_model(ctrl, StarJobControls::default()).expect("5 Msun");
    let lnd0 = star.lnd[0];
    let orig_rho0 = star.rho[0];
    star.lnd[0] = lnd0 + 0.05;
    star.aux.need_to_setvars = false;
    sync_vars_for_new_step_star(&mut star, true).expect("no-op when unflagged");
    assert!(
        (star.rho[0] - orig_rho0).abs() == 0.0,
        "rho should stay untouched when need_to_setvars=false"
    );
    assert!(star.photosphere.is_none());

    star.aux.need_to_setvars = true;
    sync_vars_for_new_step_star(&mut star, false)
        .expect("set_vars without photosphere on retry path");
    assert!(star.aux.need_to_setvars);
    let exp_rho = spyres_math::exp(lnd0 + 0.05);
    assert!(
        (star.rho[0] - exp_rho).abs() / exp_rho < 1.0e-12,
        "rho must track updated lnd after sync_vars_for_new_step_star"
    );
    assert!(star.photosphere.is_none());

    sync_vars_for_new_step_star(&mut star, true)
        .expect("set_vars with photosphere on post-remesh path");
    assert!(star.photosphere.is_some());
}
