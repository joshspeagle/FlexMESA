// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `init/relax_mass_comp.rs` (`#[cfg(test)] #[path]`).

use super::{do1_relax_l_center, do1_relax_r_center};
use crate::{
    hydro::vars::set_vars, load_zams_model, StarControls, StarJobControls,
};

#[test]
fn relax_r_center_and_l_center_sync_xh_across_set_vars_unpack_xh() {
    let mut model = load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS");
    model.pack_xh();

    let new_r_center = 1.0e8_f64;
    do1_relax_r_center(&mut model, new_r_center).expect("do1_relax_r_center");
    let new_l_center = 2.5e32_f64;
    do1_relax_l_center(&mut model, new_l_center).expect("do1_relax_l_center");

    let want_lnr = model.ln_r.clone();
    let want_lum = model.lum.clone();
    let nvar = model.layout.nvar_hydro;
    for k in 0..model.nz {
        assert_eq!(
            model.xh[k * nvar + model.layout.i_lnr].to_bits(),
            want_lnr[k].to_bits()
        );
        assert_eq!(
            model.xh[k * nvar + model.layout.i_lum].to_bits(),
            want_lum[k].to_bits()
        );
    }

    set_vars(&mut model).expect("set_vars unpack_xh must preserve relax");
    for k in 0..model.nz {
        assert_eq!(model.ln_r[k].to_bits(), want_lnr[k].to_bits());
        assert_eq!(model.lum[k].to_bits(), want_lum[k].to_bits());
    }
}
