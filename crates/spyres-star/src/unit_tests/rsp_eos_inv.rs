// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `rsp/eos_inv.rs`.

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::init::zams::load_zams_model;
use crate::rsp::eos_inv::get_surf_p_t_kap;
use crate::rsp::eos_kap::RspChemCache;

#[test]
fn test_get_surf_p_t_kap_errors_loudly_on_use_other_kap() {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    let chem = RspChemCache::from_model_zone0(&model).expect("chem cache");
    let r0 = spyres_math::exp(model.ln_r[0]);

    let ok_res = get_surf_p_t_kap(
        &model,
        &chem,
        model.mstar,
        r0,
        model.lum[0],
        2.0 / 3.0,
        1.0e-2,
    );
    assert!(ok_res.is_ok(), "baseline get_surf_p_t_kap: {ok_res:?}");

    model.controls.use_other_kap = true;
    let err = get_surf_p_t_kap(
        &model,
        &chem,
        model.mstar,
        r0,
        model.lum[0],
        2.0 / 3.0,
        1.0e-2,
    )
    .expect_err("use_other_kap must fail loudly in get_surf_p_t_kap");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err}");
    assert!(err.to_string().contains("use_other_kap"), "{err}");
}
