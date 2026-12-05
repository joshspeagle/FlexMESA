// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `rsp/grid.rs`.

use crate::controls::{StarControls, StarJobControls};
use crate::rsp::def::{RspDerivedConsts, F_EDD_ISOTROPIC};
use crate::rsp::grid::copy_from_xh_to_rsp;
use crate::state::model::StarModel;

#[test]
fn test_copy_from_xh_to_rsp_updates_rmid_vol_and_prad() {
    let mut ctrl = StarControls {
        rsp_flag: true,
        ..StarControls::default()
    };
    ctrl.rsp.nz = 2;
    let mut model =
        StarModel::new(2, vec![1], StarJobControls::default(), ctrl);
    model.r_center = 1.0e11;
    model.ln_r =
        vec![spyres_math::log(1.2e11_f64), spyres_math::log(1.1e11_f64)];
    model.ln_t = vec![spyres_math::log(6.0e3_f64), spyres_math::log(8.0e3_f64)];
    model.lnd = vec![(-18.0_f64), (-17.0_f64)];
    model.dm = vec![1.0e28, 2.0e28];
    model.aux.rsp.erad_rsp = vec![1.0e12, 2.0e12];
    // Transcription check (`star/private/rsp_def.f90:594-619`): `et_rsp`
    // stays bit-identical as loaded without `sqrt(et)^2` round-trip.
    model.aux.rsp.et_rsp = vec![0.0, 2.0];
    model.rmid = vec![0.0, 0.0];
    model.prad = vec![0.0, 0.0];

    let dc = RspDerivedConsts::from_config(&model.controls.rsp, 2);
    copy_from_xh_to_rsp(&mut model, &dc);

    assert_eq!(model.aux.rsp.et_rsp[1].to_bits(), 2.0_f64.to_bits());
    assert_eq!(
        model.rmid[0].to_bits(),
        (0.5 * (model.r[0] + model.r[1])).to_bits()
    );
    assert_eq!(
        model.rmid[1].to_bits(),
        (0.5 * (model.r[1] + model.r_center)).to_bits()
    );
    assert_eq!(
        model.prad[0].to_bits(),
        (F_EDD_ISOTROPIC * model.aux.rsp.erad_rsp[0]
            / model.aux.rsp.vol_rsp[0])
            .to_bits()
    );
    assert_eq!(
        model.prad[1].to_bits(),
        (F_EDD_ISOTROPIC * model.aux.rsp.erad_rsp[1]
            / model.aux.rsp.vol_rsp[1])
            .to_bits()
    );
}
