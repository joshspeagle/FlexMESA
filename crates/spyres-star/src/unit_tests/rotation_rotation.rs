// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `rotation/rotation.rs`.

use crate::controls::{StarControls, StarJobControls};
use crate::hydro::rotation::use_xh_to_update_i_rot_and_j_rot;
use crate::init::zams::load_zams_model;
use crate::rotation::rotation::conserve_shell_j_rot_and_distortion;

#[test]
fn test_conserve_shell_j_rot_preserves_j_rot_and_rebuilds_omega() {
    let ctrl = StarControls {
        initial_mass: 1.0,
        rotation_flag: true,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(ctrl, StarJobControls::default()).expect("1 Msun ZAMS");
    model.omega.fill(2.0e-4);
    use_xh_to_update_i_rot_and_j_rot(&mut model);
    let j_before = model.j_rot.clone();
    assert!(j_before.iter().all(|&j| j > 0.0));
    model.omega.fill(0.0);

    conserve_shell_j_rot_and_distortion(&mut model);
    assert!(model.nz > 0);
    for k in 0..model.nz {
        assert_eq!(
            model.j_rot[k].to_bits(),
            j_before[k].to_bits(),
            "j_rot[{k}] must be preserved"
        );
        assert_eq!(
            model.omega[k].to_bits(),
            (model.j_rot[k] / model.aux.i_rot[k]).to_bits(),
            "omega[{k}] must be j_rot / i_rot"
        );
    }
    assert!(model.aux.fp_rot[0] < 1.0 && model.aux.ft_rot[0] < 1.0);
}

#[test]
fn test_conserve_shell_j_rot_is_noop_when_rotation_flag_false() {
    let ctrl = StarControls {
        initial_mass: 1.0,
        rotation_flag: false,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(ctrl, StarJobControls::default()).expect("1 Msun ZAMS");
    model.omega.fill(5.0e-5);
    model.j_rot.fill(0.0);
    model.aux.fp_rot.fill(1.0);
    model.aux.ft_rot.fill(1.0);
    model.aux.i_rot.fill(0.0);
    let fp_before = model.aux.fp_rot.clone();
    let ft_before = model.aux.ft_rot.clone();
    let i_before = model.aux.i_rot.clone();
    let j_before = model.j_rot.clone();

    conserve_shell_j_rot_and_distortion(&mut model);
    assert_eq!(model.aux.fp_rot, fp_before);
    assert_eq!(model.aux.ft_rot, ft_before);
    assert_eq!(model.aux.i_rot, i_before);
    assert_eq!(model.j_rot, j_before);
}
