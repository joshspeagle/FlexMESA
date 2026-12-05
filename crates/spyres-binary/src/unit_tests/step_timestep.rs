// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `step/timestep.rs`.

use spyres_const::{MSUN, SECYER};
use spyres_star::StarError;

use crate::step::timestep::*;

#[test]
fn test_f3_8_point_mass_accretor_fdm_and_hard_limits() {
    let ctrl = BinaryTimestepControls {
        donor_time_step_yr: 100.0,
        max_timestep_sec: -1.0,
        dt_softening_factor: 0.0,
        is_point_mass_companion: true,
        m: [19.99 * MSUN, 1.42 * MSUN],
        m_old: [20.0 * MSUN, 1.40 * MSUN],
        fm: -1.0,
        fr: -1.0,
        fj: -1.0,
        fa: -1.0,
        fe: -1.0,
        fdm: 0.005,
        ..BinaryTimestepControls::default()
    };
    let (max_dt_sec, reason) =
        binary_pick_next_timestep(&ctrl).expect("finite limits");
    assert_eq!(reason, B_TLIM_DM);
    // Donor relative mass change is 0.0005, point-mass accretor is 0.02/1.40 = 1/70 > 0.005,
    // so accretor sets `dtdm = 100 / ((1/70) / 0.005) = 35 yr`.
    assert!((max_dt_sec / SECYER - 35.0).abs() < 1.0e-12);

    let viol =
        check_binary_hard_limits(&ctrl, -1.0, -1.0, -1.0, -1.0, -1.0, 0.01);
    assert_eq!(viol, Some(BinaryHardLimitViolation::FdmHardAccretor));

    let mut ignored = ctrl;
    ignored.ignore_hard_limits_this_step = true;
    assert_eq!(
        check_binary_hard_limits(&ignored, -1.0, -1.0, -1.0, -1.0, -1.0, 0.01),
        None
    );
}

#[test]
fn test_f3_8_first_model_zeros_orbital_deltas_and_fj_hard_sets_j_flag() {
    let mut ctrl = BinaryTimestepControls {
        doing_first_model_of_run: true,
        angular_momentum_j: 0.9 * 1.0e52,
        angular_momentum_j_old: 1.0e52,
        fj: 0.001,
        ..BinaryTimestepControls::default()
    };
    assert_eq!(
        check_binary_hard_limits(&ctrl, -1.0, -1.0, 0.01, -1.0, -1.0, -1.0),
        None
    );
    ctrl.doing_first_model_of_run = false;
    let viol =
        check_binary_hard_limits(&ctrl, -1.0, -1.0, 0.01, -1.0, -1.0, -1.0);
    assert_eq!(viol, Some(BinaryHardLimitViolation::FjHard));
    assert!(
        viol.is_some_and(BinaryHardLimitViolation::reduces_timestep_due_to_j)
    );
}

#[test]
fn test_nan_limit_is_an_explicit_error_like_upstream_mesa_error() {
    // `binary_timestep.f90:278-280`: with a NaN step every limit is NaN,
    // no limit equals the minimum and upstream stops in `mesa_error`.
    let all_nan = BinaryTimestepControls {
        donor_time_step_yr: f64::NAN,
        ..BinaryTimestepControls::default()
    };
    assert!(matches!(
        binary_pick_next_timestep(&all_nan),
        Err(StarError::ConvergenceFailure(_))
    ));
}
