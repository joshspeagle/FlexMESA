// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `step/retry_timestep.rs`.

use crate::step::timestep::{
    binary_pick_next_timestep, BinaryTimestepControls, B_TLIM_COMP,
};
use crate::step::trial::TrialDecision;
use crate::system::system::BinarySystem;
use spyres_const::SECYER;
use spyres_star::StarError;

use crate::inlist::controls::BinaryInlistControls;
use crate::step::timestep::B_TLIM_ROCHE;
use spyres_star::{load_zams_model, StarControls, StarJobControls};

#[test]
fn test_eval_star_stopping_limits_propagates_redo_retry_terminate_and_err() {
    let mut donor = load_zams_model(
        StarControls {
            initial_mass: 1.5,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.5 Msun donor");
    spyres_star::io::report::set_phot_info(&mut donor);
    donor.dt = 1.0e3 * SECYER;
    donor.dt_next = donor.dt;
    let bctrl = BinaryInlistControls {
        m1_msun: 1.5,
        m2_msun: 1.0,
        initial_period_in_days: 5.0,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys = BinarySystem::from_controls_point_mass(donor, bctrl)
        .expect("detached binary");

    // 1. KeepGoing; with star 2 a point mass, upstream `s` is star 1.
    let mut s_star = 0_usize;
    let (dec, dt_opt, _) = sys
        .eval_star_stopping_limits([false, false], &mut s_star)
        .expect("default keep_going");
    assert_eq!(dec, TrialDecision::KeepGoing);
    assert!(dt_opt.is_none());
    assert_eq!(s_star, 1);

    // 2. Redo (target-hitting `when_to_stop_atol` on `max_age`)
    sys.donor.star_age = 100.0;
    sys.donor.controls.max_age = 50.0;
    sys.donor.controls.ts_stop.when_to_stop_atol = 1.0;
    sys.donor.controls.ts_stop.when_to_stop_rtol = 0.0;
    let (dec_redo, dt_redo, _) = sys
        .eval_star_stopping_limits([false, false], &mut s_star)
        .expect("target redo");
    assert_eq!(dec_redo, TrialDecision::Redo);
    assert_eq!(dt_redo, Some(0.5 * sys.donor.dt));

    // 3. Terminate (within tolerance)
    sys.donor.controls.ts_stop.when_to_stop_atol = 100.0;
    let (dec_term, dt_term, _) = sys
        .eval_star_stopping_limits([false, false], &mut s_star)
        .expect("target terminate");
    assert_eq!(dec_term, TrialDecision::Terminate(String::from("max_age")));
    assert!(dt_term.is_none());
    sys.donor.controls.max_age = -1.0;

    // 4. Retry (`retry_for_v_above_clight`)
    sys.donor.controls.v_flag = true;
    sys.donor.controls.ts_stop.retry_for_v_above_clight = true;
    sys.donor.v[0] = 1.1 * spyres_const::CLIGHT;
    let (dec_retry, _, _) = sys
        .eval_star_stopping_limits([false, false], &mut s_star)
        .expect("v > c retry");
    assert_eq!(dec_retry, TrialDecision::Retry);
    sys.donor.v[0] = 0.0;
    sys.donor.controls.v_flag = false;

    // 5. Fatal Err (`#264` `peak_burn_vconv_div_cs > 0.75 * limit`)
    let k_pk = sys.donor.nz - 2;
    sys.donor.eps_nuc.fill(0.0);
    sys.donor.eps_nuc[k_pk] = 1.0e10;
    sys.donor.conv_vel[k_pk] = 0.8 * sys.donor.csound[k_pk];
    sys.donor.controls.ts_stop.peak_burn_vconv_div_cs_limit = 1.0;
    let err = sys
        .eval_star_stopping_limits([false, false], &mut s_star)
        .expect_err("#264 fatal error must propagate");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

pub(crate) fn point_mass_test_system(max_tries: i64) -> BinarySystem {
    let mut donor = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.0 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut donor);
    let bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        max_tries_to_achieve: max_tries,
        terminate_if_initial_overflow: false,
        varcontrol_ms: 3.0e-3,
        ..BinaryInlistControls::default()
    };
    BinarySystem::from_controls_point_mass(donor, bctrl)
        .expect("detached point-mass binary")
}

#[test]
fn test_binary_pick_sets_max_timestep_varcontrol_and_clears_ignore_flag() {
    let mut sys = point_mass_test_system(0);
    sys.ignore_hard_limits_this_step = true;
    let vc0 = sys.donor.controls.varcontrol_target;
    assert!((vc0 - 3.0e-3).abs() > 0.0, "inlist value differs");
    let ctrl = BinaryTimestepControls {
        max_timestep_sec: 10.0 * SECYER,
        ignore_hard_limits_this_step: true,
        ..BinaryTimestepControls::default()
    };
    sys.max_timestep_sec = ctrl.max_timestep_sec;
    let want = binary_pick_next_timestep(&ctrl).expect("finite limits");
    let dec = sys.pick_binary_timestep(&ctrl).expect("pick");
    assert_eq!(dec, TrialDecision::KeepGoing);
    assert_eq!(sys.max_timestep_sec.to_bits(), want.0.to_bits());
    assert_eq!(sys.dt_why_reason, want.1);
    // `binary_timestep.f90:306-309`: detached, donor on the main sequence.
    assert_eq!(sys.donor.controls.varcontrol_target, 3.0e-3);
    assert!(!sys.ignore_hard_limits_this_step);
}

#[test]
fn test_binary_pick_hard_limit_returns_retry_before_any_state_change() {
    let mut sys = point_mass_test_system(0);
    sys.controls.fj_hard = 0.01;
    sys.ignore_hard_limits_this_step = false;
    sys.max_timestep_sec = 7.0;
    let vc0 = sys.donor.controls.varcontrol_target;
    let ctrl = BinaryTimestepControls {
        angular_momentum_j: 0.9e52,
        angular_momentum_j_old: 1.0e52,
        fj: 0.001,
        ..BinaryTimestepControls::default()
    };
    let dec = sys.pick_binary_timestep(&ctrl).expect("pick");
    assert_eq!(dec, TrialDecision::Retry);
    assert!(sys.have_to_reduce_timestep_due_to_j);
    assert_eq!(sys.max_timestep_sec, 7.0);
    assert_eq!(sys.donor.controls.varcontrol_target, vc0);
    assert_eq!(sys.counters.num_hard_limit_retries, 1);
}

#[test]
fn test_set_star_timesteps_caps_dt_next_and_marks_tlim_binary() {
    let mut sys = point_mass_test_system(0);
    sys.donor.dt_next = 100.0;
    sys.donor.why_tlim_neg_x = true;
    sys.max_timestep_sec = 40.0;
    sys.dt_why_reason = B_TLIM_ROCHE;
    sys.set_star_timesteps();
    assert_eq!(sys.donor.dt_next, 40.0);
    assert!(!sys.donor.why_tlim_neg_x);
    assert_eq!(sys.dt_why_reason, B_TLIM_ROCHE);

    sys.donor.why_tlim_neg_x = true;
    sys.max_timestep_sec = 50.0;
    sys.set_star_timesteps();
    assert_eq!(sys.donor.dt_next, 40.0);
    assert!(sys.donor.why_tlim_neg_x);
    assert_eq!(sys.dt_why_reason, B_TLIM_COMP);
}
