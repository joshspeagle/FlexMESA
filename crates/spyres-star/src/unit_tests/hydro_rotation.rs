// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `hydro/rotation.rs`.

use crate::hydro::rotation::{
    eval_i_rot, w_div_w_roche_jrot, w_div_w_roche_omega,
};
use spyres_const::{M_SUN, R_SUN, STANDARD_CGRAV, TWO_THIRDS};

#[test]
fn test_w_div_w_roche_zero_inputs_return_exact_zero() {
    assert_eq!(
        w_div_w_roche_jrot(
            R_SUN,
            M_SUN,
            0.0,
            STANDARD_CGRAV,
            0.89,
            0.90,
            false
        ),
        0.0
    );
    assert_eq!(
        w_div_w_roche_omega(
            R_SUN,
            M_SUN,
            0.0,
            STANDARD_CGRAV,
            0.89,
            0.90,
            false
        ),
        0.0
    );
}

#[test]
fn test_w_div_w_roche_bisection_matches_independent_upstream_formulas() {
    let j_06 = 1.349_317_070_741_989_9e18;
    let w_j = w_div_w_roche_jrot(
        R_SUN,
        M_SUN,
        j_06,
        STANDARD_CGRAV,
        0.89,
        0.90,
        false,
    );
    assert!(
        (w_j - 0.6).abs() <= 5.0e-7,
        "w_div_w_roche_jrot expected 0.6 within bisection tol 5e-7, got {w_j:.16e}"
    );
    // Sign symmetry for negative jrot below cap (`hydro_rotation.f90:175-177`).
    let w_j_neg = w_div_w_roche_jrot(
        R_SUN,
        M_SUN,
        -j_06,
        STANDARD_CGRAV,
        0.89,
        0.90,
        false,
    );
    assert_eq!(w_j_neg, -w_j);

    let om_06 = 3.437_423_581_036_710_3e-4;
    let w_om = w_div_w_roche_omega(
        R_SUN,
        M_SUN,
        om_06,
        STANDARD_CGRAV,
        0.89,
        0.90,
        false,
    );
    assert!(
        (w_om - 0.6).abs() <= 5.0e-7,
        "w_div_w_roche_omega expected 0.6 within bisection tol 5e-7, got {w_om:.16e}"
    );
    let w_om_neg = w_div_w_roche_omega(
        R_SUN,
        M_SUN,
        -om_06,
        STANDARD_CGRAV,
        0.89,
        0.90,
        false,
    );
    assert_eq!(w_om_neg, -w_om);
}

#[test]
fn test_w_div_w_roche_hard_cap_and_sigmoid_asymptote_match_upstream() {
    // Hard cap when `w_div_wc_flag = false` returns exact `max_w`.
    assert_eq!(
        w_div_w_roche_jrot(
            R_SUN,
            M_SUN,
            1.0e22,
            STANDARD_CGRAV,
            0.89,
            0.90,
            false
        ),
        0.89
    );
    assert_eq!(
        w_div_w_roche_omega(
            R_SUN,
            M_SUN,
            1.0e-1,
            STANDARD_CGRAV,
            0.89,
            0.90,
            false
        ),
        0.89
    );

    // Smooth sigmoid cap when `w_div_wc_flag = true` approaches `max_w2 = 0.90`.
    let w_sig_j = w_div_w_roche_jrot(
        R_SUN,
        M_SUN,
        1.0e22,
        STANDARD_CGRAV,
        0.89,
        0.90,
        true,
    );
    assert!(
        (w_sig_j - 0.90).abs() <= 1.0e-6,
        "sigmoid jrot asymptote expected 0.90, got {w_sig_j:.16e}"
    );
    let w_sig_om = w_div_w_roche_omega(
        R_SUN,
        M_SUN,
        1.0e-1,
        STANDARD_CGRAV,
        0.89,
        0.90,
        true,
    );
    assert!(
        (w_sig_om - 0.90).abs() <= 1.0e-6,
        "sigmoid omega asymptote expected 0.90, got {w_sig_om:.16e}"
    );
}

#[test]
fn test_eval_i_rot_closed_forms_and_paxton_2019_polynomial() {
    assert_eq!(eval_i_rot(R_SUN, 0.6, true), TWO_THIRDS * R_SUN * R_SUN);
    assert_eq!(eval_i_rot(R_SUN, 0.0, false), TWO_THIRDS * (R_SUN * R_SUN));

    let expected_06 = 3.921_503_060_173_274e21;
    let got_06 = eval_i_rot(R_SUN, 0.6, false);
    let rel = (got_06 - expected_06).abs() / expected_06;
    assert!(
        rel < 1.0e-14,
        "eval_i_rot(R_SUN, 0.6) mismatch: got {got_06:.16e}, expected {expected_06:.16e}"
    );
}
