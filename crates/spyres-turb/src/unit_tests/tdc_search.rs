// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests extracted from `crates/spyres-turb/src/tdc_search.rs`.

use crate::tdc_search::{
    af_bisection_search, dq_dz_bisection_search, q_bisection_search,
};
use crate::tdc_support::{compute_q, set_y, TdcInfo};

fn sample_tdc_info(a0: f64, c0: f64, l: f64, l0: f64) -> TdcInfo<f64> {
    TdcInfo {
        include_mlt_corr_to_tdc: false,
        use_tdc_enthalpy_flux_limiter: false,
        mixing_length_alpha: 2.0,
        tdc_alpha_c: 1.0,
        tdc_alpha_s: 1.0,
        tdc_alpha_d: 1.0,
        tdc_alpha_r: 0.0,
        tdc_alpha_pt: 0.0,
        dt: 1.0,
        a0,
        c0,
        l,
        l0,
        gradl: 0.4,
        grada: 0.4,
        t: 1.0e5,
        rho: 1.0,
        dv: 0.0,
        cp: 1.0e8,
        kap: 1.0,
        hp: 1.0e9,
        gamma: 1.0,
        eq_div_w: 0.0,
        h: 1.0e13,
    }
}

#[test]
fn q_bisection_handles_sub_1e154_residuals_and_neg_inf_upper_bound() {
    let tiny = sample_tdc_info(0.0, 0.0, 2.0e-180, 1.0e-180);
    let mut lb = -100.0;
    let mut ub = 100.0;
    let z = q_bisection_search(&tiny, true, &mut lb, &mut ub)
        .expect("sub-1e-154 bracket must bisect cleanly");
    assert!(ub - lb < 1.0);
    let (q_lb, _) = compute_q(&tiny, set_y(true, lb));
    let (q_ub, _) = compute_q(&tiny, set_y(true, ub));
    assert!(q_lb > 0.0 && q_ub < 0.0);
    assert!(lb <= z && z <= ub);

    let huge = sample_tdc_info(0.0, 1.0e270, 2.0e250, 1.0e250);
    let (_, af_ub) = compute_q(&huge, set_y(true, 100.0));
    let (q_huge_ub, _) = compute_q(&huge, set_y(true, 100.0));
    assert!(af_ub.is_finite());
    assert_eq!(q_huge_ub, f64::NEG_INFINITY);
    let mut lb_h = -100.0;
    let mut ub_h = 100.0;
    let z_h = q_bisection_search(&huge, true, &mut lb_h, &mut ub_h)
        .expect("opposite-sign -Inf upper bound must bisect cleanly");
    assert!(ub_h - lb_h < 1.0);
    assert!(lb_h <= z_h && z_h <= ub_h);
}

#[test]
fn dq_dz_bisection_handles_sub_1e154_derivatives() {
    let tiny = sample_tdc_info(1.0e5, 1.0e-180, 1.0e-180, 1.0e-180);
    let z0 = af_bisection_search(&tiny, -10.0, 10.0)
        .expect("Af_bisection_search must locate cutoff");
    let z1 = dq_dz_bisection_search(&tiny.to_z_dual(), -10.0, z0)
        .expect("sub-1e-154 dQ/dZ bracket must bisect cleanly");
    assert!((-10.0..=z0).contains(&z1));
    let (_, af) = compute_q(&tiny, set_y(false, z1));
    assert!(af > 0.0);
}
