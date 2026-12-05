// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `micro::micro::clamp_xa_tests`.

use crate::micro::micro::clamp_and_renormalize_xa;

#[test]
fn in_range_sum_within_tolerance_is_untouched() {
    let mut xa = [0.7, 0.3 + 5.0e-13, 0.0];
    let before = xa;
    clamp_and_renormalize_xa(&mut xa);
    assert_eq!(xa.map(f64::to_bits), before.map(f64::to_bits));
}

#[test]
fn negative_fraction_is_clamped_and_sum_renormalized() {
    let mut xa = [1.0000004, -4.1e-7, 0.0];
    clamp_and_renormalize_xa(&mut xa);
    assert_eq!(xa[1], 0.0);
    assert_eq!(xa[0], 1.0);
    assert_eq!(xa.iter().sum::<f64>(), 1.0);
}

#[test]
fn fraction_above_one_is_clamped_then_sum_divides() {
    let mut xa = [1.5, 0.5];
    clamp_and_renormalize_xa(&mut xa);
    assert_eq!(xa, [1.0 / 1.5, 0.5 / 1.5]);
}
