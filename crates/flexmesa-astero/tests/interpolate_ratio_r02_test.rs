// SPDX-License-Identifier: GPL-3.0-or-later
//! `interpolate_ratio_r02` follows upstream `astero_support.f90:520-550`
//! line by line, including the indexing recorded as deferred upstream bug
//! #870 (#868).

use flexmesa_astero::interpolate_ratio_r02;

const FREQS: [f64; 5] = [100.0, 200.0, 300.0, 400.0, 500.0];
const RATIOS: [f64; 4] = [1.0, 2.0, 3.0, 10.0];

#[test]
fn interpolation_spans_from_first_unskipped_entry_not_neighbours() {
    // freq = 350: i_lo stays at entry 1, i_hi reaches entry 4 (400), so
    // alfa = (350 - 100)/(400 - 100) and the result is
    // alfa*10 + (1 - alfa)*1 = 8.5, not the neighbour value 6.5.
    let sig = [1.0, 1.0, 1.0, 1.0];
    let r = interpolate_ratio_r02(350.0, &FREQS, &RATIOS, &sig, 5);
    assert!((r - 8.5).abs() <= 1.0e-12, "got {r}");
}

#[test]
fn entries_with_zero_sigma_are_skipped_for_both_ends() {
    // Entry 1 skipped: i_lo = 2 (200), i_hi = 3 (300) at freq = 250, so
    // 0.5*3 + 0.5*2 = 2.5.
    let sig = [0.0, 1.0, 1.0, 1.0];
    let r = interpolate_ratio_r02(250.0, &FREQS, &RATIOS, &sig, 5);
    assert!((r - 2.5).abs() <= 1.0e-12, "got {r}");
}

#[test]
fn clamps_below_first_and_above_last_unskipped_entry() {
    let sig = [1.0, 1.0, 1.0, 1.0];
    assert_eq!(interpolate_ratio_r02(50.0, &FREQS, &RATIOS, &sig, 5), 1.0);
    // Entry 5 has no sigma (past ratios_n), so the last unskipped entry is 4.
    assert_eq!(interpolate_ratio_r02(450.0, &FREQS, &RATIOS, &sig, 5), 10.0);
}

#[test]
fn returns_zero_when_every_sigma_is_zero() {
    let sig = [0.0; 4];
    assert_eq!(interpolate_ratio_r02(250.0, &FREQS, &RATIOS, &sig, 5), 0.0);
}
