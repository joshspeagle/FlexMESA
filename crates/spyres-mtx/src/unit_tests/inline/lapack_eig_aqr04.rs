// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `lapack/eig_aqr04.rs` (`#[cfg(test)] #[path]`).

use super::{iparmq, log_r_sp};

/// Distance, in binary64 ulps at `y`, from `y` to the nearest binary32
/// rounding midpoint (the halfway points between adjacent binary32
/// values).
#[allow(clippy::cast_possible_truncation)]
fn ulps_to_f32_midpoint(y: f64) -> f64 {
    let f = y as f32;
    let up = f32::from_bits(f.to_bits() + 1);
    let down = f32::from_bits(f.to_bits() - 1);
    let m_up = (f64::from(f) + f64::from(up)) / 2.0;
    let m_down = (f64::from(f) + f64::from(down)) / 2.0;
    let d = (y - m_up).abs().min((y - m_down).abs());
    let ulp = f64::from_bits(y.to_bits() + 1) - y;
    d / ulp
}

/// `IPARMQ` line 271 (`iparmq.f:271`) evaluates the CRMATH binary32 log
/// of `REAL(NH)` and of `2.0`. Rounding the crlibm binary64 log (error
/// below one binary64 ulp) to binary32 gives the correctly rounded
/// binary32 log whenever the binary64 value is more than one binary64
/// ulp from a binary32 rounding midpoint; require more than 4.
#[test]
#[allow(clippy::cast_precision_loss)]
fn log_r_sp_matches_correct_rounding_for_iparmq_arguments() {
    let mut worst = f64::INFINITY;
    for nh in 2..=100_000_u32 {
        let y = spyres_math::log(f64::from(nh as f32));
        worst = worst.min(ulps_to_f32_midpoint(y));
    }
    let y2 = spyres_math::log(2.0);
    worst = worst.min(ulps_to_f32_midpoint(y2));
    assert!(
        worst > 4.0,
        "binary64 log within {worst} ulps of a midpoint"
    );
    assert_eq!(log_r_sp(1.0).to_bits(), 0);
}

/// `IPARMQ` values worked by hand from `iparmq.f:259-343`.
#[test]
fn iparmq_returns_upstream_tuning_values() {
    // NH = 800 >= 590 -> NS = 64; INWIN: NH > 500 -> 3*64/2 = 96.
    assert_eq!(iparmq(15, "DLAQR0", "SV", 800, 1, 800, 2400), 64);
    assert_eq!(iparmq(13, "DLAQR0", "SV", 800, 1, 800, 2400), 96);
    assert_eq!(iparmq(12, "DLAQR0", "SV", 800, 1, 800, 2400), 75);
    assert_eq!(iparmq(14, "DLAQR0", "SV", 800, 1, 800, 2400), 14);
    assert_eq!(iparmq(16, "DLAQR0", "SV", 800, 1, 800, 2400), 2);
    // NH = 200: NS = MAX(10, 200/NINT(7.64)) = MAX(10, 25) = 25 -> 24.
    assert_eq!(iparmq(15, "DLAQR4", "EN", 200, 1, 200, 600), 24);
    // NH = 40 -> NS = 4; IACC22 with NS < 14 -> 0.
    assert_eq!(iparmq(15, "DLAQR4", "EN", 40, 1, 40, 120), 4);
    assert_eq!(iparmq(16, "dlaqr4", "EN", 40, 1, 40, 120), 0);
    assert_eq!(iparmq(17, "DLAQR0", "SV", 40, 1, 40, 120), 10);
    assert_eq!(iparmq(18, "DLAQR0", "SV", 40, 1, 40, 120), -1);
}
