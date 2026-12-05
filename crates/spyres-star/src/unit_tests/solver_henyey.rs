// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `solver/henyey.rs`.

use crate::solver::henyey::next_line_search_alam;

#[test]
fn test_first_backtrack_minimises_quadratic_model() {
    // tmplam = -(-2) / (2 * (1.5 - 1 + 2)) = 2 / 5.
    let alam = next_line_search_alam(true, -2.0, 1.5, 1.0, 0.0, 1.0, 0.0, 1e-3);
    assert_eq!(alam, 2.0 / 5.0);
}

#[test]
fn test_first_backtrack_is_floored_at_alam_factor_times_alam() {
    // tmplam = 2 / (2 * (10 - 1 + 2)) = 1/11 < 0.2 * alam = 0.2.
    let alam =
        next_line_search_alam(true, -2.0, 10.0, 1.0, 0.0, 1.0, 0.0, 1e-3);
    assert_eq!(alam, 0.2);
}

#[test]
fn test_first_backtrack_has_no_upper_cap() {
    // tmplam = 2 / (2 * (-0.5 - 1 + 2)) = 2; upstream caps only the
    // cubic branch (`star_solver.f90:926`).
    let alam =
        next_line_search_alam(true, -2.0, -0.5, 1.0, 0.0, 1.0, 0.0, 1e-3);
    assert_eq!(alam, 2.0);
}

#[test]
fn test_first_backtrack_with_infinite_tmplam_propagates_like_upstream() {
    // f - fold - slope = -1 - 1 + 2 = 0, so tmplam = 2 / 0 = +inf.
    // Upstream has no finite-value guard (`star_solver.f90:870-931`),
    // so `alam = max(+inf, 0.2, min_corr_coeff) = +inf`.
    let alam =
        next_line_search_alam(true, -2.0, -1.0, 1.0, 0.0, 1.0, 0.0, 1e-3);
    assert_eq!(alam, f64::INFINITY);
}

#[test]
fn test_cubic_backtrack_returns_alam_factor_times_alam() {
    // The cubic minimiser is 0.1408... (a2 > 0 branch), capped at
    // 0.2 * alam = 0.1 by line 926 and floored at 0.2 * alam by line 931.
    let alam =
        next_line_search_alam(false, -1.0, 1.2, 1.0, 1.5, 0.5, 1.0, 1e-3);
    assert_eq!(alam, 0.5 * 0.2);
}

#[test]
fn test_backtrack_is_floored_at_min_corr_coeff() {
    let alam = next_line_search_alam(false, -1.0, 1.2, 1.0, 1.5, 0.5, 1.0, 0.3);
    assert_eq!(alam, 0.3);
}
