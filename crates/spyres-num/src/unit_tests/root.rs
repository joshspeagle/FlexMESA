// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests for `root.rs`.

use crate::root::*;

/// With no sign change, the search widens until `i = 31`, where
/// upstream's default-integer `2**i` overflows, and stops there with an
/// explicit error (`num/private/mod_root.f90:199`, #669).
#[test]
fn look_for_brackets_errors_at_i_31_where_upstream_overflows() {
    let mut calls = 0_usize;
    let err = look_for_brackets(
        0.0,
        0.01,
        |x| {
            calls += 1;
            Ok((1.0 + x * x, 0.0))
        },
        100,
    )
    .expect_err("no sign change");
    assert!(err.to_string().contains("#669"), "{err}");
    // `i = 1` evaluates both ends, `i = 2..30` one end each.
    assert_eq!(calls, 2 + 29);
}

/// After Newton has found both `x1` and `x3`, upstream evaluates `f(x1)`
/// and `f(x3)` again, since Newton never sets `have_y1`/`have_y3`
/// (`num/private/mod_root.f90:109-114, 128-147`, #663).
#[test]
fn safe_root_with_guess_reevaluates_newton_brackets() {
    let mut calls = Vec::new();
    let (root, _) = safe_root_with_guess(
        |x| {
            calls.push(x);
            Ok((x - 0.3, 0.5))
        },
        0.0,
        0.1,
        None,
        None,
        None,
        None,
        3,
        50,
        1e-14,
        1e-14,
    )
    .expect("root");
    // Newton: 0 (y < 0), 0.6 (y > 0), 0 again; then f(x1), f(x3).
    assert_eq!(&calls[..5], &[0.0, 0.6, 0.0, 0.0, 0.6]);
    assert!((root - 0.3).abs() < 1e-12);
}

/// A Newton step is taken wherever `x - y/dydx` lands, with no range
/// test (`mod_root.f90:115`, #663).
#[test]
fn safe_root_with_guess_newton_is_unbounded() {
    let (root, _) = safe_root_with_guess(
        |x| Ok((x - 1.0e40, 1.0)),
        0.0,
        1.0,
        None,
        None,
        None,
        None,
        5,
        50,
        1e-12,
        1e-12,
    )
    .expect("one Newton step reaches the root");
    assert_eq!(root, 1.0e40);
}

/// The upstream search moves both ends at `i = 1` by `2*dx`, then the end
/// whose value is nearer zero, with `dx` used with its sign.
#[test]
fn look_for_brackets_follows_upstream_steps() {
    let ((x1, x3), (y1, y3)) =
        look_for_brackets(0.0, 0.5, |x| Ok((x - 2.5, 1.0)), 10)
            .expect("bracket");
    // i = 1: jump = 1, x1 = -1, x3 = 1, both values negative and
    // y1 < y3, so i = 2 moves x3 by jump = 2 to 3.
    assert_eq!((x1, x3), (-1.0, 3.0));
    assert!(y1 < 0.0 && y3 > 0.0);
}
