// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `hydro/eqns.rs` (`#[cfg(test)] #[path]`).

use super::*;

#[test]
fn test_max_one_ad_heaviside_at_equality_halves_the_derivatives() {
    // `Heaviside(0) = 0.5` (`auto_diff/private/support_functions.f90:63`).
    let at_one = StarAdOrder1::variable(1.0, I_LNT_00);
    let m = max_one_ad(at_one);
    assert_eq!(m.val, 1.0);
    assert_eq!(m.d1[I_LNT_00], 0.5);
    let above = max_one_ad(StarAdOrder1::variable(2.0, I_LNT_00));
    assert_eq!((above.val, above.d1[I_LNT_00]), (2.0, 1.0));
    let below = max_one_ad(StarAdOrder1::variable(0.5, I_LNT_00));
    assert_eq!((below.val, below.d1[I_LNT_00]), (1.0, 0.0));
}
