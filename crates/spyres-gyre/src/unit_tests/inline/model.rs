// SPDX-License-Identifier: GPL-3.0-only
//! Private unit tests for `model.rs` (`#[cfg(test)] #[path]`).

use super::*;
use crate::powi::powi_const;

#[test]
fn local_power_helpers_equal_the_verified_gcc_chains() {
    for &x in &[0.3_f64, 1.7, -2.9, 1e-100, 3.3e77] {
        assert_eq!(p2(x).to_bits(), powi_const(x, 2).unwrap().to_bits());
        assert_eq!(p3(x).to_bits(), powi_const(x, 3).unwrap().to_bits());
        assert_eq!(p4(x).to_bits(), powi_const(x, 4).unwrap().to_bits());
    }
}
