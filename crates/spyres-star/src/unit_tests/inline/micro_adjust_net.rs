// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `micro/adjust_net.rs` (`#[cfg(test)] #[path]`).

use super::*;

#[test]
fn model_number_string_zero_pads_to_five_digits_and_wraps() {
    assert_eq!(string_for_model_number(1, 5), "00001");
    assert_eq!(string_for_model_number(37, 5), "00037");
    assert_eq!(string_for_model_number(123_456, 5), "23456");
    assert_eq!(string_for_model_number(100_000, 5), "100000");
}

#[test]
fn element_n_range_spans_neut_and_the_xtra_placeholders_for_z0() {
    // `chem/data/isotopes.data`: Z = 0 holds neut (N = 1) and the
    // placeholders xtra1 (N = 100) and xtra2 (N = 200).
    let r = element_n_range();
    assert_eq!(r[0], (1, 200));
    assert_eq!(r[1].0, 0);
    assert!(r[1].1 >= 2);
}
