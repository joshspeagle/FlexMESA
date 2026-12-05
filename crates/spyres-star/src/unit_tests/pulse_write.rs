// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `pulse/write.rs`.

use crate::pulse::write::{fortran_0pe, fortran_1pe};

#[test]
fn fortran_0pe_and_1pe_match_gfortran_oracle_across_edge_values() {
    let cases = [
        (0.0_f64, "    0.0000000000E+00"),
        // MESA compiles with `-fno-sign-zero` (`utils/makefile_header:132`).
        (-0.0_f64, "    0.0000000000E+00"),
        (5.539_728_335_2, "    0.5539728335E+01"),
        (0.313_866_296_7, "    0.3138662967E+00"),
        (9.999_999_999_99, "    0.1000000000E+02"),
        (-123.456_789_012_3, "   -0.1234567890E+03"),
        (1.234_567_890_123e6, "    0.1234567890E+07"),
        (1.0e-100, "    0.1000000000E-99"),
        (f64::NAN, "                 NaN"),
    ];
    for (v, expected) in cases {
        assert_eq!(fortran_0pe(v, 20, 10, None), expected, "v={v:?}");
    }
    assert_eq!(fortran_1pe(-0.0_f64, 20, 10, None), "    0.0000000000E+00");
    assert_eq!(
        fortran_1pe(-0.0_f64, 26, 16, None),
        "    0.0000000000000000E+00"
    );
}
