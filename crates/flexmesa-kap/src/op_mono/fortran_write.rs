// SPDX-License-Identifier: GPL-3.0-or-later
//! gfortran list-directed output (`write(*,*)`) of default `REAL` and
//! `INTEGER` items, so that the messages the OP routines print can be compared
//! with MESA's output line for line (`#286`).
//!
//! Measured with the MESA SDK `x86_64-linux-26.6.1` gfortran 15.2.0: a record
//! starts with a blank; every numeric item is preceded by a blank separator;
//! a default `REAL` takes 16 columns, written as `F12.d` plus four blanks
//! with nine significant digits when $0.1 \le |x| < 10^9$ after rounding, and
//! as `1PE16.8E2` otherwise; a default `INTEGER` is right-justified in 11
//! columns. With `-fno-sign-zero` a negative zero prints without its sign.

/// One default-`REAL` item with its leading separator.
#[must_use]
pub fn real4(x: f32) -> String {
    if x.is_nan() {
        return format!(" {:>16}", "NaN");
    }
    if x.is_infinite() {
        let s = if x > 0.0 { "Infinity" } else { "-Infinity" };
        return format!(" {s:>16}");
    }
    if x == 0.0 {
        return format!(" {:>12}    ", "0.00000000");
    }
    // Nine significant digits; the exponent after rounding decides the form.
    let sci = format!("{:.8e}", x.abs());
    let (mant, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let e: i32 = exp.parse().unwrap_or(0);
    if (-1..=8).contains(&e) {
        let decimals = usize::try_from(8 - e).unwrap_or(0);
        let mut f = format!("{x:.decimals$}");
        if decimals == 0 {
            f.push('.');
        }
        format!(" {f:>12}    ")
    } else {
        let sign = if x < 0.0 { "-" } else { "" };
        let esign = if e < 0 { '-' } else { '+' };
        let num = format!("{sign}{mant}E{esign}{:02}", e.unsigned_abs());
        format!(" {num:>16}")
    }
}

/// One default-`INTEGER` item with its leading separator.
#[must_use]
pub fn int(i: i32) -> String {
    format!(" {i:>11}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lines written by the SDK gfortran for
    /// `write(*,*) "x", v, " to ", v` (`x` is a character item, so the record
    /// is `" x"` followed by the items).
    #[test]
    fn matches_measured_gfortran_output() {
        let cases: [(f32, &str); 12] = [
            (5.486_055_85, "   5.48605585    "),
            (-0.205_206_335, " -0.205206335    "),
            (-13.342_160_2, "  -13.3421602    "),
            (0.05, "   5.00000007E-02"),
            (1.0e10, "   1.00000000E+10"),
            (0.0, "   0.00000000    "),
            (123_456_789.0, "   123456792.    "),
            (-9.751_594_54, "  -9.75159454    "),
            (0.1, "  0.100000001    "),
            (0.099_999_994, "   9.99999940E-02"),
            (999_999_999.0, "   1.00000000E+09"),
            (1.0e-5, "   9.99999975E-06"),
        ];
        for (x, want) in cases {
            assert_eq!(real4(x), want, "{x}");
        }
        assert_eq!(int(-1), "          -1");
        assert_eq!(int(101), "         101");
    }
}
