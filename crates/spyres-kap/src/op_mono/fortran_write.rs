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

/// One `1PD26.16` item (MESA's `formats` include, e.g. format `2`:
/// `(a55,i12,99(1pd26.16))`): 17 significant digits, a `D` exponent of two
/// digits, or three digits without the letter when the exponent exceeds 99.
#[must_use]
pub fn d26_16(x: f64) -> String {
    if x.is_nan() {
        return format!("{:>26}", "NaN");
    }
    if x.is_infinite() {
        let s = if x > 0.0 { "Infinity" } else { "-Infinity" };
        return format!("{s:>26}");
    }
    let x = if x == 0.0 { 0.0 } else { x };
    let sci = format!("{x:.16e}");
    let (mant, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let e: i32 = exp.parse().unwrap_or(0);
    let sign = if e < 0 { '-' } else { '+' };
    let ea = e.unsigned_abs();
    let num = if ea > 99 {
        format!("{mant}{sign}{ea:03}")
    } else {
        format!("{mant}D{sign}{ea:02}")
    };
    format!("{num:>26}")
}

/// An `A55` item: right-justified in 55 columns.
#[must_use]
pub fn a55(s: &str) -> String {
    format!("{s:>55}")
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
        // `write(*,2)` lines measured with the same compiler.
        assert_eq!(
            format!(
                "{}{:>12}{}{}",
                a55("op_mono_get_radacc bad logT logRho"),
                17,
                d26_16(4.8),
                d26_16(-1.234_567_890_123_456_7)
            ),
            "                     op_mono_get_radacc bad logT logRho          \
             17    4.7999999999999998D+00   -1.2345678901234567D+00"
        );
        assert_eq!(d26_16(-0.0), "    0.0000000000000000D+00");
        assert_eq!(d26_16(1.5e-120), "    1.5000000000000001-120");
        assert_eq!(d26_16(1.0e100), "    1.0000000000000000+100");
        assert_eq!(d26_16(123_456.789), "    1.2345678900000000D+05");
        assert_eq!(int(101), "         101");
    }
}
