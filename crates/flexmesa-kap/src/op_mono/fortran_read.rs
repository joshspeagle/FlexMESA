// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-field formatted input as gfortran performs it, for the edit
//! descriptors the OP mono master grid uses (`Iw`, `Fw.d`, `Ew.dEe`).
//!
//! The rules follow libgfortran's `read_decimal` and `read_f` (`io/read.c`) for
//! a unit opened with the default specifiers, as
//! `kap/private/op_load_master.f90:57` opens the master grid:
//! `BLANK='NULL'` (blanks inside a field are ignored, an all-blank field reads
//! as zero), `DECIMAL='POINT'`, and scale factor 0.
//!
//! A real field is rewritten into a canonical decimal string (sign, digits,
//! decimal point, exponent) and converted with `str::parse::<f64>`, which is
//! correctly rounded (round to nearest, ties to even), as glibc `strtod`,
//! which libgfortran's `convert_real` calls, is in the default rounding mode.
//! When the field has no decimal point, the `d` of `Fw.d` or `Ew.d` lowers the
//! decimal exponent by `d` before conversion, exactly as `read_f` does, so the
//! value is still the correctly rounded value of the scaled decimal.
//!
//! The one form gfortran accepts that this reader rejects is `Inf`/`NaN`
//! text; the master grid holds none, and an explicit error is the
//! fail-loudly choice (`#147`) for a form no input of the port contains.

/// Largest decimal exponent magnitude carried into the conversion string.
///
/// Any field of at most 64 characters with an exponent beyond this bound
/// converts to zero or infinity either way, so clamping only keeps the
/// rewritten string short.
const MAX_EXPONENT: i64 = 100_000;

/// Read an integer field (`Iw`) as libgfortran `read_decimal` does.
///
/// Leading blanks are skipped; an all-blank field reads as 0; one sign may
/// lead; blanks after it are ignored (`BLANK='NULL'`); anything else must be
/// a decimal digit. A sign with nothing after it in the field is an error.
pub(crate) fn read_int(field: &[u8]) -> Result<i32, &'static str> {
    let mut i = 0;
    let w = field.len();
    while i < w && field[i] == b' ' {
        i += 1;
    }
    if i == w {
        return Ok(0);
    }
    let mut negative = false;
    if field[i] == b'-' || field[i] == b'+' {
        negative = field[i] == b'-';
        i += 1;
        if i == w {
            return Err("sign without digits in an integer field");
        }
    }
    // Upstream integers are default kind (32-bit); a negative value may reach
    // one past the positive maximum.
    let max_v: i64 = i64::from(i32::MAX) + i64::from(negative);
    let mut value: i64 = 0;
    for &c in &field[i..] {
        if c == b' ' {
            continue;
        }
        if !c.is_ascii_digit() {
            return Err("invalid character in an integer field");
        }
        value = 10 * value + i64::from(c - b'0');
        if value > max_v {
            return Err("integer overflow in an integer field");
        }
    }
    let signed = if negative { -value } else { value };
    i32::try_from(signed).map_err(|_| "integer overflow in an integer field")
}

/// Read a real field (`Fw.d` or `Ew.dEe`; on input they are the same) as
/// libgfortran `read_f` does, with `d` the digits-after-point count of the
/// descriptor.
pub(crate) fn read_real(field: &[u8], d: i64) -> Result<f64, &'static str> {
    // Canonical form: optional '-', mantissa digits with one '.', exponent.
    let mut buf = [0_u8; 160];
    let mut len = 0_usize;
    let mut push = |b: u8, len: &mut usize| -> Result<(), &'static str> {
        if *len >= buf.len() - 24 {
            return Err("real field too long");
        }
        buf[*len] = b;
        *len += 1;
        Ok(())
    };

    let w = field.len();
    let mut i = 0;
    while i < w && field[i] == b' ' {
        i += 1;
    }
    if i == w {
        // All blank: read_f's `zero` label.
        return Ok(0.0);
    }
    if field[i] == b'-' || field[i] == b'+' {
        if field[i] == b'-' {
            push(b'-', &mut len)?;
        }
        i += 1;
    }
    while i < w && field[i] == b' ' {
        i += 1;
    }
    if i == w {
        // A sign followed only by blanks: read_f's `zero` label as well.
        return Ok(0.0);
    }
    if matches!(field[i], b'i' | b'I' | b'n' | b'N') {
        return Err("Inf/NaN text in a real field is not supported");
    }

    let mut seen_dp = false;
    let mut seen_int_digit = false;
    let mut seen_dec_digit = false;
    let mut exponent: i64 = 0;
    let mut has_exponent = false;
    while i < w {
        match field[i] {
            b'.' => {
                if seen_dp {
                    return Err("second decimal point in a real field");
                }
                if !seen_int_digit {
                    push(b'0', &mut len)?;
                }
                push(b'.', &mut len)?;
                seen_dp = true;
            }
            b' ' => {}
            c @ b'0'..=b'9' => {
                push(c, &mut len)?;
                if seen_dp {
                    seen_dec_digit = true;
                } else {
                    seen_int_digit = true;
                }
            }
            b'-' | b'+' => {
                has_exponent = true;
                break;
            }
            b'e' | b'E' | b'd' | b'D' | b'q' | b'Q' => {
                i += 1;
                has_exponent = true;
                break;
            }
            _ => return Err("invalid character in a real field"),
        }
        i += 1;
    }

    if has_exponent {
        while i < w && field[i] == b' ' {
            i += 1;
        }
        let mut neg_expo = false;
        if i < w && (field[i] == b'-' || field[i] == b'+') {
            neg_expo = field[i] == b'-';
            i += 1;
        }
        if i == w {
            return Err("exponent without digits in a real field");
        }
        for &c in &field[i..] {
            if c == b' ' {
                continue;
            }
            if !c.is_ascii_digit() {
                return Err(
                    "invalid character in the exponent of a real field",
                );
            }
            exponent = (10 * exponent + i64::from(c - b'0')).min(MAX_EXPONENT);
        }
        if neg_expo {
            exponent = -exponent;
        }
        if !seen_int_digit && !seen_dec_digit {
            return Err("exponent without a significand in a real field");
        }
    }

    // read_f `done`: without a decimal point, d digits are fractional.
    if !seen_dp {
        exponent -= d;
    }
    // A '0' after a bare point ("5." -> "5.0"), or as the significand of
    // a field with no digits before its end ("+" -> "0").
    if !seen_dec_digit && (seen_dp || !seen_int_digit) {
        push(b'0', &mut len)?;
    }
    if exponent != 0 {
        let exp_text = format!("e{exponent}");
        for b in exp_text.bytes() {
            push(b, &mut len)?;
        }
    }
    let text = std::str::from_utf8(&buf[..len])
        .map_err(|_| "non-ASCII text in a real field")?;
    text.parse::<f64>()
        .map_err(|_| "unconvertible text in a real field")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(field: &str, d: i64) -> u64 {
        read_real(field.as_bytes(), d).unwrap().to_bits()
    }

    #[test]
    fn grid_forms_convert_to_the_correctly_rounded_double() {
        assert_eq!(bits("9.477800e-12", 6), 9.4778e-12_f64.to_bits());
        assert_eq!(bits("-1.000000e+99", 6), (-1.0e99_f64).to_bits());
        assert_eq!(bits("+1.000000e+99", 6), 1.0e99_f64.to_bits());
        assert_eq!(bits("001.0080000162", 10), 1.008_000_016_2_f64.to_bits());
    }

    #[test]
    fn minus_zero_keeps_its_sign_and_blank_fields_read_as_plus_zero() {
        assert_eq!(bits("-00.0000000000", 10), 0x8000_0000_0000_0000);
        assert_eq!(bits("            ", 6), 0);
        assert_eq!(bits("-           ", 6), 0);
    }

    #[test]
    fn missing_decimal_point_scales_by_ten_to_the_minus_d() {
        assert_eq!(bits("     1234567", 6), 1.234_567_f64.to_bits());
        assert_eq!(bits("1234567e-3  ", 6), 1.234_567e-3_f64.to_bits());
        assert_eq!(bits("  123456789012", 10), 12.345_678_901_2_f64.to_bits());
    }

    #[test]
    fn blanks_inside_a_field_are_ignored() {
        assert_eq!(bits("1 2 3.4e-1  ", 6), 12.34_f64.to_bits());
        assert_eq!(bits("  2.5e - 3  ", 6), 2.5e-3_f64.to_bits());
    }

    #[test]
    fn exponent_letters_and_sign_only_exponents_are_accepted() {
        assert_eq!(bits("1.000000-100", 6), 1.0e-100_f64.to_bits());
        assert_eq!(bits("1.0d+05     ", 6), 1.0e5_f64.to_bits());
        assert_eq!(bits("1.0q5       ", 6), 1.0e5_f64.to_bits());
    }

    #[test]
    fn malformed_real_fields_are_errors() {
        assert!(read_real(b"1.0.0       ", 6).is_err());
        assert!(read_real(b"1.0x5       ", 6).is_err());
        assert!(read_real(b"e+05        ", 6).is_err());
        assert!(read_real(b"1.0e        ", 6).is_err());
        assert!(read_real(b"NaN         ", 6).is_err());
    }

    /// Every field of `synthetic_fields.txt` converts exactly as MESA's
    /// gfortran read it (`gen_master_grid_oracle.f90`, `synth_*` rows of the
    /// committed reference). Needs no data bundle.
    #[test]
    fn synthetic_fields_match_the_gfortran_reference_bit_for_bit() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmarks/fortran_mesa/op_mono_master_grid");
        let fields =
            std::fs::read_to_string(dir.join("synthetic_fields.txt")).unwrap();
        let reference = std::fs::read_to_string(
            dir.join("mesa_26_4_1_master_grid_reference.tsv"),
        )
        .unwrap();
        let fields: Vec<&str> = fields.lines().collect();
        let mut checked = 0;
        for row in reference.lines().filter(|l| l.starts_with("synth_")) {
            let cols: Vec<&str> = row.split('\t').collect();
            let (kind, code, line) =
                (cols[0], cols[1], cols[2].parse::<usize>().unwrap());
            let rec = fields[line - 1];
            assert_eq!(&rec[..3], code, "line {line}");
            let (w, d) = match code {
                "E12" => (12, 6),
                "E13" => (13, 6),
                "F14" => (14, 10),
                "I02" => (2, 0),
                "I03" => (3, 0),
                other => panic!("unknown code {other}"),
            };
            // Pad as gfortran pads a short record (PAD='YES').
            let field = format!("{:<w$}", &rec[3..]);
            let field = &field.as_bytes()[..w];
            match kind {
                "synth_real" => {
                    let want = u64::from_str_radix(cols[4], 16).unwrap();
                    let got = read_real(field, d).unwrap().to_bits();
                    assert_eq!(
                        got, want,
                        "line {line} {rec:?}: {got:016X} != {want:016X}"
                    );
                }
                "synth_int" => {
                    assert_eq!(
                        read_int(field),
                        Ok(cols[4].parse::<i32>().unwrap()),
                        "line {line}"
                    );
                }
                "synth_err" => {
                    let failed = if code.starts_with('I') {
                        read_int(field).is_err()
                    } else {
                        read_real(field, d).is_err()
                    };
                    assert!(
                        failed,
                        "line {line} {rec:?}: gfortran rejected it"
                    );
                }
                other => panic!("unknown kind {other}"),
            }
            checked += 1;
        }
        assert_eq!(checked, fields.len());
    }

    #[test]
    fn integer_fields_follow_read_decimal() {
        assert_eq!(read_int(b"01"), Ok(1));
        assert_eq!(read_int(b" 7"), Ok(7));
        assert_eq!(read_int(b"-1"), Ok(-1));
        assert_eq!(read_int(b"  "), Ok(0));
        assert_eq!(read_int(b"1 2"), Ok(12));
        assert!(read_int(b" -").is_err());
        assert!(read_int(b"1x").is_err());
    }
}
