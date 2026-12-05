// SPDX-License-Identifier: GPL-3.0-or-later
//! Formatted input as gfortran performs it: single fields of the edit
//! descriptors the OP mono master grid uses (`Iw`, `Fw.d`, `Ew.dEe`), and the
//! list-directed `READ(u,*)` of the OP4STARS `.index` files ([`ListDirected`]).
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
    canonical_real(field, d)?
        .parse::<f64>()
        .map_err(|_| "unconvertible text in a real field")
}

/// [`read_real`] for a default-kind (`REAL(4)`) item: the canonical decimal is
/// converted once, correctly rounded to `f32`, as libgfortran's
/// `convert_real` does with `strtof` for kind 4 (never through `f64`, which
/// could round twice).
pub(crate) fn read_real_f32(field: &[u8], d: i64) -> Result<f32, &'static str> {
    canonical_real(field, d)?
        .parse::<f32>()
        .map_err(|_| "unconvertible text in a real field")
}

/// The field rewritten as a canonical decimal string (sign, digits, one
/// decimal point, exponent); `"0"` for the forms `read_f` reads as zero.
fn canonical_real(field: &[u8], d: i64) -> Result<String, &'static str> {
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
        return Ok(String::from("0"));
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
        return Ok(String::from("0"));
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
    std::str::from_utf8(&buf[..len])
        .map(str::to_string)
        .map_err(|_| "non-ASCII text in a real field")
}

/// List-directed input (`READ(u,*) v1, v2, ...`) of a formatted sequential
/// file, for integer and real items, as libgfortran's `list_read.c` performs
/// it on the OP4STARS `.index` files (`kap/private/op_load.f:142-146`).
///
/// Each [`ListDirected::read_items`] call is one READ statement. It starts at
/// the next record, takes values separated by blanks, tabs or a comma (the end
/// of a record counts as a blank), goes on into later records while values are
/// still owed, and on completion skips the rest of the record holding the last
/// value, so trailing text such as `: IZ, AMAMU` is never examined.
///
/// The forms gfortran accepts that this reader rejects with an error, because
/// no input of the port holds them (`#147`): null values (two separators
/// with nothing between, or a leading comma), repeat counts (`r*c`), a slash
/// ending the statement early, and character constants. A statement that
/// runs past the last record is an error, as gfortran's end-of-file
/// condition is.
pub(crate) struct ListDirected<'a> {
    records: Vec<&'a [u8]>,
    next: usize,
}

impl<'a> ListDirected<'a> {
    /// Split `text` into records at line feeds; a final line feed ends the last
    /// record rather than starting an empty one.
    pub(crate) fn new(text: &'a [u8]) -> Self {
        let mut records: Vec<&[u8]> = text.split(|&b| b == b'\n').collect();
        if text.last() == Some(&b'\n') {
            records.pop();
        }
        Self { records, next: 0 }
    }

    /// One READ statement of `n` items: the `n` value tokens, in order.
    pub(crate) fn read_items(
        &mut self,
        n: usize,
    ) -> Result<Vec<&'a [u8]>, &'static str> {
        let mut out: Vec<&'a [u8]> = Vec::with_capacity(n);
        // A comma right after a value (or after the blanks that follow it)
        // is that value's separator; any other comma is a null value.
        let mut comma_allowed = false;
        while out.len() < n {
            let Some(&rec) = self.records.get(self.next) else {
                return Err("end of file inside a list-directed read");
            };
            self.next += 1;
            let mut i = 0;
            while i < rec.len() && out.len() < n {
                match rec[i] {
                    b' ' | b'\t' | b'\r' => i += 1,
                    b',' => {
                        if !comma_allowed {
                            return Err("null value in a list-directed read");
                        }
                        comma_allowed = false;
                        i += 1;
                    }
                    b'/' => {
                        return Err("slash in a list-directed read");
                    }
                    _ => {
                        let start = i;
                        while i < rec.len()
                            && !matches!(
                                rec[i],
                                b' ' | b'\t' | b'\r' | b',' | b'/'
                            )
                        {
                            i += 1;
                        }
                        let token = &rec[start..i];
                        if token.contains(&b'*') {
                            return Err("repeat count in a list-directed read");
                        }
                        out.push(token);
                        comma_allowed = true;
                    }
                }
            }
            // End of record: a blank separator. A comma may still follow on
            // the next record as this value's separator.
        }
        Ok(out)
    }
}

/// A list-directed integer value (`read_integer`): an optional sign and
/// decimal digits, in the default (32-bit) kind.
pub(crate) fn list_int(token: &[u8]) -> Result<i32, &'static str> {
    if !token.iter().any(u8::is_ascii_digit) {
        return Err("bad integer in a list-directed read");
    }
    read_int(token)
}

/// A list-directed default-kind real value (`read_real` then
/// `convert_real`/`strtof`): the same number syntax as an `F` field without a
/// scale, converted once to the correctly rounded `f32`.
pub(crate) fn list_real_f32(token: &[u8]) -> Result<f32, &'static str> {
    if !token.iter().any(u8::is_ascii_digit) {
        return Err("bad real in a list-directed read");
    }
    read_real_f32(token, 0)
}

#[cfg(test)]
#[path = "../unit_tests/inline/op_mono_fortran_read.rs"]
mod tests;
