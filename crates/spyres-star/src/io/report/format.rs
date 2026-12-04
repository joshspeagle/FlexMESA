// SPDX-License-Identifier: GPL-3.0-or-later
//! Fixed-width MESA `26.4.1` ASCII log formatters and column-list include
//! parsing (`star/private/history.f90` and `star/defaults/controls.defaults`).

use std::fmt::Write as _;

/// Default column width for `star` `history.data` and `profileN.data`
/// (`(1pes40.16e3, 1x)`, `(i40, 1x)`, `(a40, 1x)` in `star/defaults/controls.defaults:275-295, 378-398`).
pub const STAR_LOG_COL_WIDTH: usize = 40;

/// Upstream MESA `26.4.1` version string written in `history.data`, `profileN.data`,
/// and `binary_history.data` headers (`data/version_number`).
pub const MESA_REF_VERSION_NUMBER: &str = "r26.4.1";

/// Appends an IEEE-754 `f64` formatted with Fortran `(1pes<width>.16e3, 1x)`
/// scientific notation (`controls.defaults:275, 378`; non-finite values map to
/// `-1e99` per `star/private/history.f90:1158` and
/// `binary/private/binary_history.f90:434`) directly into `out`.
pub fn write_mesa_dbl_width(out: &mut String, x: f64, width: usize) {
    let v = if !x.is_finite() {
        -1.0e99
    } else if x == 0.0 {
        0.0
    } else {
        x
    };
    let mut raw = String::with_capacity(28);
    let _ = write!(raw, "{v:.16E}");
    if let Some((mant, exp_s)) = raw.split_once('E') {
        let exp: i32 = exp_s.parse().unwrap_or(0);
        let sign = if exp < 0 { '-' } else { '+' };
        // `mant` + `E` + sign + 3-digit exponent => exact token length `mant.len() + 5`.
        let tok_len = mant.len() + 5;
        for _ in 0..width.saturating_sub(tok_len) {
            out.push(' ');
        }
        out.push_str(mant);
        out.push('E');
        out.push(sign);
        let _ = write!(out, "{:03} ", exp.unsigned_abs());
    } else {
        let _ = write!(out, "{raw:>width$} ");
    }
}

/// Formats an IEEE-754 `f64` using Fortran `(1pes<width>.16e3, 1x)` scientific
/// notation (`star/private/history.f90:1158` and `binary/private/binary_history.f90:434`).
#[must_use]
pub fn format_mesa_dbl_width(x: f64, width: usize) -> String {
    let mut out = String::with_capacity(width + 1);
    write_mesa_dbl_width(&mut out, x, width);
    out
}

/// Formats an `f64` in 40-character `star` log width (`STAR_LOG_COL_WIDTH`).
#[must_use]
#[inline]
pub fn format_mesa_dbl(x: f64) -> String {
    format_mesa_dbl_width(x, STAR_LOG_COL_WIDTH)
}

/// Appends a 64-bit integer using Fortran `(i<width>, 1x)` directly into `out`.
#[inline]
pub fn write_mesa_int_width(out: &mut String, v: i64, width: usize) {
    let _ = write!(out, "{v:>width$} ");
}

/// Formats a 64-bit integer using Fortran `(i<width>, 1x)`.
#[must_use]
#[inline]
pub fn format_mesa_int_width(v: i64, width: usize) -> String {
    format!("{v:>width$} ")
}

/// Formats a 64-bit integer in 40-character `star` log width (`STAR_LOG_COL_WIDTH`).
#[must_use]
#[inline]
pub fn format_mesa_int(v: i64) -> String {
    format_mesa_int_width(v, STAR_LOG_COL_WIDTH)
}

/// Appends an unquoted identifier/label using Fortran `(a<width>, 1x)` into `out`.
#[inline]
pub fn write_mesa_txt_width(out: &mut String, s: &str, width: usize) {
    let _ = write!(out, "{:>width$} ", s.trim());
}

/// Formats an unquoted identifier/label using Fortran `(a<width>, 1x)`.
#[must_use]
#[inline]
pub fn format_mesa_txt_width(s: &str, width: usize) -> String {
    format!("{:>width$} ", s.trim())
}

/// Formats an unquoted identifier/label in 40-character `star` log width.
#[must_use]
#[inline]
pub fn format_mesa_txt(s: &str) -> String {
    format_mesa_txt_width(s, STAR_LOG_COL_WIDTH)
}

/// Formats a double-quoted header string value using Fortran `(a<width>, 1x)`
/// (`write_string` in `star/private/history.f90:1189` and `binary_history.f90:492`).
#[must_use]
#[inline]
pub fn format_mesa_header_str_width(s: &str, width: usize) -> String {
    let quoted = format!("\"{}\"", s.trim());
    format!("{quoted:>width$} ")
}

/// Formats a double-quoted header string in 40-character `star` log width.
#[must_use]
#[inline]
pub fn format_mesa_header_str(s: &str) -> String {
    format_mesa_header_str_width(s, STAR_LOG_COL_WIDTH)
}

/// Emits the standard 6-line MESA ASCII header (`history.data`, `profileN.data`,
/// or `binary_history.data`) at column width `width`.
pub fn push_mesa_6line_header(
    out: &mut String,
    hdr_items: &[(&str, String)],
    col_names: &[&str],
    width: usize,
) {
    for idx in 1..=hdr_items.len() {
        write_mesa_int_width(out, idx as i64, width);
    }
    out.push('\n');
    for (name, _) in hdr_items {
        write_mesa_txt_width(out, name, width);
    }
    out.push('\n');
    for (_, formatted_val) in hdr_items {
        out.push_str(formatted_val);
    }
    out.push('\n');
    out.push('\n');
    for idx in 1..=col_names.len() {
        write_mesa_int_width(out, idx as i64, width);
    }
    out.push('\n');
    for name in col_names {
        write_mesa_txt_width(out, name, width);
    }
    out.push('\n');
}

/// Parses a single single- or double-quoted argument (e.g. after `include`),
/// returning `None` if quotes are missing or any non-whitespace trailing tokens
/// follow the closing quote.
#[must_use]
pub fn parse_quoted_include_arg(rest: &str) -> Option<&str> {
    let t = rest.trim();
    let bytes = t.as_bytes();
    if bytes.len() >= 2
        && bytes[0] == bytes[bytes.len() - 1]
        && (bytes[0] == b'\'' || bytes[0] == b'"')
    {
        let inner = &t[1..t.len() - 1];
        if !inner.bytes().any(|b| b == bytes[0]) {
            return Some(inner);
        }
    }
    None
}
