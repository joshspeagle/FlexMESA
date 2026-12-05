// SPDX-License-Identifier: GPL-3.0-or-later
//! Fortran floating-point token and MESA `test_output` golden file parser.

use std::borrow::Cow;
use std::fs;
use std::path::Path;

use crate::types::{GoldenError, GoldenRecord};

/// Return whether `token` is an integer token (`^[+-]?\d+$`).
#[must_use]
pub fn is_integer_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let start = usize::from(bytes[0] == b'+' || bytes[0] == b'-');
    start < bytes.len() && bytes[start..].iter().all(u8::is_ascii_digit)
}

/// Return whether `token` is a Fortran floating-point literal (not an integer).
///
/// # Examples
/// ```
/// use spyres_testing::is_fortran_float_token;
///
/// assert!(is_fortran_float_token("8.2630874248383526D-04"));
/// assert!(is_fortran_float_token("-1.5000000000000000-100"));
/// assert!(!is_fortran_float_token("42"));
/// ```
#[must_use]
pub fn is_fortran_float_token(token: &str) -> bool {
    matches!(classify_float_token(token), Some(Ok(_)))
}

/// Normalize Fortran `d`/`D` or bare 2- to 3-digit exponents into IEEE syntax.
fn normalize_fortran_token(trimmed: &str) -> Cow<'_, str> {
    let base: Cow<'_, str> = if trimmed.contains(['d', 'D']) {
        Cow::Owned(trimmed.replace(['d', 'D'], "e"))
    } else {
        Cow::Borrowed(trimmed)
    };

    if !base.contains(['e', 'E']) && base.contains('.') {
        if let Some(idx) = base.rfind(['+', '-']).filter(|&i| i > 0) {
            let exp = &base.as_bytes()[idx + 1..];
            if (2..=3).contains(&exp.len())
                && exp.iter().all(u8::is_ascii_digit)
            {
                return Cow::Owned(format!(
                    "{}e{}",
                    &base[..idx],
                    &base[idx..]
                ));
            }
        }
    }
    base
}

/// Return whether `trimmed` is a case-insensitive `NaN`, `Inf`, or `Infinity`.
fn is_nonfinite_literal(trimmed: &str) -> bool {
    let core = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
    core.eq_ignore_ascii_case("nan")
        || core.eq_ignore_ascii_case("inf")
        || core.eq_ignore_ascii_case("infinity")
}

/// Classify `token` as non-float (`None`), valid `f64`, or non-finite error.
fn classify_float_token(token: &str) -> Option<Result<f64, GoldenError>> {
    let trimmed = token.trim();
    if is_nonfinite_literal(trimmed) {
        return Some(Err(GoldenError::InvalidFloatToken {
            token: token.to_owned(),
        }));
    }
    let normalized = normalize_fortran_token(trimmed);
    if !normalized.contains(['.', 'e', 'E']) {
        return None;
    }
    let val = normalized.parse::<f64>().ok()?;
    if !val.is_finite() {
        return Some(Err(GoldenError::InvalidFloatToken {
            token: token.to_owned(),
        }));
    }
    Some(Ok(val))
}

/// Parse a Fortran or IEEE-754 floating-point string into a finite `f64`.
///
/// Supports standard `e`/`E` scientific notation, Fortran `d`/`D` double
/// exponents, and bare 2- or 3-digit signed Fortran exponents.
///
/// # Errors
/// Returns [`GoldenError::InvalidFloatToken`] if `token` cannot be parsed as a
/// finite `f64`.
///
/// # Examples
/// ```
/// use spyres_testing::parse_fortran_float;
///
/// let val = parse_fortran_float("2.3025850929940455D+00").unwrap();
/// assert!((val - std::f64::consts::LN_10).abs() < 1e-15);
/// ```
pub fn parse_fortran_float(token: &str) -> Result<f64, GoldenError> {
    let normalized = normalize_fortran_token(token.trim());
    let value: f64 =
        normalized
            .parse()
            .map_err(|_| GoldenError::InvalidFloatToken {
                token: token.to_owned(),
            })?;
    if !value.is_finite() {
        return Err(GoldenError::InvalidFloatToken {
            token: token.to_owned(),
        });
    }
    Ok(value)
}

/// Return whether a trimmed line consists solely of separator characters.
fn is_separator_line(trimmed: &str) -> bool {
    !trimmed.is_empty()
        && trimmed
            .bytes()
            .all(|b| matches!(b, b' ' | b'\t' | b'-' | b'=' | b'#' | b'*'))
}

/// Parse the text of a MESA `<pkg>/test/test_output` file into records.
///
/// # Errors
/// Returns [`GoldenError`] if a floating-point token is non-finite.
///
/// # Examples
/// ```
/// use spyres_testing::parse_golden_text;
///
/// let sample = " test1 T\n  f(2, 1)  8.2630874248383526D-04\n";
/// let records = parse_golden_text(sample).unwrap();
/// assert_eq!(records.len(), 1);
/// assert_eq!(records[0].section, "test1 T");
/// assert_eq!(records[0].label, "f(2, 1)");
/// ```
pub fn parse_golden_text(text: &str) -> Result<Vec<GoldenRecord>, GoldenError> {
    let mut records = Vec::new();
    let mut current_section = String::new();

    for (idx, raw_line) in text.lines().enumerate() {
        let line_number = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || is_separator_line(trimmed) {
            continue;
        }

        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let mut float_values = Vec::new();
        let mut cursor = tokens.len();
        while cursor > 0 {
            let Some(res) = classify_float_token(tokens[cursor - 1]) else {
                break;
            };
            float_values.push(res?);
            cursor -= 1;
        }

        if float_values.is_empty() {
            trimmed.clone_into(&mut current_section);
            continue;
        }
        float_values.reverse();

        let mut int_indices = Vec::new();
        while cursor > 0 && is_integer_token(tokens[cursor - 1]) {
            if let Ok(parsed_int) = tokens[cursor - 1].parse::<i64>() {
                int_indices.push(parsed_int);
                cursor -= 1;
            } else {
                break;
            }
        }
        int_indices.reverse();

        records.push(GoldenRecord {
            line_number,
            section: current_section.clone(),
            label: tokens[..cursor].join(" "),
            indices: int_indices,
            values: float_values,
        });
    }

    Ok(records)
}

/// Read and parse a MESA `<pkg>/test/test_output` file from disk.
///
/// # Errors
/// Returns [`GoldenError::IoError`] if the file cannot be read, or
/// [`GoldenError::InvalidFloatToken`] on non-finite numeric tokens.
pub fn parse_golden_file(
    path: &Path,
) -> Result<Vec<GoldenRecord>, GoldenError> {
    let content =
        fs::read_to_string(path).map_err(|err| GoldenError::IoError {
            message: format!("{}: {err}", path.display()),
        })?;
    parse_golden_text(&content)
}

/// Stack uniform-width [`GoldenRecord`] rows into a `Vec<Vec<f64>>`.
///
/// # Errors
/// Returns [`GoldenError::ParityMismatch`] if `records` is empty or records
/// have differing column counts.
pub fn extract_golden_table(
    records: &[GoldenRecord],
) -> Result<Vec<Vec<f64>>, GoldenError> {
    let Some(first) = records.first() else {
        return Err(GoldenError::ParityMismatch {
            message: "cannot stack an empty GoldenRecord slice".to_owned(),
        });
    };
    let n_cols = first.values.len();
    let mut table = Vec::with_capacity(records.len());
    for rec in records {
        if rec.values.len() != n_cols {
            return Err(GoldenError::ParityMismatch {
                message: format!(
                    "inconsistent column count at line {}: \
                     expected {n_cols}, got {}",
                    rec.line_number,
                    rec.values.len()
                ),
            });
        }
        table.push(rec.values.clone());
    }
    Ok(table)
}
