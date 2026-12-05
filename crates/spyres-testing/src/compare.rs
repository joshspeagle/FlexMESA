// SPDX-License-Identifier: GPL-3.0-or-later
//! Elementwise and record-sequence numerical parity assertion helpers.

use crate::types::{GoldenComparisonSummary, GoldenError, GoldenRecord};

/// Compare two `f64` slices for elementwise numerical parity.
///
/// # Errors
/// Returns [`GoldenError::ParityMismatch`] if lengths differ, tolerances or
/// elements are non-finite, or `|a - e| > atol + rtol * |e|`.
pub fn assert_values_match(
    actual: &[f64],
    expected: &[f64],
    rtol: f64,
    atol: f64,
    context: &str,
) -> Result<(f64, f64), GoldenError> {
    if !rtol.is_finite() || !atol.is_finite() || rtol < 0.0 || atol <= 0.0 {
        return Err(GoldenError::ParityMismatch {
            message: format!("invalid tolerances: rtol={rtol}, atol={atol}"),
        });
    }
    if actual.len() != expected.len() {
        return Err(GoldenError::ParityMismatch {
            message: format!(
                "[{context}] length mismatch: {} vs {}",
                actual.len(),
                expected.len()
            ),
        });
    }
    let (mut max_abs, mut max_rel) = (0.0_f64, 0.0_f64);
    for (idx, (&act, &exp)) in actual.iter().zip(expected.iter()).enumerate() {
        if !act.is_finite() || !exp.is_finite() {
            return Err(GoldenError::ParityMismatch {
                message: format!(
                    "[{context}] non-finite at index {idx}: \
                     actual={act}, expected={exp}"
                ),
            });
        }
        let abs_exp = exp.abs();
        let abs_err = (act - exp).abs();
        let rel_err = abs_err / abs_exp.max(atol);
        let allowed = atol + rtol * abs_exp;
        max_abs = max_abs.max(abs_err);
        max_rel = max_rel.max(rel_err);
        if abs_err > allowed {
            return Err(GoldenError::ParityMismatch {
                message: format!(
                    "[{context}] golden parity check failed at index {idx}: \
                     actual={act:.16e}, expected={exp:.16e}, \
                     abs_err={abs_err:.3e}, rel_err={rel_err:.3e} \
                     (rtol={rtol:.1e}, atol={atol:.1e})"
                ),
            });
        }
    }
    Ok((max_abs, max_rel))
}

/// Compare two slices of [`GoldenRecord`] entries for metadata and parity.
///
/// # Errors
/// Returns [`GoldenError::ParityMismatch`] if record counts, labels, indices,
/// or floating-point values diverge beyond `rtol` and `atol`.
pub fn assert_golden_records_match(
    actual: &[GoldenRecord],
    expected: &[GoldenRecord],
    rtol: f64,
    atol: f64,
) -> Result<GoldenComparisonSummary, GoldenError> {
    if actual.len() != expected.len() {
        return Err(GoldenError::ParityMismatch {
            message: format!(
                "record count mismatch: actual {} vs expected {}",
                actual.len(),
                expected.len()
            ),
        });
    }
    let (mut num_values, mut max_abs_error, mut max_rel_error) =
        (0_usize, 0.0_f64, 0.0_f64);
    for (idx, (act_rec, exp_rec)) in
        actual.iter().zip(expected.iter()).enumerate()
    {
        if act_rec.label != exp_rec.label || act_rec.indices != exp_rec.indices
        {
            return Err(GoldenError::ParityMismatch {
                message: format!(
                    "record {idx} metadata mismatch at line {}: \
                     actual=({:?}, {:?}) vs expected=({:?}, {:?})",
                    exp_rec.line_number,
                    act_rec.label,
                    act_rec.indices,
                    exp_rec.label,
                    exp_rec.indices
                ),
            });
        }
        let (rec_abs, rec_rel) = assert_values_match(
            &act_rec.values,
            &exp_rec.values,
            rtol,
            atol,
            "",
        )
        .map_err(|err| GoldenError::ParityMismatch {
            message: format!(
                "line {} ({}: {}): {err}",
                exp_rec.line_number, exp_rec.section, exp_rec.label
            ),
        })?;
        num_values += exp_rec.values.len();
        max_abs_error = max_abs_error.max(rec_abs);
        max_rel_error = max_rel_error.max(rec_rel);
    }
    Ok(GoldenComparisonSummary {
        num_records: expected.len(),
        num_values,
        max_abs_error,
        max_rel_error,
    })
}
