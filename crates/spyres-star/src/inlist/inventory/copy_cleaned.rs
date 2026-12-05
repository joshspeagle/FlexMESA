// SPDX-License-Identifier: GPL-3.0-or-later
//! Case staging helper copying MESA cases with unported control overrides stripped.

use std::path::Path;

use spyres_schema::{
    copy_cleaned_case_dir, is_include_key, upstream_section_keys,
};

use super::supported_star_control_inventory;
use crate::controls::StarError;

/// Copies a single-star case directory `src_case` to `dst_case` and strips
/// unsupported or unused namelist sections/keys so strict `#147` loading
/// passes cleanly without setting `allow_unsupported_controls = true`.
///
/// # Errors
/// Returns [`StarError::IoError`] if copying or rewriting files fails.
pub fn copy_cleaned_star_case(
    src_case: &Path,
    dst_case: &Path,
) -> Result<(), StarError> {
    let inv = supported_star_control_inventory();
    copy_cleaned_case_dir(
        src_case,
        dst_case,
        &|sec| {
            matches!(
                sec,
                "star_job" | "eos" | "kap" | "colors" | "controls" | "pgstar"
            )
        },
        &|sec, key| match sec {
            "star_job" => {
                is_include_key(sec, key)
                    || inv.star_job_supported.contains(key)
                    || inv.star_job_headless_gui_flags.contains(key)
                    || inv.star_job_terminal_output.contains(key)
            }
            "eos" => {
                is_include_key(sec, key)
                    || inv.eos_supported.contains(key)
                    || inv.eos_terminal_output.contains(key)
            }
            "kap" => {
                is_include_key(sec, key)
                    || inv.kap_supported.contains(key)
                    || inv.kap_terminal_output.contains(key)
            }
            "colors" => {
                is_include_key(sec, key)
                    || inv.colors_supported.contains(key)
                    || inv.colors_terminal_output.contains(key)
            }
            "controls" => {
                is_include_key(sec, key)
                    || inv.controls_supported.contains(key)
                    || inv.controls_terminal_output.contains(key)
            }
            "pgstar" => {
                is_include_key(sec, key)
                    || upstream_section_keys("pgstar")
                        .is_some_and(|set| set.contains(key))
            }
            _ => false,
        },
    )
    .map_err(|e| StarError::IoError(e.to_string()))
}
