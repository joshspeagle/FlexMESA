// SPDX-License-Identifier: GPL-3.0-or-later
//! Path normalization and environment/data-directory resolution for `colors`.

use std::path::{Path, PathBuf};

use crate::types::ColorsError;

pub(super) const CANON_KURUCZ_ATM: &str =
    "data/colors_data/stellar_models/kurucz2003all";
pub(super) const CANON_JOHNSON_INST: &str =
    "data/colors_data/filters/generic/johnson";
pub(super) const CANON_GAIA_INST: &str = "data/colors_data/filters/gaia/gaia";
pub(super) const CANON_VEGA_SED: &str =
    "data/colors_data/stellar_models/vega_flam.csv";

pub(super) fn normalize_rel_key(raw: &str) -> String {
    raw.trim().trim_end_matches('/').to_ascii_lowercase()
}

pub(super) fn is_canon_builtin_key(raw: &str, canon: &str) -> bool {
    !is_explicit_relative(raw)
        && raw
            .trim()
            .trim_start_matches('/')
            .trim_end_matches('/')
            .to_ascii_lowercase()
            == canon
}

fn is_explicit_relative(raw: &str) -> bool {
    let t = raw.trim();
    t.starts_with("./") || t.starts_with("../")
}

fn candidate_roots() -> Vec<(PathBuf, bool)> {
    let mut roots = Vec::new();
    for var in ["MESA_DIR", "SPYRES_DATA_DIR"] {
        if let Some(val) = std::env::var_os(var) {
            if !val.is_empty() {
                roots.push((PathBuf::from(val), var == "MESA_DIR"));
            }
        }
    }
    roots
}

pub(super) fn resolve_colors_path(
    raw: &str,
    case_dir: Option<&Path>,
    expect_dir: bool,
) -> Result<PathBuf, ColorsError> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(ColorsError::InvalidControl {
            name: if expect_dir {
                "instrument_or_stellar_atm"
            } else {
                "vega_sed"
            },
            detail: String::from(
                "path must be non-empty when use_colors = true",
            ),
        });
    }
    let matches_kind = |p: &Path| {
        if expect_dir {
            p.is_dir()
        } else {
            p.is_file()
        }
    };

    if is_explicit_relative(trimmed) {
        let p = match case_dir {
            Some(base) => base.join(trimmed),
            None => PathBuf::from(trimmed),
        };
        if matches_kind(&p) {
            return Ok(p);
        }
        return Err(ColorsError::IoError {
            path: p.display().to_string(),
            detail: String::from("not found"),
        });
    }

    let as_path = Path::new(trimmed);
    if as_path.is_absolute() {
        if matches_kind(as_path) {
            return Ok(as_path.to_path_buf());
        }
        let stripped = trimmed.trim_start_matches('/');
        for (root, is_mesa) in candidate_roots() {
            let cand = root.join(stripped);
            if matches_kind(&cand) {
                return Ok(cand);
            }
            if !is_mesa {
                if let Some(without_data) = stripped.strip_prefix("data/") {
                    let cand2 = root.join(without_data);
                    if matches_kind(&cand2) {
                        return Ok(cand2);
                    }
                }
            }
        }
        return Err(ColorsError::IoError {
            path: trimmed.to_string(),
            detail: String::from("absolute colors path not found"),
        });
    }

    let mut tried = Vec::new();
    if let Some(base) = case_dir {
        let cand = base.join(trimmed);
        if matches_kind(&cand) {
            return Ok(cand);
        }
        tried.push(cand.display().to_string());
    }
    for (root, is_mesa) in candidate_roots() {
        let cand = root.join(trimmed);
        if matches_kind(&cand) {
            return Ok(cand);
        }
        tried.push(cand.display().to_string());
        if is_mesa && !trimmed.starts_with("data/") {
            let cand2 = root.join("data").join(trimmed);
            if matches_kind(&cand2) {
                return Ok(cand2);
            }
            tried.push(cand2.display().to_string());
        } else if !is_mesa {
            if let Some(without_data) = trimmed.strip_prefix("data/") {
                let cand2 = root.join(without_data);
                if matches_kind(&cand2) {
                    return Ok(cand2);
                }
                tried.push(cand2.display().to_string());
            }
        }
    }

    Err(ColorsError::IoError {
        path: trimmed.to_string(),
        detail: format!("not found (searched: {})", tried.join(", ")),
    })
}
