// SPDX-License-Identifier: GPL-3.0-or-later
//! Built-in and disk resolution for ASCII 1D special nuclear reaction rate
//! tables (`rates/private/raw_rates.f90:948-960`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use spyres_utils::{resolve_mesa_test_inputs_dir, resolve_spyres_data_dir};

const SPECIAL_RATE_BUNDLE_MAGIC: &[u8; 8] = b"FMRT0001";
const RAW_SPECIAL_RATE_BUNDLE: &[u8] =
    include_bytes!("../data/special_rate_tables.bin");

pub(crate) struct BuiltinSpecialRateIndex {
    pub(crate) entries: HashMap<&'static str, (usize, usize)>,
}

static BUILTIN_SPECIAL_RATES: OnceLock<BuiltinSpecialRateIndex> =
    OnceLock::new();

pub(crate) fn builtin_special_rate_index() -> &'static BuiltinSpecialRateIndex {
    BUILTIN_SPECIAL_RATES.get_or_init(|| {
        let mut entries = HashMap::new();
        let bytes = RAW_SPECIAL_RATE_BUNDLE;
        if bytes.len() < 12 || &bytes[0..8] != SPECIAL_RATE_BUNDLE_MAGIC {
            return BuiltinSpecialRateIndex { entries };
        }
        let count =
            u32::from_le_bytes(bytes[8..12].try_into().unwrap_or([0; 4]))
                as usize;
        let mut pos = 12_usize;
        for _ in 0..count {
            if pos + 8 > bytes.len() {
                break;
            }
            let nlen = u32::from_le_bytes(
                bytes[pos..pos + 4].try_into().unwrap_or([0; 4]),
            ) as usize;
            let nrows = u32::from_le_bytes(
                bytes[pos + 4..pos + 8].try_into().unwrap_or([0; 4]),
            ) as usize;
            pos += 8;
            let data_bytes = nrows.saturating_mul(16);
            if pos + nlen + data_bytes > bytes.len() {
                break;
            }
            if let Ok(name) = std::str::from_utf8(&bytes[pos..pos + nlen]) {
                entries.insert(name, (nrows, pos + nlen));
            }
            pos += nlen + data_bytes;
        }
        BuiltinSpecialRateIndex { entries }
    })
}

pub(crate) fn load_builtin_special_rate(
    name: &str,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let idx = builtin_special_rate_index();
    let &(nrows, offset) = idx.entries.get(name)?;
    let bytes = RAW_SPECIAL_RATE_BUNDLE;
    let t8_end = offset + nrows * 8;
    let rate_end = t8_end + nrows * 8;
    if rate_end > bytes.len() {
        return None;
    }
    let mut t8s = Vec::with_capacity(nrows);
    let mut rates = Vec::with_capacity(nrows);
    for i in 0..nrows {
        let p = offset + i * 8;
        t8s.push(f64::from_le_bytes(
            bytes[p..p + 8].try_into().unwrap_or([0; 8]),
        ));
    }
    for i in 0..nrows {
        let p = t8_end + i * 8;
        rates.push(f64::from_le_bytes(
            bytes[p..p + 8].try_into().unwrap_or([0; 8]),
        ));
    }
    Some((t8s, rates))
}

pub(crate) fn parse_fortran_f64(tok: &str) -> Option<f64> {
    if let Ok(v) = tok.parse::<f64>() {
        return Some(v);
    }
    if tok.contains(['D', 'd']) {
        let normalized = tok.replace(['D', 'd'], "E");
        return normalized.parse::<f64>().ok();
    }
    None
}

pub(crate) fn resolve_special_rate_disk_path(
    trimmed: &str,
    search_dir: Option<&Path>,
) -> Option<PathBuf> {
    let direct = Path::new(trimmed);
    if direct.is_absolute() {
        return direct.is_file().then(|| direct.to_path_buf());
    }
    if let Some(dir) = search_dir {
        let local = dir.join(trimmed);
        if local.is_file() {
            return Some(local);
        }
    }
    if direct.is_file() {
        return Some(direct.to_path_buf());
    }
    let mesa_cand = resolve_mesa_test_inputs_dir()
        .join("data")
        .join("rates_data")
        .join("rate_tables")
        .join(trimmed);
    if mesa_cand.is_file() {
        return Some(mesa_cand);
    }
    let data_cand = resolve_spyres_data_dir()
        .join("rates_data")
        .join("rate_tables")
        .join(trimmed);
    if data_cand.is_file() {
        return Some(data_cand);
    }
    None
}
