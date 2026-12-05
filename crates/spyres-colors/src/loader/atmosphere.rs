// SPDX-License-Identifier: GPL-3.0-or-later
//! Stellar atmosphere SED cube and Vega reference spectrum loaders
//! (`colors_utils.f90`, `synthetic.f90`).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use crate::sed_cube::{builtin_sed_cube_arc, SedCube};
use crate::types::ColorsError;
use crate::utils::interpolate_array;

use super::paths::{
    is_canon_builtin_key, resolve_colors_path, CANON_KURUCZ_ATM, CANON_VEGA_SED,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CubeCacheKey {
    path: PathBuf,
    byte_len: u64,
}

static FLUX_CUBE_CACHE: OnceLock<Mutex<HashMap<CubeCacheKey, Arc<SedCube>>>> =
    OnceLock::new();

pub(super) struct LoadedAtmosphere {
    pub(super) cube: Arc<SedCube>,
    pub(super) lu_teff: Vec<f64>,
    pub(super) lu_logg: Vec<f64>,
    pub(super) lu_meta: Vec<f64>,
    pub(super) lu_meta_min: f64,
    pub(super) lu_meta_max: f64,
}

fn populated_lookup_points(cube: &SedCube) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut lu_t = Vec::new();
    let mut lu_g = Vec::new();
    let mut lu_m = Vec::new();
    for (it, &t) in cube.teff_grid.iter().enumerate() {
        for (ig, &g) in cube.logg_grid.iter().enumerate() {
            for (im, &m) in cube.meta_grid.iter().enumerate() {
                if cube.sed_at(it, ig, im).iter().any(|&f| f != 0.0) {
                    lu_t.push(t);
                    lu_g.push(g);
                    lu_m.push(m);
                }
            }
        }
    }
    if lu_t.is_empty() {
        for &t in &cube.teff_grid {
            for &g in &cube.logg_grid {
                for &m in &cube.meta_grid {
                    lu_t.push(t);
                    lu_g.push(g);
                    lu_m.push(m);
                }
            }
        }
    }
    (lu_t, lu_g, lu_m)
}

pub(super) fn load_stellar_atmosphere(
    stellar_atm: &str,
    case_dir: Option<&Path>,
) -> Result<LoadedAtmosphere, ColorsError> {
    match resolve_colors_path(stellar_atm, case_dir, true) {
        Ok(dir) => {
            let lookup_path = dir.join("lookup_table.csv");
            let entries = load_lookup_table_entries(&lookup_path)?;
            let lu_teff: Vec<f64> = entries.iter().map(|r| r.teff).collect();
            let lu_logg: Vec<f64> = entries.iter().map(|r| r.logg).collect();
            let lu_meta: Vec<f64> = entries.iter().map(|r| r.meta).collect();
            let (lu_meta_min, lu_meta_max) =
                iter_min_max(lu_meta.iter().copied());
            let cube_path = dir.join("flux_cube.bin");
            let cube = if cube_path.is_file() {
                load_or_cached_flux_cube(&cube_path)?
            } else {
                Arc::new(load_atmosphere_from_sed_files(&dir, &entries)?)
            };
            Ok(LoadedAtmosphere {
                cube,
                lu_teff,
                lu_logg,
                lu_meta,
                lu_meta_min,
                lu_meta_max,
            })
        }
        Err(err) => {
            if is_canon_builtin_key(stellar_atm, CANON_KURUCZ_ATM) {
                let cube = builtin_sed_cube_arc();
                let (lu_teff, lu_logg, lu_meta) =
                    populated_lookup_points(&cube);
                let (lu_meta_min, lu_meta_max) =
                    iter_min_max(lu_meta.iter().copied());
                Ok(LoadedAtmosphere {
                    cube,
                    lu_teff,
                    lu_logg,
                    lu_meta,
                    lu_meta_min,
                    lu_meta_max,
                })
            } else {
                Err(err)
            }
        }
    }
}

fn load_or_cached_flux_cube(path: &Path) -> Result<Arc<SedCube>, ColorsError> {
    let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let byte_len = fs::metadata(&canon)
        .map_err(|e| ColorsError::IoError {
            path: canon.display().to_string(),
            detail: e.to_string(),
        })?
        .len();
    let cache_key = CubeCacheKey {
        path: canon.clone(),
        byte_len,
    };
    let cache = FLUX_CUBE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(existing) = guard.get(&cache_key) {
            return Ok(Arc::clone(existing));
        }
    }
    let loaded = Arc::new(SedCube::from_mesa_flux_cube(&canon)?);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(cache_key, Arc::clone(&loaded));
    }
    Ok(loaded)
}

#[derive(Debug, Clone)]
pub(super) struct LookupRow {
    file_name: String,
    pub(super) teff: f64,
    pub(super) logg: f64,
    pub(super) meta: f64,
}

pub(super) fn load_lookup_table_entries(
    lookup_path: &Path,
) -> Result<Vec<LookupRow>, ColorsError> {
    let text =
        fs::read_to_string(lookup_path).map_err(|e| ColorsError::IoError {
            path: lookup_path.display().to_string(),
            detail: e.to_string(),
        })?;
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let Some(raw_header) = lines.next() else {
        return Err(ColorsError::InvalidData {
            context: "load_lookup_table_entries",
            detail: format!("empty lookup table '{}'", lookup_path.display()),
        });
    };
    let header_line = raw_header.trim_start_matches('#');
    let headers: Vec<String> = header_line
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();
    let find_col = |aliases: &[&str]| -> Option<usize> {
        aliases
            .iter()
            .find_map(|alias| headers.iter().position(|h| h == alias))
    };
    let logg_col = find_col(&["logg", "log_g", "log(g)", "log10g", "log10_g"]);
    let teff_col =
        find_col(&["teff", "t_eff", "t(eff)", "temperature", "temp"]);
    let meta_col = find_col(&[
        "meta",
        "feh",
        "fe_h",
        "[fe/h]",
        "mh",
        "[m/h]",
        "m_h",
        "z",
        "logz",
        "metallicity",
        "metals",
    ]);

    let mut rows = Vec::new();
    for (row_idx, line) in lines.enumerate() {
        if line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.is_empty() || cols[0].is_empty() {
            continue;
        }
        let parse_col = |col_opt: Option<usize>,
                         col_name: &str,
                         default: f64|
         -> Result<f64, ColorsError> {
            let Some(idx) = col_opt else {
                return Ok(default);
            };
            let raw =
                cols.get(idx).ok_or_else(|| ColorsError::InvalidData {
                    context: "load_lookup_table_entries",
                    detail: format!(
                        "missing '{col_name}' column (index {idx}) on row {} \
                     in '{}'",
                        row_idx + 1,
                        lookup_path.display()
                    ),
                })?;
            let tok = raw.trim_matches('"').trim();
            if tok.is_empty() {
                return Err(ColorsError::InvalidData {
                    context: "load_lookup_table_entries",
                    detail: format!(
                        "empty '{col_name}' value on row {} in '{}'",
                        row_idx + 1,
                        lookup_path.display()
                    ),
                });
            }
            let val =
                tok.parse::<f64>().map_err(|e| ColorsError::InvalidData {
                    context: "load_lookup_table_entries",
                    detail: format!(
                        "invalid '{col_name}' value '{tok}' on row {} in \
                         '{}': {e}",
                        row_idx + 1,
                        lookup_path.display()
                    ),
                })?;
            if !val.is_finite() {
                return Err(ColorsError::InvalidData {
                    context: "load_lookup_table_entries",
                    detail: format!(
                        "non-finite '{col_name}' value '{tok}' on row {} in \
                         '{}'",
                        row_idx + 1,
                        lookup_path.display()
                    ),
                });
            }
            Ok(val)
        };
        rows.push(LookupRow {
            file_name: cols[0].trim_matches('"').to_string(),
            teff: parse_col(teff_col, "teff", 0.0)?,
            logg: parse_col(logg_col, "logg", -999.0)?,
            meta: parse_col(meta_col, "meta", 0.0)?,
        });
    }
    if rows.is_empty() {
        return Err(ColorsError::InvalidData {
            context: "load_lookup_table_entries",
            detail: format!("no rows in '{}'", lookup_path.display()),
        });
    }
    Ok(rows)
}

fn iter_min_max(vals: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for v in vals {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    (min_v, max_v)
}

fn unique_sorted_axis(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut out: Vec<f64> = values.collect();
    out.sort_by(f64::total_cmp);
    // Match `colors/private/colors_utils.f90:714` (`1.0e-10_dp` uniqueness tol).
    out.dedup_by(|a, b| (*a - *b).abs() < 1.0e-10);
    out
}

fn load_sed_file(path: &Path) -> Result<(Vec<f64>, Vec<f64>), ColorsError> {
    let text = fs::read_to_string(path).map_err(|e| ColorsError::IoError {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    let mut waves = Vec::new();
    let mut fluxes = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut toks = line
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|t| !t.is_empty());
        let (Some(w_str), Some(f_str)) = (toks.next(), toks.next()) else {
            continue;
        };
        if let (Ok(w), Ok(fl)) = (w_str.parse::<f64>(), f_str.parse::<f64>()) {
            waves.push(w);
            fluxes.push(fl);
        }
    }
    if waves.len() < 2 {
        return Err(ColorsError::InvalidData {
            context: "load_sed_file",
            detail: format!(
                "SED '{}' has fewer than 2 data rows",
                path.display()
            ),
        });
    }
    Ok((waves, fluxes))
}

fn load_atmosphere_from_sed_files(
    dir: &Path,
    rows: &[LookupRow],
) -> Result<SedCube, ColorsError> {
    const MATCH_TOL: f64 = 1.0e-10;
    let teff_grid = unique_sorted_axis(rows.iter().map(|r| r.teff));
    let logg_grid = unique_sorted_axis(rows.iter().map(|r| r.logg));
    let meta_grid = unique_sorted_axis(rows.iter().map(|r| r.meta));
    let (nt, ng, nm) = (teff_grid.len(), logg_grid.len(), meta_grid.len());

    // Build `(it, ig, im) -> lu_idx` via L1 nearest-row lookup so incomplete
    // atmosphere grids match `colors/private/colors_utils.f90:748-791`.
    let mut grid_to_lu = Vec::with_capacity(nt * ng * nm);
    for &tv in &teff_grid {
        for &gv in &logg_grid {
            for &mv in &meta_grid {
                let mut best_idx = 0usize;
                let mut best_dist = f64::MAX;
                for (idx, row) in rows.iter().enumerate() {
                    let dist = (row.teff - tv).abs()
                        + (row.logg - gv).abs()
                        + (row.meta - mv).abs();
                    if dist < best_dist {
                        best_dist = dist;
                        best_idx = idx;
                    }
                    if best_dist < MATCH_TOL {
                        break;
                    }
                }
                grid_to_lu.push(best_idx);
            }
        }
    }

    // Load each referenced lookup row once, setting canonical wavelengths from
    // the first loaded SED (`colors/private/colors_utils.f90:999-1045`).
    let (first_wave, first_flux) =
        load_sed_file(&dir.join(&rows[grid_to_lu[0]].file_name))?;
    let mut sed_table = Vec::new();
    let mut row_to_slot: Vec<Option<usize>> = vec![None; rows.len()];
    let mut slot_map = Vec::with_capacity(grid_to_lu.len());

    sed_table.extend_from_slice(&first_flux);
    row_to_slot[grid_to_lu[0]] = Some(0);
    let mut next_slot = 1usize;

    for &lu_idx in &grid_to_lu {
        let slot = if let Some(existing) = row_to_slot[lu_idx] {
            existing
        } else {
            let (w_row, f_row) =
                load_sed_file(&dir.join(&rows[lu_idx].file_name))?;
            let resampled = if w_row == first_wave {
                f_row
            } else {
                interpolate_array(&w_row, &f_row, &first_wave)?
            };
            sed_table.extend_from_slice(&resampled);
            let assigned = next_slot;
            row_to_slot[lu_idx] = Some(assigned);
            next_slot += 1;
            assigned
        };
        slot_map.push(slot);
    }

    SedCube::from_indexed(
        teff_grid, logg_grid, meta_grid, first_wave, slot_map, sed_table,
    )
}

pub(super) struct VegaSpectrum {
    pub(super) wavelengths: Vec<f64>,
    pub(super) fluxes: Vec<f64>,
}

pub(super) fn load_optional_vega(
    vega_sed: &str,
    case_dir: Option<&Path>,
) -> Result<Option<VegaSpectrum>, ColorsError> {
    match resolve_colors_path(vega_sed, case_dir, false) {
        Ok(path) => Ok(Some(load_vega_file(&path)?)),
        Err(err) => {
            if is_canon_builtin_key(vega_sed, CANON_VEGA_SED) {
                Ok(None)
            } else {
                Err(err)
            }
        }
    }
}

pub(super) fn load_vega_file(path: &Path) -> Result<VegaSpectrum, ColorsError> {
    let text = fs::read_to_string(path).map_err(|e| ColorsError::IoError {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .peekable();
    let Some(&first) = lines.peek() else {
        return Err(ColorsError::InvalidData {
            context: "load_vega_file",
            detail: format!("empty Vega SED file '{}'", path.display()),
        });
    };
    let first_tok = first
        .split(|c: char| c == ',' || c.is_ascii_whitespace())
        .find(|t| !t.is_empty())
        .unwrap_or("");
    if first_tok.parse::<f64>().is_err() {
        lines.next();
    }
    let mut wavelengths = Vec::new();
    let mut fluxes = Vec::new();
    for line in lines {
        let mut toks = line
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|t| !t.is_empty());
        let (Some(w_s), Some(f_s)) = (toks.next(), toks.next()) else {
            continue;
        };
        let w = w_s.parse::<f64>().map_err(|e| ColorsError::InvalidData {
            context: "load_vega_file",
            detail: format!(
                "invalid wavelength '{w_s}' in '{}': {e}",
                path.display()
            ),
        })?;
        let fl = f_s.parse::<f64>().map_err(|e| ColorsError::InvalidData {
            context: "load_vega_file",
            detail: format!(
                "invalid flux '{f_s}' in '{}': {e}",
                path.display()
            ),
        })?;
        wavelengths.push(w);
        fluxes.push(fl);
    }
    if wavelengths.len() < 2 {
        return Err(ColorsError::InvalidData {
            context: "load_vega_file",
            detail: format!(
                "Vega SED '{}' contains fewer than 2 rows",
                path.display()
            ),
        });
    }
    Ok(VegaSpectrum {
        wavelengths,
        fluxes,
    })
}
