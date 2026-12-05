// SPDX-License-Identifier: GPL-3.0-or-later
//! User rate tables named by the `rate_tables_dir` lists: `rate_list.txt`
//! (`init_raw_rates_records`, `rates/private/rates_initialize.f90:519-630`)
//! and `weak_rate_list.txt` (`load_user_weak_tables`,
//! `rates/private/load_weak.f90:467-707`).
//!
//! Upstream looks for each list in `rates_table_dir` (the `&star_job` control
//! `rate_tables_dir`, a path relative to the run directory) and falls back to
//! `<rates_dir>/rate_tables` when the local list cannot be opened
//! (`rates_initialize.f90:536-549`, `load_weak.f90:491-503`). The functions
//! here read a local list; the fallback default lists are not read here.

use std::path::{Path, PathBuf};

use spyres_utils::{Token, Tokenizer};

use crate::hdf5_min::H5File;
use crate::loader::{RatesCatalog, WeakTable};
use crate::types::RatesError;

fn list_err(path: &Path, what: &str) -> RatesError {
    RatesError::InvalidTableData(format!(
        "rate list file '{}': {what}",
        path.display()
    ))
}

/// Reads `(rate name, file name)` pairs from a rate list file, tokenized as
/// upstream's `rate_loop` (`rates_initialize.f90:557-575`): a name token
/// followed by a quoted string token, repeated to end of file; any other
/// token sequence is an error.
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if the file cannot be read or a
/// pair is malformed.
pub fn read_rate_list(
    path: &Path,
) -> Result<Vec<(String, String)>, RatesError> {
    read_list_pairs(path, false)
}

/// Reads a rate list as [`read_rate_list`] does; with
/// `skip_rest_after_pair`, the rest of the record holding each file name is
/// discarded. `load_user_weak_tables` rebuilds its dictionary with
/// `do i = 1, num_weak_reactions` after each pair (`load_weak.f90:566-570`),
/// reusing `token`'s position argument `i`; it leaves the loop at
/// `num_weak_reactions + 1`, past any 256-character record, so the next
/// `token` call reads a new record (`utils/public/utils_lib.f90:581-590`).
fn read_list_pairs(
    path: &Path,
    skip_rest_after_pair: bool,
) -> Result<Vec<(String, String)>, RatesError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| list_err(path, &format!("cannot open: {e}")))?;
    let mut tok = Tokenizer::new(&text);
    let mut out = Vec::new();
    loop {
        let name = match tok.next_token() {
            Token::Eof => break,
            Token::Name(n) => n,
            other => {
                return Err(list_err(
                    path,
                    &format!("expected a rate name, found {other:?}"),
                ))
            }
        };
        let Token::String(fname) = tok.next_token() else {
            return Err(list_err(
                path,
                &format!("expected a quoted file name after '{name}'"),
            ));
        };
        out.push((name, fname));
        if skip_rest_after_pair {
            tok.skip_rest_of_record();
        }
    }
    Ok(out)
}

/// Resolves a raw rate table file as `get_interp_table` does
/// (`rates/private/raw_rates.f90:944-958`): `f_name` relative to the run
/// directory `run_dir` first, then `<rates_table_dir>/<f_name>`.
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if neither file exists (upstream
/// stops with `cannot open rate info file`).
pub fn resolve_rate_table_file(
    f_name: &str,
    run_dir: &Path,
    rates_table_dir: &Path,
) -> Result<PathBuf, RatesError> {
    let direct = run_dir.join(f_name);
    if direct.is_file() {
        return Ok(direct);
    }
    let in_dir = rates_table_dir.join(f_name);
    if in_dir.is_file() {
        return Ok(in_dir);
    }
    Err(RatesError::InvalidTableData(format!(
        "cannot open rate info file '{}'",
        in_dir.display()
    )))
}

/// Parses a weak rate name `r_<lhs>_wk_<rhs>` or `r_<lhs>_wk-minus_<rhs>`
/// (`parse_weak_rate_name`, `rates/private/weak_support.f90:26-82`).
fn parse_weak_rate_name(name: &str) -> Option<(String, String)> {
    let rest = name.strip_prefix("r_")?;
    let mut parts = rest.split('_');
    let lhs = parts.next()?;
    let mid = parts.next()?;
    let rhs = parts.next()?;
    if parts.next().is_some() || !(mid == "wk" || mid == "wk-minus") {
        return None;
    }
    Some((lhs.to_string(), rhs.to_string()))
}

/// Reads one user weak table as `read_hd5_file` does
/// (`rates/private/load_weak.f90:585-622`).
///
/// Upstream reads each `(N, M)` dataset into the Fortran array
/// `data(1, 1:num_T9, 1:num_lYeRho, :)`. The HDF5 Fortran interface reverses
/// the dimension order, so the file stores these datasets with C-order shape
/// `(num_lYeRho, num_T9)` (`lYeRho` slowest). The returned [`WeakTable`]
/// holds them as SPYRES's row-major `(nt9, nlye)` layout.
fn read_user_weak_table(
    path: &Path,
    base: &WeakTable,
) -> Result<WeakTable, RatesError> {
    let h5 = H5File::open(path)?;
    let axis = |name: &str| -> Result<Vec<f64>, RatesError> {
        let (dims, v) = h5.read_f64_dataset(name)?;
        if dims.len() != 1 {
            return Err(RatesError::InvalidTableData(format!(
                "'{}': dataset '{name}' must be one-dimensional, has shape {dims:?}",
                path.display()
            )));
        }
        Ok(v)
    };
    let t9s = axis("T9s")?;
    let lyerhos = axis("lYeRhos")?;
    let (nt, nr) = (t9s.len(), lyerhos.len());
    if nt < 2 || nr < 2 || t9s.windows(2).any(|w| w[1] <= w[0]) {
        // `t% setup` builds `interp_pm` splines in T9 (`weaklib_tables.f90:72-110`).
        return Err(RatesError::InvalidTableData(format!(
            "'{}': T9s must hold at least two strictly increasing values and lYeRhos at least two",
            path.display()
        )));
    }
    let grid = |name: &str| -> Result<Vec<f64>, RatesError> {
        let (dims, v) = h5.read_f64_dataset(name)?;
        if dims != [nr, nt] {
            return Err(RatesError::InvalidTableData(format!(
                "'{}': dataset '{name}' has stored shape {dims:?}, expected [{nr}, {nt}] (lYeRhos, T9s)",
                path.display()
            )));
        }
        let mut out = vec![0.0_f64; nt * nr];
        for ir in 0..nr {
            for it in 0..nt {
                out[it * nr + ir] = v[ir * nt + it];
            }
        }
        Ok(out)
    };
    // Read order of `load_weak.f90:612-614`.
    let ldecay = grid("ldecay")?;
    let lcapture = grid("lcapture")?;
    let lneutrino = grid("lneutrino")?;
    Ok(WeakTable {
        id: base.id,
        lhs_id: base.lhs_id,
        rhs_id: base.rhs_id,
        lhs_name: base.lhs_name.clone(),
        rhs_name: base.rhs_name.clone(),
        q_tot: base.q_tot,
        t9s,
        lyerhos,
        ldecay,
        lcapture,
        lneutrino,
    })
}

/// Loads the user weak tables named in the list file `list_path`, whose
/// table files live in `dir` (`load_user_weak_tables`,
/// `rates/private/load_weak.f90:505-575`).
///
/// A rate whose `(lhs, rhs)` pair already has a weak table replaces that
/// table in place, keeping its index (`load_weak.f90:526-529,618`).
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if the list or a table cannot be
/// read, a rate name cannot be parsed, or a rate names a pair that has no
/// existing weak table: upstream then appends a new weak reaction
/// (`load_weak.f90:531-551`), which SPYRES does not support yet.
pub fn load_user_weak_tables(
    list_path: &Path,
    dir: &Path,
) -> Result<Vec<WeakTable>, RatesError> {
    let cat = RatesCatalog::builtin();
    let mut out: Vec<WeakTable> = Vec::new();
    for (rate_name, fname) in read_list_pairs(list_path, true)? {
        let (lhs, rhs) = parse_weak_rate_name(&rate_name).ok_or_else(|| {
            list_err(
                list_path,
                &format!("cannot parse weak rate name '{rate_name}'"),
            )
        })?;
        // Upstream appends a new weak reaction here (load_weak.f90:526-551);
        // not ported, an explicit error (#895).
        let base = cat.weak_by_pair(&lhs, &rhs).map_err(|_| {
            list_err(
                list_path,
                &format!(
                    "'{rate_name}' adds a new weak reaction {lhs} -> {rhs}; only replacing an existing weak table is supported"
                ),
            )
        })?;
        let table = read_user_weak_table(&dir.join(&fname), base)?;
        if let Some(slot) = out.iter_mut().find(|t| {
            t.lhs_name == table.lhs_name && t.rhs_name == table.rhs_name
        }) {
            *slot = table;
        } else {
            out.push(table);
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "unit_tests/inline/user_tables.rs"]
mod tests;
