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

use flexmesa_utils::{Token, Tokenizer};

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
/// holds them as FlexMESA's row-major `(nt9, nlye)` layout.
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
/// (`load_weak.f90:531-551`), which FlexMESA does not support yet.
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
mod tests {
    use super::*;

    #[test]
    fn test_parse_weak_rate_name_accepts_wk_and_wk_minus_only() {
        assert_eq!(
            parse_weak_rate_name("r_n14_wk_c14"),
            Some((String::from("n14"), String::from("c14")))
        );
        assert_eq!(
            parse_weak_rate_name("r_c14_wk-minus_n14"),
            Some((String::from("c14"), String::from("n14")))
        );
        assert_eq!(parse_weak_rate_name("r_c14_ag_o18"), None);
        assert_eq!(parse_weak_rate_name("c14_wk_n14"), None);
    }

    /// `table` put back into the HDF5 stored orientation: each grid is the
    /// C-order `(num_lYeRho, num_T9)` dataset, element `iRho * num_T9 + iT`
    /// (the inverse of the transpose in [`read_user_weak_table`]).
    fn stored_datasets(table: &WeakTable) -> Vec<(&str, Vec<usize>, Vec<f64>)> {
        let (nt, nr) = (table.t9s.len(), table.lyerhos.len());
        let stored = |grid: &[f64]| {
            let mut out = vec![0.0_f64; nt * nr];
            for it in 0..nt {
                for ir in 0..nr {
                    out[ir * nt + it] = grid[it * nr + ir];
                }
            }
            out
        };
        vec![
            ("T9s", vec![nt], table.t9s.clone()),
            ("lYeRhos", vec![nr], table.lyerhos.clone()),
            ("lcapture", vec![nr, nt], stored(&table.lcapture)),
            ("ldecay", vec![nr, nt], stored(&table.ldecay)),
            ("lneutrino", vec![nr, nt], stored(&table.lneutrino)),
        ]
    }

    /// Asserts that `table`, in stored orientation, matches every dataset of
    /// the h5py digest `fixture` (shape, SHA-256 and spot values).
    fn assert_table_matches_digest(table: &WeakTable, fixture: &str) {
        use crate::hdf5_min::tests::{
            assert_matches_digest, read_digest_fixture,
        };
        let digests = read_digest_fixture(fixture);
        let ours = stored_datasets(table);
        assert_eq!(digests.len(), ours.len(), "{fixture}: dataset count");
        for d in &digests {
            let (_, dims, values) =
                ours.iter().find(|o| o.0 == d.name).expect(&d.name);
            assert_matches_digest(fixture, d, dims, values);
        }
    }

    /// The stored `(lYeRhos, T9s)` C-order datasets are read into the Fortran
    /// array `(num_T9, num_lYeRho)`, so table entry `(iT, iRho)` is stored
    /// element `iRho * num_T9 + iT`: transposed back, the loaded tables match
    /// the h5py digests of the case files bit for bit.
    #[test]
    fn test_user_weak_tables_transpose_stored_lyerho_major_data() {
        use crate::hdf5_min::tests::case_table_path;
        let Some(list) = case_table_path("weak_rate_list.txt") else {
            return;
        };
        let dir = list.parent().expect("dir").to_path_buf();
        let tables =
            load_user_weak_tables(&list, &dir).expect("load user weak tables");
        assert_eq!(tables.len(), 2);
        let cat = RatesCatalog::builtin();
        for (t, fixture, lhs, rhs) in [
            (&tables[0], "GMP_r_n14_wk_c14.digest.txt", "n14", "c14"),
            (
                &tables[1],
                "GMP_r_c14_wk-minus_n14.digest.txt",
                "c14",
                "n14",
            ),
        ] {
            assert_eq!((t.lhs_name.as_str(), t.rhs_name.as_str()), (lhs, rhs));
            assert_eq!(t.id, cat.weak_by_pair(lhs, rhs).expect("builtin").id);
            assert_table_matches_digest(t, fixture);
        }
    }

    /// The built-in `be7 -> li7` table (from `S13_r_be7_wk_li7.h5`, the one
    /// entry of the default `weak_rate_list.txt`), put into the file's stored
    /// orientation, matches the h5py digest of that file bit for bit. No
    /// FlexMESA data bundle ships `data/rates_data/rate_tables`, so the digest
    /// (with the upstream file's sha256) stands in for the file.
    #[test]
    fn test_builtin_be7_table_matches_s13_h5py_digest() {
        let cat = RatesCatalog::builtin();
        let base = cat.weak_by_pair("be7", "li7").expect("builtin be7");
        assert_table_matches_digest(base, "S13_r_be7_wk_li7.digest.txt");
    }

    /// `rate_list.txt` reads every pair in the token stream, while
    /// `weak_rate_list.txt` drops the rest of the record after each file name
    /// (`load_weak.f90:566-570`); a name and its file may sit on separate
    /// records in both.
    #[test]
    fn test_weak_list_drops_rest_of_record_after_each_pair() {
        let dir = std::env::temp_dir()
            .join(format!("flexmesa_rate_list_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let p = dir.join("list.txt");
        std::fs::write(&p, "! comment\nr_a 'a.h5' r_b 'b.h5'\nr_c\n  'c.h5'\n")
            .expect("write list");
        let names = |v: Vec<(String, String)>| {
            v.into_iter()
                .map(|(n, f)| format!("{n}:{f}"))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names(read_rate_list(&p).expect("raw list")),
            ["r_a:a.h5", "r_b:b.h5", "r_c:c.h5"]
        );
        assert_eq!(
            names(read_list_pairs(&p, true).expect("weak list")),
            ["r_a:a.h5", "r_c:c.h5"]
        );
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn test_read_rate_list_reads_custom_rates_pairs() {
        use crate::hdf5_min::tests::case_table_path;
        let Some(list) = case_table_path("rate_list.txt") else {
            return;
        };
        let pairs = read_rate_list(&list).expect("rate list");
        assert_eq!(
            pairs,
            vec![(
                String::from("r_c14_ag_o18"),
                String::from("c14rate_Hashimoto_reduced.txt")
            )]
        );
    }
}
