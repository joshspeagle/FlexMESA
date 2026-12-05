// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary `FATM0001` atmosphere table unpacker (`atm_tables.bin`).

use crate::table::{AtmTableInfo, AtmTables};
use spyres_interp1d::interp_pm;
use spyres_interp2d::{interp_mkbicub_db, BicubicBc};
use std::sync::LazyLock;

const ATM_TABLES_BIN: &[u8] = include_bytes!("../data/atm_tables.bin");

static BUILTIN_ATM_TABLES: LazyLock<AtmTables> =
    LazyLock::new(|| parse_atm_tables(ATM_TABLES_BIN));

/// Returns the lazily unpacked built-in atmosphere tables.
pub(crate) fn builtin_atm_tables() -> &'static AtmTables {
    &BUILTIN_ATM_TABLES
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> usize {
    let v =
        u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    v
}

fn read_f64(bytes: &[u8], pos: &mut usize) -> f64 {
    let v = f64::from_le_bytes(bytes[*pos..*pos + 8].try_into().unwrap());
    *pos += 8;
    v
}

fn read_f64_vec(bytes: &[u8], pos: &mut usize, n: usize) -> Vec<f64> {
    (0..n).map(|_| read_f64(bytes, pos)).collect()
}

fn parse_atm_tables(bytes: &[u8]) -> AtmTables {
    assert_eq!(&bytes[..8], b"FATM0001", "invalid atm_tables.bin magic");
    let mut pos = 8;
    let n_e2 = read_u32(bytes, &mut pos);
    let mut e2_x = Vec::with_capacity(n_e2);
    let mut e2_y = Vec::with_capacity(n_e2);
    for _ in 0..n_e2 {
        e2_x.push(read_f64(bytes, &mut pos));
        e2_y.push(read_f64(bytes, &mut pos));
    }
    let e2_f = interp_pm(&e2_x, &e2_y).expect("failed to fit E2 interp_pm");

    let n_sets = read_u32(bytes, &mut pos);
    let mut sets = Vec::with_capacity(n_sets);
    for _ in 0..n_sets {
        let id = read_u32(bytes, &mut pos) as i32;
        let nz = read_u32(bytes, &mut pos);
        let nt = read_u32(bytes, &mut pos);
        let ng = read_u32(bytes, &mut pos);
        let has_temp = bytes[pos] != 0;
        pos += 1;

        let log_z = read_f64_vec(bytes, &mut pos, nz);
        let alpha_fe = read_f64_vec(bytes, &mut pos, nz);
        let teff_array = read_f64_vec(bytes, &mut pos, nt);
        let logg_array = read_f64_vec(bytes, &mut pos, ng);
        let teff_bound = read_f64_vec(bytes, &mut pos, ng);

        let mut pgas_splines = Vec::with_capacity(nz);
        let mut iling = false;
        let mut ilint = false;

        for _ in 0..nz {
            let mut z_grid = vec![0.0_f64; ng * nt];
            for it in 0..nt {
                for ig in 0..ng {
                    z_grid[ig * nt + it] = read_f64(bytes, &mut pos);
                }
            }
            let (coeffs, ig_lin, it_lin) = interp_mkbicub_db(
                &logg_array,
                &teff_array,
                &z_grid,
                BicubicBc::NotAKnot,
                &[],
                BicubicBc::NotAKnot,
                &[],
                BicubicBc::NotAKnot,
                &[],
                BicubicBc::NotAKnot,
                &[],
            )
            .expect("failed to fit Pgas bicubic spline");
            iling = ig_lin;
            ilint = it_lin;
            pgas_splines.push(coeffs);
        }

        let mut temp_splines = Vec::new();
        if has_temp {
            temp_splines.reserve(nz);
            for _ in 0..nz {
                let mut z_grid = vec![0.0_f64; ng * nt];
                for it in 0..nt {
                    for ig in 0..ng {
                        z_grid[ig * nt + it] = read_f64(bytes, &mut pos);
                    }
                }
                let (coeffs, _, _) = interp_mkbicub_db(
                    &logg_array,
                    &teff_array,
                    &z_grid,
                    BicubicBc::NotAKnot,
                    &[],
                    BicubicBc::NotAKnot,
                    &[],
                    BicubicBc::NotAKnot,
                    &[],
                    BicubicBc::NotAKnot,
                    &[],
                )
                .expect("failed to fit T bicubic spline");
                temp_splines.push(coeffs);
            }
        }

        sets.push(AtmTableInfo {
            id,
            nz,
            nt,
            ng,
            has_temp,
            iling,
            ilint,
            log_z,
            alpha_fe,
            teff_array,
            logg_array,
            teff_bound,
            pgas_splines,
            temp_splines,
        });
    }

    AtmTables { e2_x, e2_f, sets }
}
