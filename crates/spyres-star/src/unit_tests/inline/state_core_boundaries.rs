// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `state/core_boundaries.rs` (`#[cfg(test)] #[path]`).

use spyres_chem::{category_id, NUM_CATEGORIES};

use super::{compute_power_categories, set_power_info, CAT_PHOTO};
use crate::controls::{StarControls, StarError, StarJobControls};
use crate::state::model::StarModel;
use spyres_const::L_SUN;

fn full_power_test_model(nz: usize, op_split_burn: bool) -> StarModel {
    let ctrl = StarControls {
        op_split_burn,
        op_split_burn_min_t: 3.0e8,
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(nz, vec![2, 7], StarJobControls::default(), ctrl);
    model.dm = vec![0.5; nz];
    model.eps_nuc = vec![100.0 * L_SUN; nz];
    model.eps_nuc_neu_total = vec![4.0 * L_SUN; nz];
    model.non_nuc_neu = vec![1.5 * L_SUN; nz];
    model.aux.eps_nuc_categories = vec![[0.0; NUM_CATEGORIES]; nz];
    for row in &mut model.aux.eps_nuc_categories {
        row[0] = 15.0 * L_SUN; // pp
        row[1] = 25.0 * L_SUN; // cno
        row[2] = 35.0 * L_SUN; // tri_alpha
        row[20] = -5.0 * L_SUN; // photo
    }
    model
}

/// Verify `CAT_PHOTO` tracks `iphoto = 21` (0-based 20) from
/// `chem/public/chem_def.f90:437-439`, distinct from `ipnhe4 = 20` (0-based 19).
#[test]
fn test_compute_power_categories_reads_power_photo_from_iphoto_slot() {
    assert_eq!(CAT_PHOTO, 20);
    assert_eq!(CAT_PHOTO, category_id("photo") - 1);
    assert_eq!(category_id("pnhe4") - 1, 19);

    let mut model = StarModel::new(
        2,
        vec![2, 7],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.dm = vec![0.5, 0.5];
    model.aux.eps_nuc_categories = vec![[0.0; NUM_CATEGORIES]; 2];
    for k in 0..2 {
        model.aux.eps_nuc_categories[k][19] = 100.0 * L_SUN; // ipnhe4
        model.aux.eps_nuc_categories[k][20] = -25.0 * L_SUN; // iphoto
        model.eps_nuc[k] = 75.0 * L_SUN;
    }
    let powers =
        compute_power_categories(&model).expect("compute_power_categories");
    assert!((powers.power_photo - (-25.0)).abs() < 1.0e-12);
    assert!((powers.l_by_category_lsun[19] - 100.0).abs() < 1.0e-12);
    assert!((powers.l_by_category_lsun[20] - (-25.0)).abs() < 1.0e-12);
}

#[test]
fn test_compute_power_categories_zero_zones_and_non_op_split_ignore_start_arrays(
) {
    // `report.f90:62-112`: `nz == 0` performs zero zone iterations and returns zeroed powers.
    let mut empty = full_power_test_model(0, true);
    empty.dm.clear();
    empty.eps_nuc.clear();
    empty.aux.eps_nuc_categories.clear();
    empty.eps_nuc_neu_total.clear();
    empty.non_nuc_neu.clear();
    empty.ln_t_start.clear();
    empty.aux.burn_avg_epsnuc.clear();
    let p_empty = compute_power_categories(&empty).expect("nz == 0");
    assert_eq!(p_empty, super::PowerCategories::default());

    // With `op_split_burn = false`, `report.f90:90` short-circuits and never
    // reads `T_start`/`ln_t_start`/`burn_avg_epsnuc` (or `ln_t`).
    let mut non_split = full_power_test_model(2, false);
    non_split.ln_t_start.clear();
    non_split.ln_t.clear();
    non_split.aux.burn_avg_epsnuc.clear();
    let p = compute_power_categories(&non_split).expect("non-op_split");
    assert!((p.power_h_burn - 40.0).abs() < 1.0e-12);
    assert!((p.power_he_burn - 35.0).abs() < 1.0e-12);
    assert!((p.power_nuc_burn - 100.0).abs() < 1.0e-12);
    assert!((p.power_z_burn - 25.0).abs() < 1.0e-12);
    assert!((p.power_photo - (-5.0)).abs() < 1.0e-12);
    assert!((p.power_nuc_neutrinos - 4.0).abs() < 1.0e-12);
    assert!((p.power_non_nuc_neu - 1.5).abs() < 1.0e-12);
    assert!((p.power_neutrinos - 5.5).abs() < 1.0e-12);

    set_power_info(&mut non_split).expect("set_power_info");
    assert_eq!(non_split.aux.step_hist.power_nuc_burn, p.power_nuc_burn);
}

#[test]
fn test_compute_power_categories_op_split_and_short_array_errors() {
    type Mutator = fn(&mut StarModel);
    let required_cases: [(&str, bool, Mutator); 7] = [
        ("dm", false, |m| m.dm.truncate(1)),
        ("eps_nuc", false, |m| m.eps_nuc.truncate(1)),
        ("eps_nuc_categories", false, |m| {
            m.aux.eps_nuc_categories.truncate(1);
        }),
        ("eps_nuc_neu_total", false, |m| {
            m.eps_nuc_neu_total.truncate(1);
        }),
        ("non_nuc_neu", false, |m| m.non_nuc_neu.truncate(1)),
        ("lnT_start", true, |m| m.ln_t_start.truncate(1)),
        ("burn_avg_epsnuc", true, |m| {
            m.aux.burn_avg_epsnuc.truncate(1);
        }),
    ];
    for (name, op_split, mutate) in required_cases {
        let mut m = full_power_test_model(2, op_split);
        mutate(&mut m);
        let err = compute_power_categories(&m)
            .expect_err("short array must fail compute_power_categories");
        assert!(
            matches!(err, StarError::InvalidInput(ref msg) if msg.contains(name)),
            "{name}: expected InvalidInput mentioning {name}, got {err:?}"
        );
        let err_set = set_power_info(&mut m)
            .expect_err("short array must fail set_power_info");
        assert!(
            matches!(err_set, StarError::InvalidInput(ref msg) if msg.contains(name)),
            "{name}: expected set_power_info error mentioning {name}, got {err_set:?}"
        );
    }

    // `report.f90:90-94`: under `op_split_burn`, zones with
    // `T_start >= op_split_burn_min_T` read `burn_avg_epsnuc(k)`.
    let mut split = full_power_test_model(2, true);
    split.dm = vec![0.5, 0.5];
    split.eps_nuc = vec![10.0 * L_SUN, 10.0 * L_SUN];
    split.aux.burn_avg_epsnuc = vec![50.0 * L_SUN, 90.0 * L_SUN];
    split.ln_t_start = vec![spyres_math::log(1.0e8), spyres_math::log(5.0e8)];
    let p_split = compute_power_categories(&split).expect("op_split");
    assert!((p_split.power_nuc_burn - 50.0).abs() < 1.0e-12);

    // Freshly loaded ZAMS models succeed with both `op_split_burn` settings.
    for op_split in [false, true] {
        let mut zams = crate::load_zams_model(
            StarControls {
                zbase: 0.02,
                op_split_burn: op_split,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("load 1 Msun ZAMS");
        assert!(compute_power_categories(&zams).is_ok());
        assert!(set_power_info(&mut zams).is_ok());
    }
}
