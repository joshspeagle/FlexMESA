// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `crate::raw_rates` and `RateTable1D`.

use std::collections::HashMap;
use std::sync::Arc;

use crate::loader::RatesCatalog;
use crate::raw_rates::{
    eval_reaction_raw, eval_reaction_raw_with_overrides, RateTable1D,
};
use crate::tfactors::{eval_reaclib_inverse_ratio, TFactors};

#[test]
fn test_rate_table_1d_parses_comments_fortran_exponents_and_clamps() {
    let sample = "\
# synthetic rate table
! second comment

   4
  0.5D0   1.0D-10   999.0
  1.0d0   2.0d-10
  2.0E0   8.0E-10
  4.0e0   3.2e-9
";
    let tbl = RateTable1D::from_str_table(sample).expect("parse sample");
    assert_eq!(tbl.t8s, vec![0.5, 1.0, 2.0, 4.0]);
    assert!((tbl.eval(0.5e8).unwrap().0 - 1.0e-10).abs() <= 1.0e-24);
    assert!((tbl.eval(2.0e8).unwrap().0 - 8.0e-10).abs() <= 1.0e-24);
    // Endpoint clamping matches MESA `interp_values` (`interp_1d_misc.f90:144-149`)
    assert!((tbl.eval(0.1e8).unwrap().0 - 1.0e-10).abs() <= 1.0e-24);
    assert!((tbl.eval(10.0e8).unwrap().0 - 3.2e-9).abs() <= 1.0e-23);
    let (mid, slope) = tbl.eval(1.5e8).unwrap();
    assert!(mid > 2.0e-10 && mid < 8.0e-10);
    assert!(slope > 0.0);
}

#[test]
fn test_rate_table_1d_loads_bundled_deboer_c12ag_and_cf88_3a() {
    assert!(RateTable1D::exists(
        "c12ag_deboer_sigma_0p0_2000_Tgrid.dat",
        None
    ));
    assert!(RateTable1D::exists("r_he4_he4_he4_to_c12_cf88.txt", None));
    assert!(!RateTable1D::exists(
        "nonexistent_special_rate_xyz.dat",
        None
    ));
    assert!(RateTable1D::resolve_and_load(
        "nonexistent_special_rate_xyz.dat",
        None
    )
    .is_err());

    let c12ag = RateTable1D::resolve_and_load(
        "c12ag_deboer_sigma_0p0_2000_Tgrid.dat",
        None,
    )
    .expect("load deboer c12ag");
    assert_eq!(c12ag.t8s.len(), 2015);
    assert!((c12ag.t8s[0] - 0.01).abs() <= 1.0e-15);
    assert!((c12ag.t8s[2014] - 100.0).abs() <= 1.0e-12);

    let cf88_3a =
        RateTable1D::resolve_and_load("r_he4_he4_he4_to_c12_cf88.txt", None)
            .expect("load cf88 3a");
    assert_eq!(cf88_3a.t8s.len(), 10001);

    let cat = RatesCatalog::builtin();
    let temp = 1.5e8_f64;
    let tf = TFactors::from_temp(temp);
    let c12_id = cat.reaction_id_by_name("r_c12_ag_o16").unwrap();
    let jina_c12 =
        eval_reaction_raw(cat, cat.reaction_by_id(c12_id).unwrap(), temp, &tf)
            .unwrap();
    let deboer_c12 = c12ag.eval(temp).unwrap().0;
    assert!(deboer_c12 > 0.0 && jina_c12 > 0.0);
    // DeBoer (2017) differs measurably from JINA REACLIB at He-burning T=1.5e8 K
    assert!(
        ((deboer_c12 - jina_c12) / jina_c12).abs() > 1.0e-2,
        "deboer={deboer_c12:e} jina={jina_c12:e}"
    );
}

#[test]
fn test_eval_reaction_raw_with_overrides_forward_reverse_and_error() {
    let cat = RatesCatalog::builtin();
    let c12ag = Arc::new(
        RateTable1D::resolve_and_load(
            "c12ag_deboer_sigma_0p0_2000_Tgrid.dat",
            None,
        )
        .expect("c12ag"),
    );
    let cf88_3a = Arc::new(
        RateTable1D::resolve_and_load("r_he4_he4_he4_to_c12_cf88.txt", None)
            .expect("cf88_3a"),
    );
    let mut overrides = HashMap::new();
    overrides.insert(String::from("r_c12_ag_o16"), Arc::clone(&c12ag));
    overrides
        .insert(String::from("r_he4_he4_he4_to_c12"), Arc::clone(&cf88_3a));

    let temp = 3.0e8_f64;
    let tf = TFactors::from_temp(temp);

    // 1. Forward c12(a,g)o16 directly matches table
    let info_c12ag = cat
        .reaction_by_id(cat.reaction_id_by_name("r_c12_ag_o16").unwrap())
        .unwrap();
    let fwd_c12 = eval_reaction_raw_with_overrides(
        cat,
        info_c12ag,
        temp,
        &tf,
        &overrides,
        Some("r_o16_ga_c12"),
    )
    .unwrap();
    assert_eq!(fwd_c12.to_bits(), c12ag.eval(temp).unwrap().0.to_bits());

    // 2. Reverse o16(g,a)c12 uses detailed balance `inv_lambda * fr_table`
    let info_o16ga = cat
        .reaction_by_id(cat.reaction_id_by_name("r_o16_ga_c12").unwrap())
        .unwrap();
    let rev_o16 = eval_reaction_raw_with_overrides(
        cat,
        info_o16ga,
        temp,
        &tf,
        &overrides,
        Some("r_c12_ag_o16"),
    )
    .unwrap();
    let (_, c12_terms) = cat.reaclib_terms("r_c12_ag_o16").unwrap();
    let expected_rev_o16 =
        eval_reaclib_inverse_ratio(&c12_terms[0], tf.t9) * fwd_c12;
    assert_eq!(rev_o16.to_bits(), expected_rev_o16.to_bits());

    // 3. Reverse c12 -> 3 alpha uses detailed balance from cf88 table
    let info_c12_3a = cat
        .reaction_by_id(
            cat.reaction_id_by_name("r_c12_to_he4_he4_he4").unwrap(),
        )
        .unwrap();
    let rev_3a = eval_reaction_raw_with_overrides(
        cat,
        info_c12_3a,
        temp,
        &tf,
        &overrides,
        Some("r_he4_he4_he4_to_c12"),
    )
    .unwrap();
    let (_, t3a_terms) = cat.reaclib_terms("r_he4_he4_he4_to_c12").unwrap();
    let expected_rev_3a = eval_reaclib_inverse_ratio(&t3a_terms[0], tf.t9)
        * cf88_3a.eval(temp).unwrap().0;
    assert_eq!(rev_3a.to_bits(), expected_rev_3a.to_bits());

    // 4. Forward from reverse-only override must fail loudly (`raw_rates.f90:104-112`)
    let mut rev_only = HashMap::new();
    rev_only.insert(String::from("r_o16_ga_c12"), Arc::clone(&c12ag));
    let err = eval_reaction_raw_with_overrides(
        cat,
        info_c12ag,
        temp,
        &tf,
        &rev_only,
        Some("r_o16_ga_c12"),
    )
    .expect_err("forward from reverse-only table must fail");
    assert!(err.to_string().contains("detailed balance"));
}
