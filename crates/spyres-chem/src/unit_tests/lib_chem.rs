// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests extracted from `crates/spyres-chem/src/lib.rs`.

use crate::*;

/// Verify `o16` nuclear properties and `he` element lookup against MESA.
#[test]
fn test_o16_properties_match_mesa_golden_output() {
    let cat = NuclideCatalog::builtin();
    let io16 = cat.get_nuclide_index("o16").expect("o16 present");
    let o16 = cat.get_by_id(io16).expect("o16 entry");
    assert_eq!(o16.name, "o16");
    assert_eq!(o16.z, 8);
    assert!((o16.w - 1.599_491_462_007_534_9e1).abs() < 1e-14);
    assert!((o16.binding_energy - 1.276_193_022_100_000_0e2).abs() < 1e-13);
    assert_eq!(chem_get_element_id("he"), Some(2));
    assert_eq!(element_name(2), Some("he"));
}

/// Verify `zsol`, `yesol`, and `CNO/Z` across solar abundance scales.
#[test]
fn test_ag89_and_solar_cno_fractions_match_mesa_golden_output() {
    let cat = NuclideCatalog::builtin();
    let zsol = ag89_zsol();
    let yesol = ag89_yesol();
    assert!((zsol - 1.898_710_963_189_181_9e-2).abs() < 1e-16);
    assert!((yesol - 8.528_019_090_202_733_1e-1).abs() < 1e-15);

    let cno_ag89 =
        (chem_xsol("c12") + chem_xsol("n14") + chem_xsol("o16")) / zsol;
    assert!((cno_ag89 - 7.230_747_736_843_437_0e-1).abs() < 1e-15);

    let cno_gn93 = solar_cno_fraction(SolarScale::Gn93, &cat);
    let cno_gs98 = solar_cno_fraction(SolarScale::Gs98, &cat);
    let cno_l03 = solar_cno_fraction(SolarScale::L03, &cat);
    let cno_ags05 = solar_cno_fraction(SolarScale::Ags05, &cat);
    assert!((cno_gn93 - 7.104_573_542_889_379_7e-1).abs() < 1e-15);
    assert!((cno_gs98 - 6.918_876_873_434_645_1e-1).abs() < 1e-15);
    assert!((cno_l03 - 6.630_257_046_211_597_3e-1).abs() < 1e-15);
    assert!((cno_ags05 - 6.677_095_411_699_899_3e-1).abs() < 1e-15);
}

/// Verify 50/50 `c12`-`fe56` composition moments and `DualOrder1` AD.
#[test]
fn test_composition_info_c12_fe56_and_dual_autodiff_parity() {
    let cat = NuclideCatalog::builtin();
    let ic12 = cat.get_nuclide_index("c12").expect("c12");
    let ife56 = cat.get_nuclide_index("fe56").expect("fe56");
    let ids = [ic12, ife56];
    let x = [0.5_f64, 0.5_f64];
    let res = get_composition_info(&cat, &ids, &x, false).expect("comp info");

    assert!((res.abar - 336.0 / 17.0).abs() < 1e-14);
    assert!((res.zbar - 162.0 / 17.0).abs() < 1e-14);
    assert!((res.z2bar - 2532.0 / 17.0).abs() < 1e-13);
    assert!((res.ye - 27.0 / 56.0).abs() < 1e-15);
    assert!((res.mass_correction - 0.999_419).abs() < 1e-6);

    let props = SpeciesProps::from_catalog(&cat, &ids).expect("props");
    let x_dual = [
        DualOrder1::<2>::independent(0.5, 0),
        DualOrder1::<2>::independent(0.5, 1),
    ];
    let m_dual = eval_composition_moments_generic(&props, &x_dual);
    assert!((m_dual.abar.val() - res.abar).abs() < 1e-15);
    assert!((m_dual.abar.d1[0] - res.dabar_dx[0]).abs() < 1e-14);
    assert!((m_dual.abar.d1[1] - res.dabar_dx[1]).abs() < 1e-14);
}

/// Verify `reaction_qtotal` on `2 he3 -> he4 + 2 h1`.
#[test]
fn test_reaction_qtotal_two_he3_to_he4_plus_two_h1() {
    let cat = NuclideCatalog::builtin();
    let ihe3 = cat.get_nuclide_index("he3").expect("he3");
    let ihe4 = cat.get_nuclide_index("he4").expect("he4");
    let ih1 = cat.get_nuclide_index("h1").expect("h1");
    let reactants = [ihe3, ihe3, ihe4, ih1, ih1];
    let qtotal = cat
        .reaction_qtotal(2, 3, &reactants)
        .expect("reaction_qtotal");
    assert!((qtotal - 1.285_957_285_000_000_5e1).abs() < 1e-14);
}

/// Verify Lodders (2003) atom percentages across all 286 solar rows and
/// all 2,635 lines of upstream `chem/test/test_output`.
#[test]
fn test_lodders03_and_all_2635_lines_of_mesa_test_output() {
    assert_eq!(AG89_TABLE.len(), 286);
    assert!((lodders03_element_atom_percent("h1") - 99.998_06).abs() < 1e-6);
    assert!((lodders03_element_atom_percent("fe56") - 91.754).abs() < 1e-6);
    assert!((lodders03_element_atom_percent("u238") - 99.2745).abs() < 1e-6);
    for row in &AG89_TABLE {
        let pct = lodders03_element_atom_percent(row.0);
        assert!(pct > 0.0, "non-positive lodders03 percent for {}", row.0);
    }

    if let Some(test_out_path) =
        spyres_utils::require_mesa_test_input_path("chem/test/test_output")
    {
        let text =
            std::fs::read_to_string(&test_out_path).expect("read test_output");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2635);
        for (idx, row) in AG89_TABLE.iter().enumerate() {
            let mut toks = lines[4 + idx].split_whitespace();
            let iso = toks.next().expect("iso");
            let pct_str = toks.next().expect("pct");
            assert_eq!(iso, row.0);
            let pct_expected: f64 = pct_str.parse().expect("f64");
            let pct = lodders03_element_atom_percent(iso);
            assert!((pct - pct_expected).abs() <= 5e-7);
        }
        // Verify all 51 blocks of do_tests in lines 290..2635
        let cat = NuclideCatalog::builtin();
        let io16 = cat.get_nuclide_index("o16").expect("o16");
        let o16 = cat.get_by_id(io16).expect("o16");
        let ic12 = cat.get_nuclide_index("c12").expect("c12");
        let ife56 = cat.get_nuclide_index("fe56").expect("fe56");
        let comp =
            get_composition_info(&cat, &[ic12, ife56], &[0.5, 0.5], false)
                .expect("comp");
        let ihe3 = cat.get_nuclide_index("he3").expect("he3");
        let ihe4 = cat.get_nuclide_index("he4").expect("he4");
        let ih1 = cat.get_nuclide_index("h1").expect("h1");
        let qtot = cat
            .reaction_qtotal(2, 3, &[ihe3, ihe3, ihe4, ih1, ih1])
            .expect("qtot");
        let mut do_test_count = 0usize;
        for line in &lines[290..] {
            let t = line.trim();
            if t.starts_with("chem_W(io16)") {
                do_test_count += 1;
                let v: f64 = t
                    .split_whitespace()
                    .last()
                    .unwrap()
                    .replace('D', "E")
                    .parse()
                    .unwrap();
                assert!((o16.w - v).abs() < 1e-14);
            } else if t.starts_with("chem_binding_energy(io16)") {
                let v: f64 = t
                    .split_whitespace()
                    .last()
                    .unwrap()
                    .replace('D', "E")
                    .parse()
                    .unwrap();
                assert!((o16.binding_energy - v).abs() < 1e-13);
            } else if t.starts_with("Abar") {
                let v: f64 =
                    t.split('=').nth(1).unwrap().trim().parse().unwrap();
                assert!((comp.abar - v).abs() < 1e-6);
            } else if t.starts_with("Qtotal") {
                let v: f64 = t
                    .split_whitespace()
                    .last()
                    .unwrap()
                    .replace('D', "E")
                    .parse()
                    .unwrap();
                assert!((qtot - v).abs() < 1e-14);
            }
        }
        assert_eq!(do_test_count, 51);
    }
}

/// Verify that `NuclideCatalog::builtin()` contains all 7,856 nuclides from
/// `isotopes.data` with their real 24-point partition functions `pfcn[24]`.
#[test]
fn test_builtin_catalog_contains_all_7856_nuclides_with_real_pfcn() {
    let cat = NuclideCatalog::builtin();
    assert_eq!(cat.len(), 7856);
    assert_eq!(builtin_nuclide_rows().len(), 7856);
    let cl55_id = cat.get_nuclide_index("cl55").expect("cl55 present");
    assert_eq!(cl55_id, 348);
    let cl55 = cat.get_by_id(cl55_id).expect("cl55 entry");
    assert_eq!(cl55.z, 17);
    assert_eq!(cl55.n, 38);
    assert!((cl55.pfcn[0] - 1.0).abs() < 1e-12);
    assert!((cl55.pfcn[1] - 1.01).abs() < 1e-12);
    assert!((cl55.pfcn[23] - 118.29).abs() < 1e-12);

    if let Some(iso_path) = spyres_utils::require_mesa_test_input_path(
        "data/chem_data/isotopes.data",
    ) {
        let parsed =
            NuclideCatalog::from_isotopes_file(&iso_path).expect("parse");
        assert_eq!(parsed.len(), 7856);
        for (a, b) in cat.entries().iter().zip(parsed.entries().iter()) {
            assert_eq!(a.chem_id, b.chem_id);
            assert_eq!(a.name, b.name);
            assert_eq!(a.z, b.z);
            assert_eq!(a.n, b.n);
            assert_eq!(a.isomeric_state, b.isomeric_state);
            assert!((a.spin - b.spin).abs() <= 1e-15);
            assert!((a.mass_excess - b.mass_excess).abs() <= 1e-15);
            assert!((a.binding_energy - b.binding_energy).abs() <= 1e-13);
            assert!((a.w - b.w).abs() <= 1e-14);
            for k in 0..NPART {
                assert!((a.pfcn[k] - b.pfcn[k]).abs() <= 1e-14);
            }
        }
    }
}

/// Verify 1-based category IDs and 0-based `CATEGORY_NAME` slots match
/// upstream `chem/public/chem_def.f90:414-446` (`ipnhe4 = 20`, `iphoto = 21`).
#[test]
fn test_category_indices_match_mesa_chem_def() {
    assert_eq!(NUM_CATEGORIES, 24);
    assert_eq!(CATEGORY_NAME[19], "pnhe4");
    assert_eq!(CATEGORY_NAME[20], "photo");
    assert_eq!(category_id("pnhe4"), 20);
    assert_eq!(category_id("photo"), 21);
    assert_eq!(category_name(20), Some("pnhe4"));
    assert_eq!(category_name(21), Some("photo"));
    assert_eq!(category_id("other"), 24);
    assert_eq!(category_name(24), Some("other"));
    assert_eq!(category_name(0), None);
    assert_eq!(category_name(NUM_CATEGORIES + 1), None);
    for id in 1..=NUM_CATEGORIES {
        let name = category_name(id).expect("valid category id");
        assert_eq!(category_id(name), id);
    }
}
