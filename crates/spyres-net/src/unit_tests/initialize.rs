// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for network initialization, reverse pairing, and rate overrides.

use spyres_chem::{
    category_id, get_composition_info, NuclideCatalog, CATEGORY_NAME,
};
use spyres_math::exp10;
use spyres_rates::{RatesCatalog, ScreeningMode};

use crate::net_get;
use crate::reverse_pairs::{
    build_reverse_id_map, reactions_are_stoichiometric_reverses,
    HARDWIRED_REVERSE_PAIRS,
};
use crate::types::{NetGeneralInfo, ReaclibKind};

fn lookup_builtin_reaction<'a>(
    cat: &'a RatesCatalog,
    name: &str,
) -> &'a spyres_rates::ReactionInfo {
    let id = cat
        .reaction_id_by_name(name)
        .unwrap_or_else(|| panic!("missing built-in reaction {name}"));
    cat.reaction_by_id(id).unwrap_or_else(|_| {
        panic!("missing built-in reaction id {id} ({name})")
    })
}

#[test]
fn test_hardwired_reverse_pairs_exist_and_have_exact_reverse_stoichiometry() {
    let cat = RatesCatalog::builtin();
    assert_eq!(HARDWIRED_REVERSE_PAIRS.len(), 29);
    for &(fwd, rev) in HARDWIRED_REVERSE_PAIRS {
        let r_fwd = lookup_builtin_reaction(cat, fwd);
        let r_rev = lookup_builtin_reaction(cat, rev);
        assert!(
            reactions_are_stoichiometric_reverses(r_fwd, r_rev),
            "hardwired pair ({fwd}, {rev}) must be exact stoichiometric reverses"
        );
    }
}

#[test]
fn test_build_reverse_id_map_rejects_non_stoichiometric_extra_pair() {
    let cat = RatesCatalog::builtin();
    let rxns = vec![
        lookup_builtin_reaction(cat, "r_f17_ap_ne20").clone(),
        lookup_builtin_reaction(cat, "r_o16_pg_f17").clone(),
        lookup_builtin_reaction(cat, "r_f17_gp_o16").clone(),
        lookup_builtin_reaction(cat, "r_o14_ap_f17").clone(),
        lookup_builtin_reaction(cat, "r_c13_an_o16").clone(),
        lookup_builtin_reaction(cat, "r_n14_gp_c13").clone(),
    ];
    let bogus = vec![
        ("r_f17_ap_ne20".to_string(), "r_o16_pg_f17".to_string()),
        ("r_f17_gp_o16".to_string(), "r_o14_ap_f17".to_string()),
        ("r_c13_an_o16".to_string(), "r_n14_gp_c13".to_string()),
    ];
    let map = build_reverse_id_map(&rxns, &bogus);
    assert!(
        map.is_empty(),
        "non-stoichiometric reverse pairs must never enter rev_map: {map:?}"
    );
}

#[test]
fn test_cno_extras_excludes_rates_reverses_typos_and_preserves_f17_jacobian() {
    let g = NetGeneralInfo::from_name("cno_extras.net")
        .expect("load cno_extras.net");
    assert_eq!(g.num_reactions, 72);
    // Upstream `net/private/net_initialize.f90:1358-1390` does not hardwire
    // any pair whose both directions appear in `cno_extras.net`, so all 72
    // reactions stay in alphabetical order with `ReaclibKind::Other`.
    assert!(
        g.reaction_reaclib_kind
            .iter()
            .all(|&k| k == ReaclibKind::Other),
        "cno_extras.net should not pair non-hardwired reactions"
    );
    for win in g.reactions.windows(2) {
        assert!(
            win[0].name < win[1].name,
            "cno_extras.net reactions out of alphabetical order: {} >= {}",
            win[0].name,
            win[1].name
        );
    }

    let nuclides = NuclideCatalog::builtin_ref();
    let mut x = vec![1.0e-99_f64; g.num_isos];
    let slot = |name: &str| -> usize {
        let cid = nuclides.get_nuclide_index(name).expect(name);
        g.net_iso[cid] - 1
    };
    x[slot("h1")] = 0.173_891_680_788e-1;
    x[slot("he4")] = 0.963_245_225_401;
    x[slot("c12")] = 0.238_935_745_993e-3;
    x[slot("n14")] = 0.134_050_688_300e-1;
    x[slot("o16")] = 0.268_791_618_452e-3;
    x[slot("ne20")] = 0.180_001_692_845e-2;
    x[slot("mg24")] = 0.353_667_702_698e-2;
    x[slot("c13")] = 0.717_642_727_071e-4;
    x[slot("n13")] = 0.370_732_258_156e-9;
    x[slot("n15")] = 0.450_484_708_137e-6;
    x[slot("o14")] = 1.0e-50;
    x[slot("o15")] = 0.874_815_374_966e-10;
    x[slot("f17")] = 1.0e-50;
    x[slot("f18")] = 1.0e-50;
    x[slot("ne18")] = 1.0e-50;
    x[slot("ne19")] = 1.0e-50;
    x[slot("mg22")] = 0.439_011_547_696e-4;
    let xsum: f64 = x.iter().sum();
    let img24 = slot("mg24");
    x[img24] += 1.0 - xsum;

    let comp =
        get_composition_info(nuclides, &g.chem_id, &x, false).expect("comp");
    let log_t = 7.833;
    let log_rho = 2.0;
    let rf = vec![1.0_f64; g.num_reactions];
    let res = net_get(
        &g,
        false,
        &x,
        exp10(log_t),
        log_t,
        exp10(log_rho),
        log_rho,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        0.0,
        0.0,
        0.0,
        &rf,
        1.0,
        ScreeningMode::Extended,
    )
    .expect("net_get cno_extras");

    let ni = g.num_isos;
    let if17 = slot("f17");
    let ine20 = slot("ne20");
    let io16 = slot("o16");
    let io14 = slot("o14");
    let ihe4 = slot("he4");

    // Regression against the `rates_reverses.f90` typos that dropped
    // `r_f17_ap_ne20` (giving `jac[ne20, f17] = 0`) and substituted its
    // rate into `r_f17_gp_o16` (giving `jac[o16, f17] ~ 2.39e-26`).
    let jac_ne20_f17 = res.d_dxdt_dx[ine20 * ni + if17];
    let jac_o16_f17 = res.d_dxdt_dx[io16 * ni + if17];
    let jac_o14_f17 = res.d_dxdt_dx[io14 * ni + if17];
    let jac_he4_f17 = res.d_dxdt_dx[ihe4 * ni + if17];
    assert!(
        ((jac_ne20_f17 - 7.192_645_595_359_527e-27)
            / 7.192_645_595_359_527e-27)
            .abs()
            < 1.0e-12,
        "jac[ne20, f17]={jac_ne20_f17:.6e}"
    );
    assert!(
        ((jac_o16_f17 - 2.150_575_007_631_161e-46) / 2.150_575_007_631_161e-46)
            .abs()
            < 1.0e-12,
        "jac[o16, f17]={jac_o16_f17:.6e}"
    );
    assert!(
        ((jac_o14_f17 - 1.240_421_980_607_668e-114)
            / 1.240_421_980_607_668e-114)
            .abs()
            < 1.0e-12,
        "jac[o14, f17]={jac_o14_f17:.6e}"
    );
    assert!(
        ((jac_he4_f17 - (-1.438_529_119_071_906e-27))
            / 1.438_529_119_071_906e-27)
            .abs()
            < 1.0e-12,
        "jac[he4, f17]={jac_he4_f17:.6e}"
    );
    // Photodisintegration belongs in slot 20 (`iphoto = 21` in `chem_def.f90:439`).
    assert!(
        ((res.eps_nuc_categories[20] - (-7.784_687e-80)) / 7.784_687e-80).abs()
            < 1.0e-5,
        "cno_extras photo slot[20]={:.6e}",
        res.eps_nuc_categories[20]
    );
    assert_eq!(res.eps_nuc_categories[19], 0.0);
}

#[test]
fn test_approx21_hardwired_pairs_and_ipnhe4_iphoto_category_slots() {
    let g =
        NetGeneralInfo::from_name("approx21.net").expect("load approx21.net");
    assert_eq!(g.num_reactions, 93);
    // Exactly 11 `Ag` pairs + 1 `GeneralOneOne` triple-alpha pair in 0..24.
    let paired_count = g
        .reaction_reaclib_kind
        .iter()
        .filter(|&&k| k != ReaclibKind::Other)
        .count();
    assert_eq!(paired_count, 12);
    assert_eq!(g.reactions[22].name, "r_c12_to_he4_he4_he4");
    assert_eq!(g.reactions[23].name, "r_he4_he4_he4_to_c12");
    assert_eq!(g.reaction_reaclib_kind[22], ReaclibKind::GeneralOneOne);
    assert_eq!(g.reaction_reaclib_kind[23], ReaclibKind::Other);
    // `r_al27_pa_mg24` / `r_mg24_ap_al27` is not in `check_for_hardwired_pairs`.
    let i_al27 = g.net_reaction_by_name["r_al27_pa_mg24"] - 1;
    let i_mg24 = g.net_reaction_by_name["r_mg24_ap_al27"] - 1;
    assert_eq!(g.reaction_reaclib_kind[i_al27], ReaclibKind::Other);
    assert_eq!(g.reaction_reaclib_kind[i_mg24], ReaclibKind::Other);

    // Verify slot 19 (`ipnhe4 = 20`) and slot 20 (`iphoto = 21`) match
    // `chem/public/chem_def.f90:437-439` directly by array index.
    assert_eq!(CATEGORY_NAME[19], "pnhe4");
    assert_eq!(CATEGORY_NAME[20], "photo");
    assert_eq!(category_id("pnhe4"), 20);
    assert_eq!(category_id("photo"), 21);

    let nuclides = NuclideCatalog::builtin_ref();
    let mut x = vec![1.0e-99_f64; g.num_isos];
    let slot = |name: &str| -> usize {
        let cid = nuclides.get_nuclide_index(name).expect(name);
        g.net_iso[cid] - 1
    };
    x[slot("fe56")] = 8.038_702_148_431_816_6e-1;
    x[slot("fe54")] = 1.609_664_873_676_083_2e-1;
    x[slot("cr56")] = 2.948_094_553_592_052_5e-2;
    x[slot("he4")] = 4.862_463_716_132_056_5e-3;
    x[slot("ni56")] = 2.837_627_073_189_036_0e-4;
    x[slot("si28")] = 1.501_862_890_613_573_9e-4;
    x[slot("s32")] = 1.161_327_163_557_345_7e-4;
    x[slot("prot")] = 1.113_943_163_367_365_3e-4;
    x[slot("ca40")] = 5.368_837_747_349_418_5e-5;
    x[slot("ar36")] = 5.270_283_182_256_706_2e-5;
    x[slot("fe52")] = 3.786_650_413_193_518_5e-5;
    x[slot("cr48")] = 5.840_112_303_766_797_4e-6;
    x[slot("neut")] = 4.914_122_770_311_839_7e-6;
    x[slot("ti44")] = 1.508_503_856_115_474_6e-6;
    x[slot("o16")] = 9.538_401_960_904_925_5e-7;
    x[slot("mg24")] = 6.380_820_771_772_558_0e-7;
    x[slot("c12")] = 2.904_865_667_399_186_8e-7;
    x[slot("ne20")] = 9.646_886_502_360_942_7e-9;
    x[slot("he3")] = 4.620_360_386_226_309_6e-80;
    x[slot("n14")] = 7.586_747_222_584_123_5e-99;
    let xsum: f64 = x.iter().sum();
    let img24 = slot("mg24");
    x[img24] += 1.0 - xsum;

    let comp =
        get_composition_info(nuclides, &g.chem_id, &x, false).expect("comp");
    let log_t = 9.6;
    let log_rho = 6.0;
    let rf = vec![1.0_f64; g.num_reactions];
    let res = net_get(
        &g,
        false,
        &x,
        exp10(log_t),
        log_t,
        exp10(log_rho),
        log_rho,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        0.0,
        0.0,
        0.0,
        &rf,
        1.0,
        ScreeningMode::Extended,
    )
    .expect("net_get approx21");

    assert!(
        ((res.eps_nuc_categories[19] - 0.237_411e12) / 0.237_411e12).abs()
            < 1.0e-5,
        "approx21 slot 19 (ipnhe4=20) got {:.6e}",
        res.eps_nuc_categories[19]
    );
    assert!(
        ((res.eps_nuc_categories[20] - 0.145_046e21) / 0.145_046e21).abs()
            < 1.0e-5,
        "approx21 slot 20 (iphoto=21) got {:.6e}",
        res.eps_nuc_categories[20]
    );
}

#[test]
fn test_pp_extras_unpaired_and_add_isos_and_reactions_dynamic_pairs() {
    let g_pp =
        NetGeneralInfo::from_name("pp_extras.net").expect("load pp_extras.net");
    assert!(g_pp
        .reaction_reaclib_kind
        .iter()
        .all(|&k| k == ReaclibKind::Other));
    assert_eq!(g_pp.reactions[0].name, "r_b8_gp_be7");
    assert_eq!(g_pp.reactions[2].name, "r_be7_pg_b8");

    // Dynamic pairs from `add_isos_and_reactions` remain paired and
    // stoichiometrically valid.
    let g_hb =
        NetGeneralInfo::from_name("h_burn.net").expect("load h_burn.net");
    let mut paired = 0_usize;
    for i in 0..g_hb.num_reactions {
        if g_hb.reaction_reaclib_kind[i] != ReaclibKind::Other {
            paired += 1;
            assert!(
                reactions_are_stoichiometric_reverses(
                    &g_hb.reactions[i],
                    &g_hb.reactions[i + 1],
                ),
                "paired reactions ({}, {}) must be exact reverses",
                g_hb.reactions[i].name,
                g_hb.reactions[i + 1].name
            );
        }
    }
    assert!(
        paired > 0,
        "h_burn.net (add_isos_and_reactions) should pair forward/reverse reactions"
    );
}

#[test]
fn test_net_rate_overrides_update_forward_and_reverse_without_polluting_cache()
{
    use spyres_rates::RateTable1D;
    use std::sync::Arc;

    let g_default =
        NetGeneralInfo::from_name("co_burn.net").expect("default co_burn");
    let c12_tbl = Arc::new(
        RateTable1D::resolve_and_load(
            "c12ag_deboer_sigma_0p0_2000_Tgrid.dat",
            None,
        )
        .expect("deboer c12ag"),
    );
    let a3_tbl = Arc::new(
        RateTable1D::resolve_and_load("r_he4_he4_he4_to_c12_cf88.txt", None)
            .expect("cf88 3a"),
    );
    let g_override = NetGeneralInfo::from_name_or_dir_with_rate_overrides(
        "co_burn.net",
        None,
        &[
            (String::from("r_c12_ag_o16"), Arc::clone(&c12_tbl)),
            (String::from("r_he4_he4_he4_to_c12"), Arc::clone(&a3_tbl)),
        ],
    )
    .expect("overridden co_burn");
    assert_ne!(g_default.identity_id, g_override.identity_id);

    let log_t = 8.4_f64;
    let temp = exp10(log_t);
    let rho = 1.0e4_f64;
    let eval_raw = |g: &NetGeneralInfo| -> Vec<f64> {
        let rf = vec![1.0; g.num_reactions];
        let mut r = vec![0.0; g.num_reactions];
        let mut dt = vec![0.0; g.num_reactions];
        let mut dr = vec![0.0; g.num_reactions];
        g.eval_raw_rates_from_tables(
            0.5, log_t, temp, rho, &rf, &mut r, &mut dt, &mut dr,
        )
        .expect("eval_raw");
        r
    };

    let raw_def = eval_raw(&g_default);
    let raw_ov = eval_raw(&g_override);

    let ic12 = g_override.reaction_index_by_name("r_c12_ag_o16").unwrap() - 1;
    let io16 = g_override.reaction_index_by_name("r_o16_ga_c12").unwrap() - 1;
    let i3a = g_override
        .reaction_index_by_name("r_he4_he4_he4_to_c12")
        .unwrap()
        - 1;
    let ir3a = g_override
        .reaction_index_by_name("r_c12_to_he4_he4_he4")
        .unwrap()
        - 1;

    assert!(
        ((raw_ov[ic12] - raw_def[ic12]) / raw_def[ic12]).abs() > 1.0e-2,
        "r_c12_ag_o16 should reflect deboer override"
    );
    assert!(
        ((raw_ov[io16] - raw_def[io16]) / raw_def[io16]).abs() > 1.0e-2,
        "r_o16_ga_c12 reverse should reflect detailed balance of deboer override"
    );
    assert!(
        ((raw_ov[i3a] - raw_def[i3a]) / raw_def[i3a]).abs() > 1.0e-3,
        "r_he4_he4_he4_to_c12 should reflect cf88 override"
    );
    assert!(
        ((raw_ov[ir3a] - raw_def[ir3a]) / raw_def[ir3a]).abs() > 1.0e-3,
        "r_c12_to_he4_he4_he4 reverse should reflect detailed balance of cf88 override"
    );

    // Reloading default co_burn.net must still match exact original rates
    let g_after = NetGeneralInfo::from_name("co_burn.net")
        .expect("reload default co_burn");
    let raw_after = eval_raw(&g_after);
    for (a, b) in raw_def.iter().zip(&raw_after) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
