// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `crate::derivs`.

use super::*;
use crate::parser::ParsedNetDef;

#[test]
fn test_thread_local_work_isolates_same_size_distinct_networks() {
    let p1 = ParsedNetDef::parse_from_name("basic.net").expect("basic.net");
    let mut p2 = p1.clone();
    p2.net_filename = String::from("basic_distinct_variant.net");
    let g1 = NetGeneralInfo::from_parsed(p1).expect("g1");
    let g2 = NetGeneralInfo::from_parsed(p2).expect("g2");

    assert_eq!(g1.num_isos, g2.num_isos);
    assert_eq!(g1.num_reactions, g2.num_reactions);
    assert_eq!(g1.num_wk_reactions, g2.num_wk_reactions);
    assert_ne!(g1.identity_id, g2.identity_id);

    with_thread_local_work(&g1, |w| {
        w.y[0] = 42.25;
    });
    with_thread_local_work(&g2, |w| {
        assert_eq!(w.y[0], 0.0);
        w.y[0] = 99.5;
    });
    with_thread_local_work(&g1, |w| {
        assert_eq!(w.y[0], 42.25);
    });
    with_thread_local_work(&g2, |w| {
        assert_eq!(w.y[0], 99.5);
    });
}

/// Runs `get1_derivs` on reaction `i` of `g` with unit abundances.
fn run_get1(g: &NetGeneralInfo, i: usize) -> Result<(), NetError> {
    let mut w = NetWorkState::new(g);
    w.y.fill(0.1);
    let mut dydt = vec![[Quad::default(); NUM_RVS]; g.num_isos];
    let mut eps = [Quad::default(); NUM_RVS];
    get1_derivs(
        g, &mut w, &mut dydt, &mut eps, i, 1.0e8, 1.0e2, false, false, false,
    )
}

/// The first two-input, one-output `other` reaction of `basic.net`.
fn basic_two_in_one_out() -> (NetGeneralInfo, usize) {
    let g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let i = (0..g.num_reactions)
        .find(|&i| {
            let r = &g.reactions[i];
            g.reaction_reaclib_kind[i] == ReaclibKind::Other
                && r.num_in == 2
                && r.num_out == 1
                && r.out_num[0] != 0
                && r.name != "rn14ag_lite"
        })
        .expect("a 2 -> 1 reaction");
    (g, i)
}

/// Each upstream `mesa_error` stop in `get1_derivs`
/// (`net/private/net_derivs.f90:1185-1496`) is an explicit error naming
/// the reaction, not a clamp, a silent zero or an index panic (#661).
#[test]
fn get1_derivs_upstream_stops_are_errors() {
    let (g, i) = basic_two_in_one_out();
    assert!(run_get1(&g, i).is_ok());
    let msg =
        |g: &NetGeneralInfo| run_get1(g, i).expect_err("error").to_string();

    let mut bad = g.clone();
    bad.reactions[i].num_out = 4;
    bad.reactions[i].out_iso = [bad.reactions[i].out_iso[0]; 3];
    bad.reactions[i].out_num = [1; 3];
    assert!(msg(&bad).contains("num_reaction_outputs >= 4"));

    let mut bad = g.clone();
    bad.reactions[i].num_in = 4;
    assert!(msg(&bad).contains("invalid specification"));

    let mut bad = g.clone();
    bad.reactions[i].in_num = [3, 3, 0];
    bad.reactions[i].rho_exp = 2;
    assert!(msg(&bad).contains("invalid coefficient"));

    let mut bad = g.clone();
    bad.reactions[i].num_in = 3;
    bad.reactions[i].in_num[2] = 1;
    bad.reactions[i].in_iso[2] = 0;
    assert!(msg(&bad).contains("itab(in3) = 0"));

    let mut bad = g.clone();
    bad.reactions[i].num_out = 3;
    bad.reactions[i].out_num = [1; 3];
    bad.reactions[i].out_iso[1] = bad.reactions[i].out_iso[0];
    bad.reactions[i].out_iso[2] = 0;
    assert!(msg(&bad).contains("itab(out3) = 0"));
}
