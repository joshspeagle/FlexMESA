// SPDX-License-Identifier: GPL-3.0-only
//! Extracted unit tests for `namelist.rs`.

use crate::namelist::{parse_groups, NmlValue};

#[test]
fn groups_values_and_comments_parse_in_file_order() {
    let g = parse_groups(
        "&model /\n&mode\n  l = 0 ! degree\n  tag = 'l=0'\n/\n&num diff_scheme = \"COLLOC_GL4\", n_iter_max=5 /\n&osc adiabatic = .TRUE. x_ref = 1d0 /",
    )
    .expect("parse");
    assert_eq!(g.len(), 4);
    assert_eq!(g[0].name, "model");
    assert_eq!(g[0].items.len(), 0);
    assert_eq!(g[1].items[0], ("l".into(), NmlValue::Token("0".into())));
    assert_eq!(g[1].items[1], ("tag".into(), NmlValue::Str("l=0".into())));
    assert_eq!(g[2].items[1].1.to_int("n_iter_max").unwrap(), 5);
    assert!(g[3].items[0].1.to_logical("adiabatic").unwrap());
    assert_eq!(g[3].items[1].1.to_real("x_ref").unwrap(), 1.0);
}

#[test]
fn unsupported_forms_are_rejected_with_errors() {
    assert!(parse_groups("&grid x(1) = 2 /").is_err());
    assert!(parse_groups("&grid w_osc = 2 3 /").is_err());
    assert!(parse_groups("&grid w_osc = 3*2 /").is_err());
    assert!(parse_groups("&grid w_osc = 2").is_err());
    assert!(parse_groups("&grid tag = 'abc /").is_err());
}
