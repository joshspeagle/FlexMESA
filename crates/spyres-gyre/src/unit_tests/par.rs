// SPDX-License-Identifier: GPL-3.0-only
//! Extracted unit tests for `par.rs`.

use crate::par::{select_par_1, select_par_v, GyrePars};

#[test]
fn select_par_takes_untagged_and_matching_groups_last_wins() {
    let text = "&model /\n&mode l=0 tag='l=0' /\n&osc /\n&osc tag_list='l=1,l=0' outer_bound='JCD' /\n&osc tag_list='l=2' /";
    let p = GyrePars::parse(text).expect("parse");
    let v = select_par_v(&p.osc, "l=0").expect("select");
    assert_eq!(v.len(), 2);
    let one = select_par_1(&p.osc, "l=0").expect("select");
    assert_eq!(one.outer_bound, "JCD");
    assert!(GyrePars::parse("&mode /").is_err());
    assert!(GyrePars::parse("&model bogus = 1 /").is_err());
}
