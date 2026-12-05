// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `inlist/inventory.rs`.

use spyres_schema::upstream_section_keys;

use crate::inlist::inventory::*;

#[test]
fn test_astero_inventory_keys_exist_upstream_and_are_disjoint() {
    let upstream = upstream_section_keys("astero_search_controls")
        .expect("upstream astero_search_controls keys must exist");
    for key in ASTERO_SEARCH_CONTROLS_SUPPORTED {
        assert!(
            upstream.contains(key),
            "supported key '{key}' missing from MESA 26.4.1 astero_search.defaults"
        );
        assert!(
            !ASTERO_SEARCH_CONTROLS_UNUSED.contains(key),
            "key '{key}' appears in both SUPPORTED and UNUSED"
        );
    }
    for key in ASTERO_SEARCH_CONTROLS_UNUSED {
        assert!(
            upstream.contains(key),
            "unused key '{key}' missing from MESA 26.4.1 astero_search.defaults"
        );
    }
}
