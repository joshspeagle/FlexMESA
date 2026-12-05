// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `inlist/inventory/mod.rs`.

use crate::inlist::inventory::*;
use spyres_schema::upstream_section_keys;

#[test]
fn test_star_control_inventory_sets_are_disjoint_and_lowercase() {
    let inv = supported_star_control_inventory();
    for key in inv
        .star_job_supported
        .iter()
        .chain(inv.star_job_unused.iter())
        .chain(inv.star_job_headless_gui_flags.iter())
        .chain(inv.eos_supported.iter())
        .chain(inv.kap_supported.iter())
        .chain(inv.colors_supported.iter())
        .chain(inv.colors_unused.iter())
        .chain(inv.controls_supported.iter())
        .chain(inv.controls_unused.iter())
    {
        assert_eq!(*key, key.to_ascii_lowercase());
    }
    assert!(inv.colors_supported.is_disjoint(&inv.colors_unused));
    assert!(inv
        .colors_supported
        .is_disjoint(&inv.colors_terminal_output));
    for key in &inv.colors_supported {
        assert!(
            upstream_section_keys("colors")
                .is_some_and(|set| set.contains(key)),
            "{key} is not an upstream &colors key"
        );
    }
    assert!(inv.star_job_supported.is_disjoint(&inv.star_job_unused));
    assert!(inv
        .star_job_supported
        .is_disjoint(&inv.star_job_headless_gui_flags));
    assert!(inv
        .star_job_unused
        .is_disjoint(&inv.star_job_headless_gui_flags));
    assert!(inv.controls_supported.is_disjoint(&inv.controls_unused));
    assert!(inv.eos_supported.is_disjoint(&inv.eos_terminal_output));
    assert!(inv.kap_supported.is_disjoint(&inv.kap_terminal_output));
    for key in &inv.eos_terminal_output {
        assert_eq!(*key, key.to_ascii_lowercase());
        assert!(
            upstream_section_keys("eos").is_some_and(|set| set.contains(key)),
            "{key} is not an upstream &eos key"
        );
    }
    for key in &inv.kap_terminal_output {
        assert_eq!(*key, key.to_ascii_lowercase());
        assert!(
            upstream_section_keys("kap").is_some_and(|set| set.contains(key)),
            "{key} is not an upstream &kap key"
        );
    }
    for (terminal, others) in [
        (
            &inv.star_job_terminal_output,
            [&inv.star_job_supported, &inv.star_job_unused],
        ),
        (
            &inv.controls_terminal_output,
            [&inv.controls_supported, &inv.controls_unused],
        ),
    ] {
        for key in terminal {
            assert_eq!(*key, key.to_ascii_lowercase());
        }
        for other in others {
            assert!(terminal.is_disjoint(other));
        }
    }
    for key in &inv.star_job_terminal_output {
        assert!(
            upstream_section_keys("star_job")
                .is_some_and(|set| set.contains(key)),
            "{key} is not an upstream &star_job key"
        );
    }
    for key in &inv.controls_terminal_output {
        assert!(
            upstream_section_keys("controls")
                .is_some_and(|set| set.contains(key)),
            "{key} is not an upstream &controls key"
        );
    }
}
