// SPDX-License-Identifier: GPL-3.0-or-later
//! Authoritative inventory of implemented, parsed-but-unused (`N1-28`), and
//! headless plotting GUI control keys for single-star namelist sections
//! (`&star_job`, `&eos`, `&kap`, `&colors`, `&controls`).

pub mod copy_cleaned;
pub mod micro_colors;
pub mod star_controls;
pub mod star_job;

use std::collections::HashSet;
use std::sync::OnceLock;

pub use self::copy_cleaned::copy_cleaned_star_case;
pub use self::micro_colors::{
    COLORS_SUPPORTED, COLORS_TERMINAL_OUTPUT, COLORS_UNUSED, EOS_SUPPORTED,
    EOS_TERMINAL_OUTPUT, KAP_SUPPORTED, KAP_TERMINAL_OUTPUT,
};
pub(crate) use self::star_controls::CONTROLS_SUPPORTED_ONLY_FALSE;
pub use self::star_controls::{
    CONTROLS_SUPPORTED, CONTROLS_TERMINAL_OUTPUT, CONTROLS_UNUSED,
};
pub use self::star_job::{
    STAR_JOB_HEADLESS_GUI, STAR_JOB_SUPPORTED, STAR_JOB_TERMINAL_OUTPUT,
    STAR_JOB_UNUSED,
};

/// Pre-hashed lookup sets for single-star namelist validation.
#[derive(Debug)]
pub struct StarControlInventory {
    /// Supported `&star_job` keys wired into runtime initialization/evolution.
    pub star_job_supported: HashSet<&'static str>,
    /// Parsed-but-unused `&star_job` fields flagged by default (`#147`).
    pub star_job_unused: HashSet<&'static str>,
    /// Headless `&star_job` GUI flags treated as no-ops (`DECISIONS #25`).
    pub star_job_headless_gui_flags: HashSet<&'static str>,
    /// Supported `&eos` keys.
    pub eos_supported: HashSet<&'static str>,
    /// Supported `&kap` keys.
    pub kap_supported: HashSet<&'static str>,
    /// Supported `&colors` keys wired into synthetic photometry history output (`#454`).
    pub colors_supported: HashSet<&'static str>,
    /// Parsed-but-unused `&colors` fields (`#454`).
    pub colors_unused: HashSet<&'static str>,
    /// Supported `&controls` keys wired into physics/solver/output execution.
    pub controls_supported: HashSet<&'static str>,
    /// Parsed-but-unused `&controls` fields flagged by default (`#147`).
    pub controls_unused: HashSet<&'static str>,
    /// `&star_job` keys that only write to the terminal (`DECISIONS #26`).
    pub star_job_terminal_output: HashSet<&'static str>,
    /// `&eos` keys that only write to the terminal (`DECISIONS #26`).
    pub eos_terminal_output: HashSet<&'static str>,
    /// `&kap` keys that only write to the terminal (`DECISIONS #26`).
    pub kap_terminal_output: HashSet<&'static str>,
    /// `&colors` keys that only write to the terminal (`DECISIONS #26`).
    pub colors_terminal_output: HashSet<&'static str>,
    /// `&controls` keys that only write to the terminal (`DECISIONS #26`).
    pub controls_terminal_output: HashSet<&'static str>,
}

static INVENTORY: OnceLock<StarControlInventory> = OnceLock::new();

/// Returns the cached [`StarControlInventory`] for single-star sections.
#[must_use]
pub fn supported_star_control_inventory() -> &'static StarControlInventory {
    INVENTORY.get_or_init(|| StarControlInventory {
        star_job_supported: STAR_JOB_SUPPORTED.iter().copied().collect(),
        star_job_unused: STAR_JOB_UNUSED.iter().copied().collect(),
        star_job_headless_gui_flags: STAR_JOB_HEADLESS_GUI
            .iter()
            .copied()
            .collect(),
        eos_supported: EOS_SUPPORTED.iter().copied().collect(),
        kap_supported: KAP_SUPPORTED.iter().copied().collect(),
        colors_supported: COLORS_SUPPORTED.iter().copied().collect(),
        colors_unused: COLORS_UNUSED.iter().copied().collect(),
        controls_supported: CONTROLS_SUPPORTED.iter().copied().collect(),
        controls_unused: CONTROLS_UNUSED.iter().copied().collect(),
        star_job_terminal_output: STAR_JOB_TERMINAL_OUTPUT
            .iter()
            .copied()
            .collect(),
        eos_terminal_output: EOS_TERMINAL_OUTPUT.iter().copied().collect(),
        kap_terminal_output: KAP_TERMINAL_OUTPUT.iter().copied().collect(),
        colors_terminal_output: COLORS_TERMINAL_OUTPUT
            .iter()
            .copied()
            .collect(),
        controls_terminal_output: CONTROLS_TERMINAL_OUTPUT
            .iter()
            .copied()
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use spyres_schema::upstream_section_keys;

    use super::*;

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
                upstream_section_keys("eos")
                    .is_some_and(|set| set.contains(key)),
                "{key} is not an upstream &eos key"
            );
        }
        for key in &inv.kap_terminal_output {
            assert_eq!(*key, key.to_ascii_lowercase());
            assert!(
                upstream_section_keys("kap")
                    .is_some_and(|set| set.contains(key)),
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
}
