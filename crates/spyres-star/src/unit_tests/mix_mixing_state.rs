// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `mix/mixing_state.rs`.

use crate::mix::mixing_state::{MixingAuxState, MixingPrimarySnapshot};

#[test]
fn test_restore_pre_hydro_keeps_the_steps_gradt_excess_alpha_old_777() {
    let mut live = MixingAuxState::new(4);
    live.gradt_excess_alpha = 0.5;
    live.gradt_excess_alpha_old = 0.25;
    live.crystal_core_boundary_mass_old = 1.5;
    let mut snap = MixingPrimarySnapshot::default();
    snap.capture_from(&live);
    // This step's `new_generation` copy runs after the snapshot.
    live.gradt_excess_alpha_old = 0.75;
    live.crystal_core_boundary_mass_old = 2.5;
    live.gradt_excess_alpha = 0.9;
    snap.restore_pre_hydro(&mut live);
    assert_eq!(live.gradt_excess_alpha.to_bits(), 0.5_f64.to_bits());
    assert_eq!(live.gradt_excess_alpha_old.to_bits(), 0.75_f64.to_bits());
    assert_eq!(
        live.crystal_core_boundary_mass_old.to_bits(),
        2.5_f64.to_bits()
    );
}
