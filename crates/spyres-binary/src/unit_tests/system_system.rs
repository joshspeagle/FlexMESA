// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `system/system.rs`.

use crate::system::system::*;
use spyres_star::{load_zams_model, StarControls, StarJobControls};

#[test]
fn test_rl_relative_gap_old_at_step_start_keys_on_doing_first_model_of_run() {
    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut s1);
    let mut sys = BinarySystem::new_point_mass(s1, 1.4, 2.0, 0.0, false, 0.0);
    sys.init_rl_relative_gap_old = [-0.25, -0.50];
    sys.rl_relative_gap = [0.125, -0.75];

    // Later model number with `doing_first_model_of_run = true` still
    // selects `init_rl_relative_gap_old` (`binary_evolve.f90:533-534`).
    sys.model_number = 7;
    sys.doing_first_model_of_run = true;
    assert_eq!(sys.rl_relative_gap_old_at_step_start(), [-0.25, -0.50]);

    // Model 0 with `doing_first_model_of_run = false` selects
    // `rl_relative_gap` instead of confusing `model_number == 0` with
    // first-step state.
    sys.model_number = 0;
    sys.doing_first_model_of_run = false;
    assert_eq!(sys.rl_relative_gap_old_at_step_start(), [0.125, -0.75]);
}
