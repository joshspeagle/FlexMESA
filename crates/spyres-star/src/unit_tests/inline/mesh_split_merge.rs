// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `mesh/split_merge.rs` (`#[cfg(test)] #[path]`).

use super::*;
use crate::{load_zams_model, StarControls, StarJobControls};

#[test]
fn test_get_cell_energies_u_flag_uses_pow2_grouping() {
    let mut model =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load ZAMS");
    let dm = 1.3e29_f64;
    let u = 3.7e5_f64;
    model.controls.u_flag = true;
    model.controls.rsp2_flag = false;
    model.cgrav[0] = 0.0;
    model.dm[0] = dm;
    model.energy[0] = 1.0e14;
    model.u[0] = u;

    let (_, ke, _, _, _) =
        get_cell_energies(&model, 0).expect("get_cell_energies");
    let expected_ke = 0.5 * dm * spyres_math::pow2(u);
    let legacy_ke = 0.5 * dm * u * u;
    assert_ne!(expected_ke.to_bits(), legacy_ke.to_bits());
    assert_eq!(ke.to_bits(), expected_ke.to_bits());
}
