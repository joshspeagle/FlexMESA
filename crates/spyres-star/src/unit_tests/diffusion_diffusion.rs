// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `diffusion/diffusion.rs`.

use crate::diffusion::diffusion::*;

#[test]
fn set_diffusion_classes_treats_unset_a_max_as_zero() {
    let a = [1.0, 4.0, 16.0, 56.0];
    let class = set_diffusion_classes(7, &a, &[2.0, 4.0], false);
    assert_eq!(class, vec![0, 1, 6, 6]);
}

#[test]
fn isolve_solver_name_matches_trailing_blanks_only() {
    assert!(IsolveSolver::from_name("ros2_solver   ").is_ok());
    assert!(IsolveSolver::from_name(" ros2_solver").is_err());
    assert!(IsolveSolver::from_name("ROS2_SOLVER").is_err());
}
