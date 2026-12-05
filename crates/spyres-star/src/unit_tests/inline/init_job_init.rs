// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `init/job_init.rs` (`#[cfg(test)] #[path]`).

use super::*;
use crate::controls::{StarControls, StarJobControls};

fn shell(controls: StarControls) -> StarModel {
    StarModel::new(0, Vec::new(), StarJobControls::default(), controls)
}

#[test]
fn cgrav_alpha_mlt_and_screening_flags_without_hooks_are_accepted() {
    let mut s = shell(StarControls {
        use_other_cgrav: true,
        use_other_alpha_mlt: true,
        use_other_screening: true,
        ..StarControls::default()
    });
    reject_hook_flags_without_handler(&mut s, false)
        .expect("upstream's behaviour without a case hook is reproduced");
    assert!(s.controls.use_other_cgrav);
    assert!(s.controls.use_other_alpha_mlt);
    assert!(s.controls.use_other_screening);
}

#[test]
fn use_other_kap_without_hook_strict_error_cites_null_other_kap_get() {
    let mut s = shell(StarControls {
        use_other_kap: true,
        ..StarControls::default()
    });
    let err = reject_hook_flags_without_handler(&mut s, false)
        .expect_err("null_other_kap_get sets ierr = -1");
    let msg = err.to_string();
    assert!(msg.contains("null_other_kap_get"), "{msg}");
    assert!(msg.contains("star/other/other_kap.f90:70-71"), "{msg}");
    // The harness reruns a `#147` rejection as a diagnostic run only
    // when it reads this text (`is_unsupported_controls_rejection`).
    assert!(msg.contains("unsupported control(s) (1)"), "{msg}");
    assert!(s.controls.use_other_kap);
}

#[test]
fn use_other_kap_without_hook_is_cleared_in_a_diagnostic_run() {
    let mut s = shell(StarControls {
        use_other_kap: true,
        use_other_screening: true,
        ..StarControls::default()
    });
    reject_hook_flags_without_handler(&mut s, true)
        .expect("diagnostic run continues");
    assert!(!s.controls.use_other_kap);
    assert!(s.controls.use_other_screening);
}
