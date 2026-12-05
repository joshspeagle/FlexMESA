// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `inlist/runner/mod.rs`.

use crate::inlist::runner::StageCounters;
use crate::{StarControls, StarJobControls, StarModel};

#[test]
fn test_stage_counters_read_model_totals_and_omit_rsp_solver_calls() {
    let mut model = StarModel::new(
        3,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.num_retries = 2;
    model.total_num_solver_iterations = 17;
    model.total_num_solver_calls = 5;
    assert_eq!(
        StageCounters::of_model(&model),
        StageCounters {
            num_retries: 2,
            total_num_solver_iterations: 17,
            total_num_solver_calls: Some(5),
        }
    );
    model.controls.rsp_flag = true;
    assert_eq!(StageCounters::of_model(&model).total_num_solver_calls, None);
}
