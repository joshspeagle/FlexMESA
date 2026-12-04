// SPDX-License-Identifier: GPL-3.0-or-later
//! Multi-stage `inlist` execution driver (`run_inlist_stage`,
//! `run_test_suite_case`), `run_star_extras` hook trait ([`StarExtras`]),
//! and bit-identical photo restart verification (`verify_photo_restart_parity`).

pub mod extras_traits;
pub mod helpers;
pub mod stage_stepper;
pub mod suite_driver;

pub use self::extras_traits::{
    install_star_aux_hooks, DefaultStarExtras, ExtrasDirective,
    RspBuildOutcome, StarExtras,
};
pub use self::helpers::{
    photo_restart_filename, rel_run_e_err_exceeds_warn_limit,
    termination_code_string_okay, virial_thm_rel_err_exceeds_warn_limit,
    write_pulse_data_to_case_dir, CaseRunReport, StageCounters, StageRunReport,
    StarLogsOptions,
};
pub(crate) use self::stage_stepper::{is_abnormal_termination, StageStepper};
pub use self::stage_stepper::{run_inlist_stage, run_inlist_stage_with_logs};
pub use self::suite_driver::{
    run_test_suite_case, run_test_suite_case_with_extras,
    run_test_suite_case_with_logs, run_test_suite_case_with_options,
    verify_photo_restart_parity,
};

#[cfg(test)]
mod stage_counters_tests {
    use super::StageCounters;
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
        assert_eq!(
            StageCounters::of_model(&model).total_num_solver_calls,
            None
        );
    }
}
