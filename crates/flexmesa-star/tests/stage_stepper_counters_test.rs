// SPDX-License-Identifier: GPL-3.0-or-later
//! Run counters of stages run through the resumable stage stepper.
//!
//! A stage reports the counters of its model when it ended
//! (`StageCounters::of_model`), as MESA writes each inlist's counters to
//! `testhub.yml` from `extras_after_evolve` (`star/job/
//! test_suite_extras.inc:16-57`). In a multi-star run every star reaches
//! `after_evolve_loop` (`star/job/multi_stars_extras.inc:91-101`), including
//! a star the loop stopped, so each star reports its counters.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use flexmesa_star::inlist::{InlistBundle, InlistLoadOptions};
use flexmesa_star::inlist_runner::{
    run_inlist_stage, run_test_suite_case_with_extras, DefaultStarExtras,
    StageCounters, StarLogsOptions,
};
use flexmesa_star::star_job_init::init_or_update_model_from_bundle;

struct TempCaseGuard {
    root: PathBuf,
}

impl TempCaseGuard {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "flexmesa_star_stepper_counters_{tag}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp case dir");
        Self { root }
    }
}

impl Drop for TempCaseGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn star_inlist(mass: f64, max_model: u32) -> String {
    format!(
        "&star_job\n/\n\
         &kap\n  Zbase = 0.02d0\n/\n\
         &controls\n  initial_mass = {mass:.1}d0\n  \
         max_model_number = {max_model}\n  photo_interval = -1\n/\n"
    )
}

#[test]
fn single_stage_reports_counters_of_its_model_at_stage_end() {
    let tmp = TempCaseGuard::new("single");
    let inlist_path = tmp.root.join("inlist");
    fs::write(&inlist_path, star_inlist(1.0, 3)).expect("write inlist");
    let bundle = InlistBundle::from_file(&inlist_path).expect("parse inlist");
    let mut extras = DefaultStarExtras;
    let mut model =
        init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("init model");
    let rep = run_inlist_stage(&mut model, &bundle, &mut extras, None)
        .expect("run stage");
    assert_eq!(rep.termination_code, "max_model_number");
    assert_eq!(rep.counters, Some(StageCounters::of_model(&model)));
    let c = rep.counters.expect("stage counters");
    assert_eq!(c.num_retries, model.num_retries);
    assert!(c.total_num_solver_iterations > 0);
    assert!(c.total_num_solver_calls.is_some_and(|n| n > 0));
}

#[test]
fn two_star_run_reports_counters_for_finished_and_force_stopped_star() {
    let tmp = TempCaseGuard::new("two_star");
    fs::write(tmp.root.join("rn"), "#!/usr/bin/env bash\ndo_one\n")
        .expect("write rn");
    // `stop_when_1st_finishes` defaults to `.true.`: star 1 ends normally at
    // model 3 and the loop stops star 2 before its `max_model_number`.
    fs::write(
        tmp.root.join("inlist_multi_stars_job"),
        "&multi_stars_job\n  num_stars = 2\n  \
         inlist_names(1) = 'inlist_star1'\n  \
         inlist_names(2) = 'inlist_star2'\n/\n",
    )
    .expect("write inlist_multi_stars_job");
    fs::write(tmp.root.join("inlist_star1"), star_inlist(1.0, 3))
        .expect("write inlist_star1");
    fs::write(tmp.root.join("inlist_star2"), star_inlist(1.0, 50))
        .expect("write inlist_star2");

    let rep = run_test_suite_case_with_extras(
        &tmp.root,
        true,
        None,
        false,
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        &mut DefaultStarExtras,
    )
    .expect("two-star case runs");
    assert_eq!(rep.stages.len(), 2);
    assert_eq!(rep.stages[0].termination_code, "max_model_number");
    assert_eq!(rep.stages[1].termination_code, "forced_stop");
    for st in &rep.stages {
        let c = st.counters.expect("each star reports its counters");
        assert!(c.total_num_solver_iterations > 0, "{}", st.inlist_name);
        assert!(c.total_num_solver_calls.is_some());
    }
    // The stars alternate youngest-first, so the stopped star has taken
    // the steps of star 1 or one fewer.
    let steps: Vec<usize> = rep.stages.iter().map(|s| s.steps_taken).collect();
    assert!(
        steps[1] + 1 >= steps[0] && steps[1] <= steps[0],
        "{steps:?}"
    );
}
