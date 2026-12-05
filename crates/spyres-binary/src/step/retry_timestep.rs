// SPDX-License-Identifier: GPL-3.0-or-later
//! Outer retry preparation, stopping limits, and coupled binary timestep
//! selection (`binary/private/binary_timestep.f90:33-322`,
//! `run_binary_support.f90:523-625`).

use spyres_const::SECYER;
use spyres_star::inlist::runner::DefaultStarExtras;
use spyres_star::{
    do_check_limits, star_finalize_terminated_step,
    star_pick_next_timestep_after_step, LimitCheckOutcome, StarError,
    StarModel, StarPickTimestepOutcome, StarStepConverged,
};

use crate::step::timestep::{
    binary_dt_why_str, binary_pick_next_timestep, check_binary_hard_limits,
    BinaryTimestepControls, B_TLIM_COMP,
};
use crate::step::trial::TrialDecision;
use crate::system::snapshot::BinaryStepSnapshot;
use crate::system::system::{BinaryCompanion, BinarySystem};

pub(crate) enum StarTimestepsResult {
    KeepGoing,
    Retry { is_dmdot_hard: bool },
}

impl BinarySystem {
    pub(crate) fn advance_redo_counters_and_check_limit(
        &self,
        redo_cnts: &mut [usize; 2],
        skip_accretor: bool,
        target_model: usize,
    ) -> Result<(), StarError> {
        // `star/private/evolve.f90:2160-2168`: enforce per-step `redo_limit`
        // across active stars unless `skip_accretor` bypasses `s_accretor`.
        redo_cnts[0] += 1;
        let d_lim = self.donor.controls.ts_stop.redo_limit;
        if d_lim > 0 && redo_cnts[0] > d_lim {
            return Err(StarError::Terminated {
                model_number: target_model,
                reason: String::from("redo_limit"),
            });
        }
        if !skip_accretor {
            if let BinaryCompanion::Star(ref s2) = self.companion {
                redo_cnts[1] += 1;
                let a_lim = s2.controls.ts_stop.redo_limit;
                if a_lim > 0 && redo_cnts[1] > a_lim {
                    return Err(StarError::Terminated {
                        model_number: target_model,
                        reason: String::from("redo_limit"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Executes upstream `star_prepare_to_retry` + `binary_prepare_to_retry`
    /// (`binary/private/run_binary_support.f90:604-615`,
    /// `star/private/evolve.f90:2176-2277`), advancing `step_retry_cnt` and
    /// `num_retries`, enforcing `retry_limit`, `min_timestep_limit` (before
    /// `set_star_timesteps` applies `dt_reduction_factor_for_j`), and
    /// `max_number_retries`, updating `model_number_for_last_retry` and
    /// `timestep_hold`, and clearing `first_try`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_outer_retry(
        &mut self,
        cur_dt: f64,
        explicit_next_dt: Option<f64>,
        retry_factor_base: f64,
        dt_floor: f64,
        outer_retry: &mut usize,
        first_try: &mut bool,
        retry_holds: &mut [(Option<usize>, usize); 2],
        star_target_mods: [usize; 2],
        target_model: usize,
        pre_step_snap: &BinaryStepSnapshot,
        cause: Option<StarError>,
    ) -> Result<f64, StarError> {
        let next_retries = *outer_retry + 1;
        self.donor.step_retry_cnt = next_retries;
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            s2.step_retry_cnt = next_retries;
        }

        // `star/private/evolve.f90:2213-2218`: check per-step `retry_limit`.
        let donor_retry_limit = self.donor.controls.ts_stop.retry_limit;
        let acc_retry_limit = match &self.companion {
            BinaryCompanion::PointMass { .. } => 0,
            BinaryCompanion::Star(s2) => s2.controls.ts_stop.retry_limit,
        };
        let hit_retry_limit = (donor_retry_limit > 0
            && next_retries > donor_retry_limit)
            || (acc_retry_limit > 0 && next_retries > acc_retry_limit);
        if hit_retry_limit {
            self.restore_snapshot(pre_step_snap)?;
            self.apply_retry_holds(retry_holds);
            if let Some(err) = cause {
                return Err(err);
            }
            let lim =
                if donor_retry_limit > 0 && next_retries > donor_retry_limit {
                    donor_retry_limit
                } else {
                    acc_retry_limit
                };
            return Err(StarError::ConvergenceFailure(format!(
                "BinarySystem::try_step exceeded retry_limit ({lim})"
            )));
        }

        // `evolve.f90:2222-2248`: check `min_timestep_limit` on `retry_factor`
        // BEFORE `set_star_timesteps` applies `dt_reduction_factor_for_j`
        // (`binary_timestep.f90:86-95`).
        let mut next_dt = if let Some(dt_cut) = explicit_next_dt {
            self.have_to_reduce_timestep_due_to_j = false;
            dt_cut
        } else {
            cur_dt * retry_factor_base
        };

        // `star/private/evolve.f90:2240-2248`: check `min_timestep_limit`.
        if !next_dt.is_finite()
            || next_dt <= 0.0
            || (dt_floor > 0.0 && next_dt <= dt_floor)
        {
            self.restore_snapshot(pre_step_snap)?;
            self.apply_retry_holds(retry_holds);
            return Err(StarError::ConvergenceFailure(format!(
                "BinarySystem::try_step exhausted outer timestep retries (retry {next_retries}, next_dt={next_dt:.3e} s, min_timestep_limit={dt_floor:.3e} s)"
            )));
        }

        // `star/private/evolve.f90:2250-2255`: cap `next_dt` by `max_timestep`.
        let cap_star_max_dt = |s: &mut StarModel, dt_val: &mut f64| {
            if s.controls.max_years_for_timestep > 0.0 {
                s.controls.ts_stop.max_timestep =
                    SECYER * s.controls.max_years_for_timestep;
            }
            if s.controls.ts_stop.max_timestep > 0.0
                && *dt_val > s.controls.ts_stop.max_timestep
            {
                *dt_val = s.controls.ts_stop.max_timestep;
            }
        };
        cap_star_max_dt(&mut self.donor, &mut next_dt);
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            cap_star_max_dt(s2, &mut next_dt);
        }

        // `star/private/evolve.f90:2259-2266`: increment `num_retries` and
        // enforce `max_number_retries` (`relax_max_number_retries` if relaxing).
        self.counters.num_retries += 1;
        let bump_and_check_max_retries = |s: &mut StarModel| -> bool {
            s.num_retries += 1;
            let max_num = if s.aux.doing_relax {
                s.controls.relax_max_number_retries
            } else {
                s.controls.max_number_retries
            };
            usize::try_from(max_num).is_ok_and(|lim| s.num_retries > lim)
        };
        let mut exceeded_max_retries =
            bump_and_check_max_retries(&mut self.donor);
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            exceeded_max_retries |= bump_and_check_max_retries(s2);
        }
        if exceeded_max_retries {
            self.restore_snapshot(pre_step_snap)?;
            self.apply_retry_holds(retry_holds);
            return Err(StarError::Terminated {
                model_number: target_model,
                reason: String::from("max_number_retries"),
            });
        }

        // `star/private/evolve.f90:2268-2275`: update retry hold metadata on
        // each evolved star so subsequent attempts on `target_mod` engage retry
        // line search (`min_corr_coeff = 0.01`) and `timestep_hold`.
        let d_idx = (self.donor_i - 1).min(1);
        let update_hold = |s: &mut StarModel, star_target: usize| {
            s.aux.step_hist.model_number_for_last_retry = Some(star_target);
            let hold_span = if s.why_tlim_neg_x {
                s.controls
                    .ts_stop
                    .retry_hold
                    .max(s.controls.ts_stop.neg_mass_fraction_hold)
            } else {
                s.controls.ts_stop.retry_hold
            };
            s.aux.step_hist.timestep_hold = star_target + hold_span;
        };
        update_hold(&mut self.donor, star_target_mods[d_idx]);
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            update_hold(s2, star_target_mods[1 - d_idx]);
        }
        self.record_retry_holds(retry_holds);

        *outer_retry = next_retries;
        *first_try = false;
        Ok(next_dt)
    }

    pub(crate) fn pick_star_next_timesteps(
        &mut self,
        donor_conv: &StarStepConverged,
        acc_conv: Option<&StarStepConverged>,
        outer_retry: usize,
    ) -> Result<StarTimestepsResult, StarError> {
        let mut star_extras = DefaultStarExtras;
        match star_pick_next_timestep_after_step(
            &mut self.donor,
            donor_conv,
            outer_retry,
            &mut star_extras,
        )? {
            StarPickTimestepOutcome::KeepGoing(_) => {}
            StarPickTimestepOutcome::Retry { reason, .. } => {
                return Ok(StarTimestepsResult::Retry {
                    is_dmdot_hard: reason == "delta_mdot_hard_limit",
                });
            }
        }
        if let (BinaryCompanion::Star(ref mut s2), Some(conv_a)) =
            (&mut self.companion, acc_conv)
        {
            match star_pick_next_timestep_after_step(
                s2,
                conv_a,
                outer_retry,
                &mut star_extras,
            )? {
                StarPickTimestepOutcome::KeepGoing(_) => {}
                StarPickTimestepOutcome::Retry { reason, .. } => {
                    return Ok(StarTimestepsResult::Retry {
                        is_dmdot_hard: reason == "delta_mdot_hard_limit",
                    });
                }
            }
        }
        Ok(StarTimestepsResult::KeepGoing)
    }

    pub(crate) fn finalize_terminated_star_steps(
        &mut self,
        donor_conv: &StarStepConverged,
        acc_conv: Option<&StarStepConverged>,
        outer_retry: usize,
    ) {
        let _ = star_finalize_terminated_step(
            &mut self.donor,
            donor_conv,
            outer_retry,
        );
        if let (BinaryCompanion::Star(ref mut s2), Some(conv_a)) =
            (&mut self.companion, acc_conv)
        {
            let _ = star_finalize_terminated_step(s2, conv_a, outer_retry);
        }
    }

    /// Runs `binary_pick_next_timestep` (`binary/private/binary_timestep.f90:99-322`)
    /// at its place in the step loop: after `extras_binary_check_model` and
    /// before `star_pick_next_timestep`, on `keep_going` or `redo`
    /// (`run_binary_support.f90:540-544`).
    ///
    /// A violated hard limit returns `retry` before anything else changes
    /// (`binary_timestep.f90:166-262`; `fj_hard` also sets
    /// `have_to_reduce_timestep_due_to_j`). Otherwise the function stores
    /// the softened `max_timestep` and `dt_why_reason`, which a later redo or
    /// retry restores (`binary_set_current_to_old`, `binary_evolve.f90:613,
    /// 635`), and sets the stars' `varcontrol_target` and clears
    /// `ignore_hard_limits_this_step`, which neither restores
    /// (`binary_timestep.f90:287-319`).
    pub(crate) fn pick_binary_timestep(
        &mut self,
        ts_ctrl: &BinaryTimestepControls,
    ) -> Result<TrialDecision, StarError> {
        // `b% ignore_hard_limits_this_step` and `b% max_timestep` are read
        // when the function runs, so a `set_*` call made by
        // `extras_binary_check_model` in this trial counts.
        let ctrl = BinaryTimestepControls {
            ignore_hard_limits_this_step: self.ignore_hard_limits_this_step,
            max_timestep_sec: self.max_timestep_sec,
            ..ts_ctrl.clone()
        };
        if let Some(viol) = check_binary_hard_limits(
            &ctrl,
            self.controls.fm_hard,
            self.controls.fr_hard,
            self.controls.fj_hard,
            self.controls.fa_hard,
            self.controls.fe_hard,
            self.controls.fdm_hard,
        ) {
            self.counters.num_hard_limit_retries += 1;
            if viol.reduces_timestep_due_to_j() {
                self.have_to_reduce_timestep_due_to_j = true;
            }
            return Ok(TrialDecision::Retry);
        }
        let (max_dt, reason) = binary_pick_next_timestep(&ctrl)?;
        self.dt_why_reason = reason;
        self.max_timestep_sec = max_dt;
        self.update_stage_varcontrol()?;
        self.ignore_hard_limits_this_step = false;
        Ok(TrialDecision::KeepGoing)
    }

    /// `set_star_timesteps` (`binary/private/binary_timestep.f90:33-97`) at the
    /// start of every `step_loop` try (`run_binary_support.f90:410`): caps
    /// evolved stars' `dt_next` at the binary limit, records
    /// `dt_why_str_binary` (`dt_why_str(Tlim_binary)`), sets `why_tlim` /
    /// `why_tlim_neg_x`, and applies `dt_reduction_factor_for_j` when flagged.
    pub(crate) fn set_star_timesteps(&mut self) {
        let mut dt_min = 1.0e99_f64;
        if self.donor.dt_next < dt_min {
            dt_min = self.donor.dt_next;
        }
        if let BinaryCompanion::Star(ref s2) = self.companion {
            if s2.dt_next < dt_min {
                dt_min = s2.dt_next;
            }
        }
        if self.max_timestep_sec <= dt_min {
            dt_min = self.max_timestep_sec;
        } else {
            self.dt_why_reason = B_TLIM_COMP;
        }
        self.dt_why_str_binary =
            String::from(binary_dt_why_str(self.dt_why_reason));
        let cap = |s: &mut StarModel| {
            if s.dt_next > dt_min {
                s.dt_next = dt_min;
                s.why_tlim = spyres_star::TLIM_BINARY;
                s.why_tlim_neg_x = false;
            }
        };
        cap(&mut self.donor);
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            cap(s2);
        }
        // `binary_timestep.f90:86-95`: apply J-reduction after retry setup.
        if self.have_to_reduce_timestep_due_to_j {
            let fac = self.controls.dt_reduction_factor_for_j;
            self.donor.dt *= fac;
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                s2.dt *= fac;
            }
            self.have_to_reduce_timestep_due_to_j = false;
        }
    }

    /// Evaluates `star_check_model` (`do_check_limits`) on the donor and, if
    /// still `keep_going`, on the companion star, propagating `Terminate`,
    /// `Retry`, `Redo` (with halved `dt_new` and `redo_limit`), and fatal
    /// errors verbatim (`binary/private/run_binary_support.f90:523-535`).
    ///
    /// `stale_s_star` is set to the upstream star (1 or 2) that the driver's
    /// `s` points to after that loop (#842). Upstream checks star 1 first and
    /// calls `star_ptr` (`:531`) only while `result == keep_going`, so `s`
    /// stays on star 1 when its check fails and moves to star 2 otherwise.
    /// When star 2 is the donor and its check fails, star 1 is not checked
    /// here, and `s` is taken to be star 2, its value when star 1 passes
    /// (the check-order departure, #850).
    ///
    /// History/profile report-flag latching across binary `Redo`/`Retry`
    /// tries (`star_check_model` calling `do_one_check_model` at
    /// `run_binary_support.f90:533`) is deferred separately under `#1048`.
    pub(crate) fn eval_star_stopping_limits(
        &mut self,
        star_was_first_model: [bool; 2],
        stale_s_star: &mut usize,
    ) -> Result<(TrialDecision, Option<f64>, Option<usize>), StarError> {
        let donor_i = self.donor_i;
        let donor_first = star_was_first_model[donor_i - 1];
        *stale_s_star = donor_i;
        match do_check_limits(&mut self.donor, None, donor_first)? {
            LimitCheckOutcome::KeepGoing => {}
            LimitCheckOutcome::Terminate { code, .. } => {
                self.donor.aux.step_hist.termination_code = Some(code.clone());
                return Ok((TrialDecision::Terminate(code), None, None));
            }
            LimitCheckOutcome::Retry { .. } => {
                return Ok((TrialDecision::Retry, None, None));
            }
            LimitCheckOutcome::Redo { dt_new, .. } => {
                let lim = self.donor.controls.ts_stop.redo_limit;
                return Ok((TrialDecision::Redo, Some(dt_new), Some(lim)));
            }
        }
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            let acc_i = 3 - donor_i;
            let acc_first = star_was_first_model[acc_i - 1];
            *stale_s_star = acc_i;
            match do_check_limits(s2, None, acc_first)? {
                LimitCheckOutcome::KeepGoing => {}
                LimitCheckOutcome::Terminate { code, .. } => {
                    s2.aux.step_hist.termination_code = Some(code.clone());
                    return Ok((TrialDecision::Terminate(code), None, None));
                }
                LimitCheckOutcome::Retry { .. } => {
                    return Ok((TrialDecision::Retry, None, None));
                }
                LimitCheckOutcome::Redo { dt_new, .. } => {
                    let lim = s2.controls.ts_stop.redo_limit;
                    return Ok((TrialDecision::Redo, Some(dt_new), Some(lim)));
                }
            }
            *stale_s_star = 2;
        }
        Ok((TrialDecision::KeepGoing, None, None))
    }

    /// Upstream star (1 or 2) that the driver's per-star loops leave `s` on:
    /// star 1 when star 2 is the point mass, else star 2
    /// (`run_binary_support.f90:365-373, 546-558`).
    pub(crate) fn star_loop_last_star(&self) -> usize {
        if self.point_mass_i == 2 {
            1
        } else {
            2
        }
    }

    /// `was_in_implicit_wind_limit` of upstream star `idx` (1 or 2); `false`
    /// for a point mass.
    pub(crate) fn star_was_in_implicit_wind_limit(&self, idx: usize) -> bool {
        self.star_ref(idx)
            .is_some_and(|s| s.aux.step_hist.was_in_implicit_wind_limit)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::inlist::controls::BinaryInlistControls;
    use crate::step::timestep::B_TLIM_ROCHE;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    #[test]
    fn test_eval_star_stopping_limits_propagates_redo_retry_terminate_and_err()
    {
        let mut donor = load_zams_model(
            StarControls {
                initial_mass: 1.5,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1.5 Msun donor");
        spyres_star::io::report::set_phot_info(&mut donor);
        donor.dt = 1.0e3 * SECYER;
        donor.dt_next = donor.dt;
        let bctrl = BinaryInlistControls {
            m1_msun: 1.5,
            m2_msun: 1.0,
            initial_period_in_days: 5.0,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        let mut sys = BinarySystem::from_controls_point_mass(donor, bctrl)
            .expect("detached binary");

        // 1. KeepGoing; with star 2 a point mass, upstream `s` is star 1.
        let mut s_star = 0_usize;
        let (dec, dt_opt, _) = sys
            .eval_star_stopping_limits([false, false], &mut s_star)
            .expect("default keep_going");
        assert_eq!(dec, TrialDecision::KeepGoing);
        assert!(dt_opt.is_none());
        assert_eq!(s_star, 1);

        // 2. Redo (target-hitting `when_to_stop_atol` on `max_age`)
        sys.donor.star_age = 100.0;
        sys.donor.controls.max_age = 50.0;
        sys.donor.controls.ts_stop.when_to_stop_atol = 1.0;
        sys.donor.controls.ts_stop.when_to_stop_rtol = 0.0;
        let (dec_redo, dt_redo, _) = sys
            .eval_star_stopping_limits([false, false], &mut s_star)
            .expect("target redo");
        assert_eq!(dec_redo, TrialDecision::Redo);
        assert_eq!(dt_redo, Some(0.5 * sys.donor.dt));

        // 3. Terminate (within tolerance)
        sys.donor.controls.ts_stop.when_to_stop_atol = 100.0;
        let (dec_term, dt_term, _) = sys
            .eval_star_stopping_limits([false, false], &mut s_star)
            .expect("target terminate");
        assert_eq!(dec_term, TrialDecision::Terminate(String::from("max_age")));
        assert!(dt_term.is_none());
        sys.donor.controls.max_age = -1.0;

        // 4. Retry (`retry_for_v_above_clight`)
        sys.donor.controls.v_flag = true;
        sys.donor.controls.ts_stop.retry_for_v_above_clight = true;
        sys.donor.v[0] = 1.1 * spyres_const::CLIGHT;
        let (dec_retry, _, _) = sys
            .eval_star_stopping_limits([false, false], &mut s_star)
            .expect("v > c retry");
        assert_eq!(dec_retry, TrialDecision::Retry);
        sys.donor.v[0] = 0.0;
        sys.donor.controls.v_flag = false;

        // 5. Fatal Err (`#264` `peak_burn_vconv_div_cs > 0.75 * limit`)
        let k_pk = sys.donor.nz - 2;
        sys.donor.eps_nuc.fill(0.0);
        sys.donor.eps_nuc[k_pk] = 1.0e10;
        sys.donor.conv_vel[k_pk] = 0.8 * sys.donor.csound[k_pk];
        sys.donor.controls.ts_stop.peak_burn_vconv_div_cs_limit = 1.0;
        let err = sys
            .eval_star_stopping_limits([false, false], &mut s_star)
            .expect_err("#264 fatal error must propagate");
        assert!(matches!(err, StarError::InvalidInput(_)));
    }

    pub(crate) fn point_mass_test_system(max_tries: i64) -> BinarySystem {
        let mut donor = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1.0 Msun ZAMS");
        spyres_star::io::report::set_phot_info(&mut donor);
        let bctrl = BinaryInlistControls {
            m1_msun: 1.0,
            m2_msun: 0.8,
            initial_period_in_days: 5.0,
            max_tries_to_achieve: max_tries,
            terminate_if_initial_overflow: false,
            varcontrol_ms: 3.0e-3,
            ..BinaryInlistControls::default()
        };
        BinarySystem::from_controls_point_mass(donor, bctrl)
            .expect("detached point-mass binary")
    }

    #[test]
    fn test_binary_pick_sets_max_timestep_varcontrol_and_clears_ignore_flag() {
        let mut sys = point_mass_test_system(0);
        sys.ignore_hard_limits_this_step = true;
        let vc0 = sys.donor.controls.varcontrol_target;
        assert!((vc0 - 3.0e-3).abs() > 0.0, "inlist value differs");
        let ctrl = BinaryTimestepControls {
            max_timestep_sec: 10.0 * SECYER,
            ignore_hard_limits_this_step: true,
            ..BinaryTimestepControls::default()
        };
        sys.max_timestep_sec = ctrl.max_timestep_sec;
        let want = binary_pick_next_timestep(&ctrl).expect("finite limits");
        let dec = sys.pick_binary_timestep(&ctrl).expect("pick");
        assert_eq!(dec, TrialDecision::KeepGoing);
        assert_eq!(sys.max_timestep_sec.to_bits(), want.0.to_bits());
        assert_eq!(sys.dt_why_reason, want.1);
        // `binary_timestep.f90:306-309`: detached, donor on the main sequence.
        assert_eq!(sys.donor.controls.varcontrol_target, 3.0e-3);
        assert!(!sys.ignore_hard_limits_this_step);
    }

    #[test]
    fn test_binary_pick_hard_limit_returns_retry_before_any_state_change() {
        let mut sys = point_mass_test_system(0);
        sys.controls.fj_hard = 0.01;
        sys.ignore_hard_limits_this_step = false;
        sys.max_timestep_sec = 7.0;
        let vc0 = sys.donor.controls.varcontrol_target;
        let ctrl = BinaryTimestepControls {
            angular_momentum_j: 0.9e52,
            angular_momentum_j_old: 1.0e52,
            fj: 0.001,
            ..BinaryTimestepControls::default()
        };
        let dec = sys.pick_binary_timestep(&ctrl).expect("pick");
        assert_eq!(dec, TrialDecision::Retry);
        assert!(sys.have_to_reduce_timestep_due_to_j);
        assert_eq!(sys.max_timestep_sec, 7.0);
        assert_eq!(sys.donor.controls.varcontrol_target, vc0);
        assert_eq!(sys.counters.num_hard_limit_retries, 1);
    }

    #[test]
    fn test_set_star_timesteps_caps_dt_next_and_marks_tlim_binary() {
        let mut sys = point_mass_test_system(0);
        sys.donor.dt_next = 100.0;
        sys.donor.why_tlim_neg_x = true;
        sys.max_timestep_sec = 40.0;
        sys.dt_why_reason = B_TLIM_ROCHE;
        sys.set_star_timesteps();
        assert_eq!(sys.donor.dt_next, 40.0);
        assert!(!sys.donor.why_tlim_neg_x);
        assert_eq!(sys.dt_why_reason, B_TLIM_ROCHE);

        sys.donor.why_tlim_neg_x = true;
        sys.max_timestep_sec = 50.0;
        sys.set_star_timesteps();
        assert_eq!(sys.donor.dt_next, 40.0);
        assert!(sys.donor.why_tlim_neg_x);
        assert_eq!(sys.dt_why_reason, B_TLIM_COMP);
    }
}
