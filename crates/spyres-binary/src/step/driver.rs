// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled `BinarySystem::step` / `BinarySystem::try_step` explicit and
//! implicit RLOF trial loop (`binary/private/run_binary_support.f90:385-660`).

use spyres_star::state::star_utils::set_rho_to_dm_div_dv_for_new_step;
use spyres_star::{remesh_star_before_step, StarError};

use crate::inlist::controls::ensure_no_unported_binary_driver_controls;
use crate::physics::mdot_implicit::{
    ImplicitMdotSolver, ImplicitStepAction, RloIterReportContext,
};
use crate::step::extras::{
    BinaryExtras, BinaryExtrasAction, DefaultBinaryExtras,
};
use crate::step::retry_timestep::StarTimestepsResult;
use crate::step::timestep::B_TLIM_COMP;
use crate::step::trial::{
    combine_worst_result, SavedAccretorTrial, SingleTrialOutcome, TrialDecision,
};
use crate::system::rlof::{
    blend_explicit_mdot, eval_scheme_explicit_mdot_with_steps,
};
use crate::system::star_attempt::sync_vars_for_new_step_star;
use crate::system::system::{BinaryCompanion, BinarySystem};

fn is_binary_trial_retriable(err: &StarError) -> bool {
    err.is_retriable()
}

fn emit_outer_retry_trace(
    sys: &BinarySystem,
    outer_retry: usize,
    dt_try: f64,
    implicit_mode: bool,
) {
    let mut jl =
        spyres_star::io::step_trace::JsonLine::new("binary_outer_retry");
    jl.field_usize("model", sys.model_number + 1);
    jl.field_usize("outer_retry", outer_retry);
    jl.field_f64("dt_try", dt_try);
    jl.field_bool("implicit", implicit_mode);
    jl.field_usize("donor_i", sys.donor_i);
    jl.field_f64("mtransfer", sys.mtransfer_rate);
    jl.field_f64("gap_d", sys.rl_relative_gap[0]);
    jl.field_f64("gap_a", sys.rl_relative_gap[1]);
    jl.emit();
}

fn emit_dt_cut_trace(
    model: usize,
    outer_retry: usize,
    try_idx: usize,
    dt_try: f64,
    next_dt: f64,
) {
    let mut jl = spyres_star::io::step_trace::JsonLine::new("binary_dt_cut");
    jl.field_usize("model", model);
    jl.field_usize("outer_retry", outer_retry);
    jl.field_usize("try_idx", try_idx);
    jl.field_f64("dt_try", dt_try);
    jl.field_f64("dt_next", next_dt);
    jl.emit();
}

#[allow(clippy::too_many_arguments)]
fn emit_implicit_trial_trace(
    model: usize,
    outer_retry: usize,
    try_idx: usize,
    trial_mdot: f64,
    dt_used: Option<f64>,
    m_exp: Option<f64>,
    outcome: &str,
    detail: Option<&str>,
) {
    let mut jl =
        spyres_star::io::step_trace::JsonLine::new("binary_implicit_trial");
    jl.field_usize("model", model);
    jl.field_usize("outer_retry", outer_retry);
    jl.field_usize("try_idx", try_idx);
    jl.field_f64("trial_mdot", trial_mdot);
    if let Some(dt) = dt_used {
        jl.field_f64("dt_used", dt);
    }
    if let Some(me) = m_exp {
        jl.field_f64("m_exp", me);
    }
    jl.field_str("outcome", outcome);
    if let Some(det) = detail {
        jl.field_str("detail", det);
    }
    jl.emit();
}

fn emit_hard_limit_retry_trace(
    model: usize,
    outer_retry: usize,
    dt_used: f64,
    next_dt: f64,
    dmdot_hard: bool,
) {
    let mut jl =
        spyres_star::io::step_trace::JsonLine::new("binary_hard_limit_retry");
    jl.field_usize("model", model);
    jl.field_usize("outer_retry", outer_retry);
    jl.field_f64("dt_used", dt_used);
    jl.field_f64("dt_next", next_dt);
    jl.field_bool("dmdot_hard", dmdot_hard);
    jl.emit();
}

impl BinarySystem {
    /// Advances the coupled binary system by one timestep `dt` (s) using [`DefaultBinaryExtras`].
    pub fn step(&mut self, dt: f64) -> (f64, i32) {
        self.step_with_extras(dt, &mut DefaultBinaryExtras)
    }

    /// Advances the coupled binary system by one timestep `dt` (s) with custom [`BinaryExtras`].
    pub fn step_with_extras(
        &mut self,
        dt: f64,
        extras: &mut dyn BinaryExtras,
    ) -> (f64, i32) {
        self.try_step_with_extras(dt, extras)
            .unwrap_or((0.5 * dt.max(1.0), B_TLIM_COMP))
    }

    /// Advances the coupled binary system by one timestep `dt` (s) using [`DefaultBinaryExtras`],
    /// returning `(next_dt_sec, limit_reason)` or [`StarError`] on unrecoverable solver failure.
    pub fn try_step(&mut self, dt: f64) -> Result<(f64, i32), StarError> {
        self.try_step_with_extras(dt, &mut DefaultBinaryExtras)
    }

    /// Advances the coupled binary system by one timestep `dt` (s) with custom [`BinaryExtras`],
    /// returning `(next_dt_sec, limit_reason)` or [`StarError`] on unrecoverable solver failure.
    pub fn try_step_with_extras(
        &mut self,
        dt: f64,
        extras: &mut dyn BinaryExtras,
    ) -> Result<(f64, i32), StarError> {
        ensure_no_unported_binary_driver_controls(
            &self.controls,
            self.ce_flag,
        )?;
        self.controls.mass_transfer_alpha = self.mass_transfer_alpha;
        self.controls.mass_transfer_beta = self.mass_transfer_beta;
        self.controls.mass_transfer_delta = self.mass_transfer_delta;
        self.controls.mass_transfer_gamma = self.mass_transfer_gamma;
        if !self.use_implicit_rlof && self.controls.max_tries_to_achieve > 0 {
            self.controls.max_tries_to_achieve = 0;
        }
        self.last_termination_reason = None;
        self.donor_started_implicit_wind = false;
        self.have_to_reduce_timestep_due_to_j = false;
        self.maybe_switch_donor_at_step_start()?;

        self.donor.step_retry_cnt = 0;
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            s2.step_retry_cnt = 0;
        }
        let mut star_target_mods = [0_usize; 2];
        let d_idx_init = (self.donor_i - 1).min(1);
        star_target_mods[d_idx_init] = self.donor.model_number + 1;
        if let BinaryCompanion::Star(ref s2) = self.companion {
            star_target_mods[1 - d_idx_init] = s2.model_number + 1;
        }
        let pre_step_snap = self.capture_snapshot();
        let mut retry_holds = [(None, 0_usize); 2];
        let s2_min = match &self.companion {
            BinaryCompanion::PointMass { .. } => 0.0,
            BinaryCompanion::Star(s2) => s2.controls.min_timestep_limit,
        };
        let dt_floor =
            self.donor.controls.min_timestep_limit.max(s2_min).max(0.0);
        let retry_factor_base =
            self.donor.controls.ts_stop.timestep_factor_for_retries;
        if !(retry_factor_base.is_finite()
            && retry_factor_base > 0.0
            && retry_factor_base < 1.0)
        {
            return Err(StarError::InvalidInput(format!(
                "timestep_factor_for_retries must be in (0, 1), got {retry_factor_base}"
            )));
        }

        let check_cut_dt =
            |dt_cut: f64, cur_dt: f64| -> Result<f64, StarError> {
                if !dt_cut.is_finite() || dt_cut <= 0.0 {
                    return Err(StarError::ConvergenceFailure(format!(
                        "CutDt produced non-positive dt ({dt_cut:.3e} s)"
                    )));
                }
                if dt_floor > 0.0 && dt_cut < dt_floor {
                    return Err(StarError::ConvergenceFailure(format!(
                    "CutDt hit dt_floor ({dt_cut:.3e} s < {dt_floor:.3e} s)"
                )));
                }
                let next_dt = dt_cut.max(dt_floor);
                if next_dt >= 0.999_999 * cur_dt {
                    return Err(StarError::ConvergenceFailure(format!(
                    "CutDt stalled at dt ({next_dt:.3e} s >= {cur_dt:.3e} s)"
                )));
                }
                Ok(next_dt)
            };

        let mut dt_try = dt.min(self.max_timestep_sec);
        if dt_try <= 0.0 || (dt_floor > 0.0 && dt_try < dt_floor) {
            return Err(StarError::ConvergenceFailure(format!(
                "initial binary dt ({dt_try:.3e} s) is non-positive or below min_timestep_limit ({dt_floor:.3e} s)"
            )));
        }

        let implicit_mode = !self.ignore_rlof_flag
            && self.controls.max_tries_to_achieve > 0
            && self.controls.implicit_scheme_tolerance > 0.0;
        let max_tries =
            usize::try_from(self.controls.max_tries_to_achieve).unwrap_or(0);
        let target_model = pre_step_snap.model_number + 1;
        // Capture per-star pre-step `doing_first_model_of_run` in `[star_1, star_2]`
        // order before `finish_single_star_attempt` clears each star's flag
        // (`star/private/evolve.f90:2366`, `run_binary_support.f90:523-535`).
        let star_was_first_model = [
            self.star_ref(1).is_some_and(|s| s.doing_first_model_of_run),
            self.star_ref(2).is_some_and(|s| s.doing_first_model_of_run),
        ];
        let tracing = spyres_star::io::step_trace::enabled(target_model);
        let mut outer_retry = 0_usize;
        let mut first_try = true;
        let mut redo_cnts = [0_usize; 2];
        // Upstream star (1 or 2) that the driver's local `s` pointer
        // designates (#842). The implicit-wind accretor skip reads
        // `s% was_in_implicit_wind_limit` through it
        // (`run_binary_support.f90:444, 598`), and only `star_ptr` moves it:
        // the `before_step_loop` loop leaves it on the last star (`:365-373`),
        // the check-model loop moves it while `result == keep_going`
        // (`:522-535`), and the timestep loop leaves it on the last star
        // (`:546-558`). Redos and retries stay inside `step_loop`, so it
        // carries over between tries.
        let mut stale_s_star = self.star_loop_last_star();
        // Upstream remeshes once per step in `prepare_for_new_step`
        // (`star/private/evolve.f90:1882-1889`) before `new_generation`
        // stores the old model (`evolve.f90:1895`), and a retry or redo
        // restores that stored model with `set_current_to_old`
        // (`evolve.f90:401`). A retry therefore starts from the remeshed
        // model, never from the mesh of the previous step, unless
        // `restore_mesh_on_retry` is enabled (`evolve.f90:2192-2209`).
        let mut post_mesh_snap: Option<
            crate::system::snapshot::BinaryStepSnapshot,
        > = None;
        // `prepare_for_new_step` stores `prev_mesh_xh` right after the
        // `rho = dm/dV` reset and before the remesh (`evolve.f90:1854-1872`),
        // and `restore_mesh_on_retry` restores that model
        // (`evolve.f90:2192-2209`), so it carries the reset density.
        let mut pre_mesh_snap: Option<
            crate::system::snapshot::BinaryStepSnapshot,
        > = None;
        let restore_pre_mesh =
            (self.donor.controls.mix_wind.restore_mesh_on_retry
                && !self.donor.controls.rsp_flag)
                || matches!(
                    &self.companion,
                    BinaryCompanion::Star(s2)
                        if s2.controls.mix_wind.restore_mesh_on_retry
                            && !s2.controls.rsp_flag
                );
        loop {
            if outer_retry > 0 {
                let snap = if restore_pre_mesh {
                    pre_mesh_snap.as_ref().unwrap_or(&pre_step_snap)
                } else {
                    post_mesh_snap.as_ref().unwrap_or(&pre_step_snap)
                };
                self.restore_snapshot(snap)?;
                if restore_pre_mesh {
                    // Each star's `prepare_to_retry` runs `normalize_dqs` on
                    // the restored `prev_mesh_dq`, and `set_current_to_old`
                    // sets `q`, `m`, `dm` and `dm_bar` from it
                    // (`star/private/evolve.f90:2191-2208`,
                    // `evolve_support.f90:192-201`;
                    // `binary/private/run_binary_support.f90:612`).
                    if self.donor.controls.mix_wind.restore_mesh_on_retry
                        && !self.donor.controls.rsp_flag
                    {
                        spyres_star::evolve::evolve::restore_prev_mesh_dq_on_retry(
                            &mut self.donor,
                        )?;
                    }
                    if let BinaryCompanion::Star(ref mut s2) = self.companion {
                        if s2.controls.mix_wind.restore_mesh_on_retry
                            && !s2.controls.rsp_flag
                        {
                            spyres_star::evolve::evolve::restore_prev_mesh_dq_on_retry(
                                s2,
                            )?;
                        }
                    }
                    self.donor.aux.need_to_setvars = true;
                    sync_vars_for_new_step_star(&mut self.donor, false)?;
                    if let BinaryCompanion::Star(ref mut s2) = self.companion {
                        s2.aux.need_to_setvars = true;
                        sync_vars_for_new_step_star(s2, false)?;
                    }
                }
                self.apply_retry_holds(&retry_holds);
                // `evolve.f90:1939, 2176-2277`: `redo_cnt` persists across
                // retries in a step.
                self.donor.dt = dt_try;
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    s2.dt = dt_try;
                }
                // `run_binary_support.f90:410` + `binary_timestep.f90:86-95`.
                self.set_star_timesteps();
                dt_try = self.donor.dt;
                if !(dt_try.is_finite() && dt_try > 0.0) {
                    self.restore_snapshot(&pre_step_snap)?;
                    self.apply_retry_holds(&retry_holds);
                    return Err(StarError::Terminated {
                        model_number: target_model,
                        reason: String::from("dt_is_zero"),
                    });
                }
            } else {
                // `run_binary_support.f90:410`: call at top of initial try.
                self.set_star_timesteps();
            }
            if tracing {
                emit_outer_retry_trace(
                    self,
                    outer_retry,
                    dt_try,
                    implicit_mode,
                );
            }

            // Remesh once per step, before either branch (see `post_mesh_snap`).
            if outer_retry == 0 && redo_cnts[0] == 0 {
                // `evolve.f90:319, 1854-1857`: mark `need_to_setvars` at step
                // start and reset `rho = dm/dV` before the remesh.
                self.donor.aux.need_to_setvars = true;
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    s2.aux.need_to_setvars = true;
                }
                // `set_qs`, `set_m_and_dm`, `set_dm_bar` and the rotation
                // block of `do_step_part1` (`star/private/evolve.f90:335-353`)
                // precede `prepare_for_new_step` in each star's
                // `star_evolve_step_part1` call
                // (`binary/private/run_binary_support.f90:455-456`);
                // `star_evolve_step_part1` skips them on this first try and
                // runs them on every later one.
                spyres_star::evolve::evolve::do_step_part1_set_qs_m_and_dm(
                    &mut self.donor,
                );
                spyres_star::evolve::evolve::do_step_part1_rotation(
                    &mut self.donor,
                );
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    spyres_star::evolve::evolve::do_step_part1_set_qs_m_and_dm(
                        s2,
                    );
                    spyres_star::evolve::evolve::do_step_part1_rotation(s2);
                }
                let reset = set_rho_to_dm_div_dv_for_new_step(&mut self.donor)
                    .and_then(|()| match self.companion {
                        BinaryCompanion::Star(ref mut s2) => {
                            set_rho_to_dm_div_dv_for_new_step(s2)
                        }
                        BinaryCompanion::PointMass { .. } => Ok(()),
                    });
                if let Err(e) = reset {
                    self.restore_snapshot(&pre_step_snap)?;
                    return Err(e);
                }
                // Store mesh info for the ST time smoothing
                // (`star/private/evolve.f90:1859-1879`).
                spyres_star::rotation::mix_info::store_prev_mesh_st_info(
                    &mut self.donor,
                );
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    spyres_star::rotation::mix_info::store_prev_mesh_st_info(
                        s2,
                    );
                }
                if restore_pre_mesh {
                    pre_mesh_snap = Some(self.capture_snapshot());
                }
                self.refresh_tidal_deformation_hooks(false)?;
                let donor_dt_prev = self.donor.dt;
                if self.donor.controls.mesh_delta_coeff > 0.0 {
                    self.donor.aux.okay_to_set_mlt_vc = false;
                    let remesh_res =
                        remesh_star_before_step(&mut self.donor, donor_dt_prev);
                    if let Err(e) = remesh_res {
                        self.donor.aux.okay_to_set_mlt_vc = true;
                        return Err(e);
                    }
                }
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    let s2_dt_prev = s2.dt;
                    if s2.controls.mesh_delta_coeff > 0.0 {
                        s2.aux.okay_to_set_mlt_vc = false;
                        let remesh_res =
                            remesh_star_before_step(s2, s2_dt_prev);
                        if let Err(e) = remesh_res {
                            s2.aux.okay_to_set_mlt_vc = true;
                            return Err(e);
                        }
                    }
                }
                self.refresh_tidal_deformation_hooks(false)?;
                // `star/private/evolve.f90:1891`: set derived variables once
                // post-remesh before capturing `post_mesh_snap`, so
                // `prepare_coupled_mdots`, `try_idx >= 2`, and retries match
                // upstream's post-`set_vars` state (`#140`, `#160`).
                sync_vars_for_new_step_star(&mut self.donor, true)?;
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    sync_vars_for_new_step_star(s2, true)?;
                }
                post_mesh_snap = Some(self.capture_snapshot());
            }
            if !implicit_mode {
                let mut redo_idx = 0_usize;
                let mut explicit_trial_mdot = if self.ignore_rlof_flag {
                    0.0
                } else {
                    self.mtransfer_rate
                };
                loop {
                    if redo_idx > 0 {
                        // `binary/private/binary_evolve.f90:596, 616-617`:
                        // `binary_set_current_to_old` restores
                        // `mtransfer_rate_old` and `change_factor_old` when
                        // `num_tries == 0`. Only `check_implicit_rlo`
                        // increments `num_tries` (`binary_mdot.f90:76`) and
                        // it is not called in explicit mode
                        // (`binary_evolve.f90:407-415`), so an explicit redo
                        // starts again from the old values.
                        self.restore_snapshot(
                            post_mesh_snap.as_ref().unwrap_or(&pre_step_snap),
                        )?;
                        self.apply_retry_holds(&retry_holds);
                        self.donor.dt = dt_try;
                        if let BinaryCompanion::Star(ref mut s2) =
                            self.companion
                        {
                            s2.dt = dt_try;
                        }
                        // `run_binary_support.f90:410`.
                        self.set_star_timesteps();
                        dt_try = self.donor.dt;
                        explicit_trial_mdot = if self.ignore_rlof_flag {
                            0.0
                        } else {
                            self.mtransfer_rate
                        };
                    }
                    let attempt_first_try = first_try && redo_idx == 0;
                    match self.run_single_trial(
                        explicit_trial_mdot,
                        dt_try,
                        attempt_first_try,
                        extras,
                        None,
                    ) {
                        Ok(SingleTrialOutcome::Completed {
                            dt_used,
                            ts_ctrl,
                            donor_conv,
                            acc_conv,
                            ..
                        }) => {
                            self.mtransfer_rate = if self.ignore_rlof_flag {
                                0.0
                            } else {
                                let m_exp =
                                    eval_scheme_explicit_mdot_with_steps(
                                        &self.controls.mdot_scheme,
                                        &self.donor,
                                        self.accretor_mass_g(),
                                        self.rl[0],
                                        self.separation,
                                        self.eccentricity,
                                        self.controls.anomaly_steps,
                                    )?;
                                blend_explicit_mdot(
                                    explicit_trial_mdot,
                                    m_exp,
                                    self.controls.cur_mdot_frac,
                                    self.controls.max_explicit_abs_mdot,
                                )
                            };
                            self.adjust_irradiation()?;

                            let mut star_redo_req: Option<(f64, usize)> = None;
                            let mut decision = if let Some(reason) =
                                self.eval_binary_overflow_termination()
                            {
                                TrialDecision::Terminate(reason)
                            } else {
                                let (star_dec, star_dt, star_lim) = match self
                                    .eval_star_stopping_limits(
                                        star_was_first_model,
                                        &mut stale_s_star,
                                    ) {
                                    Ok(v) => v,
                                    Err(e) => {
                                        self.restore_snapshot(&pre_step_snap)?;
                                        return Err(e);
                                    }
                                };
                                if let (Some(dt_new), Some(lim)) =
                                    (star_dt, star_lim)
                                {
                                    star_redo_req = Some((dt_new, lim));
                                }
                                star_dec
                            };

                            let extras_decision = match extras.check_model(self)
                            {
                                BinaryExtrasAction::KeepGoing => {
                                    TrialDecision::KeepGoing
                                }
                                BinaryExtrasAction::Redo => TrialDecision::Redo,
                                BinaryExtrasAction::Retry => {
                                    TrialDecision::Retry
                                }
                                BinaryExtrasAction::Terminate(r) => {
                                    TrialDecision::Terminate(r)
                                }
                                BinaryExtrasAction::Error(msg) => {
                                    self.restore_snapshot(&pre_step_snap)?;
                                    return Err(StarError::ConvergenceFailure(
                                        msg,
                                    ));
                                }
                            };
                            decision =
                                combine_worst_result(decision, extras_decision);

                            // `run_binary_support.f90:540-544`: the binary
                            // timestep runs first, on `keep_going` or `redo`,
                            // because `star_pick_next_timestep` needs it.
                            if matches!(
                                decision,
                                TrialDecision::KeepGoing | TrialDecision::Redo
                            ) {
                                match self.pick_binary_timestep(&ts_ctrl) {
                                    Ok(d) => {
                                        decision =
                                            combine_worst_result(decision, d);
                                    }
                                    Err(e) => {
                                        self.restore_snapshot(&pre_step_snap)?;
                                        return Err(e);
                                    }
                                }
                            }
                            let mut dmdot_hard = false;
                            if decision == TrialDecision::KeepGoing {
                                // `run_binary_support.f90:546-558`.
                                stale_s_star = self.star_loop_last_star();
                                match self.pick_star_next_timesteps(
                                    &donor_conv,
                                    acc_conv.as_ref(),
                                    outer_retry,
                                ) {
                                    Ok(StarTimestepsResult::KeepGoing) => {}
                                    Ok(StarTimestepsResult::Retry {
                                        is_dmdot_hard,
                                    }) => {
                                        if is_dmdot_hard {
                                            dmdot_hard = true;
                                            self.counters
                                                .num_hard_limit_retries += 1;
                                        }
                                        decision = TrialDecision::Retry;
                                    }
                                    Err(e) => {
                                        self.restore_snapshot(&pre_step_snap)?;
                                        return Err(e);
                                    }
                                }
                            }

                            match decision {
                                TrialDecision::KeepGoing => {
                                    return self.finish_accepted_step(
                                        pre_step_snap.mtransfer_rate,
                                        extras,
                                    );
                                }
                                TrialDecision::Terminate(reason) => {
                                    self.finalize_terminated_star_steps(
                                        &donor_conv,
                                        acc_conv.as_ref(),
                                        outer_retry,
                                    );
                                    self.last_termination_reason = Some(reason);
                                    return self.finish_accepted_step(
                                        pre_step_snap.mtransfer_rate,
                                        extras,
                                    );
                                }
                                TrialDecision::Redo => {
                                    if let Err(e) = self
                                        .advance_redo_counters_and_check_limit(
                                            &mut redo_cnts,
                                            false,
                                            target_model,
                                        )
                                    {
                                        self.restore_snapshot(&pre_step_snap)?;
                                        return Err(e);
                                    }
                                    if let Some((dt_new, _)) = star_redo_req {
                                        if !(dt_new.is_finite() && dt_new > 0.0)
                                        {
                                            self.restore_snapshot(
                                                &pre_step_snap,
                                            )?;
                                            return Err(
                                                StarError::Terminated {
                                                    model_number: target_model,
                                                    reason: String::from(
                                                        "dt_is_zero",
                                                    ),
                                                },
                                            );
                                        }
                                        dt_try = dt_new;
                                    }
                                    first_try = false;
                                    redo_idx += 1;
                                }
                                TrialDecision::Retry => {
                                    let prev_outer = outer_retry;
                                    let next_dt = self.prepare_outer_retry(
                                        dt_used,
                                        None,
                                        retry_factor_base,
                                        dt_floor,
                                        &mut outer_retry,
                                        &mut first_try,
                                        &mut retry_holds,
                                        star_target_mods,
                                        target_model,
                                        &pre_step_snap,
                                        None,
                                    )?;
                                    if tracing {
                                        emit_hard_limit_retry_trace(
                                            target_model,
                                            prev_outer,
                                            dt_used,
                                            next_dt,
                                            dmdot_hard,
                                        );
                                    }
                                    dt_try = next_dt;
                                    break;
                                }
                            }
                        }
                        Ok(SingleTrialOutcome::TerminateEarly(reason)) => {
                            self.last_termination_reason = Some(reason);
                            return self.finish_accepted_step(
                                pre_step_snap.mtransfer_rate,
                                extras,
                            );
                        }
                        Ok(SingleTrialOutcome::CutDt(dt_cut)) => {
                            self.counters.num_dt_cuts += 1;
                            self.have_to_reduce_timestep_due_to_j = false;
                            let cut_dt = match check_cut_dt(dt_cut, dt_try) {
                                Ok(d) => d,
                                Err(e) => {
                                    self.restore_snapshot(&pre_step_snap)?;
                                    return Err(e);
                                }
                            };
                            dt_try = self.prepare_outer_retry(
                                dt_try,
                                Some(cut_dt),
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                None,
                            )?;
                            break;
                        }
                        Ok(SingleTrialOutcome::StarSolverRetry {
                            dt_used,
                            cause,
                        }) => {
                            dt_try = self.prepare_outer_retry(
                                dt_used,
                                None,
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                cause.map(|b| *b),
                            )?;
                            break;
                        }
                        Ok(SingleTrialOutcome::RetryStep(dt_used)) => {
                            self.counters.num_dt_cuts += 1;
                            dt_try = self.prepare_outer_retry(
                                dt_used,
                                None,
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                None,
                            )?;
                            break;
                        }
                        Err(e) if is_binary_trial_retriable(&e) => {
                            dt_try = self.prepare_outer_retry(
                                dt_try,
                                None,
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                Some(e),
                            )?;
                            break;
                        }
                        Err(e) => {
                            self.restore_snapshot(&pre_step_snap)?;
                            return Err(e);
                        }
                    }
                }
                continue;
            }

            // Implicit RLOF branch (`run_binary_support.f90:417-652`).
            let mut trial_snap = self.capture_snapshot();
            let mut solver = ImplicitMdotSolver::from_controls(
                &self.controls,
                self.change_factor,
            )?;
            // `binary_mdot.f90:75, 237-241`: try 1 uses raw `mtransfer_rate`
            // without pre-clamping to `-max_implicit_abs_mdot`.
            let mut trial_mdot = self.mtransfer_rate;
            let mut saved_acc_trial: Option<SavedAccretorTrial> = None;

            // `binary_mdot.f90:76, 205`: `num_tries` increments on each call to
            // `check_implicit_rlo` and triggers `retry` only when
            // `num_tries > max_tries_to_achieve`, so convergence is evaluated
            // through try `max_tries + 1`.
            let mut try_idx = 1_usize;
            let mut redo_dt_override = false;
            // Set when a donor switch already ran the redo's rotation step.
            let mut redo_rotation_done = false;
            loop {
                let mut skip_accretor = false;
                if try_idx > 1 || redo_dt_override {
                    // `binary_evolve.f90:615-617`: `binary_set_current_to_old`
                    // restores `change_factor_old` only on outer retry
                    // (`num_tries == 0`), not on implicit RLOF redo trials.
                    let live_cf = self.change_factor;
                    // `run_binary_support.f90:444` reads the flag through
                    // the stale `s`, star `stale_s_star`, which need not be
                    // the accretor (#842).
                    skip_accretor = !redo_dt_override
                        && self.point_mass_i == 0
                        && saved_acc_trial.is_some()
                        && self.star_was_in_implicit_wind_limit(stale_s_star);
                    let redo_end = self.capture_redo_rotation_end();
                    if skip_accretor {
                        // `run_binary_support.f90:598`: keep try-1 accretor
                        // state when `was_in_implicit_wind_limit` skips it.
                        self.restore_snapshot_skip_companion(&trial_snap)?;
                    } else {
                        self.restore_snapshot(&trial_snap)?;
                    }
                    let switched_by_rate = redo_rotation_done;
                    if !redo_rotation_done {
                        self.apply_redo_rotation(&redo_end, skip_accretor)?;
                    }
                    redo_rotation_done = false;
                    // `run_binary_support.f90:409`: `set_donor_star` runs at
                    // the top of every try; its positive-rate branch was
                    // taken when the rate was proposed (`switched_by_rate`),
                    // otherwise the branches that switch without moving the
                    // brackets are tested here with the try's rate.
                    if !switched_by_rate
                        && self.maybe_switch_donor_for_redo_try(trial_mdot)?
                    {
                        self.capture_snapshot_into(&mut trial_snap);
                    }
                    self.change_factor = live_cf;
                    if redo_dt_override {
                        self.mtransfer_rate = trial_mdot;
                    }
                    self.donor.dt = dt_try;
                    if !skip_accretor {
                        if let BinaryCompanion::Star(ref mut s2) =
                            self.companion
                        {
                            s2.dt = dt_try;
                        }
                    }
                    // `run_binary_support.f90:410`: call at top of every try.
                    self.set_star_timesteps();
                    dt_try = self.donor.dt;
                    redo_dt_override = false;
                }
                // `run_binary_support.f90:421-424`: preserve rotational implicit
                // wind state and double `change_factor` across subsequent trials.
                if self.donor_started_implicit_wind {
                    self.donor.aux.step_hist.was_in_implicit_wind_limit = true;
                    self.change_factor = 2.0 * self.controls.max_change_factor;
                }
                self.counters.num_implicit_trials += 1;
                let attempt_first_try = first_try && try_idx == 1;
                let (dt_used, ts_ctrl, donor_conv, acc_conv, new_saved_acc) =
                    match self.run_single_trial(
                        trial_mdot,
                        dt_try,
                        attempt_first_try,
                        extras,
                        if skip_accretor {
                            saved_acc_trial.as_ref()
                        } else {
                            None
                        },
                    ) {
                        Ok(SingleTrialOutcome::Completed {
                            dt_used,
                            ts_ctrl,
                            donor_conv,
                            acc_conv,
                            saved_acc,
                        }) => {
                            if try_idx > 1 && dt_used < 0.999_999 * dt_try {
                                self.counters.num_dt_cuts += 1;
                                let cut_dt = match check_cut_dt(dt_used, dt_try)
                                {
                                    Ok(d) => d,
                                    Err(e) => {
                                        self.restore_snapshot(&pre_step_snap)?;
                                        return Err(e);
                                    }
                                };
                                dt_try = self.prepare_outer_retry(
                                    dt_try,
                                    Some(cut_dt),
                                    retry_factor_base,
                                    dt_floor,
                                    &mut outer_retry,
                                    &mut first_try,
                                    &mut retry_holds,
                                    star_target_mods,
                                    target_model,
                                    &pre_step_snap,
                                    None,
                                )?;
                                break;
                            }
                            (dt_used, ts_ctrl, donor_conv, acc_conv, saved_acc)
                        }
                        Ok(SingleTrialOutcome::TerminateEarly(reason)) => {
                            self.last_termination_reason = Some(reason);
                            return self.finish_accepted_step(
                                pre_step_snap.mtransfer_rate,
                                extras,
                            );
                        }
                        Ok(SingleTrialOutcome::StarSolverRetry {
                            dt_used,
                            cause,
                        }) => {
                            if tracing {
                                emit_implicit_trial_trace(
                                    target_model,
                                    outer_retry,
                                    try_idx,
                                    trial_mdot,
                                    Some(dt_used),
                                    None,
                                    "star_retry",
                                    cause
                                        .as_deref()
                                        .map(ToString::to_string)
                                        .as_deref(),
                                );
                            }
                            dt_try = self.prepare_outer_retry(
                                dt_used,
                                None,
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                cause.map(|b| *b),
                            )?;
                            break;
                        }
                        Ok(SingleTrialOutcome::RetryStep(dt_used)) => {
                            self.counters.num_dt_cuts += 1;
                            let prev_outer = outer_retry;
                            let next_dt = self.prepare_outer_retry(
                                dt_used,
                                None,
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                None,
                            )?;
                            if tracing {
                                emit_dt_cut_trace(
                                    target_model,
                                    prev_outer,
                                    try_idx,
                                    dt_try,
                                    next_dt,
                                );
                            }
                            dt_try = next_dt;
                            break;
                        }
                        Ok(SingleTrialOutcome::CutDt(dt_cut)) => {
                            self.counters.num_dt_cuts += 1;
                            self.have_to_reduce_timestep_due_to_j = false;
                            let prev_outer = outer_retry;
                            let cut_dt = match check_cut_dt(dt_cut, dt_try) {
                                Ok(d) => d,
                                Err(e) => {
                                    self.restore_snapshot(&pre_step_snap)?;
                                    return Err(e);
                                }
                            };
                            let next_dt = self.prepare_outer_retry(
                                dt_try,
                                Some(cut_dt),
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                None,
                            )?;
                            if tracing {
                                emit_dt_cut_trace(
                                    target_model,
                                    prev_outer,
                                    try_idx,
                                    dt_try,
                                    next_dt,
                                );
                            }
                            dt_try = next_dt;
                            break;
                        }
                        Err(e) => {
                            if tracing {
                                emit_implicit_trial_trace(
                                    target_model,
                                    outer_retry,
                                    try_idx,
                                    trial_mdot,
                                    None,
                                    None,
                                    "error",
                                    Some(&e.to_string()),
                                );
                            }
                            if !is_binary_trial_retriable(&e) {
                                self.restore_snapshot(&pre_step_snap)?;
                                return Err(e);
                            }
                            dt_try = self.prepare_outer_retry(
                                dt_try,
                                None,
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                Some(e),
                            )?;
                            break;
                        }
                    };
                if !skip_accretor {
                    saved_acc_trial = new_saved_acc;
                }
                if try_idx == 1 && dt_used != dt_try {
                    dt_try = dt_used;
                }

                let (m_d, m_a) = (self.donor.mstar, self.accretor_mass_g());
                let m_exp = if self
                    .controls
                    .mdot_scheme
                    .eq_ignore_ascii_case("roche_lobe")
                    || self.controls.mdot_scheme.eq_ignore_ascii_case("contact")
                {
                    0.0
                } else {
                    eval_scheme_explicit_mdot_with_steps(
                        &self.controls.mdot_scheme,
                        &self.donor,
                        m_a,
                        self.rl[0],
                        self.separation,
                        self.eccentricity,
                        self.controls.anomaly_steps,
                    )?
                };
                solver.change_factor = self.change_factor;
                solver.set_implicit_functions(self.implicit_function_lo_hi);
                let act = solver.evaluate_trial_with_context(
                    &self.controls.mdot_scheme,
                    try_idx,
                    max_tries,
                    trial_mdot,
                    m_exp,
                    self.rl_relative_gap[0],
                    self.rl_relative_gap[1],
                    m_a / m_d.max(1.0),
                    RloIterReportContext {
                        model_number: self.model_number,
                        donor_i: self.donor_i,
                        rl_gaps_by_star: self.rl_relative_gap_by_star(),
                        point_mass_i: self.point_mass_i,
                    },
                )?;
                self.change_factor = solver.change_factor;
                self.implicit_function_lo_hi = solver.implicit_functions();
                let outcome_name = match &act {
                    ImplicitStepAction::Converged(_) => "converged",
                    ImplicitStepAction::Detached => "detached",
                    ImplicitStepAction::TryNextMdot(_) => "try_next_mdot",
                    ImplicitStepAction::ExceededMaxTries => {
                        "exceeded_max_tries"
                    }
                };
                if tracing {
                    emit_implicit_trial_trace(
                        target_model,
                        outer_retry,
                        try_idx,
                        trial_mdot,
                        Some(dt_used),
                        Some(m_exp),
                        outcome_name,
                        None,
                    );
                }

                let mut next_mdot_candidate = 0.0_f64;
                let mut decision = match act {
                    ImplicitStepAction::Converged(m_conv) => {
                        self.mtransfer_rate = m_conv.min(0.0);
                        self.donor_started_implicit_wind = false;
                        TrialDecision::KeepGoing
                    }
                    ImplicitStepAction::Detached => {
                        self.mtransfer_rate = 0.0;
                        self.donor_started_implicit_wind = false;
                        TrialDecision::KeepGoing
                    }
                    ImplicitStepAction::TryNextMdot(next_m) => {
                        next_mdot_candidate = next_m;
                        self.mtransfer_rate = next_m;
                        TrialDecision::Redo
                    }
                    ImplicitStepAction::ExceededMaxTries => {
                        TrialDecision::Retry
                    }
                };
                self.donor_started_implicit_wind |=
                    self.donor.aux.step_hist.was_in_implicit_wind_limit;
                self.adjust_irradiation()?;

                if let Some(reason) = self.eval_binary_overflow_termination() {
                    decision = combine_worst_result(
                        decision,
                        TrialDecision::Terminate(reason),
                    );
                }
                let mut star_redo_req: Option<(f64, usize)> = None;
                if decision == TrialDecision::KeepGoing {
                    let (star_dec, star_dt, star_lim) = match self
                        .eval_star_stopping_limits(
                            star_was_first_model,
                            &mut stale_s_star,
                        ) {
                        Ok(v) => v,
                        Err(e) => {
                            self.restore_snapshot(&pre_step_snap)?;
                            return Err(e);
                        }
                    };
                    if let (Some(dt_new), Some(lim)) = (star_dt, star_lim) {
                        star_redo_req = Some((dt_new, lim));
                    }
                    decision = combine_worst_result(decision, star_dec);
                }

                // `run_binary_support.f90:537-538`: `extras_binary_check_model`
                // runs on every trial inside `step_loop`.
                let extras_decision = match extras.check_model(self) {
                    BinaryExtrasAction::KeepGoing => TrialDecision::KeepGoing,
                    BinaryExtrasAction::Redo => TrialDecision::Redo,
                    BinaryExtrasAction::Retry => TrialDecision::Retry,
                    BinaryExtrasAction::Terminate(r) => {
                        TrialDecision::Terminate(r)
                    }
                    BinaryExtrasAction::Error(msg) => {
                        self.restore_snapshot(&pre_step_snap)?;
                        return Err(StarError::ConvergenceFailure(msg));
                    }
                };
                decision = combine_worst_result(decision, extras_decision);

                // `run_binary_support.f90:540-544`: the binary timestep runs
                // first, on `keep_going` or `redo` (so a hard limit stops the
                // implicit solver), because `star_pick_next_timestep` needs it.
                if matches!(
                    decision,
                    TrialDecision::KeepGoing | TrialDecision::Redo
                ) {
                    match self.pick_binary_timestep(&ts_ctrl) {
                        Ok(d) => decision = combine_worst_result(decision, d),
                        Err(e) => {
                            self.restore_snapshot(&pre_step_snap)?;
                            return Err(e);
                        }
                    }
                }
                let mut dmdot_hard = false;
                if decision == TrialDecision::KeepGoing {
                    // `run_binary_support.f90:546-558`.
                    stale_s_star = self.star_loop_last_star();
                    match self.pick_star_next_timesteps(
                        &donor_conv,
                        acc_conv.as_ref(),
                        outer_retry,
                    ) {
                        Ok(StarTimestepsResult::KeepGoing) => {}
                        Ok(StarTimestepsResult::Retry { is_dmdot_hard }) => {
                            if is_dmdot_hard {
                                dmdot_hard = true;
                                self.counters.num_hard_limit_retries += 1;
                            }
                            decision = TrialDecision::Retry;
                        }
                        Err(e) => {
                            self.restore_snapshot(&pre_step_snap)?;
                            return Err(e);
                        }
                    }
                }

                match decision {
                    TrialDecision::KeepGoing => {
                        return self.finish_accepted_step(
                            pre_step_snap.mtransfer_rate,
                            extras,
                        );
                    }
                    TrialDecision::Terminate(reason) => {
                        if self.mtransfer_rate > 0.0 {
                            self.mtransfer_rate = 0.0;
                        }
                        self.finalize_terminated_star_steps(
                            &donor_conv,
                            acc_conv.as_ref(),
                            outer_retry,
                        );
                        self.last_termination_reason = Some(reason);
                        return self.finish_accepted_step(
                            pre_step_snap.mtransfer_rate,
                            extras,
                        );
                    }
                    TrialDecision::Redo => {
                        // `run_binary_support.f90:598` reads the flag
                        // through the stale `s`, star `stale_s_star`, which
                        // need not be the accretor (#842).
                        let will_skip_acc = star_redo_req.is_none()
                            && self.point_mass_i == 0
                            && saved_acc_trial.is_some()
                            && self
                                .star_was_in_implicit_wind_limit(stale_s_star);
                        if let Err(e) = self
                            .advance_redo_counters_and_check_limit(
                                &mut redo_cnts,
                                will_skip_acc,
                                target_model,
                            )
                        {
                            self.restore_snapshot(&pre_step_snap)?;
                            return Err(e);
                        }
                        if let Some((dt_new, _)) = star_redo_req {
                            if !(dt_new.is_finite() && dt_new > 0.0) {
                                self.restore_snapshot(&pre_step_snap)?;
                                return Err(StarError::Terminated {
                                    model_number: target_model,
                                    reason: String::from("dt_is_zero"),
                                });
                            }
                            // `run_binary_support.f90:585-603`,
                            // `binary_evolve.f90:572-625`: stay inside
                            // `step_loop` on star limit-hitting redos so
                            // `ImplicitMdotSolver` brackets, `change_factor`,
                            // `try_idx`, and `trial_mdot` are preserved.
                            dt_try = dt_new;
                            redo_dt_override = true;
                        }
                        first_try = false;
                        if next_mdot_candidate > 0.0 && self.point_mass_i == 0 {
                            let live_cf = self.change_factor;
                            let redo_end = self.capture_redo_rotation_end();
                            self.restore_snapshot(&trial_snap)?;
                            self.change_factor = live_cf;
                            // The redo's `set_current_to_old` runs before the
                            // switch, and the switched snapshot keeps it. The
                            // accretor's is skipped as upstream skips its
                            // `star_prepare_to_redo`
                            // (`run_binary_support.f90:597-598`).
                            self.apply_redo_rotation(&redo_end, will_skip_acc)?;
                            redo_rotation_done = true;
                            let _ = self.swap_donor_and_accretor()?;
                            self.capture_snapshot_into(&mut trial_snap);
                            solver.flip_for_contact_donor_switch();
                            saved_acc_trial = None;
                            trial_mdot = -next_mdot_candidate;
                        } else if next_mdot_candidate != 0.0 {
                            trial_mdot = next_mdot_candidate.min(0.0);
                        } else {
                            trial_mdot = self.mtransfer_rate.min(0.0);
                        }
                        try_idx += 1;
                    }
                    TrialDecision::Retry => {
                        let prev_outer = outer_retry;
                        let next_dt = self.prepare_outer_retry(
                            dt_used,
                            None,
                            retry_factor_base,
                            dt_floor,
                            &mut outer_retry,
                            &mut first_try,
                            &mut retry_holds,
                            star_target_mods,
                            target_model,
                            &pre_step_snap,
                            None,
                        )?;
                        if tracing && dmdot_hard {
                            emit_hard_limit_retry_trace(
                                target_model,
                                prev_outer,
                                dt_used,
                                next_dt,
                                dmdot_hard,
                            );
                        }
                        dt_try = next_dt;
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inlist::controls::BinaryInlistControls;
    use crate::system::rlof::eval_scheme_explicit_mdot_with_steps;
    use spyres_const::{MSUN, SECYER};
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    #[test]
    fn test_implicit_redo_preserves_change_factor_and_retry_resets_it() {
        // Updated per `#619` Item 6 (`run_binary_support.f90:585-603`):
        // previously an extras `Redo` at `try_idx == max_tries + 1 = 2`
        // converted early to an outer `Retry` (`seen_cf = [1.25, 1.75, 1.25]`,
        // `num_retries == 1`). Upstream `step_loop` executes `prepare_to_redo`,
        // preserving `change_factor = 1.75` and only triggering `retry` on
        // explicit `Retry` or unconverged `ExceededMaxTries`.
        struct RedoProbeExtras {
            calls: usize,
            seen_cf: Vec<f64>,
            seen_models: Vec<usize>,
        }

        impl BinaryExtras for RedoProbeExtras {
            fn check_model(
                &mut self,
                bin: &mut BinarySystem,
            ) -> BinaryExtrasAction {
                self.calls += 1;
                self.seen_cf.push(bin.change_factor);
                self.seen_models.push(bin.model_number);
                match self.calls {
                    1 => {
                        // Mid-trial change_factor update must survive redos.
                        bin.change_factor = 1.75;
                        BinaryExtrasAction::Redo
                    }
                    2 => {
                        // Try 2 (try_idx == max_tries + 1) detached Redo must
                        // stay in `step_loop` as a redo with preserved cf=1.75.
                        BinaryExtrasAction::Redo
                    }
                    3 => {
                        // Explicit Retry from extras must rewind `trial_snap`
                        // back to `initial_change_factor = 1.25`.
                        BinaryExtrasAction::Retry
                    }
                    _ => BinaryExtrasAction::KeepGoing,
                }
            }
        }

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
            mdot_scheme: String::from("roche_lobe"),
            max_tries_to_achieve: 1,
            initial_change_factor: 1.25,
            max_change_factor: 2.0,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        let mut sys = BinarySystem::from_controls_point_mass(donor, bctrl)
            .expect("detached point-mass binary");
        let mut extras = RedoProbeExtras {
            calls: 0,
            seen_cf: Vec::new(),
            seen_models: Vec::new(),
        };
        let _ = sys
            .try_step_with_extras(SECYER, &mut extras)
            .expect("step succeeds after redos then outer retry");
        assert_eq!(extras.calls, 4);
        assert_eq!(extras.seen_models, vec![1, 1, 1, 1]);
        // Try 1: 1.25; Try 2: 1.75; Try 3 (>max_tries): 1.75; Retry: 1.25.
        assert!((extras.seen_cf[0] - 1.25).abs() < 1.0e-12);
        assert!((extras.seen_cf[1] - 1.75).abs() < 1.0e-12);
        assert!((extras.seen_cf[2] - 1.75).abs() < 1.0e-12);
        assert!((extras.seen_cf[3] - 1.25).abs() < 1.0e-12);
        assert_eq!(sys.model_number, 1);
        assert_eq!(sys.counters.num_retries, 1);
    }

    #[test]
    fn test_redo_trial_runs_binary_pick_and_keeps_varcontrol_and_ignore_reset()
    {
        // `run_binary_support.f90:540-544`: the binary timestep also runs on
        // `redo`. `binary_prepare_to_redo` restores `max_timestep` but not
        // the stars' `varcontrol_target` or `ignore_hard_limits_this_step`.
        struct Probe {
            seen: Vec<(f64, bool, f64)>,
        }
        impl BinaryExtras for Probe {
            fn check_model(
                &mut self,
                bin: &mut BinarySystem,
            ) -> BinaryExtrasAction {
                self.seen.push((
                    bin.donor.controls.varcontrol_target,
                    bin.ignore_hard_limits_this_step,
                    bin.max_timestep_sec,
                ));
                if self.seen.len() == 1 {
                    BinaryExtrasAction::Redo
                } else {
                    BinaryExtrasAction::KeepGoing
                }
            }
        }
        let mut sys =
            crate::step::retry_timestep::tests::point_mass_test_system(0);
        let vc0 = sys.donor.controls.varcontrol_target;
        assert!(sys.ignore_hard_limits_this_step);
        let mut probe = Probe { seen: Vec::new() };
        let _ = sys
            .try_step_with_extras(SECYER, &mut probe)
            .expect("step succeeds after one redo");
        assert_eq!(probe.seen.len(), 2);
        assert_eq!(probe.seen[0], (vc0, true, 1.0e99));
        // The redo trial starts with the pick's varcontrol and ignore reset,
        // and with max_timestep restored.
        assert_eq!(probe.seen[1], (3.0e-3, false, 1.0e99));
        // The accepted trial's pick stores a new limit (larger than 1e99 on
        // the first model, where every relative change is zero).
        assert_ne!(sys.max_timestep_sec, 1.0e99);
    }

    /// Each star's `star_evolve_step_part1` runs `set_qs`, `set_m_and_dm` and
    /// `set_dm_bar` from the current `dq` and `xmstar`
    /// (`star/private/evolve.f90:335-338`,
    /// `binary/private/run_binary_support.f90:455-456`) before
    /// `prepare_for_new_step`'s `rho = dm/dV` reset, which the binary step
    /// loop runs for both stars before remeshing them (`DECISIONS #55`). A
    /// step after `xmstar` changes between steps therefore matches a step
    /// from the same model with `q`, `m`, `dm` and `dm_bar` refreshed first.
    #[test]
    fn test_binary_step_after_donor_xmstar_change_matches_refreshed_donor() {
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
            mdot_scheme: String::from("roche_lobe"),
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        let mut changed = BinarySystem::from_controls_point_mass(
            donor.clone(),
            bctrl.clone(),
        )
        .expect("detached point-mass binary");
        let mut refreshed =
            BinarySystem::from_controls_point_mass(donor, bctrl)
                .expect("detached point-mass binary");
        // As an `extras_start_step` between steps: grow the envelope at
        // fixed `M_center`, leaving `q`, `m`, `dm` and `dm_bar` stale.
        for sys in [&mut changed, &mut refreshed] {
            sys.donor.xmstar *= 1.0 + 1.0e-4;
            sys.donor.mstar = sys.donor.m_center + sys.donor.xmstar;
        }
        spyres_star::evolve::evolve::do_step_part1_set_qs_m_and_dm(
            &mut refreshed.donor,
        );
        let bits =
            |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_ne!(
            bits(&changed.donor.dm),
            bits(&refreshed.donor.dm),
            "dm must start stale"
        );
        let out_changed = changed.try_step(SECYER).expect("step");
        let out_refreshed = refreshed.try_step(SECYER).expect("step");
        assert_eq!(out_changed.0.to_bits(), out_refreshed.0.to_bits());
        assert_eq!(out_changed.1, out_refreshed.1);
        for (a, b) in [
            (&changed.donor.lnd, &refreshed.donor.lnd),
            (&changed.donor.ln_t, &refreshed.donor.ln_t),
            (&changed.donor.ln_r, &refreshed.donor.ln_r),
            (&changed.donor.dm, &refreshed.donor.dm),
        ] {
            assert_eq!(bits(a), bits(b));
        }
    }

    #[test]
    fn test_explicit_mdot_requires_and_reads_cached_photosphere() {
        let mut s1 = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun donor");
        spyres_star::hydro::vars::set_hydro_vars(&mut s1, false, false)
            .expect("hydro s1");
        let err_mdot = eval_scheme_explicit_mdot_with_steps(
            "Ritter",
            &s1,
            1.4 * MSUN,
            2.0 * spyres_const::RSUN,
            5.0 * spyres_const::RSUN,
            0.0,
            64,
        )
        .expect_err("explicit mdot requires cached photosphere");
        assert!(matches!(err_mdot, StarError::InvalidInput(_)));

        spyres_star::io::report::set_phot_info(&mut s1);
        let cached_s1 = spyres_star::io::report::cached_photosphere_info(&s1)
            .expect("cached s1");
        let mdot_before = eval_scheme_explicit_mdot_with_steps(
            "Ritter",
            &s1,
            1.4 * MSUN,
            0.9 * cached_s1.r_rsun * spyres_const::RSUN,
            5.0 * spyres_const::RSUN,
            0.0,
            64,
        )
        .expect("cached explicit mdot");

        s1.controls.tau_factor = 0.5;
        s1.tau_base = 1.0e99;
        s1.l_center = 16.0 * spyres_const::L_SUN;
        let live_s1 = spyres_star::io::report::eval_photosphere_info(&s1);
        assert_ne!(live_s1.r_rsun.to_bits(), cached_s1.r_rsun.to_bits());
        let mdot_after = eval_scheme_explicit_mdot_with_steps(
            "Ritter",
            &s1,
            1.4 * MSUN,
            0.9 * cached_s1.r_rsun * spyres_const::RSUN,
            5.0 * spyres_const::RSUN,
            0.0,
            64,
        )
        .expect("explicit mdot ignores uncached live photosphere change");
        assert_eq!(mdot_after.to_bits(), mdot_before.to_bits());
    }
}
