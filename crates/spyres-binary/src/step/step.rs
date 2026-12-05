// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled `BinarySystem::step` / `BinarySystem::try_step` explicit and implicit
//! RLOF trial loop, single-trial Henyey + first-order Euler orbital update,
//! irradiation coupling, and binary termination checks
//! (`binary/private/run_binary_support.f90:385-660`,
//! `binary/private/binary_evolve.f90:257-620`, and
//! `binary/private/binary_irradiation.f90:33-60`).

use spyres_const::{LSUN, MSUN, PI, SECYER};
use spyres_star::inlist::runner::DefaultStarExtras;
use spyres_star::state::star_utils::set_rho_to_dm_div_dv_for_new_step;
use spyres_star::{
    cached_photosphere_info, compute_core_masses_msun, do_check_limits,
    remesh_star_before_step, star_finalize_terminated_step,
    star_pick_next_timestep_after_step, LimitCheckOutcome, StarError,
    StarModel, StarPickTimestepOutcome, StarStepAttemptOutcome,
    StarStepConverged,
};

use crate::step::extras::{BinaryExtras, BinaryExtrasAction, DefaultBinaryExtras};
use crate::inlist::inlist::ensure_no_unported_binary_driver_controls;
use crate::physics::mdot_implicit::{
    update_change_factor_after_step, ImplicitMdotSolver, ImplicitStepAction,
    RloIterReportContext,
};
use crate::physics::orbit::{
    eval_l2_overflow_limit, period_from_separation, separation_from_j_orb,
};
use crate::system::system::{compute_rl_and_gaps, BinaryCompanion, BinarySystem};
use crate::system::jdot::{
    eval_coupled_edot_breakdown, eval_gated_jdot_step,
    eval_star_am_removed_post_step, eval_star_spin_j,
    star_photosphere_radius_cm, total_angular_momentum_old, EdotBreakdown,
};
use crate::system::rlof::{
    begin_single_star_attempt_with_extras, blend_explicit_mdot,
    eval_scheme_explicit_mdot_with_steps,
    finish_single_star_attempt_with_extras, prepare_coupled_mdots_for_trial,
    set_accretion_composition, sync_vars_for_new_step_star,
};
use crate::step::timestep::{
    binary_dt_why_str, binary_pick_next_timestep, check_binary_hard_limits,
    BinaryTimestepControls, B_TLIM_COMP,
};

#[allow(clippy::large_enum_variant)]
enum SingleTrialOutcome {
    Completed {
        dt_used: f64,
        ts_ctrl: BinaryTimestepControls,
        donor_conv: StarStepConverged,
        acc_conv: Option<StarStepConverged>,
        saved_acc: Option<SavedAccretorTrial>,
    },
    CutDt(f64),
    /// Upstream `run_binary_support.f90:467-476`: both stars accreting or
    /// point-mass donor accreting triggers immediate termination.
    TerminateEarly(String),
    /// Single-attempt stellar solver failure (`star_evolve_step_part2 = retry`).
    StarSolverRetry {
        dt_used: f64,
        cause: Option<Box<StarError>>,
    },
    /// Upstream `retry` raised inside `binary_evolve_step`: the next `dt` is
    /// the carried value times `timestep_factor_for_retries`, and also times
    /// `dt_reduction_factor_for_j` in `set_star_timesteps` when
    /// `have_to_reduce_timestep_due_to_j` is set.
    RetryStep(f64),
}

struct SavedAccretorTrial {
    conv: StarStepConverged,
    m_a_old: f64,
    s_pre_a: f64,
    am_rem_a: f64,
    mdot_wind_intrinsic_a: f64,
    accreted_material_j: f64,
    component_mdot_a: f64,
}

enum StarTimestepsResult {
    KeepGoing,
    Retry { is_dmdot_hard: bool },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TrialDecision {
    KeepGoing,
    Redo,
    Retry,
    Terminate(String),
}

/// Precedence combiner matching `worst_result` in `run_binary_support.f90:836-857`
/// (`Terminate > Retry > Redo > KeepGoing`).
fn combine_worst_result(a: TrialDecision, b: TrialDecision) -> TrialDecision {
    match (a, b) {
        (TrialDecision::Terminate(r), _) | (_, TrialDecision::Terminate(r)) => {
            TrialDecision::Terminate(r)
        }
        (TrialDecision::Retry, _) | (_, TrialDecision::Retry) => {
            TrialDecision::Retry
        }
        (TrialDecision::Redo, _) | (_, TrialDecision::Redo) => {
            TrialDecision::Redo
        }
        (TrialDecision::KeepGoing, TrialDecision::KeepGoing) => {
            TrialDecision::KeepGoing
        }
    }
}

fn is_binary_trial_retriable(err: &StarError) -> bool {
    err.is_retriable()
}

fn emit_outer_retry_trace(
    sys: &BinarySystem,
    outer_retry: usize,
    dt_try: f64,
    implicit_mode: bool,
) {
    let mut jl = spyres_star::io::step_trace::JsonLine::new("binary_outer_retry");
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

/// Evaluates `eval_irradiation_heat` (`star/private/star_utils.f90:1849-1866`)
/// on `star`'s current mesh (`irradiation_dq = 4 * pi * r(1)^2 * sigma / xmstar`
/// with partial-cell weighting on the straddling cell).
fn refresh_star_irradiation_heat(star: &mut StarModel) {
    let nz = star.nz;
    if star.aux.irradiation_heat.len() != nz {
        star.aux.irradiation_heat.resize(nz, 0.0);
    }
    let f_irr = star.controls.irradiation_flux;
    let sigma_max = star.controls.column_depth_for_irradiation;
    if f_irr == 0.0 || sigma_max <= 0.0 || nz == 0 || star.mstar <= 0.0 {
        star.aux.irradiation_heat.fill(0.0);
        return;
    }
    let r0 = star.r[0];
    let xmstar = (star.mstar - star.m_center).max(1.0e-99);
    let irradiation_dq = (4.0 * PI) * r0 * r0 * sigma_max / xmstar;
    let eps = 0.25 * f_irr / sigma_max;
    for k in 0..nz {
        let xq = 1.0 - star.q[k];
        let dq_k = star.dq[k];
        star.aux.irradiation_heat[k] = if irradiation_dq > xq {
            if irradiation_dq < xq + dq_k && dq_k > 0.0 {
                eps * (irradiation_dq - xq) / dq_k
            } else {
                eps
            }
        } else {
            0.0
        };
    }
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
        let mut post_mesh_snap: Option<crate::system::rlof::BinaryStepSnapshot> =
            None;
        // `prepare_for_new_step` stores `prev_mesh_xh` right after the
        // `rho = dm/dV` reset and before the remesh (`evolve.f90:1854-1872`),
        // and `restore_mesh_on_retry` restores that model
        // (`evolve.f90:2192-2209`), so it carries the reset density.
        let mut pre_mesh_snap: Option<crate::system::rlof::BinaryStepSnapshot> =
            None;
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
                spyres_star::evolve::evolve::do_step_part1_rotation(&mut self.donor);
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    spyres_star::evolve::evolve::do_step_part1_set_qs_m_and_dm(s2);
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

    fn advance_redo_counters_and_check_limit(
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
    fn prepare_outer_retry(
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
        pre_step_snap: &crate::system::rlof::BinaryStepSnapshot,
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

    fn pick_star_next_timesteps(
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

    fn finalize_terminated_star_steps(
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
    fn pick_binary_timestep(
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
    fn set_star_timesteps(&mut self) {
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

    /// Evaluates `adjust_irradiation` (`binary/private/binary_irradiation.f90:33-60`).
    ///
    /// # Errors
    /// Returns [`StarError`] if `use_accretor_luminosity_for_irrad` is set and
    /// the stellar accretor's `photosphere` cache is empty.
    pub fn adjust_irradiation(&mut self) -> Result<(), StarError> {
        let col_depth = self.controls.col_depth_for_eps_extra;
        if col_depth <= 0.0 || self.separation <= 0.0 {
            return Ok(());
        }
        let f_irr = if self.controls.accretion_powered_irradiation {
            let lx = self.last_mdot.accretion_luminosity;
            // `binary/private/binary_irradiation.f90:44`:
            // `4*pi*pow2(b% separation)`.
            self.controls
                .max_f_irr
                .min(lx / (4.0 * PI * spyres_math::pow2(self.separation)))
        } else if self.controls.use_accretor_luminosity_for_irrad {
            let Some(s_acc) = (match &self.companion {
                BinaryCompanion::Star(s2) => Some(&**s2),
                BinaryCompanion::PointMass { .. } => None,
            }) else {
                return Ok(());
            };
            // `binary/private/binary_irradiation.f90:51` reads cached
            // `(b% s_accretor% L_phot)*Lsun`.
            let lx = cached_photosphere_info(s_acc)?.l_lsun * LSUN;
            // `binary/private/binary_irradiation.f90:52`:
            // `4*pi*pow2(b% separation)`.
            self.controls
                .max_f_irr
                .min(lx / (4.0 * PI * spyres_math::pow2(self.separation)))
        } else {
            if self.controls.irrad_flux_at_std_distance <= 0.0 {
                return Ok(());
            }
            let ratio =
                self.controls.std_distance_for_irradiation / self.separation;
            self.controls.irrad_flux_at_std_distance * (ratio * ratio)
        };
        self.donor.controls.irradiation_flux = f_irr;
        self.donor.controls.column_depth_for_irradiation = col_depth;
        refresh_star_irradiation_heat(&mut self.donor);
        Ok(())
    }

    /// Checks `accretor_overflow_terminate`, `terminate_if_initial_overflow`,
    /// and `terminate_if_L2_overflow` (`binary/private/binary_evolve.f90:455-489`).
    fn eval_binary_overflow_termination(&self) -> Option<String> {
        if self.point_mass_i == 0
            && self.rl_relative_gap[1] >= 0.0
            && self.rl_relative_gap[1]
                >= self.controls.accretor_overflow_terminate
        {
            return Some(String::from("accretor_overflow_terminate"));
        }
        if self.doing_first_model_of_run
            && self.controls.terminate_if_initial_overflow
            && !self.ignore_rlof_flag
            && (self.rl_relative_gap[0] >= 0.0
                || (self.point_mass_i == 0 && self.rl_relative_gap[1] >= 0.0))
        {
            return Some(String::from("terminate_if_initial_overflow"));
        }
        if self.point_mass_i == 0 && self.controls.terminate_if_l2_overflow {
            let m_all = self.star_masses_g();
            let gaps = self.rl_relative_gap_by_star();
            let (l2_lim, gap_sec) = if m_all[0] > m_all[1] {
                (eval_l2_overflow_limit(m_all[0], m_all[1]), gaps[1])
            } else {
                (eval_l2_overflow_limit(m_all[1], m_all[0]), gaps[0])
            };
            if gap_sec > l2_lim {
                return Some(String::from("terminate_if_L2_overflow"));
            }
        }
        None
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
    fn eval_star_stopping_limits(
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
    fn star_loop_last_star(&self) -> usize {
        if self.point_mass_i == 2 {
            1
        } else {
            2
        }
    }

    /// `was_in_implicit_wind_limit` of upstream star `idx` (1 or 2); `false`
    /// for a point mass.
    fn star_was_in_implicit_wind_limit(&self, idx: usize) -> bool {
        self.star_ref(idx)
            .is_some_and(|s| s.aux.step_hist.was_in_implicit_wind_limit)
    }

    fn run_single_trial(
        &mut self,
        trial_mdot: f64,
        dt_try: f64,
        first_try: bool,
        extras: &mut dyn BinaryExtras,
        skip_acc: Option<&SavedAccretorTrial>,
    ) -> Result<SingleTrialOutcome, StarError> {
        let doing_first_model_of_run = self.doing_first_model_of_run;
        let skip_accretor = skip_acc.is_some();
        self.t_sync = [0.0; 2];
        self.tide_sync_scratch.reset();
        self.refresh_tidal_deformation_hooks(false)?;
        let m_d_old = self.donor.mstar;
        let m_a_old = skip_acc
            .map_or_else(|| self.accretor_mass_g(), |s| s.m_a_old);
        let (j_old, a_old, p_old, e_old) = (
            self.angular_momentum_j,
            self.separation,
            self.period,
            self.eccentricity,
        );
        // `b% env_old(b% d_i)`: the donor's `env` as the last accepted step's
        // `binary_pick_next_timestep` set it (`binary_timestep.f90:123-126`)
        // and `binary_finish_step` stored it (`binary_evolve.f90:530-531`),
        // also when that star was the accretor then. Zero before the first
        // step: `binarydata_init` stores `env_old` before `env` is ever set
        // (`binary_evolve.f90:185, 529-534`).
        let env_d_old = self.env_old_by_star[self.donor_i - 1];
        let gap_old = self.rl_relative_gap_old_at_step_start();

        let donor_id = self.donor_i;
        let ignore_rlof = self.ignore_rlof_flag;
        let donor_part1 =
            spyres_star::io::stepdump::with_star_id(donor_id, || {
                begin_single_star_attempt_with_extras(
                    &mut self.donor,
                    dt_try,
                    first_try,
                    false,
                    donor_id,
                    ignore_rlof,
                    extras,
                )
            })?;
        let dt_star_try = self.donor.dt;
        let mut acc_part1 = if skip_accretor {
            None
        } else {
            match &mut self.companion {
                BinaryCompanion::PointMass { .. } => None,
                BinaryCompanion::Star(s2) => {
                    match spyres_star::io::stepdump::with_star_id(
                        3 - donor_id,
                        || {
                            begin_single_star_attempt_with_extras(
                                s2,
                                dt_star_try,
                                first_try,
                                false,
                                3 - donor_id,
                                ignore_rlof,
                                extras,
                            )
                        },
                    ) {
                        Ok(p1) => Some(p1),
                        Err(e) => {
                            donor_part1.restore_guards(&mut self.donor);
                            return Err(e);
                        }
                    }
                }
            }
        };

        // `default_jdot_ls` takes the change in spin angular momentum from
        // `total_angular_momentum_old` (`binary/private/binary_jdot.f90:152-163`),
        // which `new_generation` stores (`star/private/evolve_support.f90:93`)
        // from the `set_start_of_step_info(s, 'before do_mesh')` value, on the
        // mesh before `do_mesh` (`star/private/evolve.f90:1773, 1884`). Part 1
        // has run for both stars here, so it is the value of this step.
        let s_pre = total_angular_momentum_old(&self.donor).and_then(|s_d| {
            let s_a = match (skip_acc, &self.companion) {
                (Some(saved), _) => saved.s_pre_a,
                (None, BinaryCompanion::PointMass { .. }) => 0.0,
                (None, BinaryCompanion::Star(s2)) => {
                    total_angular_momentum_old(s2)?
                }
            };
            Ok((s_d, s_a))
        });
        let (s_pre_d, s_pre_a) = match s_pre {
            Ok(pair) => pair,
            Err(e) => {
                donor_part1.restore_guards(&mut self.donor);
                if let (Some(p1_a), BinaryCompanion::Star(s2)) =
                    (acc_part1.take(), &mut self.companion)
                {
                    p1_a.restore_guards(s2);
                }
                return Err(e);
            }
        };

        let pm_state = match &self.companion {
            BinaryCompanion::PointMass {
                mass_g,
                m_bh_zero_eq_g,
                ..
            } => {
                let eq_m = if self.eq_initial_bh_mass > 0.0 {
                    self.eq_initial_bh_mass
                } else {
                    *m_bh_zero_eq_g
                };
                Some((*mass_g, eq_m))
            }
            BinaryCompanion::Star(_) => None,
        };
        let star_b_r = self.star_b_r_cm();
        let acc_opt = match &mut self.companion {
            BinaryCompanion::PointMass { .. } => None,
            BinaryCompanion::Star(s2) => Some(&mut **s2),
        };
        let mut acct = match prepare_coupled_mdots_for_trial(
            &self.controls,
            &mut self.donor,
            acc_opt,
            pm_state,
            self.donor_i,
            self.rl,
            Some(star_b_r),
            self.separation,
            self.eccentricity,
            trial_mdot,
            self.ignore_rlof_flag,
            extras,
            skip_accretor,
        ) {
            Ok(acct) => acct,
            Err(e) => {
                donor_part1.restore_guards(&mut self.donor);
                if let (Some(p1_a), BinaryCompanion::Star(s2)) =
                    (acc_part1.take(), &mut self.companion)
                {
                    p1_a.restore_guards(s2);
                }
                return Err(e);
            }
        };

        let mtr = if ignore_rlof {
            0.0
        } else {
            trial_mdot.min(0.0)
        };
        if let Some(saved) = skip_acc {
            acct.mdot_wind_intrinsic[1] = saved.mdot_wind_intrinsic_a;
            acct.accreted_material_j = saved.accreted_material_j;
            acct.component_mdot[1] = saved.component_mdot_a;
            if let BinaryCompanion::Star(ref s2) = self.companion {
                let fixed_xfer = 1.0
                    - self.controls.mass_transfer_alpha
                    - self.controls.mass_transfer_beta
                    - self.controls.mass_transfer_delta;
                acct.mdot_system_wind[1] = s2.mstar_dot
                    + mtr * fixed_xfer
                    + acct.mdot_wind_transfer[0]
                    - acct.mdot_wind_transfer[1];
            }
        }

        // `run_binary_support.f90:465-477`: terminate if donor gains mass in a
        // point-mass binary or if both stars gain mass; swap evolution order
        // when donor gains mass from companion wind while companion loses mass.
        let mut evolve_accretor_first = false;
        if self.point_mass_i == 0 && self.donor.mstar_dot > 0.0 {
            let acc_gaining = matches!(
                &self.companion,
                BinaryCompanion::Star(s2) if s2.mstar_dot > 0.0
            );
            if acc_gaining {
                donor_part1.restore_guards(&mut self.donor);
                if let (Some(p1_a), BinaryCompanion::Star(s2)) =
                    (acc_part1.take(), &mut self.companion)
                {
                    p1_a.restore_guards(s2);
                }
                return Ok(SingleTrialOutcome::TerminateEarly(String::from(
                    "both_stars_accreting",
                )));
            }
            evolve_accretor_first = true;
        } else if self.point_mass_i != 0 && self.donor.mstar_dot > 0.0 {
            donor_part1.restore_guards(&mut self.donor);
            return Ok(SingleTrialOutcome::TerminateEarly(String::from(
                "donor_accreting",
            )));
        }

        refresh_star_irradiation_heat(&mut self.donor);
        // Step dumps label each star with MESA's `s% id`: the donor is star
        // `donor_i` and the accretor `3 - donor_i` (#372).
        let (donor_conv, acc_conv): (
            StarStepConverged,
            Option<StarStepConverged>,
        ) = if evolve_accretor_first {
            let conv_a = if let Some(saved) = skip_acc {
                saved.conv
            } else if let (Some(p1_a), BinaryCompanion::Star(ref mut s2)) =
                (acc_part1.take(), &mut self.companion)
            {
                let res_a = spyres_star::io::stepdump::with_star_id(
                    3 - donor_id,
                    || {
                        finish_single_star_attempt_with_extras(
                            s2,
                            p1_a,
                            first_try,
                            3 - donor_id,
                            ignore_rlof,
                            extras,
                        )
                    },
                );
                match res_a {
                    Ok(StarStepAttemptOutcome::Converged(conv)) => {
                        if conv.dt < 0.999_999 * dt_star_try {
                            donor_part1.restore_guards(&mut self.donor);
                            return Ok(SingleTrialOutcome::CutDt(conv.dt));
                        }
                        conv
                    }
                    Ok(StarStepAttemptOutcome::Retry { cause, .. }) => {
                        donor_part1.restore_guards(&mut self.donor);
                        return Ok(SingleTrialOutcome::StarSolverRetry {
                            dt_used: dt_star_try,
                            cause,
                        });
                    }
                    Err(e) => {
                        donor_part1.restore_guards(&mut self.donor);
                        return Err(e);
                    }
                }
            } else {
                donor_part1.restore_guards(&mut self.donor);
                return Err(StarError::InvalidInput(String::from(
                    "missing companion star during accretor-first step",
                )));
            };
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                if let Err(e) =
                    set_accretion_composition(&mut self.donor, s2, false)
                {
                    donor_part1.restore_guards(&mut self.donor);
                    return Err(e);
                }
            }
            let conv_d = match spyres_star::io::stepdump::with_star_id(
                donor_id,
                || {
                    finish_single_star_attempt_with_extras(
                        &mut self.donor,
                        donor_part1,
                        first_try,
                        donor_id,
                        ignore_rlof,
                        extras,
                    )
                },
            )? {
                StarStepAttemptOutcome::Converged(conv) => conv,
                StarStepAttemptOutcome::Retry { cause, .. } => {
                    return Ok(SingleTrialOutcome::StarSolverRetry {
                        dt_used: conv_a.dt,
                        cause,
                    });
                }
            };
            if conv_d.dt < 0.999_999 * conv_a.dt {
                return Ok(SingleTrialOutcome::CutDt(conv_d.dt));
            }
            (conv_d, Some(conv_a))
        } else {
            let conv_d = match spyres_star::io::stepdump::with_star_id(
                donor_id,
                || {
                    finish_single_star_attempt_with_extras(
                        &mut self.donor,
                        donor_part1,
                        first_try,
                        donor_id,
                        ignore_rlof,
                        extras,
                    )
                },
            ) {
                Ok(StarStepAttemptOutcome::Converged(conv)) => conv,
                Ok(StarStepAttemptOutcome::Retry { cause, .. }) => {
                    if let (Some(p1_a), BinaryCompanion::Star(s2)) =
                        (acc_part1.take(), &mut self.companion)
                    {
                        p1_a.restore_guards(s2);
                    }
                    return Ok(SingleTrialOutcome::StarSolverRetry {
                        dt_used: dt_star_try,
                        cause,
                    });
                }
                Err(e) => {
                    if let (Some(p1_a), BinaryCompanion::Star(s2)) =
                        (acc_part1.take(), &mut self.companion)
                    {
                        p1_a.restore_guards(s2);
                    }
                    return Err(e);
                }
            };
            let opt_acc = if let Some(saved) = skip_acc {
                Some(saved.conv)
            } else if let (Some(p1_a), BinaryCompanion::Star(ref mut s2)) =
                (acc_part1.take(), &mut self.companion)
            {
                if let Err(e) =
                    set_accretion_composition(&mut self.donor, s2, true)
                {
                    p1_a.restore_guards(s2);
                    return Err(e);
                }
                match spyres_star::io::stepdump::with_star_id(3 - donor_id, || {
                    finish_single_star_attempt_with_extras(
                        s2,
                        p1_a,
                        first_try,
                        3 - donor_id,
                        ignore_rlof,
                        extras,
                    )
                })? {
                    StarStepAttemptOutcome::Converged(conv) => {
                        if conv.dt < 0.999_999 * conv_d.dt {
                            return Ok(SingleTrialOutcome::CutDt(conv.dt));
                        }
                        Some(conv)
                    }
                    StarStepAttemptOutcome::Retry { cause, .. } => {
                        return Ok(SingleTrialOutcome::StarSolverRetry {
                            dt_used: conv_d.dt,
                            cause,
                        });
                    }
                }
            } else {
                None
            };
            (conv_d, opt_acc)
        };
        let dt_used = donor_conv.dt;
        // `binary/private/binary_evolve.f90:266-270`: sync each star's
        // `component_mdot` and intrinsic wind when `part2` (`iwind` /
        // `mdot_redo`) revised `mstar_dot`, leaving point-mass accretor
        // accounting from `adjust_mdots` untouched.
        if self.donor.mstar_dot.to_bits() != acct.component_mdot[0].to_bits() {
            let delta_d = self.donor.mstar_dot - acct.component_mdot[0];
            acct.mdot_wind_intrinsic[0] += delta_d;
            acct.component_mdot[0] = self.donor.mstar_dot;
        }
        if !skip_accretor {
            if let BinaryCompanion::Star(ref s2) = self.companion {
                if s2.mstar_dot.to_bits() != acct.component_mdot[1].to_bits() {
                    let delta_a = s2.mstar_dot - acct.component_mdot[1];
                    acct.mdot_wind_intrinsic[1] += delta_a;
                    acct.component_mdot[1] = s2.mstar_dot;
                }
            }
        }
        // `binary/private/binary_evolve.f90:305-310` recovers the system
        // winds from the stars' net `mstar_dot` on every step, not only when
        // `part2` revised them: the round trip through `mtransfer_rate`
        // rounds differently from the intrinsic wind minus its transferred
        // part that `adjust_mdots` started from.
        acct.mdot_system_wind[0] = self.donor.mstar_dot - mtr
            + acct.mdot_wind_transfer[1]
            - acct.mdot_wind_transfer[0];
        if !skip_accretor {
            if let BinaryCompanion::Star(ref s2) = self.companion {
                let fixed_xfer = 1.0
                    - self.controls.mass_transfer_alpha
                    - self.controls.mass_transfer_beta
                    - self.controls.mass_transfer_delta;
                acct.mdot_system_wind[1] = s2.mstar_dot
                    + mtr * fixed_xfer
                    + acct.mdot_wind_transfer[0]
                    - acct.mdot_wind_transfer[1];
            }
        }

        let am_rem_d = eval_star_am_removed_post_step(&self.donor);
        let am_rem_a = if let Some(saved) = skip_acc {
            saved.am_rem_a
        } else {
            match &self.companion {
                BinaryCompanion::Star(s2) => eval_star_am_removed_post_step(s2),
                BinaryCompanion::PointMass { .. } => 0.0,
            }
        };

        if self.controls.do_tidal_sync {
            self.t_sync = self.tide_sync_scratch.load();
        }

        if let BinaryCompanion::PointMass { ref mut mass_g, .. } =
            self.companion
        {
            *mass_g =
                (m_a_old + acct.retained_accretion_rate * dt_used).max(1.0e20);
        }

        let (m_d_new, m_a_new) = (self.donor.mstar, self.accretor_mass_g());
        let s_post_d = eval_star_spin_j(&self.donor);
        let s_post_a = match &self.companion {
            BinaryCompanion::PointMass { .. } => 0.0,
            BinaryCompanion::Star(s2) => eval_star_spin_j(s2),
        };

        let acc_ref = match &self.companion {
            BinaryCompanion::PointMass { .. } => None,
            BinaryCompanion::Star(s2) => Some(&**s2),
        };
        let mtr_eff = if self.ignore_rlof_flag {
            0.0
        } else {
            trial_mdot.min(0.0)
        };
        let old_mb = self.using_jdot_mb;
        let last_jb = eval_gated_jdot_step(
            &self.controls,
            doing_first_model_of_run,
            &self.donor,
            acc_ref,
            self.donor_i,
            m_d_new,
            m_a_new,
            self.rl[0],
            self.rl[1],
            a_old,
            p_old,
            e_old,
            j_old,
            mtr_eff,
            acct.mdot_system_transfer[0],
            acct.mdot_system_wind[0],
            acct.mdot_system_transfer[1],
            acct.mdot_system_wind[1],
            acct.mdot_system_cct,
            s_pre_d,
            s_post_d,
            am_rem_d,
            s_pre_a,
            s_post_a,
            am_rem_a,
            dt_used,
            0.0,
            old_mb,
            &mut self.using_jdot_mb,
            &mut self.change_factor,
        )?;

        // `#175` (`binary/private/binary_evolve.f90:320-328`): upstream uses a
        // single explicit first-order Euler orbital update (`DECISIONS #36`) and
        // sets `have_to_reduce_timestep_due_to_j = .true.` + returns `retry`
        // (multiplying `timestep_factor_for_retries * dt_reduction_factor_for_j`)
        // when `J_orb <= 0`.
        // `binary_evolve.f90:321`: `jdot*time_step*secyer` with
        // `time_step = dt/secyer` (`binary_evolve.f90:276`,
        // `star/private/evolve.f90:1931`).
        let time_step_yr = dt_used / SECYER;
        let j_cur = j_old + last_jb.jdot_total * time_step_yr * SECYER;
        if j_cur <= 0.0 || !j_cur.is_finite() {
            self.have_to_reduce_timestep_due_to_j = true;
            return Ok(SingleTrialOutcome::RetryStep(dt_used));
        }

        // `binary/private/binary_evolve.f90:330-340`: eccentricity is held
        // fixed during `doing_first_model_of_run` with zeroed `edot` terms.
        let (e_cur, last_eb) = if doing_first_model_of_run {
            (e_old, EdotBreakdown::default())
        } else {
            let eb = eval_coupled_edot_breakdown(
                &self.controls,
                &self.donor,
                acc_ref,
                self.donor_i,
                m_d_new,
                m_a_new,
                a_old,
                p_old,
                e_old,
            )?;
            // `binary_evolve.f90:332-334`: same `time_step*secyer` product,
            // then two separate limit tests (not a clamp).
            let mut e_next = e_old + eb.edot_total * time_step_yr * SECYER;
            if e_next < self.controls.min_eccentricity {
                e_next = self.controls.min_eccentricity;
            }
            if e_next > self.controls.max_eccentricity {
                e_next = self.controls.max_eccentricity;
            }
            (e_next, eb)
        };
        let dj_non_ls_accum = (last_jb.jdot_total - last_jb.jdot_ls) * dt_used;

        self.angular_momentum_j = j_cur;
        self.eccentricity = e_cur;
        self.jdot = last_jb.jdot_total;
        self.separation = separation_from_j_orb(m_d_new, m_a_new, j_cur, e_cur);
        self.period = period_from_separation(m_d_new, m_a_new, self.separation);
        let (rl_new, gap_new) = compute_rl_and_gaps(
            m_d_new,
            m_a_new,
            star_photosphere_radius_cm(&self.donor)?,
            self.accretor_radius_cm()?,
            self.separation,
            self.eccentricity,
        );
        if !gap_new[0].is_finite() || !gap_new[1].is_finite() {
            // `binary_evolve.f90:372-381` returns `retry`, so the star's
            // `timestep_factor_for_retries` applies (no J reduction flag).
            return Ok(SingleTrialOutcome::RetryStep(dt_used));
        }
        self.rl = rl_new;
        self.rl_relative_gap = gap_new;
        self.step_mtransfer_rate = mtr_eff;
        self.last_mdot = acct;
        self.last_jdot = last_jb;
        self.last_edot = last_eb;

        // `binary_evolve.f90:385-386`: increment `model_number` and `binary_age`
        // inside `binary_evolve_step` before `binary_check_model` and
        // `extras_binary_check_model` run (`restore_snapshot` rewinds on redo/retry).
        self.model_number += 1;
        self.binary_age_yr += dt_used / SECYER;
        self.refresh_binary_star_baselines()?;
        self.refresh_tidal_deformation_hooks(false)?;

        let am_wind_d = if self.donor.mstar_dot < 0.0 {
            am_rem_d * (acct.mdot_system_wind[0] / self.donor.mstar_dot).abs()
        } else {
            0.0
        };
        let am_wind_a = match &self.companion {
            BinaryCompanion::Star(s2) if s2.mstar_dot < 0.0 => am_rem_a,
            _ => 0.0,
        };
        let ext_spin_delta =
            if self.controls.do_jdot_ls && !doing_first_model_of_run {
                -(am_wind_d + am_wind_a)
            } else {
                (s_post_d - s_pre_d) + (s_post_a - s_pre_a)
            };
        self.cumulative_j_ext += dj_non_ls_accum + ext_spin_delta;

        // `binary/private/binary_timestep.f90:123-126`, with no clamp.
        let env_d_new = m_d_new / MSUN - compute_core_masses_msun(&self.donor).0;
        self.env_by_star[self.donor_i - 1] = env_d_new;
        if let BinaryCompanion::Star(ref s2) = self.companion {
            self.env_by_star[2 - self.donor_i] =
                s2.mstar / MSUN - compute_core_masses_msun(s2).0;
        }
        let c = &self.controls;
        let ts_ctrl = BinaryTimestepControls {
            donor_time_step_yr: dt_used / SECYER,
            donor_dt_sec: dt_used,
            max_timestep_sec: self.max_timestep_sec,
            time_delta_coeff: c.time_delta_coeff,
            dt_softening_factor: c.dt_softening_factor,
            rl_relative_gap: self.rl_relative_gap,
            rl_relative_gap_old: gap_old,
            angular_momentum_j: self.angular_momentum_j,
            angular_momentum_j_old: j_old,
            separation: self.separation,
            separation_old: a_old,
            eccentricity: self.eccentricity,
            eccentricity_old: e_old,
            env_donor: env_d_new,
            env_donor_old: env_d_old,
            m: [m_d_new, m_a_new],
            m_old: [m_d_old, m_a_old],
            is_point_mass_companion: self.point_mass_i != 0,
            doing_first_model_of_run,
            ignore_hard_limits_this_step: self.ignore_hard_limits_this_step,
            fm: c.fm,
            fm_limit: c.fm_limit,
            fr: c.fr,
            fr_limit: c.fr_limit,
            fr_dt_limit: c.fr_dt_limit,
            fj: c.fj,
            fa: c.fa,
            fe: c.fe,
            fe_limit: c.fe_limit,
            fdm: c.fdm,
        };
        let saved_acc = if skip_accretor {
            None
        } else {
            acc_conv.as_ref().map(|conv_a| SavedAccretorTrial {
                conv: *conv_a,
                m_a_old,
                s_pre_a,
                am_rem_a,
                mdot_wind_intrinsic_a: self.last_mdot.mdot_wind_intrinsic[1],
                accreted_material_j: self.last_mdot.accreted_material_j,
                component_mdot_a: self.last_mdot.component_mdot[1],
            })
        };
        Ok(SingleTrialOutcome::Completed {
            dt_used,
            ts_ctrl,
            donor_conv,
            acc_conv,
            saved_acc,
        })
    }

    fn finish_accepted_step(
        &mut self,
        mtransfer_rate_old: f64,
        extras: &mut dyn BinaryExtras,
    ) -> Result<(f64, i32), StarError> {
        // `run_binary_support.f90:654-657`: `extras_binary_finish_step` runs
        // before `binary_finish_step` (so any `set_period_eccentricity` or
        // `set_point_mass_i` called by `finish_step` sets
        // `ignore_hard_limits_this_step = true` for the next step).
        match extras.finish_step(self) {
            BinaryExtrasAction::KeepGoing
            | BinaryExtrasAction::Redo
            | BinaryExtrasAction::Retry => {}
            BinaryExtrasAction::Terminate(reason_str) => {
                self.last_termination_reason = Some(reason_str);
            }
            BinaryExtrasAction::Error(msg) => {
                return Err(StarError::ConvergenceFailure(msg));
            }
        }

        if self.last_termination_reason.is_none() {
            // `binary_finish_step` (`binary/private/binary_evolve.f90:506, 530-531`)
            // runs only when the step result is keep_going
            // (`run_binary_support.f90:657`).
            self.env_old_by_star = self.env_by_star;
            self.change_factor = update_change_factor_after_step(
                self.doing_first_model_of_run,
                self.change_factor,
                mtransfer_rate_old,
                self.mtransfer_rate,
                &self.controls,
            );
        }
        // `binary/private/run_binary_support.f90:781`: cleared at the end of
        // the first accepted binary evolutionary step.
        self.doing_first_model_of_run = false;

        // Next suggested timestep matches the next step's `set_star_timesteps`
        // (`binary_timestep.f90:54-62`) after `extras.finish_step` may have
        // updated `max_timestep_sec` or a star's `dt_next`.
        let star_next = match &self.companion {
            BinaryCompanion::PointMass { .. } => self.donor.dt_next,
            BinaryCompanion::Star(s2) => self.donor.dt_next.min(s2.dt_next),
        };
        let (next_dt, reason) = if self.max_timestep_sec <= star_next {
            (self.max_timestep_sec, self.dt_why_reason)
        } else {
            (star_next, B_TLIM_COMP)
        };
        Ok((next_dt, reason))
    }

    fn record_retry_holds(&self, holds: &mut [(Option<usize>, usize); 2]) {
        let upd = |slot: &mut (Option<usize>, usize), s: &StarModel| {
            let sh = &s.aux.step_hist;
            slot.0 = slot.0.max(sh.model_number_for_last_retry);
            slot.1 = slot.1.max(sh.timestep_hold);
        };
        let d_idx = (self.donor_i - 1).min(1);
        upd(&mut holds[d_idx], &self.donor);
        if let BinaryCompanion::Star(ref s2) = self.companion {
            upd(&mut holds[1 - d_idx], s2);
        }
    }

    fn apply_retry_holds(&mut self, holds: &[(Option<usize>, usize); 2]) {
        let app = |s: &mut StarModel, slot: (Option<usize>, usize)| {
            let sh = &mut s.aux.step_hist;
            sh.model_number_for_last_retry =
                sh.model_number_for_last_retry.max(slot.0);
            sh.timestep_hold = sh.timestep_hold.max(slot.1);
        };
        let d_idx = (self.donor_i - 1).min(1);
        app(&mut self.donor, holds[d_idx]);
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            app(s2, holds[1 - d_idx]);
        }
    }
}

/// The state a try leaves for the rotation part of upstream's redo: each star's
/// `omega` and the binary quantities the Roche hooks read.
struct RedoRotationEnd {
    omega_donor: Vec<f64>,
    omega_accretor: Option<Vec<f64>>,
    m_donor: f64,
    m_accretor: f64,
    separation: f64,
    rl: [f64; 2],
    period: f64,
}

impl BinarySystem {
    fn capture_redo_rotation_end(&self) -> RedoRotationEnd {
        RedoRotationEnd {
            omega_donor: self.donor.omega.clone(),
            omega_accretor: match &self.companion {
                BinaryCompanion::Star(s2) => Some(s2.omega.clone()),
                BinaryCompanion::PointMass { .. } => None,
            },
            m_donor: self.donor.mstar,
            m_accretor: self.accretor_mass_g(),
            separation: self.separation,
            rl: self.rl,
            period: self.period,
        }
    }

    /// The rotation part of upstream's implicit-loop redo. `star_prepare_to_redo`
    /// runs before `binary_prepare_to_redo` (`binary/private/run_binary_support.f90:584-597`),
    /// so in its `set_current_to_old` (`star/private/evolve.f90:2171`,
    /// `star/private/evolve_support.f90:205-219`) the Roche hooks still see the
    /// binary as the try left it and `use_xh_to_update_i_rot` blends with the
    /// try's final `omega`, then `omega = j_rot/i_rot`. The restored snapshot
    /// supplies `xh` and `j_rot = j_rot_old`.
    fn apply_redo_rotation(
        &mut self,
        end: &RedoRotationEnd,
        skip_accretor: bool,
    ) -> Result<(), StarError> {
        let c = &self.controls;
        if c.use_tidal_deformation {
            self.donor.aux.tidal_deformation =
                Some(crate::physics::roche_deformation::BinaryTidalDeformationHook::new_handle(
                    end.m_donor,
                    end.m_accretor,
                    end.separation,
                    end.rl[0],
                    end.period,
                    c.f_sync_switch_from_rot_defor,
                    c.f_sync_switch_width,
                    c.f_sync_switch_lim,
                )?);
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                s2.aux.tidal_deformation =
                    Some(crate::physics::roche_deformation::BinaryTidalDeformationHook::new_handle(
                        end.m_accretor,
                        end.m_donor,
                        end.separation,
                        end.rl[1],
                        end.period,
                        c.f_sync_switch_from_rot_defor,
                        c.f_sync_switch_width,
                        c.f_sync_switch_lim,
                    )?);
            }
        }
        let redo = |s: &mut spyres_star::StarModel, om_end: &[f64]| {
            if s.controls.rotation_flag && om_end.len() >= s.nz {
                s.omega[..s.nz].copy_from_slice(&om_end[..s.nz]);
                spyres_star::hydro::rotation::use_xh_to_update_i_rot(s);
                for k in 0..s.nz {
                    s.omega[k] = s.j_rot[k] / s.aux.i_rot[k];
                }
                // `total_angular_momentum` (`evolve_support.f90:219`) is not
                // stored here: `set_start_of_step_info` sets it again before
                // it is read (`star/private/evolve.f90:1773`), and storing it
                // would reach `total_angular_momentum_old` on a retry (see
                // `spyres_star::evolve::evolve::do_step_part1_rotation`).
            }
        };
        redo(&mut self.donor, &end.omega_donor);
        if !skip_accretor {
            if let (BinaryCompanion::Star(ref mut s2), Some(om)) =
                (&mut self.companion, end.omega_accretor.as_deref())
            {
                redo(s2, om);
            }
        }
        self.refresh_tidal_deformation_hooks(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inlist::inlist::BinaryInlistControls;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    #[test]
    fn test_eval_irradiation_heat_matches_upstream_partial_cell_straddling() {
        let mut star = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS");
        let xmstar = star.mstar - star.m_center;
        let r0 = star.r[0];
        let f_irr = 1.0e12;
        // Case A: sigma_max smaller than half of cell 0 column depth still heats cell 0 proportionally.
        let dq_small = 0.25 * star.dq[0];
        let sigma_small = dq_small * xmstar / (4.0 * PI * r0 * r0);
        star.controls.irradiation_flux = f_irr;
        star.controls.column_depth_for_irradiation = sigma_small;
        refresh_star_irradiation_heat(&mut star);
        let eps_small = 0.25 * f_irr / sigma_small;
        let expected_0 = eps_small * (dq_small / star.dq[0]);
        assert!(
            (star.aux.irradiation_heat[0] - expected_0).abs()
                <= 1.0e-12 * expected_0.abs()
        );
        assert_eq!(star.aux.irradiation_heat[1], 0.0);

        // Case B: straddling cell 1 heats cell 0 fully and cell 1 by (irradiation_dq - xq1)/dq1.
        let dq_straddle = star.dq[0] + 0.4 * star.dq[1];
        let sigma_straddle = dq_straddle * xmstar / (4.0 * PI * r0 * r0);
        star.controls.column_depth_for_irradiation = sigma_straddle;
        refresh_star_irradiation_heat(&mut star);
        let eps_straddle = 0.25 * f_irr / sigma_straddle;
        let xq1 = 1.0 - star.q[1];
        let expected_1 = eps_straddle * (dq_straddle - xq1) / star.dq[1];
        assert!(
            (star.aux.irradiation_heat[0] - eps_straddle).abs()
                <= 1.0e-12 * eps_straddle.abs()
        );
        assert!(
            (star.aux.irradiation_heat[1] - expected_1).abs()
                <= 1.0e-12 * expected_1.abs()
        );
        assert_eq!(star.aux.irradiation_heat[2], 0.0);
    }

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

    fn point_mass_test_system(max_tries: i64) -> BinarySystem {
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
        let mut sys = point_mass_test_system(0);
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

    #[test]
    fn test_set_star_timesteps_caps_dt_next_and_marks_tlim_binary() {
        let mut sys = point_mass_test_system(0);
        sys.donor.dt_next = 100.0;
        sys.donor.why_tlim_neg_x = true;
        sys.max_timestep_sec = 40.0;
        sys.dt_why_reason = crate::step::timestep::B_TLIM_ROCHE;
        sys.set_star_timesteps();
        assert_eq!(sys.donor.dt_next, 40.0);
        assert!(!sys.donor.why_tlim_neg_x);
        assert_eq!(sys.dt_why_reason, crate::step::timestep::B_TLIM_ROCHE);

        sys.donor.why_tlim_neg_x = true;
        sys.max_timestep_sec = 50.0;
        sys.set_star_timesteps();
        assert_eq!(sys.donor.dt_next, 40.0);
        assert!(sys.donor.why_tlim_neg_x);
        assert_eq!(sys.dt_why_reason, B_TLIM_COMP);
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
        let cached_s1 =
            spyres_star::io::report::cached_photosphere_info(&s1)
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

    #[test]
    fn test_adjust_irradiation_requires_and_reads_cached_accretor_photosphere()
    {
        let mut s1 = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun donor");
        spyres_star::io::report::set_phot_info(&mut s1);
        let s2 = s1.clone();
        let bctrl = BinaryInlistControls {
            evolve_both_stars: true,
            m1_msun: 1.0,
            m2_msun: 1.0,
            initial_period_in_days: 5.0,
            terminate_if_initial_overflow: false,
            use_accretor_luminosity_for_irrad: true,
            col_depth_for_eps_extra: 1.0,
            max_f_irr: 1.0e20,
            ..BinaryInlistControls::default()
        };
        let mut sys = BinarySystem::new_two_stars(s1, s2, 5.0, 0.0);
        sys.controls = bctrl;
        if let BinaryCompanion::Star(ref mut st2) = sys.companion {
            st2.photosphere = None;
        }
        assert!(matches!(
            sys.adjust_irradiation(),
            Err(StarError::InvalidInput(_))
        ));

        let s2_mut = match &mut sys.companion {
            BinaryCompanion::Star(st) => &mut **st,
            BinaryCompanion::PointMass { .. } => unreachable!(),
        };
        spyres_star::io::report::set_phot_info(s2_mut);
        let cached_s2 =
            spyres_star::io::report::cached_photosphere_info(s2_mut)
                .expect("cached s2");
        s2_mut.controls.tau_factor = 0.5;
        s2_mut.tau_base = 1.0e99;
        s2_mut.l_center = 16.0 * spyres_const::L_SUN;
        let live_s2 =
            spyres_star::io::report::eval_photosphere_info(s2_mut);
        assert_ne!(live_s2.l_lsun.to_bits(), cached_s2.l_lsun.to_bits());

        sys.adjust_irradiation().expect("adjust_irradiation");
        let expected_firr = (cached_s2.l_lsun * spyres_const::LSUN)
            / (4.0 * PI * spyres_math::pow2(sys.separation));
        assert_eq!(
            sys.donor.controls.irradiation_flux.to_bits(),
            expected_firr.to_bits()
        );
    }
}
