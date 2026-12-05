// SPDX-License-Identifier: GPL-3.0-or-later
//! Split single-star Henyey step attempt wrappers and `set_vars_if_needed`
//! sync (`binary/private/run_binary_support.f90:456-503`, `star/private/evolve.f90`).

use std::cell::RefCell;

use spyres_star::inlist::runner::{DefaultStarExtras, StarExtras};
use spyres_star::{
    star_evolve_step, star_evolve_step_part1, star_evolve_step_part2,
    EvolveStepReport, StarError, StarModel, StarStepAttemptOutcome,
    StarStepPart1State,
};

use crate::step::extras::BinaryExtras;
use crate::system::wind::StarWindExtrasAdapter;

/// Refreshes derived thermodynamic, radiative, and convective variables when
/// `need_to_setvars` is flagged after pre-step density reset or remeshing
/// (`set_vars_if_needed` at `star/private/evolve.f90:1891`).
pub(crate) fn sync_vars_for_new_step_star(
    star: &mut StarModel,
    set_phot: bool,
) -> Result<(), StarError> {
    if !star.aux.need_to_setvars {
        return Ok(());
    }
    star.aux.okay_to_set_mlt_vc = false;
    star.aux.mixing.okay_to_set_mixing_info = true;
    let prev_have_new_gen = star.aux.mixing.have_new_generation;
    star.aux.mixing.have_new_generation = false;
    // `need_to_setvars` stays set, so `star_evolve_step_part1` sets the
    // variables again (`set_vars_for_new_step`); that call is upstream's one
    // `set_vars_if_needed` at this point (`star/private/evolve.f90:1891`), and
    // it makes the `set_rotation_info(s, .true.)` (`hydro_vars.f90:539-543`).
    // This one leaves the rotation information alone, since with a tidal
    // deformation hook a second refresh moves `i_rot` and `omega`.
    let res = spyres_star::hydro::vars::set_hydro_vars_keep_rotation_info(star);
    star.aux.mixing.have_new_generation = prev_have_new_gen;
    res?;
    if set_phot {
        // `call set_phot_info(s)` after `set_vars_if_needed`
        // (`star/private/evolve.f90:1893`): post-remesh `post_mesh_snap` holds
        // the remeshed `Teff`, as `Teff_old` does (`evolve_support.f90:94`).
        // Retries pass `set_phot = false` because `prepare_to_retry`
        // (`evolve.f90:2176-2209`) leaves `set_phot_info` to
        // `set_start_of_step_info` (`evolve.f90:1774`, `report.f90:327`).
        spyres_star::io::report::set_phot_info(star);
    }
    Ok(())
}

/// Prepared part-1 stellar step state and clamped controls for a coupled binary
/// trial (`run_binary_support.f90:456-503`).
pub(crate) struct StarAttemptPart1 {
    part1: StarStepPart1State,
    saved_age_limits: (f64, Option<f64>, f64),
    saved_other_wind: Option<bool>,
    op_split: bool,
}

impl StarAttemptPart1 {
    /// Restores the caller's saved age limits and optional masked
    /// `use_other_wind` flag if an intermediate binary hook fails before
    /// [`finish_single_star_attempt_with_extras`].
    pub(crate) fn restore_guards(self, star: &mut StarModel) {
        if let Some(prev) = self.saved_other_wind {
            star.controls.use_other_wind = prev;
        }
        (
            star.controls.max_age,
            star.controls.max_age_in_seconds,
            star.controls.ts_stop.max_age_in_days,
        ) = self.saved_age_limits;
    }
}

fn begin_single_star_attempt_core(
    star: &mut StarModel,
    dt_try: f64,
    first_try: bool,
    allow_remesh: bool,
    extras: &mut dyn StarExtras,
    mask_other_wind: bool,
) -> Result<StarAttemptPart1, StarError> {
    // `run_binary_support.f90:456-503` & `star/private/evolve_support.f90:100`:
    // run `star_evolve_step_part1` while deferring `max_age*` checks to the
    // binary loop, without overriding `use_other_adjust_mdot` or freezing
    // `mstar_dot_old` so `part1` snapshots each previous step's `mstar_dot`.
    let saved_age_limits = (
        std::mem::replace(&mut star.controls.max_age, 1.0e36),
        star.controls.max_age_in_seconds.take(),
        std::mem::replace(&mut star.controls.ts_stop.max_age_in_days, -1.0),
    );
    let saved_other_wind = mask_other_wind
        .then(|| std::mem::replace(&mut star.controls.use_other_wind, false));
    // `star/private/evolve.f90:376, 1845`: `prepare_for_new_step` (and its
    // `min_timestep_limit` check) runs only on `first_try`; binary outer
    // retries already enforce `min_timestep_limit` before
    // `dt_reduction_factor_for_j` (`binary_timestep.f90:86-95`).
    let saved_min_dt = (!first_try)
        .then(|| std::mem::replace(&mut star.controls.min_timestep_limit, 0.0));
    star.dt = dt_try;
    star.dt_next = dt_try;
    let do_remesh = allow_remesh
        && star.controls.okay_to_remesh
        && star.controls.mesh_delta_coeff > 0.0
        && dt_try >= star.controls.mix_wind.remesh_dt_limit;
    let op_split = star.controls.op_split_burn;
    let part1_res = star_evolve_step_part1(
        star,
        first_try,
        allow_remesh,
        do_remesh,
        extras,
    );
    if let Some(prev) = saved_min_dt {
        star.controls.min_timestep_limit = prev;
    }
    if let Some(prev) = saved_other_wind {
        star.controls.use_other_wind = prev;
    }
    match part1_res {
        Ok(part1) => Ok(StarAttemptPart1 {
            part1,
            saved_age_limits,
            saved_other_wind,
            op_split,
        }),
        Err(e) => {
            (
                star.controls.max_age,
                star.controls.max_age_in_seconds,
                star.controls.ts_stop.max_age_in_days,
            ) = saved_age_limits;
            Err(e)
        }
    }
}

/// Runs `star_evolve_step_part1` with binary-coupled [`StarWindExtrasAdapter`]
/// (`run_binary_support.f90:456-500`) so `extras.other_wind_msun_yr` applies during
/// `part1` whenever `star.controls.use_other_wind` is enabled.
pub(crate) fn begin_single_star_attempt_with_extras(
    star: &mut StarModel,
    dt_try: f64,
    first_try: bool,
    allow_remesh: bool,
    star_idx: usize,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
) -> Result<StarAttemptPart1, StarError> {
    let mut adapter = StarWindExtrasAdapter {
        extras: RefCell::new(extras),
        star_idx,
        ignore_rlof,
    };
    begin_single_star_attempt_core(
        star,
        dt_try,
        first_try,
        allow_remesh,
        &mut adapter,
        false,
    )
}

fn finish_single_star_attempt_core(
    star: &mut StarModel,
    state: StarAttemptPart1,
    first_try: bool,
    extras: &mut dyn StarExtras,
) -> Result<StarStepAttemptOutcome, StarError> {
    let masked_wind = state
        .saved_other_wind
        .map(|_| std::mem::replace(&mut star.controls.use_other_wind, false));
    let res = star_evolve_step_part2(
        star,
        state.part1,
        first_try,
        state.op_split,
        true,
        extras,
    );
    if let Some(prev) = masked_wind {
        star.controls.use_other_wind = prev;
    }
    (
        star.controls.max_age,
        star.controls.max_age_in_seconds,
        star.controls.ts_stop.max_age_in_days,
    ) = state.saved_age_limits;
    res
}

/// Runs `star_evolve_step_part2` with binary-coupled [`StarWindExtrasAdapter`]
/// and restores deferred star limits (`run_binary_support.f90:503`).
pub(crate) fn finish_single_star_attempt_with_extras(
    star: &mut StarModel,
    state: StarAttemptPart1,
    first_try: bool,
    star_idx: usize,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
) -> Result<StarStepAttemptOutcome, StarError> {
    let mut adapter = StarWindExtrasAdapter {
        extras: RefCell::new(extras),
        star_idx,
        ignore_rlof,
    };
    finish_single_star_attempt_core(star, state, first_try, &mut adapter)
}

/// Advances a single [`StarModel`] through ONE non-looping
/// `star_evolve_step_part1` + `star_evolve_step_part2` attempt at trial
/// timestep `dt_try` (s) (`binary/private/run_binary_support.f90:456, 503`,
/// `star/private/evolve.f90:282-730`), returning
/// [`StarStepAttemptOutcome::Retry`] directly to the coupled binary outer
/// loop on solver failure rather than swallowing retries internally.
///
/// With `allow_remesh = true`, part 1 prepares the step itself (the
/// `rho = dm/dV` reset on the first try and, when the remesh conditions
/// hold, the remesh). With `allow_remesh = false` the caller must already
/// have done both, as the binary step loop does (`DECISIONS #55`).
pub fn evolve_single_star_attempt(
    star: &mut StarModel,
    dt_try: f64,
    first_try: bool,
    allow_remesh: bool,
) -> Result<StarStepAttemptOutcome, StarError> {
    let mut extras = DefaultStarExtras;
    let state = begin_single_star_attempt_core(
        star,
        dt_try,
        first_try,
        allow_remesh,
        &mut extras,
        true,
    )?;
    finish_single_star_attempt_core(star, state, first_try, &mut extras)
}

/// Advances a single [`StarModel`] through `star_evolve_step` at trial timestep
/// `dt_try` (s), deferring `StarControls` stopping checks and binary-coupled
/// `delta_mdot_hard_limit` retries (`run_binary_support.f90:546-558`) to the
/// outer coupled binary step.
pub fn evolve_single_star_without_term_rewind(
    star: &mut StarModel,
    dt_try: f64,
    allow_remesh: bool,
) -> Result<EvolveStepReport, StarError> {
    let saved_limits = (
        star.controls.max_model_number.take(),
        std::mem::replace(&mut star.controls.max_age, 1.0e36),
        star.controls.max_age_in_seconds.take(),
        std::mem::replace(&mut star.controls.ts_stop.max_age_in_days, -1.0),
        std::mem::replace(&mut star.controls.ts_stop.when_to_stop_rtol, 1.0e99),
        std::mem::replace(&mut star.controls.ts_stop.when_to_stop_atol, 1.0e99),
        std::mem::take(&mut star.controls.xa_central_lower_limit),
        std::mem::take(&mut star.controls.xa_central_upper_limit),
        std::mem::replace(&mut star.controls.stop_near_zams, false),
        std::mem::replace(
            &mut star.controls.mix_wind.delta_mdot_hard_limit,
            -1.0,
        ),
    );

    let saved_other_wind =
        std::mem::replace(&mut star.controls.use_other_wind, false);
    star.dt = dt_try;
    star.dt_next = dt_try;
    let do_remesh = allow_remesh
        && star.controls.okay_to_remesh
        && star.controls.mesh_delta_coeff > 0.0
        && dt_try >= star.controls.mix_wind.remesh_dt_limit;
    let op_split = star.controls.op_split_burn;
    let res = match star_evolve_step(star, do_remesh, op_split, true) {
        Err(StarError::Terminated { ref reason, .. })
            if reason == "min_timestep_limit"
                && dt_try > star.controls.min_timestep_limit =>
        {
            Err(StarError::ConvergenceFailure(format!(
                "component trial reached min_timestep_limit ({:.3e} s) at binary trial dt={dt_try:.3e} s",
                star.controls.min_timestep_limit
            )))
        }
        other => other,
    };

    star.controls.use_other_wind = saved_other_wind;

    (
        star.controls.max_model_number,
        star.controls.max_age,
        star.controls.max_age_in_seconds,
        star.controls.ts_stop.max_age_in_days,
        star.controls.ts_stop.when_to_stop_rtol,
        star.controls.ts_stop.when_to_stop_atol,
        star.controls.xa_central_lower_limit,
        star.controls.xa_central_upper_limit,
        star.controls.stop_near_zams,
        star.controls.mix_wind.delta_mdot_hard_limit,
    ) = saved_limits;
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    #[test]
    fn sync_vars_for_new_step_star_refreshes_rho_only_when_flagged() {
        let ctrl = StarControls {
            initial_mass: 5.0,
            zbase: 0.02,
            ..StarControls::default()
        };
        let mut star =
            load_zams_model(ctrl, StarJobControls::default()).expect("5 Msun");
        let lnd0 = star.lnd[0];
        let orig_rho0 = star.rho[0];
        star.lnd[0] = lnd0 + 0.05;
        star.aux.need_to_setvars = false;
        sync_vars_for_new_step_star(&mut star, true)
            .expect("no-op when unflagged");
        assert!(
            (star.rho[0] - orig_rho0).abs() == 0.0,
            "rho should stay untouched when need_to_setvars=false"
        );
        assert!(star.photosphere.is_none());

        star.aux.need_to_setvars = true;
        sync_vars_for_new_step_star(&mut star, false)
            .expect("set_vars without photosphere on retry path");
        assert!(star.aux.need_to_setvars);
        let exp_rho = spyres_math::exp(lnd0 + 0.05);
        assert!(
            (star.rho[0] - exp_rho).abs() / exp_rho < 1.0e-12,
            "rho must track updated lnd after sync_vars_for_new_step_star"
        );
        assert!(star.photosphere.is_none());

        sync_vars_for_new_step_star(&mut star, true)
            .expect("set_vars with photosphere on post-remesh path");
        assert!(star.photosphere.is_some());
    }
}
