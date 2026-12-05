// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-track [`StarExtras`] implementation and adaptive age/chi-squared
//! evaluation controller (`astero/private/extras_support.f90:56-669,1012-1115`,
//! `astero/private/astero_run_support.f90:745-753`).

use std::path::Path;

use spyres_const::SECYER;
use spyres_star::controls::StarError;
use spyres_star::inlist::runner::{ExtrasDirective, StarExtras};
use spyres_star::io::report::{
    cached_photosphere_info, eval_astero_report_scalars,
};
use spyres_star::state::core_boundaries::compute_power_categories;
use spyres_star::state::model::StarModel;

use crate::eval::mode_scan::scan_and_save_mode_at_number;
use crate::eval::sample::{
    eval_model_astero_sample_with_output_root, eval_spectro_and_delta_nu_chi2,
    AsteroSampleResult,
};
use crate::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
};
use crate::search::best_report::write_best_model_artifacts;
use crate::search::driver::AsteroCaseHooks;

/// Sentinel $\chi^2$ returned to optimization drivers when an evolutionary
/// track finishes without accepting any model (`simplex_f = 1d99` in
/// `astero/private/astero_run_support.f90:745,751`).
pub(crate) const FAILED_TRACK_CHI2: f64 = 1.0e99;

pub(crate) struct AsteroTrackExtras<'a, 'h> {
    pub(crate) ctrl: &'a AsteroSearchControls,
    /// The case's own `set_constraint_value` (and `set_param`).
    pub(crate) hooks: Option<&'h mut dyn AsteroCaseHooks>,
    pub(crate) after_evolve_termination: Option<String>,
    pub(crate) params: AsteroParamSet,
    pub(crate) sample_number: usize,
    pub(crate) case_dir: &'a Path,
    pub(crate) output_root: &'a Path,
    pub(crate) best_sample: Option<AsteroSampleResult>,
    pub(crate) best_model: Option<StarModel>,
    /// Averages over the best samples of earlier tracks
    /// (`set_sample_averages`).
    pub(crate) averages: SampleAverages,
    /// `num_chi2_too_big`.
    pub(crate) bad_count: usize,
    pub(crate) astero_using_revised_max_yr_dt: bool,
    pub(crate) astero_revised_max_yr_dt: f64,
    pub(crate) astero_max_dt_next: f64,
    /// Current `constraint_value(i)` buffer initialized to `0.0` matching
    /// `astero/private/astero_run_support.f90:165`.
    pub(crate) constraint_values: [f64; MAX_CONSTRAINTS],
    /// Model number already checked by `extras_check_model` (`None` if not yet
    /// checked or after `Redo`), so `extras_after_evolve` only evaluates the
    /// final model when termination preempted `extras_check_model`.
    pub(crate) checked_model_number: Option<usize>,
    pub(crate) eval_error: Option<StarError>,
    pub(crate) just_call_my_extras: bool,
    pub(crate) current_chi2: f64,
    pub(crate) current_delta_nu_model: f64,
    pub(crate) current_surf_coef1: f64,
    pub(crate) current_surf_coef2: f64,
    /// Last evaluated module `model_order` and `model_ratios_*` state for
    /// `show_best` (`astero_def.f90:1371-1420`, never reset by
    /// `set_current_from_best` before `show_best` at `astero_run_support.f90:250-253`).
    pub(crate) module_ratios: Option<AsteroSampleResult>,
}

/// Averages of age and model number over the best-$\chi^2$ samples of the
/// tracks evaluated so far (`set_sample_averages`,
/// `astero/private/astero_run_support.f90:1045-1102`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SampleAverages {
    /// `avg_age_top_samples` (yr).
    pub(crate) age: f64,
    /// `avg_age_sigma` (yr).
    pub(crate) age_sigma: f64,
    /// `avg_model_number_top_samples`.
    pub(crate) model_number: f64,
    /// `avg_model_number_sigma`.
    pub(crate) model_number_sigma: f64,
}

impl SampleAverages {
    /// Too few samples for averages: every limit is `1d99` (`:1053-1058`).
    pub(crate) const NONE: Self = Self {
        age: 1.0e99,
        age_sigma: 1.0e99,
        model_number: 1.0e99,
        model_number_sigma: 1.0e99,
    };

    /// `set_sample_averages` over `samples` in evaluation order.
    pub(crate) fn from_samples(
        samples: &[AsteroSampleResult],
        ctrl: &AsteroSearchControls,
    ) -> Self {
        let n = samples.len().min(ctrl.max_num_samples_for_avg);
        if n < ctrl.min_num_samples_for_avg.max(2) {
            return Self::NONE;
        }
        // `set_sample_index_by_chi2`: samples in increasing chi^2.
        let mut order: Vec<usize> = (0..samples.len()).collect();
        order.sort_by(|&a, &b| samples[a].chi2.total_cmp(&samples[b].chi2));
        let (mut age, mut age2, mut mn, mut mn2) = (0.0, 0.0, 0.0, 0.0);
        for &j in &order[..n] {
            let a = samples[j].age_yr;
            let m = samples[j].model_number as f64;
            age += a;
            age2 += a * a;
            mn += m;
            mn2 += m * m;
        }
        let nf = n as f64;
        let age_sigma = ((age2 - age * age / nf) / (nf - 1.0)).max(0.0).sqrt();
        let model_number_sigma =
            ((mn2 - mn * mn / nf) / (nf - 1.0)).max(0.0).sqrt();
        Self {
            age: age / nf,
            age_sigma,
            model_number: mn / nf,
            model_number_sigma,
        }
    }
}

impl AsteroTrackExtras<'_, '_> {
    fn constraint_slot_is_read(&self, idx: usize) -> bool {
        let c = self.ctrl.indexed_constraints[idx];
        c.include || (c.sigmas_coeff != 0.0 && c.sigma > 0.0)
    }

    fn is_unset_constraint_err(err: &StarError) -> bool {
        match err {
            StarError::InvalidInput(msg) => {
                msg.contains("set_constraint_value('Rcz')")
                    && msg.contains("unset")
            }
            _ => false,
        }
    }

    /// `do_astero_extras_check_model` checking-age timestep logic
    /// (`astero/private/extras_support.f90:83-146`).
    fn apply_checking_age_dt_limit(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), ExtrasDirective> {
        if self.ctrl.num_smaller_steps_before_age_target == 0
            || self.ctrl.dt_for_smaller_steps_before_age_target <= 0.0
        {
            self.eval_error = Some(StarError::InvalidInput(String::from(
                "must set positive num_smaller_steps_before_age_target and \
                 dt_for_smaller_steps_before_age_target when checking age \
                 (astero/private/extras_support.f90:84-89)",
            )));
            return Err(ExtrasDirective::Terminate(String::from(
                "AsteroAgeControlsError",
            )));
        }
        if self.ctrl.age_target > model.star_age {
            let remaining_years = self.ctrl.age_target - model.star_age;
            if self.astero_using_revised_max_yr_dt
                && self.astero_revised_max_yr_dt > 0.0
            {
                model.controls.max_years_for_timestep =
                    self.astero_revised_max_yr_dt;
            }
            let cur_max = if model.controls.max_years_for_timestep > 0.0 {
                model.controls.max_years_for_timestep
            } else if self.ctrl.max_yrs_dt_when_cold > 0.0 {
                self.ctrl.max_yrs_dt_when_cold
            } else {
                1.0e99
            };
            let j = self.ctrl.num_smaller_steps_before_age_target as f64;
            let n_rem = (remaining_years / cur_max + 1.0e-6).floor();
            if remaining_years <= cur_max {
                model.controls.max_years_for_timestep = remaining_years;
                self.astero_using_revised_max_yr_dt = true;
                self.astero_revised_max_yr_dt =
                    model.controls.max_years_for_timestep;
                self.astero_max_dt_next =
                    model.controls.max_years_for_timestep * SECYER;
            } else if n_rem <= j {
                let prev_max_years = cur_max;
                let dt_sm = self.ctrl.dt_for_smaller_steps_before_age_target;
                let i = (remaining_years / dt_sm + 1.0e-6).floor().max(0.0);
                model.controls.max_years_for_timestep =
                    if (i + 1.0e-9) * dt_sm < remaining_years {
                        remaining_years / (i + 1.0)
                    } else if i > 0.0 {
                        remaining_years / i
                    } else {
                        remaining_years
                    };
                let min_max = prev_max_years
                    * model.controls.ts_stop.reduction_factor_for_max_timestep;
                if model.controls.max_years_for_timestep < min_max {
                    model.controls.max_years_for_timestep = min_max;
                }
                self.astero_using_revised_max_yr_dt = true;
                self.astero_revised_max_yr_dt =
                    model.controls.max_years_for_timestep;
                if model.dt_next / SECYER
                    > model.controls.max_years_for_timestep
                {
                    self.astero_max_dt_next =
                        model.controls.max_years_for_timestep * SECYER;
                }
            }
        } else if self.ctrl.include_age_in_chi2_spectro {
            let dt_sm = self.ctrl.dt_for_smaller_steps_before_age_target;
            if (model.controls.max_years_for_timestep - dt_sm).abs()
                > dt_sm * 1.0e-2
            {
                self.eval_error = Some(StarError::InvalidInput(format!(
                    "bad max_years_for_timestep ({}) vs \
                     dt_for_smaller_steps_before_age_target ({dt_sm}) \
                     (astero/private/extras_support.f90:138-145)",
                    model.controls.max_years_for_timestep
                )));
                return Err(ExtrasDirective::Terminate(String::from(
                    "AsteroBadMaxYearsTimestep",
                )));
            }
        }
        Ok(())
    }

    /// Redo the step with `dt = max_yrs` and hold the timestep for 10
    /// models (`s% dt = max_yrs*secyer; s% timestep_hold = model_number +
    /// 10`, `astero/private/extras_support.f90:301-308`).
    fn redo_with_max_years(
        model: &mut StarModel,
        max_yrs: f64,
    ) -> ExtrasDirective {
        model.dt = max_yrs * SECYER;
        model.aux.step_hist.timestep_hold = model.model_number + 10;
        ExtrasDirective::Redo
    }

    /// Frequencies, ratios and chi^2 of `model`; an evaluation error
    /// terminates the track and is reported by the caller.
    fn eval_sample(
        &mut self,
        model: &StarModel,
        values: &[f64; MAX_CONSTRAINTS],
    ) -> Result<AsteroSampleResult, ExtrasDirective> {
        eval_model_astero_sample_with_output_root(
            model,
            self.ctrl,
            values,
            self.params,
            self.sample_number,
            self.case_dir,
            self.output_root,
        )
        .map_err(|e| {
            self.eval_error = Some(e);
            ExtrasDirective::Terminate(String::from("AsteroSampleEvalError"))
        })
    }

    /// `constraint_value(i)` for every named constraint, from the case's
    /// `set_constraint_value` (`astero/private/extras_support.f90:204-209`);
    /// unnamed slots keep the `0.0` initial `constraint_value` buffer
    /// (`astero_run_support.f90:165`).
    ///
    /// Upstream `astero/work/src/run_star_extras.f90:96-105` leaves `val`
    /// unset (with `ierr = 0`) when `'Rcz'` finds no convective-zone base in
    /// `0.25..0.9 Rsun`. Case hooks raise an unset error on that branch so any
    /// slot actually read (`include_constraint_in_chi2_spectro` or active
    /// `sigmas_coeff`) aborts loudly, whereas unused slots leave
    /// `constraint_values[i]` unchanged. Unknown column errors from
    /// `star_get_history_output`
    /// (`astero/work/src/run_star_extras.f90:108-109`) always abort.
    pub(crate) fn eval_constraint_values(
        &mut self,
        model: &StarModel,
    ) -> Result<[f64; MAX_CONSTRAINTS], StarError> {
        for (i, raw) in self.ctrl.constraint_names.iter().enumerate() {
            let name = raw.trim();
            if name.is_empty() {
                continue;
            }
            let slot_used = self.constraint_slot_is_read(i);
            let res = {
                let hook = self.hooks.as_deref_mut().ok_or_else(|| {
                    StarError::InvalidInput(format!(
                        "astero constraint '{name}' needs the case's \
                         set_constraint_value from its run_star_extras.f90 \
                         (astero/private/extras_support.f90:204-209), but no \
                         case hook was supplied"
                    ))
                })?;
                hook.set_constraint_value(model, self.ctrl, name)
            };
            match res {
                Ok(val) => self.constraint_values[i] = val,
                Err(err)
                    if !slot_used && Self::is_unset_constraint_err(&err) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(self.constraint_values)
    }

    /// `check_too_many_bad` (`astero/private/extras_support.f90:492-502`).
    fn check_too_many_bad(&mut self) -> ExtrasDirective {
        if self.best_sample.as_ref().is_some_and(|b| b.chi2 > 0.0) {
            self.bad_count += 1;
            if self.bad_count > self.ctrl.limit_num_chi2_too_big {
                return ExtrasDirective::Terminate(String::from(
                    "limit_num_chi2_too_big",
                ));
            }
            return ExtrasDirective::KeepGoing;
        }
        self.bad_count = 0;
        ExtrasDirective::KeepGoing
    }

    /// `final_checks` age stops (`astero/private/extras_support.f90:506-513`),
    /// tested after the model's chi^2 has been evaluated and the best sample
    /// saved (`:491-495`).
    fn final_age_stop(&self, model: &StarModel) -> Option<&'static str> {
        if self.ctrl.include_age_in_chi2_spectro
            && self
                .ctrl
                .max_age_for_chi2
                .is_some_and(|m| model.star_age >= m)
        {
            return Some("max_age_for_chi2");
        }
        if self.ctrl.eval_chi2_at_target_age_only
            && model.star_age >= self.ctrl.age_target
        {
            return Some("age_target");
        }
        None
    }

    /// `save_best_info` followed by `final_checks`
    /// (`astero/private/extras_support.f90:481-486, 505-531`).
    fn save_best_and_final_checks(
        &mut self,
        model: &StarModel,
        sample: &AsteroSampleResult,
    ) -> ExtrasDirective {
        // `if (best_chi2 <= 0 .or. chi2 < best_chi2) call save_best_info(s)`.
        if self
            .best_sample
            .as_ref()
            .is_none_or(|b| b.chi2 <= 0.0 || sample.chi2 < b.chi2)
        {
            self.best_sample = Some(sample.clone());
            self.best_model = Some(model.clone());
        }
        // `final_checks`: the age stops set `terminate` and the chi^2 checks
        // below still run.
        let mut directive = match self.final_age_stop(model) {
            Some(reason) => ExtrasDirective::Terminate(String::from(reason)),
            None => ExtrasDirective::KeepGoing,
        };
        let Some(best_chi2) = self
            .best_sample
            .as_ref()
            .map(|b| b.chi2)
            .filter(|&c| c > 0.0)
        else {
            return directive;
        };
        if best_chi2 <= self.ctrl.chi2_search_limit1
            && sample.chi2 >= self.ctrl.chi2_search_limit2
        {
            return ExtrasDirective::Terminate(String::from(
                "chi2_search_limit2",
            ));
        }
        if sample.chi2 >= self.ctrl.chi2_relative_increase_limit * best_chi2 {
            self.bad_count += 1;
            if self.bad_count > self.ctrl.limit_num_chi2_too_big {
                directive = ExtrasDirective::Terminate(String::from(
                    "limit_num_chi2_too_big",
                ));
            }
            return directive;
        }
        self.bad_count = 0;
        directive
    }

    fn check_limits(
        &self,
        dnu_uhz: f64,
        values: &[f64; MAX_CONSTRAINTS],
    ) -> Option<String> {
        // Upstream `check_limits` tests only the `delta_nu` and constraint
        // limits (`astero/private/extras_support.f90:621-667`). The age stops
        // are in `final_checks`, after the model's chi^2 has been saved; see
        // `final_age_stop`.
        let check1 =
            |val: f64, tgt: f64, sig: f64, coeff: f64| -> (bool, f64) {
                if coeff == 0.0 || sig <= 0.0 {
                    return (false, 0.0);
                }
                let lim = tgt + sig * coeff;
                (
                    (coeff > 0.0 && val > lim) || (coeff < 0.0 && val < lim),
                    lim,
                )
            };
        if self.ctrl.delta_nu > 0.0 {
            let (hit, lim) = check1(
                dnu_uhz,
                self.ctrl.delta_nu,
                self.ctrl.delta_nu_sigma,
                self.ctrl.sigmas_coeff_for_delta_nu_limit,
            );
            if hit {
                return Some(String::from("delta_nu_limit"));
            }
            if self.ctrl.trace_limits
                && self.ctrl.sigmas_coeff_for_delta_nu_limit != 0.0
                && self.ctrl.delta_nu_sigma > 0.0
            {
                println!("delta_nu_model={dnu_uhz:.6} delta_nu_limit={lim:.6}");
            }
        }
        // `do i = 1, max_constraints` (`extras_support.f90:645-665`).
        for (i, c) in self.ctrl.indexed_constraints.iter().enumerate() {
            let (hit, lim) =
                check1(values[i], c.target, c.sigma, c.sigmas_coeff);
            let raw_name = self.ctrl.constraint_names[i].trim();
            let label = if raw_name.is_empty() {
                format!("constraint_{}", i + 1)
            } else {
                String::from(raw_name)
            };
            if hit {
                return Some(format!("{label}_limit"));
            }
            if self.ctrl.trace_limits && c.sigmas_coeff != 0.0 && c.sigma > 0.0
            {
                println!(
                    "constraint_value({i})={:.6} constraint_limit={lim:.6}",
                    values[i]
                );
            }
        }
        None
    }

    fn record_eval_error(&mut self, err: StarError) -> ExtrasDirective {
        let msg = err.to_string();
        self.eval_error = Some(err);
        ExtrasDirective::Error(msg)
    }

    fn run_check_model_core(
        &mut self,
        model: &mut StarModel,
    ) -> ExtrasDirective {
        // `do_astero_extras_check_model`
        // (`astero/private/extras_support.f90:56-669`), in upstream's order.
        // `:73-76`: reset chi2 and delta_nu_model each step; `surf_coef1/2`
        // stay untouched until `get_freq_corr` overwrites them.
        self.current_chi2 = -1.0;
        self.current_delta_nu_model = -1.0;
        self.astero_max_dt_next = 1.0e99;
        let checking_age = self.ctrl.eval_chi2_at_target_age_only
            || self.ctrl.include_age_in_chi2_spectro;
        if checking_age {
            if let Err(dir) = self.apply_checking_age_dt_limit(model) {
                return dir;
            }
        } else {
            // `:147-150`: every model starts "cold"; the limits below raise
            // the timestep class again when the model passes them.
            if self
                .ctrl
                .min_age_for_chi2
                .is_some_and(|m| model.star_age < m)
            {
                return ExtrasDirective::KeepGoing;
            }
            model.controls.max_years_for_timestep =
                self.ctrl.max_yrs_dt_when_cold;
        }
        if self.ctrl.include_age_in_chi2_spectro
            && self
                .ctrl
                .min_age_for_chi2
                .is_some_and(|m| model.star_age < m)
        {
            // `:152`.
            return ExtrasDirective::KeepGoing;
        }
        if self.ctrl.eval_chi2_at_target_age_only
            && model.star_age < self.ctrl.age_target
        {
            // `:153`.
            return ExtrasDirective::KeepGoing;
        }

        // `:155-156,172-175`: `delta_nu_model = s% delta_nu` and
        // `L_nuc_burn_total < L_phot * Lnuc_div_L_limit`, reading cached
        // `s% L_phot` (`star/private/report.f90:327` before
        // `extras_check_model` at `star/job/run_star_support.f90:211-212`).
        let phot = match cached_photosphere_info(model) {
            Ok(p) => p,
            Err(e) => return self.record_eval_error(e),
        };
        let (_, report_delta_nu, _, _) =
            eval_astero_report_scalars(model, &phot);
        self.current_delta_nu_model = report_delta_nu;

        let powers = match compute_power_categories(model) {
            Ok(p) => p,
            Err(e) => {
                self.eval_error = Some(e);
                return ExtrasDirective::Terminate(String::from(
                    "AsteroPowerCategoriesError",
                ));
            }
        };
        if powers.power_nuc_burn < phot.l_lsun * self.ctrl.lnuc_div_l_limit
            || model.star_age < self.ctrl.min_age_limit
        {
            return ExtrasDirective::KeepGoing;
        }

        if !checking_age {
            // `:177-200`: stop a track that is older, or has more models,
            // than the best samples so far by the configured margins.
            let age_limit = self.averages.age
                + self.ctrl.avg_age_sigma_limit * self.averages.age_sigma;
            if model.star_age > age_limit {
                return ExtrasDirective::Terminate(String::from(
                    "star age > limit from top samples",
                ));
            }
            let model_limit = self.averages.model_number
                + self.ctrl.avg_model_number_sigma_limit
                    * self.averages.model_number_sigma;
            if (model.model_number as f64) > model_limit {
                return ExtrasDirective::Terminate(String::from(
                    "model number > limit from top samples",
                ));
            }
        }

        // Constraint values are set before `check_limits` (`:204-212`).
        let values = match self.eval_constraint_values(model) {
            Ok(v) => v,
            Err(e) => {
                self.eval_error = Some(e);
                return ExtrasDirective::Terminate(String::from(
                    "AsteroConstraintError",
                ));
            }
        };
        let (chi2_sp, chi2_dnu, dnu_uhz) =
            match eval_spectro_and_delta_nu_chi2(model, self.ctrl, &values) {
                Ok(res) => res,
                Err(e) => return self.record_eval_error(e),
            };
        if let Some(reason) = self.check_limits(dnu_uhz, &values) {
            return ExtrasDirective::Terminate(reason);
        }
        // `:214-225`: a bad `chi2_spectro` terminates the track.
        if !chi2_sp.is_finite() {
            return ExtrasDirective::Terminate(String::from(
                "bad chi2_spectro",
            ));
        }

        // `chi2_seismo_fraction <= 0` (`:266-280`): no frequencies are
        // needed, and the model is scored and saved before, and without, the
        // spectroscopic and `delta_nu` limits below.
        if self.ctrl.weights.chi2_seismo_fraction <= 0.0 {
            let sample = match self.eval_sample(model, &values) {
                Ok(s) => s,
                Err(dir) => return dir,
            };
            self.current_delta_nu_model = sample.delta_nu_uhz;
            if sample.chi2 < FAILED_TRACK_CHI2 {
                self.current_chi2 = sample.chi2;
            }
            if let Err(e) = scan_and_save_mode_at_number(
                model,
                self.ctrl,
                self.case_dir,
                self.output_root,
            ) {
                self.eval_error = Some(e);
                return ExtrasDirective::Terminate(String::from(
                    "AsteroModeSaveError",
                ));
            }
            let directive = self.save_best_and_final_checks(model, &sample);
            if sample.chi2 < self.ctrl.chi2_radial_limit && !checking_age {
                model.controls.max_years_for_timestep =
                    self.ctrl.max_yrs_dt_when_warm;
            }
            return directive;
        }

        // `:282-296`: a bad model counts towards `limit_num_chi2_too_big`.
        if chi2_sp > self.ctrl.chi2_spectroscopic_limit
            || chi2_dnu > self.ctrl.chi2_delta_nu_limit
        {
            return self.check_too_many_bad();
        }

        // `:299-322`: passing the spectroscopic and `delta_nu` limits makes
        // the model "warm" and then "hot"; a step longer than either limit
        // is redone with that limit.
        if !checking_age {
            for max_yrs in [
                self.ctrl.max_yrs_dt_when_warm,
                self.ctrl.max_yrs_dt_when_hot,
            ] {
                model.controls.max_years_for_timestep = max_yrs;
                if model.dt > max_yrs * SECYER {
                    return Self::redo_with_max_years(model, max_yrs);
                }
            }
        }

        // `:324-444`: frequencies, ratios and chi^2. A model whose
        // required modes cannot all be found (or whose radial chi^2 exceeds
        // `chi2_radial_limit` while non-radial modes are required,
        // `get_radial`, `:590-594`) counts as a bad model. Note that
        // `get_one_el_info(0)` + `get_freq_corr` (`:357,377,558`) still
        // update `delta_nu_model` and `surf_coef1/2` even if `chi2_radial`
        // exceeds the radial limit or `l=1..3` matching fails.
        let sample = match self.eval_sample(model, &values) {
            Ok(s) => s,
            Err(dir) => return dir,
        };
        self.current_delta_nu_model = sample.delta_nu_uhz;
        if sample.freq_corr_applied {
            self.current_surf_coef1 = sample.surf_coef1;
            self.current_surf_coef2 = sample.surf_coef2;
        }
        if !sample.model_r01.is_empty() || !sample.model_r02.is_empty() {
            self.module_ratios = Some(sample.clone());
        } else if let Some(prev) = self.module_ratios.as_mut() {
            for (dst, src) in
                prev.model_orders.iter_mut().zip(&sample.model_orders)
            {
                if !src.is_empty() {
                    dst.clone_from(src);
                }
            }
        }
        if sample.chi2 >= FAILED_TRACK_CHI2 {
            return self.check_too_many_bad();
        }
        self.current_chi2 = sample.chi2;

        // `:445-479`: smaller timesteps as chi^2 falls.
        if !checking_age {
            for (chi2_limit, max_yrs) in [
                (
                    self.ctrl.chi2_limit_for_smallest_timesteps,
                    self.ctrl.max_yrs_dt_chi2_smallest_limit,
                ),
                (
                    self.ctrl.chi2_limit_for_smaller_timesteps,
                    self.ctrl.max_yrs_dt_chi2_smaller_limit,
                ),
                (
                    self.ctrl.chi2_limit_for_small_timesteps,
                    self.ctrl.max_yrs_dt_chi2_small_limit,
                ),
            ] {
                if sample.chi2 <= chi2_limit {
                    model.controls.max_years_for_timestep = max_yrs;
                    if model.dt > max_yrs * SECYER {
                        return Self::redo_with_max_years(model, max_yrs);
                    }
                    break;
                }
            }
        }

        self.save_best_and_final_checks(model, &sample)
    }
}

impl StarExtras for AsteroTrackExtras<'_, '_> {
    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let dir = self.run_check_model_core(model);
        self.checked_model_number = if matches!(dir, ExtrasDirective::Redo) {
            None
        } else {
            Some(model.model_number)
        };
        dir
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        model.dt_next = model.dt_next.min(self.astero_max_dt_next);
        ExtrasDirective::KeepGoing
    }

    fn extra_history_columns(&self, _model: &StarModel) -> Vec<(String, f64)> {
        // `astero_data_for_extra_history_columns`
        // (`astero/private/extras_support.f90:1012-1077`): five columns
        // appended in exact upstream order when `!astero_just_call_my_extras_check_model`.
        if self.just_call_my_extras {
            return Vec::new();
        }
        vec![
            (String::from("chi2"), self.current_chi2),
            (String::from("delta_nu"), self.ctrl.delta_nu),
            (String::from("delta_nu_model"), self.current_delta_nu_model),
            (
                self.ctrl.surf_coef1_name.trim().to_string(),
                self.current_surf_coef1,
            ),
            (
                self.ctrl.surf_coef2_name.trim().to_string(),
                self.current_surf_coef2,
            ),
        ]
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        // `astero_extras_after_evolve` (`astero/private/extras_support.f90:1109-1115`)
        // evaluates `do_astero_extras_check_model` when evolution stopped on an
        // early limit (`max_age`, `max_model_number`) before `extras_check_model`
        // ran on the final model.
        let needs_final_check = (self.ctrl.eval_chi2_at_target_age_only
            && model.star_age >= self.ctrl.age_target)
            || (self.ctrl.include_age_in_chi2_spectro
                && self
                    .ctrl
                    .max_age_for_chi2
                    .is_some_and(|m| model.star_age >= m))
            || self.ctrl.save_info_for_last_model;
        if needs_final_check
            && self.checked_model_number != Some(model.model_number)
        {
            let _ = self.run_check_model_core(model);
            self.checked_model_number = Some(model.model_number);
            if let Some(err) = self.eval_error.take() {
                return Err(err);
            }
        }
        // `save_best_info` writes the `best_model_*` files during the track,
        // so they exist before `extras_after_evolve` runs
        // (`extras_support.f90:780-858,1116`). Cases such as
        // `astero/test_suite/fast_scan_grid/src/run_star_extras.f90:205-244`
        // move them to `sample_<N>.*` from that routine.
        let results_dir =
            self.output_root.join(&self.ctrl.astero_results_directory);
        if let Some(ref best_model) = self.best_model {
            write_best_model_artifacts(
                &results_dir,
                self.ctrl,
                best_model,
                self.case_dir,
            )?;
        }
        let best_chi2 = self.best_sample.as_ref().map_or(-1.0, |b| b.chi2);
        if let Some(hook) = self.hooks.as_deref_mut() {
            if let Some(code) = hook.extras_after_evolve_for_sample(
                model,
                best_chi2,
                self.ctrl,
                &results_dir,
                self.sample_number,
            )? {
                let trimmed = code.trim();
                if trimmed.is_empty() {
                    return Err(StarError::InvalidInput(String::from(
                        "astero extras_after_evolve returned empty \
                         termination code",
                    )));
                }
                self.after_evolve_termination = Some(trimmed.to_string());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use spyres_const::SECYER;
    use spyres_star::controls::{
        AtmOption, AtmTTauOpacity, AtmTTauRelation, StarControls, StarError,
        StarJobControls,
    };
    use spyres_star::inlist::parser::InlistBundle;
    use spyres_star::inlist::runner::{ExtrasDirective, StarExtras};
    use spyres_star::state::model::StarModel;
    use spyres_star::{load_zams_model, set_hydro_vars};

    use super::{AsteroTrackExtras, SampleAverages, FAILED_TRACK_CHI2};
    use crate::eval::sample::AsteroSampleResult;
    use crate::inlist::controls::{
        AsteroSearchControls, SpectroConstraint, MAX_CONSTRAINTS,
    };
    use crate::search::driver::AsteroCaseHooks;

    struct ScriptedHooks {
        rcz_result: Result<f64, &'static str>,
        calls: usize,
    }

    impl AsteroCaseHooks for ScriptedHooks {
        fn set_param(
            &mut self,
            _bundle: &mut InlistBundle,
            _ctrl: &AsteroSearchControls,
            _name: &str,
            _val: f64,
        ) -> Result<(), StarError> {
            Ok(())
        }

        fn set_constraint_value(
            &mut self,
            model: &StarModel,
            _ctrl: &AsteroSearchControls,
            name: &str,
        ) -> Result<f64, StarError> {
            self.calls += 1;
            match name {
                "Teff" => Ok(model.teff),
                "Rcz" => self
                    .rcz_result
                    .map_err(|msg| StarError::InvalidInput(String::from(msg))),
                other => Err(StarError::InvalidInput(format!(
                    "unknown history column '{other}'"
                ))),
            }
        }
    }

    fn zams_model() -> StarModel {
        let controls = StarControls {
            zbase: 0.02,
            calculate_brunt_n2: true,
            atm_option: AtmOption::TTau,
            atm_t_tau_relation: AtmTTauRelation::Eddington,
            atm_t_tau_opacity: AtmTTauOpacity::Fixed,
            ..StarControls::default()
        };
        let mut model = load_zams_model(controls, StarJobControls::default())
            .expect("zams");
        set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
        spyres_star::io::report::set_phot_info(&mut model);
        model
    }

    fn make_extras<'a, 'h>(
        ctrl: &'a AsteroSearchControls,
        hooks: &'h mut ScriptedHooks,
        root: &'a Path,
    ) -> AsteroTrackExtras<'a, 'h> {
        AsteroTrackExtras {
            ctrl,
            hooks: Some(hooks),
            after_evolve_termination: None,
            params: ctrl.first_params(),
            sample_number: 1,
            case_dir: root,
            output_root: root,
            best_sample: None,
            best_model: None,
            averages: SampleAverages::NONE,
            bad_count: 0,
            astero_using_revised_max_yr_dt: false,
            astero_revised_max_yr_dt: 1.0e8,
            astero_max_dt_next: 1.0e99,
            constraint_values: [0.0; MAX_CONSTRAINTS],
            checked_model_number: None,
            eval_error: None,
            just_call_my_extras: false,
            current_chi2: 0.0,
            current_delta_nu_model: 0.0,
            current_surf_coef1: 0.0,
            current_surf_coef2: 0.0,
            module_ratios: None,
        }
    }

    fn sample(
        chi2: f64,
        age_yr: f64,
        model_number: usize,
    ) -> AsteroSampleResult {
        AsteroSampleResult {
            sample_number: 1,
            params: AsteroSearchControls::default().first_params(),
            model_number,
            age_yr,
            teff: 5777.0,
            logg: 4.44,
            log_l: 0.0,
            log_r: 0.0,
            constraint_values: [f64::NAN; MAX_CONSTRAINTS],
            delta_nu_uhz: 0.0,
            nu_max_uhz: 0.0,
            a_div_r: 0.0,
            correction_r: 0.0,
            chi2,
            chi2_seismo: FAILED_TRACK_CHI2,
            chi2_spectro: FAILED_TRACK_CHI2,
            chi2_radial: FAILED_TRACK_CHI2,
            chi2_r010: 0.0,
            chi2_r02: 0.0,
            model_freqs: Default::default(),
            model_freqs_corr: Default::default(),
            model_inertias: Default::default(),
            model_orders: Default::default(),
            surf_coef1: 0.0,
            surf_coef2: 0.0,
            ratios_n: 0,
            ratios_l0_first: 0,
            ratios_l1_first: 0,
            obs_r01: Vec::new(),
            obs_r01_sigmas: Vec::new(),
            model_r01: Vec::new(),
            obs_r10: Vec::new(),
            obs_r10_sigmas: Vec::new(),
            model_r10: Vec::new(),
            obs_r02: Vec::new(),
            obs_r02_sigmas: Vec::new(),
            model_r02: Vec::new(),
            model_freqs_alt_up: Default::default(),
            model_freqs_corr_alt_up: Default::default(),
            model_inertias_alt_up: Default::default(),
            model_orders_alt_up: Default::default(),
            model_freqs_alt_down: Default::default(),
            model_freqs_corr_alt_down: Default::default(),
            model_inertias_alt_down: Default::default(),
            model_orders_alt_down: Default::default(),
            op_code: None,
            freq_corr_applied: false,
        }
    }

    /// Averages over the 3 best of 4 samples by chi^2; sigma is the sample
    /// standard deviation (`astero_run_support.f90:1045-1102`).
    #[test]
    fn sample_averages_use_the_best_samples_by_chi2() {
        let ctrl = AsteroSearchControls {
            min_num_samples_for_avg: 2,
            max_num_samples_for_avg: 3,
            ..AsteroSearchControls::default()
        };
        let rows = [
            (4.0, 100.0, 10),
            (1.0, 200.0, 20),
            (2.0, 400.0, 40),
            (3.0, 600.0, 60),
        ];
        let samples: Vec<_> =
            rows.iter().map(|&(c, a, m)| sample(c, a, m)).collect();
        let avg = SampleAverages::from_samples(&samples, &ctrl);
        // Best three: ages 200, 400, 600 (model numbers 20, 40, 60).
        assert_eq!(avg.age, 400.0);
        assert_eq!(avg.age_sigma, 200.0);
        assert_eq!(avg.model_number, 40.0);
        assert_eq!(avg.model_number_sigma, 20.0);
        let few = SampleAverages::from_samples(&samples[..1], &ctrl);
        assert_eq!(few.age, 1.0e99);
        assert_eq!(few.model_number_sigma, 1.0e99);
    }

    /// Verifies `checking_age` runs in `extras_check_model`, never clamps sub-
    /// 1-yr `remaining_years` to `1.0`, leaves `model.dt` untouched, and lets
    /// `extras_finish_step` enforce `astero_max_dt_next` (`extras_support.f90:90-102,935`).
    #[test]
    fn checking_age_subyear_remaining_not_clamped_and_finish_caps_dt_next() {
        let ctrl = AsteroSearchControls {
            eval_chi2_at_target_age_only: true,
            age_target: 100.25,
            num_smaller_steps_before_age_target: 50,
            dt_for_smaller_steps_before_age_target: 1.0,
            ..AsteroSearchControls::default()
        };

        let mut model = zams_model();
        model.model_number = 5;
        model.star_age = 100.0;
        model.controls.max_years_for_timestep = 10.0;
        model.dt = 10.0 * SECYER;
        model.dt_next = 10.0 * SECYER;

        let root = std::env::temp_dir();
        let mut hooks = ScriptedHooks {
            rcz_result: Ok(0.71),
            calls: 0,
        };
        let mut extras = make_extras(&ctrl, &mut hooks, &root);

        assert!(matches!(
            extras.extras_start_step(&mut model),
            ExtrasDirective::KeepGoing
        ));
        assert!(matches!(
            extras.extras_check_model(&mut model),
            ExtrasDirective::KeepGoing
        ));
        assert!(
            (model.controls.max_years_for_timestep - 0.25).abs() <= 1.0e-12
        );
        assert!((model.dt - 10.0 * SECYER).abs() <= 1.0);
        assert!((extras.astero_max_dt_next - 0.25 * SECYER).abs() <= 1.0);
        assert_eq!(extras.checked_model_number, Some(5));

        assert!(matches!(
            extras.extras_finish_step(&mut model),
            ExtrasDirective::KeepGoing
        ));
        assert!((model.dt_next - 0.25 * SECYER).abs() <= 1.0);
    }

    /// Verifies `checking_age` smooth step decay (`n <= j`) and `extras_after_evolve`
    /// scoring when `do_check_limits` preempts `extras_check_model`
    /// (`extras_support.f90:103-134,1109-1115`).
    #[test]
    fn checking_age_decay_and_after_evolve_when_check_model_bypassed() {
        let mut ctrl = AsteroSearchControls {
            eval_chi2_at_target_age_only: true,
            age_target: 1000.0,
            num_smaller_steps_before_age_target: 50,
            dt_for_smaller_steps_before_age_target: 2.0,
            min_age_limit: 0.0,
            lnuc_div_l_limit: 0.0,
            ..AsteroSearchControls::default()
        };
        ctrl.weights.chi2_seismo_fraction = 0.0;
        ctrl.constraint_names[0] = String::from("Teff");
        ctrl.indexed_constraints[0] = SpectroConstraint {
            include: true,
            target: 5777.0,
            sigma: 65.0,
            sigmas_coeff: 0.0,
        };

        let mut model = zams_model();
        model.model_number = 6;
        model.star_age = 900.0;
        model.controls.max_years_for_timestep = 10.0;
        model.controls.ts_stop.reduction_factor_for_max_timestep = 0.98;
        model.dt_next = 10.0 * SECYER;

        let root = std::env::temp_dir();
        let mut hooks = ScriptedHooks {
            rcz_result: Ok(0.71),
            calls: 0,
        };
        let mut extras = make_extras(&ctrl, &mut hooks, &root);

        assert!(matches!(
            extras.extras_check_model(&mut model),
            ExtrasDirective::KeepGoing
        ));
        assert!((model.controls.max_years_for_timestep - 9.8).abs() <= 1.0e-12);
        assert!((extras.astero_max_dt_next - 9.8 * SECYER).abs() <= 1.0);
        assert!(extras.best_sample.is_none());

        // Simulate `max_age` termination on model 7 bypassing `extras_check_model`.
        model.model_number = 7;
        model.star_age = 1000.0;
        extras
            .extras_after_evolve(&mut model)
            .expect("extras_after_evolve scores final target-age model");
        let best = extras.best_sample.as_ref().expect("best_sample saved");
        assert_eq!(best.model_number, 7);
        assert!((best.age_yr - 1000.0).abs() <= 1.0e-12);
        assert_eq!(extras.checked_model_number, Some(7));

        // Re-invoking `extras_after_evolve` on an already checked model is a no-op.
        extras
            .extras_after_evolve(&mut model)
            .expect("idempotent extras_after_evolve");
        assert_eq!(hooks.calls, 1);
    }

    /// Verifies `eval_constraint_values` preserves prior buffer entries only
    /// when an inactive `'Rcz'` slot leaves `val` unset, while active slots
    /// and unknown columns always abort (`astero_run_support.f90:165`,
    /// `extras_support.f90:204-209`).
    #[test]
    fn eval_constraint_values_preserves_prior_only_on_unused_unset_rcz() {
        let mut ctrl = AsteroSearchControls::default();
        ctrl.constraint_names[5] = String::from("Rcz");
        let model = zams_model();
        let root = std::env::temp_dir();

        {
            let mut hooks = ScriptedHooks {
                rcz_result: Err(
                    "set_constraint_value('Rcz'): no convective-zone base \
                     between 0.25 and 0.9 Rsun, so upstream leaves val unset",
                ),
                calls: 0,
            };
            let mut extras = make_extras(&ctrl, &mut hooks, &root);
            let vals = extras
                .eval_constraint_values(&model)
                .expect("inactive unset Rcz retains 0.0");
            assert!((vals[5] - 0.0).abs() <= 1.0e-15);

            extras.constraint_values[5] = 0.712;
            let vals2 = extras
                .eval_constraint_values(&model)
                .expect("inactive unset Rcz retains prior 0.712");
            assert!((vals2[5] - 0.712).abs() <= 1.0e-15);
        }

        // Making the slot read (include or limit) must reject the same unset error.
        ctrl.indexed_constraints[5].include = true;
        {
            let mut hooks = ScriptedHooks {
                rcz_result: Err("set_constraint_value('Rcz'): val left unset"),
                calls: 0,
            };
            let mut extras = make_extras(&ctrl, &mut hooks, &root);
            assert!(extras.eval_constraint_values(&model).is_err());
        }

        // Unknown column name must fail even when slot is inactive.
        ctrl.indexed_constraints[5].include = false;
        ctrl.constraint_names[5] = String::from("bogus_col");
        let mut hooks = ScriptedHooks {
            rcz_result: Ok(0.71),
            calls: 0,
        };
        let mut extras = make_extras(&ctrl, &mut hooks, &root);
        assert!(extras.eval_constraint_values(&model).is_err());
    }

    struct AfterEvolveCaptureHooks {
        seen_best_chi2: Vec<f64>,
        response: Result<Option<String>, StarError>,
    }

    impl AsteroCaseHooks for AfterEvolveCaptureHooks {
        fn set_param(
            &mut self,
            _bundle: &mut InlistBundle,
            _ctrl: &AsteroSearchControls,
            _name: &str,
            _val: f64,
        ) -> Result<(), StarError> {
            Ok(())
        }

        fn set_constraint_value(
            &mut self,
            _model: &StarModel,
            _ctrl: &AsteroSearchControls,
            _name: &str,
        ) -> Result<f64, StarError> {
            Ok(0.0)
        }

        fn extras_after_evolve(
            &mut self,
            _model: &StarModel,
            best_chi2: f64,
        ) -> Result<Option<String>, StarError> {
            self.seen_best_chi2.push(best_chi2);
            self.response.clone()
        }
    }

    fn make_after_evolve_test_extras<'a, 'h>(
        ctrl: &'a AsteroSearchControls,
        hooks: &'h mut AfterEvolveCaptureHooks,
        root: &'a Path,
        best_sample: Option<AsteroSampleResult>,
    ) -> AsteroTrackExtras<'a, 'h> {
        AsteroTrackExtras {
            ctrl,
            hooks: Some(hooks),
            after_evolve_termination: None,
            params: ctrl.first_params(),
            sample_number: 1,
            case_dir: root,
            output_root: root,
            best_sample,
            best_model: None,
            averages: SampleAverages::NONE,
            bad_count: 0,
            astero_using_revised_max_yr_dt: false,
            astero_revised_max_yr_dt: 1.0e8,
            astero_max_dt_next: 1.0e99,
            constraint_values: [0.0; MAX_CONSTRAINTS],
            checked_model_number: None,
            eval_error: None,
            just_call_my_extras: false,
            current_chi2: 0.0,
            current_delta_nu_model: 0.0,
            current_surf_coef1: 0.0,
            current_surf_coef2: 0.0,
            module_ratios: None,
        }
    }

    #[test]
    fn test_extras_after_evolve_receives_best_chi2_and_sets_termination() {
        let ctrl = AsteroSearchControls::default();
        let root = Path::new(".");
        let mut model = StarModel::new(
            4,
            vec![1],
            spyres_star::controls::StarJobControls::default(),
            spyres_star::controls::StarControls::default(),
        );

        let mut no_sample_hooks = AfterEvolveCaptureHooks {
            seen_best_chi2: Vec::new(),
            response: Ok(None),
        };
        {
            let mut extras = make_after_evolve_test_extras(
                &ctrl,
                &mut no_sample_hooks,
                root,
                None,
            );
            StarExtras::extras_after_evolve(&mut extras, &mut model)
                .expect("Ok(None) must succeed");
            assert_eq!(extras.after_evolve_termination, None);
        }
        assert_eq!(no_sample_hooks.seen_best_chi2, vec![-1.0]);

        let mut xtra1_hooks = AfterEvolveCaptureHooks {
            seen_best_chi2: Vec::new(),
            response: Ok(Some(String::from("  xtra1  "))),
        };
        {
            let mut extras = make_after_evolve_test_extras(
                &ctrl,
                &mut xtra1_hooks,
                root,
                Some(sample(2.800_488, 4.57e9, 734)),
            );
            StarExtras::extras_after_evolve(&mut extras, &mut model)
                .expect("xtra1 must succeed");
            assert_eq!(
                extras.after_evolve_termination.as_deref(),
                Some("xtra1")
            );
        }
        assert_eq!(xtra1_hooks.seen_best_chi2, vec![2.800_488]);

        let mut empty_hooks = AfterEvolveCaptureHooks {
            seen_best_chi2: Vec::new(),
            response: Ok(Some(String::from("   "))),
        };
        let mut extras = make_after_evolve_test_extras(
            &ctrl,
            &mut empty_hooks,
            root,
            Some(sample(2.8, 4.57e9, 734)),
        );
        let err = StarExtras::extras_after_evolve(&mut extras, &mut model)
            .expect_err("blank termination code must fail");
        assert!(matches!(err, StarError::InvalidInput(_)));
    }

    /// Hook that records the search state `extras_after_evolve_for_sample`
    /// receives and moves `best_model_save_model_filename` to
    /// `sample_<NNNN>.mod` like `fast_scan_grid`'s `extras_after_evolve`
    /// (`astero/test_suite/fast_scan_grid/src/run_star_extras.f90:205-244`).
    struct MoveBestModelHooks {
        calls: Vec<(PathBuf, usize, bool)>,
    }

    impl AsteroCaseHooks for MoveBestModelHooks {
        fn set_param(
            &mut self,
            _bundle: &mut InlistBundle,
            _ctrl: &AsteroSearchControls,
            _name: &str,
            _val: f64,
        ) -> Result<(), StarError> {
            Ok(())
        }

        fn set_constraint_value(
            &mut self,
            _model: &StarModel,
            _ctrl: &AsteroSearchControls,
            _name: &str,
        ) -> Result<f64, StarError> {
            Ok(0.0)
        }

        fn extras_after_evolve_for_sample(
            &mut self,
            _model: &StarModel,
            _best_chi2: f64,
            ctrl: &AsteroSearchControls,
            results_dir: &Path,
            next_sample_number: usize,
        ) -> Result<Option<String>, StarError> {
            let src =
                results_dir.join(ctrl.best_model_save_model_filename.trim());
            let existed = src.is_file();
            self.calls.push((
                results_dir.to_path_buf(),
                next_sample_number,
                existed,
            ));
            if existed {
                let tgt = results_dir.join(format!(
                    "{}{:0width$}.mod",
                    ctrl.sample_results_prefix.trim(),
                    next_sample_number,
                    width = ctrl.num_digits
                ));
                fs::rename(&src, &tgt).map_err(|e| {
                    StarError::IoError(format!("test mv failed: {e}"))
                })?;
            }
            Ok(None)
        }
    }

    /// `save_best_info` writes the `best_model_*` files during the track, so
    /// they must be on disk, in `astero_results_directory` under the output
    /// root, when `extras_after_evolve` runs; a track without an accepted
    /// model writes none (`extras_support.f90:780-858,1116`).
    #[test]
    fn best_model_files_exist_when_case_extras_after_evolve_runs() {
        let root = std::env::temp_dir()
            .join(format!("spyres_162_after_evolve_{}", std::process::id()));
        fs::create_dir_all(&root).expect("create scratch root");
        let ctrl = AsteroSearchControls {
            save_model_for_best_model: true,
            best_model_save_model_filename: String::from("best.mod"),
            astero_results_directory: String::from("outputs"),
            sample_results_prefix: String::from("sample_"),
            num_digits: 4,
            ..AsteroSearchControls::default()
        };
        let mut model = zams_model();

        let mut hooks = MoveBestModelHooks { calls: Vec::new() };
        {
            let mut extras = AsteroTrackExtras {
                ctrl: &ctrl,
                hooks: Some(&mut hooks),
                after_evolve_termination: None,
                params: ctrl.first_params(),
                sample_number: 5,
                case_dir: &root,
                output_root: &root,
                best_sample: Some(sample(0.5, 1.0e9, 7)),
                best_model: Some(zams_model()),
                averages: SampleAverages::NONE,
                bad_count: 0,
                astero_using_revised_max_yr_dt: false,
                astero_revised_max_yr_dt: 1.0e8,
                astero_max_dt_next: 1.0e99,
                constraint_values: [0.0; MAX_CONSTRAINTS],
                checked_model_number: None,
                eval_error: None,
                just_call_my_extras: false,
                current_chi2: 0.0,
                current_delta_nu_model: 0.0,
                current_surf_coef1: 0.0,
                current_surf_coef2: 0.0,
                module_ratios: None,
            };
            StarExtras::extras_after_evolve(&mut extras, &mut model)
                .expect("extras_after_evolve with a best model");
        }
        let out = root.join("outputs");
        assert_eq!(hooks.calls, vec![(out.clone(), 5, true)]);
        assert!(!out.join("best.mod").exists(), "hook moved best.mod");
        assert!(out.join("sample_0005.mod").is_file());

        // A track that never accepted a model has no `best_model_*` file to
        // move (upstream `mv ... skip_errors=.true.`).
        let mut hooks = MoveBestModelHooks { calls: Vec::new() };
        {
            let mut extras = AsteroTrackExtras {
                ctrl: &ctrl,
                hooks: Some(&mut hooks),
                after_evolve_termination: None,
                params: ctrl.first_params(),
                sample_number: 6,
                case_dir: &root,
                output_root: &root,
                best_sample: None,
                best_model: None,
                averages: SampleAverages::NONE,
                bad_count: 0,
                astero_using_revised_max_yr_dt: false,
                astero_revised_max_yr_dt: 1.0e8,
                astero_max_dt_next: 1.0e99,
                constraint_values: [0.0; MAX_CONSTRAINTS],
                checked_model_number: None,
                eval_error: None,
                just_call_my_extras: false,
                current_chi2: 0.0,
                current_delta_nu_model: 0.0,
                current_surf_coef1: 0.0,
                current_surf_coef2: 0.0,
                module_ratios: None,
            };
            StarExtras::extras_after_evolve(&mut extras, &mut model)
                .expect("extras_after_evolve without a best model");
        }
        assert_eq!(hooks.calls, vec![(out.clone(), 6, false)]);
        assert!(!out.join("sample_0006.mod").exists());

        fs::remove_dir_all(&root).expect("remove scratch root");
    }

    #[test]
    fn astero_extra_history_columns_names_and_just_call_my_extras_gate() {
        let ctrl = AsteroSearchControls {
            delta_nu: 56.28,
            surf_coef1_name: String::from("  a_div_r  "),
            surf_coef2_name: String::from("correction_r"),
            ..AsteroSearchControls::default()
        };
        let mut hooks = AfterEvolveCaptureHooks {
            seen_best_chi2: Vec::new(),
            response: Ok(None),
        };
        let root = Path::new(".");
        let mut extras =
            make_after_evolve_test_extras(&ctrl, &mut hooks, root, None);
        extras.current_chi2 = 5.38;
        extras.current_delta_nu_model = 56.76;
        extras.current_surf_coef1 = -1.80;
        extras.current_surf_coef2 = 1.00;
        let model = zams_model();

        let cols = StarExtras::extra_history_columns(&extras, &model);
        assert_eq!(
            cols,
            vec![
                (String::from("chi2"), 5.38),
                (String::from("delta_nu"), 56.28),
                (String::from("delta_nu_model"), 56.76),
                (String::from("a_div_r"), -1.80),
                (String::from("correction_r"), 1.00),
            ]
        );

        extras.just_call_my_extras = true;
        assert_eq!(StarExtras::extra_history_columns(&extras, &model), []);
    }

    #[test]
    fn astero_check_model_lifecycle_updates_chi2_and_delta_nu_model() {
        let ctrl = AsteroSearchControls {
            delta_nu: 56.28,
            min_age_for_chi2: Some(1.0e8),
            lnuc_div_l_limit: 1.0e99,
            ..AsteroSearchControls::default()
        };
        let mut hooks = AfterEvolveCaptureHooks {
            seen_best_chi2: Vec::new(),
            response: Ok(None),
        };
        let root = Path::new(".");
        let mut extras =
            make_after_evolve_test_extras(&ctrl, &mut hooks, root, None);
        let mut model = zams_model();
        model.star_age = 1.0e4;

        // Before `min_age_for_chi2` (`extras_support.f90:73-76,148`): both stay -1.
        assert_eq!(
            StarExtras::extras_check_model(&mut extras, &mut model),
            ExtrasDirective::KeepGoing
        );
        let cols_early = StarExtras::extra_history_columns(&extras, &model);
        assert_eq!(cols_early[0].1, -1.0);
        assert_eq!(cols_early[1].1, 56.28);
        assert_eq!(cols_early[2].1, -1.0);

        // Past `min_age_for_chi2` but failing `Lnuc_div_L_limit`
        // (`extras_support.f90:155,172`): `delta_nu_model = s% delta_nu`, `chi2 = -1`.
        model.star_age = 2.0e8;
        let expected_dnu = {
            let phot = spyres_star::io::report::eval_photosphere_info(&model);
            super::eval_astero_report_scalars(&model, &phot).1
        };
        assert_eq!(
            StarExtras::extras_check_model(&mut extras, &mut model),
            ExtrasDirective::KeepGoing
        );
        let cols_nuc = StarExtras::extra_history_columns(&extras, &model);
        assert_eq!(cols_nuc[0].1, -1.0);
        assert_eq!(cols_nuc[2].1.to_bits(), expected_dnu.to_bits());
    }

    #[test]
    fn extras_check_model_requires_photosphere_cache_and_reads_cached_l_phot() {
        let mut model = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("zams");
        set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
        let root = std::env::temp_dir()
            .join(format!("spyres_astero_phot_cache_{}", std::process::id()));
        let ctrl = AsteroSearchControls {
            min_age_for_chi2: None,
            lnuc_div_l_limit: 1.0e-3,
            min_age_limit: 0.0,
            avg_age_sigma_limit: -1.0,
            ..AsteroSearchControls::default()
        };
        let avg = SampleAverages {
            age: -1.0,
            age_sigma: 1.0,
            ..SampleAverages::NONE
        };
        let mut extras = AsteroTrackExtras {
            ctrl: &ctrl,
            hooks: None,
            after_evolve_termination: None,
            params: ctrl.first_params(),
            sample_number: 1,
            case_dir: &root,
            output_root: &root,
            best_sample: None,
            best_model: None,
            averages: avg,
            bad_count: 0,
            astero_using_revised_max_yr_dt: false,
            astero_revised_max_yr_dt: 1.0e8,
            astero_max_dt_next: 1.0e99,
            constraint_values: [0.0; MAX_CONSTRAINTS],
            checked_model_number: None,
            eval_error: None,
            just_call_my_extras: false,
            current_chi2: 0.0,
            current_delta_nu_model: 0.0,
            current_surf_coef1: 0.0,
            current_surf_coef2: 0.0,
            module_ratios: None,
        };

        let dir_err = StarExtras::extras_check_model(&mut extras, &mut model);
        assert!(matches!(
            dir_err,
            ExtrasDirective::Error(ref m) if m.contains("photosphere cache is empty")
        ));
        assert!(matches!(
            extras.eval_error,
            Some(StarError::InvalidInput(_))
        ));
        extras.eval_error = None;

        // `extras_support.f90:172`: `L_nuc < L_phot * Lnuc_div_L_limit` keeps going.
        model.controls.tau_factor = 0.5;
        model.tau_base = 1.0e99;
        model.l_center = 1.0e6 * spyres_const::L_SUN;
        spyres_star::io::report::set_phot_info(&mut model);
        let cached = spyres_star::io::report::cached_photosphere_info(&model)
            .expect("cached");
        model.l_center = 1.0e-3 * spyres_const::L_SUN;
        let live = spyres_star::io::report::eval_photosphere_info(&model);
        assert_ne!(live.l_lsun.to_bits(), cached.l_lsun.to_bits());

        let dir_ok = StarExtras::extras_check_model(&mut extras, &mut model);
        assert!(matches!(dir_ok, ExtrasDirective::KeepGoing));
    }

    #[test]
    fn test_astero_extras_check_model_propagates_short_power_array_error() {
        let root = std::env::temp_dir().join("spyres_astero_956_err");
        fs::create_dir_all(&root).expect("create scratch root");
        let ctrl = AsteroSearchControls {
            min_age_limit: 0.0,
            ..AsteroSearchControls::default()
        };
        let mut model = zams_model();
        model.star_age = 1.0e8;
        model.aux.eps_nuc_categories.truncate(model.nz - 1);

        let mut extras = AsteroTrackExtras {
            ctrl: &ctrl,
            hooks: None,
            after_evolve_termination: None,
            params: ctrl.first_params(),
            sample_number: 1,
            case_dir: &root,
            output_root: &root,
            best_sample: None,
            best_model: None,
            averages: SampleAverages::NONE,
            bad_count: 0,
            astero_using_revised_max_yr_dt: false,
            astero_revised_max_yr_dt: 1.0e8,
            astero_max_dt_next: 1.0e99,
            constraint_values: [0.0; MAX_CONSTRAINTS],
            checked_model_number: None,
            eval_error: None,
            just_call_my_extras: false,
            current_chi2: 0.0,
            current_delta_nu_model: 0.0,
            current_surf_coef1: 0.0,
            current_surf_coef2: 0.0,
            module_ratios: None,
        };
        let dir = StarExtras::extras_check_model(&mut extras, &mut model);
        assert!(matches!(dir, ExtrasDirective::Terminate(_)));
        assert!(matches!(
            extras.eval_error,
            Some(StarError::InvalidInput(_))
        ));
        assert!(matches!(
            crate::search::driver::failed_sample_result(
                &model,
                ctrl.first_params(),
                1
            ),
            Err(StarError::InvalidInput(_))
        ));

        fs::remove_dir_all(&root).expect("remove scratch root");
    }
}
