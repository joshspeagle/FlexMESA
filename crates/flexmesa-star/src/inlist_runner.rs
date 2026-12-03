// SPDX-License-Identifier: GPL-3.0-or-later
//! Multi-stage `inlist` execution driver (`run_inlist_stage`,
//! `run_test_suite_case`), `run_star_extras` hook trait ([`StarExtras`]),
//! and bit-identical photo restart verification (`verify_photo_restart_parity`).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::case_staging::TempCaseStaging;
use crate::controls::StarError;
use crate::evolve::star_evolve_step;
use crate::evolve_support::snapshot_step_start_extras;
use crate::history::{extract_history_row, HistoryRow};
use crate::inlist::{InlistBundle, InlistLoadOptions};
use crate::mesa_profile::{StarLogsWriter, StarStepLogExtras};
use crate::model::StarModel;
use crate::model_io::{
    compute_photo_checksum, load_photo_bytes, write_mod_string,
    write_photo_bytes,
};
use crate::photo_io::try_write_photo_bytes;
use crate::rn_parser::{parse_rn_stages_with_multi_stars, RnStage};
use crate::rsp_eos_kap::RspChemCache;
use crate::star_job_init::{
    init_or_update_model_from_bundle_outcome, InitModelOutcome,
};
use crate::termination::{do_check_limits, LimitCheckOutcome};

/// Control flow directive returned by [`StarExtras`] step hooks (`keep_going`,
/// `redo`, `retry`, `terminate` in `star/public/star_def.inc`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtrasDirective {
    /// Continue normal evolution (`keep_going`).
    KeepGoing,
    /// Re-run the current step at identical timestep (`redo`).
    Redo,
    /// Force a step retry with reduced timestep (`retry`).
    Retry,
    /// Terminate the evolutionary stage with the given reason string (`terminate`).
    Terminate(String),
    /// Abort the stage immediately with a fatal error message (`#147`).
    Error(String),
}

/// Outcome returned by [`StarExtras::other_rsp_build_model`] (`RSP` envelope
/// construction or clean pre-evolution termination as in `rsp_check_2nd_crossing`).
#[derive(Debug, Clone)]
pub enum RspBuildOutcome {
    /// Constructed static `RSP` [`StarModel`].
    Model(Box<StarModel>),
    /// Terminated cleanly during model construction with termination code (`ierr = -1`).
    Terminate(String),
}

/// Rust trait equivalent of upstream MESA's `run_star_extras.f90` hooks and
/// `other_*` physics callbacks.
pub trait StarExtras {
    /// Invoked after `inlist` controls are loaded before `&star_job` relaxations.
    ///
    /// # Errors
    /// Returns [`StarError`] if custom control setup fails.
    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        install_star_aux_hooks(self, model);
        Ok(())
    }

    /// Invoked once at the start of an evolutionary stage after model loading.
    ///
    /// # Errors
    /// Returns [`StarError`] if custom startup initialization fails.
    fn extras_startup(
        &mut self,
        _m: &mut StarModel,
        _r: bool,
    ) -> Result<(), StarError> {
        Ok(())
    }
    /// Invoked at the start of each evolutionary step before remeshing.
    fn extras_start_step(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        ExtrasDirective::KeepGoing
    }
    /// Invoked immediately after a step converges to check custom limits.
    fn extras_check_model(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        ExtrasDirective::KeepGoing
    }
    /// Optional custom timestep limiter (`use_other_timestep_limit` in `timestep.f90:134-138`),
    /// returning `(ExtrasDirective, dt_limit_ratio)`.
    fn other_timestep_limit(
        &mut self,
        _m: &mut StarModel,
        _skip_hard_limit: bool,
        _dt: f64,
    ) -> (ExtrasDirective, f64) {
        (ExtrasDirective::KeepGoing, 0.0)
    }
    /// Invoked at the end of a step after history extraction.
    fn extras_finish_step(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        ExtrasDirective::KeepGoing
    }
    /// Invoked once after the evolutionary loop terminates.
    ///
    /// # Errors
    /// Returns [`StarError`] if post-run export or verification fails.
    fn extras_after_evolve(
        &mut self,
        _m: &mut StarModel,
    ) -> Result<(), StarError> {
        Ok(())
    }
    /// Custom wind mass-loss rate $\dot{M}$ ($M_\odot\,\mathrm{yr^{-1}}$).
    ///
    /// # Errors
    /// Returns [`StarError`] if evaluating custom wind fails.
    fn other_wind(
        &self,
        _m: &StarModel,
        _l: f64,
        _ms: f64,
        _r: f64,
        _t: f64,
    ) -> Result<Option<f64>, StarError> {
        Ok(None)
    }
    /// Custom adjusted $\dot{M}$ ($\mathrm{g\,s^{-1}}$) or `None` to keep `current_mdot`.
    /// Hooks may also mutate `m` (such as `m.controls.mix_wind.accreted_material_j`,
    /// mirroring `star/other/other_adjust_mdot.f90` and `star/private/winds.f90:44-50`).
    ///
    /// # Errors
    /// Returns [`StarError`] if evaluating custom $\dot{M}$ fails.
    fn other_adjust_mdot(
        &mut self,
        _m: &mut StarModel,
        _current_mdot: f64,
    ) -> Result<Option<f64>, StarError> {
        Ok(None)
    }
    /// Custom specific angular momentum torque $\dot{j}_{\mathrm{extra}}(k)$ ($\mathrm{cm^2\,s^{-2}}$).
    fn other_torque(&self, _m: &StarModel) -> Option<Vec<f64>> {
        None
    }
    /// Populates `model.aux.extra_jdot` and/or `model.aux.extra_omegadot`
    /// inside `do_solve_omega_mix` when `use_other_torque` is enabled
    /// (`other_torque` in `star/private/solve_omega_mix.f90:81-88`).
    ///
    /// By default delegates to [`Self::other_torque`] and copies any returned
    /// profile into `model.aux.extra_jdot`.
    ///
    /// # Errors
    /// Returns [`StarError`] if evaluating or validating the torque fails.
    fn apply_other_torque(
        &mut self,
        m: &mut StarModel,
    ) -> Result<(), StarError> {
        if let Some(jdot) = self.other_torque(m) {
            if jdot.len() != m.nz {
                return Err(StarError::InvalidInput(format!(
                    "other_torque returned {} values for nz = {}",
                    jdot.len(),
                    m.nz
                )));
            }
            m.aux.extra_jdot.resize(m.nz, 0.0);
            m.aux.extra_jdot[..m.nz].copy_from_slice(&jdot);
        }
        Ok(())
    }
    /// Populates implicit torque sources (`extra_jdot`, `extra_omegadot`) and
    /// their $\Omega$-partials (`d_extra_{jdot,omegadot}_domega_{m1,00,p1}`)
    /// inside each Newton iteration of `do_solve_omega_mix` when
    /// `use_other_torque_implicit` is enabled
    /// (`other_torque_implicit` in `star/private/solve_omega_mix.f90:201-208`).
    ///
    /// # Errors
    /// Returns [`StarError`] to trigger an outer-step retry (`solve_omega_mix.f90:204-206`).
    fn other_torque_implicit(
        &mut self,
        _m: &mut StarModel,
    ) -> Result<(), StarError> {
        Ok(())
    }
    /// Custom extra specific energy generation $\epsilon_{\mathrm{extra}}(k)$ ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    fn other_energy(&self, _m: &StarModel) -> Option<Vec<f64>> {
        None
    }
    /// Optional custom initial model builder (`use_other_build_initial_model`).
    ///
    /// # Errors
    /// Returns [`StarError`] if custom model construction fails.
    fn other_build_initial_model(
        &mut self,
        _bundle: &InlistBundle,
    ) -> Result<Option<StarModel>, StarError> {
        Ok(None)
    }
    /// Optional custom `RSP` model builder (`use_other_rsp_build_model`).
    ///
    /// # Errors
    /// Returns [`StarError`] if custom `RSP` envelope construction fails.
    fn other_rsp_build_model(
        &mut self,
        _bundle: &InlistBundle,
    ) -> Result<Option<RspBuildOutcome>, StarError> {
        Ok(None)
    }
    /// Optional custom `RSP` linear analysis (`use_other_rsp_linear_analysis`).
    ///
    /// Returns `Ok(true)` when the hook populated `lina_*`, `period`, and
    /// initial velocities, or `Ok(false)` when unimplemented.
    ///
    /// # Errors
    /// Returns [`StarError`] if custom linear pulsation analysis fails.
    fn other_rsp_linear_analysis(
        &mut self,
        _model: &mut StarModel,
        _chem: &RspChemCache,
        _log_dir: Option<&Path>,
    ) -> Result<bool, StarError> {
        Ok(false)
    }
    /// Extra per-step history columns appended to `history.data` rows
    /// (`data_for_extra_history_columns`).
    fn extra_history_columns(&self, _m: &StarModel) -> Vec<(String, f64)> {
        Vec::new()
    }
    /// Extra per-zone profile columns appended to `profileN.data` rows
    /// (`how_many_extra_profile_columns` + `data_for_extra_profile_columns`).
    ///
    /// # Errors
    /// Returns [`StarError`] if extra profile column generation fails.
    fn extra_profile_columns(
        &self,
        _m: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        Ok(Vec::new())
    }
    /// Extra header items emitted when starting a `history.data` log
    /// (`how_many_extra_history_header_items` +
    /// `data_for_extra_history_header_items`).
    ///
    /// # Errors
    /// Returns [`StarError`] if extra history header generation fails.
    fn extra_history_header_items(
        &self,
        _m: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(Vec::new())
    }
    /// Extra header items emitted on each `profileN.data` snapshot
    /// (`how_many_extra_profile_header_items` +
    /// `data_for_extra_profile_header_items`).
    ///
    /// # Errors
    /// Returns [`StarError`] if extra profile header generation fails.
    fn extra_profile_header_items(
        &self,
        _m: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(Vec::new())
    }
    /// Receives the staged temporary case directory path before stage execution
    /// so caller-supplied extras write auxiliary outputs inside the staged copy.
    fn set_staged_case_dir(&mut self, _case_dir: &Path) {}

    /// Receives whether the run writes radial profiles before stage
    /// execution. A run started with profiles off (the history harness)
    /// skips the profiles extras request with `star_write_profile_info`,
    /// as it skips its own; profiles do not change the star.
    fn set_profile_output(&mut self, _enabled: bool) {}

    /// Receives the directory the stage writes its logs to (upstream's
    /// `log_directory`, relative to the case's working directory), so that
    /// files extras write under `log_directory` land beside the history.
    fn set_logs_dir(&mut self, _logs_dir: Option<&Path>) {}

    /// Receives the optional stage output directory (`output_root`, or parent
    /// of `explicit_history_file`) before stage execution so caller-supplied
    /// extras write auxiliary artifacts outside shared test-suite inputs.
    fn set_output_dir(&mut self, _output_dir: Option<&Path>) {}

    /// Optional custom convective overshooting scheme handle installed onto
    /// `model.aux.other_overshooting_scheme` (`other_overshooting_scheme` in
    /// `star/other/other_overshooting_scheme.f90`).
    fn other_overshooting_scheme_handle(
        &self,
    ) -> Option<crate::hydro_state::OtherOvershootingSchemeHandle> {
        None
    }

    /// Optional custom `adjust_mlt_gradT_fraction` handle installed onto
    /// `model.aux.other_adjust_mlt_gradt_fraction`
    /// (`other_adjust_mlt_gradT_fraction` in
    /// `star/other/other_adjust_mlt_gradt_fraction.f90`).
    fn other_adjust_mlt_gradt_fraction_handle(
        &self,
    ) -> Option<crate::hydro_state::OtherAdjustMltGradtFractionHandle> {
        None
    }

    /// Optional custom effective gravitational constant profile
    /// $G_{\mathrm{eff}}(k)$ installed onto `model.aux.other_cgrav`
    /// (`other_cgrav`, called from `set_cgrav` in
    /// `star/private/hydro_vars.f90:763-776`).
    fn other_cgrav_handle(
        &self,
    ) -> Option<crate::hydro_state::StarModelHookHandle> {
        None
    }

    /// Optional custom mixing-length parameter profile
    /// $\alpha_{\mathrm{MLT}}(k)$ installed onto `model.aux.other_alpha_mlt`
    /// (`other_alpha_mlt`, `star/private/hydro_vars.f90:572-579`).
    fn other_alpha_mlt_handle(
        &self,
    ) -> Option<crate::hydro_state::StarModelHookHandle> {
        None
    }

    /// Optional custom screening handle installed onto
    /// `model.aux.other_screening` (`other_screening`, used when
    /// `use_other_screening` is set, `star/private/net.f90:79-82`).
    fn other_screening_handle(
        &self,
    ) -> Option<crate::other_micro_hooks::OtherScreeningHandle> {
        None
    }

    /// Optional custom opacity handle installed onto `model.aux.other_kap_get`
    /// (`other_kap_get`, used when `use_other_kap` is set,
    /// `star/private/kap_support.f90:481-487`).
    fn other_kap_get_handle(
        &self,
    ) -> Option<crate::other_micro_hooks::OtherKapGetHandle> {
        None
    }

    /// Optional `set_op_mono_factors` routine installed onto
    /// `model.aux.set_op_mono_factors` (`s% set_op_mono_factors`, called from
    /// `set_net`, `star/private/net.f90:676-683`).
    fn set_op_mono_factors_handle(
        &self,
    ) -> Option<crate::other_micro_hooks::SetOpMonoFactorsHandle> {
        None
    }

    /// Optional custom outer-boundary temperature and pressure hook installed
    /// onto `model.aux.other_surface_pt` (`other_surface_PT`,
    /// `star/private/hydro_vars.f90:435-440`).
    fn other_surface_pt_handle(
        &self,
    ) -> Option<crate::hydro_state::OtherSurfacePtHandle> {
        None
    }

    /// Optional hook installed onto `model.aux.other_before_struct_burn_mix`
    /// (`other_before_struct_burn_mix`,
    /// `star/private/struct_burn_mix.f90:64-67`).
    fn other_before_struct_burn_mix_handle(
        &self,
    ) -> Option<crate::hydro_state::OtherBeforeStructBurnMixHandle> {
        None
    }

    /// Optional custom mesh spacing functions handle installed onto
    /// `model.aux.other_mesh_functions` (`other_mesh_functions` in
    /// `star/other/other_mesh_functions.f90`).
    fn other_mesh_functions_handle(
        &self,
    ) -> Option<crate::mesh_functions::OtherMeshFunctionsHandle> {
        None
    }

    /// Optional custom local mesh multiplier handle installed onto
    /// `model.aux.other_mesh_delta_coeff_factor`
    /// (`other_mesh_delta_coeff_factor` in
    /// `star/other/other_mesh_delta_coeff_factor.f90`).
    fn other_mesh_delta_coeff_factor_handle(
        &self,
    ) -> Option<crate::adjust_mesh_support::OtherMeshDeltaCoeffFactorHandle>
    {
        None
    }
}

/// Installs any `other_overshooting_scheme`, `other_adjust_mlt_gradT_fraction`,
/// `other_cgrav`, `other_alpha_mlt`, `other_screening`, `other_kap_get`,
/// `other_surface_PT`, `other_mesh_functions`, and
/// `other_mesh_delta_coeff_factor` handles exposed by `extras` onto
/// `model.aux` without clearing handles already installed directly by
/// `extras_controls`.
pub fn install_star_aux_hooks<E: StarExtras + ?Sized>(
    extras: &E,
    model: &mut StarModel,
) {
    if let Some(handle) = extras.other_overshooting_scheme_handle() {
        model.aux.other_overshooting_scheme = Some(handle);
    }
    if let Some(handle) = extras.other_adjust_mlt_gradt_fraction_handle() {
        model.aux.other_adjust_mlt_gradt_fraction = Some(handle);
    }
    if let Some(handle) = extras.other_cgrav_handle() {
        model.aux.other_cgrav = Some(handle);
    }
    if let Some(handle) = extras.other_alpha_mlt_handle() {
        model.aux.other_alpha_mlt = Some(handle);
    }
    if let Some(handle) = extras.other_screening_handle() {
        model.aux.other_screening = Some(handle);
    }
    if let Some(handle) = extras.other_kap_get_handle() {
        model.aux.other_kap_get = Some(handle);
    }
    if let Some(handle) = extras.set_op_mono_factors_handle() {
        model.aux.set_op_mono_factors = Some(handle);
    }
    if let Some(handle) = extras.other_surface_pt_handle() {
        model.aux.other_surface_pt = Some(handle);
    }
    if let Some(handle) = extras.other_mesh_functions_handle() {
        model.aux.other_mesh_functions = Some(handle);
    }
    if let Some(handle) = extras.other_mesh_delta_coeff_factor_handle() {
        model.aux.other_mesh_delta_coeff_factor = Some(handle);
    }
    if let Some(handle) = extras.other_before_struct_burn_mix_handle() {
        model.aux.other_before_struct_burn_mix = Some(handle);
    }
}

/// Default no-op [`StarExtras`] implementation (`standard_run_star_extras.inc`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultStarExtras;
impl StarExtras for DefaultStarExtras {}

/// Formats the restart `.photo` leaf filename for `model_number` and
/// `photo_digits`, matching `get_name_for_restart_file` and
/// `get_string_for_model_number('x', n, num_digits, num)`
/// (`star/private/star_utils.f90:329-351`).
///
/// Wraps `val = model_number % 10^photo_digits`. When `val == 0` (such as
/// `model_number == 1000` with `photo_digits == 3`), returns the full
/// `model_number` without the `'x'` prefix; otherwise returns `'x'` followed
/// by `val` zero-padded to `photo_digits` digits.
#[must_use]
pub fn photo_restart_filename(
    model_number: usize,
    photo_digits: usize,
) -> String {
    let digits = photo_digits.max(1);
    let modulus = u32::try_from(digits)
        .ok()
        .and_then(|d| 10_u128.checked_pow(d));
    let val = match modulus {
        Some(m) => (model_number as u128) % m,
        None => model_number as u128,
    };
    if val == 0 {
        model_number.to_string()
    } else {
        format!("x{val:0digits$}")
    }
}

/// Checks whether `termination_code` satisfies
/// `&star_job::required_termination_code_string(1:9)`, matching
/// `termination_code_string_okay` (`star/job/run_star_support.f90:828-843`).
///
/// Returns `true` when `termination_code` is empty (`s% termination_code == 0`
/// at `:831`), when all entries of `required` are empty (`:833-834`), or when
/// any non-empty trimmed entry matches `termination_code` (including
/// species-parameterized limits such as `xa_central_lower_limit(h1)` matching
/// `xa_central_lower_limit`).
#[must_use]
pub fn termination_code_string_okay(
    required: &[String],
    termination_code: &str,
) -> bool {
    let term = termination_code.trim();
    if term.is_empty() {
        return true;
    }
    let mut any_non_empty = false;
    for raw in required {
        let req = raw.trim();
        if req.is_empty() {
            continue;
        }
        any_non_empty = true;
        if term == req
            || term
                .strip_prefix(req)
                .is_some_and(|rest| rest.starts_with('('))
        {
            return true;
        }
    }
    !any_non_empty
}

/// Checks whether `abs(cumulative_energy_error / total_energy_end)` exceeds
/// `warn_when_large_rel_run_E_err`, matching
/// `star/job/run_star_support.f90:699-705`.
#[must_use]
pub fn rel_run_e_err_exceeds_warn_limit(model: &StarModel) -> Option<f64> {
    let tot = model.aux.step_hist.total_energy_end;
    if tot == 0.0 {
        return None;
    }
    let rel_err = (model.aux.cumulative_energy_error / tot).abs();
    if rel_err > model.controls.output.warn_when_large_rel_run_e_err {
        Some(rel_err)
    } else {
        None
    }
}

/// Checks whether `abs(1 + total_gravitational_energy_end / virial_thm_P_avg)`
/// exceeds `warn_when_large_virial_thm_rel_err` for static non-rotating models
/// without `u`/`v`, mass corrections, nonzero inner core mass, or mass
/// loss/accretion, matching `star/job/run_star_support.f90:707-715`.
#[must_use]
pub fn virial_thm_rel_err_exceeds_warn_limit(model: &StarModel) -> Option<f64> {
    let c = &model.controls;
    if c.rotation_flag
        || c.u_flag
        || c.use_mass_corrections
        || c.v_flag
        || model.m_center > 0.0
        || model.mstar_dot != 0.0
    {
        return None;
    }
    let virial = model.aux.step_hist.virial_thm_p_avg;
    if virial == 0.0 || !virial.is_finite() {
        return None;
    }
    let rel_err = (1.0
        + model.aux.step_hist.total_gravitational_energy_end / virial)
        .abs();
    if rel_err > c.output.warn_when_large_virial_thm_rel_err {
        Some(rel_err)
    } else {
        None
    }
}

/// Writes a binary `.photo` checkpoint inside `case_dir` using
/// [`try_write_photo_bytes`], matching `star_write_photo`
/// (`star/public/star_lib.f90:492-502`), `output`
/// (`star/private/evolve_support.f90:243-272`), and `output_to_file`
/// (`star/private/evolve_support.f90:275-303`).
///
/// When `explicit_filename` is empty, writes
/// `<case_dir>/<photo_directory>/<photo_restart_filename(model_number, photo_digits)>`.
/// When `explicit_filename` is non-empty, writes `<case_dir>/<explicit_filename>`.
/// Returns `Ok(None)` if `case_dir` no longer exists (for example, when an
/// in-memory benchmark caller already dropped its temporary staging directory).
fn write_photo_to_case_dir(
    model: &StarModel,
    case_dir: &Path,
    explicit_filename: &str,
) -> Result<Option<PathBuf>, StarError> {
    if !case_dir.exists() {
        return Ok(None);
    }
    if !case_dir.is_dir() {
        return Err(StarError::IoError(format!(
            "photo output case_dir '{}' is not a directory",
            case_dir.display()
        )));
    }
    let trimmed_explicit = explicit_filename.trim();
    let out_path = if trimmed_explicit.is_empty() {
        let photo_dir = model.controls.output.photo_directory.trim();
        if photo_dir.is_empty() {
            return Err(StarError::InvalidInput(String::from(
                "'&controls::photo_directory' must be non-empty when writing photos",
            )));
        }
        let dir_path = case_dir.join(photo_dir);
        fs::create_dir_all(&dir_path).map_err(|e| {
            StarError::IoError(format!(
                "failed to create photo_directory {}: {e}",
                dir_path.display()
            ))
        })?;
        let leaf = photo_restart_filename(
            model.model_number,
            model.controls.output.photo_digits,
        );
        dir_path.join(leaf)
    } else {
        let target = case_dir.join(trimmed_explicit);
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                fs::create_dir_all(parent).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to create parent directory for {}: {e}",
                        target.display()
                    ))
                })?;
            }
        }
        target
    };
    let bytes = try_write_photo_bytes(model)?;
    fs::write(&out_path, bytes).map_err(|e| {
        StarError::IoError(format!(
            "failed to write photo {}: {e}",
            out_path.display()
        ))
    })?;
    Ok(Some(out_path))
}

/// Writes `model` in MESA `.mod` format to `out_path` unconditionally
/// (`do_saves`, `star/job/run_star_support.f90:1270-1274`).
fn write_mod_to_path(
    model: &StarModel,
    out_path: &Path,
) -> Result<(), StarError> {
    let mod_text = write_mod_string(model)?;
    fs::write(out_path, mod_text).map_err(|e| {
        StarError::IoError(format!(
            "failed to write {}: {e}",
            out_path.display()
        ))
    })?;
    Ok(())
}

/// Exports pulsation data for `model` into `case_dir.join(filename)` using
/// `model.job.pulse_data_format`, `model.controls.add_center_point_to_pulse_data`,
/// and `model.controls.add_atmosphere_to_pulse_data`
/// (`star_export_pulse_data`, `star/job/run_star_support.f90:1283-1290`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `filename` is empty or `"undefined"`,
/// or if pulsation export fails; returns [`StarError::IoError`] if writing fails.
pub fn write_pulse_data_to_case_dir(
    model: &StarModel,
    case_dir: &Path,
    filename: &str,
) -> Result<std::path::PathBuf, StarError> {
    let trimmed = filename.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("undefined") {
        return Err(StarError::InvalidInput(String::from(
            "save_pulse_data_filename must be set to a valid filename when \
             saving pulsation data",
        )));
    }
    let out_path = case_dir.join(trimmed);
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent).map_err(|e| {
                StarError::IoError(format!(
                    "failed to create parent directory for {}: {e}",
                    out_path.display()
                ))
            })?;
        }
    }
    let text = crate::pulse_exporters::export_pulse_with_controls(model)?;
    fs::write(&out_path, text).map_err(|e| {
        StarError::IoError(format!(
            "failed to write pulsation data {}: {e}",
            out_path.display()
        ))
    })?;
    Ok(out_path)
}

/// Telemetry and final state returned by a single `inlist` stage execution.
#[derive(Debug, Clone)]
pub struct StageRunReport {
    /// Entry `inlist` name executed in this stage.
    pub inlist_name: String,
    /// Number of evolutionary steps completed in this stage.
    pub steps_taken: usize,
    /// Total Henyey Newton-Raphson iterations across all steps in this stage.
    pub total_newton_iterations: usize,
    /// Total step retries across all steps in this stage.
    pub total_retries: usize,
    /// Termination code that ended the stage (e.g. `"max_age"`,
    /// `"xa_central_lower_limit"`, `"max_model_number"`).
    pub termination_code: String,
    /// Wall-clock runtime of the stage in seconds (`s`).
    pub runtime_sec: f64,
    /// Final [`HistoryRow`] summary at the end of the stage.
    pub final_history: HistoryRow,
    /// Complete sequence of [`HistoryRow`] records across the stage.
    pub history_rows: Vec<HistoryRow>,
    /// Run counters of the stage's model when the stage ended, or `None`
    /// when the stage did not run its own evolve loop.
    pub counters: Option<StageCounters>,
}

/// Cumulative run counters of a stage's model when the stage ended, read
/// for comparison with the per-inlist counters MESA writes to `testhub.yml`
/// (`star/job/test_suite_extras.inc:39-50`). Reporting only: nothing reads
/// them back into the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageCounters {
    /// `num_retries` (`s% num_retries`).
    pub num_retries: usize,
    /// Newton iterations of the stage's model (`total_num_solver_iterations`).
    pub total_num_solver_iterations: usize,
    /// `solve_henyey_step` calls of the stage's model
    /// (`total_num_solver_calls`); `None` for an `RSP` stage, whose steps do
    /// not count solver calls.
    pub total_num_solver_calls: Option<usize>,
}

impl StageCounters {
    /// Reads the counters of `model`.
    #[must_use]
    pub fn of_model(model: &StarModel) -> Self {
        Self {
            num_retries: model.num_retries,
            total_num_solver_iterations: model.total_num_solver_iterations,
            total_num_solver_calls: (!model.controls.rsp_flag)
                .then_some(model.total_num_solver_calls),
        }
    }
}

/// Telemetry and stage reports returned by a full multi-stage `test_suite` case.
#[derive(Debug, Clone)]
pub struct CaseRunReport {
    /// Case directory name (e.g. `"1M_pre_ms_to_wd"`).
    pub case_name: String,
    /// Suite tier number (`1` for Tier 1 cases, `0` otherwise).
    pub tier: usize,
    /// Whether the case passed execution, physical assertions, and restart parity.
    pub passed: bool,
    /// Final stage termination code string.
    pub termination_code: String,
    /// Per-stage execution reports in chronological order.
    pub stages: Vec<StageRunReport>,
    /// Total evolutionary steps across all stages.
    pub total_steps: usize,
    /// Total Newton-Raphson iterations across all stages.
    pub total_newton_iterations: usize,
    /// Total retries across all stages.
    pub total_retries: usize,
    /// Total wall-clock runtime in seconds (`s`).
    pub total_runtime_sec: f64,
    /// Total wall-clock runtime in milliseconds (`ms`).
    pub wall_time_ms: f64,
    /// Final effective temperature $T_{\mathrm{eff}}$ (`K`).
    pub final_teff: f64,
    /// Final $\log_{10}(L / L_\odot)$.
    pub final_log_l: f64,
    /// Final $\log_{10}(R / R_\odot)$.
    pub final_log_r: f64,
    /// Final central $\log_{10} T_c$ (`K`).
    pub final_log_tc: f64,
    /// Final central $\log_{10} \rho_c$ ($\mathrm{g\,cm^{-3}}$).
    pub final_log_rhoc: f64,
    /// Final central ${}^1\mathrm{H}$ mass fraction $X_{\mathrm{c,H1}}$.
    pub final_center_h1: f64,
    /// Final central ${}^4\mathrm{He}$ mass fraction $X_{\mathrm{c,He4}}$.
    pub final_center_he4: f64,
    /// Whether bit-identical `.photo` restart parity passed.
    pub photo_restart_verified: bool,
    /// Whether post-run physical assertions passed.
    pub assertions_passed: bool,
}

/// Configuration for incremental MESA `LOGS/` file emission (`history.data`,
/// `profileN.data`, `profiles.index`) during stage and `test_suite` execution (`#163`).
#[derive(Debug, Clone, Copy, Default)]
pub struct StarLogsOptions<'a> {
    /// Optional root directory under which `<log_directory>/` files are written.
    pub output_root: Option<&'a Path>,
    /// Optional explicit output file path for `history.data` (used by `star_case_trace`).
    pub explicit_history_file: Option<&'a Path>,
    /// Optional override for `&controls` `history_interval` (`Some(1)` writes every step).
    pub history_interval_override: Option<usize>,
    /// Optional override for `&controls` `write_profiles_flag`.
    pub write_profiles_override: Option<bool>,
}

impl<'a> StarLogsOptions<'a> {
    /// Constructs [`StarLogsOptions`] targeting either a `LOGS/` root directory
    /// (`is_logs_dir = true`) or an explicit `history.data` path (`false`).
    #[must_use]
    pub fn from_target(
        out_target: &'a Path,
        is_logs_dir: bool,
        respect_intervals: bool,
        write_profiles: bool,
    ) -> Self {
        let history_interval_override = (!respect_intervals).then_some(1);
        if is_logs_dir {
            Self {
                output_root: Some(out_target),
                explicit_history_file: None,
                history_interval_override,
                write_profiles_override: Some(write_profiles),
            }
        } else {
            Self {
                output_root: None,
                explicit_history_file: Some(out_target),
                history_interval_override,
                write_profiles_override: Some(false),
            }
        }
    }

    /// Builds the per-stage [`StarLogsWriter`] configured by `self` (if any).
    ///
    /// # Errors
    /// Returns [`StarError`] if column resolution or output directory setup fails.
    pub fn build_writer(
        &self,
        model: &StarModel,
        case_dir: &Path,
        stage_logs_dir: Option<&str>,
    ) -> Result<Option<StarLogsWriter>, StarError> {
        self.build_writer_with_extras(
            model,
            case_dir,
            stage_logs_dir,
            &DefaultStarExtras,
        )
    }

    /// Builds the per-stage [`StarLogsWriter`] configured by `self`, forwarding
    /// `extras` into `profile_starting_model` if enabled.
    ///
    /// # Errors
    /// Returns [`StarError`] if column resolution, extra profile hook calls, or
    /// output directory setup fails.
    pub fn build_writer_with_extras(
        &self,
        model: &StarModel,
        case_dir: &Path,
        stage_logs_dir: Option<&str>,
        extras: &dyn StarExtras,
    ) -> Result<Option<StarLogsWriter>, StarError> {
        if let Some(exp_hist) = self.explicit_history_file {
            Ok(Some(StarLogsWriter::for_explicit_history_file(
                model,
                case_dir,
                exp_hist.to_path_buf(),
                self.history_interval_override,
            )?))
        } else if let Some(out_root) = self.output_root {
            Ok(Some(
                StarLogsWriter::for_stage_with_logs_dir_and_profile_extras(
                    model,
                    case_dir,
                    out_root,
                    stage_logs_dir,
                    self.history_interval_override,
                    self.write_profiles_override,
                    |m| {
                        Ok((
                            extras.extra_profile_header_items(m)?,
                            extras.extra_profile_columns(m)?,
                        ))
                    },
                )?,
            ))
        } else {
            Ok(None)
        }
    }
}

fn record_logs_step_with_extras(
    lw: &mut StarLogsWriter,
    model: &mut StarModel,
    extras: &dyn StarExtras,
    is_first_step: bool,
    is_terminating: bool,
) -> Result<(), StarError> {
    let hist_due = if lw.has_history_interval_override() {
        lw.is_history_due(model, is_first_step, is_terminating)
    } else {
        lw.has_history_writer()
            && model.controls.output.do_history_file
            && model.aux.step_hist.need_to_update_history_now
    };
    let prof_due = lw.is_profile_due(model, is_first_step, is_terminating);
    if !hist_due && !prof_due {
        return Ok(());
    }
    if hist_due {
        lw.sync_history_target(model);
    }
    let hist_hdr =
        if hist_due && lw.needs_history_header_for(model, is_first_step) {
            extras.extra_history_header_items(model)?
        } else {
            Vec::new()
        };
    let hist_cols = if hist_due {
        extras.extra_history_columns(model)
    } else {
        Vec::new()
    };
    let prof_hdr = if prof_due {
        extras.extra_profile_header_items(model)?
    } else {
        Vec::new()
    };
    let prof_cols = if prof_due {
        extras.extra_profile_columns(model)?
    } else {
        Vec::new()
    };
    lw.record_step_with_extras_inner(
        model,
        is_first_step,
        is_terminating,
        Some(hist_due),
        StarStepLogExtras {
            history_header_items: &hist_hdr,
            history_columns: &hist_cols,
            profile_header_items: &prof_hdr,
            profile_columns: &prof_cols,
        },
    )?;
    if hist_due {
        model.aux.step_hist.need_to_update_history_now = false;
        model.controls.output.need_to_set_history_names_etc = false;
    }
    Ok(())
}

/// Executes a single `inlist` stage on `model`, stepping until either a
/// built-in `&controls` termination limit, an [`ExtrasDirective::Terminate`],
/// or `max_steps_cap` is reached.
///
/// # Errors
/// Returns [`StarError`] if a step fails to converge after all retries or if
/// saving the final `.mod` file fails.
pub fn run_inlist_stage(
    model: &mut StarModel,
    bundle: &InlistBundle,
    extras: &mut dyn StarExtras,
    max_steps_cap: Option<usize>,
) -> Result<StageRunReport, StarError> {
    run_inlist_stage_with_logs(model, bundle, extras, max_steps_cap, None)
}

/// Executes a single `inlist` stage on `model`, optionally streaming incremental
/// MESA-format `LOGS/history.data`, `LOGS/profileN.data`, and `LOGS/profiles.index`
/// through `logs_writer` (`#163`).
///
/// # Errors
/// Returns [`StarError`] if step evolution, log emission, or final `.mod` saving fails.
pub fn run_inlist_stage_with_logs(
    model: &mut StarModel,
    bundle: &InlistBundle,
    extras: &mut dyn StarExtras,
    max_steps_cap: Option<usize>,
    logs_writer: Option<&mut StarLogsWriter>,
) -> Result<StageRunReport, StarError> {
    let (rep, _) = run_inlist_stage_with_logs_inner(
        model,
        bundle,
        extras,
        max_steps_cap,
        logs_writer,
    )?;
    Ok(rep)
}

pub(crate) fn is_abnormal_termination(code: &str) -> bool {
    matches!(
        code,
        "min_timestep_limit"
            | "max_number_retries"
            | "redo_limit"
            | "dt_is_zero"
            | "varcontrol_target < min_allowed_varcontrol_target"
            | "invalid dt_next in timestep_controller"
    )
}

/// One star's evolve loop, split as upstream's `run1_star` drives it
/// (`star/job/run_star_support.f90`): [`StageStepper::begin`] is the set-up
/// before the loop, each [`StageStepper::step`] is one `do_evolve_one_step`
/// (`:176-275`), and [`StageStepper::finish`] is the end of the run
/// (`after_evolve_loop` and the termination saves). A driver that interleaves
/// several stars (`star/job/multi_stars_extras.inc`) calls `step` on each in
/// turn; [`run_inlist_stage_with_logs_inner`] calls it until it stops.
pub(crate) struct StageStepper<'a> {
    bundle: &'a InlistBundle,
    _net_dir_guard: crate::micro::NetSearchDirGuard,
    t0: Instant,
    max_steps_cap: Option<usize>,
    cap: usize,
    iterations: usize,
    done: bool,
    init_hr: HistoryRow,
    steps_taken: usize,
    total_newton_iterations: usize,
    total_retries: usize,
    history_rows: Vec<HistoryRow>,
    termination_code: String,
    terminated_by_extras: bool,
    last_default_photo_model: Option<usize>,
    termination_saves_done: bool,
}

impl<'a> StageStepper<'a> {
    /// Set-up before the evolve loop.
    ///
    /// # Errors
    /// As [`run_inlist_stage_with_logs`].
    pub(crate) fn begin(
        model: &mut StarModel,
        bundle: &'a InlistBundle,
        extras: &mut dyn StarExtras,
        max_steps_cap: Option<usize>,
        logs_writer: Option<&mut StarLogsWriter>,
    ) -> Result<Self, StarError> {
        let net_dir_guard =
            crate::micro::NetSearchDirGuard::new(&bundle.case_dir);
        if logs_writer.is_none() && model.controls.colors.use_colors {
            let _ = crate::mesa_history::load_star_colors_context(
                model,
                Some(&bundle.case_dir),
            )?;
        }
        install_star_aux_hooks(extras, model);
        let t0 = Instant::now();

        // `star/job/run_star_support.f90:2014-2019`: positive/zero
        // `steps_to_take_before_terminate` sets `max_model_number = model_number + steps`
        // and MESA still enters `do_evolve_one_step` at least once (`run_star_support.f90:108-116`),
        // stopping via `do_check_limits` with `"max_model_number"`.
        if model.job.steps_to_take_before_terminate >= 0 {
            model.controls.max_model_number =
                Some(model.model_number.saturating_add(
                    model.job.steps_to_take_before_terminate as usize,
                ));
        }
        let cap = max_steps_cap.unwrap_or_else(|| {
            let min_job_cap = if model.job.steps_to_take_before_terminate >= 0 {
                (model.job.steps_to_take_before_terminate as usize)
                    .saturating_add(1)
            } else {
                0
            };
            50_000_usize.max(min_job_cap)
        });
        let init_hr = extract_history_row(model);
        let mut stepper = Self {
            bundle,
            _net_dir_guard: net_dir_guard,
            t0,
            max_steps_cap,
            cap,
            iterations: 0,
            done: false,
            init_hr,
            steps_taken: 0,
            total_newton_iterations: 0,
            total_retries: 0,
            history_rows: Vec::new(),
            termination_code: String::from("max_steps_cap"),
            terminated_by_extras: false,
            last_default_photo_model: None,
            termination_saves_done: false,
        };
        if cap == 0 {
            let was_first_model = model.doing_first_model_of_run;
            if let LimitCheckOutcome::Terminate { code, .. } =
                do_check_limits(model, None, was_first_model)?
            {
                crate::evolve::apply_get_history_info(model, true);
                stepper.termination_code = code;
            }
            if !is_abnormal_termination(&stepper.termination_code)
                && stepper.termination_code != "exceeded max abs rel_run_E_err"
            {
                model.aux.step_hist.need_to_update_history_now = true;
            }
            if let Some(lw) = logs_writer {
                record_logs_step_with_extras(
                    lw,
                    model,
                    extras,
                    was_first_model,
                    true,
                )?;
            }
            model.doing_first_model_of_run = false;
            stepper.done = true;
        }
        Ok(stepper)
    }

    /// Whether the loop has stopped (`continue_evolve_loop = .false.`).
    pub(crate) fn is_done(&self) -> bool {
        self.done
    }

    /// The termination code so far (`max_steps_cap` while running).
    pub(crate) fn termination_code(&self) -> &str {
        &self.termination_code
    }

    fn stop(&mut self) -> bool {
        self.done = true;
        true
    }

    /// One pass of the evolve loop (`do_evolve_one_step`); returns `true`
    /// when the loop stops.
    ///
    /// # Errors
    /// As [`run_inlist_stage_with_logs`].
    pub(crate) fn step(
        &mut self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
        logs_writer: Option<&mut StarLogsWriter>,
    ) -> Result<bool, StarError> {
        if self.done {
            return Ok(true);
        }
        if self.iterations == self.cap {
            return Ok(self.stop());
        }
        self.iterations += 1;
        // Step dump with a selected stage: stop once its window is done.
        if crate::stepdump::stop_after_window() {
            self.termination_code = String::from("stepdump_window_done");
            return Ok(self.stop());
        }
        // `before_step_loop` (`star/job/run_star_support.f90:567-577`)
        // runs before `extras_start_step` (`:191-194`).
        if model.job.enable_adaptive_network {
            crate::adjust_net::check_adjust_net(model, &self.bundle.case_dir)?;
        }
        // `run_star_support.f90:579-582`.
        if model.job.auto_extend_net {
            crate::extend_net::extend_net(model, &self.bundle.case_dir)?;
        }
        // `before_step_loop` (`star/job/run_star_support.f90:596-599`).
        // Upstream runs it after `do_remove_surface` (`:585-594`), whose
        // `remove_surface_*` selectors are not read here: at their
        // defaults (`star_job.defaults:2287-2299`) every branch is a
        // no-op, and setting one is an unsupported control.
        if model.job.remove_fallback_at_each_step {
            crate::remove_center::do_remove_fallback(model, extras)?;
        }
        // `before_step_loop` (`star/job/run_star_support.f90:636-640`):
        // reset cumulative energy error before each step while `star_age`
        // is below `set_cumulative_energy_error_each_step_if_age_less_than`.
        if model.star_age
            < model
                .job
                .set_cumulative_energy_error_each_step_if_age_less_than
        {
            model.aux.cumulative_energy_error =
                model.job.new_cumulative_energy_error;
        }
        match extras.extras_start_step(model) {
            ExtrasDirective::Terminate(reason) => {
                self.termination_code = reason;
                self.terminated_by_extras = true;
                return Ok(self.stop());
            }
            ExtrasDirective::Error(msg) => {
                return Err(StarError::ConvergenceFailure(msg));
            }
            ExtrasDirective::Retry | ExtrasDirective::Redo => {
                return Err(StarError::ConvergenceFailure(String::from(
                    "extras step retry/redo is not yet implemented (#152)",
                )));
            }
            ExtrasDirective::KeepGoing => {}
        }
        // Upstream has no per-step `other_cgrav` / `other_alpha_mlt` call:
        // both run inside `set_hydro_vars` (`set_cgrav`,
        // `star/private/hydro_vars.f90:525,763-776`; `other_alpha_mlt`,
        // `star/private/hydro_vars.f90:572-579`) from the installed
        // `model.aux` handles.

        // Read every step, as upstream does: `okay_to_remesh` in
        // `prepare_for_new_step` and `do_mesh` (`star/private/evolve.f90:1882,
        // 1970`), `mesh_delta_coeff` in `adjust_mesh`
        // (`star/private/adjust_mesh.f90:145`) and `op_split_burn` in
        // `do_struct_burn_mix` (`struct_burn_mix.f90:82,100`). Extras and
        // `star_read_controls` may change them between steps.
        let do_remesh = model.controls.okay_to_remesh
            && model.controls.mesh_delta_coeff > 0.0;
        let op_split_burn = model.controls.op_split_burn;
        // Capture `doing_first_model_of_run` before `finalize_accepted_step`
        // clears it so `do_check_limits` (`phase_of_evolution`) and history/
        // profile cadence (`need_to_save_history_now`) match MESA
        // (`evolve.f90:723,2318-2366`, `history.f90:65-80`).
        let (step_rep, check_term_opt) =
            match crate::evolve::star_evolve_step_outcome_checked(
                model,
                do_remesh,
                op_split_burn,
                true,
                extras,
                crate::evolve::StepChecks::RunStage,
            ) {
                Ok(pair) => pair,
                Err(StarError::Terminated { reason, .. }) => {
                    self.termination_code = reason;
                    return Ok(self.stop());
                }
                Err(e) => return Err(e),
            };
        self.steps_taken += 1;
        self.total_newton_iterations += step_rep.iterations;
        self.total_retries += step_rep.retries;

        // `after_step_loop` (`star/job/run_star_support.f90:689-692`):
        // reset `cumulative_energy_error` before `rel_run_E_err` checks,
        // `extras_finish_step`, and history/profile output.
        if i64::try_from(model.model_number)
            .is_ok_and(|m| m == model.job.set_cumulative_energy_error_at_step)
        {
            model.aux.cumulative_energy_error =
                model.job.new_cumulative_energy_error;
        }

        let in_step_termination = model.aux.step_hist.termination_code.clone();
        // Upstream `after_step_loop` invokes `extras_finish_step` before
        // `star_finish_step` clears `s% doing_first_model_of_run`
        // (`star/job/run_star_support.f90:733-744`, `star/private/evolve.f90:2366`),
        // and `record_logs_step_with_extras` runs before `star_finish_step` clears
        // it below (unless an internal relax/cut inside `extras_finish_step`
        // already cleared it).
        let finish_dir = extras.extras_finish_step(model);
        model.mstar_start = model.mstar;
        // History and profiles are written from the variables the step
        // left (`set_final_vars`, `star/private/hydro_vars.f90:91-164`):
        // `after_step_loop` (`star/job/run_star_support.f90:662-765`) and
        // `star_finish_step` do not set the variables again, so `mlt_vc`
        // and the mixing state keep their end-of-step values.
        if !model.controls.rsp_flag {
            model.sync_mesh_and_pack()?;
        }
        let hr = extract_history_row(model);
        self.history_rows.push(hr);

        let mut will_terminate = false;
        if let Some(code) = in_step_termination {
            self.termination_code = code;
            will_terminate = true;
        } else if let Some(code) = check_term_opt {
            self.termination_code = code;
            will_terminate = true;
            self.terminated_by_extras = true;
        }
        match finish_dir {
            ExtrasDirective::Error(msg) => {
                return Err(StarError::ConvergenceFailure(msg));
            }
            ExtrasDirective::Retry | ExtrasDirective::Redo => {
                return Err(StarError::ConvergenceFailure(String::from(
                    "extras_finish_step must return keep_going or terminate (run_star_support.f90:249)",
                )));
            }
            ExtrasDirective::Terminate(reason) => {
                if !will_terminate {
                    self.termination_code = reason;
                    will_terminate = true;
                    self.terminated_by_extras = true;
                }
            }
            ExtrasDirective::KeepGoing => {}
        }
        if !will_terminate {
            if let LimitCheckOutcome::Terminate { code, .. } =
                do_check_limits(model, None, model.doing_first_model_of_run)?
            {
                crate::evolve::apply_get_history_info(model, true);
                self.termination_code = code;
                will_terminate = true;
            }
        }
        let is_last_cap_step = self.steps_taken == self.cap;
        let is_terminating = will_terminate || is_last_cap_step;
        if model.controls.rsp_flag && model.controls.rsp.write_map {
            let map_log_dir = logs_writer
                .as_deref()
                .filter(|lw| !lw.is_explicit_history_file())
                .map(|lw| lw.log_dir().to_path_buf());
            crate::rsp_driver::rsp_after_step_map(
                model,
                &self.bundle.case_dir,
                map_log_dir.as_deref(),
                extras,
            )?;
        }
        if is_terminating
            && !is_abnormal_termination(&self.termination_code)
            && self.termination_code != "exceeded max abs rel_run_E_err"
        {
            // `terminate_normal_evolve_loop` sets
            // `need_to_update_history_now = .true.` before `star_finish_step`
            // (`star/job/run_star_support.f90:254-258, 785-788`).
            model.aux.step_hist.need_to_update_history_now = true;
        }
        if let Some(lw) = logs_writer {
            // `extras_finish_step` runs before `star_finish_step` in upstream
            // MESA (`star/job/run_star_support.f90:733-744`): `doing_first_model_of_run`,
            // `need_to_update_history_now`, and `need_to_set_history_names_etc`
            // already reflect any in-hook relax, `do_relax_to_star_cut`, or
            // trace-history evaluation (`evolve.f90:1942, 2325-2366`,
            // `history.f90:312-313, 499`, `remove_shells.f90:1384`).
            record_logs_step_with_extras(
                lw,
                model,
                extras,
                model.doing_first_model_of_run,
                is_terminating,
            )?;
        }
        // `star_finish_step` (`star/private/evolve.f90:2366`).
        model.doing_first_model_of_run = false;
        if !model.controls.rsp_flag {
            model.save_start_values()?;
            snapshot_step_start_extras(model);
        }
        // Periodic restart photo output (`star/private/evolve.f90:2340-2361`).
        let photo_interval = model.controls.output.photo_interval;
        if photo_interval > 0
            && model.model_number.is_multiple_of(photo_interval as usize)
        {
            write_photo_to_case_dir(model, &self.bundle.case_dir, "")?;
            self.last_default_photo_model = Some(model.model_number);
        }
        // Mid-run `save_photo_number` save (`star/job/run_star_support.f90:263,1276-1281`).
        if !is_terminating
            && model.job.save_photo_number >= 0
            && model.model_number == model.job.save_photo_number as usize
        {
            let fname = model.job.save_photo_filename.trim();
            if !fname.is_empty()
                || self.last_default_photo_model != Some(model.model_number)
            {
                write_photo_to_case_dir(model, &self.bundle.case_dir, fname)?;
                if fname.is_empty() {
                    self.last_default_photo_model = Some(model.model_number);
                }
            }
        }
        if let Some(rel_err) = rel_run_e_err_exceeds_warn_limit(model) {
            eprintln!(
                "WARNING: rel_run_E_err  {}  {:.16e}",
                model.model_number, rel_err
            );
        }
        if let Some(rel_err) = virial_thm_rel_err_exceeds_warn_limit(model) {
            eprintln!(
                "WARNING: virial_thm_rel_err  {}  {:.16e}",
                model.model_number, rel_err
            );
        }
        if will_terminate {
            return Ok(self.stop());
        }
        // `adjust_tau_factor`, `do_rotation_near_zams` and `do_rotation`
        // after `star_finish_step` returned `keep_going`
        // (`star/job/run_star_support.f90:752-763`).
        crate::job_rotation::after_step_rotation_and_tau(model, extras)?;
        Ok(false)
    }

    /// End of the run: `after_evolve_loop`, then the termination saves
    /// ([`Self::termination_saves`]) unless a driver already ran them in the
    /// star's step.
    ///
    /// # Errors
    /// As [`run_inlist_stage_with_logs`].
    pub(crate) fn finish(
        self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
    ) -> Result<(StageRunReport, bool), StarError> {
        self.finish_inner(model, extras, true)
    }

    /// End of the run of a star whose evolve loop a driver stopped before the
    /// star terminated (`do_run_multi_stars`, `star/job/
    /// multi_stars_extras.inc:91-101`): `result_reason = forced_stop`, then
    /// `after_evolve_loop` only. The termination saves belong to
    /// `terminate_normal_evolve_loop` (`star/job/run_star_support.f90:
    /// 770-825`), which such a star never reaches.
    ///
    /// # Errors
    /// As [`run_inlist_stage_with_logs`].
    pub(crate) fn finish_forced_stop(
        mut self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
    ) -> Result<(StageRunReport, bool), StarError> {
        self.termination_code = String::from("forced_stop");
        self.finish_inner(model, extras, false)
    }

    /// The saves of `terminate_normal_evolve_loop` (`star/job/
    /// run_star_support.f90:768-825`) for a stopped star: the termination
    /// photo, model and pulsation data. `do_run_multi_stars` reaches them
    /// inside the star's step, when `do_evolve_one_step` returns `terminate`
    /// with a normal result (`:252-257`), before `after_evolve_loop` runs for
    /// every star at the end of the run (`star/job/
    /// multi_stars_extras.inc:91-101`). [`Self::finish`] runs them after
    /// `extras_after_evolve` unless they already ran. A no-op after an
    /// abnormal termination, whose result is not normal, or on a second call.
    ///
    /// # Errors
    /// As [`run_inlist_stage_with_logs`].
    pub(crate) fn termination_saves(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        if self.termination_saves_done
            || is_abnormal_termination(&self.termination_code)
        {
            return Ok(());
        }
        self.termination_saves_done = true;
        let bundle = self.bundle;
        let termination_code = self.termination_code.as_str();
        let term_str_ok = termination_code_string_okay(
            &model.job.required_termination_code_string,
            termination_code,
        );

        // Termination photo save (`star/job/run_star_support.f90:789-790,823,1276-1281`).
        let save_photo_at_end = (model.job.save_photo_when_terminate
            && term_str_ok)
            || (model.job.save_photo_number >= 0
                && model.model_number == model.job.save_photo_number as usize);
        if save_photo_at_end {
            let fname = model.job.save_photo_filename.trim();
            if !fname.is_empty()
                || self.last_default_photo_model != Some(model.model_number)
            {
                write_photo_to_case_dir(model, &bundle.case_dir, fname)?;
            }
        }

        // A step-capped smoke stage takes the same `do_saves` path as a normal
        // termination so later stages can reload the handoff model.
        let is_capped_smoke =
            self.max_steps_cap.is_some() && termination_code == "max_steps_cap";

        // Termination model save (`star/job/run_star_support.f90:791-792,823,1270-1274`).
        if (term_str_ok || is_capped_smoke)
            && model.job.save_model_when_terminate
            && !model.job.save_model_filename.is_empty()
            && !model
                .job
                .save_model_filename
                .eq_ignore_ascii_case("undefined")
        {
            let out_path = bundle.case_dir.join(&model.job.save_model_filename);
            write_mod_to_path(model, &out_path)?;
        }

        // Termination pulsation data save (`star/job/run_star_support.f90:793-794,1283-1290`).
        if model.job.save_pulse_data_when_terminate {
            let _ = write_pulse_data_to_case_dir(
                model,
                &bundle.case_dir,
                &model.job.save_pulse_data_filename,
            )?;
        }

        Ok(())
    }

    fn finish_inner(
        mut self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
        termination_saves: bool,
    ) -> Result<(StageRunReport, bool), StarError> {
        extras.extras_after_evolve(model)?;
        if termination_saves {
            self.termination_saves(model)?;
        }
        let StageStepper {
            bundle,
            _net_dir_guard: _guard,
            t0,
            init_hr,
            steps_taken,
            total_newton_iterations,
            total_retries,
            history_rows,
            termination_code,
            terminated_by_extras,
            ..
        } = self;

        let final_history = history_rows.last().copied().unwrap_or(init_hr);

        Ok((
            StageRunReport {
                inlist_name: bundle.entry_inlist.clone(),
                steps_taken,
                total_newton_iterations,
                total_retries,
                termination_code,
                runtime_sec: t0.elapsed().as_secs_f64(),
                final_history,
                history_rows,
                counters: Some(StageCounters::of_model(model)),
            },
            terminated_by_extras,
        ))
    }
}

fn run_inlist_stage_with_logs_inner(
    model: &mut StarModel,
    bundle: &InlistBundle,
    extras: &mut dyn StarExtras,
    max_steps_cap: Option<usize>,
    mut logs_writer: Option<&mut StarLogsWriter>,
) -> Result<(StageRunReport, bool), StarError> {
    let mut stepper = StageStepper::begin(
        model,
        bundle,
        extras,
        max_steps_cap,
        logs_writer.as_deref_mut(),
    )?;
    while !stepper.step(model, extras, logs_writer.as_deref_mut())? {}
    stepper.finish(model, extras)
}

/// Verifies bit-identical `.photo` restart parity on `model`:
/// 1. Clones `model`, advances 1 warm-up step if `lnd_old` is unpopulated so
///    H211 filter memory (`dt_limit_ratio_old`) and `*_old` arrays are active,
///    then serializes `.photo` bytes and deserializes a fresh `restarted` model.
/// 2. Evolves both `continued` and `restarted` for `n_verify_steps` steps.
/// 3. Asserts `compute_photo_checksum` of both serialized states is equal.
///
/// # Errors
/// Returns [`StarError`] if `.photo` serialization, step evolution, or
/// bit-identical checksum comparison fails.
pub fn verify_photo_restart_parity(
    model: &StarModel,
    n_verify_steps: usize,
) -> Result<(u64, u64), StarError> {
    let mut continued = model.clone();
    // Clear age-stop limits on the cloned parity models so a model that ended
    // at `max_age`, `max_age_in_days`, or `max_age_in_seconds` can still take
    // `n_verify_steps` continuation steps instead of immediately returning
    // `StarError::Terminated`.
    continued.controls.max_age = -1.0;
    continued.controls.ts_stop.max_age_in_days = -1.0;
    continued.controls.max_age_in_seconds = None;
    continued
        .controls
        .ts_stop
        .num_adjusted_dt_steps_before_max_age = 0;
    continued.aux.step_hist.using_revised_max_yr_dt = false;
    if continued.dt_next <= 0.0 {
        let fallback_dt = continued.dt.max(continued.dt_old);
        if fallback_dt > 0.0 {
            continued.dt_next = fallback_dt;
        }
    }
    let do_remesh = continued.controls.okay_to_remesh
        && continued.controls.mesh_delta_coeff > 0.0;
    let op_split = continued.controls.op_split_burn;
    if continued.lnd_old.is_empty() || continued.doing_first_model_of_run {
        star_evolve_step(&mut continued, do_remesh, op_split, true)?;
    }

    let photo_bytes = write_photo_bytes(&continued);
    let mut restarted = load_photo_bytes(&photo_bytes)?;
    // Re-attach non-serialized `other_*` callback handles onto the reloaded
    // photo model (matching MESA's `extras_controls` hook re-registration on
    // restart; `.photo` files serialize numerical state only).
    restarted
        .aux
        .tidal_deformation
        .clone_from(&continued.aux.tidal_deformation);
    restarted
        .aux
        .binary_other_torque
        .clone_from(&continued.aux.binary_other_torque);
    restarted
        .aux
        .binary_other_torque_implicit
        .clone_from(&continued.aux.binary_other_torque_implicit);
    restarted
        .aux
        .other_overshooting_scheme
        .clone_from(&continued.aux.other_overshooting_scheme);
    restarted
        .aux
        .other_adjust_mlt_gradt_fraction
        .clone_from(&continued.aux.other_adjust_mlt_gradt_fraction);
    restarted
        .aux
        .other_mesh_functions
        .clone_from(&continued.aux.other_mesh_functions);
    restarted
        .aux
        .other_mesh_delta_coeff_factor
        .clone_from(&continued.aux.other_mesh_delta_coeff_factor);

    for _ in 0..n_verify_steps {
        star_evolve_step(&mut continued, do_remesh, op_split, true)?;
        star_evolve_step(&mut restarted, do_remesh, op_split, true)?;
    }

    let (b_cont, b_rest) =
        (write_photo_bytes(&continued), write_photo_bytes(&restarted));
    let (c_cont, c_rest) = (
        compute_photo_checksum(&b_cont),
        compute_photo_checksum(&b_rest),
    );
    if c_cont != c_rest {
        let diff_at = b_cont
            .iter()
            .zip(&b_rest)
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| b_cont.len().min(b_rest.len()));
        return Err(StarError::IoError(format!(
            "photo restart parity mismatch at byte {diff_at}: {c_cont:#x} != {c_rest:#x}"
        )));
    }
    Ok((c_cont, c_rest))
}

/// Executes all stages of an upstream MESA `test_suite` case directory
/// according to its `./rn` script (`skip_optional` controls whether
/// `MESA_SKIP_OPTIONAL` branches are skipped).
///
/// # Errors
/// Returns [`StarError`] if `inlist` parsing or stage execution fails.
pub fn run_test_suite_case(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
) -> Result<CaseRunReport, StarError> {
    run_test_suite_case_with_logs(
        orig_case_dir,
        skip_optional,
        max_steps_per_stage,
        verify_restart,
        StarLogsOptions::default(),
    )
}

/// Executes all stages of an upstream MESA `test_suite` case directory while
/// optionally streaming incremental MESA-format `LOGS/history.data`,
/// `LOGS/profileN.data`, and `LOGS/profiles.index` files according to `logs_opts` (`#163`).
///
/// Uses default strict inlist validation (`allow_unsupported_controls = false`).
///
/// # Errors
/// Returns [`StarError`] if `inlist` parsing, stage execution, or log output fails.
pub fn run_test_suite_case_with_logs(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
) -> Result<CaseRunReport, StarError> {
    run_test_suite_case_with_options(
        orig_case_dir,
        skip_optional,
        max_steps_per_stage,
        verify_restart,
        logs_opts,
        InlistLoadOptions::default(),
    )
}

/// Executes all stages of an upstream MESA `test_suite` case directory with
/// explicit `logs_opts` and `load_opts` (`#147`).
///
/// # Errors
/// Returns [`StarError`] if `inlist` parsing, stage execution, or log output fails.
pub fn run_test_suite_case_with_options(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    load_opts: InlistLoadOptions,
) -> Result<CaseRunReport, StarError> {
    let mut extras = DefaultStarExtras;
    run_test_suite_case_with_extras(
        orig_case_dir,
        skip_optional,
        max_steps_per_stage,
        verify_restart,
        logs_opts,
        load_opts,
        &mut extras,
    )
}

/// Executes all stages of an upstream MESA `test_suite` case directory with
/// explicit `logs_opts`, `load_opts`, and caller-supplied [`StarExtras`] hooks.
///
/// # Errors
/// Returns [`StarError`] if `inlist` parsing, stage execution, or log output fails.
pub fn run_test_suite_case_with_extras(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    load_opts: InlistLoadOptions,
    extras: &mut dyn StarExtras,
) -> Result<CaseRunReport, StarError> {
    let t0 = Instant::now();
    let staging = TempCaseStaging::new(orig_case_dir)?;
    let case_dir = staging.staged_dir.as_path();
    let _net_dir_guard = crate::micro::NetSearchDirGuard::new(case_dir);
    extras.set_staged_case_dir(case_dir);
    extras
        .set_profile_output(logs_opts.write_profiles_override.unwrap_or(true));
    let output_dir = logs_opts.output_root.or_else(|| {
        logs_opts
            .explicit_history_file
            .and_then(Path::parent)
            .filter(|p| !p.as_os_str().is_empty())
    });
    extras.set_output_dir(output_dir);
    let case_name = case_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let (rn_stages, multi_stars) =
        parse_rn_stages_with_multi_stars(case_dir, skip_optional)?;

    // Each `do_one` is a separate MESA process: nothing but files in the
    // work directory crosses a stage boundary, so the model of a finished
    // stage is kept only for the end-of-case assertions and never handed to
    // the next stage (`star/job/run_star_support.f90:do_load1_star`).
    let mut last_stage_model: Option<StarModel> = None;
    let mut stage_reports = Vec::with_capacity(rn_stages.len());
    let (mut total_steps, mut total_newton, mut total_retries) = (0, 0, 0);
    let mut photo_restart_verified = false;
    let mut terminated_in_init = false;
    let mut last_stage_terminated_by_extras = false;
    let mut all_required_terminations_ok = true;

    let mut next_stage = 0;
    while next_stage < rn_stages.len() {
        let stage = &rn_stages[next_stage];
        // The `do_one` of a multi-star run (`./star` runs
        // `do_run_multi_stars`): its stars evolve together, one report each.
        if let Some(job) =
            multi_stars.as_ref().filter(|j| j.first_stage == next_stage)
        {
            next_stage += job.num_stars;
            let outcomes = crate::multi_stars::run_multi_stars(
                job,
                case_dir,
                load_opts,
                &logs_opts,
                extras,
                max_steps_per_stage,
            )?;
            let mut stop_case = false;
            for o in outcomes {
                let (rep, model) = (o.report, o.model);
                last_stage_terminated_by_extras = o.terminated_by_extras;
                let stage_abnormal =
                    is_abnormal_termination(&rep.termination_code);
                // A star the loop stopped never reaches
                // `terminate_normal_evolve_loop`, the only place upstream
                // checks `required_termination_code_string`
                // (`star/job/run_star_support.f90:828-842`).
                let stage_term_ok = o.forced_stop
                    || termination_code_string_okay(
                        &model.job.required_termination_code_string,
                        &rep.termination_code,
                    );
                if !stage_term_ok {
                    all_required_terminations_ok = false;
                }
                let is_capped_smoke = max_steps_per_stage.is_some()
                    && rep.termination_code == "max_steps_cap";
                if verify_restart && !photo_restart_verified && !stage_abnormal
                {
                    let (c1, c2) = verify_photo_restart_parity(&model, 1)?;
                    photo_restart_verified = c1 == c2;
                }
                total_steps += rep.steps_taken;
                total_newton += rep.total_newton_iterations;
                total_retries += rep.total_retries;
                stage_reports.push(rep);
                last_stage_model = Some(model);
                if stage_abnormal || (!stage_term_ok && !is_capped_smoke) {
                    stop_case = true;
                }
            }
            if stop_case || crate::stepdump::selected_stage_ended() {
                break;
            }
            continue;
        }
        next_stage += 1;
        match stage {
            RnStage::CopyCheckpoint { src_mod, dst_mod } => {
                last_stage_model = None;
                last_stage_terminated_by_extras = false;
                let (src, dst) =
                    (case_dir.join(src_mod), case_dir.join(dst_mod));
                if !src.exists() {
                    return Err(StarError::IoError(format!(
                        "missing checkpoint '{}' for copy to '{}'",
                        src.display(),
                        dst.display()
                    )));
                }
                fs::copy(&src, &dst).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to copy checkpoint {} -> {}: {e}",
                        src.display(),
                        dst.display()
                    ))
                })?;
            }
            RnStage::DoOne {
                inlist,
                output_mod,
                logs_dir,
            } => {
                crate::stepdump::begin_stage();
                crate::phase_tap::begin_stage();
                let bundle = InlistBundle::from_file_in_case_dir_with_options(
                    case_dir, inlist, load_opts,
                )?;
                // Remove stale stage output `.mod` before execution so a
                // `required_termination_code_string` mismatch cannot mask a
                // withheld save, and missing stage output fails loudly
                // (`star/test_suite/test_suite_helpers:22`).
                if let Some(out_name) = output_mod {
                    let out_path = case_dir.join(out_name);
                    if out_path.is_file() {
                        fs::remove_file(&out_path).map_err(|e| {
                            StarError::IoError(format!(
                                "failed to remove stale {}: {e}",
                                out_path.display()
                            ))
                        })?;
                    }
                }

                let mut model = match init_or_update_model_from_bundle_outcome(
                    &bundle, None, extras,
                )? {
                    InitModelOutcome::Model(m) => *m,
                    InitModelOutcome::Terminate(reason) => {
                        terminated_in_init = true;
                        if !termination_code_string_okay(
                            &bundle.job.required_termination_code_string,
                            &reason,
                        ) {
                            all_required_terminations_ok = false;
                        }
                        stage_reports.push(StageRunReport {
                            inlist_name: bundle.entry_inlist.clone(),
                            steps_taken: 0,
                            total_newton_iterations: 0,
                            total_retries: 0,
                            termination_code: reason,
                            runtime_sec: t0.elapsed().as_secs_f64(),
                            final_history: HistoryRow::default(),
                            history_rows: Vec::new(),
                            counters: None,
                        });
                        break;
                    }
                };

                let mut stage_logs = logs_opts.build_writer_with_extras(
                    &model,
                    case_dir,
                    logs_dir.as_deref(),
                    extras,
                )?;
                extras.set_logs_dir(
                    stage_logs.as_ref().map(StarLogsWriter::log_dir),
                );

                let (rep, stage_terminated_by_extras) =
                    run_inlist_stage_with_logs_inner(
                        &mut model,
                        &bundle,
                        extras,
                        max_steps_per_stage,
                        stage_logs.as_mut(),
                    )?;
                last_stage_terminated_by_extras = stage_terminated_by_extras;

                let stage_abnormal =
                    is_abnormal_termination(&rep.termination_code);
                let stage_term_ok = termination_code_string_okay(
                    &model.job.required_termination_code_string,
                    &rep.termination_code,
                );
                if !stage_term_ok {
                    all_required_terminations_ok = false;
                }
                let is_capped_smoke = max_steps_per_stage.is_some()
                    && rep.termination_code == "max_steps_cap";
                let stage_term_mismatch = !stage_term_ok && !is_capped_smoke;
                if verify_restart && !photo_restart_verified && !stage_abnormal
                {
                    let (c1, c2) = verify_photo_restart_parity(&model, 1)?;
                    photo_restart_verified = c1 == c2;
                }
                if !stage_abnormal && !stage_term_mismatch && !is_capped_smoke {
                    if let Some(out_name) = output_mod {
                        let out_path = case_dir.join(out_name);
                        if !out_path.is_file() {
                            return Err(StarError::IoError(format!(
                                "failed to create {} when running {} \
                                 (`star/test_suite/test_suite_helpers:32-43`)",
                                out_path.display(),
                                inlist
                            )));
                        }
                    }
                }
                total_steps += rep.steps_taken;
                total_newton += rep.total_newton_iterations;
                total_retries += rep.total_retries;
                stage_reports.push(rep);
                last_stage_model = Some(model);
                let capped_missing_handoff = is_capped_smoke
                    && output_mod.as_ref().is_some_and(|out_name| {
                        !case_dir.join(out_name).is_file()
                    });
                if stage_abnormal
                    || stage_term_mismatch
                    || capped_missing_handoff
                {
                    break;
                }
                // A selected step-dump stage is the last one that matters.
                if crate::stepdump::selected_stage_ended() {
                    break;
                }
            }
        }
    }

    let runtime_sec = t0.elapsed().as_secs_f64();
    let assertions_passed = terminated_in_init
        || last_stage_model
            .as_ref()
            .is_some_and(|m| m.nz >= 2 && m.teff.is_finite() && m.teff > 0.0);
    let final_hr = stage_reports
        .last()
        .map(|s| s.final_history)
        .or_else(|| last_stage_model.as_ref().map(extract_history_row));
    let termination_code = stage_reports.last().map_or_else(
        || String::from("no_stages_executed"),
        |s| s.termination_code.clone(),
    );
    let abnormal_termination = is_abnormal_termination(&termination_code);
    let reached_terminal_stop = (last_stage_terminated_by_extras
        || !termination_code.is_empty())
        && termination_code != "max_steps_cap"
        && termination_code != "no_stages_executed"
        && !abnormal_termination;
    let passed = assertions_passed
        && reached_terminal_stop
        && all_required_terminations_ok
        && (terminated_in_init || !verify_restart || photo_restart_verified);

    Ok(CaseRunReport {
        case_name,
        tier: 0,
        passed,
        termination_code,
        stages: stage_reports,
        total_steps,
        total_newton_iterations: total_newton,
        total_retries,
        total_runtime_sec: runtime_sec,
        wall_time_ms: runtime_sec * 1000.0,
        final_teff: final_hr.map_or(0.0, |h| flexmesa_math::exp10(h.log_teff)),
        final_log_l: final_hr.map_or(0.0, |h| h.log_l),
        final_log_r: final_hr.map_or(0.0, |h| h.log_r),
        final_log_tc: final_hr.map_or(0.0, |h| h.log_center_t),
        final_log_rhoc: final_hr.map_or(0.0, |h| h.log_center_rho),
        final_center_h1: final_hr.map_or(0.0, |h| h.center_h1),
        final_center_he4: final_hr.map_or(0.0, |h| h.center_he4),
        photo_restart_verified,
        assertions_passed,
    })
}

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

    struct FinishStepNumRelaxExtras {
        trigger_model: usize,
        num_relax_steps: isize,
        done: bool,
    }

    impl crate::StarExtras for FinishStepNumRelaxExtras {
        fn extras_finish_step(
            &mut self,
            model: &mut crate::StarModel,
        ) -> crate::ExtrasDirective {
            if !self.done && model.model_number == self.trigger_model {
                self.done = true;
                if let Err(e) = crate::relax_driver::do_relax_num_steps(
                    model,
                    self.num_relax_steps,
                    10.0 * flexmesa_const::SECYER,
                    &mut super::DefaultStarExtras,
                ) {
                    return crate::ExtrasDirective::Error(e.to_string());
                }
            }
            crate::ExtrasDirective::KeepGoing
        }
    }

    fn run_post_relax_interval_case(
        label: &str,
        history_interval: usize,
        num_relax_steps: isize,
    ) -> Vec<f64> {
        let base = std::env::temp_dir().join(format!(
            "flexmesa_star_1011_cadence_{label}_{}",
            std::process::id()
        ));
        let case_dir = base.join("case");
        let out_dir = base.join("out");
        std::fs::create_dir_all(&case_dir).expect("mkdir case");
        std::fs::create_dir_all(&out_dir).expect("mkdir out");
        std::fs::write(
            case_dir.join("history_columns.list"),
            "model_number\nstar_age\nstar_mass\n",
        )
        .expect("write history_columns.list");
        std::fs::write(
            case_dir.join("inlist"),
            format!(
                "&star_job\n\
                   set_initial_model_number = .true.\n\
                   initial_model_number = 0\n\
                 /\n\
                 &kap\n\
                   Zbase = 0.02d0\n\
                 /\n\
                 &controls\n\
                   initial_mass = 1.0d0\n\
                   initial_z = 0.02d0\n\
                   history_interval = {history_interval}\n\
                   write_profiles_flag = .false.\n\
                   max_model_number = 9\n\
                 /\n"
            ),
        )
        .expect("write inlist");
        let bundle = crate::InlistBundle::from_file(&case_dir.join("inlist"))
            .expect("bundle");
        let mut extras = FinishStepNumRelaxExtras {
            trigger_model: 6,
            num_relax_steps,
            done: false,
        };
        let mut model = crate::star_job_init::init_or_update_model_from_bundle(
            &bundle,
            None,
            &mut extras,
        )
        .expect("init");
        let mut lw = crate::StarLogsWriter::for_stage(
            &model,
            &case_dir,
            &out_dir,
            None,
            Some(false),
        )
        .expect("logs writer");
        let rep = super::run_inlist_stage_with_logs(
            &mut model,
            &bundle,
            &mut extras,
            None,
            Some(&mut lw),
        )
        .expect("run stage");
        assert_eq!(rep.termination_code, "max_model_number");
        let tbl = crate::read_mesa_log_file(
            &out_dir.join("LOGS").join("history.data"),
        )
        .expect("read history.data");
        let models = tbl.column("model_number").expect("model_number").to_vec();
        let _ = std::fs::remove_dir_all(&base);
        models
    }

    #[test]
    fn test_1011_post_relax_cadence_overwrites_interval_row_per_evolve_1942() {
        // On model 6 (`history_interval = 3`), `do_one_check_model` arms
        // `need_to_update_history_now = true`. Running `do_relax_num_steps(2)`
        // in `extras_finish_step` runs relax steps 7 and 8; step 8's
        // `prepare_for_new_step` clears `need_to_update_history_now = false`
        // (`evolve.f90:1942`) and `8 % 3 != 0` (`do_one_utils.f90:514-534`),
        // so `star_finish_step` (`evolve.f90:2325`) skips main step 6.
        assert_eq!(
            run_post_relax_interval_case("skip6", 3, 2),
            vec![1.0, 3.0, 9.0]
        );

        // When the final relax step (`model 8`) satisfies `mod(8, 2) == 0`,
        // `do_bare_bones_check_model` re-arms `need_to_update_history_now = true`
        // while `do_history_file = false` (`relax.f90:3986`) keeps it armed
        // until main `star_finish_step`, which writes model 6.
        assert_eq!(
            run_post_relax_interval_case("keep6", 2, 2),
            vec![1.0, 2.0, 4.0, 6.0, 8.0, 9.0]
        );
    }
}
