// SPDX-License-Identifier: GPL-3.0-or-later
//! Face-centered temperature gradients, Mixing-Length Theory, Time-Dependent
//! Convection, Semiconvection, and Thermohaline Mixing (`set_mlt_vars`,
//! `do1_mlt_2`, `check_for_redo_MLT`, `set_gradT_excess_alpha` in
//! `star/private/turb_info.f90` and `star/private/turb_support.f90`), and
//! top-level microphysics/hydro variable evaluation (`set_hydro_vars` in
//! `star/private/hydro_vars.f90`).

use spyres_const::{
    MixingType, BOLTZ_SIGMA, CGAS, CLIGHT, CRAD, FOUR_PI, LN10,
};
use spyres_eos::{I_CHI_RHO, I_CHI_T, I_CP, I_GRAD_AD, I_LN_E, I_PHASE};
use spyres_turb::{
    set_mlt, set_semiconvection, set_tdc, set_thermohaline, MltInputs,
    MltOption, MltParams, SemiconvectionInputs, SemiconvectionParams,
    TdcInputs, TdcParams, ThermohalineInputs, ThermohalineOption,
    ThermohalineParams,
};

use crate::controls::controls::StarError;
pub use crate::hydro::brunt_surf::{do_brunt_b, do_brunt_n2, eval_surf_bc};
use crate::micro::cache::MicrophysicsCache;
use crate::mix::mixing_state::driving_species_for_cid;
use crate::state::model::StarModel;
use crate::state::star_ad::{
    StarAdExt, StarAdOrder1, I_LND_00, I_LND_M1, I_LNR_00, I_L_00,
};

/// Evaluates face-centered radiative, adiabatic, Ledoux, and actual temperature
/// gradients ($\nabla_{\mathrm{rad}}, \nabla_{\mathrm{ad}}, \nabla_L, \nabla_T$),
/// pressure scale height $H_P$, convective velocity $v_{\mathrm{conv}}$, and
/// diffusivity $D_{\mathrm{MLT}}$ with 3-cell stencil [`StarAdOrder1`] partials
/// across all faces `k = 0..nz` (`set_mlt_vars` in
/// `star/private/turb_info.f90:40-67`).
///
/// Writes only to MLT outputs (`mlt_mixing_type`, `mlt_d`, `mlt_cdc`, `mlt_vc`,
/// `mlt_gamma`, `mlt_mixing_length`, `gradt`, `gradr`, `gradl`, `grada_face`,
/// `scale_height`) and never overwrites `model.mixing_type`, `model.d_mix`, or
/// `model.conv_vel`.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `set_mlt` / `set_tdc` fails at
/// any face.
pub fn set_mlt_vars(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    if model.aux.fixed_gradr_sticky.len() != nz {
        model.aux.fixed_gradr_sticky.resize(nz, false);
    }
    if model.aux.mixing.mlt_mixing_type.len() != nz {
        model.aux.mixing.resize(nz);
    }
    // Upstream `set_mlt_vars` (`star/private/turb_info.f90:40-67`) does not
    // clear `fixed_gradr_for_rest_of_solver_iters`; `set_hydro_vars` does,
    // under `.not. skip_mixing_info` (`star/private/hydro_vars.f90:567-570`).
    set_mlt_vars_range(model, 0, nz - 1)
}

/// Refreshes the rotation information that `set_hydro_vars` sets before the
/// gradients (`star/private/hydro_vars.f90:539-543`), whether or not MLT is
/// evaluated; [`rotation_info_refreshed`] says when.
/// Upstream reads `j_rot` as it stands: it is set where `omega` is set
/// (`read_model.f90:102-129`, `set_uniform_omega` in
/// `hydro_rotation.f90:492-535`), not here.
fn refresh_rotation_info(model: &mut StarModel) {
    if model.controls.rotation_flag {
        crate::hydro::rotation::set_rotation_info(model, true);
    }
}

/// Whether `set_hydro_vars` with `skips` runs `set_rotation_info`: upstream's
/// `.not. skip_rotation .or. w_div_wc_flag` (`star/private/hydro_vars.f90:539`),
/// where only the solver's skip set has `skip_rotation`
/// (`star/private/solver_support.f90:832`). A caller that keeps the rotation
/// information ([`set_hydro_vars_keep_rotation_info`]) has no upstream
/// `set_hydro_vars` at that point.
pub(crate) fn rotation_info_refreshed(
    model: &StarModel,
    skips: SetHydroVarsSkips,
) -> bool {
    if skips.solver || skips.rotation {
        model.controls.w_div_wc_flag
    } else {
        !skips.keep_rotation_info
    }
}

/// Evaluates `do1_mlt_2` over the inclusive face range `k_lo..=k_hi` and
/// applies `make_gradr_sticky_in_solver_iters` after solver iteration 3
/// (`set_mlt_vars` in `star/private/turb_info.f90:40-67`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if any face MLT/TDC evaluation fails.
pub(crate) fn set_mlt_vars_range(
    model: &mut StarModel,
    k_lo: usize,
    k_hi: usize,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || k_lo > k_hi || k_hi >= nz {
        return Ok(());
    }
    if model.aux.fixed_gradr_sticky.len() != nz {
        model.aux.fixed_gradr_sticky.resize(nz, false);
    }
    if model.aux.mixing.mlt_mixing_type.len() != nz {
        model.aux.mixing.resize(nz);
    }
    // `s% solver_iter > 3` (`star/private/turb_info.f90:56`).
    let solver_iter = model.aux.solver_iter;
    for k in k_lo..=k_hi {
        let make_sticky = do1_mlt_2(model, k, None, None)?;
        if make_sticky && solver_iter > 3 && !model.aux.fixed_gradr_sticky[k] {
            model.aux.fixed_gradr_sticky[k] =
                model.aux.mixing.mlt_mixing_type[k] == MixingType::NoMixing;
        }
    }
    Ok(())
}

/// Updates Lagrangian mass-diffusion coefficients `model.sig` from `model.d_mix`
/// by delegating to [`crate::mix::mix_info::compute_convection_sigmas`].
pub fn update_sig_from_d_mix(model: &mut StarModel) -> Result<(), StarError> {
    let eff_mix_factor = if model.controls.do_mix {
        model.controls.mix_factor
    } else {
        0.0
    };
    crate::mix::mix_info::compute_convection_sigmas(
        model,
        model.dt,
        eff_mix_factor,
        model.controls.sig_term_limit,
    )
}

/// Switches face `k` to radiative transport for MLT variables
/// (`switch_to_radiative` in `star/private/turb_info.f90:389-399`).
pub(crate) fn switch_to_radiative(model: &mut StarModel, k: usize) {
    if k >= model.nz {
        return;
    }
    model.aux.mixing.mlt_mixing_type[k] = MixingType::NoMixing;
    model.aux.mixing.mlt_mixing_length[k] = 0.0;
    model.mlt_d[k] = 0.0;
    model.mlt_cdc[k] = 0.0;
    model.mlt_vc[k] = 0.0;
    model.gradt_ad[k] = model.gradr_ad[k];
    model.gradt[k] = model.gradt_ad[k].val;
    // Upstream `switch_to_radiative` leaves `s% gradT_sub_grada(k)` as it was
    // (`star/private/turb_info.f90:389-399`); only `adjust_gradT_fraction`
    // writes it (`turb_info.f90:354`).
}

/// Wraps cell `k`'s specific internal energy `model.energy[k]` as a
/// cell-centered [`StarAdOrder1`] (`wrap_e_00` in
/// `star/private/auto_diff_support.f90:528-536`).
#[inline]
fn wrap_e_cell(model: &StarModel, k: usize) -> StarAdOrder1 {
    let e_k = model.energy[k];
    if e_k != 0.0 && model.rho[k] > 0.0 && model.t[k] > 0.0 {
        let de_drho = model.eos_d_dlnd[k][I_LN_E] * e_k / model.rho[k];
        let cv = model.eos_d_dlnt[k][I_LN_E] * e_k / model.t[k];
        return StarAdOrder1::from_dlnd_dlnt_00(
            e_k,
            de_drho * model.rho[k],
            cv * model.t[k],
        );
    }
    StarAdOrder1::from_dlnd_dlnt_00(
        model.ln_e[k],
        model.eos_d_dlnd[k][I_LN_E],
        model.eos_d_dlnt[k][I_LN_E],
    )
    .exp()
}

/// `starspot_tweak_gradr` (`star/private/starspots.f90:41-66`): divides
/// `gradr` by `fspot*xspot_of_r^4 + 1 - fspot`, with
/// `xspot_of_r = (P - PB_i)/P`, outside relaxation and the first model of a
/// run.
fn starspot_tweak_gradr(
    model: &StarModel,
    p: StarAdOrder1,
    gradr: StarAdOrder1,
) -> StarAdOrder1 {
    if !model.aux.doing_relax && !model.doing_first_model_of_run {
        let c = &model.controls;
        let mu_ideal_gas = model.mu[0];
        let r2 = spyres_math::pow2(model.r[0]);
        let teff_local = spyres_math::pow(
            model.lum[0] / (FOUR_PI * BOLTZ_SIGMA * r2),
            0.25,
        );
        let pb_i =
            (CGAS * model.rho[0] / mu_ideal_gas) * (1.0 - c.xspot) * teff_local;
        let xspot_of_r = (p - pb_i) / p;
        gradr / (xspot_of_r.pow4() * c.fspot + 1.0 - c.fspot)
    } else {
        gradr
    }
}

/// `gradr_factor` of `do1_mlt_2` at face `k` (`star/private/turb_info.f90:85,
/// 125-129`), an `auto_diff_real_star_order1`: `ft_rot/fp_rot*gradr_factor(k)`
/// with the rotation correction, else `gradr_factor(k)`.
///
/// `ft_rot` and `fp_rot` are `auto_diff_real_star_order1`
/// (`star_data/public/star_data_step_work.inc:153`) and carry the `lnR_00`
/// partials that `set_rotation_info` gives them, nonzero with a tidal
/// deformation hook (`star/private/hydro_rotation.f90:568-573`,
/// `binary/private/binary_roche_deformation.f90:284-285`), and with
/// `w_div_wc_flag` their `i_w_div_wc_00` partials (`hydro_rotation.f90:799-804`).
/// `ft_rot/fp_rot` is `div_self`
/// (`auto_diff/private/auto_diff_real_star_order1_module.f90:1069-1075`): value
/// `ft * powm1(fp) = ft * (1.0 / fp)` and partials
/// `(dft*fp - ft*dfp)*powm1(pow2(fp))`, not the product rule of
/// `ft * powm1(fp)`, which rounds differently.
pub(crate) fn eval_gradr_factor_ad(model: &StarModel, k: usize) -> StarAdOrder1 {
    let base_gradr_fac = model.aux.mixing.gradr_factor[k];
    if model.controls.rotation_flag
        && model.controls.mix_wind.mlt_use_rotation_correction
    {
        let fp = crate::hydro::rotation::wrap_fp_rot_00(model, k);
        let ft = crate::hydro::rotation::wrap_ft_rot_00(model, k);
        (ft / fp) * base_gradr_fac
    } else {
        StarAdOrder1::constant(base_gradr_fac)
    }
}

/// Evaluates MLT/TDC/semiconvective/thermohaline quantities at a single face `k`
/// (`do1_mlt_2` in `star/private/turb_info.f90:70-334` and `do1_mlt_eval` /
/// `Get_results` in `star/private/turb_support.f90:111-510`).
///
/// Returns `Ok(make_gradr_sticky_in_solver_iters)`.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `k >= nz`, `gradr_factor` is
/// non-finite, or `set_mlt` / `set_tdc` / `set_semiconvection` /
/// `set_thermohaline` fails.
pub(crate) fn do1_mlt_2(
    model: &mut StarModel,
    k: usize,
    mixing_length_alpha_in: Option<f64>,
    gradl_composition_term_in: Option<f64>,
) -> Result<bool, StarError> {
    let nz = model.nz;
    if k >= nz {
        return Err(StarError::MicrophysicsError(format!(
            "bad k for do1_mlt_2: k={k}, nz={nz}"
        )));
    }
    if model.aux.mixing.mlt_mixing_type.len() != nz {
        model.aux.mixing.resize(nz);
    }

    let mixing_length_alpha =
        mixing_length_alpha_in.unwrap_or(model.controls.mixing_length_alpha);
    let gradl_composition_term = if let Some(b_in) = gradl_composition_term_in {
        b_in
    } else if model.controls.use_ledoux_criterion {
        model.aux.mixing.gradl_composition_term[k]
    } else {
        0.0
    };

    let (alfa, beta_w) = model.get_face_weights(k);

    // Match `wrap_d_00` and `wrap_T_00` (`auto_diff_support.f90:257-276`),
    // reading `model.rho[k]` and `model.t[k]` directly (reproduces upstream
    // `#169 / #277` during `predictive_mix` trial MLT calls).
    let rho_00 =
        StarAdOrder1::from_dlnd_dlnt_00(model.rho[k], model.rho[k], 0.0);
    let t_00 = StarAdOrder1::from_dlnd_dlnt_00(model.t[k], 0.0, model.t[k]);
    // `get_Peos_face` (`star/private/star_utils.f90:3846-3856`) from
    // `wrap_Peos_00`/`wrap_Peos_m1` (`auto_diff_support.f90:550-570`).
    let p_00 = crate::hydro::momentum::wrap_peos_00(model, k);

    let (rho_f, t_f, p_f) = if k == 0 {
        (rho_00, t_00, p_00)
    } else {
        let km1 = k - 1;
        let rho_m1 = StarAdOrder1::from_dlnd_dlnt_m1(
            model.rho[km1],
            model.rho[km1],
            0.0,
        );
        let t_m1 =
            StarAdOrder1::from_dlnd_dlnt_m1(model.t[km1], 0.0, model.t[km1]);
        let p_m1 = crate::hydro::momentum::wrap_peos_m1(model, k);
        (
            rho_00 * alfa + rho_m1 * beta_w,
            t_00 * alfa + t_m1 * beta_w,
            p_00 * alfa + p_m1 * beta_w,
        )
    };
    // `get_Prad_face = crad*pow4(get_T_face(s,k))/3d0`
    // (`star/private/star_utils.f90:3838-3843`): the face radiation pressure
    // comes from the face temperature, not from the cell pressures.
    let prad_f = CRAD * t_f.pow4() / 3.0;

    let kap_f = model.interp_cell_ad_to_face(
        &model.opacity,
        &model.d_opacity_dlnd,
        &model.d_opacity_dlnt,
        k,
    );
    let grada_face_ad = model.interp_eos_ad_to_face(&model.grada, I_GRAD_AD, k);
    let cp_f = model.interp_eos_ad_to_face(&model.cp, I_CP, k);
    let chi_rho_f = model.interp_eos_ad_to_face(&model.chi_rho, I_CHI_RHO, k);
    let chi_t_f = model.interp_eos_ad_to_face(&model.chi_t, I_CHI_T, k);

    // `wrap_r_00` (`star/private/auto_diff_support.f90:922-929`).
    let r_k = if model.r[k] > 0.0 {
        let mut r_ad = StarAdOrder1::constant(model.r[k]);
        r_ad.d1[I_LNR_00] = model.r[k];
        r_ad
    } else {
        StarAdOrder1::variable(model.ln_r[k], I_LNR_00).exp()
    };
    let lum_k = StarAdOrder1::variable(model.lum[k], I_L_00);
    let cgrav_k = model.cgrav[k];
    let m_grav_k = model.m_grav[k];
    let gm_k = cgrav_k * m_grav_k;
    // Upstream `get_scale_height_face` (`star_utils.f90:4001`) and
    // `Get_results` (`turb_support.f90:261`) use spherical `G*m_grav/r^2`.
    let grav_f = gm_k / (r_k * r_k);
    let hp_std = p_f / (grav_f * rho_f);
    let scale_height_ad = if model.controls.mix_wind.alt_scale_height_flag {
        let hp_alt = (p_f / cgrav_k).sqrt() / rho_f;
        if !hp_std.val.is_finite() || hp_alt.val < hp_std.val {
            hp_alt
        } else {
            hp_std
        }
    } else {
        hp_std
    };

    let gradr_base = p_f * kap_f * lum_k
        / (4.0 * FOUR_PI * CLIGHT * m_grav_k * cgrav_k * prad_f);
    let gradr_factor = eval_gradr_factor_ad(model, k);
    // `is_bad_num(gradr_factor% val)` (`star/private/turb_info.f90:130-133`).
    if !gradr_factor.val.is_finite() {
        return Err(StarError::MicrophysicsError(format!(
            "non-finite gradr_factor at face {k}: {}",
            gradr_factor.val
        )));
    }
    // `gradr_ad = gradr_ad*gradr_factor`, a product of two
    // `auto_diff_real_star_order1` values (`star/private/turb_info.f90:134`).
    let gradr_ad = gradr_base * gradr_factor;

    let mw = &model.controls.mix_wind;

    // Early no-mixing gates (`star/private/turb_info.f90:138-223`).
    if k == 0 && mw.mlt_make_surface_no_mixing {
        set_no_mixing_face(
            model,
            k,
            grada_face_ad,
            gradr_ad,
            scale_height_ad,
            mixing_length_alpha,
            MixingType::NoMixing,
        );
        return Ok(false);
    }

    let crystal_pad = mw.min_dq * model.m[0] * 0.5;
    let phase_k = model.eos_res.get(k).map_or(0.0, |r| r[I_PHASE]);
    let m_cryst = model.aux.crystal_core_boundary_mass;
    let m_mix = model.aux.phase_sep_mixing_mass;
    // `turb_info.f90:143-159` tests the boundary masses without a sign gate;
    // the `-1` sentinels (`init.f90:770-771`) never satisfy either test.
    if (phase_k > 0.5 && model.mu[k] > 1.7)
        || m_cryst + crystal_pad > model.m[k]
    {
        set_no_mixing_face(
            model,
            k,
            grada_face_ad,
            gradr_ad,
            scale_height_ad,
            mixing_length_alpha,
            MixingType::Crystallized,
        );
        return Ok(false);
    }

    if model.m[k] <= m_mix {
        set_no_mixing_face(
            model,
            k,
            grada_face_ad,
            gradr_ad,
            scale_height_ad,
            mixing_length_alpha,
            MixingType::PhaseSeparationMixing,
        );
        return Ok(false);
    }

    let lnt_start_k = model
        .ln_t_start
        .get(k)
        .copied()
        .filter(|&v| v > 0.0)
        .unwrap_or(model.ln_t[k]);
    if lnt_start_k / LN10 > mw.max_logt_for_mlt {
        set_no_mixing_face(
            model,
            k,
            grada_face_ad,
            gradr_ad,
            scale_height_ad,
            mixing_length_alpha,
            MixingType::NoMixing,
        );
        return Ok(false);
    }

    if mw.no_mlt_below_shock && (model.controls.u_flag || model.controls.v_flag)
    {
        let vel = if model.controls.u_flag {
            &model.u
        } else {
            &model.v
        };
        if vel.len() == nz {
            for i in (0..k).rev() {
                let cs = model.csound[i];
                if vel[i + 1] >= cs && vel[i] < cs {
                    set_no_mixing_face(
                        model,
                        k,
                        grada_face_ad,
                        gradr_ad,
                        scale_height_ad,
                        mixing_length_alpha,
                        MixingType::NoMixing,
                    );
                    return Ok(false);
                }
            }
        }
    }

    let cs_start_k = model.aux.csound_start.get(k).copied().unwrap_or(0.0);
    if cs_start_k > 0.0 && (model.controls.u_flag || model.controls.v_flag) {
        let vel = if model.controls.u_flag {
            &model.u_start
        } else {
            &model.v_start
        };
        if vel.len() == nz {
            let mut no_mix = vel[k] / 1.0e5 > mw.max_v_for_convection
                || model.q[k] > mw.max_q_for_convection_with_hydro_on
                || vel[k].abs() >= cs_start_k * mw.max_v_div_cs_for_convection;
            if !no_mix && model.controls.u_flag {
                let abs_du_div_cs = if k == 0 {
                    1.0e99
                } else if k + 1 < nz {
                    (vel[k] - vel[k + 1]).abs().max((vel[k] - vel[k - 1]).abs())
                        / cs_start_k
                } else {
                    0.0
                };
                if abs_du_div_cs > mw.max_abs_du_div_cs_for_convection {
                    no_mix = true;
                }
            }
            if no_mix {
                set_no_mixing_face(
                    model,
                    k,
                    grada_face_ad,
                    gradr_ad,
                    scale_height_ad,
                    mixing_length_alpha,
                    MixingType::NoMixing,
                );
                return Ok(false);
            }
        }
    }

    let mut make_gradr_sticky = mw.make_gradr_sticky_in_solver_iters;
    if !make_gradr_sticky
        && mw.min_logt_for_make_gradr_sticky_in_solver_iters < 1.0e20
    {
        let max_lnt_start = if model.ln_t_start.len() == nz {
            model
                .ln_t_start
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
        } else {
            model.ln_t.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        };
        make_gradr_sticky = max_lnt_start / LN10
            >= mw.min_logt_for_make_gradr_sticky_in_solver_iters;
    }
    // `star/private/turb_info.f90:220`: no solver-iteration test here.
    if make_gradr_sticky
        && model
            .aux
            .fixed_gradr_sticky
            .get(k)
            .copied()
            .unwrap_or(false)
    {
        set_no_mixing_face(
            model,
            k,
            grada_face_ad,
            gradr_ad,
            scale_height_ad,
            mixing_length_alpha,
            MixingType::NoMixing,
        );
        return Ok(make_gradr_sticky);
    }

    let tap_on = crate::io::replay_tap::active(model);

    // `Get_results` (`star/private/turb_support.f90:198-510`) reads
    // `s% MLT_option`, which `steps_before_use_TDC` switches at the start of
    // each step (`crate::hydro::tdc_hydro::set_mlt_option_for_new_step`).
    let mlt_opt = model.controls.mlt_option;

    // `if (k <= 0 .or. s%dt <= 0d0) using_TDC = .false.` with 1-based `k`
    // (`star/private/turb_support.f90:232`): every face, the surface face
    // included, may use TDC.
    let using_tdc = mlt_opt == MltOption::Tdc
        && model.aux.have_mlt_vc
        && model.dt > 0.0
        && !(model.mstar_dot.abs() > 1.0e-99 && k < model.aux.k_const_mass);

    let ptot_f = p_f;
    // `Pr = crad*pow4(T)/3d0` (`star/private/turb_support.f90:253`).
    let pr_f = CRAD * t_f.pow4() / 3.0;
    let pg_f = ptot_f - pr_f;
    let beta_ad = pg_f / ptot_f;
    let lambda_f = scale_height_ad * mixing_length_alpha;
    let gradl_f = if model.controls.use_ledoux_criterion {
        grada_face_ad + gradl_composition_term
    } else {
        grada_face_ad
    };

    // `if (k > 0)` with upstream's 1-based `k` (`star/private/
    // turb_support.f90:271-279`): the surface face (`k = 0` here) is capped
    // like every other face; only the pre-MS `get_gradT` call (upstream
    // `k = 0`) is not, and it does not pass through this routine. No sign
    // gate and no clamp; `csound_face(k)` is `star/private/micro.f90:94-100`.
    let max_conv_vel =
        if model.q[k] <= model.controls.output.max_conv_vel_div_csound_maxq {
            model.face_value_alfa_beta(&model.csound, k)
                * model.controls.max_conv_vel_div_csound
        } else {
            1.0e99
        };

    // `starspot_tweak_gradr` before `Get_results`
    // (`star/private/turb_support.f90:183-187`,
    // `star/private/starspots.f90:41-66`): `Get_results` sees the spotted
    // `gradr`, while `store_results` keeps `gradr_in` in `s% gradr`
    // (`star/private/turb_info.f90:277-278`).
    let gradr_spot = if model.controls.do_starspots {
        starspot_tweak_gradr(model, ptot_f, gradr_ad)
    } else {
        gradr_ad
    };

    let mut mix_type = MixingType::NoMixing;
    let mut grad_t_f = gradr_spot;
    let mut y_face_f = grad_t_f - gradl_f;
    let mut conv_vel_f = StarAdOrder1::ZERO;
    let mut d_f = StarAdOrder1::ZERO;
    let mut gamma_f = StarAdOrder1::ZERO;
    model.aux.mixing.superad_reduction_factor[k] = 1.0;

    let bad_params = beta_ad.val < 1.0e-10
        || mixing_length_alpha <= 0.0
        || kap_f.val < 1.0e-10
        || p_f.val < 1.0e-20
        || t_f.val < 1.0e-10
        || rho_f.val < 1.0e-20
        || m_grav_k < 1.0e-10
        || r_k.val < 1.0e-10
        || cgrav_k < 1.0e-10;

    if !bad_params {
        if using_tdc {
            // `Eq_div_w = compute_tdc_Eq_div_w_face(s, k, ierr)` when
            // `(v_flag .or. u_flag) .and. using_TDC .and. TDC_alpha_M > 0`
            // (`star/private/turb_support.f90:236-243`); the call also
            // stores `Eq_ad(k)` and `Eq(k)` (`tdc_hydro.f90:352-353`).
            let eq_div_w = if (model.controls.v_flag || model.controls.u_flag)
                && model.controls.tdc_alpha_m > 0.0
            {
                let (eq_face, eq_out) =
                    crate::hydro::tdc_hydro::compute_tdc_eq_div_w_face(model, k);
                store_tdc_eq(model, k, eq_out);
                eq_face
            } else {
                StarAdOrder1::ZERO
            };
            // `conv_vel_start = mlt_vc_old(k)` when `okay_to_set_mlt_vc`,
            // else `mlt_vc(k)` (`star/private/turb_support.f90:314-318`).
            // A missing or short array has no upstream value.
            let (vc_src, vc_name) = if model.aux.okay_to_set_mlt_vc {
                (&model.aux.mlt_vc_old, "mlt_vc_old")
            } else {
                (&model.mlt_vc, "mlt_vc")
            };
            let vc_old = *vc_src.get(k).ok_or_else(|| {
                StarError::MicrophysicsError(format!(
                    "TDC conv_vel_start needs {vc_name}({k}) \
                     (`star/private/turb_support.f90:314-318`), but it has \
                     {} entries for nz = {nz}",
                    vc_src.len()
                ))
            })?;
            let (dv_f, e_f) = face_dv_and_energy(model, k, alfa, beta_w, rho_f);
            // Scale for the TDC luminosity equation
            // (`star/private/turb_support.f90:319-325`): `L` when
            // `s% solver_iter == 0`, otherwise `L_start`.
            let l_ref = if model.aux.solver_iter == 0 {
                &model.lum
            } else if model.lum_start.len() == nz {
                &model.lum_start
            } else {
                return Err(StarError::MicrophysicsError(String::from(
                    "TDC scale needs L_start inside the solver \
                     (`star/private/turb_support.f90:324`), but it is unset",
                )));
            };
            let l_max = l_ref.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let scale = l_ref[k].abs().max(1.0e-3 * l_max);
            let tdc_params = TdcParams {
                conv_vel_start: vc_old,
                mixing_length_alpha,
                tdc_alpha_d: model.controls.tdc_alpha_d,
                tdc_alpha_r: model.controls.tdc_alpha_r,
                tdc_alpha_pt: model.controls.tdc_alpha_pt,
                tdc_alpha_c: model.controls.tdc_alpha_c,
                tdc_alpha_s: model.controls.tdc_alpha_s,
                dt: model.dt,
                cgrav: cgrav_k,
                m: m_grav_k,
                scale,
                max_conv_vel,
                include_mlt_corr_to_tdc: model.controls.include_mlt_corr_to_tdc,
                use_tdc_enthalpy_flux_limiter: model
                    .controls
                    .rsp2
                    .use_tdc_enthalpy_flux_limiter,
            };
            let mut tdc_in = TdcInputs {
                chi_t: chi_t_f,
                chi_rho: chi_rho_f,
                gradr: gradr_spot,
                r: r_k,
                p: ptot_f,
                t: t_f,
                rho: rho_f,
                dv: dv_f,
                cp: cp_f,
                opacity: kap_f,
                scale_height: scale_height_ad,
                gradl: gradl_f,
                grada: grada_face_ad,
                eq_div_w,
                grav: grav_f,
                energy: e_f,
            };
            let tdc_full = set_tdc(&tdc_params, &tdc_in).map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "TDC evaluation failed at face {k} (`star/private/turb_support.f90:337-340`): {e}"
                ))
            })?;
            if tap_on {
                crate::io::replay_tap::tdc(
                    model,
                    k,
                    1,
                    &tdc_params,
                    &tdc_in,
                    &tdc_full,
                );
            }
            let tdc_out = tdc_full.output;
            // Upstream `set_TDC` (`turb/public/turb.f90:114-130`) keeps `Gamma`
            // local and does not modify `Get_results`'s `Gamma = 0`
            // (`star/private/turb_support.f90:288,328-334`).
            mix_type = tdc_out.mixing_type;
            grad_t_f = tdc_out.grad_t;
            y_face_f = tdc_out.y_face;
            conv_vel_f = tdc_out.conv_vel;
            d_f = tdc_out.d;

            if model.controls.mix_wind.use_superad_reduction {
                let (gamma_factor, gradr_scaled) = eval_superad_reduction(
                    &model.controls.mix_wind,
                    t_f,
                    p_f,
                    beta_ad,
                    grad_t_f,
                    gradr_spot,
                    gradl_f,
                );
                model.aux.mixing.superad_reduction_factor[k] = gamma_factor.val;
                if gamma_factor.val > 1.0 {
                    tdc_in.gradr = gradr_scaled;
                    let tdc_full2 =
                        set_tdc(&tdc_params, &tdc_in).map_err(|e| {
                            StarError::MicrophysicsError(format!(
                                "TDC superad_reduction failed at face {k}: {e}"
                            ))
                        })?;
                    if tap_on {
                        crate::io::replay_tap::tdc(
                            model,
                            k,
                            2,
                            &tdc_params,
                            &tdc_in,
                            &tdc_full2,
                        );
                    }
                    let tdc_out2 = tdc_full2.output;
                    mix_type = tdc_out2.mixing_type;
                    grad_t_f = tdc_out2.grad_t;
                    y_face_f = tdc_out2.y_face;
                    conv_vel_f = tdc_out2.conv_vel;
                    d_f = tdc_out2.d;
                }
            }
        } else if gradr_spot.val > gradl_f.val {
            let mlt_params = MltParams {
                option: mlt_opt,
                mixing_length_alpha,
                henyey_nu: model.controls.henyey_mlt_nu_param,
                henyey_y: model.controls.henyey_mlt_y_param,
                max_conv_vel,
            };
            let mut mlt_in = MltInputs {
                chi_t: chi_t_f,
                chi_rho: chi_rho_f,
                cp: cp_f,
                grav: grav_f,
                lambda: lambda_f,
                rho: rho_f,
                p: ptot_f,
                t: t_f,
                opacity: kap_f,
                gradr: gradr_spot,
                grada: grada_face_ad,
                gradl: gradl_f,
            };
            let out = set_mlt(&mlt_params, &mlt_in).map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "set_mlt failed at face {k}: {e}"
                ))
            })?;
            if tap_on {
                crate::io::replay_tap::mlt(model, k, 3, &mlt_params, &mlt_in, &out);
            }
            mix_type = out.mixing_type;
            grad_t_f = out.grad_t;
            y_face_f = out.y_face;
            conv_vel_f = out.conv_vel;
            d_f = out.d;
            gamma_f = out.gamma;

            if model.controls.mix_wind.use_superad_reduction {
                let (gamma_factor, gradr_scaled) = eval_superad_reduction(
                    &model.controls.mix_wind,
                    t_f,
                    p_f,
                    beta_ad,
                    grad_t_f,
                    gradr_spot,
                    gradl_f,
                );
                model.aux.mixing.superad_reduction_factor[k] = gamma_factor.val;
                if gamma_factor.val > 1.0 {
                    mlt_in.gradr = gradr_scaled;
                    let out2 = set_mlt(&mlt_params, &mlt_in).map_err(|e| {
                        StarError::MicrophysicsError(format!(
                            "set_mlt superad_reduction failed at face {k}: {e}"
                        ))
                    })?;
                    if tap_on {
                        crate::io::replay_tap::mlt(
                            model,
                            k,
                            4,
                            &mlt_params,
                            &mlt_in,
                            &out2,
                        );
                    }
                    mix_type = out2.mixing_type;
                    grad_t_f = out2.grad_t;
                    y_face_f = out2.y_face;
                    conv_vel_f = out2.conv_vel;
                    d_f = out2.d;
                    gamma_f = out2.gamma;
                }
            }
        }

        // Semiconvection and thermohaline (`turb_support.f90:398-419`).
        // Upstream invokes both unconditionally within the `no_mixing` branch
        // so that `D` (`intent(out)` in `set_thermohaline` and
        // `calc_semiconvection`) is always updated before the
        // `remove_small_D_limit` check at `turb_support.f90:422-430`.
        if mix_type == MixingType::NoMixing {
            if gradl_composition_term < 0.0 {
                let iso_cid = model
                    .aux
                    .mixing
                    .dominant_iso_for_thermohaline
                    .get(k)
                    .copied()
                    .unwrap_or(0);
                let th_option = model.controls.thermohaline_option;
                let xh1 = thermohaline_xh1(model, k, th_option)?;
                let th_params = ThermohalineParams {
                    option: th_option,
                    gradl_composition_term,
                    xh1,
                    thermohaline_coeff: model.controls.thermohaline_coeff,
                    species: driving_species_for_cid(iso_cid),
                };
                let th_in = ThermohalineInputs {
                    lambda: lambda_f,
                    grada: grada_face_ad,
                    gradr: gradr_spot,
                    t: t_f,
                    opacity: kap_f,
                    rho: rho_f,
                    cp: cp_f,
                };
                let th_out =
                    set_thermohaline(&th_params, &th_in).map_err(|e| {
                        StarError::MicrophysicsError(format!(
                            "thermohaline mixing failed at face {k} (`star/private/turb_support.f90:404-407`): {e}"
                        ))
                    })?;
                grad_t_f = th_out.grad_t;
                y_face_f = th_out.y_face;
                conv_vel_f = th_out.conv_vel;
                d_f = th_out.d;
                mix_type = th_out.mixing_type;
            } else if gradr_spot.val > grada_face_ad.val {
                let sc_params = SemiconvectionParams {
                    option: model.controls.semiconvection_option,
                    alpha_semiconvection: model.controls.alpha_semiconvection,
                    cgrav: cgrav_k,
                    gradl_composition_term,
                    m: m_grav_k,
                };
                let sc_in = SemiconvectionInputs {
                    l: lum_k,
                    lambda: lambda_f,
                    t: t_f,
                    p: ptot_f,
                    pr: pr_f,
                    beta: beta_ad,
                    opacity: kap_f,
                    rho: rho_f,
                    cp: cp_f,
                    gradr: gradr_spot,
                    grada: grada_face_ad,
                    gradl: gradl_f,
                };
                let sc_out =
                    set_semiconvection(&sc_params, &sc_in).map_err(|e| {
                        StarError::MicrophysicsError(format!(
                            "semiconvection failed at face {k} (`star/private/turb_support.f90:414-417`): {e}"
                        ))
                    })?;
                // `calc_semiconvection` assigns `intent(out) :: D` before
                // `if (D%val <= 0) return` (`turb/private/semiconvection.f90:79-81`).
                d_f = sc_out.d;
                if sc_out.mixing_type != MixingType::NoMixing {
                    grad_t_f = sc_out.grad_t;
                    y_face_f = sc_out.y_face;
                    conv_vel_f = sc_out.conv_vel;
                    mix_type = sc_out.mixing_type;
                }
            }
        }

        // `remove_small_D_limit` (`star/private/turb_support.f90:422-430`).
        if d_f.val < model.controls.mix_wind.remove_small_d_limit
            || !d_f.val.is_finite()
        {
            mix_type = MixingType::NoMixing;
            grad_t_f = gradr_spot;
            y_face_f = grad_t_f - gradl_f;
            conv_vel_f = StarAdOrder1::ZERO;
            d_f = StarAdOrder1::ZERO;
            gamma_f = StarAdOrder1::ZERO;
        }

        // Forced non-turbulent boundary cells (`turb_support.f90:434-443`).
        let n_in = model
            .controls
            .mix_wind
            .tdc_num_innermost_cells_forced_nonturbulent;
        let n_out = model
            .controls
            .mix_wind
            .tdc_num_outermost_cells_forced_nonturbulent;
        if (n_in > 0 && k + n_in >= nz) || (k + 1 < n_out) {
            mix_type = MixingType::NoMixing;
            grad_t_f = gradr_spot;
            y_face_f = grad_t_f - gradl_f;
            conv_vel_f = StarAdOrder1::ZERO;
            d_f = StarAdOrder1::ZERO;
            gamma_f = StarAdOrder1::ZERO;
        }
    }

    if tap_on {
        tap_get_results(
            model,
            k,
            (alfa, beta_w),
            mlt_opt,
            &TapFace {
                r: r_k,
                l: lum_k,
                t: t_f,
                p: p_f,
                opacity: kap_f,
                rho: rho_f,
                chi_rho: chi_rho_f,
                chi_t: chi_t_f,
                cp: cp_f,
                gradr: gradr_spot,
                grada: grada_face_ad,
                scale_height: scale_height_ad,
            },
            (
                cgrav_k,
                m_grav_k,
                gradl_composition_term,
                mixing_length_alpha,
            ),
            &spyres_turb::TurbOutput {
                gamma: gamma_f,
                grad_t: grad_t_f,
                y_face: y_face_f,
                conv_vel: conv_vel_f,
                d: d_f,
                mixing_type: mix_type,
            },
        );
    }

    // `store_results` (`star/private/turb_info.f90:252-289`).
    model.aux.mixing.mlt_mixing_type[k] = mix_type;
    model.aux.mixing.grada_face_ad[k] = grada_face_ad;
    model.aux.mixing.grada_face[k] = grada_face_ad.val;
    model.gradt_ad[k] = grad_t_f;
    model.gradt[k] = grad_t_f.val;
    model.aux.mixing.mlt_gradt[k] = model.gradt[k];
    model.aux.mixing.y_face[k] = y_face_f.val;
    model.mlt_vc_ad[k] = conv_vel_f;
    if model.aux.okay_to_set_mlt_vc {
        model.mlt_vc[k] = conv_vel_f.val;
    }
    model.mlt_d_ad[k] = d_f;
    model.mlt_d[k] = d_f.val;
    let area_rho = FOUR_PI * spyres_math::pow2(model.r[k]) * rho_f.val;
    let cdc_val = model.mlt_d[k] * spyres_math::pow2(area_rho);
    // `star/private/turb_info.f90:272`: `pow2(pi4*pow2(s% r(k))*rho_face_ad)`.
    let area_rho_ad = FOUR_PI * r_k.pow2() * rho_f;
    model.mlt_cdc[k] = cdc_val;
    model.mlt_cdc_ad[k] = d_f * area_rho_ad.pow2();
    model.mlt_gamma[k] = gamma_f.val;
    model.gradr_ad[k] = gradr_ad;
    model.gradr[k] = gradr_ad.val;
    model.gradl_ad[k] = grada_face_ad + gradl_composition_term;
    model.gradl[k] = model.gradl_ad[k].val;
    model.scale_height_ad[k] = scale_height_ad;
    model.scale_height[k] = scale_height_ad.val;
    model.aux.mixing.mlt_mixing_length[k] = lambda_f.val;

    // `adjust_gradT_fraction` + `adjust_gradT_excess` (`turb_info.f90:237-248,337-386`).
    let mlt_gf = model.controls.mix_wind.mlt_gradt_fraction;
    let f_blend = if (0.0..=1.0).contains(&mlt_gf) {
        mlt_gf
    } else {
        model.aux.mixing.adjust_mlt_gradt_fraction[k]
    };
    crate::mix::mix_info::adjust_gradt_fraction(model, k, f_blend);

    if model.aux.mixing.mlt_mixing_type[k] == MixingType::NoMixing
        || model.gradr[k].abs() < 1.0e-20
    {
        model.aux.mixing.l_conv[k] = 0.0;
    } else {
        model.aux.mixing.l_conv[k] =
            model.lum[k] * (1.0 - model.gradt[k] / model.gradr[k]);
    }

    Ok(make_gradr_sticky)
}

/// Stores `s% Eq_ad(k) = Eq_face*w_00` and `s% Eq(k)`, the output side
/// effect of `compute_tdc_Eq_div_w_face` (`star/private/tdc_hydro.f90:352-353`).
fn store_tdc_eq(model: &mut StarModel, k: usize, eq_out: StarAdOrder1) {
    let nz = model.nz;
    if model.aux.eq_ad.len() != nz {
        model.aux.eq_ad.resize(nz, StarAdOrder1::ZERO);
    }
    model.aux.rsp.resize(nz);
    model.aux.eq_ad[k] = eq_out;
    model.aux.rsp.eq_rsp[k] = eq_out.val;
}

/// `XH1` for `set_thermohaline` at face `k` (0-based): the `h1` mass
/// fraction `XH1 = s% xa(s% net_iso(ih1),k)`
/// (`star/private/turb_support.f90:174`), not `X`, the summed hydrogen
/// isotopes (#556).
///
/// Upstream reads `xa(0,k)`, outside the array, when the network has no
/// `h1` (#557). Only the `Traxler_Garaud_Stellmach_11` and
/// `Brown_Garaud_Stellmach_13` options read `XH1`
/// (`turb/private/thermohaline.f90:69`); for them that path is an explicit
/// error (DECISIONS #43). `Kippenhahn` does not read it, and gets `NaN`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the network has no `h1` and
/// `option` reads `XH1`.
pub(crate) fn thermohaline_xh1(
    model: &StarModel,
    k: usize,
    option: ThermohalineOption,
) -> Result<f64, StarError> {
    let h1 = spyres_chem::NuclideCatalog::builtin_ref()
        .get_by_name("h1")
        .and_then(|e| model.net_iso.get(e.chem_id).copied().flatten());
    match (h1, option) {
        (Some(j), _) => Ok(model.xa[k * model.species + j]),
        (None, ThermohalineOption::Kippenhahn) => Ok(f64::NAN),
        (None, _) => Err(StarError::InvalidInput(String::from(
            "thermohaline XH1: the network has no h1, where upstream reads \
             xa(0,k) outside the array (star/private/turb_support.f90:174; \
             #557, DECISIONS #43)",
        ))),
    }
}

/// `dV` and `energy` at face `k` as `do1_mlt_eval` forms them
/// (`star/private/turb_support.f90:166-170`).
fn face_dv_and_energy(
    model: &StarModel,
    k: usize,
    alfa: f64,
    beta_w: f64,
    rho_f: StarAdOrder1,
) -> (StarAdOrder1, StarAdOrder1) {
    let e_00 = wrap_e_cell(model, k);
    let e_f = if k == 0 {
        e_00
    } else {
        e_00 * alfa + wrap_e_cell(model, k - 1).shift_m1() * beta_w
    };
    // `dV = 1d0/rho - 1d0/rho_start` with `rho_start = get_rho_start_face`
    // (`star/private/turb_support.f90:166-168`, `star_utils.f90:3811-3822`):
    // `wrap_d_00_start`/`wrap_d_m1_start` carry `rho_start` with the
    // partial `d/dlnd = rho_start` (`auto_diff_support.f90:288-306`).
    let rho_start_00 = spyres_math::exp(model.lnd_start[k]);
    let mut d_00_start = StarAdOrder1::ZERO;
    d_00_start.val = rho_start_00;
    d_00_start.d1[I_LND_00] = rho_start_00;
    let rho_start_f = if k == 0 {
        d_00_start
    } else {
        let rho_start_m1 = spyres_math::exp(model.lnd_start[k - 1]);
        let mut d_m1_start = StarAdOrder1::ZERO;
        d_m1_start.val = rho_start_m1;
        d_m1_start.d1[I_LND_M1] = rho_start_m1;
        d_00_start * alfa + d_m1_start * beta_w
    };
    let dv_f = (StarAdOrder1::constant(1.0) / rho_f)
        - (StarAdOrder1::constant(1.0) / rho_start_f);
    (dv_f, e_f)
}

/// Face values `do1_mlt_2` passes to `Get_results`, for the replay tap.
struct TapFace {
    r: StarAdOrder1,
    l: StarAdOrder1,
    t: StarAdOrder1,
    p: StarAdOrder1,
    opacity: StarAdOrder1,
    rho: StarAdOrder1,
    chi_rho: StarAdOrder1,
    chi_t: StarAdOrder1,
    cp: StarAdOrder1,
    gradr: StarAdOrder1,
    grada: StarAdOrder1,
    scale_height: StarAdOrder1,
}

/// Writes the `GETR` record of face `k` (`#552`). Reads only; `dV` and
/// `energy` are formed by [`face_dv_and_energy`], as for `set_tdc`, when the
/// start-of-step density is available and written as not available
/// otherwise. `scalars` is `(cgrav, m, gradL_composition_term,
/// mixing_length_alpha)`.
fn tap_get_results(
    model: &StarModel,
    k: usize,
    (alfa, beta_w): (f64, f64),
    mlt_option: MltOption,
    f: &TapFace,
    scalars: (f64, f64, f64, f64),
    out: &spyres_turb::TurbOutput<StarAdOrder1>,
) {
    let (dv, energy) = if model.lnd_start.len() == model.nz {
        let (dv, e) = face_dv_and_energy(model, k, alfa, beta_w, f.rho);
        (Some(dv), Some(e))
    } else {
        (None, None)
    };
    let (cgrav, m, gradl_composition_term, mixing_length_alpha) = scalars;
    let args = crate::io::replay_tap::GetResultsArgs {
        mlt_option,
        r: &f.r,
        l: &f.l,
        t: &f.t,
        p: &f.p,
        opacity: &f.opacity,
        rho: &f.rho,
        dv,
        chi_rho: &f.chi_rho,
        chi_t: &f.chi_t,
        cp: &f.cp,
        gradr: &f.gradr,
        grada: &f.grada,
        scale_height: &f.scale_height,
        iso: model
            .aux
            .mixing
            .dominant_iso_for_thermohaline
            .get(k)
            .copied()
            .unwrap_or(0),
        // `XH1` as `do1_mlt_2` passes it to `set_thermohaline`: the `h1`
        // mass fraction (#556). The tap only reads, so when the network
        // has no `h1` (the engine's explicit error, #557) it records `NaN`
        // and leaves that error to the engine path.
        xh1: thermohaline_xh1(model, k, model.controls.thermohaline_option)
            .unwrap_or(f64::NAN),
        cgrav,
        m,
        gradl_composition_term,
        mixing_length_alpha,
        alpha_semiconvection: model.controls.alpha_semiconvection,
        thermohaline_coeff: model.controls.thermohaline_coeff,
        energy,
        out,
    };
    crate::io::replay_tap::get_results(model, k, &args);
}

fn set_no_mixing_face(
    model: &mut StarModel,
    k: usize,
    grada_face_ad: StarAdOrder1,
    gradr_ad: StarAdOrder1,
    scale_height_ad: StarAdOrder1,
    mixing_length_alpha: f64,
    mix_type: MixingType,
) {
    model.aux.mixing.mlt_mixing_type[k] = mix_type;
    model.aux.mixing.grada_face_ad[k] = grada_face_ad;
    model.aux.mixing.grada_face[k] = grada_face_ad.val;
    model.gradt_ad[k] = gradr_ad;
    model.gradt[k] = gradr_ad.val;
    // Upstream `set_no_mixing` writes neither `s% mlt_gradT` nor
    // `s% gradT_sub_grada` (`star/private/turb_info.f90:291-332`).
    let y_face_ad = gradr_ad - grada_face_ad;
    model.aux.mixing.y_face[k] = y_face_ad.val;
    model.mlt_vc_ad[k] = StarAdOrder1::ZERO;
    if model.aux.okay_to_set_mlt_vc {
        model.mlt_vc[k] = 0.0;
    }
    model.mlt_d_ad[k] = StarAdOrder1::ZERO;
    model.mlt_d[k] = 0.0;
    model.mlt_cdc[k] = 0.0;
    model.mlt_cdc_ad[k] = StarAdOrder1::ZERO;
    model.mlt_gamma[k] = 0.0;
    model.gradr_ad[k] = gradr_ad;
    model.gradr[k] = gradr_ad.val;
    model.gradl_ad[k] = StarAdOrder1::ZERO;
    model.gradl[k] = 0.0;
    model.scale_height_ad[k] = scale_height_ad;
    model.scale_height[k] = scale_height_ad.val;
    model.aux.mixing.mlt_mixing_length[k] =
        (scale_height_ad * mixing_length_alpha).val;
    model.aux.mixing.l_conv[k] = 0.0;
    // Upstream `set_no_mixing` (`star/private/turb_info.f90:291-332`) never
    // writes `s% sig(k)`; `sig` is set only by `get_convection_sigmas`
    // (`star/private/mix_info.f90:1384-1558`), which gives 0 where `D_mix == 0`.
}

/// Evaluates implicit superadiabaticity reduction (`set_superad_reduction` in
/// `star/private/turb_support.f90:448-509`).
pub(crate) fn eval_superad_reduction(
    mw: &crate::controls::mix_wind::MixWindControls,
    t_f: StarAdOrder1,
    p_f: StarAdOrder1,
    beta_ad: StarAdOrder1,
    grad_t_f: StarAdOrder1,
    gradr_ad: StarAdOrder1,
    gradl_f: StarAdOrder1,
) -> (StarAdOrder1, StarAdOrder1) {
    let gamma_limit = mw.superad_reduction_gamma_limit;
    let scale_value1 = mw.superad_reduction_gamma_limit_scale;
    // Upstream `turb_support.f90:486` reads `superad_reduction_gamma_inv_scale`
    // into `scale_value2` but uses `scale_value1` in the `beta_inv` formula
    // (tracked under #169 / #267).
    let diff_grads_limit = mw.superad_reduction_diff_grads_limit;
    let reduction_limit = mw.superad_reduction_limit;

    let lrad_div_ledd = (4.0 * CRAD / 3.0) * t_f.pow4() / p_f * grad_t_f;
    let gamma_inv_threshold = (StarAdOrder1::constant(1.0) - beta_ad) * 4.0
        / (StarAdOrder1::constant(4.0) - beta_ad * 3.0);

    let mut gamma_factor = StarAdOrder1::constant(1.0);
    if grad_t_f.val > gradl_f.val
        && (lrad_div_ledd.val > gamma_limit
            || lrad_div_ledd.val > gamma_inv_threshold.val)
    {
        let alfa0 = (grad_t_f - gradl_f) / diff_grads_limit;
        let diff_grads_factor = if alfa0.val < 1.0 {
            let a3 = alfa0 * alfa0 * alfa0;
            (StarAdOrder1::constant(0.0) - a3)
                * (StarAdOrder1::constant(-10.0)
                    + alfa0 * (StarAdOrder1::constant(15.0) - alfa0 * 6.0))
        } else {
            StarAdOrder1::constant(1.0)
        };

        let mut gamma_term = StarAdOrder1::ZERO;
        if lrad_div_ledd.val > gamma_limit {
            let a = lrad_div_ledd / gamma_limit - 1.0;
            if a.val < 1.0 {
                gamma_term = gamma_term + (a * a * 0.5) * scale_value1;
            } else {
                gamma_term = gamma_term + (a - 0.5) * scale_value1;
            }
        }
        // Verbatim upstream `star/private/turb_support.f90:483-490`: uses
        // `scale_value1` (`superad_reduction_Gamma_limit_scale`) in the
        // `Gamma_inv_threshold` branch as well (tracked under #169 / #267).
        if lrad_div_ledd.val > gamma_inv_threshold.val {
            let a = lrad_div_ledd / gamma_inv_threshold - 1.0;
            if a.val < 1.0 {
                gamma_term = gamma_term + (a * a * 0.5) * scale_value1;
            } else {
                gamma_term = gamma_term + (a - 0.5) * scale_value1;
            }
        }
        if gamma_term.val > 0.0 {
            gamma_factor =
                gamma_term / beta_ad.sqrt() * diff_grads_factor + 1.0;
            if reduction_limit > 1.0 {
                let lambda_limit = 2.0 / (reduction_limit - 1.0);
                let exp_limit = ((gamma_factor - 1.0) * (-lambda_limit)).exp();
                gamma_factor =
                    ((StarAdOrder1::constant(1.0) / (exp_limit + 1.0)) - 0.5)
                        * (2.0 * (reduction_limit - 1.0))
                        + 1.0;
            }
        }
    }

    let gradr_scaled = if gamma_factor.val > 1.0 {
        let grad_scale = (gradr_ad - gradl_f) / (gamma_factor * gradr_ad)
            + gradl_f / gradr_ad;
        grad_scale * gradr_ad
    } else {
        gradr_ad
    };
    (gamma_factor, gradr_scaled)
}

/// `set_gradT_excess_alpha` (`star/private/turb_info.f90:411-519`), kept
/// under this path for existing callers.
pub use crate::mix::mix_info::set_gradt_excess_alpha;

/// Checks for geometrically thin convection zones where
/// $\Delta r_{\mathrm{cz}} < \alpha_{\mathrm{MLT}} \min(H_{P,\mathrm{top}}, H_{P,\mathrm{bot}})$
/// and re-evaluates MLT using $\alpha_{\mathrm{MLT}} = \Delta r_{\mathrm{cz}} / H_{P,k}$
/// (`check_for_redo_MLT` in `star/private/turb_info.f90:522-605`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `do1_mlt_2` fails on re-evaluation.
pub fn check_for_redo_mlt(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    if nz < 2 || !model.controls.redo_conv_for_dr_lt_mixing_length {
        return Ok(());
    }
    if model.aux.mixing.mlt_mixing_type.len() != nz {
        return Ok(());
    }
    let mut in_conv = model.aux.mixing.mlt_mixing_type[nz - 1]
        == MixingType::ConvectiveMixing;
    let mut k_bot = nz - 1;
    let mut bot_r = model.r[k_bot];
    let mut bot_hp = model.scale_height[k_bot];

    for k in (1..(nz - 1)).rev() {
        if in_conv {
            if model.aux.mixing.mlt_mixing_type[k]
                != MixingType::ConvectiveMixing
            {
                redo_convective_region(model, k, k_bot, bot_r, bot_hp)?;
                in_conv = false;
            }
        } else if model.aux.mixing.mlt_mixing_type[k]
            == MixingType::ConvectiveMixing
        {
            k_bot = k + 1;
            in_conv = true;
            bot_r = model.r[k_bot];
            bot_hp = model.scale_height[k_bot];
        }
    }
    if in_conv {
        redo_convective_region(model, 0, k_bot, bot_r, bot_hp)?;
    }
    Ok(())
}

fn redo_convective_region(
    model: &mut StarModel,
    k_top: usize,
    k_bot: usize,
    bot_r: f64,
    bot_hp: f64,
) -> Result<(), StarError> {
    let top_r = model.r[k_top];
    let top_hp = model.scale_height[k_top];
    let dr = top_r - bot_r;
    // `s% alpha_mlt(k)` is read as is (`star/private/turb_info.f90:578`).
    let alpha_k = model.aux.mixing.alpha_mlt[k_top];
    if dr < alpha_k * top_hp.min(bot_hp) {
        for kk in k_top..=k_bot {
            if dr < model.aux.mixing.mlt_mixing_length[kk] {
                let new_alpha = dr / model.scale_height[kk];
                let _ = do1_mlt_2(model, kk, Some(new_alpha), None)?;
            }
        }
    }
    Ok(())
}

/// `update_vars` irradiation block (`star/private/hydro_vars.f90:258-265`)
/// with `eval_irradiation_heat` (`star/private/star_utils.f90:1849-1866`):
/// heat in erg g$^{-1}$ s$^{-1}$ deposited in the outer column depth
/// `column_depth_for_irradiation` (g cm$^{-2}$).
pub(crate) fn set_irradiation_heat(model: &mut StarModel) {
    let nz = model.nz;
    if model.aux.irradiation_heat.len() != nz {
        model.aux.irradiation_heat.resize(nz, 0.0);
    }
    if model.controls.irradiation_flux == 0.0 {
        model.aux.irradiation_heat[..nz].fill(0.0);
        return;
    }
    for k in 0..nz {
        model.aux.irradiation_heat[k] = eval_irradiation_heat(model, k);
    }
}

/// `eval_irradiation_heat` (`star/private/star_utils.f90:1849-1866`).
fn eval_irradiation_heat(model: &StarModel, k: usize) -> f64 {
    let mut heat = 0.0;
    let flux = model.controls.irradiation_flux;
    let col = model.controls.column_depth_for_irradiation;
    if flux != 0.0 {
        let irradiation_dq =
            spyres_const::PI4 * model.r[0] * model.r[0] * col / model.xmstar;
        let xq = 1.0 - model.q[k];
        if irradiation_dq > xq {
            let eps = 0.25 * flux / col;
            if irradiation_dq < xq + model.dq[k] {
                heat = eps * (irradiation_dq - xq) / model.dq[k];
            } else {
                heat = eps;
            }
        }
    }
    heat
}

/// Evaluates all zone and face microphysics and hydrodynamic variables
/// (`set_hydro_vars` in `star/private/hydro_vars.f90:500-635`).
///
/// # Errors
/// Returns [`StarError`] if any microphysics, MLT, mixing, or boundary
/// evaluation fails.
pub fn set_hydro_vars(
    model: &mut StarModel,
    skip_net: bool,
    skip_net_jacobian: bool,
) -> Result<(), StarError> {
    // The Newton solver evaluates its variables through this function
    // (`eval_henyey_equations_into`) while `doing_struct_burn_mix`; that is
    // upstream's `set_vars_for_solver` skip set
    // (`star/private/solver_support.f90:825-837`).
    let solver = model.aux.doing_struct_burn_mix;
    set_hydro_vars_with_skips(
        model,
        skip_net,
        skip_net_jacobian,
        SetHydroVarsSkips {
            solver,
            ..SetHydroVarsSkips::default()
        },
    )
}

/// The `set_hydro_vars` skip flags that `set_final_vars` sets from
/// `.not. s% need_to_setvars` (`star/private/hydro_vars.f90:91-164`) and
/// `remesh_for_RSP2`'s `setvars` (`star/private/hydro_rsp2_support.f90:96-123`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SetHydroVarsSkips {
    /// `skip_basic_vars` and `skip_micro_vars` (with `skip_eos`, `skip_kap`,
    /// `skip_neu`, `skip_net`): keep the basic and microphysics variables of
    /// the last evaluation.
    pub(crate) micro: bool,
    /// `skip_neu`: skip `do_neu` even when `micro` runs (`hydro_vars.f90:520`).
    pub(crate) neu: bool,
    /// `skip_mlt`: keep the MLT/TDC results of the last evaluation, including
    /// `alpha_mlt`, `gradr_factor` and `mlt_vc`.
    pub(crate) mlt: bool,
    /// `set_vars` calls `reset_starting_vectors` before `set_hydro_vars`
    /// (`star/private/hydro_vars.f90:80`), so the start values are refilled
    /// from the current state (`hydro_vars.f90:719-741`).
    pub(crate) reset_starting_vectors: bool,
    /// The skip set of the solver's `set_vars_for_solver`
    /// (`star/private/solver_support.f90:825-837`): `skip_other_cgrav`,
    /// `skip_m_grav_and_grav`, `skip_grads`, `skip_rotation`, `skip_brunt`,
    /// `skip_mixing_info` and `skip_set_cz_bdy_mass`, and no irradiation
    /// update. `set_vars` and `set_final_vars` pass all of these as false
    /// (`star/private/hydro_vars.f90:62-85,91-164`), including the post-burn
    /// `set_vars` inside `do_struct_burn_mix` (`struct_burn_mix.f90:112`).
    pub(crate) solver: bool,
    /// Leave `i_rot`, `omega`, `fp_rot` and `ft_rot` as they stand instead of
    /// running `set_rotation_info(s, .true.)` (`star/private/hydro_vars.f90:539-543`):
    /// for a caller whose upstream counterpart refreshes them at another
    /// point, or has no counterpart at all (see
    /// [`set_hydro_vars_keep_rotation_info`]).
    pub(crate) keep_rotation_info: bool,
    /// `skip_other_cgrav`: skip `set_cgrav` (`hydro_vars.f90:525`).
    pub(crate) other_cgrav: bool,
    /// `skip_m_grav_and_grav`: skip `set_m_grav_and_grav` (`hydro_vars.f90:530`).
    pub(crate) m_grav_and_grav: bool,
    /// Skip `update_vars`'s `other_momentum` and `set_irradiation_heat`
    /// (`hydro_vars.f90:249-265`), which direct `set_hydro_vars` callers
    /// such as `remesh_for_RSP2` do not invoke.
    pub(crate) irradiation_heat: bool,
    /// `skip_grads`: skip `do_brunt_B` and `set_grads` (`hydro_vars.f90:545`).
    pub(crate) grads: bool,
    /// `skip_rotation`: skip `set_rotation_info` unless `w_div_wc_flag`
    /// (`hydro_vars.f90:539`).
    pub(crate) rotation: bool,
    /// `skip_brunt`: skip `do_brunt_N2` (`hydro_vars.f90:621`).
    pub(crate) brunt: bool,
    /// `skip_mixing_info`: skip `other_adjust_mlt_gradT_fraction`,
    /// `set_abs_du_div_cs`, `alpha_mlt`/`other_alpha_mlt`, `set_mixing_info`,
    /// and `RSP2` mixing/diffusivity fields (`hydro_vars.f90:555-580, 627`).
    pub(crate) mixing_info: bool,
    /// `skip_set_cz_bdy_mass`: skip `set_cz_bdy_mass` inside `set_mixing_info`
    /// (`hydro_vars.f90:629`).
    pub(crate) set_cz_bdy_mass: bool,
    /// Skip `update_vars`'s entry reset of `mixing_type` and
    /// `adjust_mlt_gradt_fraction` (`star/private/hydro_vars.f90:232-235`):
    /// upstream `set_final_vars` calls `set_hydro_vars` directly rather than
    /// `update_vars` (`star/private/hydro_vars.f90:91-164`).
    pub(crate) skip_update_vars_mixing_reset: bool,
}

impl SetHydroVarsSkips {
    /// Upstream `remesh_for_RSP2` `setvars` skip set
    /// (`star/private/hydro_rsp2_support.f90:99-121`): runs `set_basic_vars`,
    /// `eos`, `kap`, `get_tau`, `set_m_grav_and_grav`, and `set_RSP2_vars`,
    /// while skipping `neu`, `other_cgrav`, `irradiation_heat`, `grads`,
    /// `rotation` (unless `w_div_wc_flag`), `brunt`, `mixing_info`,
    /// `set_cz_bdy_mass`, and `mlt` (and calling `set_hydro_vars` directly,
    /// not `update_vars`).
    #[must_use]
    pub(crate) const fn remesh_for_rsp2() -> Self {
        Self {
            micro: false,
            neu: true,
            mlt: true,
            reset_starting_vectors: false,
            solver: false,
            keep_rotation_info: false,
            other_cgrav: true,
            m_grav_and_grav: false,
            irradiation_heat: true,
            grads: true,
            rotation: true,
            brunt: true,
            mixing_info: true,
            set_cz_bdy_mass: true,
            skip_update_vars_mixing_reset: true,
        }
    }
}

/// [`set_hydro_vars`] without its `set_rotation_info(s, .true.)`
/// (`star/private/hydro_vars.f90:539-543`), so that `i_rot`, `omega`,
/// `fp_rot` and `ft_rot` stay as they are. With a tidal deformation hook
/// every `set_rotation_info` moves `i_rot` and `omega`, because the blend
/// reads the current `omega` (`star/private/hydro_rotation.f90:317-336`),
/// so a refresh that upstream does not make changes the model. This is for
/// the variable refreshes that have no `set_rotation_info` in upstream at
/// that point: the binary set-up and the binary loop's post-remesh
/// `set_vars`, which `star_evolve_step_part1` repeats as the single upstream
/// `set_vars_if_needed` (`star/private/evolve.f90:1891`), and the relax
/// refresh between accepted steps (issue #761).
///
/// # Errors
/// Returns [`StarError`] if any microphysics, MLT, mixing, or boundary
/// evaluation fails.
pub fn set_hydro_vars_keep_rotation_info(
    model: &mut StarModel,
) -> Result<(), StarError> {
    set_hydro_vars_with_skips(
        model,
        false,
        false,
        SetHydroVarsSkips {
            keep_rotation_info: true,
            ..SetHydroVarsSkips::default()
        },
    )
}

/// Refills the start values that `set_basic_vars` sets after
/// `reset_starting_vectors` (`star/private/star_utils.f90:1563-1580`,
/// `star/private/hydro_vars.f90:719-741`): `lnd_start` (and so `rho_start`),
/// `lnT_start`, `r_start`, and `v_start`, `u_start`, `alpha_RTI_start` when
/// those variables are in use, plus resetting `csound_start = -1e99` to be
/// latched on the subsequent EOS evaluation (`star/private/micro.f90:84-88`).
fn fill_reset_starting_vectors(model: &mut StarModel) {
    // `s% dPdr_dRhodr_info(k) = -1d99` (`star/private/star_utils.f90:1578`).
    crate::hydro::rti::reset_dpdr_drhodr_info(model);
    model.lnd_start.clone_from(&model.lnd);
    // `s% rho_start(k) = s% rho(k)` with `lnd_start` and
    // `s% r_start(k) = s% r(k)` (`star/private/hydro_vars.f90:722, 744`).
    model.aux.rho_start.clone_from(&model.rho);
    model.ln_t_start.clone_from(&model.ln_t);
    model.ln_r_start.clone_from(&model.ln_r);
    model.aux.r_start.clone_from(&model.r);
    // `s% rmid_start(k) = -1d99` (`star/private/star_utils.f90:1570`).
    if model.aux.rmid_start.len() == model.nz {
        model.aux.rmid_start.fill(-1.0e99);
    } else {
        model.aux.rmid_start.resize(model.nz, -1.0e99);
    }
    if model.aux.csound_start.len() == model.nz {
        model.aux.csound_start.fill(-1.0e99);
    } else {
        model.aux.csound_start.resize(model.nz, -1.0e99);
    }
    if model.controls.v_flag {
        model.v_start.clone_from(&model.v);
    }
    if model.controls.u_flag {
        model.u_start.clone_from(&model.u);
    }
    if model.controls.rti_flag {
        model.aux.alpha_rti_start.clone_from(&model.aux.alpha_rti);
    }
}

/// Sets `model.scale_height[0..nz]` (`set_scale_height` in
/// `star/private/star_utils.f90:1716-1747`).
///
/// Upstream runs this unconditionally inside `set_hydro_vars`
/// (`star/private/hydro_vars.f90:537`), prior to `set_mlt_vars`. When
/// `skips.mlt` is `true` (such as `set_final_vars` when
/// `need_to_setvars == false`), `set_mlt_vars` does not overwrite
/// `scale_height`, so `set_mixing_info` subsequently updates `conv_vel` using
/// the `Hp = min(Peos_face/(rho_face*grav), sqrt(Peos_face/cgrav)/rho_face)`
/// values computed here. Resizing `model.scale_height` when shorter than `nz`
/// allocates the vector buffer (`StarModel` lazily grows some buffers whereas
/// upstream pre-allocates `nz`).
pub(crate) fn set_scale_height(model: &mut StarModel) {
    let nz = model.nz;
    if nz == 0 {
        return;
    }
    if model.scale_height.len() < nz {
        model.scale_height.resize(nz, 0.0);
    }
    for k in 0..nz {
        let cgrav_k = model.cgrav[k];
        if cgrav_k == 0.0 {
            model.scale_height[k] = 0.0;
            continue;
        }
        let alfa = if k == 0 {
            1.0
        } else {
            model.dq[k - 1] / (model.dq[k - 1] + model.dq[k])
        };
        let beta = 1.0 - alfa;
        let (rho_face, peos_face) = if alfa == 1.0 {
            (model.rho[k], model.peos[k])
        } else {
            (
                alfa * model.rho[k] + beta * model.rho[k - 1],
                alfa * model.peos[k] + beta * model.peos[k - 1],
            )
        };
        let hp = peos_face / (rho_face * model.grav[k]);
        let alt_hp = if cgrav_k <= 0.0 {
            model.r[k]
        } else {
            (peos_face / cgrav_k).sqrt() / rho_face
        };
        model.scale_height[k] = hp.min(alt_hp);
    }
}

/// `set_cgrav` (`star/private/hydro_vars.f90:763-776`): the `other_cgrav`
/// hook when `use_other_cgrav`, else `cgrav(1:nz) = standard_cgrav`. With no
/// hook installed the hook is upstream's default, `default_other_cgrav`
/// (`star/other/other_cgrav.f90:33-43`, installed at
/// `star/private/init.f90:615`), which sets `cgrav(:) = standard_cgrav`.
///
/// # Errors
/// Returns [`StarError`] if an installed `other_cgrav` hook is combined with
/// `rotation_flag` or `RSP_flag` (see [`check_other_cgrav_step_call_points`]),
/// or if the hook fails.
fn set_cgrav(model: &mut StarModel) -> Result<(), StarError> {
    if model.controls.use_other_cgrav {
        check_other_cgrav_step_call_points(model)?;
        if let Some(hook) = model.aux.other_cgrav.clone() {
            hook.apply(model)
        } else {
            default_other_cgrav(model);
            Ok(())
        }
    } else {
        let nz = model.nz;
        model.cgrav[..nz].fill(spyres_const::STANDARD_CGRAV);
        Ok(())
    }
}

/// `default_other_cgrav` (`star/other/other_cgrav.f90:33-43`), the
/// `other_cgrav` routine upstream installs before `extras_controls`
/// (`star/private/init.f90:615`) and so runs when `use_other_cgrav` is set
/// without a case hook: `s%cgrav(:) = standard_cgrav` (`:42`).
pub(crate) fn default_other_cgrav(model: &mut StarModel) {
    model.cgrav.fill(spyres_const::STANDARD_CGRAV);
}

/// `default_other_alpha_mlt` (`star/other/other_alpha_mlt.f90:30-39`), the
/// `other_alpha_mlt` routine upstream installs before `extras_controls`
/// (`star/private/init.f90:617`) and so runs when `use_other_alpha_mlt` is
/// set without a case hook: `s%alpha_mlt(:) = s%mixing_length_alpha`
/// (`:38`).
pub(crate) fn default_other_alpha_mlt(model: &mut StarModel) {
    model
        .aux
        .mixing
        .alpha_mlt
        .fill(model.controls.mixing_length_alpha);
}

/// Besides `set_hydro_vars`, upstream calls `set_cgrav` from the step driver
/// in two places: at the start of `do_step_part1` when `rotation_flag`
/// (`star/private/evolve.f90:339-341`, before `set_vars` runs for the step)
/// and once per `implicit_mdot_loop` pass when `RSP_flag`
/// (`star/private/evolve.f90:583-586`). With the default `set_cgrav` both
/// rewrite `standard_cgrav` and change nothing; with an `other_cgrav` hook
/// they set `cgrav` from the state at those points. Neither call point is
/// ported, so `use_other_cgrav` with an installed hook and either flag is an
/// explicit error. With no hook installed the hook is `default_other_cgrav`
/// (`star/other/other_cgrav.f90:33-43`), which also rewrites
/// `standard_cgrav`, so both call points change nothing and the check passes.
/// No upstream test-suite inlist combines them.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `use_other_cgrav` is set with an
/// installed hook and `rotation_flag` or `RSP_flag`.
pub(crate) fn check_other_cgrav_step_call_points(
    model: &StarModel,
) -> Result<(), StarError> {
    let c = &model.controls;
    if !c.use_other_cgrav || model.aux.other_cgrav.is_none() {
        return Ok(());
    }
    if c.rotation_flag {
        return Err(StarError::InvalidInput(String::from(
            "use_other_cgrav with rotation_flag: the set_cgrav call at the start of do_step_part1 (star/private/evolve.f90:339-341) is not ported",
        )));
    }
    if c.rsp_flag {
        return Err(StarError::InvalidInput(String::from(
            "use_other_cgrav with RSP_flag: the per-step set_cgrav call (star/private/evolve.f90:583-586) is not ported",
        )));
    }
    Ok(())
}

/// `set_vars` (`star/private/hydro_vars.f90:60-85`): resets the start values
/// to the current state and evaluates all variables.
///
/// # Errors
/// Returns the [`StarError`] of [`set_hydro_vars`].
pub(crate) fn set_vars(model: &mut StarModel) -> Result<(), StarError> {
    // `update_vars` -> `unpack_xh` (`star/private/hydro_vars.f90:225-226`).
    if model.nz > 0
        && (model.aux.doing_finish_load_model || !model.controls.rsp_flag)
    {
        model.try_unpack_xh()?;
    }
    set_hydro_vars_with_skips(
        model,
        false,
        false,
        SetHydroVarsSkips {
            reset_starting_vectors: true,
            ..SetHydroVarsSkips::default()
        },
    )
}

/// [`set_hydro_vars`] with upstream's `skip_micro_vars` and `skip_mlt`
/// (`star/private/hydro_vars.f90:509-603`).
///
/// # Errors
/// Returns [`StarError`] if any microphysics, MLT, mixing, or boundary
/// evaluation fails.
pub(crate) fn set_hydro_vars_with_skips(
    model: &mut StarModel,
    skip_net: bool,
    skip_net_jacobian: bool,
    skips: SetHydroVarsSkips,
) -> Result<(), StarError> {
    // Match `update_vars` -> `unpack_xh` -> `set_qs`
    // (`star/private/hydro_vars.f90:225-226, 359-366` and
    // `star/private/star_utils.f90:712-752`): rebuild `q` from `dq` via
    // `q[k] = q[k-1] - dq[k-1]` when `.not. RSP_flag` before
    // `eval_or_restore` invokes `set_m_and_dm` and `set_m_grav_and_grav`
    // (critical after `do_adjust_mass` sets `q = 1 - sumdq`).
    if model.nz > 0 && !model.controls.rsp_flag {
        model.set_qs();
    }
    if skips.reset_starting_vectors {
        fill_reset_starting_vectors(model);
    }
    let nz = model.nz;
    // Upstream `update_vars` resets `mixing_type` and
    // `adjust_mlt_gradT_fraction` before calling `set_hydro_vars` whenever
    // mixing info is enabled (`star/private/hydro_vars.f90:82,225-236`,
    // #971); direct `set_hydro_vars` callers such as `set_final_vars` set
    // `skip_update_vars_mixing_reset`.
    if nz > 0
        && (model.aux.doing_finish_load_model || !model.controls.rsp_flag)
        && !skips.solver
        && !skips.mixing_info
        && model.aux.mixing.okay_to_set_mixing_info
        && !skips.skip_update_vars_mixing_reset
    {
        if model.mixing_type.len() != nz {
            model.mixing_type.resize(nz, MixingType::NoMixing);
        }
        model.mixing_type[..nz].fill(MixingType::NoMixing);
        if model.aux.mixing.mlt_mixing_type.len() != nz
            || model.aux.mixing.adjust_mlt_gradt_fraction.len() != nz
        {
            model.aux.mixing.resize(nz);
        }
        model.aux.mixing.adjust_mlt_gradt_fraction[..nz].fill(-1.0);
    }
    if !skips.micro {
        MicrophysicsCache::eval_or_restore(
            model,
            skip_net,
            skip_net_jacobian,
            !skips.solver,
            skips.neu,
        )?;
        crate::micro::micro::latch_csound_start(model);
    }
    if nz == 0 {
        return Ok(());
    }
    // `if (.not. skip_other_cgrav) call set_cgrav(s, ierr)` after the micro
    // variables and before `set_m_grav_and_grav`
    // (`star/private/hydro_vars.f90:525,533`).
    if !(skips.solver || skips.other_cgrav) {
        set_cgrav(model)?;
    }
    if !(skips.solver || skips.m_grav_and_grav) {
        model.set_m_grav_and_grav()?;
    }
    // Upstream calls `s% other_momentum` in `update_vars` when
    // `use_other_momentum` is set (`star/private/hydro_vars.f90:249-256`)
    // before setting `irradiation_heat` (`:258-265`); the solver leaves both,
    // and `set_final_vars` restores start-of-step values at its call site.
    if !(skips.solver || skips.irradiation_heat) {
        if model.controls.use_other_momentum {
            return Err(StarError::InvalidInput(String::from(
                "use_other_momentum = .true. requires an other_momentum hook (star/private/hydro_vars.f90:249-256)",
            )));
        }
        set_irradiation_heat(model);
    }
    if model.aux.mixing.mlt_mixing_type.len() != nz {
        model.aux.mixing.resize(nz);
    }

    // `call set_scale_height(s)` runs unconditionally before `set_rotation_info`
    // and `if (.not. skip_mlt)` (`star/private/hydro_vars.f90:537`).
    set_scale_height(model);

    // `if (s% rotation_flag .and. (.not. skip_rotation .or. s% w_div_wc_flag))
    // call set_rotation_info(s, .true., ierr)`, before `do_brunt_B` and
    // `set_grads` (`star/private/hydro_vars.f90:539-543`). The solver's
    // `set_vars_for_solver` passes `skip_rotation = .true.`
    // (`star/private/solver_support.f90:832`), so its iterations refresh
    // the rotation information only with `w_div_wc_flag`.
    if rotation_info_refreshed(model, skips) {
        refresh_rotation_info(model);
    }
    if !(skips.solver || skips.grads) {
        do_brunt_b(model)?;
        crate::mix::mixing_state::set_grads(model);
    }

    // `other_adjust_mlt_gradT_fraction` (`star/private/hydro_vars.f90:555-560`).
    if !(skips.solver || skips.mixing_info)
        && model.aux.mixing.okay_to_set_mixing_info
        && !model.controls.rsp2_flag
    {
        if let Some(hook) = model.aux.other_adjust_mlt_gradt_fraction.clone() {
            hook.apply(model)?;
            if model.aux.mixing.adjust_mlt_gradt_fraction.len() < nz {
                return Err(StarError::InvalidInput(format!(
                    "other_adjust_mlt_gradT_fraction left len={} < nz={nz}",
                    model.aux.mixing.adjust_mlt_gradt_fraction.len()
                )));
            }
            if let Some((k, &f)) = model.aux.mixing.adjust_mlt_gradt_fraction
                [..nz]
                .iter()
                .enumerate()
                .find(|(_, v)| !v.is_finite())
            {
                return Err(StarError::InvalidInput(format!(
                    "other_adjust_mlt_gradT_fraction produced non-finite value at face {k}: {f}"
                )));
            }
        }
    }

    if !skips.mlt && !model.controls.rsp_flag {
        if !(skips.solver || skips.mixing_info)
            && model.aux.mixing.okay_to_set_mixing_info
        {
            if model.controls.mix_wind.make_gradr_sticky_in_solver_iters {
                model.aux.fixed_gradr_sticky.fill(false);
            }
            model.aux.mixing.alpha_mlt[..nz]
                .fill(model.controls.mixing_length_alpha);
            // `star/private/hydro_vars.f90:572-579`.
            if model.controls.use_other_alpha_mlt {
                match model.aux.other_alpha_mlt.clone() {
                    Some(hook) => hook.apply(model)?,
                    None => default_other_alpha_mlt(model),
                }
            }
        }
        if model.controls.mix_wind.use_t_tau_gradr_factor {
            let t_tau_id = model.controls.atm_t_tau_relation.id();
            for k in 0..nz {
                let dq =
                    spyres_atm::eval_t_tau_dq_dtau(t_tau_id, model.tau[k])
                        .map_err(|e| {
                            StarError::MicrophysicsError(format!(
                                "eval_t_tau_dq_dtau failed at face {k}: {e}"
                            ))
                        })?;
                model.aux.mixing.gradr_factor[k] = 1.0 + dq;
            }
        } else {
            model.aux.mixing.gradr_factor[..nz].fill(1.0);
        }

        // `star/private/hydro_vars.f90:602-610`. `RSP_flag` never reaches
        // here (`.not. s% RSP_flag` above), but the test is upstream's.
        if model.controls.tdc_alpha_m > 0.0
            && model.controls.mlt_option == MltOption::Tdc
            && !(model.controls.rsp2_flag || model.controls.rsp_flag)
        {
            crate::hydro::tdc_hydro::set_viscosity_vars_tdc(model)?;
        }

        set_mlt_vars(model)?;
        check_for_redo_mlt(model)?;
    }

    // `set_hydro_vars` does not evaluate the surface boundary condition:
    // `get_surf_PT` runs in `PT_eqns_surf` on every evaluation of the
    // equations (`star/private/hydro_eqns.f90:838`), here
    // `assemble_henyey_system`, and in `set_Teff` for `RSP`
    // (`star/private/rsp.f90:65, 317`).
    if model.controls.rsp2_flag {
        // `if (.not. skip_mixing_info) call set_abs_du_div_cs(s)` runs for
        // `RSP2` too (`star/private/hydro_vars.f90:555-563`).
        if !(skips.solver || skips.mixing_info)
            && model.aux.mixing.okay_to_set_mixing_info
        {
            crate::io::mesa_history::set_abs_du_div_cs(model);
        }
        // `set_vars` does not evaluate `eps_grav`; the energy equation does
        // (`star/private/hydro_vars.f90`, `star/private/hydro_energy.f90:389-418`).
        crate::hydro::eqns::check_start_of_step_arrays(model)?;
        crate::rsp::rsp2_ad::update_rsp2_vars_ad(model);
        let update_mixing = !skips.mixing_info;
        let update_gradt = !skips.mlt;
        if update_mixing || update_gradt {
            let alpha = model.controls.mixing_length_alpha;
            for k in 0..nz {
                if k == 0 || crate::rsp::rsp2_eqns::is_nonturbulent_cell(model, k) {
                    if update_mixing {
                        model.conv_vel[k] = 0.0;
                        model.d_mix[k] = 0.0;
                        model.mixing_type[k] = MixingType::NoMixing;
                    }
                    if update_gradt {
                        model.aux.mixing.mlt_mixing_type[k] =
                            MixingType::NoMixing;
                        model.gradt[k] = model.gradr[k];
                    }
                } else {
                    let (alfa, beta) =
                        crate::rsp::rsp2_eqns::rsp2_face_weights(model, k);
                    let w_00 = model.aux.rsp.et_rsp[k].max(0.0).sqrt();
                    let w_m1 = model.aux.rsp.et_rsp[k - 1].max(0.0).sqrt();
                    let vc = spyres_const::SQRT_2_DIV_3
                        * (alfa * w_00 + beta * w_m1);
                    let d_mix = vc * alpha * model.aux.rsp.hp_face[k] / 3.0;
                    let mt = if d_mix > 0.0 {
                        MixingType::ConvectiveMixing
                    } else {
                        MixingType::NoMixing
                    };
                    if update_mixing {
                        model.conv_vel[k] = vc;
                        model.d_mix[k] = d_mix;
                        model.mixing_type[k] = mt;
                    }
                    if update_gradt {
                        model.aux.mixing.mlt_mixing_type[k] = mt;
                        let grada_f =
                            alfa * model.grada[k] + beta * model.grada[k - 1];
                        model.gradt[k] = model.aux.rsp.y_face_rsp[k] + grada_f;
                        model.aux.mixing.gradt_sub_grada[k] =
                            model.gradt[k] - grada_f;
                    }
                }
            }
        }
        if !(skips.solver || skips.brunt) {
            do_brunt_n2(model)?;
        }
        if model.controls.u_flag {
            crate::hydro::riemann_ad::do_uface_and_pface(model)?;
        }
        return Ok(());
    }

    if !(skips.solver || skips.brunt) {
        do_brunt_n2(model)?;
    }
    if !(skips.solver || skips.mixing_info)
        && model.aux.mixing.okay_to_set_mixing_info
    {
        // `if (.not. skip_mixing_info) call set_abs_du_div_cs(s)`
        // (`star/private/hydro_vars.f90:555-563`); it reads only the
        // start velocities and the sound speeds, which the MLT and mixing
        // calls between there and here leave alone.
        crate::io::mesa_history::set_abs_du_div_cs(model);
        let skip_set_cz_bdy_mass =
            skips.set_cz_bdy_mass || !model.aux.mixing.have_new_generation;
        crate::mix::mix_info::set_mixing_info_with_skip(
            model,
            skip_set_cz_bdy_mass,
        )?;
    }
    // `set_vars` does not evaluate `eps_grav`; the energy equation does
    // (`star/private/hydro_vars.f90`, `star/private/hydro_energy.f90:389-418`).
    if model.controls.u_flag {
        crate::hydro::riemann_ad::do_uface_and_pface(model)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::controls::{StarControls, StarJobControls};

    fn cid(name: &str) -> usize {
        spyres_chem::NuclideCatalog::builtin_ref()
            .get_by_name(name)
            .expect("isotope in the catalog")
            .chem_id
    }

    fn model(names: &[&str], xa: &[f64]) -> StarModel {
        let mut m = StarModel::new(
            2,
            names.iter().map(|n| cid(n)).collect(),
            StarJobControls::default(),
            StarControls::default(),
        );
        m.xa = xa.to_vec();
        m
    }

    /// `turb_support.f90:174`: `XH1 = xa(h1,k)`, not `X = h1 + h2` (#556).
    #[test]
    fn thermohaline_xh1_is_the_h1_mass_fraction_not_summed_hydrogen() {
        // Zone 1 (0-based) has h1 = 0.25, h2 = 0.125, he4 = 0.625.
        let m =
            model(&["h1", "h2", "he4"], &[0.5, 0.25, 0.25, 0.25, 0.125, 0.625]);
        let x =
            thermohaline_xh1(&m, 1, ThermohalineOption::BrownGaraudStellmach13)
                .unwrap();
        assert_eq!(x.to_bits(), 0.25_f64.to_bits());
    }

    /// #557: no `h1` in the network is an explicit error for the options
    /// that read `XH1`, and an unread `NaN` for `Kippenhahn`.
    /// A case `other_cgrav` hook that scales `cgrav` by a constant.
    struct HalfCgrav;

    impl crate::state::hydro_state::StarModelHook for HalfCgrav {
        fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
            let nz = model.nz;
            model.cgrav[..nz].fill(0.5 * spyres_const::STANDARD_CGRAV);
            Ok(())
        }
    }

    #[test]
    fn other_cgrav_hook_with_rotation_or_rsp_is_an_explicit_error() {
        let mut m = model(&["h1", "he4"], &[0.7, 0.3, 0.7, 0.3]);
        m.controls.use_other_cgrav = true;
        m.aux.other_cgrav =
            Some(crate::state::hydro_state::StarModelHookHandle::new(HalfCgrav));
        assert!(check_other_cgrav_step_call_points(&m).is_ok());
        m.controls.rotation_flag = true;
        let err = check_other_cgrav_step_call_points(&m).unwrap_err();
        assert!(format!("{err}").contains("evolve.f90:339-341"), "{err}");
        m.controls.rotation_flag = false;
        m.controls.rsp_flag = true;
        let err = check_other_cgrav_step_call_points(&m).unwrap_err();
        assert!(format!("{err}").contains("evolve.f90:583-586"), "{err}");
        m.controls.use_other_cgrav = false;
        assert!(check_other_cgrav_step_call_points(&m).is_ok());
    }

    /// With no hook installed upstream calls `default_other_cgrav`
    /// (`star/other/other_cgrav.f90:33-43`), which rewrites
    /// `standard_cgrav` at the rotation and RSP call points too, so neither
    /// is an error.
    #[test]
    fn use_other_cgrav_without_hook_passes_rotation_and_rsp_call_points() {
        let mut m = model(&["h1", "he4"], &[0.7, 0.3, 0.7, 0.3]);
        m.controls.use_other_cgrav = true;
        m.controls.rotation_flag = true;
        assert!(check_other_cgrav_step_call_points(&m).is_ok());
        m.controls.rotation_flag = false;
        m.controls.rsp_flag = true;
        assert!(check_other_cgrav_step_call_points(&m).is_ok());
    }

    /// `default_other_cgrav` sets `cgrav(:) = standard_cgrav`
    /// (`star/other/other_cgrav.f90:42`); an installed hook replaces it.
    #[test]
    fn set_cgrav_without_hook_runs_default_and_with_hook_runs_the_hook() {
        let mut m = model(&["h1", "he4"], &[0.7, 0.3, 0.7, 0.3]);
        m.controls.use_other_cgrav = true;
        m.cgrav.fill(-1.0);
        set_cgrav(&mut m).expect("default other_cgrav");
        assert_eq!(m.cgrav.len(), m.nz);
        for (k, g) in m.cgrav.iter().enumerate() {
            assert_eq!(
                g.to_bits(),
                spyres_const::STANDARD_CGRAV.to_bits(),
                "k={k}"
            );
        }
        m.aux.other_cgrav =
            Some(crate::state::hydro_state::StarModelHookHandle::new(HalfCgrav));
        set_cgrav(&mut m).expect("hooked other_cgrav");
        for (k, g) in m.cgrav.iter().enumerate() {
            assert_eq!(
                g.to_bits(),
                (0.5 * spyres_const::STANDARD_CGRAV).to_bits(),
                "k={k}"
            );
        }
    }

    #[test]
    fn thermohaline_xh1_without_h1_errors_only_for_options_that_read_it() {
        let m = model(&["he4", "c12"], &[0.5, 0.5, 0.5, 0.5]);
        for opt in [
            ThermohalineOption::BrownGaraudStellmach13,
            ThermohalineOption::TraxlerGaraudStellmach11,
        ] {
            let err = thermohaline_xh1(&m, 0, opt).unwrap_err();
            assert!(format!("{err}").contains("#557"), "{err}");
        }
        assert!(thermohaline_xh1(&m, 0, ThermohalineOption::Kippenhahn)
            .unwrap()
            .is_nan());
    }

    /// `turb_info.f90:291-332`: `set_no_mixing` never writes `s% sig(k)`, so
    /// crystallized and phase-separation faces keep their `sig` (#161).
    #[test]
    fn set_no_mixing_face_leaves_sig_unchanged_for_solid_and_mixed_faces() {
        for mix_type in
            [MixingType::Crystallized, MixingType::PhaseSeparationMixing]
        {
            let mut m = model(&["h1", "he4"], &[0.5, 0.5, 0.5, 0.5]);
            m.sig = vec![3.5e-7; m.nz];
            let ad = StarAdOrder1::ZERO;
            set_no_mixing_face(&mut m, 1, ad, ad, ad, 1.0, mix_type);
            assert_eq!(
                m.sig[1].to_bits(),
                3.5e-7_f64.to_bits(),
                "{mix_type:?}"
            );
            assert_eq!(m.mlt_d[1], 0.0);
            assert_eq!(m.aux.mixing.mlt_mixing_type[1], mix_type);
        }
    }

    /// `turb_info.f90:291-332, 389-399`: neither `set_no_mixing` nor
    /// `switch_to_radiative` writes `gradT_sub_grada`; `set_no_mixing` does not
    /// write `mlt_gradT` either.
    #[test]
    fn no_mixing_paths_leave_gradt_sub_grada_and_mlt_gradt_unchanged() {
        let mut m = model(&["h1", "he4"], &[0.5, 0.5, 0.5, 0.5]);
        m.aux.mixing.gradt_sub_grada = vec![0.125; m.nz];
        m.aux.mixing.mlt_gradt = vec![0.25; m.nz];
        let mut gr = StarAdOrder1::ZERO;
        gr.val = 0.4;
        let mut ga = StarAdOrder1::ZERO;
        ga.val = 0.3;
        set_no_mixing_face(
            &mut m,
            1,
            ga,
            gr,
            StarAdOrder1::ZERO,
            1.0,
            MixingType::NoMixing,
        );
        assert_eq!(m.aux.mixing.gradt_sub_grada[1], 0.125);
        assert_eq!(m.aux.mixing.mlt_gradt[1], 0.25);
        assert_eq!(m.gradt[1], 0.4);
        m.gradr_ad[0] = gr;
        switch_to_radiative(&mut m, 0);
        assert_eq!(m.aux.mixing.gradt_sub_grada[0], 0.125);
        assert_eq!(m.gradt[0], 0.4);
    }

    /// A 1 Msun ZAMS model with an empty microphysics cache and zeroed cache
    /// counters, and the zone index whose `xa` the xa-fix tests perturb.
    fn zams_with_cold_cache() -> (StarModel, usize) {
        let ctrl = StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        };
        let mut m = crate::load_zams_model(ctrl, StarJobControls::default())
            .expect("1 Msun ZAMS");
        m.aux.micro_cache.clear();
        m.micro_cache_hits = 0;
        m.micro_cache_misses = 0;
        let k = m.nz / 2;
        (m, k)
    }

    /// Gives zone `k` an `xa` that `set_basic_vars` would change: the least
    /// abundant species becomes `-1e-20` and `h1` gains `1e-9`, so the cell
    /// has a negative entry and `|sum(xa) - 1| > 1e-12`. Returns the bits of
    /// the perturbed cell.
    fn perturb_cell_xa(m: &mut StarModel, k: usize) -> Vec<u64> {
        let species = m.species;
        let h1 = m.chem_id.iter().position(|&c| c == cid("h1")).unwrap();
        let cell = &mut m.xa[k * species..(k + 1) * species];
        let j_min = (0..species)
            .filter(|&j| j != h1)
            .min_by(|&a, &b| cell[a].total_cmp(&cell[b]))
            .unwrap();
        cell[j_min] = -1.0e-20;
        cell[h1] += 1.0e-9;
        let sum: f64 = cell.iter().sum();
        assert!((sum - 1.0).abs() > 1.0e-12, "sum {sum}");
        cell.iter().map(|x| x.to_bits()).collect()
    }

    /// The clamp and renormalization of one cell written out from
    /// `star/private/hydro_vars.f90:746-754`: `max(0d0, min(1d0, x))`, the
    /// sequential sum, and the division when `abs(sum_xa - 1d0) > 1d-12`.
    fn upstream_fixed_xa(cell_bits: &[u64]) -> Vec<f64> {
        // `min`/`max` as the Fortran intrinsics, not `clamp`.
        #[allow(clippy::manual_clamp)]
        let mut x: Vec<f64> = cell_bits
            .iter()
            .map(|&b| f64::from_bits(b).min(1.0).max(0.0))
            .collect();
        let mut sum_xa = 0.0;
        for &v in &x {
            sum_xa += v;
        }
        if (sum_xa - 1.0).abs() > 1.0e-12 {
            for v in &mut x {
                *v /= sum_xa;
            }
        }
        x
    }

    /// Asserts that zone `k` holds `xa == want` and that its `abar`, `zbar`,
    /// `z2bar` and `ye` are `get_composition_info` of that `xa`, all to the
    /// bit.
    fn assert_cell_xa_and_moments(
        m: &StarModel,
        k: usize,
        want: &[f64],
        label: &str,
    ) {
        let species = m.species;
        let cell = &m.xa[k * species..(k + 1) * species];
        for (j, (&got, &w)) in cell.iter().zip(want).enumerate() {
            assert_eq!(got.to_bits(), w.to_bits(), "{label}: xa[{j}]");
        }
        let comp = spyres_chem::get_composition_info(
            spyres_chem::NuclideCatalog::builtin_ref(),
            &m.chem_id,
            want,
            true,
        )
        .unwrap();
        assert_eq!(m.abar[k].to_bits(), comp.abar.to_bits(), "{label}: abar");
        assert_eq!(m.zbar[k].to_bits(), comp.zbar.to_bits(), "{label}: zbar");
        assert_eq!(
            m.z2bar[k].to_bits(),
            comp.z2bar.to_bits(),
            "{label}: z2bar"
        );
        assert_eq!(m.ye[k].to_bits(), comp.ye.to_bits(), "{label}: ye");
    }

    /// The solver's evaluation, as `eval_henyey_equations_into` makes it:
    /// `set_hydro_vars` while `doing_struct_burn_mix`.
    fn solver_set_hydro_vars(m: &mut StarModel) {
        m.aux.doing_struct_burn_mix = true;
        let res = set_hydro_vars(m, false, false);
        m.aux.doing_struct_burn_mix = false;
        res.expect("solver set_hydro_vars");
    }

    /// `set_vars_for_solver` passes `skip_basic_vars = .true.`
    /// (`star/private/solver_support.f90:824`), so the clamp and
    /// renormalization of `xa` in `set_basic_vars`
    /// (`star/private/hydro_vars.f90:746-754`) does not run inside the
    /// solver, while `do_eos_for_cell` still takes the composition moments
    /// from the `xa` as it stands (`star/private/micro.f90:321-324`).
    #[test]
    fn solver_evaluation_leaves_unnormalized_negative_xa_unchanged_and_uses_it_for_moments(
    ) {
        let (mut m, k) = zams_with_cold_cache();
        let bits = perturb_cell_xa(&mut m, k);
        solver_set_hydro_vars(&mut m);
        let want: Vec<f64> = bits.iter().map(|&b| f64::from_bits(b)).collect();
        assert_cell_xa_and_moments(&m, k, &want, "solver");
    }

    /// `set_vars` runs `set_basic_vars` (`star/private/hydro_vars.f90:60-85`),
    /// which clamps each `xa` to `[0, 1]` and renormalizes the cell when its
    /// sum is off by more than `1e-12` (`hydro_vars.f90:746-754`).
    #[test]
    fn set_vars_clamps_and_renormalizes_unnormalized_negative_xa() {
        let (mut m, k) = zams_with_cold_cache();
        let bits = perturb_cell_xa(&mut m, k);
        set_vars(&mut m).expect("set_vars");
        let want = upstream_fixed_xa(&bits);
        assert!(want.iter().zip(&bits).any(|(w, &b)| w.to_bits() != b));
        assert_cell_xa_and_moments(&m, k, &want, "set_vars");
    }

    /// A cache entry from a solver evaluation holds an `xa` that
    /// `set_basic_vars` did not fix (`star/private/solver_support.f90:824`),
    /// so it serves a repeat solver evaluation but not `set_vars` at the same
    /// state, which must evaluate and run the fix
    /// (`star/private/hydro_vars.f90:746-754`).
    #[test]
    fn solver_cache_entry_hits_for_solver_and_misses_for_set_vars_which_fixes_xa(
    ) {
        let (mut m, k) = zams_with_cold_cache();
        let bits = perturb_cell_xa(&mut m, k);
        let raw: Vec<f64> = bits.iter().map(|&b| f64::from_bits(b)).collect();

        solver_set_hydro_vars(&mut m);
        assert_eq!((m.micro_cache_hits, m.micro_cache_misses), (0, 1));
        assert_cell_xa_and_moments(&m, k, &raw, "solver, cold");

        solver_set_hydro_vars(&mut m);
        assert_eq!((m.micro_cache_hits, m.micro_cache_misses), (1, 1));
        assert_cell_xa_and_moments(&m, k, &raw, "solver, cached");

        set_vars(&mut m).expect("set_vars");
        assert_eq!((m.micro_cache_hits, m.micro_cache_misses), (1, 2));
        let fixed = upstream_fixed_xa(&bits);
        assert_cell_xa_and_moments(&m, k, &fixed, "set_vars");
    }

    /// Simulates `adjust_mesh_split_merge::revise_star_radius` followed by
    /// `pack_xh` and `need_to_setvars = true`: `set_vars_for_new_step` must
    /// unpack `r = exp(ln_r)` (`hydro_vars.f90:226, 311`) and update `rmid`
    /// (`hydro_vars.f90:758`).
    #[test]
    #[allow(clippy::manual_midpoint)]
    fn set_vars_for_new_step_unpacks_r_and_sets_rmid_after_revise_radius() {
        let (mut m, _) = zams_with_cold_cache();
        let nz = m.nz;
        let frac = 1.0 + 1.0e-5;
        for k in 0..nz {
            m.r[k] *= frac;
            m.ln_r[k] = spyres_math::log(m.r[k]);
        }
        m.pack_xh();
        m.aux.need_to_setvars = true;
        crate::evolve::support::set_vars_for_new_step(&mut m)
            .expect("set_vars_for_new_step");

        for k in 0..nz {
            let want_r = spyres_math::exp(m.ln_r[k]);
            assert_eq!(m.r[k].to_bits(), want_r.to_bits());
            let r_in = if k + 1 < nz { m.r[k + 1] } else { m.r_center };
            let want_rmid = spyres_math::pow(
                0.5 * (spyres_math::pow3(m.r[k]) + spyres_math::pow3(r_in)),
                1.0 / 3.0,
            );
            assert_eq!(m.rmid[k].to_bits(), want_rmid.to_bits());
        }
    }

    #[test]
    fn set_vars_errors_on_short_xh_instead_of_skipping() {
        let (mut m, _) = zams_with_cold_cache();
        m.xh.pop();
        let err = set_vars(&mut m).expect_err("short xh must fail set_vars");
        assert!(matches!(err, StarError::InvalidInput(_)), "{err}");
    }

    #[test]
    fn set_basic_vars_preserves_r_and_set_rmid_skips_when_micro_skipped() {
        let (mut m, _) = zams_with_cold_cache();
        let sentinel_r0 = m.r[0] * (1.0 + 1.0e-7);
        m.r[0] = sentinel_r0;
        m.aux.rmid_start[0] = -1.0e99;

        crate::micro::micro::set_basic_vars(&mut m).expect("set_basic_vars");
        assert_eq!(
            m.r[0].to_bits(),
            sentinel_r0.to_bits(),
            "set_basic_vars must not overwrite r = exp(ln_r)"
        );
        let want_rmid0 = spyres_math::pow(
            0.5 * (spyres_math::pow3(sentinel_r0)
                + spyres_math::pow3(m.r[1])),
            1.0 / 3.0,
        );
        assert_eq!(m.rmid[0].to_bits(), want_rmid0.to_bits());
        assert_eq!(m.aux.rmid_start[0].to_bits(), want_rmid0.to_bits());

        // Warm the cache cleanly, then force a cache hit with `set_vars`
        // (`skips.micro = false`, `fix_xa = true`): `rmid` must still update.
        m.unpack_xh();
        set_vars(&mut m).expect("warm cache");
        m.r[0] = sentinel_r0;
        m.aux.rmid_start[0] = -1.0e99;
        set_hydro_vars_with_skips(
            &mut m,
            false,
            false,
            SetHydroVarsSkips {
                reset_starting_vectors: false,
                ..SetHydroVarsSkips::default()
            },
        )
        .expect("cache hit must still run set_rmid");
        assert_eq!(m.micro_cache_hits, 1);
        assert_eq!(m.rmid[0].to_bits(), want_rmid0.to_bits());
        assert_eq!(m.aux.rmid_start[0].to_bits(), want_rmid0.to_bits());

        // `set_final_vars` (`skips.micro = true`) must leave `rmid` alone.
        let rmid0_before_skip = m.rmid[0];
        m.r[0] = sentinel_r0 * 1.01;
        set_hydro_vars_with_skips(
            &mut m,
            true,
            true,
            SetHydroVarsSkips {
                micro: true,
                mlt: true,
                solver: false,
                reset_starting_vectors: false,
                ..SetHydroVarsSkips::default()
            },
        )
        .expect("skips.micro = true");
        assert_eq!(m.rmid[0].to_bits(), rmid0_before_skip.to_bits());
    }

    #[test]
    fn set_scale_height_matches_upstream_formula_and_skips_mlt_path() {
        // Hand-derivable cases from `star/private/star_utils.f90:1716-1747`:
        // 1. Surface face (k=0) uses rho[0], peos[0] directly (`alfa = 1`).
        // 2. Interior face interpolates `rho_face`, `peos_face`, computes
        //    `peos_face / (rho_face * grav)` (distinct from `grav * rho_face`),
        //    and applies `min(Hp, alt_Hp)` even with `alt_scale_height_flag = false`.
        let mut m = StarModel::new(
            4,
            vec![cid("h1")],
            StarJobControls::default(),
            StarControls::default(),
        );
        m.controls.mix_wind.alt_scale_height_flag = false;
        m.dq = vec![0.25, 0.25, 0.25, 0.25];
        m.cgrav = vec![1.0, 1.0, 0.0, 1.0];
        m.rho = vec![2.0, 4.0, 1.0, 1.0];
        m.peos = vec![8.0, 16.0, 1.0, 1.0];
        m.grav = vec![2.0, 1.0, 1.0, 1.0e-4];
        m.r = vec![1.0, 1.0, 1.0, 100.0];

        set_scale_height(&mut m);
        // k=0: Hp = 8 / (2 * 2) = 2, alt_Hp = sqrt(8 / 1) / 2 = sqrt(2) -> min = sqrt(2).
        let want_k0 = (8.0_f64 / 1.0).sqrt() / 2.0;
        assert_eq!(m.scale_height[0].to_bits(), want_k0.to_bits());
        // k=1: alfa = 0.5, rho_face = 3.0, peos_face = 12.0,
        // Hp = 12 / (3 * 1) = 4, alt_Hp = sqrt(12) / 3 ~ 1.1547 -> alt_Hp wins.
        let want_k1 = (12.0_f64 / 1.0).sqrt() / 3.0;
        assert_eq!(m.scale_height[1].to_bits(), want_k1.to_bits());
        // k=2: cgrav == 0 -> 0.0.
        assert_eq!(m.scale_height[2].to_bits(), 0.0_f64.to_bits());
        // k=3: peos_face = 1, rho_face = 1, grav = 1e-4 -> Hp = 1e4, alt_Hp = 1 -> 1.0.
        assert_eq!(m.scale_height[3].to_bits(), 1.0_f64.to_bits());

        // Under `set_final_vars` cadence (`skips.micro = true, skips.mlt = true,
        // skips.solver = false`), `set_hydro_vars_with_skips` must still refresh
        // `scale_height` via `set_scale_height` (leaving `scale_height_ad` alone)
        // and update `conv_vel = 3 * D_mix / (alpha_mlt * scale_height)` in `set_mixing_info`.
        let (mut zams, kz) = zams_with_cold_cache();
        set_vars(&mut zams).expect("warm ZAMS state");
        let stale_hp = zams.scale_height[kz] * 2.0;
        zams.scale_height[kz] = stale_hp;
        let expected_ad_val = zams.scale_height_ad[kz].val;
        zams.aux.mixing.okay_to_set_mixing_info = true;
        zams.d_mix[kz] = 1.0e12;
        zams.mlt_d[kz] = 1.0e12;
        set_hydro_vars_with_skips(
            &mut zams,
            true,
            true,
            SetHydroVarsSkips {
                micro: true,
                mlt: true,
                solver: false,
                reset_starting_vectors: false,
                ..SetHydroVarsSkips::default()
            },
        )
        .expect("set_final_vars skips.mlt path");

        let (alfa, beta) = zams.get_face_weights(kz);
        let rho_f = alfa * zams.rho[kz] + beta * zams.rho[kz - 1];
        let peos_f = alfa * zams.peos[kz] + beta * zams.peos[kz - 1];
        let hp = peos_f / (rho_f * zams.grav[kz]);
        let alt_hp = (peos_f / zams.cgrav[kz]).sqrt() / rho_f;
        let want_hp = hp.min(alt_hp);
        assert_eq!(zams.scale_height[kz].to_bits(), want_hp.to_bits());
        assert_ne!(zams.scale_height[kz].to_bits(), stale_hp.to_bits());
        assert_eq!(
            zams.scale_height_ad[kz].val.to_bits(),
            expected_ad_val.to_bits()
        );
        let want_cv =
            3.0 * zams.d_mix[kz] / (zams.aux.mixing.alpha_mlt[kz] * want_hp);
        assert_eq!(zams.conv_vel[kz].to_bits(), want_cv.to_bits());
    }

    /// Upstream `remesh_for_RSP2` internal `setvars`
    /// (`star/private/hydro_rsp2_support.f90:96-123`) passes explicit skip flags
    /// (`skip_net`, `skip_neu`, `skip_grads`, `skip_rotation`, `skip_brunt`,
    /// `skip_other_cgrav`, `skip_mixing_info`, `skip_set_cz_bdy_mass`, `skip_mlt`
    /// all `.true.`, while `basic_vars`, `eos`, `kap`, `m_grav_and_grav`, and
    /// `set_RSP2_vars` remain `.false.`). When `rotation_flag .and.
    /// w_div_wc_flag` holds, `set_rotation_info` still runs
    /// (`star/private/hydro_vars.f90:539`).
    #[test]
    fn remesh_for_rsp2_skips_match_upstream_hydro_rsp2_support_setvars() {
        let mut ctrl = StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            v_flag: true,
            rsp2_flag: true,
            ..StarControls::default()
        };
        let mut m =
            crate::load_zams_model(ctrl.clone(), StarJobControls::default())
                .expect("1 Msun ZAMS");
        m.dt = 100.0;
        let nz = m.nz;
        m.aux.rsp.resize(nz);
        m.save_start_values().expect("save_start_values");
        set_hydro_vars(&mut m, false, false).expect("warmup set_hydro_vars");
        m.aux.micro_cache.clear();
        m.micro_cache_hits = 0;
        m.micro_cache_misses = 0;

        // Enable options and hooks that would clobber state or fail if the
        // skipped routines were executed during `remesh_for_RSP2` `setvars`.
        m.controls.use_other_cgrav = true;
        m.controls.use_other_neu = true;
        m.controls.use_other_alpha_mlt = true;
        m.controls.use_other_momentum = true;
        m.controls.irradiation_flux = 1.0e11;
        m.controls.column_depth_for_irradiation = 1.0e3;
        m.controls.rotation_flag = true;
        m.controls.w_div_wc_flag = false;
        m.controls.calculate_brunt_b = true;
        m.controls.use_ledoux_criterion = true;
        m.controls.calculate_brunt_n2 = true;
        m.controls.mix_wind.use_t_tau_gradr_factor = true;
        m.controls.mix_wind.make_gradr_sticky_in_solver_iters = true;
        m.aux.mixing.okay_to_set_mixing_info = true;
        m.aux.mixing.have_new_generation = true;

        let k = nz / 2;
        let half_cgrav = 0.5 * spyres_const::STANDARD_CGRAV;
        m.cgrav[..nz].fill(half_cgrav);
        m.eps_nuc[k] = 1234.5;
        m.non_nuc_neu[k] = 7.75e-3;
        m.aux.irradiation_heat[k] = 42.25;
        m.omega[k] = 1.25e-4;
        m.aux.i_rot[k] = 3.5e18;
        m.aux.fp_rot[k] = 0.9125;
        m.aux.ft_rot[k] = 0.9625;
        m.brunt_b[k] = 0.03125;
        m.aux.mixing.gradl_composition_term[k] = 0.015625;
        m.brunt_n2[k] = 2.5e-5;
        m.conv_vel[k] = 9876.5;
        m.d_mix[k] = 1.25e12;
        m.mixing_type[k] = MixingType::OvershootMixing;
        m.aux.mixing.mlt_mixing_type[k] = MixingType::ThermohalineMixing;
        m.gradt[k] = 0.4321;
        m.aux.mixing.gradt_sub_grada[k] = 0.1234;
        m.aux.mixing.alpha_mlt[k] = 2.75;
        m.aux.mixing.gradr_factor[k] = 1.375;
        m.aux.fixed_gradr_sticky[k] = true;
        m.mlt_vc[k] = 5432.1;
        m.aux.abs_du_div_cs[k] = 0.42;
        m.aux.mixing.cz_bot_mass = vec![1.1e32];
        m.aux.mixing.cz_top_mass = vec![2.2e32];

        // Sentinels for active evaluations (`eos`, `kap`, `m_grav_and_grav`,
        // `set_RSP2_vars`).
        m.peos[k] = -1.0;
        m.opacity[k] = -1.0;
        m.m_grav[k] = -1.0;
        m.grav[k] = -1.0;
        m.aux.rsp.y_face_rsp[k] = -999.0;

        let want_eps_nuc = m.eps_nuc[k].to_bits();
        let want_neu = m.non_nuc_neu[k].to_bits();
        let want_irrad = m.aux.irradiation_heat[k].to_bits();
        let want_omega = m.omega[k].to_bits();
        let want_irot = m.aux.i_rot[k].to_bits();
        let want_fprot = m.aux.fp_rot[k].to_bits();
        let want_ftrot = m.aux.ft_rot[k].to_bits();
        let want_brunt_b = m.brunt_b[k].to_bits();
        let want_gradl_comp = m.aux.mixing.gradl_composition_term[k].to_bits();
        let want_brunt_n2 = m.brunt_n2[k].to_bits();
        let want_conv_vel = m.conv_vel[k].to_bits();
        let want_d_mix = m.d_mix[k].to_bits();
        let want_gradt = m.gradt[k].to_bits();
        let want_gradt_sub = m.aux.mixing.gradt_sub_grada[k].to_bits();
        let want_alpha_mlt = m.aux.mixing.alpha_mlt[k].to_bits();
        let want_gradr_fac = m.aux.mixing.gradr_factor[k].to_bits();
        let want_mlt_vc = m.mlt_vc[k].to_bits();
        let want_abs_du = m.aux.abs_du_div_cs[k].to_bits();

        set_hydro_vars_with_skips(
            &mut m,
            true,
            true,
            SetHydroVarsSkips::remesh_for_rsp2(),
        )
        .expect("remesh_for_rsp2 skips");

        // All explicitly skipped arrays remain bit-identical.
        assert_eq!(m.eps_nuc[k].to_bits(), want_eps_nuc);
        assert_eq!(m.non_nuc_neu[k].to_bits(), want_neu);
        assert_eq!(m.cgrav[k].to_bits(), half_cgrav.to_bits());
        assert_eq!(m.aux.irradiation_heat[k].to_bits(), want_irrad);
        assert_eq!(m.omega[k].to_bits(), want_omega);
        assert_eq!(m.aux.i_rot[k].to_bits(), want_irot);
        assert_eq!(m.aux.fp_rot[k].to_bits(), want_fprot);
        assert_eq!(m.aux.ft_rot[k].to_bits(), want_ftrot);
        assert_eq!(m.brunt_b[k].to_bits(), want_brunt_b);
        assert_eq!(
            m.aux.mixing.gradl_composition_term[k].to_bits(),
            want_gradl_comp
        );
        assert_eq!(m.brunt_n2[k].to_bits(), want_brunt_n2);
        assert_eq!(m.conv_vel[k].to_bits(), want_conv_vel);
        assert_eq!(m.d_mix[k].to_bits(), want_d_mix);
        assert_eq!(m.mixing_type[k], MixingType::OvershootMixing);
        assert_eq!(
            m.aux.mixing.mlt_mixing_type[k],
            MixingType::ThermohalineMixing
        );
        assert_eq!(m.gradt[k].to_bits(), want_gradt);
        assert_eq!(m.aux.mixing.gradt_sub_grada[k].to_bits(), want_gradt_sub);
        assert_eq!(m.aux.mixing.alpha_mlt[k].to_bits(), want_alpha_mlt);
        assert_eq!(m.aux.mixing.gradr_factor[k].to_bits(), want_gradr_fac);
        assert!(m.aux.fixed_gradr_sticky[k]);
        assert_eq!(m.mlt_vc[k].to_bits(), want_mlt_vc);
        assert_eq!(m.aux.abs_du_div_cs[k].to_bits(), want_abs_du);
        assert_eq!(m.aux.mixing.cz_bot_mass, vec![1.1e32]);
        assert_eq!(m.aux.mixing.cz_top_mass, vec![2.2e32]);

        // Active parts still ran: `eos`, `kap`, `set_m_grav_and_grav` (using
        // the un-overwritten `cgrav`), and `set_RSP2_vars`.
        assert!(m.peos[k] > 0.0);
        assert!(m.opacity[k] > 0.0);
        assert!(m.m_grav[k] > 0.0);
        assert!(m.grav[k] > 0.0);
        assert_ne!(m.aux.rsp.y_face_rsp[k].to_bits(), (-999.0_f64).to_bits());

        // Upstream `hydro_vars.f90:539`: with `w_div_wc_flag = .true.`,
        // `set_rotation_info` still executes even when `skip_rotation = .true.`.
        m.controls.w_div_wc_flag = true;
        set_hydro_vars_with_skips(
            &mut m,
            true,
            true,
            SetHydroVarsSkips::remesh_for_rsp2(),
        )
        .expect("remesh_for_rsp2 skips with w_div_wc_flag");
        assert_ne!(m.aux.fp_rot[k].to_bits(), want_fprot);
        assert_eq!(m.non_nuc_neu[k].to_bits(), want_neu);
        assert_eq!(m.cgrav[k].to_bits(), half_cgrav.to_bits());

        // Also check the non-`RSP2_flag` `set_mlt_vars` / `set_mixing_info`
        // skip gates and verify `skip_neu` did not poison the micro cache.
        ctrl.rsp2_flag = false;
        let mut m2 = crate::load_zams_model(ctrl, StarJobControls::default())
            .expect("1 Msun ZAMS non-rsp2");
        m2.controls.calculate_brunt_n2 = true;
        m2.controls.mix_wind.use_t_tau_gradr_factor = true;
        m2.aux.mixing.okay_to_set_mixing_info = true;
        m2.aux.mixing.have_new_generation = true;
        let k2 = m2.nz / 2;
        m2.non_nuc_neu[k2] = -77.5;
        m2.brunt_n2[k2] = 0.0125;
        m2.gradt[k2] = 0.4321;
        m2.mlt_vc[k2] = 5432.1;
        m2.mixing_type[k2] = MixingType::OvershootMixing;
        m2.aux.mixing.cz_bot_mass = vec![3.3e32];
        set_hydro_vars_with_skips(
            &mut m2,
            true,
            true,
            SetHydroVarsSkips::remesh_for_rsp2(),
        )
        .expect("non-rsp2 remesh skips");
        assert_eq!(m2.non_nuc_neu[k2].to_bits(), (-77.5_f64).to_bits());
        assert_eq!(m2.brunt_n2[k2].to_bits(), 0.0125_f64.to_bits());
        assert_eq!(m2.gradt[k2].to_bits(), 0.4321_f64.to_bits());
        assert_eq!(m2.mlt_vc[k2].to_bits(), 5432.1_f64.to_bits());
        assert_eq!(m2.mixing_type[k2], MixingType::OvershootMixing);
        assert_eq!(m2.aux.mixing.cz_bot_mass, vec![3.3e32]);

        // Un-skipped `set_vars` must now compute `non_nuc_neu` cleanly rather
        // than restoring a `skip_neu` cache entry.
        set_vars(&mut m2).expect("set_vars after skip_neu");
        assert_ne!(m2.non_nuc_neu[k2].to_bits(), (-77.5_f64).to_bits());
        assert!(m2.non_nuc_neu[k2] >= 0.0);
    }

    /// Upstream `update_vars` clears `mixing_type` to `no_mixing` and
    /// `adjust_mlt_gradT_fraction` to `-1` (`star/private/hydro_vars.f90:225-236`)
    /// before calling `set_hydro_vars` and `other_adjust_mlt_gradT_fraction`,
    /// so faces left untouched by the hook do not inherit stale blend
    /// fractions from an earlier evaluation (#971).
    #[test]
    fn update_vars_resets_stale_adjust_mlt_gradt_fraction_and_mixing_type_before_mlt(
    ) {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };

        struct SelectiveGradtHook {
            k_keep: usize,
            fraction: f64,
            saw_reset_state: Arc<AtomicBool>,
        }

        impl crate::state::hydro_state::OtherAdjustMltGradtFractionHook
            for SelectiveGradtHook
        {
            fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
                let nz = model.nz;
                let all_reset = model.mixing_type[..nz]
                    .iter()
                    .all(|&mt| mt == MixingType::NoMixing)
                    && model.aux.mixing.adjust_mlt_gradt_fraction[..nz]
                        .iter()
                        .all(|&f| f.to_bits() == (-1.0_f64).to_bits());
                self.saw_reset_state.store(all_reset, Ordering::Relaxed);
                model.aux.mixing.adjust_mlt_gradt_fraction[self.k_keep] =
                    self.fraction;
                Ok(())
            }
        }

        let (mut m, k_keep) = zams_with_cold_cache();
        let k_other = (k_keep + 1).min(m.nz - 1);
        assert_ne!(k_keep, k_other);
        let saw_reset_state = Arc::new(AtomicBool::new(false));
        m.aux.other_adjust_mlt_gradt_fraction =
            Some(crate::state::hydro_state::OtherAdjustMltGradtFractionHandle::new(
                SelectiveGradtHook {
                    k_keep,
                    fraction: 0.25,
                    saw_reset_state: Arc::clone(&saw_reset_state),
                },
            ));

        m.aux.mixing.adjust_mlt_gradt_fraction.fill(0.42);
        m.mixing_type.fill(MixingType::MinimumMixing);
        set_vars(&mut m).expect("set_vars resets stale gradT fraction");
        assert!(
            saw_reset_state.load(Ordering::Relaxed),
            "hook must observe mixing_type == NoMixing and adjust_mlt_gradt_fraction == -1"
        );
        assert_eq!(
            m.aux.mixing.adjust_mlt_gradt_fraction[k_keep].to_bits(),
            0.25_f64.to_bits()
        );
        assert_eq!(
            m.aux.mixing.adjust_mlt_gradt_fraction[k_other].to_bits(),
            (-1.0_f64).to_bits()
        );

        // `set_hydro_vars_keep_rotation_info` also acts as `update_vars`.
        m.aux.mixing.adjust_mlt_gradt_fraction[k_other] = 0.77;
        set_hydro_vars_keep_rotation_info(&mut m)
            .expect("set_hydro_vars_keep_rotation_info");
        assert_eq!(
            m.aux.mixing.adjust_mlt_gradt_fraction[k_other].to_bits(),
            (-1.0_f64).to_bits()
        );

        // With `rsp_flag` set, the reset runs only while `doing_finish_load_model`
        // (`star/private/hydro_vars.f90:225`).
        m.aux.other_adjust_mlt_gradt_fraction = None;
        m.controls.rsp_flag = true;
        m.aux.doing_finish_load_model = true;
        m.aux.mixing.adjust_mlt_gradt_fraction.fill(0.55);
        m.mixing_type.fill(MixingType::MinimumMixing);
        set_hydro_vars(&mut m, false, false)
            .expect("RSP finish_load_model still resets");
        assert_eq!(
            m.aux.mixing.adjust_mlt_gradt_fraction[k_other].to_bits(),
            (-1.0_f64).to_bits()
        );
    }

    /// Upstream skips the `update_vars` reset when `skip_mixing_info` holds
    /// (solver evaluations and `!okay_to_set_mixing_info`,
    /// `star/private/hydro_vars.f90:82,232`; `solver_support.f90:834-835`), when
    /// `RSP_flag && !doing_finish_load_model` (`hydro_vars.f90:225`), and in
    /// direct `set_hydro_vars` callers such as `set_final_vars`
    /// (`hydro_vars.f90:91-164`).
    #[test]
    fn solver_rsp_locked_and_set_final_vars_preserve_adjust_mlt_gradt_fraction()
    {
        let (mut m, k) = zams_with_cold_cache();
        let sentinel = 0.37_f64;

        // Solver (`doing_struct_burn_mix`) skips mixing info.
        m.aux.mixing.adjust_mlt_gradt_fraction.fill(sentinel);
        solver_set_hydro_vars(&mut m);
        assert_eq!(
            m.aux.mixing.adjust_mlt_gradt_fraction[k].to_bits(),
            sentinel.to_bits()
        );

        // `!okay_to_set_mixing_info` sets `skip_mixing_info = .true.`.
        m.aux.mixing.okay_to_set_mixing_info = false;
        set_vars(&mut m).expect("locked mixing info");
        assert_eq!(
            m.aux.mixing.adjust_mlt_gradt_fraction[k].to_bits(),
            sentinel.to_bits()
        );
        m.aux.mixing.okay_to_set_mixing_info = true;

        // `RSP_flag` outside `finish_load_model`.
        m.controls.rsp_flag = true;
        m.aux.doing_finish_load_model = false;
        set_hydro_vars(&mut m, false, false).expect("RSP step preserves");
        assert_eq!(
            m.aux.mixing.adjust_mlt_gradt_fraction[k].to_bits(),
            sentinel.to_bits()
        );
        m.controls.rsp_flag = false;

        // Direct `set_hydro_vars` callers such as `set_final_vars`.
        set_hydro_vars_with_skips(
            &mut m,
            false,
            false,
            SetHydroVarsSkips {
                micro: true,
                mlt: true,
                keep_rotation_info: true,
                skip_update_vars_mixing_reset: true,
                ..SetHydroVarsSkips::default()
            },
        )
        .expect("set_final_vars skip path preserves");
        assert_eq!(
            m.aux.mixing.adjust_mlt_gradt_fraction[k].to_bits(),
            sentinel.to_bits()
        );

        // `remesh_for_RSP2` sets `skip_mixing_info = .true.` and
        // `skip_update_vars_mixing_reset = true`, preserving both arrays.
        m.mixing_type[k] = MixingType::OvershootMixing;
        set_hydro_vars_with_skips(
            &mut m,
            true,
            true,
            SetHydroVarsSkips::remesh_for_rsp2(),
        )
        .expect("remesh_for_rsp2 skip path preserves");
        assert_eq!(m.mixing_type[k], MixingType::OvershootMixing);
        assert_eq!(
            m.aux.mixing.adjust_mlt_gradt_fraction[k].to_bits(),
            sentinel.to_bits()
        );
    }
}
