// SPDX-License-Identifier: GPL-3.0-or-later
//! Duffell (2016) Rayleigh-Taylor instability (`RTI`) turbulent diffusivity
//! profiles (`set_dpdr_drhodr_info`, `set_rti_mixing_info` in
//! `star/private/mix_info.f90:1960-2240`) and coupled $\alpha_{\mathrm{RTI}}$
//! transport-source-sink equation (`do1_dalpha_rti_dt_eqn` in
//! `star/private/hydro_alpha_rti_eqns.f90:33-193`).
//!
//! In upstream MESA, `dPdr_dRhodr_info`, `eta_RTI`, `sig_RTI`, and
//! `sigmid_RTI` are evaluated once at the start of each step (outside Newton
//! iterations), while `alpha_RTI[k]` is solved implicitly inside the coupled
//! block-tridiagonal Henyey system with exact 3-point `(k - 1, k, k + 1)`
//! Jacobian entries.

use spyres_autodiff::AutoDiffReal4VarOrder1;
use spyres_const::{FOUR_PI, M_SUN};

use crate::hydro::eqns::HenyeySystem;
use spyres_utils::is_bad;

use crate::controls::job_controls::StarError;
use crate::state::model::StarModel;
use crate::io::report_utils::{csound_face_at, eval_shock_info};

/// Sentinel `reset_starting_vectors` stores in `dPdr_dRhodr_info(k)`
/// (`star/private/star_utils.f90:1578`), marking it unset for this step.
pub const DPDR_DRHODR_INFO_UNSET: f64 = -1.0e99;

/// Marks `dPdr_dRhodr_info` unset, as `reset_starting_vectors` does at the
/// start of each try of a step and in every `set_vars`
/// (`star/private/star_utils.f90:1578`; `evolve.f90:333`,
/// `hydro_vars.f90:80`).
pub fn reset_dpdr_drhodr_info(model: &mut StarModel) {
    let nz = model.nz;
    model.aux.dpdr_drhodr_info.clear();
    model
        .aux
        .dpdr_drhodr_info
        .resize(nz, DPDR_DRHODR_INFO_UNSET);
}

/// Evaluates the start-of-step Rayleigh-Taylor baroclinic instability indicator
/// $(\partial P / \partial r)(\partial \rho / \partial r) \le 0$ across all
/// cells `k = 0..nz-1` (`set_dPdr_dRhodr_info` in
/// `star/private/mix_info.f90:2129-2240`), once per step: a non-negative
/// `dPdr_dRhodr_info(1)` means it is already set (`:2140-2143`), until
/// [`reset_dpdr_drhodr_info`] marks it unset.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if the already-set
/// `dPdr_dRhodr_info(1)` is not finite (`mix_info.f90:2141`, a
/// `mesa_error` upstream).
pub fn set_dpdr_drhodr_info(model: &mut StarModel) -> Result<(), StarError> {
    // `if (.not. s% RTI_flag) return` (`mix_info.f90:2139`).
    if !model.controls.rti_flag {
        return Ok(());
    }
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    if let Some(&info1) = model.aux.dpdr_drhodr_info.first() {
        if info1 >= 0.0 {
            if is_bad(info1) {
                return Err(StarError::MicrophysicsError(format!(
                    "set_dpdr_drhodr_info: bad dPdr_dRhodr_info(1) = {info1}"
                )));
            }
            return Ok(());
        }
    }
    if model.aux.dpdr_drhodr_info.len() != nz {
        model
            .aux
            .dpdr_drhodr_info
            .resize(nz, DPDR_DRHODR_INFO_UNSET);
    }
    if nz < 3 {
        model.aux.dpdr_drhodr_info.fill(0.0);
        return Ok(());
    }

    let p_face: Vec<f64> = (0..nz)
        .map(|k| model.face_value_alfa_beta(&model.peos, k))
        .collect();
    let rho_face: Vec<f64> = (0..nz)
        .map(|k| model.face_value_alfa_beta(&model.rho, k))
        .collect();

    let min_mach = model.controls.alpha_rti_src_min_v_div_cs;
    let mut dpdr = vec![0.0_f64; nz];
    let mut drhodr = vec![0.0_f64; nz];
    for k in 1..(nz - 1) {
        let a_start = model.aux.alpha_rti_start[k];
        let vel_k = if model.controls.u_flag {
            model.u[k]
        } else if model.controls.v_flag {
            model.v[k]
        } else {
            0.0
        };
        // `alpha_RTI_start(k) == 0 .and. v/csound(k) < min` (`mix_info.f90:2167-2170`).
        if a_start == 0.0 && vel_k / model.csound[k] < min_mach {
            continue;
        }
        let r_in = model.r[k + 1];
        let rmid = 0.5 * (model.r[k] + r_in);
        let dr_k = model.dm[k] / (FOUR_PI * rmid * rmid * model.rho[k]);
        dpdr[k] = (p_face[k] - p_face[k + 1]) / dr_k;
        drhodr[k] = (rho_face[k] - rho_face[k + 1]) / dr_k;
    }

    // Smooth `dPdr` and `drhodr` (`mix_info.f90:2185-2216`).
    let c = &model.controls;
    if c.rti_smooth_mass > 0.0 && c.rti_smooth_iterations > 0 {
        let (smooth_mass, iterations) =
            (c.rti_smooth_mass, c.rti_smooth_iterations);
        do_smoothing_by_mass(model, smooth_mass, iterations, &mut drhodr);
        do_smoothing_by_mass(model, smooth_mass, iterations, &mut dpdr);
    } else if c.rti_smooth_fraction < 1.0 {
        let c = c.rti_smooth_fraction;
        let d = 0.5 * (1.0 - c);
        let mut am1 = 0.0_f64;
        let mut a00 = dpdr[0];
        let mut ap1 = dpdr[1];
        for k in 1..nz - 1 {
            am1 = a00;
            a00 = ap1;
            ap1 = dpdr[k + 1];
            dpdr[k] = c * a00 + d * (am1 + ap1);
        }
        dpdr[nz - 1] = c * a00 + 2.0 * d * am1;
        a00 = drhodr[0];
        ap1 = drhodr[1];
        for k in 1..nz - 1 {
            am1 = a00;
            a00 = ap1;
            ap1 = drhodr[k + 1];
            if am1 == 0.0 && a00 == 0.0 {
                continue;
            }
            drhodr[k] = c * a00 + d * (am1 + ap1);
        }
        drhodr[nz - 1] = c * a00 + 2.0 * d * am1;
    }

    // `s% dPdr_info(k) = dPdr(k)`, `s% dRhodr_info(k) = drhodr(k)`
    // (`mix_info.f90:2219-2223`).
    model.aux.dpdr_info.resize(nz, 0.0);
    model.aux.drhodr_info.resize(nz, 0.0);
    for k in 0..nz {
        model.aux.dpdr_info[k] = dpdr[k];
        model.aux.drhodr_info[k] = drhodr[k];
        model.aux.dpdr_drhodr_info[k] = (dpdr[k] * drhodr[k]).min(0.0);
    }
    Ok(())
}

/// Mass-window smoothing of `val` over `smooth_mass` solar masses, repeated
/// `number_iterations` times (`do_smoothing_by_mass` in
/// `star/private/mix_info.f90:2245-2305`).
///
/// Upstream's inner-edge search `do k=k_center, nz, -1` runs zero times
/// because `k_center < nz`, so `k_inner = k_center` and the window's inner
/// partial cell contributes nothing; this is transcribed as written.
fn do_smoothing_by_mass(
    model: &StarModel,
    smooth_mass: f64,
    number_iterations: i64,
    val: &mut [f64],
) {
    let nz = model.nz;
    let mut work = val.to_vec();
    let smooth_m = smooth_mass * M_SUN;
    let dm_half = 0.5 * smooth_m;
    for _ in 0..number_iterations {
        for k_center in (1..nz - 1).rev() {
            let mmid = model.m[k_center] - 0.5 * model.dm[k_center];
            let mhi = mmid + dm_half;
            let k_inner = k_center;
            let mut v = 0.0_f64;
            let mut mtotal = 0.0_f64;
            let mut k_outer = k_center;
            for k in (0..=k_center).rev() {
                if model.m[k] >= mhi {
                    k_outer = k;
                    let mass_from_cell = mhi - (model.m[k] - model.dm[k]);
                    v += val[k] * mass_from_cell;
                    mtotal += mass_from_cell;
                    break;
                }
            }
            for k in (k_outer + 1)..k_inner {
                v += val[k] * model.dm[k];
                mtotal += model.dm[k];
            }
            work[k_center] = if mtotal > 0.0 { v / mtotal } else { 0.0 };
        }
        val[1..nz - 1].copy_from_slice(&work[1..nz - 1]);
    }
}

/// Computes Lagrangian RTI mass-diffusion coefficients `sig` from kinematic
/// diffusivity `eta`, area-density factor `4*pi*r^2*rho`, and zone mass
/// spacing `dm_bar`, gating out cells ahead of the shock and capping at
/// `sig_term_limit * dm_bar / dt` when `max_sig >= 1` (`get_RTI_sigmas` in
/// `star/private/mix_info.f90:2079-2126`).
#[allow(clippy::too_many_arguments)]
fn get_rti_sigmas(
    sig: &mut [f64],
    eta: &[f64],
    rho: &[f64],
    r: &[f64],
    dm_bar: &[f64],
    q: &[f64],
    shock_q: f64,
    mix_factor: f64,
    sig_term_limit: f64,
    dt: f64,
) {
    let nz = sig.len();
    if nz == 0 {
        return;
    }
    sig[0] = 0.0;
    let mut max_sig = 0.0_f64;
    for k in 1..nz {
        let d = eta[k];
        if d <= 0.0 || (q[k] > shock_q && shock_q > 0.0) {
            sig[k] = 0.0;
            continue;
        }
        let f1 = FOUR_PI * r[k] * r[k] * rho[k];
        let f = f1 * f1;
        let cdcterm = mix_factor * d * f;
        let mut sig_k = cdcterm / dm_bar[k];
        if !sig_k.is_finite() {
            sig_k = 1.0e99;
        }
        sig[k] = sig_k;
        if sig_k > max_sig {
            max_sig = sig_k;
        }
    }

    if max_sig < 1.0 {
        return;
    }
    for k in 0..nz {
        if sig[k] == 0.0 {
            continue;
        }
        let siglim = sig_term_limit * dm_bar[k] / dt;
        if sig[k] > siglim {
            sig[k] = siglim;
        }
    }
}

/// Evaluates start-of-step Duffell (2016) RTI kinematic diffusivity
/// $\eta_{\mathrm{RTI},k} = C \alpha_{\mathrm{RTI,face},k} c_{s,k} r_k$ and
/// Lagrangian mass-diffusion coefficients `sig_rti` and `sigmid_rti` without
/// mutating convective `d_mix` or `sig` (`set_RTI_mixing_info` in
/// `star/private/mix_info.f90:1960-2076`, `star/private/micro.f90:96-100`,
/// `star/private/star_utils.f90:1328-1403`).
pub fn set_rti_mixing_info(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    for v in [
        &mut model.aux.eta_rti,
        &mut model.aux.etamid_rti,
        &mut model.aux.boost_for_eta_rti,
        &mut model.aux.sig_rti,
        &mut model.aux.sigmid_rti,
    ] {
        if v.len() != nz {
            v.resize(nz, 0.0);
        }
        v.fill(0.0);
    }
    if !model.controls.rti_flag || model.controls.rti_c <= 0.0 {
        return Ok(());
    }

    let c_base = model.controls.rti_c;
    if model.controls.rti_c_x_factor != 0.0 {
        // [Parity] #742: `surface_h1` is report-time state.
        return Err(StarError::InvalidInput(String::from(
            "set_rti_mixing_info: RTI_C_X_factor != 0 needs s% surface_h1 from \
             the previous report step, which is not ported (#742)",
        )));
    }

    // Mass of the first cell moving faster than sound, unless it is the
    // surface cell (`mix_info.f90:1986-1997`).
    let mut shock_mass_start = 1.0e99_f64;
    for k in 0..nz {
        let v = if model.controls.u_flag {
            model.u[k]
        } else {
            model.v.get(k).copied().unwrap_or(0.0)
        };
        if v > model.csound[k] {
            if k > 0 {
                shock_mass_start = model.m[k];
            }
            break;
        }
    }

    // Boost and window parameters (`mix_info.f90:1999-2006`).
    let min_dm = model.controls.rti_min_dm_behind_shock_for_full_on * M_SUN;
    let log_max_boost = model.controls.rti_log_max_boost;
    let max_boost = spyres_math::exp10(log_max_boost);
    let m_full_boost = model.controls.rti_m_full_boost * M_SUN;
    let m_no_boost = model.controls.rti_m_no_boost * M_SUN;
    let mut min_eta = -1.0_f64;
    let dm_for_center_eta_nondecreasing =
        M_SUN * model.controls.rti_dm_for_center_eta_nondecreasing;

    // Outside-in pass sets `eta_rti` and `etamid_rti` using current `alpha_rti`
    // and `csound_face_at` (`mix_info.f90:2008-2060`, `micro.f90:96-100`).
    for k in 0..nz {
        // `f` and `C` (`mix_info.f90:2010-2011`): `f` uses `s% surface_h1`,
        // the previous report's value (`report.f90:260`), which SPYRES does
        // not carry; with `RTI_C_X_factor = 0` the term is exactly `RTI_C`.
        let mut c = c_base;
        let m_k = model.m[k];
        // Mass boost (`mix_info.f90:2013-2020`).
        if m_k < m_no_boost {
            if m_k <= m_full_boost {
                c *= max_boost;
            } else {
                let alfa = (m_no_boost - m_k) / (m_no_boost - m_full_boost);
                c *= spyres_math::exp10(alfa * log_max_boost);
            }
        }
        // Taper behind the shock (`mix_info.f90:2022-2023`).
        if shock_mass_start - m_k < min_dm {
            c = c * (shock_mass_start - m_k) / min_dm;
        }

        let a_k = model.aux.alpha_rti[k];
        if k > 0 {
            let a_m1 = model.aux.alpha_rti[k - 1];
            // `mix_info.f90:2026-2028`.
            let alpha_face = (model.dq[k - 1] * a_k + model.dq[k] * a_m1)
                / (model.dq[k - 1] + model.dq[k]);
            let cs = csound_face_at(model, k);
            let mut eta_k = c * alpha_face * cs * model.r[k];
            // `mix_info.f90:2033-2040`.
            if is_bad(eta_k) && model.q[k] <= model.controls.alpha_rti_src_max_q
            {
                return Err(StarError::MicrophysicsError(format!(
                    "set_rti_mixing_info: non-finite eta_RTI at face {k}: {eta_k}"
                )));
            }
            if m_k - model.m_center <= dm_for_center_eta_nondecreasing {
                if min_eta < 0.0 {
                    min_eta = eta_k;
                } else if min_eta > eta_k {
                    eta_k = min_eta;
                }
            }
            model.aux.eta_rti[k] = eta_k;
        }

        model.aux.etamid_rti[k] =
            min_eta.max(c * a_k * model.csound[k] * model.rmid[k]);
        // `s% boost_for_eta_RTI(k) = C/s% RTI_C` (`mix_info.f90:2053`).
        model.aux.boost_for_eta_rti[k] = c / model.controls.rti_c;
        // `mix_info.f90:2055-2058`.
        if is_bad(model.aux.etamid_rti[k]) {
            return Err(StarError::MicrophysicsError(format!(
                "set_rti_mixing_info: non-finite etamid_RTI at cell {k}: {}",
                model.aux.etamid_rti[k]
            )));
        }
    }

    let shock_q = eval_shock_info(model).q;
    let rho_face: Vec<f64> = (0..nz)
        .map(|k| model.face_value_alfa_beta(&model.rho, k))
        .collect();

    get_rti_sigmas(
        &mut model.aux.sig_rti,
        &model.aux.eta_rti,
        &rho_face,
        &model.r,
        &model.dm_bar,
        &model.q,
        shock_q,
        model.controls.mix_factor,
        model.controls.sig_term_limit,
        model.dt,
    );

    if model.controls.v_flag {
        get_rti_sigmas(
            &mut model.aux.sigmid_rti,
            &model.aux.etamid_rti,
            &model.rho,
            &model.rmid,
            &model.dm,
            &model.q,
            shock_q,
            model.controls.mix_factor,
            model.controls.sig_term_limit,
            model.dt,
        );
    }
    Ok(())
}

/// Assembles the $\alpha_{\mathrm{RTI}}$ transport-source-sink residual of
/// cell `k` and its `(k - 1, k, k + 1)` Jacobian entries
/// (`do1_dalpha_RTI_dt_eqn` in `star/private/hydro_alpha_rti_eqns.f90:33-193`).
///
/// Transcribed on `auto_diff_real_4var_order1` ([`AutoDiffReal4VarOrder1`])
/// with slots `d1[0] = a_m1`, `d1[1] = a_00`, `d1[2] = a_p1`, as upstream's
/// `d1val1`, `d1val2`, `d1val3`, so every division by an `auto_diff` value
/// takes its value as `x*powm1(y)` and the partials come from the operators.
/// Stores `source_minus_alpha_RTI(k)` and `source_plus_alpha_RTI(k)` as
/// upstream does on every evaluation (`:146-147`).
///
/// Reads the start-of-step `rho_start`, `r_start`, `csound_start` and
/// `alpha_RTI_start`, the step's `sig_RTI` and `dPdr_dRhodr_info`, and
/// `dxh_alpha_RTI`, the accumulated solver correction to `alpha_RTI`. Their
/// lengths are checked once per evaluation by `check_start_of_step_arrays`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if the layout has `i_alpha_RTI` but no
/// `i_dalpha_RTI_dt` (upstream allocates both together, `init.f90:566-574`).
pub fn do1_dalpha_rti_dt_eqn(
    model: &mut StarModel,
    k: usize,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    // `i_alpha_RTI = s% i_alpha_RTI`, `i_dalpha_RTI_dt = s% i_dalpha_RTI_dt`
    // (`hydro_alpha_rti_eqns.f90:62-63`).
    let (Some(i_alpha_rti), Some(i_dalpha_rti_dt)) =
        (model.layout.i_alpha_rti, model.layout.i_dalpha_rti_dt)
    else {
        return Err(StarError::InvalidInput(String::from(
            "do1_dalpha_rti_dt_eqn: layout has no alpha_RTI variable or \
             dalpha_RTI_dt equation",
        )));
    };
    let nz = model.nz;
    let c = &model.controls;
    let aux = &model.aux;

    // Starting and fixed quantities (`:66-77`). `r00 = s% r_start(k)` is
    // read upstream and not used.
    let sig = &aux.sig_rti;
    let dm = model.dm[k];
    let rho = aux.rho_start[k];
    let fac = c.alpha_rti_diffusion_factor;

    let sig00 = fac * sig[k];
    let sigp1 = if k + 1 < nz { fac * sig[k + 1] } else { 0.0 };

    // `a_00 = s% alpha_RTI(k)`, `a_00%d1val2 = 1d0` (`:79-80`).
    let a_00 = AutoDiffReal4VarOrder1::independent(aux.alpha_rti[k], 1);

    // Alphas and fluxes (`:82-102`). `flux00 = -sig00*da00` is
    // `-(sig00*da00)` in Fortran, where unary minus binds below `*`.
    let flux00 = if k > 0 {
        let a_m1 = AutoDiffReal4VarOrder1::independent(aux.alpha_rti[k - 1], 0);
        let da00 = a_m1 - a_00;
        -(sig00 * da00)
    } else {
        AutoDiffReal4VarOrder1::zero()
    };
    let fluxp1 = if k + 1 < nz {
        let a_p1 = AutoDiffReal4VarOrder1::independent(aux.alpha_rti[k + 1], 2);
        let dap1 = a_00 - a_p1;
        -(sigp1 * dap1)
    } else {
        AutoDiffReal4VarOrder1::zero()
    };

    // Flux divergence (`:105`): `div_self_real`, `powm1(dm)*x`.
    let dadt_mix = (fluxp1 - flux00) / dm;

    // Sources and sinks (`:108-142`).
    let dpdr_drhodr = aux.dpdr_drhodr_info[k];

    let source_minus = if a_00 <= 0.0 || c.rti_d <= 0.0 {
        AutoDiffReal4VarOrder1::zero()
    } else {
        let cs = aux.csound_start[k];
        let rmid = if k + 1 < nz {
            0.5 * (aux.r_start[k] + aux.r_start[k + 1])
        } else {
            0.5 * (aux.r_start[k] + model.r_center)
        };
        // `RTI_D = s% RTI_D*max(1d0,a_00/s% RTI_max_alpha)` (`:121`):
        // `div_self_real` then `max_real_self`, whose value is
        // `Max(x%val, 1d0)` with partial `Heaviside(x%val - 1d0)`.
        let rti_d = c.rti_d * (a_00 / c.rti_max_alpha).max_scalar(1.0);
        rti_d * a_00 * cs / rmid
    };

    // `instability2 > 0` means Rayleigh-Taylor unstable (`:125`).
    let instability2 = -dpdr_drhodr;
    let source_plus = if instability2 <= 0.0
        || model.q[k] > c.alpha_rti_src_max_q
        || model.q[k] < c.alpha_rti_src_min_q
    {
        AutoDiffReal4VarOrder1::zero()
    } else {
        let rti_b = c.rti_b;
        let instability = instability2.sqrt();
        // Turn off the source when `alpha_RTI_start` reaches the maximum
        // (`:136-140`).
        let a_plus_b_div_rho = if aux.alpha_rti_start[k] < c.rti_max_alpha {
            (c.rti_a + rti_b * a_00) / rho
        } else {
            AutoDiffReal4VarOrder1::zero()
        };
        a_plus_b_div_rho * instability
    };

    let dadt_source = source_plus - source_minus;
    let dadt_expected = dadt_mix + dadt_source;

    // `dadt_actual = s% dxh_alpha_RTI(k)/s% dt` with `d1val2 = 1d0/s% dt`
    // (`:151-155`): real divisions, assigned to the `auto_diff` value.
    let dt = model.dt;
    let mut dadt_actual =
        AutoDiffReal4VarOrder1::constant(aux.dxh_alpha_rti[k] / dt);
    dadt_actual.d1[1] = 1.0 / dt;

    // `eqn_scale = max(1d0, s% x_scale(i_dalpha_RTI_dt,k)/s% dt)` (`:157`).
    let eqn_scale =
        1.0_f64.max(sys.x_scale[k * sys.nvar + i_dalpha_rti_dt] / dt);
    let resid = (dadt_expected - dadt_actual) / eqn_scale;

    // `s% source_minus_alpha_RTI(k) = source_minus%val` and
    // `s% source_plus_alpha_RTI(k) = source_plus%val` (`:146-147`).
    model.aux.source_minus_alpha_rti[k] = source_minus.val;
    model.aux.source_plus_alpha_rti[k] = source_plus.val;

    // Unpack (`:161-164`): `em1`, `e00`, `ep1` (`star_utils.f90:3011-3160`),
    // where `em1` returns at `k == 1` and `ep1` at `k == nz`.
    sys.equ[k * sys.nvar + i_dalpha_rti_dt] = resid.val;
    if k > 0 {
        sys.add_partial(k, i_dalpha_rti_dt, k - 1, i_alpha_rti, resid.d1[0]);
    }
    sys.add_partial(k, i_dalpha_rti_dt, k, i_alpha_rti, resid.d1[1]);
    if k + 1 < nz {
        sys.add_partial(k, i_dalpha_rti_dt, k + 1, i_alpha_rti, resid.d1[2]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::do1_dalpha_rti_dt_eqn;
    use crate::controls::controls::{StarControls, StarJobControls};
    use crate::hydro::eqns::HenyeySystem;
    use crate::controls::job_controls::StarError;
    use crate::state::model::StarModel;

    const NZ: usize = 5;

    /// Five-cell synthetic model with an `alpha_RTI` variable, every input
    /// of the equation set by hand, and distinct start and current values so
    /// that a read of the wrong array changes the residual.
    fn rti_model() -> StarModel {
        let controls = StarControls {
            rti_flag: true,
            u_flag: true,
            rti_a: 1.0e-3,
            rti_b: 2.5,
            rti_d: 3.0,
            rti_max_alpha: 0.5,
            alpha_rti_diffusion_factor: 0.7,
            alpha_rti_src_min_q: 0.0,
            alpha_rti_src_max_q: 1.0,
            ..StarControls::default()
        };
        let mut m =
            StarModel::new(NZ, vec![1], StarJobControls::default(), controls);
        m.dt = 3.0;
        m.r_center = 2.0e8;
        m.q = vec![1.0, 0.8, 0.6, 0.4, 0.2];
        m.dm = vec![1.1e30, 1.3e30, 0.9e30, 1.7e30, 1.2e30];
        m.aux.alpha_rti = vec![0.1, 0.3, 0.7, 0.2, 0.05];
        m.aux.alpha_rti_start = vec![0.1, 0.2, 0.4, 0.6, 0.0];
        m.aux.dxh_alpha_rti = vec![0.01, 0.07, 0.29, -0.3, 0.04];
        m.aux.sig_rti = vec![0.0, 3.0e29, 7.0e29, 2.0e29, 5.0e29];
        m.aux.dpdr_drhodr_info = vec![0.0, -4.0e-9, -2.5e-7, -1.0e-8, 0.0];
        m.aux.rho_start = vec![1.0e-3, 3.0e-3, 7.0e-3, 2.0e-2, 5.0e-2];
        m.aux.r_start = vec![9.0e12, 7.0e12, 5.0e12, 3.0e12, 1.0e12];
        m.aux.csound_start = vec![1.0e6, 2.0e6, 3.0e6, 4.0e6, 5.0e6];
        // Current values that differ from the start values the equation
        // must use (`hydro_alpha_rti_eqns.f90:69-70, 114`).
        m.rho = vec![1.0; NZ];
        m.r = vec![1.0; NZ];
        m.csound = vec![1.0; NZ];
        m
    }

    fn eval(m: &mut StarModel, k: usize, x_scale_equ: f64) -> HenyeySystem {
        let nvar = m.layout.nvar_hydro;
        let i_equ = m.layout.i_dalpha_rti_dt.expect("i_dalpha_rti_dt");
        let mut x_scale = vec![1.0_f64; NZ * nvar];
        for z in 0..NZ {
            x_scale[z * nvar + i_equ] = x_scale_equ;
        }
        let mut sys = HenyeySystem::new(NZ, nvar, x_scale);
        do1_dalpha_rti_dt_eqn(m, k, &mut sys).expect("rti eqn");
        sys
    }

    /// Residual at `k = 2` written out operation by operation in upstream's
    /// order, with each division by an `auto_diff` value as `x*(1/y)`
    /// (`div_self_real`), and compared bit for bit.
    #[test]
    fn test_rti_residual_matches_upstream_operation_order_bitwise() {
        let mut m = rti_model();
        let k = 2;
        let sys = eval(&mut m, k, 600.0);
        let nvar = m.layout.nvar_hydro;
        let i_equ = m.layout.i_dalpha_rti_dt.expect("i_dalpha_rti_dt");

        let fac = 0.7_f64;
        let (a_m1, a_00, a_p1) = (0.3_f64, 0.7_f64, 0.2_f64);
        let sig00 = fac * 7.0e29;
        let sigp1 = fac * 2.0e29;
        let flux00 = -((a_m1 - a_00) * sig00);
        let fluxp1 = -((a_00 - a_p1) * sigp1);
        let dadt_mix = (1.0 / 0.9e30) * (fluxp1 - flux00);
        // `a_00 = 0.7 > RTI_max_alpha = 0.5`, so `max(1, a_00/max)` takes
        // `a_00*(1/max)`.
        let ratio = (1.0 / 0.5) * a_00;
        assert!(ratio > 1.0);
        let rti_d = ratio * 3.0;
        let rmid = 0.5 * (5.0e12 + 3.0e12);
        let source_minus = (1.0 / rmid) * (rti_d * a_00 * 3.0e6);
        // `alpha_RTI_start(2) = 0.4 < 0.5`: the growth source is on.
        let instability = 2.5e-7_f64.sqrt();
        let a_plus_b_div_rho = (1.0 / 7.0e-3) * (a_00 * 2.5 + 1.0e-3);
        let source_plus = a_plus_b_div_rho * instability;
        let dadt_expected = dadt_mix + (source_plus - source_minus);
        let dadt_actual = 0.29 / 3.0;
        let eqn_scale = 1.0_f64.max(600.0 / 3.0);
        let resid = (1.0 / eqn_scale) * (dadt_expected - dadt_actual);

        assert_eq!(sys.equ[k * nvar + i_equ].to_bits(), resid.to_bits());
        assert_eq!(
            m.aux.source_minus_alpha_rti[k].to_bits(),
            source_minus.to_bits()
        );
        assert_eq!(
            m.aux.source_plus_alpha_rti[k].to_bits(),
            source_plus.to_bits()
        );
    }

    /// The three Jacobian entries match central finite differences of the
    /// residual, with `dxh_alpha_RTI(k)` moving one for one with
    /// `alpha_RTI(k)` as the solver's `solver_dx` does
    /// (`solver_support.f90:1259-1260`), in both the saturated
    /// (`a_00 > RTI_max_alpha`) and unsaturated cells.
    #[test]
    fn test_rti_jacobian_entries_match_central_differences() {
        for k in 1..NZ - 1 {
            let mut m = rti_model();
            let sys = eval(&mut m, k, 600.0);
            let nvar = m.layout.nvar_hydro;
            let i_var = m.layout.i_alpha_rti.expect("i_alpha_rti");
            let i_equ = m.layout.i_dalpha_rti_dt.expect("i_dalpha_rti_dt");
            let row = k * nvar * nvar + i_equ * nvar + i_var;
            let blocks = [
                (k - 1, sys.lblk[row]),
                (k, sys.dblk[row]),
                (k + 1, sys.ublk[row]),
            ];
            // `add_partial` stores `v*x_scale(i_alpha_RTI, kv)`, and here
            // `i_alpha_RTI == i_dalpha_RTI_dt` with `x_scale = 600`.
            assert_eq!(i_var, i_equ);
            for (kv, scaled) in blocks {
                let analytic = scaled / 600.0;
                let eps = 1.0e-7;
                let mut resid = [0.0_f64; 2];
                for (slot, sign) in [(0, 1.0), (1, -1.0)] {
                    let mut mp = rti_model();
                    mp.aux.alpha_rti[kv] += sign * eps;
                    mp.aux.dxh_alpha_rti[kv] += sign * eps;
                    resid[slot] = eval(&mut mp, k, 600.0).equ[k * nvar + i_equ];
                }
                let fd = (resid[0] - resid[1]) / (2.0 * eps);
                assert!(
                    (fd - analytic).abs() <= 1.0e-6 * fd.abs().max(1.0e-12),
                    "k={k} kv={kv}: fd={fd} analytic={analytic}"
                );
            }
        }
    }

    /// `dadt_actual` is `dxh_alpha_RTI(k)/dt`, not `(a_00 - a_start)/dt`
    /// (`hydro_alpha_rti_eqns.f90:154`): changing `dxh_alpha_RTI(k)` alone
    /// moves the residual by `-ddxh/dt/eqn_scale`.
    #[test]
    fn test_rti_dadt_actual_reads_dxh_alpha_rti() {
        let k = 1;
        let mut m0 = rti_model();
        let r0 = eval(&mut m0, k, 1.0).equ;
        let mut m1 = rti_model();
        m1.aux.dxh_alpha_rti[k] += 0.3;
        let r1 = eval(&mut m1, k, 1.0).equ;
        let nvar = m0.layout.nvar_hydro;
        let i_equ = m0.layout.i_dalpha_rti_dt.expect("i_dalpha_rti_dt");
        let d = r1[k * nvar + i_equ] - r0[k * nvar + i_equ];
        assert!((d - (-0.3 / 3.0)).abs() <= 1.0e-15, "d={d}");
    }

    /// At the surface cell there is no `em1` entry and at the centre cell
    /// no `ep1` entry, and the centre cell's `rmid` uses `R_center`
    /// (`hydro_alpha_rti_eqns.f90:116-120`, `star_utils.f90:3069`).
    #[test]
    fn test_rti_boundary_cells_skip_outer_partials_and_use_r_center() {
        let mut m = rti_model();
        let nvar = m.layout.nvar_hydro;
        let i_var = m.layout.i_alpha_rti.expect("i_alpha_rti");
        let i_equ = m.layout.i_dalpha_rti_dt.expect("i_dalpha_rti_dt");
        let sys = eval(&mut m, NZ - 1, 1.0);
        let row = (NZ - 1) * nvar * nvar + i_equ * nvar + i_var;
        assert_eq!(sys.ublk[row], 0.0);
        let rmid = 0.5 * (1.0e12 + 2.0e8);
        let ratio = (1.0 / 0.5) * 0.05_f64;
        let rti_d = ratio.max(1.0) * 3.0;
        let source_minus = (1.0 / rmid) * (rti_d * 0.05 * 5.0e6);
        assert_eq!(
            m.aux.source_minus_alpha_rti[NZ - 1].to_bits(),
            source_minus.to_bits()
        );
        // `dPdr_dRhodr_info(nz) = 0`: no growth source.
        assert_eq!(m.aux.source_plus_alpha_rti[NZ - 1], 0.0);

        let mut m = rti_model();
        let sys = eval(&mut m, 0, 1.0);
        assert_eq!(sys.lblk[i_equ * nvar + i_var], 0.0);
        assert_ne!(sys.dblk[i_equ * nvar + i_var], 0.0);
    }

    /// `alpha_RTI_start(k) >= RTI_max_alpha` turns the growth source off
    /// (`hydro_alpha_rti_eqns.f90:136-140`), and `a_00 <= 0` or
    /// `RTI_D <= 0` turns the sink off (`:111-112`).
    #[test]
    fn test_rti_source_gates() {
        let mut m = rti_model();
        m.aux.alpha_rti_start[1] = 0.5;
        let _ = eval(&mut m, 1, 1.0);
        assert_eq!(m.aux.source_plus_alpha_rti[1], 0.0);
        assert!(m.aux.source_minus_alpha_rti[1] > 0.0);

        let mut m = rti_model();
        m.aux.alpha_rti[1] = 0.0;
        let _ = eval(&mut m, 1, 1.0);
        assert_eq!(m.aux.source_minus_alpha_rti[1], 0.0);
        assert!(m.aux.source_plus_alpha_rti[1] > 0.0);

        let mut m = rti_model();
        m.controls.rti_d = 0.0;
        let _ = eval(&mut m, 1, 1.0);
        assert_eq!(m.aux.source_minus_alpha_rti[1], 0.0);
    }

    /// `xh(i_alpha_RTI,:)` is stored unclamped in `alpha_rti_xh`:
    /// `unpack_xh` reads `alpha_RTI = max(0, xh)` and keeps the raw value
    /// (`hydro_vars.f90:343`), and `pack_xh` writes the raw value back. A
    /// `NaN` gives `alpha_RTI = 0`, as gfortran's `max(0d0, NaN)` does at run
    /// time, and stays in `xh`.
    #[test]
    fn test_xh_keeps_unclamped_alpha_rti() {
        let mut m = rti_model();
        m.aux.alpha_rti_xh.clone_from(&m.aux.alpha_rti);
        m.pack_xh();
        let nv = m.layout.nvar_hydro;
        let ia = m.layout.i_alpha_rti.expect("i_alpha_rti");
        m.xh[ia] = -0.01;
        m.xh[nv + ia] = 0.25;
        m.xh[2 * nv + ia] = f64::NAN;
        m.unpack_xh();
        assert_eq!(m.aux.alpha_rti[0], 0.0);
        assert_eq!(m.aux.alpha_rti[1], 0.25);
        assert_eq!(m.aux.alpha_rti[2], 0.0);
        assert_eq!(m.aux.alpha_rti_xh[0], -0.01);
        m.pack_xh();
        assert_eq!(m.xh[ia], -0.01);
        assert!(m.xh[2 * nv + ia].is_nan());
        // A write of `alpha_RTI` alone does not move `xh`; upstream writes
        // `xh(i_alpha_RTI,k)` explicitly where it means to.
        m.aux.alpha_rti[0] = 0.3;
        m.pack_xh();
        assert_eq!(m.xh[ia], -0.01);
    }

    /// When `set_lnT_for_energy` fails in `RTI_check_after_converge`, MESA
    /// returns with the step accepted (`struct_burn_mix.f90:633, 644-649`):
    /// cell `k` keeps the floor energy and its `lnE`, its `lnT` and velocity
    /// are unchanged, and later cells are not visited.
    #[test]
    fn test_rti_check_after_converge_accepts_failed_lnt_inversion() {
        let mut m = rti_model();
        m.aux.alpha_rti_xh.clone_from(&m.aux.alpha_rti);
        m.pack_xh();
        m.controls.rti_energy_floor = f64::INFINITY;
        m.aux.alpha_rti = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        m.energy = vec![1.0e15; NZ];
        m.ln_e = vec![spyres_math::log(1.0e15); NZ];
        m.ln_t = vec![15.0; NZ];
        m.u = vec![1.0e7, 2.0e7, 3.0e7, 4.0e7, 5.0e7];
        let (lnt0, u0) = (m.ln_t.clone(), m.u.clone());
        crate::solver::support::rti_check_after_converge(&mut m)
            .expect("the step is accepted");
        assert_eq!(m.energy[0], f64::INFINITY);
        assert_eq!(m.ln_e[0], f64::INFINITY);
        assert_eq!(m.ln_t, lnt0);
        assert_eq!(m.u, u0);
        assert_eq!(&m.energy[1..], &[1.0e15; NZ - 1]);
    }

    /// `set_dPdr_dRhodr_info` runs once per step: a non-negative
    /// `dPdr_dRhodr_info(1)` means already set, a bad one is an error, and
    /// the reset sentinel makes it compute again (`mix_info.f90:2139-2143`).
    #[test]
    fn test_dpdr_drhodr_info_is_set_once_per_reset() {
        use super::{reset_dpdr_drhodr_info, set_dpdr_drhodr_info};
        let mut m = rti_model();
        m.peos = vec![5.0e10, 4.0e10, 3.0e10, 2.0e10, 1.0e10];
        m.rho = vec![1.0e-3, 3.0e-3, 2.0e-3, 5.0e-3, 4.0e-3];
        m.controls.alpha_rti_src_min_v_div_cs = -1.0;
        let kept = m.aux.dpdr_drhodr_info.clone();
        set_dpdr_drhodr_info(&mut m).expect("already set");
        assert_eq!(m.aux.dpdr_drhodr_info, kept);

        reset_dpdr_drhodr_info(&mut m);
        assert!(m.aux.dpdr_drhodr_info.iter().all(|&d| d == -1.0e99));
        set_dpdr_drhodr_info(&mut m).expect("computed");
        assert_eq!(m.aux.dpdr_drhodr_info[0], 0.0);
        // `dPdr_info` and `dRhodr_info` are stored with their product
        // (`mix_info.f90:2219-2223`).
        for k in 0..NZ {
            let p = m.aux.dpdr_info[k] * m.aux.drhodr_info[k];
            assert_eq!(m.aux.dpdr_drhodr_info[k], p.min(0.0));
        }
        assert!(m.aux.dpdr_drhodr_info.iter().all(|&d| d <= 0.0));
        assert_ne!(m.aux.dpdr_drhodr_info, kept);

        m.aux.dpdr_drhodr_info[0] = f64::INFINITY;
        assert!(set_dpdr_drhodr_info(&mut m).is_err());
    }

    /// `RTI_check_after_converge` sets `u` from its kinetic energy for every
    /// cell with `alpha_RTI >= 1d-10` and for `k == nz`, even when the energy
    /// is above `RTI_energy_floor`, and leaves the other cells alone
    /// (`struct_burn_mix.f90:633-674`).
    #[test]
    fn test_rti_check_after_converge_round_trips_u_through_ke() {
        let mut m = rti_model();
        m.pack_xh();
        m.controls.rti_energy_floor = 0.0;
        m.aux.alpha_rti = vec![0.1, 0.0, 1.0e-11, 0.3, 0.0];
        m.energy = vec![1.0e15; NZ];
        m.u = vec![7.18118198080426604e7, 3.0e5, -2.5e6, -1.234567e7, 3.3e7];
        let before = m.u.clone();
        crate::solver::support::rti_check_after_converge(&mut m)
            .expect("rti check");
        let nv = m.layout.nvar_hydro;
        let iu = m.layout.i_u.expect("i_u");
        for k in 0..NZ {
            let selected = k + 1 == NZ || m.aux.alpha_rti[k] >= 1.0e-10;
            let want = if selected {
                let old_ie = m.energy[k] * m.dm[k];
                let old_ke = 0.5 * m.dm[k] * before[k] * before[k];
                let new_ke = (old_ke + old_ie - old_ie).max(0.0);
                let new_u = (new_ke / (0.5 * m.dm[k])).sqrt();
                if before[k] > 0.0 {
                    new_u
                } else {
                    -new_u
                }
            } else {
                before[k]
            };
            assert_eq!(m.u[k].to_bits(), want.to_bits(), "k={k}");
            if selected {
                assert_eq!(m.xh[k * nv + iu].to_bits(), want.to_bits());
            }
        }
    }

    /// `set_abs_du_div_cs` stores `|du| + cs` from the start velocities, the
    /// windowed maximum `csound` and, at cells 2 and `nz`, `csound_start`
    /// (`star_utils.f90:1287-1310`); `min_dr_div_cs` reads the stored values,
    /// so a later change of `csound` leaves them alone.
    #[test]
    fn test_abs_du_div_cs_is_stored_and_read_by_min_dr_div_cs() {
        let mut m = rti_model();
        m.u_start = vec![1.0e7, 3.0e7, 2.0e7, 2.5e7, 9.0e6];
        m.csound = vec![4.0e6, 6.0e6, 5.0e6, 7.0e6, 3.0e6];
        m.aux.csound_start = vec![1.0e6, 2.0e6, 3.0e6, 4.0e6, 5.0e6];
        crate::io::mesa_history::set_abs_du_div_cs(&mut m);
        let us = m.u_start.clone();
        // Cell 3 (0-based 2): `max(|du|)` plus the window's maximum `csound`.
        let du2 = (us[2] - us[3]).abs().max((us[2] - us[1]).abs());
        assert_eq!(m.aux.abs_du_plus_cs[2], du2 + 7.0e6);
        // Cells `nz` and 2 use `csound_start`, and cell 1 copies cell 2.
        assert_eq!(m.aux.abs_du_plus_cs[4], (us[4] - us[3]).abs() + 5.0e6);
        assert_eq!(m.aux.abs_du_plus_cs[1], (us[1] - us[2]).abs() + 2.0e6);
        assert_eq!(m.aux.abs_du_plus_cs[0], m.aux.abs_du_plus_cs[1]);
        let stored = m.aux.abs_du_plus_cs.clone();
        m.csound = vec![1.0; NZ];
        assert_eq!(m.aux.abs_du_plus_cs, stored);
    }

    /// A layout with `i_alpha_RTI` but no `i_dalpha_RTI_dt` is an error, not
    /// a silent skip.
    #[test]
    fn test_rti_missing_equation_index_is_an_error() {
        let mut m = rti_model();
        m.layout.i_dalpha_rti_dt = None;
        let nvar = m.layout.nvar_hydro;
        let mut sys = HenyeySystem::new(NZ, nvar, vec![1.0; NZ * nvar]);
        let err = do1_dalpha_rti_dt_eqn(&mut m, 1, &mut sys);
        assert!(matches!(err, Err(StarError::InvalidInput(_))));
    }
}
