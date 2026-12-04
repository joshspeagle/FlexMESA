// SPDX-License-Identifier: GPL-3.0-or-later
//! Parallel thread-local nuclear reaction network evaluation (`do_net`)
//! corresponding to `star/private/net.f90:62-436` and
//! `star/job/run_star_support.f90:1493-1524`.

use spyres_chem::{NuclideCatalog, NUM_CATEGORIES};
use spyres_const::{LN10, QCONV};
use spyres_eos::I_ETA;
use spyres_math::exp10;
use spyres_math::Quad;
use spyres_net::derivs::{eval_net_with_work, with_thread_local_work};
use spyres_net::types::NUM_RVS;
use spyres_net::{NetGeneralInfo, NetWorkOutputs};
use spyres_utils::is_bad;
use rayon::prelude::*;

use crate::controls::controls::{StarError, StarJobControls};
use crate::state::model::StarModel;

/// Builds the 0-based `rate_factors` vector (`len = net_info.num_reactions`)
/// from `&star_job` special rate factor controls (`run_star_support.f90:1493-1524`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if a requested reaction name is absent
/// from the active network (unless a `change_net` transition to a different
/// network is still pending).
pub fn build_rate_factors(
    job: &StarJobControls,
    net_info: &NetGeneralInfo,
) -> Result<Vec<f64>, StarError> {
    let mut factors = vec![1.0_f64; net_info.num_reactions];
    if job.num_special_rate_factors == 0 {
        return Ok(factors);
    }
    if job.change_net
        && !job.new_net_name.trim().is_empty()
        && job.new_net_name.trim() != job.net_name.trim()
    {
        return Ok(factors);
    }
    for i in 0..job.num_special_rate_factors {
        let name = job
            .reaction_for_special_factor
            .get(i)
            .map_or("", |s| s.trim());
        if name.is_empty() {
            continue;
        }
        let Some(idx1) = net_info.reaction_index_by_name(name) else {
            return Err(StarError::InvalidInput(format!(
                "reaction_for_special_factor({}) = '{name}' not found in active network '{}'",
                i + 1,
                job.net_name
            )));
        };
        let fac = job.special_rate_factor.get(i).copied().unwrap_or(1.0);
        factors[idx1 - 1] = fac;
    }
    Ok(factors)
}

pub(crate) fn scale_eps_nuc_categories(
    raw_cats: &[f64; NUM_CATEGORIES],
    eps_val: f64,
    eps_fac: f64,
    cats_already_cgs: bool,
) -> [f64; NUM_CATEGORIES] {
    let mut cats = [0.0_f64; NUM_CATEGORIES];
    let mut eps_cat_sum = 0.0_f64;
    for (dst, &src) in cats.iter_mut().zip(raw_cats.iter()) {
        let c_val = if cats_already_cgs { src } else { QCONV * src };
        *dst = c_val;
        eps_cat_sum += c_val;
    }
    let alfa = if eps_cat_sum.abs() < 1.0e-10 {
        1.0
    } else {
        eps_val / eps_cat_sum
    };
    // `star/private/net.f90:327,366-372`: renormalize by `alfa` first, then
    // scale by `eps_nuc_factor` when `!= 1`.
    for c_val in &mut cats {
        *c_val *= alfa;
    }
    if eps_fac != 1.0 {
        for c_val in &mut cats {
            *c_val *= eps_fac;
        }
    }
    cats
}

/// Evaluates `do1_net(..., do_jac = .false.)` on a single zone to populate
/// post-burn `eps_nuc_categories` (`star/private/struct_burn_mix.f90:1112` and
/// `star/private/net.f90:180-372`, passing `just_dxdt = .false.` at
/// `net.f90:234,246`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_zone_eps_nuc_categories(
    net_info: &NetGeneralInfo,
    zone: usize,
    xa_k: &[f64],
    t_in: f64,
    log_t_in: f64,
    rho_k: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dlnt: f64,
    d_eta_dlnd: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    screening_mode: spyres_rates::ScreeningMode,
    use_3a_fl87: bool,
    use_suzuki: bool,
    max_logt: f64,
    max_abar: f64,
    eps_fac: f64,
    dxdt_fac: f64,
    max_abs_eps_nuc: f64,
) -> Result<[f64; NUM_CATEGORIES], StarError> {
    if (eps_fac == 0.0 && dxdt_fac == 0.0) || abar > max_abar {
        return Ok([0.0; NUM_CATEGORIES]);
    }
    let species = xa_k.len();
    let mut t_k = t_in;
    let mut log_t = log_t_in;
    if max_logt > 0.0 && log_t > max_logt {
        log_t = max_logt;
        t_k = exp10(log_t);
    }
    let mut stack_dydt = [[Quad::ZERO; NUM_RVS]; 128];
    let mut heap_dydt = Vec::new();
    let dydt: &mut [[Quad; NUM_RVS]] = if species <= 128 {
        &mut stack_dydt[..species]
    } else {
        heap_dydt.resize(species, [Quad::ZERO; NUM_RVS]);
        &mut heap_dydt[..]
    };
    with_thread_local_work(net_info, |w| {
        // Upstream `do1_net` calls `net_get` with `just_dxdt = .false.`
        // (`star/private/net.f90:234,246`); `true` skips `eps_nuc_categories`
        // accumulation in paired REACLIB reactions (Refs #626).
        let (raw_eps, _, _, _) = eval_net_with_work(
            net_info,
            w,
            dydt,
            false,
            xa_k,
            t_k,
            log_t,
            rho_k,
            log_rho,
            abar,
            zbar,
            z2bar,
            ye,
            eta,
            d_eta_dlnt,
            d_eta_dlnd,
            rate_factors,
            weak_rate_factor,
            screening_mode,
            use_3a_fl87,
            use_suzuki,
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "do_net failed at zone {zone}: {e}"
            ))
        })?;
        if is_bad(raw_eps) {
            return Err(StarError::MicrophysicsError(format!(
                "do1_net: non-finite eps_nuc ({raw_eps}) at zone {zone}"
            )));
        }
        let eps_val = if raw_eps.abs() > max_abs_eps_nuc {
            max_abs_eps_nuc.copysign(raw_eps)
        } else {
            raw_eps
        };
        let (raw_cats, direct) = match w.outputs() {
            NetWorkOutputs::DirectCgs {
                eps_nuc_categories, ..
            } => (eps_nuc_categories, true),
            NetWorkOutputs::Molar {
                eps_nuc_categories_mev,
                ..
            } => (eps_nuc_categories_mev, false),
        };
        Ok(scale_eps_nuc_categories(raw_cats, eps_val, eps_fac, direct))
    })
}

/// Returns the first 0-based active zone and clipped $\log_{10} T$ that would
/// trigger `warn_rates_for_high_temp` during [`do_net`]
/// (`rates/private/rates_support.f90:90-93` and `star/private/struct_burn_mix.f90:784-796`).
///
/// Returns `None` when `warn_rates_for_high_temp` is `.false.` or while
/// `doing_struct_burn_mix` suppresses high-temperature rate warnings.
#[must_use]
pub fn high_temp_rate_warning_zone(model: &StarModel) -> Option<(usize, f64)> {
    if model.aux.doing_struct_burn_mix
        || !model.controls.output.warn_rates_for_high_temp
    {
        return None;
    }
    let max_logt = model.controls.max_logt_for_net;
    let max_abar = model.controls.max_abar_for_burning;
    (0..model.nz).find_map(|k| {
        if model.abar[k] > max_abar {
            return None;
        }
        let mut log_t = model.ln_t[k] / LN10;
        if max_logt > 0.0 && log_t > max_logt {
            log_t = max_logt;
        }
        if log_t >= model.controls.output.max_safe_logt_for_rates {
            Some((k, log_t))
        } else {
            None
        }
    })
}

/// Evaluates the nuclear reaction network across all `nz` zones in parallel
/// using thread-local `NetWorkState` workspaces (`do_net` in
/// `star/private/net.f90:62-436`).
///
/// Zones handled by operator-split 1-zone burning during `do_struct_burn_mix`
/// (`doing_struct_burn_mix && op_split_burn && T_start[k] >= op_split_burn_min_T`,
/// `star/private/net.f90:160-164`) are left untouched so `burn_avg_epsnuc` and post-burn
/// categories remain intact across Newton iterations.
///
/// # Errors
/// Returns [`StarError`] if `rate_factors` lookup or reaction evaluation fails.
pub fn do_net(
    model: &mut StarModel,
    net_info: &NetGeneralInfo,
    skip_jacobian: bool,
) -> Result<(), StarError> {
    if let Some((zone, log_t)) = high_temp_rate_warning_zone(model) {
        eprintln!(
            "WARNING: high temperature for rates (zone {}, logT = {:.6} >= {:.6}); rates have been truncated",
            zone + 1,
            log_t,
            model.controls.output.max_safe_logt_for_rates
        );
    }
    let report = model.controls.output.report_ierr;
    let res = do_net_inner(model, net_info, skip_jacobian);
    crate::controls::output::report_result_ierr(report, res)
}

fn do_net_inner(
    model: &mut StarModel,
    net_info: &NetGeneralInfo,
    skip_jacobian: bool,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    if nz == 0 || species == 0 {
        return Ok(());
    }
    if model.aux.eps_nuc_categories.len() != nz {
        model
            .aux
            .eps_nuc_categories
            .resize(nz, [0.0; NUM_CATEGORIES]);
    }

    let max_logt = model.controls.max_logt_for_net;
    let max_abar = model.controls.max_abar_for_burning;
    let eps_fac = model.controls.eps_nuc_factor;
    let dxdt_fac = model.controls.dxdt_nuc_factor;
    if eps_fac == 0.0 && dxdt_fac == 0.0 {
        // `star/private/net.f90:59-77`: zero all zones (including
        // `burn_avg_epsnuc` and `burn_num_iters` when `op_split_burn`) and
        // return early.
        model.eps_nuc[..nz].fill(0.0);
        model.d_epsnuc_dlnd[..nz].fill(0.0);
        model.d_epsnuc_dlnt[..nz].fill(0.0);
        model.d_epsnuc_dx[..nz * species].fill(0.0);
        model.aux.eps_nuc_categories[..nz].fill([0.0; NUM_CATEGORIES]);
        model.dxdt_nuc[..nz * species].fill(0.0);
        model.d_dxdt_nuc_dlnd[..nz * species].fill(0.0);
        model.d_dxdt_nuc_dlnt[..nz * species].fill(0.0);
        model.d_dxdt_nuc_dx[..nz * species * species].fill(0.0);
        model.eps_nuc_neu_total[..nz].fill(0.0);
        if model.controls.op_split_burn {
            if model.aux.burn_avg_epsnuc.len() >= nz {
                model.aux.burn_avg_epsnuc[..nz].fill(0.0);
            }
            if model.aux.burn_num_iters.len() >= nz {
                model.aux.burn_num_iters[..nz].fill(0);
            }
        }
        return Ok(());
    }

    let rate_factors = build_rate_factors(&model.job, net_info)?;
    let use_3a_fl87 = model.job.use_3a_fl87;
    let use_suzuki = model.job.use_suzuki_weak_rates;
    let weak_rate_factor = model.controls.weak_rate_factor;
    let max_abs_eps_nuc = model.controls.max_abs_eps_nuc;
    let other_screening = crate::micro::other_hooks::other_screening_for(model);
    let screening = crate::micro::other_hooks::screening(
        model.controls.screening_mode,
        other_screening.as_ref(),
    );
    let doing_split =
        model.aux.doing_struct_burn_mix && model.controls.op_split_burn;
    let split_min_t = model.controls.op_split_burn_min_t;

    let catalog = NuclideCatalog::builtin_ref();
    let aion: Vec<f64> = net_info
        .chem_id
        .iter()
        .map(|&cid| catalog.get_by_id(cid).map_or(1.0, |n| n.z_plus_n as f64))
        .collect();

    let t_slice = &model.t;
    let lnt_slice = &model.ln_t;
    let rho_slice = &model.rho;
    let lnd_slice = &model.lnd;
    let lnt_start_slice = &model.ln_t_start;
    let xa_slice = &model.xa;
    let abar_slice = &model.abar;
    let zbar_slice = &model.zbar;
    let z2bar_slice = &model.z2bar;
    let ye_slice = &model.ye;
    let eta_slice = &model.eta;
    let eos_dlnt_slice = &model.eos_d_dlnt;
    let eos_dlnd_slice = &model.eos_d_dlnd;

    let eps_nuc = &mut model.eps_nuc[..nz];
    let d_eps_dlnd = &mut model.d_epsnuc_dlnd[..nz];
    let d_eps_dlnt = &mut model.d_epsnuc_dlnt[..nz];
    let eps_neu = &mut model.eps_nuc_neu_total[..nz];
    let eps_cats = &mut model.aux.eps_nuc_categories[..nz];
    let d_eps_dx = &mut model.d_epsnuc_dx[..nz * species];
    let dxdt_nuc = &mut model.dxdt_nuc[..nz * species];
    let d_dxdt_dlnd = &mut model.d_dxdt_nuc_dlnd[..nz * species];
    let d_dxdt_dlnt = &mut model.d_dxdt_nuc_dlnt[..nz * species];
    let d_dxdt_dx = &mut model.d_dxdt_nuc_dx[..nz * species * species];

    // `star/private/net.f90:105-120`: one `do1_net` per cell.
    #[allow(clippy::too_many_arguments)]
    let cell = |k: usize,
                eps_k: &mut f64,
                deps_d_k: &mut f64,
                deps_t_k: &mut f64,
                neu_k: &mut f64,
                cats_k: &mut [f64; NUM_CATEGORIES],
                deps_x_k: &mut [f64],
                dxdt_k: &mut [f64],
                ddxdt_d_k: &mut [f64],
                ddxdt_t_k: &mut [f64],
                ddxdt_x_k: &mut [f64]|
     -> Result<(), StarError> {
        if doing_split {
            let t_start_k = lnt_start_slice
                .get(k)
                .copied()
                .map_or(t_slice[k], spyres_math::exp);
            if t_start_k >= split_min_t {
                return Ok(());
            }
        }

        if abar_slice[k] > max_abar {
            *eps_k = 0.0;
            *deps_d_k = 0.0;
            *deps_t_k = 0.0;
            *neu_k = 0.0;
            cats_k.fill(0.0);
            deps_x_k.fill(0.0);
            dxdt_k.fill(0.0);
            ddxdt_d_k.fill(0.0);
            ddxdt_t_k.fill(0.0);
            ddxdt_x_k.fill(0.0);
            return Ok(());
        }

        // `star/private/net.f90:185-193`: `log10_rho = lnd/ln10`,
        // `log10_T = lnT/ln10`, with `max_logT_for_net` clipping.
        let mut t_k = t_slice[k];
        let mut log_t = lnt_slice[k] / LN10;
        let clipped_t = max_logt > 0.0 && log_t > max_logt;
        if clipped_t {
            log_t = max_logt;
            t_k = exp10(log_t);
        }

        let rho_k = rho_slice[k];
        let log_rho = lnd_slice[k] / LN10;
        let xa_k = &xa_slice[k * species..(k + 1) * species];

        let mut stack_dydt = [[Quad::ZERO; NUM_RVS]; 128];
        let mut heap_dydt = Vec::new();
        let dydt: &mut [[Quad; NUM_RVS]] = if species <= 128 {
            &mut stack_dydt[..species]
        } else {
            heap_dydt.resize(species, [Quad::ZERO; NUM_RVS]);
            &mut heap_dydt[..]
        };

        with_thread_local_work(net_info, |w| {
            let (raw_eps, raw_deps_dt, raw_deps_drho, raw_neu) =
                eval_net_with_work(
                    net_info,
                    w,
                    dydt,
                    skip_jacobian,
                    xa_k,
                    t_k,
                    log_t,
                    rho_k,
                    log_rho,
                    abar_slice[k],
                    zbar_slice[k],
                    z2bar_slice[k],
                    ye_slice[k],
                    eta_slice[k],
                    eos_dlnt_slice[k][I_ETA],
                    eos_dlnd_slice[k][I_ETA],
                    &rate_factors,
                    weak_rate_factor,
                    screening,
                    use_3a_fl87,
                    use_suzuki,
                )
                .map_err(|e| {
                    StarError::MicrophysicsError(format!(
                        "do_net failed at zone {k}: {e}"
                    ))
                })?;

            if is_bad(raw_eps) {
                return Err(StarError::MicrophysicsError(format!(
                    "do1_net: non-finite eps_nuc ({raw_eps}) at zone {k}"
                )));
            }

            // `star/private/net.f90:296-331`: clip T derivatives,
            // clamp `|eps_nuc| <= max_abs_eps_nuc` (zeroing partials),
            // and renormalize `eps_nuc_categories` before `eps_nuc_factor`.
            let mut eps_val = raw_eps;
            let mut deps_drho = raw_deps_drho;
            let mut deps_dt = if clipped_t { 0.0 } else { raw_deps_dt };
            let clamped_eps = eps_val.abs() > max_abs_eps_nuc;
            if clamped_eps {
                eps_val = max_abs_eps_nuc.copysign(eps_val);
                deps_drho = 0.0;
                deps_dt = 0.0;
            }

            *eps_k = eps_val * eps_fac;
            *deps_d_k = deps_drho * rho_k * eps_fac;
            *deps_t_k = deps_dt * t_k * eps_fac;
            // `star/private/net.f90:255,365-372`: `eps_nuc_neu_total`
            // is not multiplied by `eps_nuc_factor`.
            *neu_k = raw_neu;

            match w.outputs() {
                NetWorkOutputs::DirectCgs {
                    eps_nuc_categories,
                    d_eps_nuc_dx,
                    dxdt,
                    d_dxdt_dt,
                    d_dxdt_drho,
                    d_dxdt_dx,
                } => {
                    *cats_k = scale_eps_nuc_categories(
                        eps_nuc_categories,
                        eps_val,
                        eps_fac,
                        true,
                    );
                    for i in 0..species {
                        let mut dxdt_i = dxdt[i];
                        if dxdt_fac != 1.0 {
                            dxdt_i *= dxdt_fac;
                        }
                        dxdt_k[i] = dxdt_i;
                    }
                    if skip_jacobian {
                        deps_x_k.fill(0.0);
                        ddxdt_d_k.fill(0.0);
                        ddxdt_t_k.fill(0.0);
                        ddxdt_x_k.fill(0.0);
                    } else {
                        for i in 0..species {
                            deps_x_k[i] = if clamped_eps {
                                0.0
                            } else if eps_fac != 1.0 {
                                d_eps_nuc_dx[i] * eps_fac
                            } else {
                                d_eps_nuc_dx[i]
                            };
                            let mut d_rho = d_dxdt_drho[i];
                            if dxdt_fac != 1.0 {
                                d_rho *= dxdt_fac;
                            }
                            ddxdt_d_k[i] = d_rho * rho_k;
                            ddxdt_t_k[i] = if clipped_t {
                                0.0
                            } else {
                                let mut d_t = d_dxdt_dt[i];
                                if dxdt_fac != 1.0 {
                                    d_t *= dxdt_fac;
                                }
                                d_t * t_k
                            };
                            let row_off = i * species;
                            for j in 0..species {
                                let mut jac = d_dxdt_dx[row_off + j];
                                if dxdt_fac != 1.0 {
                                    jac *= dxdt_fac;
                                }
                                ddxdt_x_k[row_off + j] = jac;
                            }
                        }
                    }
                }
                NetWorkOutputs::Molar {
                    eps_nuc_categories_mev,
                    d_eps_nuc_dy,
                    d_dydt_dy,
                    ..
                } => {
                    *cats_k = scale_eps_nuc_categories(
                        eps_nuc_categories_mev,
                        eps_val,
                        eps_fac,
                        false,
                    );
                    for i in 0..species {
                        let mut dxdt_i = (Quad::from_f64(aion[i])
                            * dydt[i][0])
                            .to_f64();
                        if dxdt_fac != 1.0 {
                            dxdt_i *= dxdt_fac;
                        }
                        dxdt_k[i] = dxdt_i;
                    }
                    if skip_jacobian {
                        deps_x_k.fill(0.0);
                        ddxdt_d_k.fill(0.0);
                        ddxdt_t_k.fill(0.0);
                        ddxdt_x_k.fill(0.0);
                    } else {
                        for i in 0..species {
                            let a_i = aion[i];
                            deps_x_k[i] = if clamped_eps {
                                0.0
                            } else {
                                let mut val =
                                    QCONV * d_eps_nuc_dy[i] / a_i;
                                if eps_fac != 1.0 {
                                    val *= eps_fac;
                                }
                                val
                            };
                            let mut d_rho = (Quad::from_f64(a_i)
                                * dydt[i][2])
                                .to_f64();
                            if dxdt_fac != 1.0 {
                                d_rho *= dxdt_fac;
                            }
                            ddxdt_d_k[i] = d_rho * rho_k;
                            ddxdt_t_k[i] = if clipped_t {
                                0.0
                            } else {
                                let mut d_t = (Quad::from_f64(a_i)
                                    * dydt[i][1])
                                    .to_f64();
                                if dxdt_fac != 1.0 {
                                    d_t *= dxdt_fac;
                                }
                                d_t * t_k
                            };
                            let row_off = i * species;
                            for j in 0..species {
                                let mut jac = d_dydt_dy[row_off + j]
                                    * a_i
                                    / aion[j];
                                if dxdt_fac != 1.0 {
                                    jac *= dxdt_fac;
                                }
                                ddxdt_x_k[row_off + j] = jac;
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    };

    // A screening hook that must not be called concurrently
    // (`parallel_safe`) is evaluated cell by cell on this thread; cells are
    // independent, so the results are the same.
    if other_screening.as_ref().is_some_and(|h| !h.0.parallel_safe()) {
        let s2 = species * species;
        for k in 0..nz {
            cell(
                k,
                &mut eps_nuc[k],
                &mut d_eps_dlnd[k],
                &mut d_eps_dlnt[k],
                &mut eps_neu[k],
                &mut eps_cats[k],
                &mut d_eps_dx[k * species..(k + 1) * species],
                &mut dxdt_nuc[k * species..(k + 1) * species],
                &mut d_dxdt_dlnd[k * species..(k + 1) * species],
                &mut d_dxdt_dlnt[k * species..(k + 1) * species],
                &mut d_dxdt_dx[k * s2..(k + 1) * s2],
            )?;
        }
        return Ok(());
    }

    (
        eps_nuc.par_iter_mut(),
        d_eps_dlnd.par_iter_mut(),
        d_eps_dlnt.par_iter_mut(),
        eps_neu.par_iter_mut(),
        eps_cats.par_iter_mut(),
        d_eps_dx.par_chunks_mut(species),
        dxdt_nuc.par_chunks_mut(species),
        d_dxdt_dlnd.par_chunks_mut(species),
        d_dxdt_dlnt.par_chunks_mut(species),
        d_dxdt_dx.par_chunks_mut(species * species),
    )
        .into_par_iter()
        .enumerate()
        .try_for_each(|(k, (a, b, c, d, e, f, g, h, i, j))| {
            cell(k, a, b, c, d, e, f, g, h, i, j)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::controls::{StarControls, StarJobControls};
    use crate::micro::micro::{do_eos, resolve_model_net, set_basic_vars};
    use spyres_eos::EosConfig;

    fn assert_eval_zone_eps_nuc_categories_matches_do_net(
        net_name: &str,
        log10_rho: f64,
        log10_t: f64,
        abundances: &[(&str, f64)],
    ) -> [f64; NUM_CATEGORIES] {
        let g = NetGeneralInfo::from_name(net_name).expect("load network");
        let cat = NuclideCatalog::builtin_ref();
        let job = StarJobControls {
            net_name: String::from(net_name),
            ..Default::default()
        };
        let ctrls = StarControls {
            initial_z: 0.02,
            zbase: 0.02,
            ..Default::default()
        };
        let mut model = StarModel::new(1, g.chem_id.clone(), job, ctrls);
        model.eos_config = EosConfig::default();
        model.lnd[0] = log10_rho * LN10;
        model.ln_t[0] = log10_t * LN10;
        model.ln_r[0] = 20.0;
        model.dq[0] = 1.0;
        model.mstar = 1.988_409_870_698_051e33;
        model.xmstar = model.mstar;
        model.dm[0] = model.mstar;
        model.xa.fill(1.0e-20);
        for &(iso, val) in abundances {
            let p = g
                .chem_id
                .iter()
                .position(|&c| cat.get_by_id(c).is_some_and(|n| n.name == iso))
                .unwrap_or_else(|| panic!("{iso} in {net_name}"));
            model.xa[p] = val;
        }
        let s: f64 = model.xa.iter().sum();
        for v in &mut model.xa {
            *v /= s;
        }
        set_basic_vars(&mut model).expect("set_basic_vars");
        do_eos(&mut model).expect("do_eos");
        let net_info = resolve_model_net(&model).expect("resolve_model_net");
        do_net(&mut model, &net_info, false).expect("do_net");
        let rf = build_rate_factors(&model.job, &net_info).expect("rf");
        let zone_cats = eval_zone_eps_nuc_categories(
            &net_info,
            0,
            &model.xa,
            model.t[0],
            model.ln_t[0] / LN10,
            model.rho[0],
            model.lnd[0] / LN10,
            model.abar[0],
            model.zbar[0],
            model.z2bar[0],
            model.ye[0],
            model.eta[0],
            model.eos_d_dlnt[0][I_ETA],
            model.eos_d_dlnd[0][I_ETA],
            &rf,
            model.controls.weak_rate_factor,
            model.controls.screening_mode,
            model.job.use_3a_fl87,
            model.job.use_suzuki_weak_rates,
            model.controls.max_logt_for_net,
            model.controls.max_abar_for_burning,
            model.controls.eps_nuc_factor,
            model.controls.dxdt_nuc_factor,
            model.controls.max_abs_eps_nuc,
        )
        .expect("eval_zone_eps_nuc_categories");
        for c in 0..NUM_CATEGORIES {
            assert_eq!(
                zone_cats[c].to_bits(),
                model.aux.eps_nuc_categories[0][c].to_bits(),
                "{net_name} cat {c} mismatch between do_net and eval_zone"
            );
        }
        zone_cats
    }

    #[test]
    fn test_eval_zone_eps_nuc_categories_matches_do_net_approx21() {
        let cats = assert_eval_zone_eps_nuc_categories_matches_do_net(
            "approx21.net",
            7.6,
            8.95,
            &[("he4", 0.08), ("c12", 0.42), ("o16", 0.45), ("ni56", 0.05)],
        );
        assert!(cats.iter().any(|&v| v != 0.0));
    }

    /// Paired REACLIB networks (`mesa_80.net`, `star/split_burn_big_net`)
    /// populate `eps_nuc_categories` only when `eval_net_with_work` runs with
    /// `just_dxdt = false`, matching `star/private/net.f90:245-246` (Refs #626).
    #[test]
    fn test_eval_zone_eps_nuc_categories_matches_do_net_mesa_80() {
        let cats = assert_eval_zone_eps_nuc_categories_matches_do_net(
            "mesa_80.net",
            6.5,
            9.05,
            &[
                ("h1", 0.02),
                ("he4", 0.18),
                ("c12", 0.35),
                ("o16", 0.35),
                ("ne20", 0.10),
            ],
        );
        assert!(
            cats.iter().any(|&v| v != 0.0),
            "mesa_80.net must produce non-zero nuclear energy categories"
        );
    }
}
