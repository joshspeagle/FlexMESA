// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled orbital angular-momentum derivatives (`do_jdot_{mb,gr,ml,missing_wind,ls}`)
//! (`binary/private/binary_jdot.f90:33-328`).

use spyres_const::RSUN;
use spyres_star::{cached_photosphere_info, StarError, StarModel};

use crate::inlist::controls::BinaryInlistControls;
use crate::physics::jdot_tides::{
    check_jdot_mb_conditions, eval_jdot_gr, eval_jdot_ls_with_am_removed,
    eval_jdot_mb_with_scale_mass, eval_jdot_missing_wind, eval_jdot_ml,
};

/// Returns photospheric radius `b% r(i) = Rsun * s% photosphere_r` in cm
/// (`binary/private/binary_evolve.f90:92,97,286,291`).
#[inline]
pub(crate) fn star_photosphere_radius_cm(
    star: &StarModel,
) -> Result<f64, StarError> {
    Ok(RSUN * cached_photosphere_info(star)?.r_rsun)
}

/// Component-by-component breakdown of the orbital torque $\dot{J}_{\mathrm{orb}}$
/// ($\mathrm{g\,cm^2\,s^{-2}}$) in `get_jdot` (`binary_jdot.f90:33-93`).
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct JdotBreakdown {
    /// Magnetic-braking torque $\dot{J}_{\mathrm{mb}}$.
    pub jdot_mb: f64,
    /// Gravitational-wave torque $\dot{J}_{\mathrm{gr}}$.
    pub jdot_gr: f64,
    /// Non-conservative mass-loss torque $\dot{J}_{\mathrm{ml}}$.
    pub jdot_ml: f64,
    /// Missing accretor wind spin torque $\dot{J}_{\mathrm{missing\_wind}}$.
    pub jdot_missing_wind: f64,
    /// Extra user hook torque $\dot{J}_{\mathrm{extra}}$.
    pub jdot_extra: f64,
    /// Spin-orbit tidal coupling torque $\dot{J}_{\mathrm{ls}}$ (unscaled by `jdot_multiplier`).
    pub jdot_ls: f64,
    /// Combined orbital torque $(\dot{J}_{\mathrm{mb}} + \dot{J}_{\mathrm{gr}} + \dot{J}_{\mathrm{ml}} + \dot{J}_{\mathrm{missing\_wind}} + \dot{J}_{\mathrm{extra}})\,\mu_J + \dot{J}_{\mathrm{ls}}$.
    pub jdot_total: f64,
}

/// Integrates total stellar spin angular momentum $S_* = \sum_{k=0}^{\mathrm{nz}-1} \overline{\Delta m}_k j_{\mathrm{rot},k}$
/// ($\mathrm{g\,cm^2\,s^{-1}}$).
#[must_use]
pub fn eval_star_spin_j(star: &StarModel) -> f64 {
    if !star.controls.rotation_flag || star.nz == 0 {
        return 0.0;
    }
    (0..star.nz)
        .map(|k| {
            let dm_k = star.dm_bar.get(k).copied().unwrap_or(star.dm[k]);
            let j_k = star.j_rot.get(k).copied().unwrap_or(0.0);
            dm_k * j_k
        })
        .sum()
}

/// `s% total_angular_momentum_old` of a component star in
/// $\mathrm{g\,cm^2\,s^{-1}}$, which `default_jdot_ls` subtracts the current
/// spin from (`binary/private/binary_jdot.f90:152-163`). `new_generation`
/// stores it (`star/private/evolve_support.f90:93`) from the
/// `total_angular_momentum` of `set_start_of_step_info(s, 'before do_mesh')`,
/// on the mesh before the remesh (`star/private/evolve.f90:1773, 1884`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `star_evolve_step_part1` has not
/// stored it yet.
pub(crate) fn total_angular_momentum_old(
    star: &StarModel,
) -> Result<f64, StarError> {
    star.aux
        .step_hist
        .total_angular_momentum_old
        .ok_or_else(|| {
            StarError::InvalidInput(String::from(
            "total_angular_momentum_old read before new_generation stored it \
             (star/private/evolve_support.f90:93)",
        ))
        })
}

/// Evaluates all gated orbital $\dot{J}$ terms matching `get_jdot` in
/// `binary/private/binary_jdot.f90:33-328`.
///
/// # Errors
/// Returns [`StarError`] if a stellar component's [`StarModel::photosphere`]
/// cache is empty when magnetic braking reads `b% r`.
#[allow(clippy::too_many_arguments)]
pub fn eval_gated_jdot(
    ctrl: &BinaryInlistControls,
    donor: &StarModel,
    accretor_star: Option<&StarModel>,
    donor_i: usize,
    m_donor: f64,
    m_accretor: f64,
    rl_donor: f64,
    rl_accretor: f64,
    separation: f64,
    period: f64,
    eccentricity: f64,
    j_orb: f64,
    mtransfer_rate: f64,
    mdot_sys_tr_donor: f64,
    mdot_sys_wind_donor: f64,
    mdot_sys_tr_accretor: f64,
    mdot_sys_wind_accretor: f64,
    mdot_sys_cct: f64,
    s_pre_donor: f64,
    s_post_donor: f64,
    j_surf_pre_donor: f64,
    s_pre_accretor: f64,
    s_post_accretor: f64,
    j_surf_pre_accretor: f64,
    dt: f64,
    jdot_extra: f64,
    using_jdot_mb: &mut [bool; 2],
) -> Result<JdotBreakdown, StarError> {
    let old_mb = *using_jdot_mb;
    let mut cf = ctrl.max_change_factor;
    let am_rem_d = if donor.mstar_dot < 0.0 {
        (-donor.mstar_dot * dt).max(0.0) * j_surf_pre_donor
    } else {
        0.0
    };
    let am_rem_a = accretor_star.map_or(0.0, |acc| {
        if acc.mstar_dot < 0.0 {
            (-acc.mstar_dot * dt).max(0.0) * j_surf_pre_accretor
        } else {
            0.0
        }
    });
    eval_gated_jdot_step(
        ctrl,
        false,
        donor,
        accretor_star,
        donor_i,
        m_donor,
        m_accretor,
        rl_donor,
        rl_accretor,
        separation,
        period,
        eccentricity,
        j_orb,
        mtransfer_rate,
        mdot_sys_tr_donor,
        mdot_sys_wind_donor,
        mdot_sys_tr_accretor,
        mdot_sys_wind_accretor,
        mdot_sys_cct,
        s_pre_donor,
        s_post_donor,
        am_rem_d,
        s_pre_accretor,
        s_post_accretor,
        am_rem_a,
        dt,
        jdot_extra,
        old_mb,
        using_jdot_mb,
        &mut cf,
    )
}

/// Evaluates all gated orbital $\dot{J}$ terms in `get_jdot`
/// (`binary/private/binary_jdot.f90:33-328`) during a coupled binary step,
/// honoring `doing_first_model_of_run` (`jdot_ls == 0`), post-step `j_rot[0]`
/// in `default_jdot_missing_wind`, and resetting `change_factor` to
/// `max_change_factor` when magnetic braking switches off (`binary_jdot.f90:289,319`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_gated_jdot_step(
    ctrl: &BinaryInlistControls,
    doing_first_model_of_run: bool,
    donor: &StarModel,
    accretor_star: Option<&StarModel>,
    donor_i: usize,
    m_donor: f64,
    m_accretor: f64,
    rl_donor: f64,
    rl_accretor: f64,
    separation: f64,
    period: f64,
    eccentricity: f64,
    j_orb: f64,
    mtransfer_rate: f64,
    mdot_sys_tr_donor: f64,
    mdot_sys_wind_donor: f64,
    mdot_sys_tr_accretor: f64,
    mdot_sys_wind_accretor: f64,
    mdot_sys_cct: f64,
    s_pre_donor: f64,
    s_post_donor: f64,
    am_removed_donor: f64,
    s_pre_accretor: f64,
    s_post_accretor: f64,
    am_removed_accretor: f64,
    dt: f64,
    jdot_extra: f64,
    using_jdot_mb_old: [bool; 2],
    using_jdot_mb: &mut [bool; 2],
    change_factor: &mut f64,
) -> Result<JdotBreakdown, StarError> {
    let d_slot = (donor_i.saturating_sub(1)).min(1);
    let a_slot = 1 - d_slot;
    let point_mass_i = if accretor_star.is_some() {
        0
    } else if donor_i == 1 {
        2
    } else {
        1
    };
    let jdot_gr = if ctrl.do_jdot_gr {
        eval_jdot_gr(m_donor, m_accretor, separation, j_orb)
    } else {
        0.0
    };
    let jdot_ml = if ctrl.do_jdot_ml {
        eval_jdot_ml(
            m_donor,
            m_accretor,
            separation,
            period,
            eccentricity,
            mdot_sys_tr_donor,
            mdot_sys_wind_donor,
            mdot_sys_tr_accretor,
            mdot_sys_wind_accretor,
            mdot_sys_cct,
            ctrl.mass_transfer_gamma,
        )
    } else {
        0.0
    };
    let jdot_ls = if ctrl.do_jdot_ls {
        eval_jdot_ls_with_am_removed(
            doing_first_model_of_run,
            point_mass_i,
            false,
            s_pre_donor,
            s_post_donor,
            donor.mstar_dot,
            am_removed_donor,
            mdot_sys_wind_donor,
            s_pre_accretor,
            s_post_accretor,
            accretor_star.map_or(0.0, |acc| acc.mstar_dot),
            am_removed_accretor,
            dt,
        )
    } else {
        0.0
    };
    let fixed_xfer = 1.0
        - ctrl.mass_transfer_alpha
        - ctrl.mass_transfer_beta
        - ctrl.mass_transfer_delta;
    let jdot_missing_wind = if ctrl.do_jdot_missing_wind {
        accretor_star.map_or(0.0, |acc| {
            let j_surf_post_acc = acc.j_rot.first().copied().unwrap_or(0.0);
            eval_jdot_missing_wind(
                false,
                acc.mstar_dot,
                mtransfer_rate,
                fixed_xfer,
                mdot_sys_wind_accretor,
                j_surf_post_acc,
            )
        })
    } else {
        0.0
    };
    let jdot_mb = if ctrl.do_jdot_mb {
        let (use_d, qconv_d) =
            check_jdot_mb_conditions(donor, ctrl, using_jdot_mb_old[d_slot]);
        let mut mb = if use_d {
            using_jdot_mb[d_slot] = true;
            eval_jdot_mb_with_scale_mass(
                m_donor,
                star_photosphere_radius_cm(donor)?,
                rl_donor,
                period,
                ctrl.magnetic_braking_gamma,
                qconv_d,
                ctrl.jdot_mb_scale_for_low_qconv_env,
                ctrl.jdot_mb_mass_frac_for_scale,
            )
        } else {
            if using_jdot_mb_old[d_slot] {
                *change_factor = ctrl.max_change_factor;
            }
            using_jdot_mb[d_slot] = false;
            0.0
        };
        if ctrl.include_accretor_mb {
            if let Some(acc) = accretor_star {
                let (use_a, qconv_a) = check_jdot_mb_conditions(
                    acc,
                    ctrl,
                    using_jdot_mb_old[a_slot],
                );
                if use_a {
                    using_jdot_mb[a_slot] = true;
                    mb += eval_jdot_mb_with_scale_mass(
                        m_accretor,
                        star_photosphere_radius_cm(acc)?,
                        rl_accretor,
                        period,
                        ctrl.magnetic_braking_gamma,
                        qconv_a,
                        ctrl.jdot_mb_scale_for_low_qconv_env,
                        ctrl.jdot_mb_mass_frac_for_scale,
                    );
                } else {
                    if using_jdot_mb_old[a_slot] {
                        *change_factor = ctrl.max_change_factor;
                    }
                    using_jdot_mb[a_slot] = false;
                }
            }
        }
        mb
    } else {
        0.0
    };
    let jdot_total =
        (jdot_mb + jdot_gr + jdot_ml + jdot_missing_wind + jdot_extra)
            * ctrl.jdot_multiplier
            + jdot_ls;
    Ok(JdotBreakdown {
        jdot_mb,
        jdot_gr,
        jdot_ml,
        jdot_missing_wind,
        jdot_extra,
        jdot_ls,
        jdot_total,
    })
}
