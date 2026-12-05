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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::edot::eval_coupled_edot_breakdown;
    use crate::system::tides::{
        apply_tidal_spin_sync_step, eval_convective_envelope_mass_and_size,
        eval_star_r_gyr_sq, BinarySpinOrbitTorqueHook,
    };
    use spyres_const::{MSUN, PI, SECDAY};
    use spyres_math::{pow, pow2};
    use spyres_star::{
        eval_photosphere_info, load_zams_model, BinaryOtherTorqueHook,
        StarControls, StarJobControls,
    };
    use std::sync::atomic::AtomicU64;
    use std::sync::Arc;

    /// `default_jdot_ls` reads `total_angular_momentum_old`
    /// (`binary/private/binary_jdot.f90:152-163`), the value `new_generation`
    /// stores (`star/private/evolve_support.f90:93`), not the spin of the
    /// remeshed model; before it is stored the read is an error.
    #[test]
    fn test_total_angular_momentum_old_reads_stored_value_not_current_spin() {
        let mut star = spyres_star::load_zams_model(
            spyres_star::StarControls {
                initial_mass: 1.0,
                initial_z: 0.02,
                zbase: 0.02,
                rotation_flag: true,
                ..spyres_star::StarControls::default()
            },
            spyres_star::StarJobControls::default(),
        )
        .expect("1M ZAMS");
        star.aux.step_hist.total_angular_momentum_old = None;
        assert!(total_angular_momentum_old(&star).is_err());
        star.omega.fill(1.0e-5);
        spyres_star::hydro::rotation::use_xh_to_update_i_rot_and_j_rot(
            &mut star,
        );
        let stored = 0.5 * eval_star_spin_j(&star);
        star.aux.step_hist.total_angular_momentum_old = Some(stored);
        assert_eq!(
            total_angular_momentum_old(&star).expect("stored").to_bits(),
            stored.to_bits()
        );
    }

    /// `qratio = b% m(b% a_i)/b% m(b% d_i)` and `1d0/qratio` for the accretor
    /// (`binary/private/binary_tides.f90:66-72, 406-414`,
    /// `binary/private/binary_edot.f90:160-168`), to the bit, on masses where
    /// `1/(m_a/m_d)` and `m_d/m_a` round differently.
    #[test]
    fn test_upstream_tidal_qratio_inverts_donor_ratio_for_accretor() {
        let mut found = false;
        for i in 1..400 {
            let m_d = MSUN * (20.0 + 0.137 * f64::from(i));
            let m_a = MSUN * (17.0 + 0.071 * f64::from(i));
            let q = m_a / m_d;
            assert_eq!(
                crate::physics::jdot_tides::upstream_tidal_qratio(
                    m_d, m_a, true
                )
                .to_bits(),
                q.to_bits()
            );
            let q_acc = crate::physics::jdot_tides::upstream_tidal_qratio(
                m_d, m_a, false,
            );
            assert_eq!(q_acc.to_bits(), (1.0 / q).to_bits());
            found |= q_acc.to_bits() != (m_d / m_a).to_bits();
        }
        assert!(found, "no mass pair where the two forms differ");
        // `edot_tidal_Hut` with that `qratio`: eq. (10) of Hut (1981) times
        // `k/T` and the omega terms (`binary_edot.f90:170-180`).
        let (kt, q, r, a, e, om, p, ft) =
            (1.3e-7, 0.81, 2.0e11, 3.0e12, 0.2, 1.0e-6, 4.0e5, 1.0);
        let one_m_e2 = 1.0 - pow2(e);
        let want = (-27.0
            * q
            * (1.0 + q)
            * spyres_math::pow8(r / a)
            * e
            * pow(one_m_e2, -6.5)
            * ft)
            * kt
            * (crate::physics::jdot_tides::hut_f3(e)
                - 11.0 / 18.0 * om / (2.0 * PI / p)
                    * crate::physics::jdot_tides::hut_f4(e)
                    * pow(one_m_e2, 1.5));
        let got = crate::physics::jdot_tides::eval_edot_tidal_hut_q(
            kt, q, r, a, e, om, p, ft,
        );
        assert_eq!(got.to_bits(), want.to_bits());
    }

    /// `binarydata_init` ends with `binary_finish_step`, which stores
    /// `rl_relative_gap_old` before the initial orbit sync
    /// (`binary/private/binary_evolve.f90:185, 529-534`,
    /// `run_binary_support.f90:299-339`): the first step's old gaps are the
    /// gaps of the stars as given, not of the synchronized stars.
    #[test]
    fn test_init_rl_relative_gap_old_uses_radii_before_initial_orbit_sync() {
        let d = crate::system::tides::tests::rotating_zams_star(2.0, 0.0);
        let a = crate::system::tides::tests::rotating_zams_star(1.5, 0.0);
        let bctrl = crate::inlist::controls::BinaryInlistControls {
            evolve_both_stars: true,
            m1_msun: 2.0,
            m2_msun: 1.5,
            initial_period_in_days: 2.0,
            terminate_if_initial_overflow: false,
            do_initial_orbit_sync_1: true,
            do_initial_orbit_sync_2: true,
            ..crate::inlist::controls::BinaryInlistControls::default()
        };
        let (m_d, m_a) = (d.mstar, a.mstar);
        let period = 2.0 * SECDAY;
        let sep =
            crate::physics::orbit::separation_from_period(m_d, m_a, period);
        let want = crate::system::system::compute_rl_and_gaps(
            m_d,
            m_a,
            star_photosphere_radius_cm(&d).expect("d r_phot"),
            star_photosphere_radius_cm(&a).expect("a r_phot"),
            sep,
            0.0,
        )
        .1;
        let bin = crate::system::system::BinarySystem::from_controls_two_stars(
            d, a, bctrl,
        )
        .expect("two-star binary");
        assert_eq!(
            [
                bin.init_rl_relative_gap_old[0].to_bits(),
                bin.init_rl_relative_gap_old[1].to_bits()
            ],
            [want[0].to_bits(), want[1].to_bits()]
        );
        // The sync moves the radii, so the gaps after it differ.
        assert_ne!(
            bin.rl_relative_gap[0].to_bits(),
            bin.init_rl_relative_gap_old[0].to_bits()
        );
    }

    /// Upstream's binary photo writes `rl_relative_gap_old` and `env_old`
    /// (`binary/private/binary_photos.f90:94-95, 103-104`); the first-step
    /// value SPYRES keeps for it, `init_rl_relative_gap_old`, survives a
    /// checkpoint round trip to the bit.
    #[test]
    fn test_init_rl_relative_gap_old_survives_checkpoint_round_trip() {
        let mut donor = load_zams_model(
            StarControls {
                initial_mass: 1.5,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("ZAMS donor");
        spyres_star::io::report::set_phot_info(&mut donor);
        let bctrl = crate::inlist::controls::BinaryInlistControls {
            m1_msun: 1.5,
            m2_msun: 1.4,
            initial_period_in_days: 3.0,
            terminate_if_initial_overflow: false,
            ..crate::inlist::controls::BinaryInlistControls::default()
        };
        let mut bin =
            crate::system::system::BinarySystem::from_controls_point_mass(
                donor, bctrl,
            )
            .expect("point-mass binary");
        bin.init_rl_relative_gap_old = [-0.123_456_789, 0.987_654_321];
        let bytes = bin.to_checkpoint_bytes().expect("encode");
        let back =
            crate::system::system::BinarySystem::from_checkpoint_bytes(&bytes)
                .expect("decode");
        assert_eq!(
            back.init_rl_relative_gap_old.map(f64::to_bits),
            bin.init_rl_relative_gap_old.map(f64::to_bits)
        );
    }

    /// `set_donor_star` reads `rl_relative_gap_old` (`binary_evolve.f90:218-237`,
    /// called before each step at `run_binary_support.f90:409`): before the
    /// first step that is the pre-orbit-sync value `binarydata_init` stored,
    /// afterwards the previous step's `rl_relative_gap`. A swap exchanges it
    /// with the stars.
    #[test]
    fn test_donor_switch_reads_pre_sync_gap_old_on_first_step_only() {
        let make = || {
            let d = crate::system::tides::tests::rotating_zams_star(2.0, 0.0);
            let a = crate::system::tides::tests::rotating_zams_star(1.5, 0.0);
            let bctrl = crate::inlist::controls::BinaryInlistControls {
                evolve_both_stars: true,
                m1_msun: 2.0,
                m2_msun: 1.5,
                initial_period_in_days: 5.0,
                terminate_if_initial_overflow: false,
                mdot_scheme: String::from("roche_lobe"),
                ..crate::inlist::controls::BinaryInlistControls::default()
            };
            let mut bin =
                crate::system::system::BinarySystem::from_controls_two_stars(
                    d, a, bctrl,
                )
                .expect("two-star binary");
            bin.ignore_rlof_flag = false;
            bin.controls.keep_donor_fixed = false;
            bin.mtransfer_rate = 0.0;
            // Current gaps say keep the donor; the stored pre-sync gaps say
            // the accretor is closer to its Roche lobe.
            bin.rl_relative_gap = [-0.2, -0.5];
            bin.init_rl_relative_gap_old = [-0.5, -0.2];
            bin
        };
        let mut first = make();
        let donor_before = first.donor_i;
        first.maybe_switch_donor_at_step_start().expect("switch");
        assert_ne!(
            first.donor_i, donor_before,
            "first step reads the pre-sync gaps"
        );
        assert_eq!(
            first.init_rl_relative_gap_old,
            [-0.2, -0.5],
            "swapped with the stars"
        );

        let mut resumed_first = make();
        resumed_first.model_number = 5;
        resumed_first.doing_first_model_of_run = true;
        let donor_before = resumed_first.donor_i;
        resumed_first
            .maybe_switch_donor_at_step_start()
            .expect("switch");
        assert_ne!(
            resumed_first.donor_i, donor_before,
            "resumed run first step still reads init_rl_relative_gap_old"
        );

        let mut later = make();
        later.model_number = 1;
        later.doing_first_model_of_run = false;
        let donor_before = later.donor_i;
        later.maybe_switch_donor_at_step_start().expect("switch");
        assert_eq!(
            later.donor_i, donor_before,
            "later steps read the stored gaps"
        );
    }

    fn call_jdot_for_phot_test(
        ctrl: &crate::inlist::controls::BinaryInlistControls,
        star: &StarModel,
        sep: f64,
        period: f64,
    ) -> Result<JdotBreakdown, StarError> {
        let mut using_mb = [true, false];
        eval_gated_jdot(
            ctrl,
            star,
            None,
            1,
            star.mstar,
            0.8 * MSUN,
            2.0 * RSUN,
            2.0 * RSUN,
            sep,
            period,
            0.0,
            1.0e52,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            SECDAY,
            0.0,
            &mut using_mb,
        )
    }

    #[test]
    fn test_jdot_and_edot_fail_loudly_when_photosphere_cache_is_empty() {
        let mut star =
            crate::system::tides::tests::rotating_zams_star(1.0, 1.0e-5);
        star.photosphere = None;
        let mut ctrl = crate::inlist::controls::BinaryInlistControls {
            do_jdot_mb: true,
            keep_mb_on: true,
            do_tidal_circ: true,
            circ_type_1: String::from("Hut_rad"),
            circ_type_2: String::from("Hut_rad"),
            m1_msun: 1.0,
            m2_msun: 0.8,
            initial_period_in_days: 2.0,
            terminate_if_initial_overflow: false,
            ..crate::inlist::controls::BinaryInlistControls::default()
        };
        let sep = 6.0 * RSUN;
        let period = 2.0 * SECDAY;
        assert!(matches!(
            star_photosphere_radius_cm(&star),
            Err(StarError::InvalidInput(_))
        ));
        assert!(matches!(
            eval_star_r_gyr_sq(&star),
            Err(StarError::InvalidInput(_))
        ));
        assert!(matches!(
            eval_convective_envelope_mass_and_size(&star),
            Err(StarError::InvalidInput(_))
        ));
        assert!(matches!(
            apply_tidal_spin_sync_step(
                &mut star,
                false,
                "Hut_rad",
                "Uniform",
                1.0,
                2.0,
                0.8 * MSUN,
                sep,
                period,
                0.0,
                SECDAY,
            ),
            Err(StarError::InvalidInput(_))
        ));
        let hook = BinarySpinOrbitTorqueHook {
            do_tidal_sync: true,
            doing_first_model_of_run: false,
            is_star_1: true,
            is_donor: true,
            model_twins_flag: false,
            separation: sep,
            period,
            eccentricity: 0.0,
            rlr: 2.0 * RSUN,
            m_star: star.mstar,
            m_companion: 0.8 * MSUN,
            r_phot: RSUN,
            omega_avg_surf: 1.0e-5,
            f_tid: 1.0,
            sync_type: String::from("Hut_rad"),
            sync_mode: String::from("Uniform"),
            tidal_reduction: 2.0,
            t_sync_cells: Arc::new([AtomicU64::new(0), AtomicU64::new(0)]),
        };
        assert!(matches!(
            hook.apply(&mut star),
            Err(StarError::InvalidInput(_))
        ));
        assert!(matches!(
            call_jdot_for_phot_test(&ctrl, &star, sep, period),
            Err(StarError::InvalidInput(_))
        ));
        assert!(matches!(
            eval_coupled_edot_breakdown(
                &ctrl,
                &star,
                None,
                1,
                star.mstar,
                0.8 * MSUN,
                sep,
                2.0 * SECDAY,
                0.2,
            ),
            Err(StarError::InvalidInput(_))
        ));
        ctrl.do_jdot_mb = false;
        assert!(matches!(
            crate::system::system::BinarySystem::from_controls_point_mass(
                star, ctrl
            ),
            Err(StarError::InvalidInput(_))
        ));
    }

    #[test]
    fn test_jdot_and_edot_read_cached_photosphere_ignoring_live_shifts() {
        let mut star =
            crate::system::tides::tests::rotating_zams_star(1.0, 1.0e-5);
        let cached = spyres_star::cached_photosphere_info(&star)
            .expect("cached photosphere");
        let ctrl = crate::inlist::controls::BinaryInlistControls {
            do_jdot_mb: true,
            keep_mb_on: true,
            do_jdot_gr: false,
            do_jdot_ml: false,
            do_jdot_ls: false,
            do_tidal_sync: false,
            do_tidal_circ: true,
            circ_type_1: String::from("Hut_rad"),
            circ_type_2: String::from("Hut_rad"),
            ..crate::inlist::controls::BinaryInlistControls::default()
        };
        let sep = 6.0 * RSUN;
        let period = 2.0 * SECDAY;
        let r_before = star_photosphere_radius_cm(&star).expect("r_phot");
        let rgyr_before = eval_star_r_gyr_sq(&star).expect("rgyr");
        let conv_before =
            eval_convective_envelope_mass_and_size(&star).expect("conv");
        let jdot_before =
            call_jdot_for_phot_test(&ctrl, &star, sep, period).expect("jdot");
        let edot_before = eval_coupled_edot_breakdown(
            &ctrl,
            &star,
            None,
            1,
            star.mstar,
            0.8 * MSUN,
            sep,
            period,
            0.2,
        )
        .expect("edot_before");
        let hook = BinarySpinOrbitTorqueHook {
            do_tidal_sync: true,
            doing_first_model_of_run: false,
            is_star_1: true,
            is_donor: true,
            model_twins_flag: false,
            separation: sep,
            period,
            eccentricity: 0.0,
            rlr: 2.0 * RSUN,
            m_star: star.mstar,
            m_companion: 0.8 * MSUN,
            r_phot: r_before,
            omega_avg_surf: 1.0e-5,
            f_tid: 1.0,
            sync_type: String::from("Hut_rad"),
            sync_mode: String::from("Uniform"),
            tidal_reduction: 2.0,
            t_sync_cells: Arc::new([AtomicU64::new(0), AtomicU64::new(0)]),
        };
        let mut star_hook_before = star.clone();
        hook.apply(&mut star_hook_before).expect("hook before");

        star.r[0] *= 2.0;
        star.lum[0] *= 16.0;
        let live = eval_photosphere_info(&star);
        assert_ne!(live.r_rsun.to_bits(), cached.r_rsun.to_bits());
        assert_ne!(live.l_lsun.to_bits(), cached.l_lsun.to_bits());

        assert_eq!(
            star_photosphere_radius_cm(&star)
                .expect("r_after")
                .to_bits(),
            r_before.to_bits()
        );
        assert_eq!(
            eval_star_r_gyr_sq(&star).expect("rgyr_after").to_bits(),
            rgyr_before.to_bits()
        );
        let conv_after =
            eval_convective_envelope_mass_and_size(&star).expect("conv_after");
        assert_eq!(conv_after.0.to_bits(), conv_before.0.to_bits());
        assert_eq!(conv_after.1.to_bits(), conv_before.1.to_bits());
        let jdot_after =
            call_jdot_for_phot_test(&ctrl, &star, sep, period).expect("jdot");
        assert_eq!(jdot_after.jdot_mb.to_bits(), jdot_before.jdot_mb.to_bits());
        let edot_after = eval_coupled_edot_breakdown(
            &ctrl,
            &star,
            None,
            1,
            star.mstar,
            0.8 * MSUN,
            sep,
            period,
            0.2,
        )
        .expect("edot_after");
        assert_eq!(
            edot_after.edot_tidal.to_bits(),
            edot_before.edot_tidal.to_bits()
        );
        let mut star_hook_after = star.clone();
        hook.apply(&mut star_hook_after).expect("hook after");
        assert_eq!(
            star_hook_after.aux.extra_jdot[0].to_bits(),
            star_hook_before.aux.extra_jdot[0].to_bits()
        );
    }
}
