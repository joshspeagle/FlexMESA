// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled RLOF/wind mass-transfer accounting (`adjust_mdots`), `.photo` +
//! orbital snapshot/redo state management, and single-star Henyey step wrapper
//! for [`crate::system::BinarySystem`].
//!
//! Corresponds to `binary/private/binary_mdot.f90:428-986`,
//! `binary/private/binary_wind.f90:33-170`, and
//! `binary/private/binary_evolve.f90:257-620`.

use std::cell::RefCell;

use flexmesa_const::{MSUN, RSUN, SECYER};
use flexmesa_star::inlist_runner::{DefaultStarExtras, StarExtras};
use flexmesa_star::winds::do_set_mdot_with_extras;
use flexmesa_star::{
    cached_photosphere_info, star_evolve_step, star_evolve_step_part1,
    star_evolve_step_part2, surface_avg_x_by_name, EvolveStepReport,
    PrimaryStateBuffer, StarError, StarModel, StarStepAttemptOutcome,
    StarStepPart1State,
};

use crate::edd_wind::{
    eval_accreted_material_j, eval_bondi_hoyle_wind_fraction,
    eval_point_mass_edd_and_retention,
    eval_tout_wind_enhancement_orbit_averaged,
};
use crate::extras::{BinaryExtras, DefaultBinaryExtras};
use crate::inlist::{
    ensure_no_unported_binary_driver_controls, BinaryInlistControls,
};
use crate::mdot::{
    eval_arras_mdot_thin, eval_kolb_mdot_eccentric_photosphere,
    eval_kolb_mdot_thick_photosphere, eval_ritter_mdot_eccentric,
};
use crate::system_jdot::{
    star_photosphere_radius_cm, EdotBreakdown, JdotBreakdown,
};

/// Per-step wind, RLOF, Eddington, and system mass-loss accounting (`adjust_mdots`
/// in `binary/private/binary_mdot.f90:506-660`, indexed `[donor_slot, accretor_slot]`).
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct CoupledMdotAccounting {
    /// Intrinsic stellar wind rates `[mdot_wind_donor, mdot_wind_accretor]` ($\le 0$, $\mathrm{g\,s^{-1}}$).
    pub mdot_wind_intrinsic: [f64; 2],
    /// Bondi-Hoyle wind transfer fractions `[f_wind_donor, f_wind_accretor]`.
    pub wind_xfer_fraction: [f64; 2],
    /// Transferred wind rates `[mdot_wind_tr_donor, mdot_wind_tr_accretor]` ($\le 0$, $\mathrm{g\,s^{-1}}$).
    pub mdot_wind_transfer: [f64; 2],
    /// Escaping wind rates `[mdot_sys_wind_donor, mdot_sys_wind_accretor]` ($\le 0$, $\mathrm{g\,s^{-1}}$).
    pub mdot_system_wind: [f64; 2],
    /// Isotropic RLOF/Eddington/radiation ejection `[mdot_sys_tr_donor, mdot_sys_tr_accretor]` ($\le 0$, $\mathrm{g\,s^{-1}}$).
    pub mdot_system_transfer: [f64; 2],
    /// Circumbinary coplanar toroid mass-loss rate `mdot_system_cct` ($\le 0$, $\mathrm{g\,s^{-1}}$).
    pub mdot_system_cct: f64,
    /// Net stellar/point-mass rates `[mstar_dot_donor, mstar_dot_accretor]` ($\mathrm{g\,s^{-1}}$).
    pub component_mdot: [f64; 2],
    /// Retained RLOF + wind accretion rate on companion ($\ge 0$, $\mathrm{g\,s^{-1}}$).
    pub retained_accretion_rate: f64,
    /// Specific angular momentum of accreted material $j_{\mathrm{acc}}$ ($\mathrm{cm^2\,s^{-1}}$).
    pub accreted_material_j: f64,
    /// Point-mass Eddington accretion limit $\dot{M}_{\mathrm{Edd}}$ ($\mathrm{g\,s^{-1}}$).
    pub mdot_edd: f64,
    /// Point-mass radiative efficiency $\eta$.
    pub mdot_edd_eta: f64,
    /// Point-mass accretion luminosity $L_{\mathrm{acc}}$ ($\mathrm{erg\,s^{-1}}$).
    pub accretion_luminosity: f64,
    /// Arriving transfer rate at accretor `actual_mtransfer_rate` ($\le 0$, $\mathrm{g\,s^{-1}}$).
    pub actual_mtransfer_rate: f64,
}

/// Complete binary + compact in-memory stellar snapshot for implicit RLOF redo
/// iterations and timestep-cut retries (`binary_evolve.f90`).
#[derive(Debug, Clone)]
pub struct BinaryStepSnapshot {
    /// Compact primary-state snapshot of `donor`.
    pub donor_state: PrimaryStateBuffer,
    /// Compact primary-state snapshot of `Star` companion (`None` when point mass).
    pub companion_state: Option<PrimaryStateBuffer>,
    /// Point-mass state `(mass_g, m_bh_zero_eq_g, is_black_hole)` when companion is a point mass.
    pub point_mass_state: Option<(f64, f64, bool)>,
    /// Point-mass index `point_mass_i` in `{0, 1, 2}`.
    pub point_mass_i: usize,
    /// Active donor index `donor_i` in `{1, 2}`.
    pub donor_i: usize,
    /// Suppress RLOF mass transfer flag (`ignore_rlof_flag`).
    pub ignore_rlof_flag: bool,
    /// Equivalent non-rotating BH mass (`eq_initial_bh_mass`, g).
    pub eq_initial_bh_mass: f64,
    /// Saved donor irradiation flux (`irradiation_flux`, $\mathrm{erg\,cm^{-2}\,s^{-1}}$).
    pub donor_irradiation_flux: f64,
    /// Saved donor irradiation column depth (`column_depth_for_irradiation`, $\mathrm{g\,cm^{-2}}$).
    pub donor_column_depth_for_irradiation: f64,
    /// Tidal synchronization timescales `[t_sync_1, t_sync_2]` (s).
    pub t_sync: [f64; 2],
    /// Start-of-step binary component masses `[m1, m2]` (g).
    pub star_b_m_g: [f64; 2],
    /// Start-of-step binary photospheric radii `[r1, r2]` (cm).
    pub star_b_r_cm: [f64; 2],
    /// Start-of-step surface-averaged $\Omega$ `[omega_avg_surf_1, omega_avg_surf_2]` ($\mathrm{rad\,s^{-1}}$).
    pub star_b_omega_avg_surf: [f64; 2],
    /// Orbital separation $a$ (cm).
    pub separation: f64,
    /// Orbital period $P$ (s).
    pub period: f64,
    /// Orbital eccentricity $e$.
    pub eccentricity: f64,
    /// Orbital angular momentum $J_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-1}}$).
    pub angular_momentum_j: f64,
    /// Roche-lobe radii `[rl_donor, rl_accretor]` (cm).
    pub rl: [f64; 2],
    /// Periastron relative Roche-lobe gaps `[gap_donor, gap_accretor]`.
    pub rl_relative_gap: [f64; 2],
    /// Mass-transfer rate $\dot{M}_{\mathrm{tr}}$ ($\mathrm{g\,s^{-1}}$).
    pub mtransfer_rate: f64,
    /// Applied step mass-transfer rate `step_mtransfer_rate` ($\mathrm{g\,s^{-1}}$).
    pub step_mtransfer_rate: f64,
    /// Orbital torque $\dot{J}_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-2}}$).
    pub jdot: f64,
    /// Binary age (yr).
    pub binary_age_yr: f64,
    /// Binary model number.
    pub model_number: usize,
    /// First-step binary state flag (`b% doing_first_model_of_run`).
    pub doing_first_model_of_run: bool,
    /// Maximum binary timestep (s).
    pub max_timestep_sec: f64,
    /// Binary timestep reason code (`dt_why_reason`).
    pub dt_why_reason: i32,
    /// Common-envelope evolution flag (`CE_flag`).
    pub ce_flag: bool,
    /// Implicit solver adaptive `change_factor`.
    pub change_factor: f64,
    /// Magnetic-braking active flags `[mb_1, mb_2]`.
    pub using_jdot_mb: [bool; 2],
    /// Cumulative external angular momentum change ($\mathrm{g\,cm^2\,s^{-1}}$).
    pub cumulative_j_ext: f64,
    /// Previous mass-transfer accounting.
    pub last_mdot: CoupledMdotAccounting,
    /// Previous torque breakdown.
    pub last_jdot: JdotBreakdown,
    /// Previous eccentricity-rate breakdown.
    pub last_edot: EdotBreakdown,
}

/// Orbital and step-accounting scalar snapshot passed into [`BinaryStepSnapshot`].
#[derive(Debug, Clone, Copy)]
pub struct BinaryStepScalars {
    /// Point-mass state `(mass_g, m_bh_zero_eq_g, is_black_hole)` when companion is a point mass.
    pub point_mass_state: Option<(f64, f64, bool)>,
    /// Point-mass index `point_mass_i` in `{0, 1, 2}`.
    pub point_mass_i: usize,
    /// Active donor index `donor_i` in `{1, 2}`.
    pub donor_i: usize,
    /// Suppress RLOF mass transfer flag (`ignore_rlof_flag`).
    pub ignore_rlof_flag: bool,
    /// Equivalent non-rotating BH mass (`eq_initial_bh_mass`, g).
    pub eq_initial_bh_mass: f64,
    /// Saved donor irradiation flux (`irradiation_flux`, $\mathrm{erg\,cm^{-2}\,s^{-1}}$).
    pub donor_irradiation_flux: f64,
    /// Saved donor irradiation column depth (`column_depth_for_irradiation`, $\mathrm{g\,cm^{-2}}$).
    pub donor_column_depth_for_irradiation: f64,
    /// Tidal synchronization timescales `[t_sync_1, t_sync_2]` (s).
    pub t_sync: [f64; 2],
    /// Start-of-step binary component masses `[m1, m2]` (g).
    pub star_b_m_g: [f64; 2],
    /// Start-of-step binary photospheric radii `[r1, r2]` (cm).
    pub star_b_r_cm: [f64; 2],
    /// Start-of-step surface-averaged $\Omega$ `[omega_avg_surf_1, omega_avg_surf_2]` ($\mathrm{rad\,s^{-1}}$).
    pub star_b_omega_avg_surf: [f64; 2],
    /// Orbital separation $a$ (cm).
    pub separation: f64,
    /// Orbital period $P$ (s).
    pub period: f64,
    /// Orbital eccentricity $e$.
    pub eccentricity: f64,
    /// Orbital angular momentum $J_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-1}}$).
    pub angular_momentum_j: f64,
    /// Roche-lobe radii `[rl_donor, rl_accretor]` (cm).
    pub rl: [f64; 2],
    /// Periastron relative Roche-lobe gaps `[gap_donor, gap_accretor]`.
    pub rl_relative_gap: [f64; 2],
    /// Mass-transfer rate $\dot{M}_{\mathrm{tr}}$ ($\mathrm{g\,s^{-1}}$).
    pub mtransfer_rate: f64,
    /// Applied step mass-transfer rate `step_mtransfer_rate` ($\mathrm{g\,s^{-1}}$).
    pub step_mtransfer_rate: f64,
    /// Orbital torque $\dot{J}_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-2}}$).
    pub jdot: f64,
    /// Binary age (yr).
    pub binary_age_yr: f64,
    /// Binary model number.
    pub model_number: usize,
    /// First-step binary state flag (`b% doing_first_model_of_run`).
    pub doing_first_model_of_run: bool,
    /// Maximum binary timestep (s).
    pub max_timestep_sec: f64,
    /// Binary timestep reason code (`dt_why_reason`).
    pub dt_why_reason: i32,
    /// Common-envelope evolution flag (`CE_flag`).
    pub ce_flag: bool,
    /// Implicit solver adaptive `change_factor`.
    pub change_factor: f64,
    /// Magnetic-braking active flags `[mb_1, mb_2]`.
    pub using_jdot_mb: [bool; 2],
    /// Cumulative external angular momentum change ($\mathrm{g\,cm^2\,s^{-1}}$).
    pub cumulative_j_ext: f64,
    /// Previous mass-transfer accounting.
    pub last_mdot: CoupledMdotAccounting,
    /// Previous torque breakdown.
    pub last_jdot: JdotBreakdown,
    /// Previous eccentricity-rate breakdown.
    pub last_edot: EdotBreakdown,
}

impl BinaryStepSnapshot {
    /// Captures a full binary + in-memory stellar snapshot before advancing a step.
    #[must_use]
    pub fn capture(
        donor: &StarModel,
        companion_star: Option<&StarModel>,
        s: BinaryStepScalars,
    ) -> Self {
        Self {
            donor_state: PrimaryStateBuffer::from_model(donor),
            companion_state: companion_star.map(PrimaryStateBuffer::from_model),
            point_mass_state: s.point_mass_state,
            point_mass_i: s.point_mass_i,
            donor_i: s.donor_i,
            ignore_rlof_flag: s.ignore_rlof_flag,
            eq_initial_bh_mass: s.eq_initial_bh_mass,
            donor_irradiation_flux: s.donor_irradiation_flux,
            donor_column_depth_for_irradiation: s
                .donor_column_depth_for_irradiation,
            t_sync: s.t_sync,
            star_b_m_g: s.star_b_m_g,
            star_b_r_cm: s.star_b_r_cm,
            star_b_omega_avg_surf: s.star_b_omega_avg_surf,
            separation: s.separation,
            period: s.period,
            eccentricity: s.eccentricity,
            angular_momentum_j: s.angular_momentum_j,
            rl: s.rl,
            rl_relative_gap: s.rl_relative_gap,
            mtransfer_rate: s.mtransfer_rate,
            step_mtransfer_rate: s.step_mtransfer_rate,
            jdot: s.jdot,
            binary_age_yr: s.binary_age_yr,
            model_number: s.model_number,
            doing_first_model_of_run: s.doing_first_model_of_run,
            max_timestep_sec: s.max_timestep_sec,
            dt_why_reason: s.dt_why_reason,
            ce_flag: s.ce_flag,
            change_factor: s.change_factor,
            using_jdot_mb: s.using_jdot_mb,
            cumulative_j_ext: s.cumulative_j_ext,
            last_mdot: s.last_mdot,
            last_jdot: s.last_jdot,
            last_edot: s.last_edot,
        }
    }

    /// Overwrites this snapshot in place from current binary and stellar state,
    /// reusing existing heap capacities across trials.
    pub fn capture_into(
        &mut self,
        donor: &StarModel,
        companion_star: Option<&StarModel>,
        s: BinaryStepScalars,
    ) {
        self.donor_state.capture_from(donor);
        match (self.companion_state.as_mut(), companion_star) {
            (Some(dst), Some(src)) => dst.capture_from(src),
            (None, Some(src)) => {
                self.companion_state =
                    Some(PrimaryStateBuffer::from_model(src));
            }
            (_, None) => self.companion_state = None,
        }
        self.point_mass_state = s.point_mass_state;
        self.point_mass_i = s.point_mass_i;
        self.donor_i = s.donor_i;
        self.ignore_rlof_flag = s.ignore_rlof_flag;
        self.eq_initial_bh_mass = s.eq_initial_bh_mass;
        self.donor_irradiation_flux = s.donor_irradiation_flux;
        self.donor_column_depth_for_irradiation =
            s.donor_column_depth_for_irradiation;
        self.t_sync = s.t_sync;
        self.star_b_m_g = s.star_b_m_g;
        self.star_b_r_cm = s.star_b_r_cm;
        self.star_b_omega_avg_surf = s.star_b_omega_avg_surf;
        self.separation = s.separation;
        self.period = s.period;
        self.eccentricity = s.eccentricity;
        self.angular_momentum_j = s.angular_momentum_j;
        self.rl = s.rl;
        self.rl_relative_gap = s.rl_relative_gap;
        self.mtransfer_rate = s.mtransfer_rate;
        self.step_mtransfer_rate = s.step_mtransfer_rate;
        self.jdot = s.jdot;
        self.binary_age_yr = s.binary_age_yr;
        self.model_number = s.model_number;
        self.doing_first_model_of_run = s.doing_first_model_of_run;
        self.max_timestep_sec = s.max_timestep_sec;
        self.dt_why_reason = s.dt_why_reason;
        self.ce_flag = s.ce_flag;
        self.change_factor = s.change_factor;
        self.using_jdot_mb = s.using_jdot_mb;
        self.cumulative_j_ext = s.cumulative_j_ext;
        self.last_mdot = s.last_mdot;
        self.last_jdot = s.last_jdot;
        self.last_edot = s.last_edot;
    }

    /// Restores the saved in-memory donor and optional companion star models in
    /// place while preserving `controls`, `job`, and cumulative counters.
    pub fn restore_stars(
        &self,
        donor: &mut StarModel,
        companion_star: Option<&mut StarModel>,
    ) -> Result<(), StarError> {
        self.donor_state.restore_into(donor)?;

        if let (Some(acc), Some(comp)) =
            (companion_star, self.companion_state.as_ref())
        {
            comp.restore_into(acc)?;
        }
        Ok(())
    }
}

struct StarWindExtrasAdapter<'a> {
    extras: RefCell<&'a mut dyn BinaryExtras>,
    star_idx: usize,
    ignore_rlof: bool,
}

impl StarExtras for StarWindExtrasAdapter<'_> {
    fn other_wind(
        &self,
        model: &StarModel,
        l: f64,
        ms: f64,
        r: f64,
        t: f64,
    ) -> Result<Option<f64>, StarError> {
        let opt = self.extras.borrow_mut().other_wind_msun_yr_with_surface(
            model,
            self.star_idx,
            self.ignore_rlof,
            l,
            ms,
            r,
            t,
        )?;
        // The hook returns upstream's `-w` in Msun/yr; `set_mdot` applies
        // `wind*Msun/secyer` once (`star/private/winds.f90:186-189`), so a
        // g/s round trip here would change the last bit. Upstream does not
        // clamp `w`: a negative value only fails the `wind*Msun/secyer >
        // abs(wind_mdot)` test (`winds.f90:186`) or enters the hot/cool blend
        // (`:172-184`) as it is.
        Ok(opt.map(|w| -w))
    }
}

/// Evaluates intrinsic stellar wind $\dot{M}_{\mathrm{wind}} \le 0$ ($\mathrm{g\,s^{-1}}$)
/// without RLOF `mass_change` using [`DefaultBinaryExtras`].
pub fn eval_star_intrinsic_wind_cgs(
    star: &mut StarModel,
    rl_cm: f64,
    do_enhance: bool,
    b_wind: f64,
    ignore_rlof: bool,
) -> Result<f64, StarError> {
    eval_star_intrinsic_wind_cgs_with_extras(
        star,
        1,
        rl_cm,
        do_enhance,
        b_wind,
        ignore_rlof,
        &mut DefaultBinaryExtras,
    )
}

/// Evaluates intrinsic stellar wind $\dot{M}_{\mathrm{wind}} \le 0$ ($\mathrm{g\,s^{-1}}$)
/// without RLOF `mass_change`, routing `use_other_wind` and rotational
/// $\Omega/\Omega_{\mathrm{crit}}$ wind enhancement through the canonical
/// [`flexmesa_star::winds::do_set_mdot_with_extras`] (`F3-13`,
/// `star/private/winds.f90:54-476`) before applying Tout & Eggleton (1988)
/// tidal wind enhancement (`binary_wind.f90:131-170`).
pub fn eval_star_intrinsic_wind_cgs_with_extras(
    star: &mut StarModel,
    star_idx: usize,
    rl_cm: f64,
    do_enhance: bool,
    b_wind: f64,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
) -> Result<f64, StarError> {
    eval_star_intrinsic_wind_cgs_eccentric_with_b_r(
        star,
        star_idx,
        rl_cm,
        None,
        do_enhance,
        b_wind,
        0.0,
        500,
        ignore_rlof,
        extras,
    )
}

/// Evaluates intrinsic stellar wind $\dot{M}_{\mathrm{wind}} \le 0$ ($\mathrm{g\,s^{-1}}$)
/// with orbit-averaged Tout & Eggleton (1988) tidal wind enhancement over
/// `(eccentricity, anomaly_steps)` (`binary_wind.f90:131-170`).
#[allow(clippy::too_many_arguments)]
pub fn eval_star_intrinsic_wind_cgs_eccentric(
    star: &mut StarModel,
    star_idx: usize,
    rl_cm: f64,
    do_enhance: bool,
    b_wind: f64,
    eccentricity: f64,
    anomaly_steps: usize,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
) -> Result<f64, StarError> {
    eval_star_intrinsic_wind_cgs_eccentric_with_b_r(
        star,
        star_idx,
        rl_cm,
        None,
        do_enhance,
        b_wind,
        eccentricity,
        anomaly_steps,
        ignore_rlof,
        extras,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_star_intrinsic_wind_cgs_eccentric_with_b_r(
    star: &mut StarModel,
    star_idx: usize,
    rl_cm: f64,
    b_r_cm: Option<f64>,
    do_enhance: bool,
    b_wind: f64,
    eccentricity: f64,
    anomaly_steps: usize,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
) -> Result<f64, StarError> {
    let saved_mc = std::mem::replace(&mut star.controls.mass_change, 0.0);
    let saved_other_adj =
        std::mem::replace(&mut star.controls.use_other_adjust_mdot, false);
    let saved_mdot = star.mstar_dot;
    let saved_rot_boost = star.aux.step_hist.rotational_mdot_boost_old;
    let saved_sedd = star.aux.step_hist.super_eddington_wind_mdot;
    let saved_rlo = star.aux.step_hist.doing_rlo_wind;
    let saved_explicit = star.aux.step_hist.explicit_mstar_dot;

    let adapter = StarWindExtrasAdapter {
        extras: RefCell::new(extras),
        star_idx,
        ignore_rlof,
    };
    let res = do_set_mdot_with_extras(star, &adapter);
    let mut wind_cgs = star.mstar_dot.min(0.0);

    star.controls.mass_change = saved_mc;
    star.controls.use_other_adjust_mdot = saved_other_adj;
    star.mstar_dot = saved_mdot;
    star.aux.step_hist.rotational_mdot_boost_old = saved_rot_boost;
    star.aux.step_hist.super_eddington_wind_mdot = saved_sedd;
    star.aux.step_hist.doing_rlo_wind = saved_rlo;
    star.aux.step_hist.explicit_mstar_dot = saved_explicit;
    res?;

    if do_enhance && wind_cgs < 0.0 {
        // `binary/private/binary_wind.f90:155` reads stored `b% r(s_i)` when
        // called from `adjust_mdots`; standalone helpers fall back to star cache.
        let r_phot_cm = match b_r_cm {
            Some(r) => r,
            None => star_photosphere_radius_cm(star)?,
        };
        wind_cgs = eval_tout_wind_enhancement_orbit_averaged(
            wind_cgs,
            r_phot_cm,
            rl_cm,
            b_wind,
            eccentricity,
            anomaly_steps,
        );
    }
    Ok(wind_cgs)
}

/// Maximum accretion species array length (`max_num_accretion_species`,
/// `star_data/public/star_data_def.inc:365`).
pub const MAX_NUM_ACCRETION_SPECIES: usize = 250;

/// Copies mass-weighted removed composition `xa_removed` from the mass-losing
/// star into the accreting star's `accretion_species_*` controls
/// (`set_accretion_composition` in `binary/private/binary_mdot.f90:988-1021`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if the mass-losing star's `species`
/// exceeds [`MAX_NUM_ACCRETION_SPECIES`] or its `iso_names` slice is shorter
/// than `species`.
pub fn set_accretion_composition(
    donor: &mut StarModel,
    accretor: &mut StarModel,
    acc_is_accretor: bool,
) -> Result<(), StarError> {
    let (src, dst, role) = if acc_is_accretor {
        (&*donor, accretor, "accretor")
    } else {
        (&*accretor, donor, "donor")
    };
    if src.species > MAX_NUM_ACCRETION_SPECIES {
        return Err(StarError::InvalidInput(format!(
            "set_accretion_composition: nuclear network is too large for \
             {role} ({} > max_num_accretion_species = \
             {MAX_NUM_ACCRETION_SPECIES}, binary_mdot.f90:999-1013)",
            src.species
        )));
    }
    if src.iso_names.len() < src.species {
        return Err(StarError::InvalidInput(format!(
            "set_accretion_composition: source star iso_names length {} < \
             species {}",
            src.iso_names.len(),
            src.species
        )));
    }
    dst.controls.accrete_same_as_surface = false;
    dst.controls.accrete_given_mass_fractions = true;
    dst.controls.mix_wind.num_accretion_species = src.species;
    dst.controls.accretion_species_id = src.iso_names[..src.species].to_vec();
    dst.controls.accretion_species_xa =
        if src.aux.xa_removed.len() >= src.species {
            src.aux.xa_removed[..src.species].to_vec()
        } else {
            vec![0.0; src.species]
        };
    Ok(())
}

/// Evaluates coupled winds, Bondi-Hoyle wind transfer, and Eddington retention
/// (`binary_mdot.f90:428-622`) using [`DefaultBinaryExtras`].
#[allow(clippy::too_many_arguments)]
pub fn prepare_coupled_mdots(
    ctrl: &BinaryInlistControls,
    donor: &mut StarModel,
    accretor_star: Option<&mut StarModel>,
    point_mass_state: Option<(f64, f64)>,
    donor_i: usize,
    rl: [f64; 2],
    separation: f64,
    eccentricity: f64,
    trial_mtransfer_rate: f64,
    ignore_rlof: bool,
) -> Result<CoupledMdotAccounting, StarError> {
    prepare_coupled_mdots_with_extras(
        ctrl,
        donor,
        accretor_star,
        point_mass_state,
        donor_i,
        rl,
        separation,
        eccentricity,
        trial_mtransfer_rate,
        ignore_rlof,
        &mut DefaultBinaryExtras,
    )
}

/// Evaluates coupled winds, Bondi-Hoyle wind transfer, decoupled Eddington
/// retention vs. radiation-corrected accretion (`binary_mdot.f90:428-622`), and
/// configures `donor` and optional `accretor` `mstar_dot` and
/// `accreted_material_j` before `star_evolve_step_part2`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_coupled_mdots_with_extras(
    ctrl: &BinaryInlistControls,
    donor: &mut StarModel,
    accretor_star: Option<&mut StarModel>,
    point_mass_state: Option<(f64, f64)>,
    donor_i: usize,
    rl: [f64; 2],
    separation: f64,
    eccentricity: f64,
    trial_mtransfer_rate: f64,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
) -> Result<CoupledMdotAccounting, StarError> {
    prepare_coupled_mdots_for_trial(
        ctrl,
        donor,
        accretor_star,
        point_mass_state,
        donor_i,
        rl,
        None,
        separation,
        eccentricity,
        trial_mtransfer_rate,
        ignore_rlof,
        extras,
        false,
    )
}

/// Evaluates `adjust_mdots` (`binary/private/binary_mdot.f90:495-622`),
/// optionally skipping accretor wind and accretion updates during implicit
/// redos when `s_accretor` hit `was_in_implicit_wind_limit` (`:526, 555`).
/// When `star_b_r_cm` (`[b% r(1), b% r(2)]`) is supplied by [`BinarySystem`],
/// Tout wind enhancement, Bondi-Hoyle wind transfer, and accreted angular
/// momentum read stored `b% r` (`binary_wind.f90:118,155`,
/// `binary_mdot.f90:970-981`, `binary_evolve.f90:606-607`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_coupled_mdots_for_trial(
    ctrl: &BinaryInlistControls,
    donor: &mut StarModel,
    mut accretor_star: Option<&mut StarModel>,
    point_mass_state: Option<(f64, f64)>,
    donor_i: usize,
    rl: [f64; 2],
    star_b_r_cm: Option<[f64; 2]>,
    separation: f64,
    eccentricity: f64,
    trial_mtransfer_rate: f64,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
    skip_accretor_implicit_wind: bool,
) -> Result<CoupledMdotAccounting, StarError> {
    ensure_no_unported_binary_driver_controls(ctrl, false)?;
    let mtransfer_rate = if ignore_rlof {
        0.0
    } else {
        trial_mtransfer_rate.min(0.0)
    };
    let (
        enh_d,
        b_d,
        do_wt_d,
        abh_d,
        bbh_d,
        maxf_d,
        enh_a,
        b_a,
        do_wt_a,
        abh_a,
        bbh_a,
        maxf_a,
    ) = if donor_i == 1 {
        (
            ctrl.do_enhance_wind_1,
            ctrl.tout_b_wind_1,
            ctrl.do_wind_mass_transfer_1,
            ctrl.wind_bh_alpha_1,
            ctrl.wind_bh_beta_1,
            ctrl.max_wind_transfer_fraction_1,
            ctrl.do_enhance_wind_2,
            ctrl.tout_b_wind_2,
            ctrl.do_wind_mass_transfer_2,
            ctrl.wind_bh_alpha_2,
            ctrl.wind_bh_beta_2,
            ctrl.max_wind_transfer_fraction_2,
        )
    } else {
        (
            ctrl.do_enhance_wind_2,
            ctrl.tout_b_wind_2,
            ctrl.do_wind_mass_transfer_2,
            ctrl.wind_bh_alpha_2,
            ctrl.wind_bh_beta_2,
            ctrl.max_wind_transfer_fraction_2,
            ctrl.do_enhance_wind_1,
            ctrl.tout_b_wind_1,
            ctrl.do_wind_mass_transfer_1,
            ctrl.wind_bh_alpha_1,
            ctrl.wind_bh_beta_1,
            ctrl.max_wind_transfer_fraction_1,
        )
    };

    let m_d = donor.mstar;
    let m_a = point_mass_state
        .map(|(m, _)| m)
        .or_else(|| accretor_star.as_deref().map(|s| s.mstar))
        .unwrap_or(0.0);

    let acc_i = 3 - donor_i;
    let d_slot = donor_i.saturating_sub(1).min(1);
    let a_slot = 1 - d_slot;
    let r_d_phot = match star_b_r_cm {
        Some(b_r) => b_r[d_slot],
        None => star_photosphere_radius_cm(donor)?,
    };
    let r_a_phot_opt = star_b_r_cm.map(|b_r| b_r[a_slot]);
    let w_d = eval_star_intrinsic_wind_cgs_eccentric_with_b_r(
        donor,
        donor_i,
        rl[0],
        Some(r_d_phot),
        enh_d,
        b_d,
        eccentricity,
        ctrl.anomaly_steps,
        ignore_rlof,
        extras,
    )?;
    let w_a = match accretor_star.as_deref_mut() {
        Some(acc) if skip_accretor_implicit_wind => acc.mstar_dot,
        Some(acc) => eval_star_intrinsic_wind_cgs_eccentric_with_b_r(
            acc,
            acc_i,
            rl[1],
            r_a_phot_opt,
            enh_a,
            b_a,
            eccentricity,
            ctrl.anomaly_steps,
            ignore_rlof,
            extras,
        )?,
        None => 0.0,
    };

    let f_wt_d = if do_wt_d {
        eval_bondi_hoyle_wind_fraction(
            m_d,
            m_a,
            r_d_phot,
            separation,
            eccentricity,
            abh_d,
            bbh_d,
            maxf_d,
        )
    } else {
        0.0
    };
    let f_wt_a = match accretor_star.as_deref() {
        Some(acc) if do_wt_a => {
            let r_a_phot = match r_a_phot_opt {
                Some(r) => r,
                None => star_photosphere_radius_cm(acc)?,
            };
            eval_bondi_hoyle_wind_fraction(
                m_a,
                m_d,
                r_a_phot,
                separation,
                eccentricity,
                abh_a,
                bbh_a,
                maxf_a,
            )
        }
        _ => 0.0,
    };

    let w_tr_d = w_d * f_wt_d;
    let w_tr_a = w_a * f_wt_a;
    let donor_net_mdot = mtransfer_rate + w_d - w_tr_a;
    // `binary/private/binary_mdot.f90:548-550` and
    // `star/private/evolve_support.f90:100`: upstream sets `s_donor% mstar_dot`
    // directly without mutating `mass_change` or `use_other_adjust_mdot` (so
    // `part1` snapshots `mstar_dot_old` per step).
    donor.controls.mix_wind.use_accreted_material_j = false;
    donor.mstar_dot = donor_net_mdot;

    let mut out = CoupledMdotAccounting {
        mdot_wind_intrinsic: [w_d, w_a],
        wind_xfer_fraction: [f_wt_d, f_wt_a],
        mdot_wind_transfer: [w_tr_d, w_tr_a],
        mdot_system_wind: [w_d - w_tr_d, w_a - w_tr_a],
        ..CoupledMdotAccounting::default()
    };

    if let Some((m_pm, m_bh_eq)) = point_mass_state {
        apply_point_mass_retention(
            &mut out,
            donor,
            ctrl,
            m_pm,
            m_bh_eq,
            mtransfer_rate,
            w_tr_d,
            donor_net_mdot,
        )?;
    } else if let Some(acc) = accretor_star {
        // `binary/private/binary_mdot.f90:513-514`: unclamped `1 - alpha -
        // beta - delta`.
        let fixed_xfer = 1.0
            - ctrl.mass_transfer_alpha
            - ctrl.mass_transfer_beta
            - ctrl.mass_transfer_delta;
        let actual_tr = mtransfer_rate * fixed_xfer + w_tr_d;
        let retained = -actual_tr;
        out.actual_mtransfer_rate = actual_tr;
        out.retained_accretion_rate = retained;
        if skip_accretor_implicit_wind {
            // `binary/private/binary_mdot.f90:555`: keep accretor `mstar_dot`
            // and `accreted_material_j` untouched when skipping accretor.
            out.accreted_material_j = acc.controls.mix_wind.accreted_material_j;
            out.component_mdot = [donor_net_mdot, acc.mstar_dot];
        } else {
            let acc_net_mdot = retained + w_a;
            // `binary/private/binary_mdot.f90:552-560`: upstream updates
            // `s_accretor% mstar_dot` directly without touching `mass_change`.
            acc.mstar_dot = acc_net_mdot;
            out.accreted_material_j = if ctrl.do_j_accretion {
                let r_a_phot = match r_a_phot_opt {
                    Some(r) => r,
                    None => star_photosphere_radius_cm(acc)?,
                };
                eval_accreted_material_j(m_d, m_a, r_a_phot, separation).0
            } else {
                0.0
            };
            // `run_binary_support.f90:261-263` & `binary_mdot.f90:562-572`:
            // apply `do_j_accretion` unconditionally across net `mstar_dot`.
            acc.controls.mix_wind.use_accreted_material_j = ctrl.do_j_accretion;
            acc.controls.mix_wind.accreted_material_j = out.accreted_material_j;
            out.component_mdot = [donor_net_mdot, acc_net_mdot];
        }
        // `binary/private/binary_mdot.f90:605-614`: only ascribe `alpha`/`beta`/`delta`
        // outflows when net RLOF + donor wind transfer leaves the donor (`< 0`).
        if mtransfer_rate + w_tr_d < 0.0 {
            out.mdot_system_transfer = [
                mtransfer_rate * ctrl.mass_transfer_alpha,
                mtransfer_rate * ctrl.mass_transfer_beta,
            ];
            out.mdot_system_cct = mtransfer_rate * ctrl.mass_transfer_delta;
        }
    }
    Ok(out)
}

/// Evaluates the explicit mass-transfer prescription (`"Ritter"`, `"Kolb"`, or `"Arras"`)
/// on the post-step donor profile (`get_info_for_explicit_mdot` in `binary_mdot.f90:662-683`)
/// using upstream's default `anomaly_steps = 500`.
pub fn eval_scheme_explicit_mdot(
    scheme: &str,
    donor: &StarModel,
    m_accretor: f64,
    rl_donor: f64,
    separation: f64,
    eccentricity: f64,
) -> Result<f64, StarError> {
    eval_scheme_explicit_mdot_with_steps(
        scheme,
        donor,
        m_accretor,
        rl_donor,
        separation,
        eccentricity,
        500,
    )
}

/// Evaluates the explicit mass-transfer prescription (`"Ritter"`, `"Kolb"`, or `"Arras"`)
/// on the post-step donor profile (`get_info_for_explicit_mdot` in `binary_mdot.f90:662-683`),
/// integrating eccentric orbits over `anomaly_steps` (`binary_mdot.f90:850,918`)
/// and using photospheric radius `b% r(d_i)` (`binary_mdot.f90:845,870,913`).
pub fn eval_scheme_explicit_mdot_with_steps(
    scheme: &str,
    donor: &StarModel,
    m_accretor: f64,
    rl_donor: f64,
    separation: f64,
    eccentricity: f64,
    anomaly_steps: usize,
) -> Result<f64, StarError> {
    if donor.nz == 0 {
        return Ok(0.0);
    }
    // `binary/private/binary_mdot.f90:695,715,775,802,845,870,913` reads
    // cached `b% r(b% d_i) = Rsun * s_donor% photosphere_r`.
    let (m_d, r_d) =
        (donor.mstar, RSUN * cached_photosphere_info(donor)?.r_rsun);
    // `binary/private/binary_mdot.f90:693-697, 800-804, 843-847`: upstream
    // reads raw zone-1 `rho`, `Peos`, `T`, and `mu` without synthetic floors.
    let (rho0, p0, t0, mu0) =
        (donor.rho[0], donor.peos[0], donor.t[0], donor.mu[0]);
    let mdot = if scheme.eq_ignore_ascii_case("Arras") {
        eval_arras_mdot_thin(m_d, m_accretor, separation, r_d, rho0, t0, mu0)
    } else if scheme.eq_ignore_ascii_case("Kolb") {
        let thin = eval_ritter_mdot_eccentric(
            m_d,
            m_accretor,
            r_d,
            rl_donor,
            eccentricity,
            rho0,
            p0,
            t0,
            mu0,
            true,
            anomaly_steps,
        );
        // `binary/private/binary_mdot.f90:775, 913`: upstream gates the
        // optically thick Kolb integral on photospheric `b% r(b% d_i)`.
        let thick = if eccentricity > 0.0 {
            eval_kolb_mdot_eccentric_photosphere(
                m_d,
                m_accretor,
                r_d,
                rl_donor,
                eccentricity,
                &donor.r,
                &donor.peos,
                &donor.t,
                &donor.mu,
                &donor.gamma1,
                anomaly_steps,
            )?
        } else {
            eval_kolb_mdot_thick_photosphere(
                m_d,
                m_accretor,
                r_d,
                rl_donor,
                &donor.r,
                &donor.peos,
                &donor.t,
                &donor.mu,
                &donor.gamma1,
            )?
        };
        thin + thick
    } else if scheme.eq_ignore_ascii_case("Ritter") {
        eval_ritter_mdot_eccentric(
            m_d,
            m_accretor,
            r_d,
            rl_donor,
            eccentricity,
            rho0,
            p0,
            t0,
            mu0,
            false,
            anomaly_steps,
        )
    } else {
        return Err(StarError::InvalidInput(format!(
            "unsupported explicit mdot_scheme '{scheme}' (expected 'Ritter', 'Kolb', or 'Arras')"
        )));
    };
    Ok(mdot)
}

/// Blends explicit mass-transfer rate with the previous step's rate (`cur_mdot_frac`),
/// clamping positive explicit rates to zero before blending (`binary_evolve.f90:439-447`),
/// and caps at `max_explicit_abs_mdot` ($M_\odot\,\mathrm{yr}^{-1}$).
#[must_use]
pub fn blend_explicit_mdot(
    prev_mdot: f64,
    explicit_mdot: f64,
    cur_mdot_frac: f64,
    max_explicit_abs_mdot_msun_yr: f64,
) -> f64 {
    let w = cur_mdot_frac.clamp(0.0, 1.0);
    // `binary/private/binary_evolve.f90:439-445`: zero positive `new_mdot`
    // before blending `cur_mdot_frac*mtransfer_rate + (1-cur_mdot_frac)*new_mdot`.
    let clamped_explicit = explicit_mdot.min(0.0);
    let blended = prev_mdot * w + clamped_explicit * (1.0 - w);
    let cap_cgs = max_explicit_abs_mdot_msun_yr.max(0.0) * (MSUN / SECYER);
    blended.min(0.0).max(-cap_cgs)
}

/// Returns whether stellar hard timestep limits are suppressed on `star`
/// (`star/private/timestep.f90` `skip_hard_limit`: `timestep_hold >= model_number`
/// or `relax_hard_limits_after_retry` on a retried model, unless
/// `never_skip_hard_limits` is `true`).
#[must_use]
pub fn star_skips_hard_limits(star: &StarModel) -> bool {
    let ts = &star.controls.ts_stop;
    if ts.never_skip_hard_limits {
        return false;
    }
    let sh = &star.aux.step_hist;
    (sh.timestep_hold > 0 && sh.timestep_hold >= star.model_number)
        || (ts.relax_hard_limits_after_retry
            && sh.model_number_for_last_retry == Some(star.model_number))
}

/// Checks `check_delta_mdot` (`star/private/timestep.f90:1889-1917`) at the
/// accepted coupled binary step (`run_binary_support.f90:546-558`).
#[must_use]
pub fn star_exceeds_delta_mdot_hard_limit(star: &StarModel) -> bool {
    if star_skips_hard_limits(star) {
        return false;
    }
    let mw = &star.controls.mix_wind;
    let hard_lim = mw.delta_mdot_hard_limit
        * star.controls.ts_stop.time_delta_coeff.max(1.0e-6);
    if hard_lim <= 0.0 || star.model_number <= 1 {
        return false;
    }
    let (mdot, mdot_old) = (star.mstar_dot, star.aux.step_hist.mstar_dot_old);
    if (mdot - mdot_old).abs() == 0.0 {
        return false;
    }
    let denom = mw.delta_mdot_atol.max(0.0) * (MSUN / SECYER)
        + mw.delta_mdot_rtol.max(0.0) * mdot.abs().max(mdot_old.abs());
    denom > 0.0 && (mdot - mdot_old).abs() / denom > hard_lim
}

/// Updates Eddington-limited point-mass accretion accounting fields on `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_point_mass_retention(
    out: &mut CoupledMdotAccounting,
    donor: &StarModel,
    ctrl: &BinaryInlistControls,
    m_pm: f64,
    m_bh_eq: f64,
    mtransfer_rate: f64,
    w_tr_d: f64,
    donor_net_mdot: f64,
) -> Result<(), StarError> {
    // `binary/private/binary_mdot.f90:473` reads `b% s_donor% surface_h1`,
    // computed in `do_report` via `surface_avg_x(s, h1)` over
    // `surface_avg_abundance_dq` (`star/private/evolve.f90:409, 1774`,
    // `star/private/report.f90:260`), and `:470` reads `s_donor% opacity(1)`.
    if donor.nz == 0 || donor.species == 0 {
        return Err(StarError::InvalidInput(String::from(
            "apply_point_mass_retention requires donor nz > 0 and species > 0 for surface_h1 (binary/private/binary_mdot.f90:473)",
        )));
    }
    let x_surf = surface_avg_x_by_name(donor, "h1");
    let Some(&kap_surf) = donor.opacity.first() else {
        return Err(StarError::InvalidInput(String::from(
            "apply_point_mass_retention requires non-empty donor opacity(1) (binary/private/binary_mdot.f90:470)",
        )));
    };
    let pm = eval_point_mass_edd_and_retention(
        m_pm,
        m_bh_eq,
        x_surf,
        kap_surf,
        ctrl.use_es_opacity_for_mdot_edd,
        ctrl.use_this_for_mdot_edd_eta,
        ctrl.use_this_for_mdot_edd,
        ctrl.limit_retention_by_mdot_edd,
        ctrl.use_radiation_corrected_transfer_rate,
        mtransfer_rate,
        w_tr_d,
        ctrl.mass_transfer_alpha,
        ctrl.mass_transfer_beta,
        ctrl.mass_transfer_delta,
    );
    out.mdot_edd = pm.mdot_edd;
    out.mdot_edd_eta = pm.mdot_edd_eta;
    out.accretion_luminosity = pm.accretion_luminosity;
    out.actual_mtransfer_rate = pm.actual_mtransfer_rate;
    out.retained_accretion_rate = pm.component_mdot_accretor;
    out.component_mdot = [donor_net_mdot, pm.component_mdot_accretor];
    out.mdot_system_transfer = [
        pm.mdot_system_transfer_donor,
        pm.mdot_system_transfer_accretor,
    ];
    out.mdot_system_cct = pm.mdot_system_cct;
    Ok(())
}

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
    let res =
        flexmesa_star::hydro_vars::set_hydro_vars_keep_rotation_info(star);
    star.aux.mixing.have_new_generation = prev_have_new_gen;
    res?;
    if set_phot {
        // `call set_phot_info(s)` after `set_vars_if_needed`
        // (`star/private/evolve.f90:1893`): post-remesh `post_mesh_snap` holds
        // the remeshed `Teff`, as `Teff_old` does (`evolve_support.f90:94`).
        // Retries pass `set_phot = false` because `prepare_to_retry`
        // (`evolve.f90:2176-2209`) leaves `set_phot_info` to
        // `set_start_of_step_info` (`evolve.f90:1774`, `report.f90:327`).
        flexmesa_star::report_utils::set_phot_info(star);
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
    let saved_min_dt = (!first_try).then(|| {
        std::mem::replace(&mut star.controls.min_timestep_limit, 0.0)
    });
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
    use flexmesa_const::{CLIGHT, PI4, STANDARD_CGRAV};
    use flexmesa_math::pow2;
    use flexmesa_star::{load_zams_model, StarControls, StarJobControls};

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
        let exp_rho = flexmesa_math::exp(lnd0 + 0.05);
        assert!(
            (star.rho[0] - exp_rho).abs() / exp_rho < 1.0e-12,
            "rho must track updated lnd after sync_vars_for_new_step_star"
        );
        assert!(star.photosphere.is_none());

        sync_vars_for_new_step_star(&mut star, true)
            .expect("set_vars with photosphere on post-remesh path");
        assert!(star.photosphere.is_some());
    }

    #[test]
    fn apply_point_mass_retention_clamps_eddington_on_wind_recompute() {
        let ctrl_star = StarControls {
            initial_mass: 20.0,
            zbase: 0.02,
            ..StarControls::default()
        };
        let mut donor = load_zams_model(ctrl_star, StarJobControls::default())
            .expect("20 Msun");
        flexmesa_star::report_utils::set_phot_info(&mut donor);
        let bctrl = BinaryInlistControls {
            m1_msun: 20.0,
            m2_msun: 10.0,
            limit_retention_by_mdot_edd: true,
            use_radiation_corrected_transfer_rate: true,
            ..BinaryInlistControls::default()
        };
        let mut acct = CoupledMdotAccounting::default();
        let m_pm = 10.0 * MSUN;
        let w_tr_base = -1.0e-9 * (MSUN / SECYER);
        apply_point_mass_retention(
            &mut acct,
            &donor,
            &bctrl,
            m_pm,
            m_pm,
            0.0,
            w_tr_base,
            donor.mstar_dot,
        )
        .expect("apply_point_mass_retention sub-Eddington");
        assert!(acct.mdot_edd > 0.0);
        let sub_expected_ret = -w_tr_base * (1.0 - acct.mdot_edd_eta);
        assert!(
            (acct.retained_accretion_rate - sub_expected_ret).abs()
                / sub_expected_ret
                < 1.0e-12
        );

        let w_tr_super = -10.0 * acct.mdot_edd;
        apply_point_mass_retention(
            &mut acct,
            &donor,
            &bctrl,
            m_pm,
            m_pm,
            0.0,
            w_tr_super,
            donor.mstar_dot,
        )
        .expect("apply_point_mass_retention super-Eddington");
        let edd_cap = acct.mdot_edd * (1.0 - acct.mdot_edd_eta);
        assert!(
            (acct.retained_accretion_rate - edd_cap).abs() / edd_cap < 1.0e-12
        );
        let expected_sys = w_tr_super + acct.mdot_edd
            - acct.accretion_luminosity / (CLIGHT * CLIGHT);
        assert!(
            (acct.mdot_system_transfer[1] - expected_sys).abs()
                / expected_sys.abs()
                < 1.0e-12
        );
    }

    #[test]
    fn apply_point_mass_retention_uses_surface_avg_x_for_edd() {
        let ctrl_star = StarControls {
            initial_mass: 20.0,
            zbase: 0.02,
            ..StarControls::default()
        };
        let mut donor = load_zams_model(ctrl_star, StarJobControls::default())
            .expect("20 Msun");
        let h1_slot = donor
            .iso_names
            .iter()
            .position(|n| n.eq_ignore_ascii_case("h1"))
            .expect("h1 slot in net");
        donor.cell_xa_mut(0)[h1_slot] = 0.55;

        let target_dq = donor.controls.output.surface_avg_abundance_dq;
        let (mut sum_x, mut sum_dq) = (0.0_f64, 0.0_f64);
        for k in 0..donor.nz {
            let dq = donor.dq[k];
            sum_x += donor.cell_xa(k)[h1_slot] * dq;
            sum_dq += dq;
            if sum_dq >= target_dq {
                break;
            }
        }
        let surface_h1 = sum_x / sum_dq;
        assert!(
            (surface_h1 - 0.55).abs() > 0.1,
            "zone-0 perturbation must differ from surface_avg_x ({surface_h1})"
        );

        let bctrl = BinaryInlistControls {
            m1_msun: 20.0,
            m2_msun: 10.0,
            limit_retention_by_mdot_edd: true,
            use_radiation_corrected_transfer_rate: true,
            ..BinaryInlistControls::default()
        };
        let mut acct = CoupledMdotAccounting::default();
        let m_pm = 10.0 * MSUN;
        apply_point_mass_retention(
            &mut acct,
            &donor,
            &bctrl,
            m_pm,
            m_pm,
            0.0,
            -1.0e-3 * (MSUN / SECYER),
            donor.mstar_dot,
        )
        .expect("apply_point_mass_retention surface_avg_x");

        // Analytical oracle from `binary_mdot.f90:460-474, 581-592` with
        // `surface_avg_x` (`report.f90:260`, `star_utils.f90:3611-3629`).
        let eta = 1.0 - (1.0 - pow2(1.0 / 3.0)).sqrt();
        let expected_edd = PI4 * STANDARD_CGRAV * m_pm
            / (CLIGHT * 0.2 * (1.0 + surface_h1) * eta);
        let expected_ret = (1.0 - eta) * expected_edd;
        let zone0_edd =
            PI4 * STANDARD_CGRAV * m_pm / (CLIGHT * 0.2 * (1.0 + 0.55) * eta);
        assert_eq!(acct.mdot_edd.to_bits(), expected_edd.to_bits());
        assert_eq!(
            acct.retained_accretion_rate.to_bits(),
            expected_ret.to_bits()
        );
        assert_ne!(acct.mdot_edd.to_bits(), zone0_edd.to_bits());

        // Missing net or empty opacity must fail loudly rather than falling
        // back silently (`binary/private/binary_mdot.f90:470, 473`).
        let mut netless = donor.clone();
        netless.species = 0;
        let err_species = apply_point_mass_retention(
            &mut acct,
            &netless,
            &bctrl,
            m_pm,
            m_pm,
            0.0,
            -1.0e-3 * (MSUN / SECYER),
            donor.mstar_dot,
        )
        .expect_err("netless donor must return InvalidInput");
        assert!(matches!(err_species, StarError::InvalidInput(_)));

        let mut no_kap = donor.clone();
        no_kap.opacity.clear();
        let err_kap = apply_point_mass_retention(
            &mut acct,
            &no_kap,
            &bctrl,
            m_pm,
            m_pm,
            0.0,
            -1.0e-3 * (MSUN / SECYER),
            donor.mstar_dot,
        )
        .expect_err("empty opacity must return InvalidInput");
        assert!(matches!(err_kap, StarError::InvalidInput(_)));
    }

    /// The adapter hands the star upstream's `w` unclamped: the binary hook's
    /// `-w`, negated, with no `max(0)` (`star/private/winds.f90:172-189`).
    #[test]
    fn test_wind_adapter_passes_negative_w_unclamped() {
        struct SignedWind {
            ret: f64,
            seen_surface: Option<(f64, f64, f64, f64)>,
        }
        impl crate::extras::BinaryExtras for SignedWind {
            fn other_wind_msun_yr_with_surface(
                &mut self,
                _star: &StarModel,
                _star_idx: usize,
                _ignore_rlof_flag: bool,
                l1_erg_s: f64,
                m1_g: f64,
                r1_cm: f64,
                t1_k: f64,
            ) -> Result<Option<f64>, StarError> {
                self.seen_surface = Some((l1_erg_s, m1_g, r1_cm, t1_k));
                Ok(Some(self.ret))
            }
        }
        let star = flexmesa_star::load_zams_model(
            flexmesa_star::StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..flexmesa_star::StarControls::default()
            },
            flexmesa_star::StarJobControls::default(),
        )
        .expect("ZAMS");
        for hook_value in [-2.5e-6, 0.0, 3.0e-7] {
            let mut extras = SignedWind {
                ret: hook_value,
                seen_surface: None,
            };
            let adapter = StarWindExtrasAdapter {
                extras: RefCell::new(&mut extras),
                star_idx: 1,
                ignore_rlof: false,
            };
            let w = adapter
                .other_wind(&star, 1.5e33, 2.0e33, 7.0e10, 5800.0)
                .expect("other_wind")
                .expect("some");
            assert_eq!(
                w.to_bits(),
                (-hook_value).to_bits(),
                "hook {hook_value}"
            );
            assert_eq!(
                extras.seen_surface.map(|(l, m, r, t)| (
                    l.to_bits(),
                    m.to_bits(),
                    r.to_bits(),
                    t.to_bits(),
                )),
                Some((
                    1.5e33_f64.to_bits(),
                    2.0e33_f64.to_bits(),
                    7.0e10_f64.to_bits(),
                    5800.0_f64.to_bits(),
                ))
            );
        }
    }

    #[test]
    fn test_adjust_mdots_reads_stored_b_r_for_winds_and_accreted_j() {
        let mut s1 = flexmesa_star::load_zams_model(
            flexmesa_star::StarControls {
                initial_mass: 2.0,
                zbase: 0.02,
                ..flexmesa_star::StarControls::default()
            },
            flexmesa_star::StarJobControls::default(),
        )
        .expect("s1");
        let mut s2 = flexmesa_star::load_zams_model(
            flexmesa_star::StarControls {
                initial_mass: 1.2,
                zbase: 0.02,
                ..flexmesa_star::StarControls::default()
            },
            flexmesa_star::StarJobControls::default(),
        )
        .expect("s2");
        flexmesa_star::set_hydro_vars(&mut s1, false, false).expect("h1");
        flexmesa_star::set_hydro_vars(&mut s2, false, false).expect("h2");
        flexmesa_star::report_utils::set_phot_info(&mut s1);
        flexmesa_star::report_utils::set_phot_info(&mut s2);
        s1.controls.reimers_scaling_factor = 0.5;
        s2.controls.reimers_scaling_factor = 0.5;

        let ctrl = BinaryInlistControls {
            evolve_both_stars: true,
            do_enhance_wind_1: true,
            tout_b_wind_1: 1.0e4,
            do_wind_mass_transfer_1: true,
            wind_bh_alpha_1: 1.5,
            wind_bh_beta_1: 0.5,
            max_wind_transfer_fraction_1: 0.5,
            do_j_accretion: true,
            ..BinaryInlistControls::default()
        };
        let b_r = [
            star_photosphere_radius_cm(&s1).expect("r1"),
            star_photosphere_radius_cm(&s2).expect("r2"),
        ];
        let rl = [12.0 * RSUN, 8.0 * RSUN];
        let sep = 30.0 * RSUN;

        let acct_ref = prepare_coupled_mdots_for_trial(
            &ctrl,
            &mut s1.clone(),
            Some(&mut s2.clone()),
            None,
            1,
            rl,
            Some(b_r),
            sep,
            0.0,
            -1.0e-7 * MSUN / SECYER,
            false,
            &mut DefaultBinaryExtras,
            false,
        )
        .expect("adjust_mdots ref");

        // Advance `s% photosphere_r` in star caches as `star_evolve_step_part1`
        // does while keeping `L_phot`, `Teff`, and stored `b% r` (`b_r`) fixed.
        let old_phot1 =
            flexmesa_star::report_utils::cached_photosphere_info(&s1)
                .expect("old p1");
        s1.photosphere = Some(flexmesa_star::PhotosphereInfo {
            r_rsun: 2.0 * old_phot1.r_rsun,
            r_cm: 2.0 * old_phot1.r_cm,
            ..old_phot1
        });
        assert_ne!(
            star_photosphere_radius_cm(&s1).expect("new r1").to_bits(),
            b_r[0].to_bits()
        );
        let old_phot2 =
            flexmesa_star::report_utils::cached_photosphere_info(&s2)
                .expect("old p2");
        s2.photosphere = Some(flexmesa_star::PhotosphereInfo {
            r_rsun: 2.0 * old_phot2.r_rsun,
            r_cm: 2.0 * old_phot2.r_cm,
            ..old_phot2
        });
        assert_ne!(
            star_photosphere_radius_cm(&s2).expect("new r2").to_bits(),
            b_r[1].to_bits()
        );

        let acct_b_r = prepare_coupled_mdots_for_trial(
            &ctrl,
            &mut s1,
            Some(&mut s2),
            None,
            1,
            rl,
            Some(b_r),
            sep,
            0.0,
            -1.0e-7 * MSUN / SECYER,
            false,
            &mut DefaultBinaryExtras,
            false,
        )
        .expect("adjust_mdots uses stored b_r");

        assert_eq!(
            acct_b_r.mdot_wind_intrinsic[0].to_bits(),
            acct_ref.mdot_wind_intrinsic[0].to_bits()
        );
        assert_eq!(
            acct_b_r.wind_xfer_fraction[0].to_bits(),
            acct_ref.wind_xfer_fraction[0].to_bits()
        );
        assert_eq!(
            acct_b_r.accreted_material_j.to_bits(),
            acct_ref.accreted_material_j.to_bits()
        );
    }
}
