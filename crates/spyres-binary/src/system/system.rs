// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled `BinarySystem` state container, constructors, component switching,
//! and `.photo` + orbital state snapshot helpers (`binary_def.f90`,
//! `run_binary_support.f90`, and `binary_evolve.f90:103-255`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use spyres_const::{MSUN, RSUN, SECDAY, SECYER};
use spyres_star::{
    eval_surf_avg_rotation_info, set_hydro_vars, BinaryOtherTorqueHandle,
    StarError, StarModel,
};

use crate::physics::edd_wind::bh_initial_equatorial_mass;
use crate::inlist::inlist::BinaryInlistControls;
use crate::physics::orbit::{
    eval_j_orb, eval_rl_relative_gap, eval_rlobe, period_from_separation,
    separation_from_period,
};
use crate::physics::roche_deformation::BinaryTidalDeformationHook;
use crate::system::init::prep_and_settle_binary_star;
use crate::system::jdot::{
    apply_initial_orbit_sync, eval_star_spin_j, star_photosphere_radius_cm,
    BinarySpinOrbitTorqueHook, EdotBreakdown, JdotBreakdown,
};
use crate::system::rlof::{
    BinaryStepScalars, BinaryStepSnapshot, CoupledMdotAccounting,
};

#[inline]
pub(crate) fn compute_rl_and_gaps(
    m_d: f64,
    m_a: f64,
    r_d: f64,
    r_a: f64,
    separation: f64,
    eccentricity: f64,
) -> ([f64; 2], [f64; 2]) {
    let rl_d = eval_rlobe(m_d, m_a, separation);
    let rl_a = eval_rlobe(m_a, m_d, separation);
    (
        [rl_d, rl_a],
        [
            eval_rl_relative_gap(r_d, rl_d, eccentricity),
            eval_rl_relative_gap(r_a, rl_a, eccentricity),
        ],
    )
}

/// Companion representation in a coupled [`BinarySystem`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum BinaryCompanion {
    /// Point-mass compact object (white dwarf, neutron star, or Kerr black hole).
    PointMass {
        /// Current mass $M_{\mathrm{pm}}$ (g).
        mass_g: f64,
        /// Initial equivalent non-rotating BH mass $M_{\mathrm{BH},0}^{\mathrm{eq}}$ (g).
        m_bh_zero_eq_g: f64,
        /// Whether Eddington accretion uses relativistic Kerr BH radiative efficiency.
        is_black_hole: bool,
    },
    /// Actively evolved secondary [`StarModel`].
    Star(Box<StarModel>),
}

/// Cumulative binary retry, implicit trial, timestep cut, and hard-limit
/// rollback counters preserved across snapshot rollbacks on [`BinarySystem`].
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
)]
pub struct BinaryStepCounters {
    /// Cumulative outer step retries (`outer_retry > 0`).
    pub num_retries: usize,
    /// Cumulative coupled binary trials executed in implicit mode.
    pub num_implicit_trials: usize,
    /// Cumulative solver `CutDt` restarts.
    pub num_dt_cuts: usize,
    /// Cumulative retries triggered by binary hard limits or `delta_mdot_hard_limit`.
    pub num_hard_limit_retries: usize,
}

#[derive(Debug)]
pub(crate) struct BinaryTorqueScratch(pub(crate) Arc<[AtomicU64; 2]>);

impl Default for BinaryTorqueScratch {
    fn default() -> Self {
        Self(Arc::new([AtomicU64::new(0), AtomicU64::new(0)]))
    }
}

impl Clone for BinaryTorqueScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl BinaryTorqueScratch {
    pub(crate) fn reset(&self) {
        self.0[0].store(0, Ordering::Relaxed);
        self.0[1].store(0, Ordering::Relaxed);
    }

    pub(crate) fn load(&self) -> [f64; 2] {
        [
            f64::from_bits(self.0[0].load(Ordering::Relaxed)),
            f64::from_bits(self.0[1].load(Ordering::Relaxed)),
        ]
    }
}

/// Coupled binary star evolution state and step driver (`binary_info`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BinarySystem {
    /// Active donor star model (`s_donor`).
    pub donor: StarModel,
    /// Companion (point mass or secondary `StarModel`).
    pub companion: BinaryCompanion,
    /// Orbital separation $a$ (cm).
    pub separation: f64,
    /// Orbital period $P$ (s).
    pub period: f64,
    /// Orbital eccentricity $e \in [0, 1)$.
    pub eccentricity: f64,
    /// Orbital angular momentum $J_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-1}}$).
    pub angular_momentum_j: f64,
    /// Roche-lobe radii `[rl_donor, rl_accretor]` (cm).
    pub rl: [f64; 2],
    /// Periastron relative Roche-lobe gaps `[gap_donor, gap_accretor]`.
    pub rl_relative_gap: [f64; 2],
    /// `rl_relative_gap` as `binarydata_init` stored it in
    /// `rl_relative_gap_old` (its closing `binary_finish_step`,
    /// `binary/private/binary_evolve.f90:185, 533-534`), from the photosphere
    /// radii before the initial orbit sync (`run_binary_support.f90:299-339`),
    /// in `[donor, accretor]` order. Two readers see it on the first step:
    /// `set_donor_star` at the start of the step (`binary_evolve.f90:218-237`,
    /// called at `run_binary_support.f90:409`), and the accretor's `fr` limit
    /// in `binary_pick_next_timestep`, which is not gated on
    /// `doing_first_model_of_run` (`binary_timestep.f90:203-204`; the donor's
    /// reads at `:128-157` are). From the second step on, `rl_relative_gap_old`
    /// equals the `rl_relative_gap` that `binary_finish_step` stored
    /// (`binary_evolve.f90:533-534`).
    pub init_rl_relative_gap_old: [f64; 2],
    /// Current mass transfer rate $\dot{M}_{\mathrm{tr}} \le 0$ ($\mathrm{g\,s^{-1}}$).
    pub mtransfer_rate: f64,
    /// Mass transfer rate actually applied during the most recent accepted step
    /// (`b% step_mtransfer_rate` in `run_binary_support.f90:415`, $\mathrm{g\,s^{-1}}$).
    pub step_mtransfer_rate: f64,
    /// Initial component masses `[initial_mass(1), initial_mass(2)]` in $M_\odot$
    /// (`binary_def.f90:32` and `binary_evolve.f90:75-87`).
    pub initial_mass_msun: [f64; 2],
    /// Initial orbital period in seconds (`initial_binary_period` in
    /// `binary_def.f90:29` and `binary_evolve.f90:173`).
    pub initial_binary_period_sec: f64,
    /// Total orbital angular momentum derivative $\dot{J}_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-2}}$).
    pub jdot: f64,
    /// Binary age (yr).
    pub binary_age_yr: f64,
    /// Completed binary step count.
    pub model_number: usize,
    /// Number of stored binary generations (`b% generations` in
    /// `binary/public/binary_data.inc:47` and
    /// `binary/private/run_binary_support.f90:584, 995-1002`).
    #[serde(default)]
    pub generations: u8,
    /// Whether the current binary step is the first evolutionary step of the
    /// run (`b% doing_first_model_of_run` in `binary/private/binary_evolve.f90:63`,
    /// cleared at the end of the first accepted step at
    /// `binary/private/run_binary_support.f90:781`).
    pub doing_first_model_of_run: bool,
    /// Next maximum timestep (s).
    pub max_timestep_sec: f64,
    /// Reason code (`B_TLIM_*`) of the binary timestep limit (`b% dt_why_reason`).
    pub dt_why_reason: i32,
    /// Formatted binary timestep reason string (`dt_why_str(Tlim_binary)` in
    /// `binary/private/binary_timestep.f90:64-68`).
    #[serde(default)]
    pub dt_why_str_binary: String,
    /// Common-envelope evolution flag (`CE_flag`; unported, errors if `true`).
    #[serde(default)]
    pub ce_flag: bool,
    /// Non-conservative mass transfer fraction lost from donor ($\alpha_{\mathrm{mt}}$).
    pub mass_transfer_alpha: f64,
    /// Fraction lost from vicinity of accretor ($\beta_{\mathrm{mt}}$).
    pub mass_transfer_beta: f64,
    /// Fraction lost from circumbinary toroid ($\delta_{\mathrm{mt}}$).
    pub mass_transfer_delta: f64,
    /// Dimensionless radius of circumbinary toroid ($\gamma_{\mathrm{mt}}$).
    pub mass_transfer_gamma: f64,
    /// Whether to use the implicit Roche-lobe overflow solver.
    pub use_implicit_rlof: bool,
    /// Full `&binary_job` and `&binary_controls` settings.
    pub controls: BinaryInlistControls,
    /// Point-mass component index (`0` for two stars, `1` or `2` when one star is a point mass).
    pub point_mass_i: usize,
    /// Active donor star index (`1` or `2`).
    pub donor_i: usize,
    /// Suppress RLOF mass transfer when `true` (`ignore_rlof_flag`).
    pub ignore_rlof_flag: bool,
    /// Equivalent non-rotating BH mass $M_{\mathrm{BH},0}^{\mathrm{eq}}$ in grams (`b% eq_initial_bh_mass`).
    pub eq_initial_bh_mass: f64,
    /// Suppress binary hard limits on the active step (`b% ignore_hard_limits_this_step`).
    pub ignore_hard_limits_this_step: bool,
    /// Pending extra retry reduction factor `dt_reduction_factor_for_j` (`b% have_to_reduce_timestep_due_to_j`).
    pub have_to_reduce_timestep_due_to_j: bool,
    /// Whether the donor hit the rotational implicit wind limit during an implicit RLOF trial (`b% donor_started_implicit_wind`).
    pub donor_started_implicit_wind: bool,
    /// Tidal synchronization timescales `[t_sync_1, t_sync_2]` in seconds (`b% t_sync_1`, `b% t_sync_2`).
    pub t_sync: [f64; 2],
    /// Adaptive implicit RLOF step multiplier (`change_factor`).
    pub change_factor: f64,
    /// Envelope masses `[env(1), env(2)]` in $M_\odot$ by star index, set by
    /// `binary_pick_next_timestep` as `star_mass - he_core_mass` for the
    /// donor and, with a star companion, the accretor
    /// (`binary/private/binary_timestep.f90:123-126`).
    #[serde(default)]
    pub env_by_star: [f64; 2],
    /// `[env_old(1), env_old(2)]`: `env` of the last accepted step, stored by
    /// `binary_finish_step` (`binary/private/binary_evolve.f90:530-531`); zero
    /// before the first step (`binarydata_init`).
    #[serde(default)]
    pub env_old_by_star: [f64; 2],
    /// `[implicit_function_lo, implicit_function_hi]` of the implicit mass
    /// transfer solver (`binary/public/binary_data.inc:160`). Upstream sets
    /// them only in `pick_mdot_for_implicit_rlo`
    /// (`binary/private/binary_mdot.f90:324-425`) and never resets or
    /// restores them, so they carry over between tries, retries and steps;
    /// the try-1 reset (`binary_mdot.f90:214-220`) clears only the bounds and
    /// flags. Not part of the step snapshot for that reason. `None` until
    /// first assigned: upstream gives them no initial value. Not saved in
    /// photos either (`binary/private/binary_photos.f90` writes neither), so
    /// a restart starts again from `None`.
    #[serde(skip, default)]
    pub implicit_function_lo_hi: [Option<f64>; 2],
    /// Latched magnetic-braking flags `[star_1, star_2]`.
    pub using_jdot_mb: [bool; 2],
    /// Cumulative non-spin-orbit angular momentum removed/added ($\mathrm{g\,cm^2\,s^{-1}}$).
    pub cumulative_j_ext: f64,
    /// Last accepted step wind/RLOF/Eddington accounting.
    pub last_mdot: CoupledMdotAccounting,
    /// Last accepted step orbital torque breakdown.
    pub last_jdot: JdotBreakdown,
    /// Eccentricity-rate terms applied by the most recent orbital update
    /// (`b% edot`, `b% edot_tidal`, `b% edot_enhance`).
    pub last_edot: EdotBreakdown,
    /// Binary or stellar termination reason triggered at the end of the latest step.
    pub last_termination_reason: Option<String>,
    /// Retry, implicit trial, dt-cut, and hard-limit counters preserved across rollbacks.
    pub counters: BinaryStepCounters,
    /// Frozen stellar structure retained after `set_point_mass_i` converts an
    /// evolved star into a compact point mass (`b% s1` / `b% s2` in `binary_utils.f90:67-82`).
    collapsed_star: Option<Box<StarModel>>,
    /// Start-of-step component masses `[m_1, m_2]` (`b% m`, g).
    star_b_m_g: [f64; 2],
    /// Start-of-step photospheric radii `[r_1, r_2]` (`b% r`, cm).
    star_b_r_cm: [f64; 2],
    /// Prior end-of-step/relax surface-averaged $\Omega$ `[omega_avg_surf_1, omega_avg_surf_2]`.
    star_b_omega_avg_surf: [f64; 2],
    /// Non-serialized atomic scratchpad populated by [`BinarySpinOrbitTorqueHook`].
    #[serde(skip, default)]
    pub(crate) tide_sync_scratch: BinaryTorqueScratch,
}

impl BinarySystem {
    /// Constructs a new `BinarySystem` with a donor `StarModel` and a point-mass companion.
    #[must_use]
    pub fn new_point_mass(
        donor: StarModel,
        companion_mass_msun: f64,
        initial_period_days: f64,
        eccentricity: f64,
        is_black_hole: bool,
        initial_bh_spin: f64,
    ) -> Self {
        let ctrl = BinaryInlistControls {
            m1_msun: donor.mstar / MSUN,
            m2_msun: companion_mass_msun,
            initial_period_in_days: initial_period_days,
            initial_eccentricity: eccentricity,
            initial_bh_spin: initial_bh_spin.clamp(0.0, 1.0),
            use_radiation_corrected_transfer_rate: is_black_hole,
            limit_retention_by_mdot_edd: is_black_hole,
            mdot_scheme: String::from("roche_lobe"),
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        Self::from_controls_point_mass(donor, ctrl)
            .expect("valid BinarySystem::new_point_mass")
    }

    /// Constructs a new `BinarySystem` with two evolved `StarModel` instances.
    #[must_use]
    pub fn new_two_stars(
        donor: StarModel,
        accretor: StarModel,
        initial_period_days: f64,
        eccentricity: f64,
    ) -> Self {
        let ctrl = BinaryInlistControls {
            evolve_both_stars: true,
            m1_msun: donor.mstar / MSUN,
            m2_msun: accretor.mstar / MSUN,
            initial_period_in_days: initial_period_days,
            initial_eccentricity: eccentricity,
            mdot_scheme: String::from("roche_lobe"),
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        Self::from_controls_two_stars(donor, accretor, ctrl)
            .expect("valid BinarySystem::new_two_stars")
    }

    /// Constructs a `Donor + PointMass` [`BinarySystem`] from [`BinaryInlistControls`],
    /// honoring `initial_separation_in_rsuns` whenever `initial_period_in_days <= 0`.
    pub fn from_controls_point_mass(
        donor: StarModel,
        controls: BinaryInlistControls,
    ) -> Result<Self, StarError> {
        Self::from_controls_point_mass_with_job(donor, controls, true)
    }

    pub(crate) fn from_controls_point_mass_before_startup(
        donor: StarModel,
        controls: BinaryInlistControls,
    ) -> Result<Self, StarError> {
        Self::from_controls_point_mass_with_job(donor, controls, false)
    }

    fn from_controls_point_mass_with_job(
        donor: StarModel,
        controls: BinaryInlistControls,
        apply_job_controls: bool,
    ) -> Result<Self, StarError> {
        let m2 = controls.m2_msun * MSUN;
        let m_bh_eq = bh_initial_equatorial_mass(m2, controls.initial_bh_spin);
        let companion = BinaryCompanion::PointMass {
            mass_g: m2,
            m_bh_zero_eq_g: m_bh_eq,
            is_black_hole: controls.use_radiation_corrected_transfer_rate,
        };
        Self::from_controls_inner(
            donor,
            companion,
            2,
            1,
            controls,
            apply_job_controls,
        )
    }

    /// Constructs a two-star [`BinarySystem`] from [`BinaryInlistControls`].
    pub fn from_controls_two_stars(
        donor: StarModel,
        accretor: StarModel,
        controls: BinaryInlistControls,
    ) -> Result<Self, StarError> {
        Self::from_controls_inner(
            donor,
            BinaryCompanion::Star(Box::new(accretor)),
            0,
            1,
            controls,
            true,
        )
    }

    pub(crate) fn from_controls_two_stars_before_startup(
        donor: StarModel,
        accretor: StarModel,
        controls: BinaryInlistControls,
    ) -> Result<Self, StarError> {
        Self::from_controls_inner(
            donor,
            BinaryCompanion::Star(Box::new(accretor)),
            0,
            1,
            controls,
            false,
        )
    }

    fn from_controls_inner(
        mut donor: StarModel,
        mut companion: BinaryCompanion,
        point_mass_i: usize,
        donor_i: usize,
        controls: BinaryInlistControls,
        apply_job_controls: bool,
    ) -> Result<Self, StarError> {
        spyres_math::math_init();
        let m_d = donor.mstar;
        let m_a = match &companion {
            BinaryCompanion::PointMass { mass_g, .. } => *mass_g,
            BinaryCompanion::Star(s2) => s2.mstar,
        };
        // `binary/private/binary_evolve.f90:106-118, 331-335`: initial orbit
        // uses `initial_eccentricity` directly; `[min_eccentricity,
        // max_eccentricity]` clamping runs inside `binary_evolve_step` after
        // `edot`.
        let eccentricity = controls.initial_eccentricity;
        let (separation, period) = if controls.initial_period_in_days > 0.0 {
            let p = controls.initial_period_in_days * SECDAY;
            (separation_from_period(m_d, m_a, p), p)
        } else {
            let a = controls.initial_separation_in_rsuns * RSUN;
            (a, period_from_separation(m_d, m_a, a))
        };

        let r_a_init = match &companion {
            BinaryCompanion::PointMass { .. } => 0.0,
            BinaryCompanion::Star(s2) => s2.r[0],
        };
        let (rl_init, _) = compute_rl_and_gaps(
            m_d,
            m_a,
            donor.r[0],
            r_a_init,
            separation,
            eccentricity,
        );
        // `run_binary_support.f90:269-275, 319-339`: attach `use_tidal_deformation`
        // before `do_initial_orbit_sync_{1,2}` (`star_relax_uniform_omega`) so
        // Roche `FP_rot`, `FT_rot`, and `i_rot` are active during initial sync.
        if controls.use_tidal_deformation {
            donor.aux.tidal_deformation =
                Some(BinaryTidalDeformationHook::new_handle(
                    m_d,
                    m_a,
                    separation,
                    rl_init[0],
                    period,
                    controls.f_sync_switch_from_rot_defor,
                    controls.f_sync_switch_width,
                    controls.f_sync_switch_lim,
                )?);
            if let BinaryCompanion::Star(ref mut s2) = companion {
                s2.aux.tidal_deformation =
                    Some(BinaryTidalDeformationHook::new_handle(
                        m_a,
                        m_d,
                        separation,
                        rl_init[1],
                        period,
                        controls.f_sync_switch_from_rot_defor,
                        controls.f_sync_switch_width,
                        controls.f_sync_switch_lim,
                    )?);
            }
        }
        // `binarydata_init` (`binary/private/binary_evolve.f90:58-68, 185`)
        // runs before the initial orbit sync and ends with
        // `binary_finish_step`, so the first step's `rl_relative_gap_old` uses
        // the photosphere radii at this point.
        let init_rl_relative_gap_old = {
            let r_a0 = match &companion {
                BinaryCompanion::PointMass { .. } => 0.0,
                BinaryCompanion::Star(s2) => star_photosphere_radius_cm(s2)?,
            };
            compute_rl_and_gaps(
                m_d,
                m_a,
                star_photosphere_radius_cm(&donor)?,
                r_a0,
                separation,
                eccentricity,
            )
            .1
        };
        if controls.do_initial_orbit_sync_1 && point_mass_i != 1 {
            apply_initial_orbit_sync(&mut donor, period)?;
        }
        if controls.do_initial_orbit_sync_2 && point_mass_i != 2 {
            if let BinaryCompanion::Star(ref mut s2) = companion {
                // `star_relax_uniform_omega(b% s2% id, ..)`
                // (`run_binary_support.f90:330-334`): the relax runs as star
                // 2, whose step-dump records carry id 2.
                spyres_star::io::stepdump::with_star_id(2, || {
                    apply_initial_orbit_sync(s2, period)
                })?;
            }
        }
        prep_and_settle_binary_star(&mut donor)?;
        if let BinaryCompanion::Star(ref mut s2) = companion {
            prep_and_settle_binary_star(s2)?;
        }

        let j_orb = eval_j_orb(m_d, m_a, separation, eccentricity);
        let r_a = match &companion {
            BinaryCompanion::PointMass { .. } => 0.0,
            BinaryCompanion::Star(s2) => star_photosphere_radius_cm(s2)?,
        };
        let (rl, rl_relative_gap) = compute_rl_and_gaps(
            m_d,
            m_a,
            star_photosphere_radius_cm(&donor)?,
            r_a,
            separation,
            eccentricity,
        );
        // `binary/private/binary_evolve.f90:137-138`: abort if
        // `is_bad(b% rl_relative_gap(1))` or `is_bad(b% rl_relative_gap(2))`.
        if !rl_relative_gap[0].is_finite() || !rl_relative_gap[1].is_finite() {
            return Err(StarError::InvalidInput(format!(
                "binarydata_init: invalid rl_relative_gap {rl_relative_gap:?}"
            )));
        }

        let eq_bh_init = match &companion {
            BinaryCompanion::PointMass { m_bh_zero_eq_g, .. } => {
                *m_bh_zero_eq_g
            }
            BinaryCompanion::Star(_) => 0.0,
        };
        // `binary/private/binary_evolve.f90:74-87`: evolved stars record
        // `s% mstar / Msun`, whereas a point mass reads `b% m1` / `b% m2`
        // directly in solar masses without multiplying and dividing by `Msun`
        // (which shifts values like `1.4` by 1 ULP to `1.3999999999999997`).
        // When `point_mass_i == 2` and `model_twins_flag` is requested,
        // `initial_mass(2) = initial_mass(1)` (`binary_evolve.f90:81-86`); fail
        // explicitly because `model_twins_flag` is not yet ported.
        let init_mass_1 = if point_mass_i == 1 {
            controls.m1_msun
        } else if donor_i == 1 {
            donor.mstar / MSUN
        } else {
            m_a / MSUN
        };
        let init_mass_2 = if point_mass_i == 2 {
            if controls.model_twins_requested() {
                return Err(StarError::InvalidInput(String::from(
                    "model_twins_flag = true with point_mass_i == 2 \
                     (binary_evolve.f90:81-86) is not ported in \
                     spyres-binary",
                )));
            }
            controls.m2_msun
        } else if donor_i == 2 {
            donor.mstar / MSUN
        } else {
            m_a / MSUN
        };
        let init_masses_msun = [init_mass_1, init_mass_2];
        let mut sys = Self {
            donor,
            companion,
            separation,
            period,
            eccentricity,
            angular_momentum_j: j_orb,
            rl,
            rl_relative_gap,
            init_rl_relative_gap_old,
            mtransfer_rate: 0.0,
            step_mtransfer_rate: 0.0,
            initial_mass_msun: init_masses_msun,
            initial_binary_period_sec: period,
            jdot: 0.0,
            binary_age_yr: 0.0,
            model_number: 0,
            generations: 0,
            doing_first_model_of_run: true,
            max_timestep_sec: 1.0e99,
            dt_why_reason: 0,
            dt_why_str_binary: String::new(),
            ce_flag: false,
            mass_transfer_alpha: controls.mass_transfer_alpha,
            mass_transfer_beta: controls.mass_transfer_beta,
            mass_transfer_delta: controls.mass_transfer_delta,
            mass_transfer_gamma: controls.mass_transfer_gamma,
            use_implicit_rlof: controls.max_tries_to_achieve > 0
                && controls.implicit_scheme_tolerance > 0.0,
            change_factor: controls.initial_change_factor,
            env_by_star: [0.0; 2],
            env_old_by_star: [0.0; 2],
            implicit_function_lo_hi: [None; 2],
            controls,
            point_mass_i,
            donor_i,
            ignore_rlof_flag: false,
            eq_initial_bh_mass: eq_bh_init,
            // `binarydata_init` calls `set_{period,separation}_eccentricity` ->
            // `set_angular_momentum_j` (`binary_utils.f90:200`), which sets
            // `ignore_hard_limits_this_step = .true.` for the first step.
            ignore_hard_limits_this_step: true,
            have_to_reduce_timestep_due_to_j: false,
            donor_started_implicit_wind: false,
            t_sync: [0.0; 2],
            using_jdot_mb: [false; 2],
            cumulative_j_ext: 0.0,
            last_mdot: CoupledMdotAccounting::default(),
            last_jdot: JdotBreakdown::default(),
            last_edot: EdotBreakdown::default(),
            last_termination_reason: None,
            counters: BinaryStepCounters::default(),
            collapsed_star: None,
            star_b_m_g: [0.0; 2],
            star_b_r_cm: [0.0; 2],
            star_b_omega_avg_surf: [0.0; 2],
            tide_sync_scratch: BinaryTorqueScratch::default(),
        };
        if apply_job_controls {
            sys.apply_binary_job_controls_after(false)?;
        }
        sys.refresh_binary_star_baselines()?;
        sys.refresh_tidal_deformation_hooks(false)?;
        Ok(sys)
    }

    /// Captures the start-of-step `b% m`, `b% r`, and prior `s% omega_avg_surf`
    /// snapshots (`binary_evolve.f90:92-97, 275-296`, `report.f90:211`).
    pub(crate) fn refresh_binary_star_baselines(
        &mut self,
    ) -> Result<(), StarError> {
        let masses = self.star_masses_g();
        for idx in 1..=2 {
            let slot = idx - 1;
            let (r_cm, om_surf) = if let Some(star) = self.star_ref(idx) {
                (
                    star_photosphere_radius_cm(star)?,
                    eval_surf_avg_rotation_info(star).omega,
                )
            } else {
                (0.0, 0.0)
            };
            self.star_b_m_g[slot] = masses[slot];
            self.star_b_r_cm[slot] = r_cm;
            self.star_b_omega_avg_surf[slot] = om_surf;
        }
        Ok(())
    }

    /// Returns stored component photospheric radii `[b% r(1), b% r(2)]` (cm).
    #[must_use]
    pub(crate) const fn star_b_r_cm(&self) -> [f64; 2] {
        self.star_b_r_cm
    }

    /// Attaches or updates the `use_tidal_deformation` Roche-potential hooks and
    /// `binary_other_torque` spin-orbit tidal hooks on active stellar components
    /// (`run_binary_support.f90:266-277`).
    pub fn refresh_tidal_deformation_hooks(
        &mut self,
        recompute_hydro: bool,
    ) -> Result<(), StarError> {
        if self.controls.use_tidal_deformation {
            let m_d = self.donor.mstar;
            let m_a = self.accretor_mass_g();
            self.donor.aux.tidal_deformation =
                Some(BinaryTidalDeformationHook::new_handle(
                    m_d,
                    m_a,
                    self.separation,
                    self.rl[0],
                    self.period,
                    self.controls.f_sync_switch_from_rot_defor,
                    self.controls.f_sync_switch_width,
                    self.controls.f_sync_switch_lim,
                )?);
            if recompute_hydro {
                set_hydro_vars(&mut self.donor, false, false)?;
                self.donor.save_start_values()?;
                self.donor.save_old_values();
            }
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                s2.aux.tidal_deformation =
                    Some(BinaryTidalDeformationHook::new_handle(
                        m_a,
                        m_d,
                        self.separation,
                        self.rl[1],
                        self.period,
                        self.controls.f_sync_switch_from_rot_defor,
                        self.controls.f_sync_switch_width,
                        self.controls.f_sync_switch_lim,
                    )?);
                if recompute_hydro {
                    set_hydro_vars(s2, false, false)?;
                    s2.save_start_values()?;
                    s2.save_old_values();
                }
            }
        } else {
            self.donor.aux.tidal_deformation = None;
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                s2.aux.tidal_deformation = None;
            }
        }

        let (st_1, sm_1, ft_1) = (
            self.controls.sync_type_1.clone(),
            self.controls.sync_mode_1.clone(),
            self.controls.ftid_1,
        );
        let (st_2, sm_2, ft_2) = (
            self.controls.sync_type_2.clone(),
            self.controls.sync_mode_2.clone(),
            self.controls.ftid_2,
        );
        let make_torque_hook = |star_idx: usize, rl_cm: f64| {
            let slot = star_idx - 1;
            let other_slot = 1 - slot;
            let is_star_1 = self.point_mass_i != 1 && star_idx == 1;
            let (sync_type, sync_mode, f_tid) = if is_star_1 {
                (st_1.clone(), sm_1.clone(), ft_1)
            } else {
                (st_2.clone(), sm_2.clone(), ft_2)
            };
            BinaryOtherTorqueHandle::new(BinarySpinOrbitTorqueHook {
                do_tidal_sync: self.controls.do_tidal_sync,
                doing_first_model_of_run: self.doing_first_model_of_run,
                is_star_1,
                is_donor: star_idx == self.donor_i,
                model_twins_flag: self.controls.model_twins_requested(),
                separation: self.separation,
                period: self.period,
                eccentricity: self.eccentricity,
                rlr: rl_cm,
                m_star: self.star_b_m_g[slot],
                m_companion: self.star_b_m_g[other_slot],
                r_phot: self.star_b_r_cm[slot],
                omega_avg_surf: self.star_b_omega_avg_surf[slot],
                f_tid,
                sync_type,
                sync_mode,
                tidal_reduction: self.controls.tidal_reduction,
                t_sync_cells: self.tide_sync_scratch.0.clone(),
            })
        };
        self.donor.aux.binary_other_torque =
            Some(make_torque_hook(self.donor_i, self.rl[0]));
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            s2.aux.binary_other_torque =
                Some(make_torque_hook(3 - self.donor_i, self.rl[1]));
        }
        Ok(())
    }

    /// Returns the current accretor mass $M_a$ (g).
    #[must_use]
    pub fn accretor_mass_g(&self) -> f64 {
        match &self.companion {
            BinaryCompanion::PointMass { mass_g, .. } => *mass_g,
            BinaryCompanion::Star(s2) => s2.mstar,
        }
    }

    /// Returns the current accretor photospheric radius $R_a$ (cm).
    ///
    /// # Errors
    /// Returns [`StarError`] if a stellar accretor's `photosphere` cache is empty.
    pub fn accretor_radius_cm(&self) -> Result<f64, StarError> {
        match &self.companion {
            BinaryCompanion::PointMass { .. } => Ok(0.0),
            BinaryCompanion::Star(s2) => star_photosphere_radius_cm(s2),
        }
    }

    /// Returns `[m(1), m(2)]` in grams ordered by star index (`1` and `2`).
    #[must_use]
    pub fn star_masses_g(&self) -> [f64; 2] {
        if self.donor_i == 1 {
            [self.donor.mstar, self.accretor_mass_g()]
        } else {
            [self.accretor_mass_g(), self.donor.mstar]
        }
    }

    /// Returns `[rl(1), rl(2)]` in cm ordered by star index (`1` and `2`).
    #[must_use]
    pub fn rl_by_star(&self) -> [f64; 2] {
        if self.donor_i == 1 {
            self.rl
        } else {
            [self.rl[1], self.rl[0]]
        }
    }

    /// Returns `[rl_relative_gap(1), rl_relative_gap(2)]` ordered by star index.
    #[must_use]
    pub fn rl_relative_gap_by_star(&self) -> [f64; 2] {
        if self.donor_i == 1 {
            self.rl_relative_gap
        } else {
            [self.rl_relative_gap[1], self.rl_relative_gap[0]]
        }
    }

    /// Returns a reference to star `idx` (`1` or `2`) when that component is an evolved star.
    #[must_use]
    pub fn star_ref(&self, idx: usize) -> Option<&StarModel> {
        if self.point_mass_i == idx {
            return None;
        }
        if self.donor_i == idx {
            Some(&self.donor)
        } else if let BinaryCompanion::Star(ref s2) = self.companion {
            Some(s2)
        } else {
            None
        }
    }

    /// Returns a mutable reference to star `idx` (`1` or `2`) when that component is an evolved star.
    pub fn star_mut(&mut self, idx: usize) -> Option<&mut StarModel> {
        if self.point_mass_i == idx {
            return None;
        }
        if self.donor_i == idx {
            Some(&mut self.donor)
        } else if let BinaryCompanion::Star(ref mut s2) = self.companion {
            Some(s2)
        } else {
            None
        }
    }

    /// Returns a reference to star slot `idx` (`1` or `2`), including a star
    /// converted into a compact point mass via [`Self::set_point_mass_i`]
    /// (`b% s1` / `b% s2` in `binary_utils.f90:67-82`).
    #[must_use]
    pub fn star_slot_ref(&self, idx: usize) -> Option<&StarModel> {
        if self.point_mass_i == idx {
            self.collapsed_star.as_deref()
        } else {
            self.star_ref(idx)
        }
    }

    /// Returns conserved spin-orbit quantity $J_{\mathrm{orb}} + S_1 + S_2 - J_{\mathrm{ext}}$.
    #[must_use]
    pub fn total_angular_momentum_conserved(&self) -> f64 {
        let s_d = eval_star_spin_j(&self.donor);
        let s_a = match &self.companion {
            BinaryCompanion::PointMass { .. } => 0.0,
            BinaryCompanion::Star(s2) => eval_star_spin_j(s2),
        };
        self.angular_momentum_j + s_d + s_a - self.cumulative_j_ext
    }

    /// Updates `ignore_rlof_flag` (`binary_set_ignore_rlof_flag` in
    /// `binary_utils.f90:33-45`).
    pub fn set_ignore_rlof_flag(&mut self, flag: bool) {
        self.ignore_rlof_flag = flag;
    }

    /// Updates `eq_initial_bh_mass` in grams (`b% eq_initial_bh_mass`), keeping
    /// any active `PointMass` companion's `m_bh_zero_eq_g` synchronized.
    pub fn set_eq_initial_bh_mass(&mut self, eq_mass_g: f64) {
        self.eq_initial_bh_mass = eq_mass_g;
        if let BinaryCompanion::PointMass {
            ref mut m_bh_zero_eq_g,
            ..
        } = self.companion
        {
            *m_bh_zero_eq_g = eq_mass_g;
        }
    }

    /// Updates orbital period `period_sec` (s) and `eccentricity`, recomputing
    /// $a$, $J_{\mathrm{orb}}$, and $R_L$, and setting `ignore_hard_limits_this_step`
    /// (`set_period_eccentricity` -> `set_angular_momentum_j` in `binary/private/binary_utils.f90:146-202`).
    pub fn set_period_eccentricity(
        &mut self,
        period_sec: f64,
        eccentricity: f64,
    ) -> Result<(), StarError> {
        let (m_d, m_a) = (self.donor.mstar, self.accretor_mass_g());
        self.period = period_sec;
        self.eccentricity = eccentricity;
        self.separation = separation_from_period(m_d, m_a, self.period);
        self.angular_momentum_j =
            eval_j_orb(m_d, m_a, self.separation, self.eccentricity);
        let (rl, gaps) = compute_rl_and_gaps(
            m_d,
            m_a,
            star_photosphere_radius_cm(&self.donor)?,
            self.accretor_radius_cm()?,
            self.separation,
            self.eccentricity,
        );
        self.rl = rl;
        self.rl_relative_gap = gaps;
        self.ignore_hard_limits_this_step = true;
        self.refresh_binary_star_baselines()?;
        self.refresh_tidal_deformation_hooks(false)
    }

    /// Updates orbital separation `separation_cm` (cm) and `eccentricity`,
    /// recomputing $P$, $J_{\mathrm{orb}}$, and $R_L$, and setting
    /// `ignore_hard_limits_this_step` (`set_separation_eccentricity` in
    /// `binary/private/binary_utils.f90:163-202`).
    pub fn set_separation_eccentricity(
        &mut self,
        separation_cm: f64,
        eccentricity: f64,
    ) -> Result<(), StarError> {
        let (m_d, m_a) = (self.donor.mstar, self.accretor_mass_g());
        self.separation = separation_cm;
        self.eccentricity = eccentricity;
        self.period = period_from_separation(m_d, m_a, self.separation);
        self.angular_momentum_j =
            eval_j_orb(m_d, m_a, self.separation, self.eccentricity);
        let (rl, gaps) = compute_rl_and_gaps(
            m_d,
            m_a,
            star_photosphere_radius_cm(&self.donor)?,
            self.accretor_radius_cm()?,
            self.separation,
            self.eccentricity,
        );
        self.rl = rl;
        self.rl_relative_gap = gaps;
        self.ignore_hard_limits_this_step = true;
        self.refresh_binary_star_baselines()?;
        self.refresh_tidal_deformation_hooks(false)
    }

    /// Updates point-mass primary mass `m1_msun` ($M_\odot$) when `point_mass_i == 1`
    /// (`set_m1` in `binary/private/binary_utils.f90:105-124`).
    pub fn set_m1(&mut self, m1_msun: f64) -> Result<(), StarError> {
        if self.point_mass_i != 1 {
            return Err(StarError::InvalidInput(String::from(
                "set_m1 requires point_mass_i == 1",
            )));
        }
        if let BinaryCompanion::PointMass { ref mut mass_g, .. } =
            self.companion
        {
            *mass_g = m1_msun * MSUN;
        }
        self.set_separation_eccentricity(self.separation, self.eccentricity)
    }

    /// Updates point-mass secondary mass `m2_msun` ($M_\odot$) when `point_mass_i == 2`
    /// (`set_m2` in `binary/private/binary_utils.f90:126-144`).
    pub fn set_m2(&mut self, m2_msun: f64) -> Result<(), StarError> {
        if self.point_mass_i != 2 {
            return Err(StarError::InvalidInput(String::from(
                "set_m2 requires point_mass_i == 2",
            )));
        }
        if let BinaryCompanion::PointMass { ref mut mass_g, .. } =
            self.companion
        {
            *mass_g = m2_msun * MSUN;
        }
        self.set_separation_eccentricity(self.separation, self.eccentricity)
    }

    /// Applies `&binary_job` `change_*` / `change_initial_*` overrides
    /// (`do_binary_job_controls_after` in `binary/private/run_binary_support.f90:894-1014`).
    pub fn apply_binary_job_controls_after(
        &mut self,
        restart: bool,
    ) -> Result<(), StarError> {
        let c = self.controls.clone();
        let mut changed = false;
        if (c.change_ignore_rlof_flag
            || (c.change_initial_ignore_rlof_flag && !restart))
            && c.new_ignore_rlof_flag != self.ignore_rlof_flag
        {
            self.set_ignore_rlof_flag(c.new_ignore_rlof_flag);
            changed = true;
        }
        if (c.change_point_mass_i
            || (c.change_initial_point_mass_i && !restart))
            && usize::try_from(c.new_point_mass_i).unwrap_or(self.point_mass_i)
                != self.point_mass_i
        {
            let new_pm = usize::try_from(c.new_point_mass_i).map_err(|_| {
                StarError::InvalidInput(format!(
                    "invalid new_point_mass_i {}",
                    c.new_point_mass_i
                ))
            })?;
            self.set_point_mass_i(new_pm)?;
            changed = true;
        }
        if (c.change_m1 || (c.change_initial_m1 && !restart))
            // Reproduces `binary/private/run_binary_support.f90:945` verbatim
            // (`b% m(1) /= b% job% new_m1`, comparing grams with `Msun`; `#565`
            // under `#169`).
            && self.star_masses_g()[0] != c.new_m1
        {
            self.set_m1(c.new_m1)?;
            changed = true;
        }
        if (c.change_m2 || (c.change_initial_m2 && !restart))
            // Reproduces `binary/private/run_binary_support.f90:957` verbatim
            // (`b% m(2) /= b% job% new_m2`, comparing grams with `Msun`; `#565`
            // under `#169`).
            && self.star_masses_g()[1] != c.new_m2
        {
            self.set_m2(c.new_m2)?;
            changed = true;
        }
        if (c.change_period_eccentricity
            || (c.change_initial_period_eccentricity && !restart))
            && (self.period != c.new_period * SECDAY
                || self.eccentricity != c.new_eccentricity)
        {
            self.set_period_eccentricity(
                c.new_period * SECDAY,
                c.new_eccentricity,
            )?;
            changed = true;
        }
        if (c.change_separation_eccentricity
            || (c.change_initial_separation_eccentricity && !restart))
            && (self.separation != c.new_separation * RSUN
                || self.eccentricity != c.new_eccentricity)
        {
            self.set_separation_eccentricity(
                c.new_separation * RSUN,
                c.new_eccentricity,
            )?;
            changed = true;
        }
        if changed {
            // `binary/private/run_binary_support.f90:995-1012` and
            // `binary/private/binary_evolve.f90:501-570` (`binary_finish_step`):
            // reset `generations = 0` on active stars and the binary so a
            // step-1 retry preserves job overrides without mutating stellar
            // `*_start`/`*_old` arrays or baselines. `BinarySystem` captures
            // its `"old"` snapshot at step entry (`system_step.rs`), and
            // `doing_first_model_of_run` / unchanged `mtransfer_rate` leaves
            // `change_factor` unchanged here.
            if self.point_mass_i != self.donor_i {
                self.donor.generations = 0;
            }
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                s2.generations = 0;
            }
            self.generations = 0;
        }
        Ok(())
    }

    /// Dynamically converts star `new_point_mass_i` (`1` or `2`) into a compact
    /// point mass (`set_point_mass_i` in `binary_utils.f90:47-82`).
    pub fn set_point_mass_i(
        &mut self,
        new_point_mass_i: usize,
    ) -> Result<(), StarError> {
        if new_point_mass_i == self.point_mass_i {
            return Ok(());
        }
        if new_point_mass_i == 0 || new_point_mass_i > 2 {
            return Err(StarError::InvalidInput(format!(
                "set_point_mass_i requires 1 or 2, got {new_point_mass_i}"
            )));
        }
        if self.point_mass_i != 0 {
            return Err(StarError::InvalidInput(format!(
                "cannot set point_mass_i={new_point_mass_i} when star {} is already a point mass",
                self.point_mass_i
            )));
        }
        let pm_mass = self.star_masses_g()[new_point_mass_i - 1];
        let m_bh_eq =
            bh_initial_equatorial_mass(pm_mass, self.controls.initial_bh_spin);
        let is_bh = self.controls.use_radiation_corrected_transfer_rate;
        let pm = BinaryCompanion::PointMass {
            mass_g: pm_mass,
            m_bh_zero_eq_g: m_bh_eq,
            is_black_hole: is_bh,
        };
        if self.donor_i == new_point_mass_i {
            if let BinaryCompanion::Star(other_star) =
                std::mem::replace(&mut self.companion, pm)
            {
                let old_donor = std::mem::replace(&mut self.donor, *other_star);
                self.collapsed_star = Some(Box::new(old_donor));
            }
            self.donor_i = 3 - new_point_mass_i;
            // Upstream's `rl`, `rl_relative_gap` and their `_old` copies are
            // indexed by star; these are kept in donor/accretor order, so they
            // follow the change of donor.
            self.rl.swap(0, 1);
            self.rl_relative_gap.swap(0, 1);
            self.init_rl_relative_gap_old.swap(0, 1);
            self.mtransfer_rate = 0.0;
            self.step_mtransfer_rate = 0.0;
            self.change_factor = self.controls.max_change_factor;
        } else if let BinaryCompanion::Star(old_comp) =
            std::mem::replace(&mut self.companion, pm)
        {
            self.collapsed_star = Some(old_comp);
        }
        self.point_mass_i = new_point_mass_i;
        self.eq_initial_bh_mass = m_bh_eq;
        self.last_termination_reason = None;
        // `set_point_mass_i` (`binary_utils.f90:47-82`) leaves `b% rl` and
        // `b% rl_relative_gap` as they are; the next step's update recomputes
        // them, so the history of the conversion step still shows the stored
        // values (`binary_history.f90:555-558`).
        self.refresh_binary_star_baselines()?;
        self.refresh_tidal_deformation_hooks(false)?;
        Ok(())
    }

    /// Checks whether the companion star overfills its Roche lobe more deeply
    /// than the current donor and swaps donor/accretor roles (`binary_evolve.f90:210-255`).
    pub fn check_donor_switch(
        &mut self,
        keep_donor_fixed: bool,
    ) -> Result<bool, StarError> {
        if keep_donor_fixed
            || self.point_mass_i != 0
            || self.rl_relative_gap[1] <= self.rl_relative_gap[0]
        {
            return Ok(false);
        }
        self.swap_donor_and_accretor()
    }

    pub(crate) fn swap_donor_and_accretor(
        &mut self,
    ) -> Result<bool, StarError> {
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            if self.controls.report_rlo_solver_progress {
                println!(" switching donor");
            }
            std::mem::swap(&mut self.donor, s2);
            self.donor_i = 3 - self.donor_i;
            self.rl.swap(0, 1);
            self.rl_relative_gap.swap(0, 1);
            self.init_rl_relative_gap_old.swap(0, 1);
            self.refresh_tidal_deformation_hooks(false)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Upstream's `rl_relative_gap_old` at the start of a step, in
    /// `[donor, accretor]` order (see [`BinarySystem::init_rl_relative_gap_old`]).
    pub(crate) fn rl_relative_gap_old_at_step_start(&self) -> [f64; 2] {
        if self.doing_first_model_of_run {
            self.init_rl_relative_gap_old
        } else {
            self.rl_relative_gap
        }
    }

    pub(crate) fn maybe_switch_donor_at_step_start(
        &mut self,
    ) -> Result<(), StarError> {
        // `set_donor_star` (`binary/private/binary_evolve.f90:207-252`) runs
        // whatever `ignore_rlof_flag` is; only `keep_donor_fixed` stops it.
        if self.point_mass_i != 0 {
            return Ok(());
        }
        let is_contact =
            self.controls.mdot_scheme.eq_ignore_ascii_case("contact");
        if self.controls.keep_donor_fixed && !is_contact {
            return Ok(());
        }
        if self.mtransfer_rate.abs() * SECYER / MSUN
            >= self.controls.mdot_limit_donor_switch
        {
            return Ok(());
        }
        let tol = self.controls.implicit_scheme_tolerance;
        // `set_donor_star` compares `rl_relative_gap_old`
        // (`binary/private/binary_evolve.f90:218-237`). Before the first step
        // that is the value `binarydata_init` stored before the initial orbit
        // sync; later it is the `rl_relative_gap` of the previous step.
        let gap_old = self.rl_relative_gap_old_at_step_start();
        if (self.controls.mdot_scheme.eq_ignore_ascii_case("roche_lobe")
            && gap_old[1] > gap_old[0])
            || (is_contact
                && gap_old[1] > gap_old[0]
                && gap_old[1] < -tol
                && gap_old[0] < -tol)
        {
            let _ = self.swap_donor_and_accretor()?;
        }
        Ok(())
    }

    /// `set_donor_star` (`binary/private/binary_evolve.f90:207-252`) at the
    /// top of a redo try of the implicit mass-transfer loop
    /// (`binary/private/run_binary_support.f90:409`), for the branches that
    /// switch without touching the brackets: the `"roche_lobe"` branch
    /// (`:218-221`) and the `"contact"` branch (`:234-239`), tested with the
    /// try's `mtransfer_rate`. The positive-rate branch (`:222-233`), which
    /// precedes the `"contact"` branch, is handled where the next rate is
    /// proposed. During a redo `rl_relative_gap` holds the step-start values
    /// that `binary_set_current_to_old` restored (`binary_evolve.f90:604-605`).
    ///
    /// Returns whether the donor was switched.
    ///
    /// # Errors
    /// Returns [`StarError`] if refreshing the tidal hooks after the switch
    /// fails.
    pub(crate) fn maybe_switch_donor_for_redo_try(
        &mut self,
        mtransfer_rate: f64,
    ) -> Result<bool, StarError> {
        if self.point_mass_i != 0 {
            return Ok(false);
        }
        let is_contact =
            self.controls.mdot_scheme.eq_ignore_ascii_case("contact");
        if self.controls.keep_donor_fixed && !is_contact {
            return Ok(false);
        }
        let small = mtransfer_rate.abs() * SECYER / MSUN
            < self.controls.mdot_limit_donor_switch;
        let tol = self.controls.implicit_scheme_tolerance;
        let gap_old = self.rl_relative_gap_old_at_step_start();
        let roche_lobe =
            self.controls.mdot_scheme.eq_ignore_ascii_case("roche_lobe")
                && small
                && gap_old[1] > gap_old[0];
        let contact = is_contact
            && mtransfer_rate <= 0.0
            && gap_old[1] > gap_old[0]
            && gap_old[1] < -tol
            && gap_old[0] < -tol
            && small;
        if roche_lobe || contact {
            return self.swap_donor_and_accretor();
        }
        Ok(false)
    }

    fn snapshot_parts(&self) -> (Option<&StarModel>, BinaryStepScalars) {
        let (comp_star, point_mass_state) = match &self.companion {
            BinaryCompanion::PointMass {
                mass_g,
                m_bh_zero_eq_g,
                is_black_hole,
            } => (None, Some((*mass_g, *m_bh_zero_eq_g, *is_black_hole))),
            BinaryCompanion::Star(s2) => (Some(&**s2), None),
        };
        let scalars = BinaryStepScalars {
            point_mass_state,
            point_mass_i: self.point_mass_i,
            donor_i: self.donor_i,
            ignore_rlof_flag: self.ignore_rlof_flag,
            eq_initial_bh_mass: self.eq_initial_bh_mass,
            donor_irradiation_flux: self.donor.controls.irradiation_flux,
            donor_column_depth_for_irradiation: self
                .donor
                .controls
                .column_depth_for_irradiation,
            t_sync: self.t_sync,
            star_b_m_g: self.star_b_m_g,
            star_b_r_cm: self.star_b_r_cm,
            star_b_omega_avg_surf: self.star_b_omega_avg_surf,
            separation: self.separation,
            period: self.period,
            eccentricity: self.eccentricity,
            angular_momentum_j: self.angular_momentum_j,
            rl: self.rl,
            rl_relative_gap: self.rl_relative_gap,
            mtransfer_rate: self.mtransfer_rate,
            step_mtransfer_rate: self.step_mtransfer_rate,
            jdot: self.jdot,
            binary_age_yr: self.binary_age_yr,
            model_number: self.model_number,
            doing_first_model_of_run: self.doing_first_model_of_run,
            max_timestep_sec: self.max_timestep_sec,
            dt_why_reason: self.dt_why_reason,
            ce_flag: self.ce_flag,
            change_factor: self.change_factor,
            using_jdot_mb: self.using_jdot_mb,
            cumulative_j_ext: self.cumulative_j_ext,
            last_mdot: self.last_mdot,
            last_jdot: self.last_jdot,
            last_edot: self.last_edot,
        };
        (comp_star, scalars)
    }

    pub(crate) fn capture_snapshot(&self) -> BinaryStepSnapshot {
        let (comp_star, scalars) = self.snapshot_parts();
        BinaryStepSnapshot::capture(&self.donor, comp_star, scalars)
    }

    pub(crate) fn capture_snapshot_into(&self, snap: &mut BinaryStepSnapshot) {
        let (comp_star, scalars) = self.snapshot_parts();
        snap.capture_into(&self.donor, comp_star, scalars);
    }

    pub(crate) fn restore_snapshot(
        &mut self,
        snap: &BinaryStepSnapshot,
    ) -> Result<(), StarError> {
        self.restore_snapshot_inner(snap, true)
    }

    pub(crate) fn restore_snapshot_skip_companion(
        &mut self,
        snap: &BinaryStepSnapshot,
    ) -> Result<(), StarError> {
        self.restore_snapshot_inner(snap, false)
    }

    fn restore_snapshot_inner(
        &mut self,
        snap: &BinaryStepSnapshot,
        restore_companion: bool,
    ) -> Result<(), StarError> {
        if snap.point_mass_i == 0
            && matches!(self.companion, BinaryCompanion::PointMass { .. })
            && snap.companion_state.is_some()
        {
            let Some(restored_box) = self.collapsed_star.take() else {
                return Err(StarError::InvalidInput(String::from(
                    "cannot restore two-star snapshot after point-mass conversion without retained collapsed_star",
                )));
            };
            self.companion = BinaryCompanion::Star(restored_box);
        }
        if self.donor_i != snap.donor_i {
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                std::mem::swap(&mut self.donor, s2);
            }
        }
        self.point_mass_i = snap.point_mass_i;
        self.donor_i = snap.donor_i;
        self.ignore_rlof_flag = snap.ignore_rlof_flag;
        self.eq_initial_bh_mass = snap.eq_initial_bh_mass;
        self.donor.controls.irradiation_flux = snap.donor_irradiation_flux;
        self.donor.controls.column_depth_for_irradiation =
            snap.donor_column_depth_for_irradiation;
        self.t_sync = snap.t_sync;
        self.star_b_m_g = snap.star_b_m_g;
        self.star_b_r_cm = snap.star_b_r_cm;
        self.star_b_omega_avg_surf = snap.star_b_omega_avg_surf;
        self.separation = snap.separation;
        self.period = snap.period;
        self.eccentricity = snap.eccentricity;
        self.angular_momentum_j = snap.angular_momentum_j;
        self.rl = snap.rl;
        self.rl_relative_gap = snap.rl_relative_gap;
        self.mtransfer_rate = snap.mtransfer_rate;
        self.step_mtransfer_rate = snap.step_mtransfer_rate;
        self.jdot = snap.jdot;
        self.binary_age_yr = snap.binary_age_yr;
        self.model_number = snap.model_number;
        self.doing_first_model_of_run = snap.doing_first_model_of_run;
        self.max_timestep_sec = snap.max_timestep_sec;
        self.dt_why_reason = snap.dt_why_reason;
        self.dt_why_str_binary = if snap.dt_why_reason == 0 {
            String::new()
        } else {
            String::from(crate::step::timestep::binary_dt_why_str(snap.dt_why_reason))
        };
        self.ce_flag = snap.ce_flag;
        self.change_factor = snap.change_factor;
        self.using_jdot_mb = snap.using_jdot_mb;
        self.cumulative_j_ext = snap.cumulative_j_ext;
        self.last_mdot = snap.last_mdot;
        self.last_jdot = snap.last_jdot;
        self.last_edot = snap.last_edot;
        let comp_mut = match &mut self.companion {
            BinaryCompanion::PointMass {
                mass_g,
                m_bh_zero_eq_g,
                is_black_hole,
            } => {
                if let Some((m, meq, bh)) = snap.point_mass_state {
                    *mass_g = m;
                    *m_bh_zero_eq_g = meq;
                    *is_black_hole = bh;
                }
                None
            }
            BinaryCompanion::Star(s2) => restore_companion.then_some(&mut **s2),
        };
        snap.restore_stars(&mut self.donor, comp_mut)?;
        self.refresh_tidal_deformation_hooks(false)?;
        Ok(())
    }

    /// Returns the recorded `NumericsMode` from serialized `BinarySystem`
    /// checkpoint bytes without decoding the payload.
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if the header is invalid or truncated.
    pub fn checkpoint_numerics_mode(
        bytes: &[u8],
    ) -> Result<spyres_math::NumericsMode, StarError> {
        decode_binary_checkpoint_frame(bytes).map(|(mode, _)| mode)
    }

    /// Serializes the full coupled [`BinarySystem`] (both stars, controls,
    /// orbit, and retry-proof counters) into deterministic binary checkpoint bytes.
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if `serde` binary encoding fails.
    pub fn to_checkpoint_bytes(&self) -> Result<Vec<u8>, StarError> {
        let payload =
            spyres_utils::bin_codec::to_bytes(self).map_err(|e| {
                StarError::IoError(format!(
                    "binary checkpoint serialization failed: {e}"
                ))
            })?;
        Ok(spyres_utils::bin_codec::encode_framed_bytes(
            BINARY_CHECKPOINT_MAGIC,
            BINARY_CHECKPOINT_VERSION,
            spyres_math::numerics_mode().to_wire_tag(),
            &payload,
        ))
    }

    /// Restores a coupled [`BinarySystem`] from serialized binary checkpoint
    /// bytes and reattaches `use_tidal_deformation` hooks without re-normalizing
    /// stored `dq` arrays.
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if header validation fails,
    /// `numerics_mode` mismatches, or decoding fails.
    pub fn from_checkpoint_bytes(bytes: &[u8]) -> Result<Self, StarError> {
        let (saved_mode, payload) = decode_binary_checkpoint_frame(bytes)?;
        let active_mode = spyres_math::numerics_mode();
        if saved_mode != active_mode {
            return Err(StarError::IoError(format!(
                "binary checkpoint numerics_mode mismatch: checkpoint saved in \
                 \"{saved_mode}\" mode cannot be loaded while active mode is \
                 \"{active_mode}\""
            )));
        }
        let mut sys: Self = spyres_utils::bin_codec::from_bytes(payload)
            .map_err(|e| {
                StarError::IoError(format!(
                    "binary checkpoint decode failed: {e}"
                ))
            })?;
        sys.refresh_tidal_deformation_hooks(false)?;
        Ok(sys)
    }

    /// Writes a binary checkpoint file to `path` on disk.
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if encoding or writing fails.
    pub fn save_checkpoint(
        &self,
        path: &std::path::Path,
    ) -> Result<(), StarError> {
        let bytes = self.to_checkpoint_bytes()?;
        std::fs::write(path, bytes).map_err(|e| {
            StarError::IoError(format!(
                "failed to write binary checkpoint '{}': {e}",
                path.display()
            ))
        })
    }

    /// Reads and restores a [`BinarySystem`] from a checkpoint file on disk.
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if reading or decoding fails.
    pub fn load_checkpoint(path: &std::path::Path) -> Result<Self, StarError> {
        let bytes = std::fs::read(path).map_err(|e| {
            StarError::IoError(format!(
                "failed to read binary checkpoint '{}': {e}",
                path.display()
            ))
        })?;
        Self::from_checkpoint_bytes(&bytes)
    }
}

const BINARY_CHECKPOINT_MAGIC: &[u8; 8] = b"FMBINCP1";
// Version 3 adds `init_rl_relative_gap_old`, the `rl_relative_gap_old` that
// upstream's binary photo carries (`binary/private/binary_photos.f90:94-95`);
// Version 4 adds `doing_first_model_of_run` (`b% doing_first_model_of_run`).
// The positional codec cannot read payloads from earlier versions.
const BINARY_CHECKPOINT_VERSION: u32 = 4;

fn decode_binary_checkpoint_frame(
    bytes: &[u8],
) -> Result<(spyres_math::NumericsMode, &[u8]), StarError> {
    let (mode_tag, payload) = spyres_utils::bin_codec::decode_framed_header(
        bytes,
        BINARY_CHECKPOINT_MAGIC,
        BINARY_CHECKPOINT_VERSION,
        "binary checkpoint",
    )
    .map_err(StarError::IoError)?;
    let mode = spyres_math::NumericsMode::from_wire_tag(mode_tag)
        .ok_or_else(|| {
            StarError::IoError(format!(
                "invalid binary checkpoint numerics_mode tag {mode_tag}"
            ))
        })?;
    Ok((mode, payload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    #[test]
    fn test_rl_relative_gap_old_at_step_start_keys_on_doing_first_model_of_run()
    {
        let mut s1 = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS");
        spyres_star::io::report::set_phot_info(&mut s1);
        let mut sys =
            BinarySystem::new_point_mass(s1, 1.4, 2.0, 0.0, false, 0.0);
        sys.init_rl_relative_gap_old = [-0.25, -0.50];
        sys.rl_relative_gap = [0.125, -0.75];

        // Later model number with `doing_first_model_of_run = true` still
        // selects `init_rl_relative_gap_old` (`binary_evolve.f90:533-534`).
        sys.model_number = 7;
        sys.doing_first_model_of_run = true;
        assert_eq!(sys.rl_relative_gap_old_at_step_start(), [-0.25, -0.50]);

        // Model 0 with `doing_first_model_of_run = false` selects
        // `rl_relative_gap` instead of confusing `model_number == 0` with
        // first-step state.
        sys.model_number = 0;
        sys.doing_first_model_of_run = false;
        assert_eq!(sys.rl_relative_gap_old_at_step_start(), [0.125, -0.75]);
    }
}
