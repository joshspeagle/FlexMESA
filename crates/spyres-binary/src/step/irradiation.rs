// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary companion irradiation heating (`binary/private/binary_irradiation.f90:33-60`,
//! `star/private/star_utils.f90:1849-1866`).

use spyres_const::{LSUN, PI};
use spyres_star::{cached_photosphere_info, StarError, StarModel};

use crate::system::system::{BinaryCompanion, BinarySystem};

/// Evaluates `eval_irradiation_heat` (`star/private/star_utils.f90:1849-1866`)
/// on `star`'s current mesh (`irradiation_dq = 4 * pi * r(1)^2 * sigma / xmstar`
/// with partial-cell weighting on the straddling cell).
pub(crate) fn refresh_star_irradiation_heat(star: &mut StarModel) {
    let nz = star.nz;
    if star.aux.irradiation_heat.len() != nz {
        star.aux.irradiation_heat.resize(nz, 0.0);
    }
    let f_irr = star.controls.irradiation_flux;
    let sigma_max = star.controls.column_depth_for_irradiation;
    if f_irr == 0.0 || sigma_max <= 0.0 || nz == 0 || star.mstar <= 0.0 {
        star.aux.irradiation_heat.fill(0.0);
        return;
    }
    let r0 = star.r[0];
    let xmstar = (star.mstar - star.m_center).max(1.0e-99);
    let irradiation_dq = (4.0 * PI) * r0 * r0 * sigma_max / xmstar;
    let eps = 0.25 * f_irr / sigma_max;
    for k in 0..nz {
        let xq = 1.0 - star.q[k];
        let dq_k = star.dq[k];
        star.aux.irradiation_heat[k] = if irradiation_dq > xq {
            if irradiation_dq < xq + dq_k && dq_k > 0.0 {
                eps * (irradiation_dq - xq) / dq_k
            } else {
                eps
            }
        } else {
            0.0
        };
    }
}

impl BinarySystem {
    /// Evaluates `adjust_irradiation` (`binary/private/binary_irradiation.f90:33-60`).
    ///
    /// # Errors
    /// Returns [`StarError`] if `use_accretor_luminosity_for_irrad` is set and
    /// the stellar accretor's `photosphere` cache is empty.
    pub fn adjust_irradiation(&mut self) -> Result<(), StarError> {
        let col_depth = self.controls.col_depth_for_eps_extra;
        if col_depth <= 0.0 || self.separation <= 0.0 {
            return Ok(());
        }
        let f_irr = if self.controls.accretion_powered_irradiation {
            let lx = self.last_mdot.accretion_luminosity;
            // `binary/private/binary_irradiation.f90:44`:
            // `4*pi*pow2(b% separation)`.
            self.controls
                .max_f_irr
                .min(lx / (4.0 * PI * spyres_math::pow2(self.separation)))
        } else if self.controls.use_accretor_luminosity_for_irrad {
            let Some(s_acc) = (match &self.companion {
                BinaryCompanion::Star(s2) => Some(&**s2),
                BinaryCompanion::PointMass { .. } => None,
            }) else {
                return Ok(());
            };
            // `binary/private/binary_irradiation.f90:51` reads cached
            // `(b% s_accretor% L_phot)*Lsun`.
            let lx = cached_photosphere_info(s_acc)?.l_lsun * LSUN;
            // `binary/private/binary_irradiation.f90:52`:
            // `4*pi*pow2(b% separation)`.
            self.controls
                .max_f_irr
                .min(lx / (4.0 * PI * spyres_math::pow2(self.separation)))
        } else {
            if self.controls.irrad_flux_at_std_distance <= 0.0 {
                return Ok(());
            }
            let ratio =
                self.controls.std_distance_for_irradiation / self.separation;
            self.controls.irrad_flux_at_std_distance * (ratio * ratio)
        };
        self.donor.controls.irradiation_flux = f_irr;
        self.donor.controls.column_depth_for_irradiation = col_depth;
        refresh_star_irradiation_heat(&mut self.donor);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inlist::controls::BinaryInlistControls;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    #[test]
    fn test_eval_irradiation_heat_matches_upstream_partial_cell_straddling() {
        let mut star = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS");
        let xmstar = star.mstar - star.m_center;
        let r0 = star.r[0];
        let f_irr = 1.0e12;
        // Case A: sigma_max smaller than half of cell 0 column depth still heats cell 0 proportionally.
        let dq_small = 0.25 * star.dq[0];
        let sigma_small = dq_small * xmstar / (4.0 * PI * r0 * r0);
        star.controls.irradiation_flux = f_irr;
        star.controls.column_depth_for_irradiation = sigma_small;
        refresh_star_irradiation_heat(&mut star);
        let eps_small = 0.25 * f_irr / sigma_small;
        let expected_0 = eps_small * (dq_small / star.dq[0]);
        assert!(
            (star.aux.irradiation_heat[0] - expected_0).abs()
                <= 1.0e-12 * expected_0.abs()
        );
        assert_eq!(star.aux.irradiation_heat[1], 0.0);

        // Case B: straddling cell 1 heats cell 0 fully and cell 1 by (irradiation_dq - xq1)/dq1.
        let dq_straddle = star.dq[0] + 0.4 * star.dq[1];
        let sigma_straddle = dq_straddle * xmstar / (4.0 * PI * r0 * r0);
        star.controls.column_depth_for_irradiation = sigma_straddle;
        refresh_star_irradiation_heat(&mut star);
        let eps_straddle = 0.25 * f_irr / sigma_straddle;
        let xq1 = 1.0 - star.q[1];
        let expected_1 = eps_straddle * (dq_straddle - xq1) / star.dq[1];
        assert!(
            (star.aux.irradiation_heat[0] - eps_straddle).abs()
                <= 1.0e-12 * eps_straddle.abs()
        );
        assert!(
            (star.aux.irradiation_heat[1] - expected_1).abs()
                <= 1.0e-12 * expected_1.abs()
        );
        assert_eq!(star.aux.irradiation_heat[2], 0.0);
    }

    #[test]
    fn test_adjust_irradiation_requires_and_reads_cached_accretor_photosphere()
    {
        let mut s1 = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun donor");
        spyres_star::io::report::set_phot_info(&mut s1);
        let s2 = s1.clone();
        let bctrl = BinaryInlistControls {
            evolve_both_stars: true,
            m1_msun: 1.0,
            m2_msun: 1.0,
            initial_period_in_days: 5.0,
            terminate_if_initial_overflow: false,
            use_accretor_luminosity_for_irrad: true,
            col_depth_for_eps_extra: 1.0,
            max_f_irr: 1.0e20,
            ..BinaryInlistControls::default()
        };
        let mut sys = BinarySystem::new_two_stars(s1, s2, 5.0, 0.0);
        sys.controls = bctrl;
        if let BinaryCompanion::Star(ref mut st2) = sys.companion {
            st2.photosphere = None;
        }
        assert!(matches!(
            sys.adjust_irradiation(),
            Err(StarError::InvalidInput(_))
        ));

        let s2_mut = match &mut sys.companion {
            BinaryCompanion::Star(st) => &mut **st,
            BinaryCompanion::PointMass { .. } => unreachable!(),
        };
        spyres_star::io::report::set_phot_info(s2_mut);
        let cached_s2 =
            spyres_star::io::report::cached_photosphere_info(s2_mut)
                .expect("cached s2");
        s2_mut.controls.tau_factor = 0.5;
        s2_mut.tau_base = 1.0e99;
        s2_mut.l_center = 16.0 * spyres_const::L_SUN;
        let live_s2 = spyres_star::io::report::eval_photosphere_info(s2_mut);
        assert_ne!(live_s2.l_lsun.to_bits(), cached_s2.l_lsun.to_bits());

        sys.adjust_irradiation().expect("adjust_irradiation");
        let expected_firr = (cached_s2.l_lsun * spyres_const::LSUN)
            / (4.0 * PI * spyres_math::pow2(sys.separation));
        assert_eq!(
            sys.donor.controls.irradiation_flux.to_bits(),
            expected_firr.to_bits()
        );
    }
}
