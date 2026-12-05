// SPDX-License-Identifier: GPL-3.0-or-later
//! Intrinsic stellar wind evaluation and eccentric wind enhancement
//! adapter (`binary/private/binary_wind.f90:33-170`).

use std::cell::RefCell;

use spyres_star::inlist::runner::StarExtras;
use spyres_star::winds::winds::do_set_mdot_with_extras;
use spyres_star::{StarError, StarModel};

use crate::physics::edd_wind::eval_tout_wind_enhancement_orbit_averaged;
use crate::step::extras::{BinaryExtras, DefaultBinaryExtras};
use crate::system::jdot::star_photosphere_radius_cm;

pub(crate) struct StarWindExtrasAdapter<'a> {
    pub(crate) extras: RefCell<&'a mut dyn BinaryExtras>,
    pub(crate) star_idx: usize,
    pub(crate) ignore_rlof: bool,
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
/// [`spyres_star::winds::winds::do_set_mdot_with_extras`] (`F3-13`,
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
pub(crate) fn eval_star_intrinsic_wind_cgs_eccentric_with_b_r(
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

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_star::inlist::runner::StarExtras;

    /// The adapter hands the star upstream's `w` unclamped: the binary hook's
    /// `-w`, negated, with no `max(0)` (`star/private/winds.f90:172-189`).
    #[test]
    fn test_wind_adapter_passes_negative_w_unclamped() {
        struct SignedWind {
            ret: f64,
            seen_surface: Option<(f64, f64, f64, f64)>,
        }
        impl crate::step::extras::BinaryExtras for SignedWind {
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
        let star = spyres_star::load_zams_model(
            spyres_star::StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..spyres_star::StarControls::default()
            },
            spyres_star::StarJobControls::default(),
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
}
