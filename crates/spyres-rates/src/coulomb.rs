// SPDX-License-Identifier: GPL-3.0-or-later
//! Coulomb chemical-potential corrections (`DCW1973`, `SLR1982`, `PCR2009`),
//! electron screening shift (`Throwe1983`, `Itoh2002`), and plasma context
//! setup (`rates/private/{coulomb,eval_coulomb}.f90`).

use spyres_autodiff::AutoDiffReal2VarOrder1;
use spyres_const::{FINE, ONE_THIRD, PI};

use crate::types::{CoulombMuiOption, CoulombVsOption};

/// Matches MESA `auto_diff_real_2var_order1` division (`x * powm1(y)` in
/// `auto_diff/private/auto_diff_real_2var_order1_module.f90:1214-1245`) in
/// `NumericsMode::Strict`.
#[inline]
fn ad_div(lhs: f64, rhs: f64) -> f64 {
    if spyres_math::numerics_mode() == spyres_math::NumericsMode::Strict {
        lhs * spyres_math::powm1(rhs)
    } else {
        lhs / rhs
    }
}

/// Evaluates the dimensionless ion excess Coulomb chemical potential
/// $\mu_{\mathrm{I}} / (k_{\mathrm{B}} T)$ (`do_mui_coulomb` in `rates/private/coulomb.f90`).
#[must_use]
pub fn eval_mui_coulomb(
    which_mui: CoulombMuiOption,
    temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
    z: f64,
) -> f64 {
    if which_mui == CoulombMuiOption::None || z <= 0.0 {
        return 0.0;
    }
    let ye = zbar / abar;
    let game = ad_div(2.275e5 * spyres_math::pow(ye * den, ONE_THIRD), temp);
    let rs = 1.388 * spyres_math::pow(ye * den, -ONE_THIRD);

    match which_mui {
        CoulombMuiOption::None => 0.0,
        CoulombMuiOption::Dcw1973 => {
            // `rates/private/eval_coulomb.f90:95`:
            // `gamma = pow(Z,2d0/3d0) * cc% zbar * cc% gamma_e`, in that
            // order.
            let gam = spyres_math::pow(z, 2.0 / 3.0) * zbar * game;
            let zr = z / zbar;
            let zr_m13 = spyres_math::pow(zr, -ONE_THIRD);
            -zr * (gam * (0.9 + (0.2843 - 0.054 * zr_m13) * zr_m13)
                + (-9.0 / 16.0 + 0.460 * zr_m13))
        }
        CoulombMuiOption::Slr1982 => {
            // `eval_coulomb.f90:140-145`
            let gam = game * spyres_math::pow(z, 5.0 / 3.0);
            let gam14 = spyres_math::pow(gam, 0.25);
            -0.898004 * gam + 4.0 * 0.96786 * gam14
                - ad_div(4.0 * 0.220703, gam14)
                - 0.86097 * spyres_math::log(gam)
                - 2.52692
        }
        CoulombMuiOption::Pcr2009 => {
            // `eval_coulomb.f90:173-250`
            let gam = game * spyres_math::pow(z, 5.0 / 3.0);
            let a1 = -0.907347_f64;
            let a2 = 0.62849_f64;
            let a3 = -3.0_f64.sqrt() / 2.0 - a1 / a2.sqrt();
            let ga2 = ad_div(gam, a2);
            let fii = a1
                * ((gam * (a2 + gam)).sqrt()
                    - a2 * spyres_math::log(ga2.sqrt() + (1.0 + ga2).sqrt()))
                + 2.0 * a3 * (gam.sqrt() - spyres_math::atan(gam.sqrt()));
            let log_z = spyres_math::log(z);
            let a = 1.11 * spyres_math::pow(z, 0.475);
            let b = 0.2 + 0.078 * log_z * log_z;
            let nu = 1.16 + 0.08 * log_z;
            let cdh = (z / 3.0_f64.sqrt())
                * (spyres_math::pow(1.0 + z, 1.5)
                    - 1.0
                    - spyres_math::pow(z, 1.5));
            let ctf = 0.2513
                * spyres_math::pow(z, 7.0 / 3.0)
                * (1.0 - spyres_math::pow(z, -ONE_THIRD)
                    + 0.2 * spyres_math::pow(z, -0.5));
            let z_over_rs = ad_div(z, rs);
            let g1 = 1.0
                + ad_div(0.78, 21.0 + game * spyres_math::pow(z_over_rs, 3.0))
                    * ad_div(game, z).sqrt();
            let g2 = 1.0
                + ad_div(
                    ((z - 1.0) / 9.0)
                        * (1.0 + ad_div(1.0, 0.001 * z * z + 2.0 * game))
                        * spyres_math::pow(rs, 3.0),
                    1.0 + 6.0 * rs * rs,
                );
            let x = ad_div(0.014005, rs);
            let sq1x2 = (1.0 + x * x).sqrt();
            let h1 = ad_div(
                1.0,
                1.0 + spyres_math::pow(ad_div(x, sq1x2), 6.0)
                    * spyres_math::pow(z, -ONE_THIRD),
            );
            let h2 = ad_div(1.0, sq1x2);
            let fie = ad_div(
                -game
                    * (cdh * game.sqrt()
                        + ctf * a * spyres_math::pow(game, nu) * g1 * h1),
                1.0 + (b * game.sqrt()
                    + ad_div(a * g2 * spyres_math::pow(game, nu), rs))
                    * h2,
            );
            fii + fie
        }
    }
}

/// Evaluates the dimensionless electron screening potential shift $V_s$
/// (`do_vs_coulomb` in `rates/private/coulomb.f90`).
#[must_use]
pub fn eval_vs_coulomb(
    which_vs: CoulombVsOption,
    _temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
    z: f64,
) -> f64 {
    if which_vs == CoulombVsOption::None || z <= 0.0 {
        return 0.0;
    }
    let ye = zbar / abar;
    let rs = 1.388 * spyres_math::pow(ye * den, -ONE_THIRD);
    match which_vs {
        CoulombVsOption::None => 0.0,
        CoulombVsOption::Throwe1983 => 2.0 * z * FINE * (FINE / PI).sqrt(),
        CoulombVsOption::Itoh2002 => {
            let s = ad_div(spyres_math::log10(rs.max(1.0e-5)) + 3.0, 2.0);
            let coeffs = [
                0.0450861,
                0.00113078,
                0.00312104,
                0.000864302,
                0.0157214,
                0.0816962,
                0.0784921,
                -0.0680863,
                -0.0979967,
                0.0204907,
                0.0366713,
            ];
            let fj = if s == 0.0 {
                coeffs[0]
            } else {
                let mut acc = 0.0_f64;
                for (i, &c) in coeffs.iter().enumerate() {
                    acc += c * spyres_math::pow(s, i as f64);
                }
                acc
            };
            1.46e-2 * z * fj
        }
    }
}

#[inline]
fn coulomb_rs_ad(den: f64, zbar: f64, abar: f64) -> AutoDiffReal2VarOrder1 {
    let den_ad = AutoDiffReal2VarOrder1::new(den, [0.0, den]);
    let ye = zbar / abar;
    1.388 * (ye * den_ad).powf(-ONE_THIRD)
}

#[inline]
pub(crate) fn coulomb_plasma_params_ad(
    temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
) -> (AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder1) {
    let temp_ad = AutoDiffReal2VarOrder1::new(temp, [temp, 0.0]);
    let den_ad = AutoDiffReal2VarOrder1::new(den, [0.0, den]);
    let ye = zbar / abar;
    let ye_den = ye * den_ad;
    let game = (2.275e5 * ye_den.powf(ONE_THIRD)) / temp_ad;
    let rs = 1.388 * ye_den.powf(-ONE_THIRD);
    (game, rs)
}

#[inline]
pub(crate) fn eval_mui_coulomb_ad(
    which_mui: CoulombMuiOption,
    game: AutoDiffReal2VarOrder1,
    rs: AutoDiffReal2VarOrder1,
    zbar: f64,
    z: f64,
) -> AutoDiffReal2VarOrder1 {
    // `do_mui_coulomb` (`rates/private/eval_coulomb.f90:41-66`) has no
    // charge guard: every option is evaluated for any `Z`.
    match which_mui {
        CoulombMuiOption::None => AutoDiffReal2VarOrder1::zero(),
        CoulombMuiOption::Dcw1973 => {
            let gam = spyres_math::pow(z, 2.0 / 3.0) * zbar * game;
            let zr = z / zbar;
            let zr_m13 = spyres_math::pow(zr, -ONE_THIRD);
            -zr * (gam * (0.9 + (0.2843 - 0.054 * zr_m13) * zr_m13)
                + (-9.0 / 16.0 + 0.460 * zr_m13))
        }
        CoulombMuiOption::Slr1982 => {
            let gam = game * spyres_math::pow(z, 5.0 / 3.0);
            let gam14 = gam.powf(0.25);
            -0.898004 * gam + 4.0 * 0.96786 * gam14
                - (4.0 * 0.220703) / gam14
                - 0.86097 * gam.log()
                - 2.52692
        }
        CoulombMuiOption::Pcr2009 => {
            let gam = game * spyres_math::pow(z, 5.0 / 3.0);
            let a1 = -0.907347_f64;
            let a2 = 0.62849_f64;
            let a3 = -3.0_f64.sqrt() / 2.0 - a1 / a2.sqrt();
            let ga2 = gam / a2;
            let fii = a1
                * ((gam * (a2 + gam)).sqrt()
                    - a2 * (ga2.sqrt() + (1.0 + ga2).sqrt()).log())
                + 2.0 * a3 * (gam.sqrt() - gam.sqrt().atan());
            let log_z = spyres_math::log(z);
            let a = 1.11 * spyres_math::pow(z, 0.475);
            let b = 0.2 + 0.078 * log_z * log_z;
            let nu = 1.16 + 0.08 * log_z;
            let cdh = (z / 3.0_f64.sqrt())
                * (spyres_math::pow(1.0 + z, 1.5)
                    - 1.0
                    - spyres_math::pow(z, 1.5));
            let ctf = 0.2513
                * spyres_math::pow(z, 7.0 / 3.0)
                * (1.0 - spyres_math::pow(z, -ONE_THIRD)
                    + 0.2 * spyres_math::pow(z, -0.5));
            let z_over_rs = z / rs;
            let g1 = 1.0
                + (0.78 / (21.0 + game * z_over_rs.powf(3.0)))
                    * (game / z).sqrt();
            let g2 = 1.0
                + (((z - 1.0) / 9.0)
                    * (1.0 + 1.0 / (0.001 * z * z + 2.0 * game))
                    * rs.powf(3.0))
                    / (1.0 + 6.0 * rs * rs);
            let x = 0.014005 / rs;
            let sq1x2 = (1.0 + x * x).sqrt();
            let h1 = 1.0
                / (1.0
                    + (x / sq1x2).powf(6.0) * spyres_math::pow(z, -ONE_THIRD));
            let h2 = 1.0 / sq1x2;
            let fie = (-game
                * (cdh * game.sqrt() + ctf * a * game.powf(nu) * g1 * h1))
                / (1.0
                    + (b * game.sqrt() + (a * g2 * game.powf(nu)) / rs) * h2);
            fii + fie
        }
    }
}

#[inline]
pub(crate) fn eval_vs_coulomb_ad(
    which_vs: CoulombVsOption,
    rs: AutoDiffReal2VarOrder1,
    z: f64,
) -> AutoDiffReal2VarOrder1 {
    // `do_Vs_coulomb` (`rates/private/eval_coulomb.f90:271-293`) has no
    // charge guard.
    match which_vs {
        CoulombVsOption::None => AutoDiffReal2VarOrder1::zero(),
        CoulombVsOption::Throwe1983 => AutoDiffReal2VarOrder1::constant(
            2.0 * z * FINE * (FINE / PI).sqrt(),
        ),
        CoulombVsOption::Itoh2002 => {
            let rs_clamped = if rs.val < 1.0e-5 {
                AutoDiffReal2VarOrder1::constant(1.0e-5)
            } else {
                rs
            };
            let s = (rs_clamped.log10() + 3.0) / 2.0;
            let coeffs = [
                0.0450861,
                0.00113078,
                0.00312104,
                0.000864302,
                0.0157214,
                0.0816962,
                0.0784921,
                -0.0680863,
                -0.0979967,
                0.0204907,
                0.0366713,
            ];
            let fj = if s.val == 0.0 {
                AutoDiffReal2VarOrder1::constant(coeffs[0])
            } else {
                let mut acc = AutoDiffReal2VarOrder1::zero();
                for (i, &c) in coeffs.iter().enumerate() {
                    acc = c * s.powf(i as f64) + acc;
                }
                acc
            };
            1.46e-2 * z * fj
        }
    }
}

/// Evaluates the dimensionless ion excess Coulomb chemical potential
/// $\mu_{\mathrm{I}} / (k_{\mathrm{B}} T)$ and its logarithmic temperature and
/// density derivatives $(\mu_{\mathrm{I}}, \partial\mu_{\mathrm{I}}/\partial\ln T,
/// \partial\mu_{\mathrm{I}}/\partial\ln\rho)$ (`do_muI_coulomb` in
/// `rates/private/eval_coulomb.f90`).
#[must_use]
pub fn eval_mui_coulomb_with_derivs(
    which_mui: CoulombMuiOption,
    temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
    z: f64,
) -> (f64, f64, f64) {
    if which_mui == CoulombMuiOption::None || z <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let (game, rs) = coulomb_plasma_params_ad(temp, den, zbar, abar);
    let mu = eval_mui_coulomb_ad(which_mui, game, rs, zbar, z);
    (mu.val, mu.d1[0], mu.d1[1])
}

/// Evaluates the dimensionless electron screening potential shift $V_s$ and its
/// logarithmic temperature and density derivatives $(V_s, \partial V_s/\partial\ln T,
/// \partial V_s/\partial\ln\rho)$ (`do_Vs_coulomb` in `rates/private/eval_coulomb.f90`).
#[must_use]
pub fn eval_vs_coulomb_with_derivs(
    which_vs: CoulombVsOption,
    _temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
    z: f64,
) -> (f64, f64, f64) {
    if which_vs == CoulombVsOption::None || z <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let rs = coulomb_rs_ad(den, zbar, abar);
    let vs = eval_vs_coulomb_ad(which_vs, rs, z);
    (vs.val, vs.d1[0], vs.d1[1])
}

/// The Coulomb context `Coulomb_Info` (`rates/public/rates_def.f90:848-859`)
/// as filled by `do_coulomb_set_context` (`rates/private/coulomb.f90:33-70`);
/// only the fields read by `eval_coulomb.f90` are kept.
#[derive(Debug, Clone, Copy)]
pub struct CoulombInfo {
    /// Mean nuclear charge $\bar{Z}$ (`cc% zbar`).
    pub zbar: f64,
    /// Electron coupling parameter $\Gamma_e$ with `(lnT, lnRho)` derivatives
    /// (`cc% gamma_e`).
    pub gamma_e: AutoDiffReal2VarOrder1,
    /// Electron-sphere radius $r_s$ with `(lnT, lnRho)` derivatives (`cc% rs`).
    pub rs: AutoDiffReal2VarOrder1,
}

/// Fills a [`CoulombInfo`] from the net's `(temp, rho, zbar, abar)`
/// (`coulomb_set_context` called from `net/private/net_eval.f90:704`, body in
/// `rates/private/coulomb.f90:33-70`).
#[must_use]
pub fn coulomb_set_context(
    temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
) -> CoulombInfo {
    let (gamma_e, rs) = coulomb_plasma_params_ad(temp, den, zbar, abar);
    CoulombInfo { zbar, gamma_e, rs }
}
