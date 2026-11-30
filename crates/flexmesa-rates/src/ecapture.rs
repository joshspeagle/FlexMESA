// SPDX-License-Identifier: GPL-3.0-or-later
//! Coulomb chemical-potential corrections (`DCW1973`, `SLR1982`, `PCR2009`),
//! electron screening shift (`Throwe1983`, `Itoh2002`), and on-the-fly Fermi-Dirac
//! phase-space weak rates (`eval_ecapture`, `eval_psi`, `coulomb.f90`).

use flexmesa_autodiff::AutoDiffReal2VarOrder1;
use flexmesa_chem::NuclideCatalog;
use flexmesa_const::{
    CLIGHT, FINE, KERG, KEV, LN2, ME, MEV_TO_ERGS, ONE_THIRD, PI, PI2,
};
use flexmesa_eos::gauss_fermi::dfermi;

use crate::loader::EcaptureTables;
use crate::types::{
    CoulombMuiOption, CoulombVsOption, RatesError, WeakRateEval,
};

/// Matches MESA `auto_diff_real_2var_order1` division (`x * powm1(y)` in
/// `auto_diff/private/auto_diff_real_2var_order1_module.f90:1214-1245`) in
/// `NumericsMode::Strict`.
#[inline]
fn ad_div(lhs: f64, rhs: f64) -> f64 {
    if flexmesa_math::numerics_mode() == flexmesa_math::NumericsMode::Strict {
        lhs * flexmesa_math::powm1(rhs)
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
    let game = ad_div(2.275e5 * flexmesa_math::pow(ye * den, ONE_THIRD), temp);
    let rs = 1.388 * flexmesa_math::pow(ye * den, -ONE_THIRD);

    match which_mui {
        CoulombMuiOption::None => 0.0,
        CoulombMuiOption::Dcw1973 => {
            // `rates/private/eval_coulomb.f90:95`:
            // `gamma = pow(Z,2d0/3d0) * cc% zbar * cc% gamma_e`, in that
            // order.
            let gam = flexmesa_math::pow(z, 2.0 / 3.0) * zbar * game;
            let zr = z / zbar;
            let zr_m13 = flexmesa_math::pow(zr, -ONE_THIRD);
            -zr * (gam * (0.9 + (0.2843 - 0.054 * zr_m13) * zr_m13)
                + (-9.0 / 16.0 + 0.460 * zr_m13))
        }
        CoulombMuiOption::Slr1982 => {
            // `eval_coulomb.f90:140-145`
            let gam = game * flexmesa_math::pow(z, 5.0 / 3.0);
            let gam14 = flexmesa_math::pow(gam, 0.25);
            -0.898004 * gam + 4.0 * 0.96786 * gam14
                - ad_div(4.0 * 0.220703, gam14)
                - 0.86097 * flexmesa_math::log(gam)
                - 2.52692
        }
        CoulombMuiOption::Pcr2009 => {
            // `eval_coulomb.f90:173-250`
            let gam = game * flexmesa_math::pow(z, 5.0 / 3.0);
            let a1 = -0.907347_f64;
            let a2 = 0.62849_f64;
            let a3 = -3.0_f64.sqrt() / 2.0 - a1 / a2.sqrt();
            let ga2 = ad_div(gam, a2);
            let fii = a1
                * ((gam * (a2 + gam)).sqrt()
                    - a2 * flexmesa_math::log(ga2.sqrt() + (1.0 + ga2).sqrt()))
                + 2.0 * a3 * (gam.sqrt() - flexmesa_math::atan(gam.sqrt()));
            let log_z = flexmesa_math::log(z);
            let a = 1.11 * flexmesa_math::pow(z, 0.475);
            let b = 0.2 + 0.078 * log_z * log_z;
            let nu = 1.16 + 0.08 * log_z;
            let cdh = (z / 3.0_f64.sqrt())
                * (flexmesa_math::pow(1.0 + z, 1.5)
                    - 1.0
                    - flexmesa_math::pow(z, 1.5));
            let ctf = 0.2513
                * flexmesa_math::pow(z, 7.0 / 3.0)
                * (1.0 - flexmesa_math::pow(z, -ONE_THIRD)
                    + 0.2 * flexmesa_math::pow(z, -0.5));
            let z_over_rs = ad_div(z, rs);
            let g1 = 1.0
                + ad_div(
                    0.78,
                    21.0 + game * flexmesa_math::pow(z_over_rs, 3.0),
                ) * ad_div(game, z).sqrt();
            let g2 = 1.0
                + ad_div(
                    ((z - 1.0) / 9.0)
                        * (1.0 + ad_div(1.0, 0.001 * z * z + 2.0 * game))
                        * flexmesa_math::pow(rs, 3.0),
                    1.0 + 6.0 * rs * rs,
                );
            let x = ad_div(0.014005, rs);
            let sq1x2 = (1.0 + x * x).sqrt();
            let h1 = ad_div(
                1.0,
                1.0 + flexmesa_math::pow(ad_div(x, sq1x2), 6.0)
                    * flexmesa_math::pow(z, -ONE_THIRD),
            );
            let h2 = ad_div(1.0, sq1x2);
            let fie = ad_div(
                -game
                    * (cdh * game.sqrt()
                        + ctf * a * flexmesa_math::pow(game, nu) * g1 * h1),
                1.0 + (b * game.sqrt()
                    + ad_div(a * g2 * flexmesa_math::pow(game, nu), rs))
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
    let rs = 1.388 * flexmesa_math::pow(ye * den, -ONE_THIRD);
    match which_vs {
        CoulombVsOption::None => 0.0,
        CoulombVsOption::Throwe1983 => 2.0 * z * FINE * (FINE / PI).sqrt(),
        CoulombVsOption::Itoh2002 => {
            let s = ad_div(flexmesa_math::log10(rs.max(1.0e-5)) + 3.0, 2.0);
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
                    acc += c * flexmesa_math::pow(s, i as f64);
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
fn coulomb_plasma_params_ad(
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
fn eval_mui_coulomb_ad(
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
            let gam = flexmesa_math::pow(z, 2.0 / 3.0) * zbar * game;
            let zr = z / zbar;
            let zr_m13 = flexmesa_math::pow(zr, -ONE_THIRD);
            -zr * (gam * (0.9 + (0.2843 - 0.054 * zr_m13) * zr_m13)
                + (-9.0 / 16.0 + 0.460 * zr_m13))
        }
        CoulombMuiOption::Slr1982 => {
            let gam = game * flexmesa_math::pow(z, 5.0 / 3.0);
            let gam14 = gam.powf(0.25);
            -0.898004 * gam + 4.0 * 0.96786 * gam14
                - (4.0 * 0.220703) / gam14
                - 0.86097 * gam.log()
                - 2.52692
        }
        CoulombMuiOption::Pcr2009 => {
            let gam = game * flexmesa_math::pow(z, 5.0 / 3.0);
            let a1 = -0.907347_f64;
            let a2 = 0.62849_f64;
            let a3 = -3.0_f64.sqrt() / 2.0 - a1 / a2.sqrt();
            let ga2 = gam / a2;
            let fii = a1
                * ((gam * (a2 + gam)).sqrt()
                    - a2 * (ga2.sqrt() + (1.0 + ga2).sqrt()).log())
                + 2.0 * a3 * (gam.sqrt() - gam.sqrt().atan());
            let log_z = flexmesa_math::log(z);
            let a = 1.11 * flexmesa_math::pow(z, 0.475);
            let b = 0.2 + 0.078 * log_z * log_z;
            let nu = 1.16 + 0.08 * log_z;
            let cdh = (z / 3.0_f64.sqrt())
                * (flexmesa_math::pow(1.0 + z, 1.5)
                    - 1.0
                    - flexmesa_math::pow(z, 1.5));
            let ctf = 0.2513
                * flexmesa_math::pow(z, 7.0 / 3.0)
                * (1.0 - flexmesa_math::pow(z, -ONE_THIRD)
                    + 0.2 * flexmesa_math::pow(z, -0.5));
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
                    + (x / sq1x2).powf(6.0)
                        * flexmesa_math::pow(z, -ONE_THIRD));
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
fn eval_vs_coulomb_ad(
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

/// `fd_integral` (`rates/private/eval_psi.f90:31-44`): the complete
/// Fermi-Dirac integral of order `dk` at `y` with `theta = 0`
/// (`eos_fermi_dirac_integral`), carried as an `auto_diff` value whose
/// derivatives are `dF_dy * dy`.
#[inline]
fn fd_integral(dk: f64, y: AutoDiffReal2VarOrder1) -> AutoDiffReal2VarOrder1 {
    let (fval, df_dy, _df_dz) = dfermi(dk, y.val, 0.0);
    AutoDiffReal2VarOrder1::new(fval, [df_dy * y.d1[0], df_dy * y.d1[1]])
}

/// `do_psi_Iec_and_Jec` (`rates/private/eval_psi.f90:47-91`): phase-space
/// integrals for electron capture.
///
/// # Errors
/// Returns [`RatesError::InvalidOption`] when `zeta > -beta`, where upstream
/// executes `stop "ECAPTURE:  zeta > -beta"` (`eval_psi.f90:68`, issue `#884`).
fn psi_iec_and_jec(
    beta: AutoDiffReal2VarOrder1,
    zeta: AutoDiffReal2VarOrder1,
    eta: AutoDiffReal2VarOrder1,
) -> Result<(AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder1), RatesError> {
    // `eval_psi.f90:68`: upstream stops the program here (#884).
    if zeta > -beta {
        return Err(RatesError::InvalidOption(format!(
            "ECAPTURE:  zeta > -beta (zeta = {:e}, beta = {:e}); MESA 26.4.1 \
             stops at rates/private/eval_psi.f90:68 (#884)",
            zeta.val, beta.val
        )));
    }
    let y = zeta + eta;
    let f5 = fd_integral(5.0, y);
    let f4 = fd_integral(4.0, y);
    let f3 = fd_integral(3.0, y);
    let f2 = fd_integral(2.0, y);
    let c3 = -2.0 * zeta;
    let c2 = zeta * zeta;
    let i = f4 + c3 * f3 + c2 * f2;
    let j = f5 + c3 * f4 + c2 * f3;
    Ok((i / beta.pow5(), j / beta.pow6()))
}

/// `do_psi_Iee_and_Jee` (`rates/private/eval_psi.f90:94-160`): phase-space
/// integrals for electron emission ($\beta^-$ decay).
///
/// # Errors
/// Returns [`RatesError::InvalidOption`] when `zeta < beta`, where upstream
/// executes `stop "ECAPTURE:  zeta < beta"` (`eval_psi.f90:114`, issue `#884`).
fn psi_iee_and_jee(
    beta: AutoDiffReal2VarOrder1,
    zeta: AutoDiffReal2VarOrder1,
    eta: AutoDiffReal2VarOrder1,
) -> Result<(AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder1), RatesError> {
    // `eval_psi.f90:114`: upstream stops the program here (#884).
    if zeta < beta {
        return Err(RatesError::InvalidOption(format!(
            "ECAPTURE:  zeta < beta (zeta = {:e}, beta = {:e}); MESA 26.4.1 \
             stops at rates/private/eval_psi.f90:114 (#884)",
            zeta.val, beta.val
        )));
    }
    let y = zeta - eta;
    let f5 = fd_integral(5.0, y);
    let f4 = fd_integral(4.0, y);
    let f3 = fd_integral(3.0, y);
    let f2 = fd_integral(2.0, y);
    let c3 = -2.0 * zeta;
    let c2 = zeta * zeta;
    let mut i = f4 + c3 * f3 + c2 * f2;
    let mut j = f5 + c3 * f4 + c2 * f3;

    let y = beta - eta;
    let f5 = fd_integral(5.0, y);
    let f4 = fd_integral(4.0, y);
    let f3 = fd_integral(3.0, y);
    let f2 = fd_integral(2.0, y);
    let f1 = fd_integral(1.0, y);
    let f0 = fd_integral(0.0, y);

    let c3 = 2.0 * zeta - 4.0 * beta;
    let c2 = 6.0 * beta * beta - 6.0 * beta * zeta + zeta * zeta;
    let c1 =
        -2.0 * beta * (2.0 * beta * beta - 3.0 * beta * zeta + zeta * zeta);
    let c0 = beta * beta * (beta - zeta) * (beta - zeta);
    i = i - (f4 + c3 * f3 + c2 * f2 + c1 * f1 + c0 * f0);

    let c4 = 3.0 * zeta - 5.0 * beta;
    let c3 = 10.0 * beta * beta - 12.0 * beta * zeta + 3.0 * zeta * zeta;
    let c2 = zeta * zeta * zeta - 9.0 * beta * zeta * zeta
        + 18.0 * beta * beta * zeta
        - 10.0 * beta * beta * beta;
    let c1 = beta * (5.0 * beta - 2.0 * zeta) * (beta - zeta) * (beta - zeta);
    // Fortran `-beta*beta*pow3(beta-zeta)` is `-(beta*beta*pow3(...))`;
    // negating the first factor instead gives the same bits.
    let c0 = -beta * beta * (beta - zeta).pow3();
    j = j - (f5 + c4 * f4 + c3 * f3 + c2 * f2 + c1 * f1 + c0 * f0);

    Ok((i / beta.pow5(), j / beta.pow6()))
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

/// The special weak-rate state that upstream keeps in `rates_def` globals:
/// `do_ecapture` (set from `use_special_weak_rates`,
/// `rates/public/rates_lib.f90:74`), the transitions and states loaded by
/// `load_ecapture_data` (`rates_lib.f90:81`), and `which_mui_coulomb` /
/// `which_vs_coulomb` (`star/job/run_star_support.f90:2053-2054`). Its
/// presence on a network means `do_ecapture = .true.`.
#[derive(Debug, Clone)]
pub struct SpecialWeakRates {
    /// States and transitions from `special_weak_{states,transitions}_file`.
    pub tables: EcaptureTables,
    /// `which_mui_coulomb` (`ion_coulomb_corrections`).
    pub which_mui: CoulombMuiOption,
    /// `which_vs_coulomb` (`electron_coulomb_corrections`).
    pub which_vs: CoulombVsOption,
}

impl SpecialWeakRates {
    /// Applies `do_eval_ecapture_reaction_info`
    /// (`rates/private/eval_ecapture.f90:32-310`) to one weaklib reaction
    /// `lhs -> rhs`.
    ///
    /// Returns `Ok(None)` where upstream leaves the weaklib values of the
    /// reaction untouched: when the electrons are not degenerate enough
    /// (`if (eta < 2*beta) return`, `eval_ecapture.f90:114`) or when the pair
    /// is not in the transitions dictionary (`eval_ecapture.f90:135-140`).
    ///
    /// # Errors
    /// Returns [`RatesError`] where upstream stops: a transition pair whose
    /// nuclide has no states entry (`eval_ecapture.f90:184-205`), a state
    /// index outside the states list, a reaction whose charge change is not
    /// $\pm 1$ (upstream then reads the uninitialised `Ie_ad`), or the
    /// `eval_psi.f90` stop conditions (`#884`).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_reaction(
        &self,
        cc: &CoulombInfo,
        lhs: &str,
        rhs: &str,
        t9: f64,
        etak: f64,
        d_etak_dln_t: f64,
        d_etak_dln_rho: f64,
    ) -> Result<Option<WeakRateEval>, RatesError> {
        eval_ecapture_reaction(
            &self.tables,
            self.which_mui,
            self.which_vs,
            Some(cc),
            lhs,
            rhs,
            t9,
            etak,
            d_etak_dln_t,
            d_etak_dln_rho,
        )
    }

    /// [`Self::eval_reaction`] for a caller whose `Coulomb_Info` is never
    /// filled, `eval1_weak_rate` (`net/private/net_derivs.f90:1582-1667`,
    /// used by `approx21` for the ni56 and co56 captures).
    ///
    /// # Errors
    /// As [`Self::eval_reaction`], and also when the Coulomb options would
    /// read the unset context (`DECISIONS #43`).
    pub fn eval_reaction_unset_coulomb(
        &self,
        lhs: &str,
        rhs: &str,
        t9: f64,
        etak: f64,
        d_etak_dln_t: f64,
        d_etak_dln_rho: f64,
    ) -> Result<Option<WeakRateEval>, RatesError> {
        eval_ecapture_reaction(
            &self.tables,
            self.which_mui,
            self.which_vs,
            None,
            lhs,
            rhs,
            t9,
            etak,
            d_etak_dln_t,
            d_etak_dln_rho,
        )
    }
}

/// `kT`, `mec2`, `beta` and the total electron chemical potential `eta`
/// (`rates/private/eval_ecapture.f90:97-111`).
fn ecapture_kt_beta_eta(
    t9: f64,
    etak: f64,
    d_etak_dln_t: f64,
    d_etak_dln_rho: f64,
) -> (
    AutoDiffReal2VarOrder1,
    f64,
    AutoDiffReal2VarOrder1,
    AutoDiffReal2VarOrder1,
) {
    let kt_val = 1.0e3 * KEV * t9; // in MeV
    let kt = AutoDiffReal2VarOrder1::new(kt_val, [kt_val, 0.0]);
    let mec2 = ME * CLIGHT * CLIGHT / MEV_TO_ERGS; // in MeV
    let beta = mec2 / kt;
    // the chemical potentials from the equation of state are kinetic,
    // so add in the rest mass terms
    let eta = AutoDiffReal2VarOrder1::new(
        etak + beta.val,
        [d_etak_dln_t + beta.d1[0], d_etak_dln_rho + beta.d1[1]],
    );
    (kt, mec2, beta, eta)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn eval_ecapture_reaction(
    tables: &EcaptureTables,
    which_mui: CoulombMuiOption,
    which_vs: CoulombVsOption,
    cc: Option<&CoulombInfo>,
    lhs_name: &str,
    rhs_name: &str,
    t9: f64,
    etak: f64,
    d_etak_dln_t: f64,
    d_etak_dln_rho: f64,
) -> Result<Option<WeakRateEval>, RatesError> {
    let (kt, mec2, beta, eta) =
        ecapture_kt_beta_eta(t9, etak, d_etak_dln_t, d_etak_dln_rho);

    // only evaluate this for really degenerate stuff (`eval_ecapture.f90:114`)
    if eta < 2.0 * beta {
        return Ok(None);
    }

    // `eval_ecapture.f90:135-140`: a reaction not in the ecapture module keeps
    // its weaklib values.
    let Some(trans) = tables.lookup_transitions(lhs_name, rhs_name) else {
        return Ok(None);
    };

    let nuclides = NuclideCatalog::builtin_ref();
    let nuclide = |name: &str| {
        nuclides
            .get_nuclide_index(name)
            .and_then(|id| nuclides.get_by_id(id))
            .ok_or_else(|| {
                RatesError::InvalidTableData(format!(
                    "ecapture: unknown nuclide '{name}'"
                ))
            })
    };
    let n_lhs = nuclide(lhs_name)?;
    let n_rhs = nuclide(rhs_name)?;

    // species charges (`eval_ecapture.f90:150-152`)
    #[allow(clippy::cast_precision_loss)]
    let z_lhs = n_lhs.z as f64;
    #[allow(clippy::cast_precision_loss)]
    let z_rhs = n_rhs.z as f64;

    // `eval_ecapture.f90:155-171`: `rxn_type = int(Z_lhs - Z_rhs)`; the
    // *atomic* mass excesses give the *nuclear* Q.
    #[allow(clippy::cast_possible_truncation)]
    let rxn_type = (z_lhs - z_rhs) as i64;
    let is_ecapture = match rxn_type {
        1 => true,
        -1 => false,
        _ => {
            // Upstream sets neither case and then reads `Ie_ad` / `Je_ad`
            // (`eval_ecapture.f90:243-248`): unset for the first reaction, and
            // the previous reaction's values after that (subroutine locals,
            // `DECISIONS #83` territory). No shipped transitions file reaches
            // this, so it is an explicit error (`DECISIONS #43`).
            return Err(RatesError::InvalidTableData(format!(
                "ecapture: '{lhs_name} -> {rhs_name}' changes Z by \
                 {rxn_type}, not +-1; MESA 26.4.1 reads uninitialised \
                 phase-space integrals here (eval_ecapture.f90:243-248)"
            )));
        }
    };
    let (qx, g_gm) = if is_ecapture {
        (
            n_lhs.mass_excess - n_rhs.mass_excess - mec2,
            flexmesa_math::exp(PI * FINE * z_lhs),
        )
    } else {
        (
            n_lhs.mass_excess - n_rhs.mass_excess + mec2,
            flexmesa_math::exp(PI * FINE * z_rhs),
        )
    };

    // left and right state info (`eval_ecapture.f90:182-205`); upstream stops
    // when either nuclide has no states entry.
    let states_lhs = tables.lookup_states(lhs_name).ok_or_else(|| {
        RatesError::InvalidTableData(format!(
            "ERROR: ecapture_states_number_dict (lhs states): no states for \
             '{lhs_name}' (ecapture_lhs {lhs_name}, ecapture_rhs {rhs_name})"
        ))
    })?;
    let states_rhs = tables.lookup_states(rhs_name).ok_or_else(|| {
        RatesError::InvalidTableData(format!(
            "ERROR: ecapture_states_number_dict (rhs states): no states for \
             '{rhs_name}'"
        ))
    })?;

    // Boltzmann factors, partition function and occupation probabilities of
    // the left-hand states (`eval_ecapture.f90:209-222`); `Eavg` only feeds
    // debug output upstream and is not formed.
    let bf: Vec<AutoDiffReal2VarOrder1> = states_lhs
        .iter()
        .map(|&(e, j)| (2.0 * j + 1.0) * (-e / kt).exp())
        .collect();
    let mut zpart = AutoDiffReal2VarOrder1::zero();
    for &b in &bf {
        zpart = zpart + b;
    }
    let ppi: Vec<AutoDiffReal2VarOrder1> =
        bf.iter().map(|&b| b / zpart).collect();

    // ion chemical potentials (in units of kT) and screening potential
    // (`eval_ecapture.f90:237-251`). `do_mui_coulomb` and `do_Vs_coulomb`
    // read `cc` only for an option other than `None`
    // (`eval_coulomb.f90:51-61`, `:76-90`). A caller that never fills its
    // `Coulomb_Info` (`eval1_weak_rate`, `net/private/net_derivs.f90:1597,
    // 1641-1642`) passes `None`: reading it would read unset memory upstream,
    // so that path is an error (`DECISIONS #43`, deferred `#894`).
    let unset_cc = CoulombInfo {
        zbar: 0.0,
        gamma_e: AutoDiffReal2VarOrder1::zero(),
        rs: AutoDiffReal2VarOrder1::zero(),
    };
    let cc = match cc {
        Some(cc) => cc,
        None if which_mui == CoulombMuiOption::None
            && which_vs == CoulombVsOption::None =>
        {
            &unset_cc
        }
        None => {
            return Err(RatesError::InvalidOption(format!(
                "special weak rate {lhs_name} -> {rhs_name} would read the \
                 Coulomb_Info that eval1_weak_rate never sets \
                 (net/private/net_derivs.f90:1597-1647, \
                 rates/private/eval_ecapture.f90:242-249); MESA 26.4.1 reads \
                 unset memory here (#894)"
            )));
        }
    };
    let mui_lhs =
        eval_mui_coulomb_ad(which_mui, cc.gamma_e, cc.rs, cc.zbar, z_lhs);
    let mui_rhs =
        eval_mui_coulomb_ad(which_mui, cc.gamma_e, cc.rs, cc.zbar, z_rhs);
    let delta_mui = mui_lhs - mui_rhs;
    let delta_q = delta_mui * kt;
    let vs = eval_vs_coulomb_ad(which_vs, cc.rs, z_lhs);
    let f_mue = 1.0 - vs;

    let mut lambda_ad = AutoDiffReal2VarOrder1::zero();
    let mut neutrino_ad = AutoDiffReal2VarOrder1::zero();

    // phase space integrals (`eval_ecapture.f90:258-284`)
    for &(si, sf, logft) in trans {
        let level = |states: &[(f64, f64)], idx: usize, side: &str| {
            idx.checked_sub(1)
                .and_then(|k| states.get(k))
                .map(|&(e, _)| e)
                .ok_or_else(|| {
                    RatesError::InvalidTableData(format!(
                        "ecapture {side} state index {idx} out of range \
                         (len={}) for '{lhs_name} -> {rhs_name}'",
                        states.len()
                    ))
                })
        };
        let ei = level(states_lhs, si, "initial")?;
        let ef = level(states_rhs, sf, "final")?;

        // energy difference, including electron rest mass
        let zeta = (qx + delta_q - ef + ei) / kt;

        let (ie_ad, je_ad) = if is_ecapture {
            psi_iec_and_jec(beta, zeta, f_mue * eta)?
        } else {
            psi_iee_and_jee(beta, zeta, f_mue * eta)?
        };

        // fermi-function correction factor
        let ie_ad = g_gm * ie_ad;
        let je_ad = g_gm * je_ad;

        // convert to rates; protect against 0s
        let ln2ft = LN2 * flexmesa_math::exp10(-logft);
        if ie_ad > 0.0 && je_ad > 0.0 {
            let pj = ppi[si - 1];
            lambda_ad = lambda_ad + ie_ad * ln2ft * pj;
            neutrino_ad = neutrino_ad + mec2 * je_ad * ln2ft * pj;
        }
    }

    let qneu_ad = if lambda_ad > 1.0e-30 {
        neutrino_ad / lambda_ad
    } else {
        AutoDiffReal2VarOrder1::zero()
    };

    // Q is the change in rest mass only (`eval_ecapture.f90:297-317`).
    let q = if is_ecapture { qx + mec2 } else { qx - mec2 };
    Ok(Some(WeakRateEval {
        lambda: lambda_ad.val,
        dlambda_dln_t: lambda_ad.d1[0],
        dlambda_dln_rho: lambda_ad.d1[1],
        q,
        dq_dln_t: 0.0,
        dq_dln_rho: 0.0,
        qneu: qneu_ad.val,
        dqneu_dln_t: qneu_ad.d1[0],
        dqneu_dln_rho: qneu_ad.d1[1],
    }))
}

/// Standalone pair evaluation used by the diagnostic wrappers below: the
/// Coulomb context is rebuilt from `temp = t9 * 1e9` and
/// `den = ye_rho / (zbar / abar)`, and a non-degenerate point returns
/// `lambda = 0` with the rest-mass `Q` instead of leaving weaklib values.
#[allow(clippy::too_many_arguments)]
fn eval_ecapture_pair_standalone(
    tables: &EcaptureTables,
    lhs_name: &str,
    rhs_name: &str,
    t9: f64,
    ye_rho: f64,
    eta_k: f64,
    d_etak_dln_t: f64,
    d_etak_dln_rho: f64,
    which_mui: CoulombMuiOption,
    which_vs: CoulombVsOption,
    zbar: f64,
    abar: f64,
) -> Result<WeakRateEval, RatesError> {
    let (_, _, _, _, _, q_tot) = tables.pair_data(lhs_name, rhs_name)?;
    let temp = t9 * 1.0e9;
    let den = ye_rho / (zbar / abar);
    let cc = coulomb_set_context(temp, den, zbar, abar);
    let ev = eval_ecapture_reaction(
        tables,
        which_mui,
        which_vs,
        Some(&cc),
        lhs_name,
        rhs_name,
        t9,
        eta_k,
        d_etak_dln_t,
        d_etak_dln_rho,
    )?;
    Ok(ev.unwrap_or(WeakRateEval {
        lambda: 0.0,
        dlambda_dln_t: 0.0,
        dlambda_dln_rho: 0.0,
        q: q_tot,
        dq_dln_t: 0.0,
        dq_dln_rho: 0.0,
        qneu: 0.0,
        dqneu_dln_t: 0.0,
        dqneu_dln_rho: 0.0,
    }))
}

/// Evaluates on-the-fly electron-capture and $\beta^-$-decay rates via exact
/// relativistic Fermi-Dirac phase-space integrals $I_{\mathrm{ec}}, J_{\mathrm{ec}},
/// I_{\mathrm{ee}}, J_{\mathrm{ee}}$ (`eval_ecapture.f90` and `eval_psi.f90`),
/// assuming zero kinetic degeneracy derivatives (`d_etak_dln_t = d_etak_dln_rho = 0`).
///
/// # Errors
/// Returns [`RatesError::UnknownWeakPair`] if `(lhs_name, rhs_name)` is not in
/// the special transitions catalog, or the errors of
/// [`SpecialWeakRates::eval_reaction`].
#[allow(clippy::too_many_arguments)]
pub fn eval_ecapture_pair(
    lhs_name: &str,
    rhs_name: &str,
    t9: f64,
    ye_rho: f64,
    eta_k: f64,
    which_mui: CoulombMuiOption,
    which_vs: CoulombVsOption,
    zbar: f64,
    abar: f64,
) -> Result<WeakRateEval, RatesError> {
    eval_ecapture_pair_with_derivs(
        lhs_name, rhs_name, t9, ye_rho, eta_k, 0.0, 0.0, which_mui, which_vs,
        zbar, abar,
    )
}

/// Evaluates on-the-fly electron-capture and $\beta^-$-decay rates with full
/// logarithmic temperature and density derivatives using custom nuclear state
/// and transition tables ([`EcaptureTables`]).
///
/// # Errors
/// Returns [`RatesError::UnknownWeakPair`] if `(lhs_name, rhs_name)` is not in
/// `tables`, [`RatesError::InvalidTableData`] if an isotope or state index is
/// invalid, or the errors of [`SpecialWeakRates::eval_reaction`].
#[allow(clippy::too_many_arguments)]
pub fn eval_ecapture_pair_with_tables(
    tables: &EcaptureTables,
    lhs_name: &str,
    rhs_name: &str,
    t9: f64,
    ye_rho: f64,
    eta_k: f64,
    d_etak_dln_t: f64,
    d_etak_dln_rho: f64,
    which_mui: CoulombMuiOption,
    which_vs: CoulombVsOption,
    zbar: f64,
    abar: f64,
) -> Result<WeakRateEval, RatesError> {
    eval_ecapture_pair_standalone(
        tables,
        lhs_name,
        rhs_name,
        t9,
        ye_rho,
        eta_k,
        d_etak_dln_t,
        d_etak_dln_rho,
        which_mui,
        which_vs,
        zbar,
        abar,
    )
}

/// Evaluates on-the-fly electron-capture and $\beta^-$-decay rates including full
/// logarithmic temperature and density derivatives (`dlambda_dln_t`,
/// `dlambda_dln_rho`, `dqneu_dln_t`, `dqneu_dln_rho`) using upstream MESA's
/// first-order two-variable dual arithmetic (`eval_ecapture.f90` and `eval_psi.f90`)
/// and the built-in [`EcaptureTables::builtin`] tables.
///
/// # Errors
/// Returns [`RatesError::UnknownWeakPair`] if `(lhs_name, rhs_name)` is not in
/// the built-in ecapture transitions catalog, [`RatesError::InvalidTableData`]
/// if an isotope or state index is invalid, or the errors of
/// [`SpecialWeakRates::eval_reaction`].
#[allow(clippy::too_many_arguments)]
pub fn eval_ecapture_pair_with_derivs(
    lhs_name: &str,
    rhs_name: &str,
    t9: f64,
    ye_rho: f64,
    eta_k: f64,
    d_etak_dln_t: f64,
    d_etak_dln_rho: f64,
    which_mui: CoulombMuiOption,
    which_vs: CoulombVsOption,
    zbar: f64,
    abar: f64,
) -> Result<WeakRateEval, RatesError> {
    eval_ecapture_pair_standalone(
        EcaptureTables::builtin(),
        lhs_name,
        rhs_name,
        t9,
        ye_rho,
        eta_k,
        d_etak_dln_t,
        d_etak_dln_rho,
        which_mui,
        which_vs,
        zbar,
        abar,
    )
}

/// Evaluates proton electron-capture (`rpen`, `spen`) and neutron positron-capture
/// (`rnep`, `snep`) rates and neutrino losses (`ecapnuc` in `rates/private/ratelib.f90`).
#[must_use]
pub fn eval_ecapnuc_rate(
    etakep: f64,
    temp: f64,
    rho: f64,
) -> (f64, f64, f64, f64) {
    const C2ME: f64 = ME * CLIGHT * CLIGHT;
    const K_DIV_C2ME: f64 = KERG / C2ME;
    const CMK5: f64 =
        K_DIV_C2ME * K_DIV_C2ME * K_DIV_C2ME * K_DIV_C2ME * K_DIV_C2ME;
    const CMK6: f64 = CMK5 * K_DIV_C2ME;
    const QN1: f64 = -2.071_644_6e-6;
    const QN2: f64 = 2.071_644_6e-6;
    const FT: f64 = 1_083.926_9;

    let t9 = temp * 1.0e-9;
    if t9 < 1.0e-3 || rho < 1.0e-9 || etakep < -50.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let eval_branch = |qn: f64, etael: f64, etaef: f64| -> (f64, f64) {
        let t5 = temp * temp * temp * temp * temp;
        let zetan = qn / KERG / temp;
        let eta = etaef - etael;
        let exeta = if eta <= 6.8e2 {
            flexmesa_math::exp(eta)
        } else {
            0.0
        };
        let etael2 = etael * etael;
        let etael3 = etael2 * etael;
        let etael4 = etael3 * etael;
        let etael5 = etael4 * etael;
        let zetan2 = zetan * zetan;
        let f0 = if eta <= 6.8e2 {
            flexmesa_math::log1p(exeta)
        } else {
            eta
        };

        let f1l = exeta;
        let f2l = 2.0 * f1l;
        let f3l = 6.0 * f1l;
        let f4l = 24.0 * f1l;
        let f5l = 120.0 * f1l;

        let (f1g, f2g, f3g, f4g, f5g) = if eta > 0.0 {
            let exmeta = flexmesa_math::exp(-eta);
            let eta2 = eta * eta;
            let eta3 = eta2 * eta;
            let eta4 = eta3 * eta;
            (
                0.5 * eta2 + 2.0 - exmeta,
                eta3 / 3.0 + 4.0 * eta + 2.0 * exmeta,
                0.25 * eta4 + 0.5 * PI2 * eta2 + 12.0 - 6.0 * exmeta,
                0.2 * eta4 * eta
                    + 2.0 * PI2 / 3.0 * eta3
                    + 48.0 * eta
                    + 24.0 * exmeta,
                eta4 * eta2 / 6.0
                    + 5.0 / 6.0 * PI2 * eta4
                    + 7.0 / 6.0 * PI2 * eta2
                    + 240.0
                    - 120.0 * exmeta,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0)
        };

        let fac3 = 2.0 * zetan + 4.0 * etael;
        let fac2 = 6.0 * etael2 + 6.0 * etael * zetan + zetan2;
        let fac1 = 4.0 * etael3 + 6.0 * etael2 * zetan + 2.0 * etael * zetan2;
        let fac0 = etael4 + 2.0 * zetan * etael3 + etael2 * zetan2;

        let rie1 = f4l + fac3 * f3l + fac2 * f2l + fac1 * f1l + fac0 * f0;
        let rie2 = f4g + fac3 * f3g + fac2 * f2g + fac1 * f1g + fac0 * f0;

        let facv4 = 5.0 * etael + 3.0 * zetan;
        let facv3 = 10.0 * etael2 + 12.0 * etael * zetan + 3.0 * zetan2;
        let facv2 = 10.0 * etael3
            + 18.0 * etael2 * zetan
            + 9.0 * etael * zetan2
            + zetan2 * zetan;
        let facv1 = 5.0 * etael4
            + 12.0 * etael3 * zetan
            + 9.0 * etael2 * zetan2
            + 2.0 * etael * zetan2 * zetan;
        let facv0 = etael5
            + 3.0 * etael4 * zetan
            + 3.0 * etael3 * zetan2
            + etael2 * zetan2 * zetan;
        let rjv1 = f5l
            + facv4 * f4l
            + facv3 * f3l
            + facv2 * f2l
            + facv1 * f1l
            + facv0 * f0;
        let rjv2 = f5g
            + facv4 * f4g
            + facv3 * f3g
            + facv2 * f2g
            + facv1 * f1g
            + facv0 * f0;

        if eta > 0.0 {
            (
                LN2 * CMK5 * t5 * rie2 / FT,
                LN2 * CMK6 * t5 * temp * rjv2 / FT,
            )
        } else {
            (
                LN2 * CMK5 * t5 * rie1 / FT,
                LN2 * CMK6 * t5 * temp * rjv1 / FT,
            )
        }
    };

    let etaef = etakep + C2ME / KERG / temp;
    let (rpen, spen) = eval_branch(QN1, QN2 / KERG / temp, etaef);
    let (rnep, snep) = eval_branch(QN2, C2ME / KERG / temp, -etaef);
    (rpen, rnep, spen, snep)
}
