// SPDX-License-Identifier: GPL-3.0-or-later
//! User-supplied plasma screening (`other_screening`): the `Screen_Info`
//! context (`rates/public/rates_def.f90:722-752`), its setup
//! (`do_screen_set_context`, `rates/private/screen.f90:29-102`), and the hook
//! that replaces the built-in screening formula when installed
//! (`rates/public/rates_lib.f90:632-633, 837-838`).

use std::fmt;

use flexmesa_const::{AMU, PI4};

use crate::types::{RatesError, ScreenEval, ScreeningMode};

/// Temperature, density and composition context shared by every reaction's
/// screening evaluation at one cell (`type Screen_Info`,
/// `rates/public/rates_def.f90:722-752`). Temperatures in K, densities in
/// $\mathrm{g\,cm^{-3}}$; the `d*dt` and `d*dd` fields are partials with
/// respect to temperature and density.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(missing_docs)]
pub struct ScreenInfo {
    pub temp: f64,
    pub den: f64,
    pub log_t: f64,
    pub log_rho: f64,
    pub zbar: f64,
    pub abar: f64,
    pub z2bar: f64,
    pub zbar13: f64,
    pub z1pt58bar: f64,
    pub ytot: f64,
    pub rr: f64,
    pub tempi: f64,
    pub dtempi: f64,
    pub deni: f64,
    pub pp: f64,
    pub dppdt: f64,
    pub dppdd: f64,
    pub qlam0z: f64,
    pub qlam0zdt: f64,
    pub qlam0zdd: f64,
    pub taufac: f64,
    pub taufacdt: f64,
    pub xni: f64,
    pub dxnidd: f64,
    pub aa: f64,
    pub daadt: f64,
    pub daadd: f64,
    pub ntot: f64,
    pub a_e: f64,
}

impl ScreenInfo {
    /// Fills the context from the cell state (`do_screen_set_context`,
    /// `rates/private/screen.f90:57-100`), in upstream's order of operations.
    ///
    /// Upstream returns before writing anything when
    /// `screening_mode == no_screening` or `zbar == 0`
    /// (`rates/private/screen.f90:55`), leaving the context unset; callers
    /// must not read it in that case, so this function returns `None` there.
    ///
    /// Args: `y` and `iso_z158` are per-isotope molar abundances
    /// $Y_j = X_j / A_j$ and $Z_j^{1.58}$, each of length `num_isos`.
    #[must_use]
    #[allow(clippy::too_many_arguments, clippy::similar_names)]
    pub fn set_context(
        temp: f64,
        den: f64,
        log_t: f64,
        log_rho: f64,
        zbar: f64,
        abar: f64,
        z2bar: f64,
        screening_mode_is_none: bool,
        y: &[f64],
        iso_z158: &[f64],
    ) -> Option<Self> {
        const X13: f64 = 1.0 / 3.0;
        const CO2: f64 = X13 * 4.248_719e3;
        if screening_mode_is_none || zbar == 0.0 {
            return None;
        }
        let ytot = 1.0 / abar;
        let rr = den * ytot;
        let tempi = 1.0 / temp;
        let dtempi = -tempi * tempi;
        let deni = 1.0 / den;
        let mut qq = 0.0;
        for (&z158, &yj) in iso_z158.iter().zip(y) {
            if z158 == 0.0 {
                continue;
            }
            qq += z158 * yj;
        }
        let z1pt58bar = abar * qq;
        let zbar13 = flexmesa_math::pow(zbar, 1.0 / 3.0);

        let pp = (rr * tempi * (z2bar + zbar)).sqrt();
        let qq = 0.5 / pp * (z2bar + zbar);
        let dppdt = qq * rr * dtempi;
        let dppdd = qq * ytot * tempi;

        let qlam0z = 1.88e8 * tempi * pp;
        let qlam0zdt = 1.88e8 * (dtempi * pp + tempi * dppdt);
        let qlam0zdd = 1.88e8 * tempi * dppdd;

        let taufac = CO2 * flexmesa_math::pow(tempi, X13);
        let taufacdt = -X13 * taufac * tempi;

        let qq = rr * zbar;
        let xni = flexmesa_math::pow(qq, X13);
        let dxnidd = X13 * xni * deni;

        let aa = 2.27493e5 * tempi * xni;
        let daadt = 2.27493e5 * dtempi * xni;
        let daadd = 2.27493e5 * tempi * dxnidd;

        let ntot = den / (AMU * abar);
        let a_e = flexmesa_math::pow(3.0 / (PI4 * zbar * ntot), X13);
        Some(Self {
            temp,
            den,
            log_t,
            log_rho,
            zbar,
            abar,
            z2bar,
            zbar13,
            z1pt58bar,
            ytot,
            rr,
            tempi,
            dtempi,
            deni,
            pp,
            dppdt,
            dppdd,
            qlam0z,
            qlam0zdt,
            qlam0zdd,
            taufac,
            taufacdt,
            xni,
            dxnidd,
            aa,
            daadt,
            daadd,
            ntot,
            a_e,
        })
    }
}

/// User-defined screening factor for one reacting pair
/// (`other_screening_interface`, `rates/public/rates_def.f90:756-768`).
///
/// Installed through a star's `other_screening` with
/// `use_other_screening = .true.` (`star/private/net.f90:79-82`); when
/// installed it replaces the `screening_mode` formula for every pair
/// (`screening_option`, `rates/public/rates_lib.f90:632-633`).
pub trait OtherScreening: Send + Sync {
    /// Returns the screening factor and its temperature and density partials
    /// for reactants with charges `z1`, `z2` and mass numbers `a1`, `a2`.
    ///
    /// # Errors
    /// A non-zero upstream `ierr`, reported as [`RatesError`].
    fn other_screening(
        &self,
        sc: &ScreenInfo,
        z1: f64,
        z2: f64,
        a1: f64,
        a2: f64,
    ) -> Result<ScreenEval, RatesError>;

    /// Whether the hook may be called concurrently by a caller that
    /// evaluates cells in parallel. A caller evaluates cells one at a time on
    /// its own thread for a hook returning `false`; cells are independent,
    /// so results are unchanged.
    fn parallel_safe(&self) -> bool {
        true
    }
}

/// The screening a network evaluation uses: the `screening_mode` formula, or
/// the installed [`OtherScreening`] hook, which takes precedence exactly as
/// `associated(rates_other_screening)` does in `screening_option`
/// (`rates/public/rates_lib.f90:632-633`).
#[derive(Clone, Copy)]
pub struct Screening<'a> {
    /// Built-in formula used when no hook is installed.
    pub mode: ScreeningMode,
    /// Installed `other_screening` hook, if any.
    pub other: Option<&'a dyn OtherScreening>,
}

impl<'a> Screening<'a> {
    /// Screening by `mode`, replaced by `other` when it is `Some`.
    #[must_use]
    pub const fn new(
        mode: ScreeningMode,
        other: Option<&'a dyn OtherScreening>,
    ) -> Self {
        Self { mode, other }
    }

    /// Whether the context `Screen_Info` is left unset for this screening
    /// (`screening_mode == no_screening` at
    /// `rates/private/screen.f90:55`; the `other_screening` mode is not
    /// `no_screening`).
    #[must_use]
    pub fn is_no_screening(&self) -> bool {
        self.other.is_none() && self.mode == ScreeningMode::NoScreening
    }
}

impl From<ScreeningMode> for Screening<'_> {
    fn from(mode: ScreeningMode) -> Self {
        Self { mode, other: None }
    }
}

impl fmt::Debug for Screening<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Screening")
            .field("mode", &self.mode)
            .field("other", &self.other.map(|_| "other_screening"))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_set_context_returns_none_for_no_screening_or_zero_zbar() {
        let y = [0.7, 0.3 / 4.0];
        let z158 = [1.0, flexmesa_math::pow(2.0, 1.58)];
        assert!(ScreenInfo::set_context(
            1e7, 100.0, 7.0, 2.0, 1.1, 1.3, 1.5, true, &y, &z158
        )
        .is_none());
        assert!(ScreenInfo::set_context(
            1e7, 100.0, 7.0, 2.0, 0.0, 1.3, 1.5, false, &y, &z158
        )
        .is_none());
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn test_set_context_matches_screen_f90_formulas() {
        // Closed-form transcription of `screen.f90:57-100`.
        let (temp, den, zbar, abar, z2bar) = (1.5e7, 150.0, 1.2, 1.4, 1.7);
        let y = [0.7, 0.3 / 4.0];
        let z158 = [1.0, flexmesa_math::pow(2.0, 1.58)];
        let sc = ScreenInfo::set_context(
            temp, den, 7.176, 2.176, zbar, abar, z2bar, false, &y, &z158,
        )
        .unwrap();
        let rr = den * (1.0 / abar);
        let tempi = 1.0 / temp;
        let pp = (rr * tempi * (z2bar + zbar)).sqrt();
        assert_eq!(sc.ytot, 1.0 / abar);
        assert_eq!(sc.rr, rr);
        assert_eq!(sc.pp, pp);
        assert_eq!(sc.qlam0z, 1.88e8 * tempi * pp);
        assert_eq!(sc.z1pt58bar, abar * (z158[0] * y[0] + z158[1] * y[1]));
        assert_eq!(
            sc.xni,
            flexmesa_math::pow(rr * zbar, 1.0 / 3.0),
            "xni = (rr zbar)^(1/3)"
        );
        assert_eq!(sc.ntot, den / (AMU * abar));
        assert_eq!(sc.log_t, 7.176);
    }

    struct Unity;
    impl OtherScreening for Unity {
        fn other_screening(
            &self,
            _sc: &ScreenInfo,
            _z1: f64,
            _z2: f64,
            _a1: f64,
            _a2: f64,
        ) -> Result<ScreenEval, RatesError> {
            Ok(ScreenEval::UNSCREENED)
        }
    }

    #[test]
    fn test_screening_with_hook_is_not_no_screening() {
        let hook = Unity;
        let s = Screening::new(ScreeningMode::NoScreening, Some(&hook));
        assert!(!s.is_no_screening());
        let plain: Screening<'_> = ScreeningMode::NoScreening.into();
        assert!(plain.is_no_screening());
    }
}
