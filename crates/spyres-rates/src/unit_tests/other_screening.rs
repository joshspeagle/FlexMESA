// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `crate::other_screening`.

use spyres_const::AMU;

use crate::{
    OtherScreening, RatesError, ScreenEval, ScreenInfo, Screening,
    ScreeningMode,
};

#[test]
fn test_set_context_returns_none_for_no_screening_or_zero_zbar() {
    let y = [0.7, 0.3 / 4.0];
    let z158 = [1.0, spyres_math::pow(2.0, 1.58)];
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
    let z158 = [1.0, spyres_math::pow(2.0, 1.58)];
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
        spyres_math::pow(rr * zbar, 1.0 / 3.0),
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
