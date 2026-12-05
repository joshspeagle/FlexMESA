use super::*;

/// A bicubic polynomial is reproduced by the 16-point fit.
#[test]
fn bicubic_polynomial_is_reproduced() {
    let f = |t: f64, r: f64| 1.0 + 0.5 * t - 0.25 * r + 0.125 * t * t * r;
    let mut it = Interpolator::new();
    for jj in 0..4 {
        for ii in 0..4 {
            let t = 4.0 + 0.05 * f64::from(ii);
            let r = -6.0 + 0.5 * f64::from(jj);
            it.add_point(t, r, f(t, r)).unwrap();
        }
    }
    let (t, r) = (4.07, -5.3);
    let v = it.evaluate(t, r).unwrap();
    assert!((v - f(t, r)).abs() < 1e-8, "{v} vs {}", f(t, r));
    let dt = it.evaluate_deriv(t, r, true, false).unwrap();
    assert!((dt - (0.5 + 0.25 * t * r)).abs() < 1e-6, "{dt}");
    let dr = it.evaluate_deriv(t, r, false, true).unwrap();
    assert!((dr - (-0.25 + 0.125 * t * t)).abs() < 1e-6, "{dr}");
}

#[test]
fn fewer_than_sixteen_points_stop() {
    let mut it = Interpolator::new();
    it.add_point(1.0, 1.0, 1.0).unwrap();
    assert!(matches!(it.evaluate(1.0, 1.0), Err(OpMonoError::Stop(_))));
}

#[test]
fn both_or_neither_derivative_stop() {
    let mut it = Interpolator::new();
    for p in 0..16_u32 {
        let t = f64::from(p % 4);
        let r = f64::from(p / 4);
        it.add_point(t, r, t + r).unwrap();
    }
    assert!(it.evaluate_deriv(0.5, 0.5, true, true).is_err());
    assert!(it.evaluate_deriv(0.5, 0.5, false, false).is_err());
}
