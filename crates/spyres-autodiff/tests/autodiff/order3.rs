// SPDX-License-Identifier: GPL-3.0-or-later
//! Analytical identity tests for
//! [`spyres_autodiff::AutoDiffReal2VarOrder3`].

#![allow(clippy::similar_names)]

use spyres_autodiff::kernels3;
use spyres_autodiff::{AutoDiffReal2VarOrder2, AutoDiffReal2VarOrder3};

fn assert_close(actual: f64, expected: f64, tol: f64) {
    let scale = 1.0_f64.max(expected.abs());
    let err = (actual - expected).abs() / scale;
    assert!(
        err <= tol,
        "actual={actual:.16e}, expected={expected:.16e}, rel={err:.3e}"
    );
}

#[test]
fn test_order3_polynomial_and_differentiate_operators_match_exact_partials() {
    // f(x, y) = x^3 * y^2 + 2.0 * x^2 * y^3
    let x0 = 1.7_f64;
    let y0 = 2.3_f64;
    let x = AutoDiffReal2VarOrder3::var1(x0);
    let y = AutoDiffReal2VarOrder3::var2(y0);
    let f = x.pow3() * y.pow2() + 2.0 * x.pow2() * y.pow3();

    let val = spyres_math::pow3(x0) * spyres_math::pow2(y0)
        + 2.0 * spyres_math::pow2(x0) * spyres_math::pow3(y0);
    let fx = 3.0 * spyres_math::pow2(x0) * spyres_math::pow2(y0)
        + 4.0 * x0 * spyres_math::pow3(y0);
    let fy = 2.0 * spyres_math::pow3(x0) * y0
        + 6.0 * spyres_math::pow2(x0) * spyres_math::pow2(y0);
    let fxx = 6.0 * x0 * spyres_math::pow2(y0) + 4.0 * spyres_math::pow3(y0);
    let fxy =
        6.0 * spyres_math::pow2(x0) * y0 + 12.0 * x0 * spyres_math::pow2(y0);
    let fyy = 2.0 * spyres_math::pow3(x0) + 12.0 * spyres_math::pow2(x0) * y0;
    let fxxx = 6.0 * spyres_math::pow2(y0);
    let fxxy = 12.0 * x0 * y0 + 12.0 * spyres_math::pow2(y0);
    let fxyy = 6.0 * spyres_math::pow2(x0) + 24.0 * x0 * y0;
    let fyyy = 12.0 * spyres_math::pow2(x0);

    assert_close(f.val, val, 1e-15);
    assert_close(f.d1val1, fx, 1e-15);
    assert_close(f.d1val2, fy, 1e-15);
    assert_close(f.d2val1, fxx, 1e-15);
    assert_close(f.d1val1_d1val2, fxy, 1e-15);
    assert_close(f.d2val2, fyy, 1e-15);
    assert_close(f.d3val1, fxxx, 1e-15);
    assert_close(f.d2val1_d1val2, fxxy, 1e-15);
    assert_close(f.d1val1_d2val2, fxyy, 1e-15);
    assert_close(f.d3val2, fyyy, 1e-15);

    let df_dx = f.differentiate_1();
    assert_close(df_dx.val, fx, 1e-15);
    assert_close(df_dx.d1val1, fxx, 1e-15);
    assert_close(df_dx.d1val2, fxy, 1e-15);
    assert_close(df_dx.d2val1, fxxx, 1e-15);
    assert_close(df_dx.d1val1_d1val2, fxxy, 1e-15);
    assert_close(df_dx.d2val2, fxyy, 1e-15);

    let df_dy = f.differentiate_2();
    assert_close(df_dy.val, fy, 1e-15);
    assert_close(df_dy.d1val1, fxy, 1e-15);
    assert_close(df_dy.d1val2, fyy, 1e-15);
    assert_close(df_dy.d2val1, fxxy, 1e-15);
    assert_close(df_dy.d1val1_d1val2, fxyy, 1e-15);
    assert_close(df_dy.d2val2, fyyy, 1e-15);
}

#[test]
fn test_order3_transcendental_quotient_and_pow_match_analytic_identities() {
    // f(x, y) = exp(0.5 * x) * ln(y) / sqrt(x)
    // Test via product of exp(0.5 * x - 0.5 * ln(x)) * ln(y) versus direct
    // quotient and sqrt.
    let x0 = 1.4_f64;
    let y0 = 2.1_f64;
    let x = AutoDiffReal2VarOrder3::var1(x0);
    let y = AutoDiffReal2VarOrder3::var2(y0);

    let f_direct = (x * 0.5).exp() * y.log() / x.sqrt();
    let f_equiv = (x * 0.5 - 0.5 * x.log()).exp() * y.log();

    assert_close(f_direct.val, f_equiv.val, 1e-14);
    assert_close(f_direct.d1val1, f_equiv.d1val1, 1e-14);
    assert_close(f_direct.d1val2, f_equiv.d1val2, 1e-14);
    assert_close(f_direct.d2val1, f_equiv.d2val1, 1e-14);
    assert_close(f_direct.d1val1_d1val2, f_equiv.d1val1_d1val2, 1e-14);
    assert_close(f_direct.d2val2, f_equiv.d2val2, 1e-14);
    assert_close(f_direct.d3val1, f_equiv.d3val1, 1e-14);
    assert_close(f_direct.d2val1_d1val2, f_equiv.d2val1_d1val2, 1e-14);
    assert_close(f_direct.d1val1_d2val2, f_equiv.d1val1_d2val2, 1e-14);
    assert_close(f_direct.d3val2, f_equiv.d3val2, 1e-14);

    // Also verify pow(x, y) against exp(y * ln(x))
    let p_direct = x.pow(y);
    let p_equiv = (y * x.log()).exp();
    assert_close(p_direct.val, p_equiv.val, 1e-14);
    assert_close(p_direct.d1val1, p_equiv.d1val1, 1e-14);
    assert_close(p_direct.d1val2, p_equiv.d1val2, 1e-14);
    assert_close(p_direct.d2val1, p_equiv.d2val1, 1e-14);
    assert_close(p_direct.d1val1_d1val2, p_equiv.d1val1_d1val2, 1e-14);
    assert_close(p_direct.d2val2, p_equiv.d2val2, 1e-14);
    assert_close(p_direct.d3val1, p_equiv.d3val1, 1e-14);
    assert_close(p_direct.d2val1_d1val2, p_equiv.d2val1_d1val2, 1e-14);
    assert_close(p_direct.d1val1_d2val2, p_equiv.d1val1_d2val2, 1e-14);
    assert_close(p_direct.d3val2, p_equiv.d3val2, 1e-14);
}

#[test]
fn test_order3_compose_binary_variable_substitution() {
    // Let F(u, v) = u^2 * v + u * v^2.
    // Substitute u = g1(x, y) = 3.0 * y^2, v = g2(x, y) = y.
    let y0 = 1.8_f64;
    let u = AutoDiffReal2VarOrder3::var1(3.0 * y0 * y0);
    let v = AutoDiffReal2VarOrder3::var2(y0);
    let f_uv = u.pow2() * v + u * v.pow2();

    let y = AutoDiffReal2VarOrder3::var2(y0);
    let g1 = 3.0 * y.pow2();
    let g2 = y;
    let composed = f_uv.compose_binary(g1, g2);
    let direct = g1.pow2() * g2 + g1 * g2.pow2();

    assert_close(composed.val, direct.val, 1e-15);
    assert_close(composed.d1val1, direct.d1val1, 1e-15);
    assert_close(composed.d1val2, direct.d1val2, 1e-15);
    assert_close(composed.d2val2, direct.d2val2, 1e-15);
    assert_close(composed.d3val2, direct.d3val2, 1e-15);
}

#[test]
fn test_order3_expm1_avoids_catastrophic_cancellation_near_zero() {
    let x0 = 1.0e-17_f64;
    let d3 = AutoDiffReal2VarOrder3::var1(x0).expm1();
    let expected_val = spyres_math::expm1(x0);
    let expected_deriv = spyres_math::exp(x0);

    assert_ne!(d3.val, 0.0);
    assert_eq!(d3.val.to_bits(), expected_val.to_bits());
    assert_eq!(d3.d1val1.to_bits(), expected_deriv.to_bits());
    assert_eq!(d3.d2val1.to_bits(), expected_deriv.to_bits());
    assert_eq!(d3.d3val1.to_bits(), expected_deriv.to_bits());
}

type UnaryEntry = (
    &'static str,
    fn(AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3,
    fn(AutoDiffReal2VarOrder2) -> AutoDiffReal2VarOrder2,
    fn(f64) -> (f64, f64, f64, f64),
    f64,
    f64,
);

#[test]
fn test_order3_unary_kernels_and_ops_match_order2_differentiate_and_chain_rule()
{
    macro_rules! urow {
        ($op:ident, $k:ident, $x0:expr, $y0:expr) => {
            (
                stringify!($op),
                |v: AutoDiffReal2VarOrder3| v.$op(),
                |v: AutoDiffReal2VarOrder2| v.$op(),
                kernels3::$k,
                $x0,
                $y0,
            )
        };
    }

    let entries: &[UnaryEntry] = &[
        urow!(sign, unary3_sign, 0.42, 0.31),
        urow!(abs, unary3_abs, -0.42, 0.15),
        urow!(sqrt, unary3_sqrt, 0.42, 0.31),
        urow!(safe_sqrt, unary3_safe_sqrt, 0.42, 0.31),
        urow!(exp, unary3_exp, 0.42, 0.31),
        urow!(expm1, unary3_expm1, 0.42, 0.31),
        urow!(exp10, unary3_exp10, 0.42, 0.31),
        urow!(powm1, unary3_powm1, 0.42, 0.31),
        urow!(log, unary3_log, 0.42, 0.31),
        urow!(safe_log, unary3_safe_log, 0.42, 0.31),
        urow!(log1p, unary3_log1p, 0.42, 0.31),
        urow!(log10, unary3_log10, 0.42, 0.31),
        urow!(safe_log10, unary3_safe_log10, 0.42, 0.31),
        urow!(log2, unary3_log2, 0.42, 0.31),
        urow!(sin, unary3_sin, 0.42, 0.31),
        urow!(cos, unary3_cos, 0.42, 0.31),
        urow!(tan, unary3_tan, 0.42, 0.31),
        urow!(sinpi, unary3_sinpi, 0.42, 0.31),
        urow!(cospi, unary3_cospi, 0.42, 0.31),
        urow!(tanpi, unary3_tanpi, 0.18, 0.11),
        urow!(sinh, unary3_sinh, 0.42, 0.31),
        urow!(cosh, unary3_cosh, 0.42, 0.31),
        urow!(tanh, unary3_tanh, 0.42, 0.31),
        urow!(asin, unary3_asin, 0.32, 0.15),
        urow!(acos, unary3_acos, 0.32, 0.15),
        urow!(atan, unary3_atan, 0.42, 0.31),
        urow!(asinpi, unary3_asinpi, 0.32, 0.15),
        urow!(acospi, unary3_acospi, 0.32, 0.15),
        urow!(atanpi, unary3_atanpi, 0.42, 0.31),
        urow!(asinh, unary3_asinh, 0.42, 0.31),
        urow!(acosh, unary3_acosh, 1.65, 0.31),
        urow!(atanh, unary3_atanh, 0.32, 0.15),
    ];

    for &entry in entries {
        verify_unary_order3_entry(entry);
    }
    verify_binary_and_power_order3_ops();
}

fn seed3(x0: f64, y0: f64) -> AutoDiffReal2VarOrder3 {
    let x = AutoDiffReal2VarOrder3::var1(x0);
    let y = AutoDiffReal2VarOrder3::var2(y0);
    x + 0.7 * y + 0.2 * x * y
}

fn seed2(x0: f64, y0: f64) -> AutoDiffReal2VarOrder2 {
    let x = AutoDiffReal2VarOrder2::var1(x0);
    let y = AutoDiffReal2VarOrder2::var2(y0);
    x + 0.7 * y + 0.2 * x * y
}

fn verify_unary_order3_entry((name, op3, op2, kernel3, x0, y0): UnaryEntry) {
    let u3 = seed3(x0, y0);
    let f3 = op3(u3);
    let f3_apply = u3.apply_unary(kernel3);
    let f2 = op2(seed2(x0, y0));

    for (a, b) in [
        (f3.val, f2.val),
        (f3.d1val1, f2.d1val1),
        (f3.d1val2, f2.d1val2),
        (f3.d2val1, f2.d2val1),
        (f3.d1val1_d1val2, f2.d1val1_d1val2),
        (f3.d2val2, f2.d2val2),
    ] {
        assert_close(a, b, 1e-13);
    }

    for (a, b) in [
        (f3.val, f3_apply.val),
        (f3.d1val1, f3_apply.d1val1),
        (f3.d1val2, f3_apply.d1val2),
        (f3.d2val1, f3_apply.d2val1),
        (f3.d1val1_d1val2, f3_apply.d1val1_d1val2),
        (f3.d2val2, f3_apply.d2val2),
        (f3.d3val1, f3_apply.d3val1),
        (f3.d2val1_d1val2, f3_apply.d2val1_d1val2),
        (f3.d1val1_d2val2, f3_apply.d1val1_d2val2),
        (f3.d3val2, f3_apply.d3val2),
    ] {
        assert_close(a, b, 1e-14);
    }

    let h = 1.0e-4_f64;
    let fx_p = op2(seed2(x0 + h, y0));
    let fx_m = op2(seed2(x0 - h, y0));
    let fy_p = op2(seed2(x0, y0 + h));
    let fy_m = op2(seed2(x0, y0 - h));
    for (label, actual, fd) in [
        ("d3val1", f3.d3val1, (fx_p.d2val1 - fx_m.d2val1) / (2.0 * h)),
        (
            "d2val1_d1val2",
            f3.d2val1_d1val2,
            (fy_p.d2val1 - fy_m.d2val1) / (2.0 * h),
        ),
        (
            "d1val1_d2val2",
            f3.d1val1_d2val2,
            (fx_p.d2val2 - fx_m.d2val2) / (2.0 * h),
        ),
        ("d3val2", f3.d3val2, (fy_p.d2val2 - fy_m.d2val2) / (2.0 * h)),
    ] {
        assert!(
            (actual - fd).abs() <= 1e-6 * 1.0_f64.max(fd.abs()),
            "{name} {label} mismatch: {actual} vs {fd}"
        );
    }
}

fn verify_binary_and_power_order3_ops() {
    let u3 = seed3(1.3, 0.8);
    let u2 = seed2(1.3, 0.8);
    assert_eq!(u3, AutoDiffReal2VarOrder3::from(u3.val));
    assert_eq!(u3, u3.val);
    assert!(u3 < u3 + 1.0);
    assert!(u3 < u3.val + 1.0);
    assert_close(
        u3.rpow(2.5).d3val1,
        (u3 * spyres_math::log(2.5)).exp().d3val1,
        1e-13,
    );
    assert_close(u3.powf(2.5).d3val2, (2.5 * u3.log()).exp().d3val2, 1e-13);
    assert_close(u3.powi(3).d3val1, u3.pow3().d3val1, 1e-14);
    assert_close(
        u3.pow4().d2val1_d1val2,
        (u3.pow2() * u3.pow2()).d2val1_d1val2,
        1e-13,
    );
    assert_close(u3.pow5().d3val2, (u3.pow4() * u3).d3val2, 1e-13);
    assert_close(u3.pow6().d3val1, (u3.pow3() * u3.pow3()).d3val1, 1e-13);
    assert_close(u3.pow7().d3val2, (u3.pow6() * u3).d3val2, 1e-13);
    assert_close(u3.pow8().d3val1, (u3.pow4() * u3.pow4()).d3val1, 1e-13);
    assert_close(u3.max(u3 - 1.0).d3val1, u3.d3val1, 1e-14);
    assert_close(u3.max_scalar(0.0).val, u2.max_scalar(0.0).val, 1e-14);
    assert_close(u3.min(u3 + 1.0).d3val1, u3.d3val1, 1e-14);
    assert_close(u3.min_scalar(10.0).val, u2.min_scalar(10.0).val, 1e-14);
    assert_close((u3 + 1.0).dim(u3).val, (u2 + 1.0).dim(u2).val, 1e-14);
    assert_close(u3.dim_scalar(0.5).d1val1, u2.dim_scalar(0.5).d1val1, 1e-14);
    let _ = kernels3::unary3_pown(1.3, 3);
    let _ = kernels3::unary3_pow_scalar(1.3, 2.5);
    let _ = kernels3::unary3_rpow_scalar(2.5, 1.3);
}
