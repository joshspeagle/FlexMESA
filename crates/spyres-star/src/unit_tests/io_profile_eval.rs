// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `io/profile/eval.rs`.

use crate::io::history::MesaCellValue;
use crate::io::report::{csound_face_at, safe_log10, StepReportContext};
use crate::state::model::StarModel;
use spyres_const::{L_SUN, M_SUN, R_SUN, SECDAY, TWO_PI};
use spyres_eos::I_DE_DRHO;

use crate::io::profile::columns::parse_star_profile_columns;
use crate::io::profile::eval::*;
use crate::io::profile::writer::format_star_profile_text;
use spyres_const::STANDARD_CGRAV;

fn eval_float(
    name: &'static str,
    model: &StarModel,
    ctx: &StepReportContext,
    prefixes: &ProfilePrefixCache,
    k: usize,
) -> f64 {
    match eval_profile_scalar(name, model, ctx, prefixes, k) {
        MesaCellValue::Float(v) => v,
        MesaCellValue::Int(v) => v as f64,
    }
}

#[test]
fn test_eval_profile_scalar_supports_train9_astero_and_solar_columns() {
    let col_text = "\
dE_dRho
ergs_mdot
ergs_error
ergs_eps_grav_plus_eps_mdot
brunt_A
brunt_N2_dimensionless
brunt_N_dimensionless
brunt_frequency
log_brunt_nu
log_lamb_Sl1
log_lamb_Sl2
log_lamb_Sl3
log_lamb_Sl10
acoustic_r_div_R_phot
";
    let specs = parse_star_profile_columns(col_text, None)
        .expect("all 14 newly wired profile columns must parse");
    assert_eq!(specs.len(), 14);

    let mut model = StarModel::new(
        2,
        vec![1],
        crate::StarJobControls::default(),
        crate::StarControls::default(),
    );
    model.controls.calculate_brunt_n2 = true;
    model.mstar = M_SUN;
    model.dt = 1.0e5;
    model.m = vec![M_SUN, 0.5 * M_SUN];
    model.m_grav = vec![M_SUN, 0.5 * M_SUN];
    model.dm = vec![0.5 * M_SUN, 0.5 * M_SUN];
    model.dq = vec![0.5, 0.5];
    model.r = vec![R_SUN, 0.5 * R_SUN];
    model.r_center = 0.0;
    model.t = vec![5777.0, 1.0e6];
    model.rho = vec![1.0e-7, 1.0];
    model.lum = vec![L_SUN, 0.8 * L_SUN];
    model.teff = 5777.0;
    model.opacity = vec![0.5, 1.0];
    model.tau = vec![1.0, 2.0];
    model.csound = vec![1.0e6, 2.0e6];
    model.cgrav = vec![STANDARD_CGRAV, STANDARD_CGRAV];
    model.grav = vec![2.74e4, 5.48e4];
    model.eos_res[0][I_DE_DRHO] = -1.25e12;
    model.eos_res[1][I_DE_DRHO] = 3.5e13;
    model.eps_mdot = vec![2.5, -1.5];
    model.eps_grav_ad[0].val = 7.5;
    model.eps_grav_ad[1].val = 4.5;
    model.aux.ergs_error = vec![1.25e32, -2.5e31];
    model.brunt_n2 = vec![4.0e-6, -9.0e-6];

    let ctx =
        StepReportContext::compute(&model).expect("StepReportContext::compute");
    let prefixes = ProfilePrefixCache::build(&model, &ctx, &specs);
    let omega_dyn2 =
        3.0 * model.cgrav[0] * model.m_grav[0] / spyres_math::pow3(model.r[0]);

    // Zone 0 (positive N^2, surface photosphere at r[0] since tau[0] >= 2/3).
    assert!(
        (eval_float("dE_dRho", &model, &ctx, &prefixes, 0) + 1.25e12).abs()
            <= 1e-12
    );
    assert!(
        (eval_float("ergs_mdot", &model, &ctx, &prefixes, 0)
            - 2.5 * 0.5 * M_SUN * 1.0e5)
            .abs()
            <= 1e-12 * (2.5 * 0.5 * M_SUN * 1.0e5)
    );
    assert!(
        (eval_float("ergs_error", &model, &ctx, &prefixes, 0) - 1.25e32).abs()
            <= 1e-12
    );
    assert!(
        (eval_float("ergs_eps_grav_plus_eps_mdot", &model, &ctx, &prefixes, 0)
            - 10.0 * 0.5 * M_SUN * 1.0e5)
            .abs()
            <= 1e-12 * (10.0 * 0.5 * M_SUN * 1.0e5)
    );
    let expected_a0 = 4.0e-6 * R_SUN / 2.74e4;
    assert!(
        (eval_float("brunt_A", &model, &ctx, &prefixes, 0) - expected_a0).abs()
            <= 1e-12
    );
    let expected_n2_dim0 = 4.0e-6 / omega_dyn2;
    assert!(
        (eval_float("brunt_N2_dimensionless", &model, &ctx, &prefixes, 0)
            - expected_n2_dim0)
            .abs()
            <= 1e-12
    );
    assert!(
        (eval_float("brunt_N_dimensionless", &model, &ctx, &prefixes, 0)
            - expected_n2_dim0.sqrt())
        .abs()
            <= 1e-12
    );
    let expected_freq0 = (SECDAY / TWO_PI) * 4.0e-6_f64.sqrt();
    assert!(
        (eval_float("brunt_frequency", &model, &ctx, &prefixes, 0)
            - expected_freq0)
            .abs()
            <= 1e-12
    );
    let expected_log_nu0 = safe_log10((1.0e6 / TWO_PI) * 4.0e-6_f64.sqrt());
    assert!(
        (eval_float("log_brunt_nu", &model, &ctx, &prefixes, 0)
            - expected_log_nu0)
            .abs()
            <= 1e-12
    );

    let cs_f1 = csound_face_at(&model, 1);
    for (col, l_fac) in [
        ("log_lamb_Sl1", 2.0_f64),
        ("log_lamb_Sl2", 6.0_f64),
        ("log_lamb_Sl3", 12.0_f64),
        ("log_lamb_Sl10", 110.0_f64),
    ] {
        let expected =
            safe_log10((1.0e6 / TWO_PI) * l_fac.sqrt() * cs_f1 / model.r[1]);
        assert!(
            (eval_float(col, &model, &ctx, &prefixes, 1) - expected).abs()
                <= 1e-12
        );
    }

    // Zone 1 (negative N^2: dimensionless N^2 and A keep sign; frequency clamps at 0).
    let expected_a1 = -9.0e-6 * (0.5 * R_SUN) / 5.48e4;
    assert!(
        (eval_float("brunt_A", &model, &ctx, &prefixes, 1) - expected_a1).abs()
            <= 1e-12
    );
    assert!(
        (eval_float("brunt_N2_dimensionless", &model, &ctx, &prefixes, 1)
            - (-9.0e-6 / omega_dyn2))
            .abs()
            <= 1e-12
    );
    assert_eq!(
        eval_float("brunt_N_dimensionless", &model, &ctx, &prefixes, 1),
        0.0
    );
    assert_eq!(
        eval_float("brunt_frequency", &model, &ctx, &prefixes, 1),
        0.0
    );
    assert_eq!(
        eval_float("log_brunt_nu", &model, &ctx, &prefixes, 1),
        safe_log10(0.0)
    );

    // Acoustic radius fraction: 1.0 at r_phot = r[0], dr1/cs1 / (dr0/cs0 + dr1/cs1) at zone 1.
    assert!(
        (eval_float("acoustic_r_div_R_phot", &model, &ctx, &prefixes, 0) - 1.0)
            .abs()
            <= 1e-12
    );
    let t0 = (0.5 * R_SUN) / 1.0e6;
    let t1 = (0.5 * R_SUN) / 2.0e6;
    assert!(
        (eval_float("acoustic_r_div_R_phot", &model, &ctx, &prefixes, 1)
            - (t1 / (t0 + t1)))
            .abs()
            <= 1e-12
    );

    let rendered = format_star_profile_text(&model, &specs);
    assert!(rendered.contains("acoustic_r_div_R_phot"));
    assert!(rendered.contains("ergs_eps_grav_plus_eps_mdot"));

    // Gated on calculate_Brunt_N2 = false.
    model.controls.calculate_brunt_n2 = false;
    for col in [
        "brunt_A",
        "brunt_N2_dimensionless",
        "brunt_N_dimensionless",
        "brunt_frequency",
        "log_brunt_nu",
    ] {
        assert_eq!(eval_float(col, &model, &ctx, &prefixes, 0), 0.0);
    }
}
