// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `init/zams.rs`.

use crate::controls::{StarControls, StarJobControls};
use crate::init::zams::*;
use spyres_const::M_SUN;

#[test]
fn test_builtin_zams_catalog_loads_full_mesa_grid_and_interpolates_0p08_to_100_msun(
) {
    let cat = ZamsCatalog::builtin();
    assert_eq!(cat.models.len(), 35);
    assert!((cat.initial_z - 0.02).abs() <= 1.0e-15);
    assert!((cat.initial_y - 0.28).abs() <= 1.0e-15);
    assert!((cat.models[0].m_msun - 0.12589254117941673).abs() <= 1.0e-12);
    assert!(
        (cat.models.last().unwrap().m_msun - 316.22776601683796).abs()
            <= 1.0e-10
    );

    if let Some(ascii_path) = spyres_utils::require_mesa_test_input_path(
        "data/star_data/zams_models/zams_z2m2_y28.data",
    ) {
        let text = std::fs::read_to_string(&ascii_path)
            .expect("read zams_z2m2_y28.data");
        let parsed = ZamsCatalog::parse_ascii(&text).expect("parse_ascii zams");
        assert_eq!(parsed.models.len(), cat.models.len());
        for (a, b) in cat.models.iter().zip(parsed.models.iter()) {
            assert!((a.m_msun - b.m_msun).abs() <= 1.0e-14 * a.m_msun);
            assert_eq!(a.index_m_msun.to_bits(), b.index_m_msun.to_bits());
            assert_eq!(a.nz, b.nz);
            assert_eq!(a.lnd, b.lnd);
            assert_eq!(a.ln_t, b.ln_t);
        }
    }

    // Upstream `get1_zams_model` (`star/private/init_model.f90:221-228`)
    // clamps masses below the catalog minimum (`m_min = 0.12589254`) to
    // entry 0 (`nz = 3777`, `initial_mass = m_min`) instead of returning an
    // out-of-range error (replaces old non-upstream `InvalidInput` check).
    for &m_msun in &[0.08, 0.10] {
        let controls = StarControls {
            initial_mass: m_msun,
            initial_z: 0.02,
            ..StarControls::default()
        };
        let model = load_zams_model(controls, StarJobControls::default())
            .expect("sub-grid ZAMS mass clamps to minimum entry");
        assert_eq!(model.model_number, 0);
        assert_eq!(model.nz, cat.models[0].nz);
        assert_eq!(model.controls.initial_mass, cat.models[0].index_m_msun);
        assert_eq!(model.mstar, cat.models[0].index_m_msun * M_SUN);
    }
    let (mut prev_l, mut prev_r) = (0.0_f64, 0.0_f64);
    for &m_msun in &[0.13, 0.2, 0.5, 1.0, 2.0, 4.0, 10.0, 50.0, 100.0, 300.0] {
        let controls = StarControls {
            initial_mass: m_msun,
            initial_z: 0.02,
            ..StarControls::default()
        };
        let model = load_zams_model(controls, StarJobControls::default())
            .expect("load_zams_model across 0.13..=300 Msun");
        assert_eq!(model.model_number, 0);
        assert!(model.nz >= 1980);
        assert!((model.mstar - m_msun * M_SUN).abs() <= 1.0e-12 * model.mstar);
        assert!((model.dq.iter().sum::<f64>() - 1.0).abs() <= 1.0e-13);
        let (l_lsun, r_rsun) = (model.surface_l_lsun(), model.surface_r_rsun());
        assert!(l_lsun.is_finite() && l_lsun > prev_l);
        assert!(r_rsun.is_finite() && r_rsun > prev_r);
        (prev_l, prev_r) = (l_lsun, r_rsun);
    }
}

#[test]
fn test_interp_q_uses_piecewise_linear_top_down_face_q_without_outer_clamp() {
    // Outer zones with tiny dq ~ 1e-12 must match upstream linear face-q
    // interpolation (`star/private/star_utils.f90:729-733, 1232-1265`)
    // without artificial abscissa shifting.
    let dq1 = [1.0e-12, 2.0e-12, 0.5 - 3.0e-12, 0.5];
    let v1 = [10.0, 20.0, 40.0, 80.0];
    let dq2 = [0.5e-12, 1.5e-12, 0.25, 0.75 - 2.0e-12];
    let out = interp_q(&dq1, &v1, &dq2).expect("interp_q");
    assert_eq!(out.len(), dq2.len());
    // k=0: q2[0] = 1.0 falls in [q1[1], q1[0]] where q1[1] = 1.0 - dq1[0],
    // so upstream's `(1.0 - q1[1]) / dq1[0]` reflects IEEE-754 rounding
    // when dq1[0] ~ 1e-12 (`star_utils.f90:729-733, 1256`).
    let q1_1 = 1.0 - dq1[0];
    let alfa0 = (1.0 - q1_1) / dq1[0];
    let expected0 = alfa0 * v1[0] + (1.0 - alfa0) * v1[1];
    assert_eq!(out[0].to_bits(), expected0.to_bits());
    // Exact binary-representable dq1[0] gives exact v1[0] at k=0.
    let out_exact = interp_q(&[0.25, 0.75], &[10.0, 20.0], &[0.25, 0.75])
        .expect("interp_q exact");
    assert_eq!(out_exact[0], 10.0);
    // k=1: q2[1] = 1 - 0.5e-12 lies halfway in [q1[1], q1[0]]
    let alfa1 = ((1.0 - dq2[0]) - q1_1) / dq1[0];
    let expected1 = alfa1 * v1[0] + (1.0 - alfa1) * v1[1];
    assert!((out[1] - expected1).abs() <= 1.0e-14);
    // k=2: q2[2] = 1 - 2e-12 lies halfway in [q1[2], q1[1]]
    let q1_2 = q1_1 - dq1[1];
    let alfa2 = ((1.0 - dq2[0] - dq2[1]) - q1_2) / dq1[1];
    let expected2 = alfa2 * v1[1] + (1.0 - alfa2) * v1[2];
    assert!((out[2] - expected2).abs() <= 1.0e-14);
    // k=3: q2[3] = 0.75 - 2e-12 > q1[3] = 0.5, lies inside [q1[3], q1[2]]
    let q2_3 = (1.0 - dq2[0] - dq2[1]) - dq2[2];
    let q1_3 = q1_2 - dq1[2];
    let alfa3 = (q2_3 - q1_3) / dq1[2];
    let expected3 = alfa3 * v1[2] + (1.0 - alfa3) * v1[3];
    assert!((out[3] - expected3).abs() <= 1.0e-14);

    // Center clamp (`qval <= q1[nz1 - 1]` -> `v1[nz1 - 1]`)
    let dq_center = [0.6, 0.4];
    let out_c = interp_q(&dq1, &v1, &dq_center).expect("interp_q center");
    assert_eq!(out_c[1], v1[3]);
}

#[test]
fn test_zams_1p5_msun_uses_8_decimal_index_masses_and_model_number_zero() {
    let cat = ZamsCatalog::builtin();
    let e1 = &cat.models[10];
    let e2 = &cat.models[11];
    assert_eq!(e1.index_m_msun, 1.25892541);
    assert_eq!(e2.index_m_msun, 1.58489319);
    assert_eq!(e1.nz, 2402);
    assert_eq!(e2.nz, 2490);

    let model = load_zams_model(
        StarControls {
            initial_mass: 1.5,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.5 Msun ZAMS");
    assert_eq!(model.model_number, 0);
    assert_eq!(model.nz, 2402);

    // Verify exact bit-for-bit match against upstream formula with
    // 8-decimal index-table masses (`init_model.f90:210, 254, 444-446`)
    // and `interp_q` (`star_utils.f90:729-733, 1256`), matching MESA
    // 26.4.1 Model 0 zone 1 (`lnd = -17.37923774243046`).
    let lnm1 = spyres_math::log(1.25892541);
    let lnm2 = spyres_math::log(1.58489319);
    let alfa = (spyres_math::log(1.5) - lnm2) / (lnm1 - lnm2);
    let beta = 1.0 - alfa;
    let alfa_q0 = (1.0 - (1.0 - e2.dq[0])) / e2.dq[0];
    let e2_lnd0 = alfa_q0 * e2.lnd[0] + (1.0 - alfa_q0) * e2.lnd[1];
    let expected_lnd0 = alfa * e1.lnd[0] + beta * e2_lnd0;
    assert_eq!(model.lnd[0].to_bits(), expected_lnd0.to_bits());
    assert!((model.lnd[0] - (-17.379237742430462)).abs() <= 1.0e-15);
}
