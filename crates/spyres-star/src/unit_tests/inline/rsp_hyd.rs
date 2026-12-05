// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `rsp/hyd.rs` (`#[cfg(test)] #[path]`).

use super::*;

#[test]
fn test_stepdump_rsp_stats_matches_surface_to_center_negated_scan() {
    // Two shells: k=1 -> i=2 (indices 7..=11), k=2 -> i=1 (indices 2..=6).
    let nz = 2_usize;
    let mut hr = vec![0.0_f64; 1 + NV * nz + 1];
    hr[2] = 3.0; // k=2, j=1 (equ_T)
    hr[6] = -4.0; // k=2, j=5 (equ_r)
    hr[9] = -12.0; // k=1, j=3 (equ_erad) -> largest abs after negation (+12.0)

    let (norm_neg, max_neg, max_k, max_j) = stepdump_rsp_stats(nz, &hr, true);
    let expected_norm = ((9.0_f64 + 16.0 + 144.0) / 10.0).sqrt();
    assert_eq!(norm_neg.to_bits(), expected_norm.to_bits());
    assert_eq!(max_neg.to_bits(), 12.0_f64.to_bits());
    assert_eq!((max_k, max_j), (1, 3));

    let (norm_pos, max_pos, max_k2, max_j2) =
        stepdump_rsp_stats(nz, &hr, false);
    assert_eq!(norm_pos.to_bits(), expected_norm.to_bits());
    assert_eq!(max_pos.to_bits(), (-12.0_f64).to_bits());
    assert_eq!((max_k2, max_j2), (1, 3));
}

#[test]
fn test_stepdump_rsp_stats_handles_zero_vector_with_sentinel_argmax() {
    let hr = vec![0.0_f64; 1 + NV * 2 + 1];
    let (norm, max_v, max_k, max_j) = stepdump_rsp_stats(2, &hr, true);
    assert_eq!(norm.to_bits(), 0.0_f64.to_bits());
    assert_eq!(max_v.to_bits(), 0.0_f64.to_bits());
    assert_eq!((max_k, max_j), (-1, -1));
}

#[test]
fn test_apply_corrections_track_dump_preserves_returns_and_state_bit_for_bit() {
    use crate::controls::{StarControls, StarJobControls};
    use crate::rsp::config::RspConfig;

    let nz = 4_usize;
    let cfg = RspConfig {
        alfa: 1.5,
        efl0: 1.0e2,
        nz_div_ibotom: 0.0,
        ..RspConfig::default()
    };
    let dc = RspDerivedConsts::from_config(&cfg, nz);

    let mut model = StarModel::new(
        nz,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.dt = 100.0;
    model.r_center = 1.0e10;
    model.t = vec![4.0e4, 3.0e4, 2.0e4, 1.0e4];
    model.ln_t = model.t.iter().map(|&t| spyres_math::log(t)).collect();
    model.r = vec![4.0e11, 3.0e11, 2.0e11, 1.5e11];
    model.v = vec![1.0e5, -2.0e5, 0.5e5, -0.25e5];
    model.aux.rsp.r_start_rsp = vec![3.99e11, 2.99e11, 1.99e11, 1.49e11];
    model.aux.rsp.v_start_rsp = vec![0.9e5, -1.8e5, 0.4e5, -0.2e5];
    model.aux.rsp.erad_rsp = vec![4.0e3, 3.0e3, 2.0e3, 1.0e3];
    model.aux.rsp.fr_rsp = vec![4.0e10, 3.0e10, 2.0e10, 1.0e10];
    // Zone k0=3 stays <= 1e-2 * efl0; k0=0..=2 start above threshold.
    model.aux.rsp.et_rsp = vec![4.0e8, 2.25e8, 1.0e8, 0.25];
    let wk_init = RspHydWork::from_model(&model);

    let mut band = RspHydBand::new(nz);
    for i in 1..=nz {
        let k0 = nz - i;
        let (it, iw, ie, il, ir) = RspHydBand::row_indices(i);
        band.hr[it] = 1.0e2 * (i as f64);
        band.hr[ie] = -5.0 * (i as f64);
        band.hr[il] = 2.5e8 * (i as f64);
        band.hr[ir] = 1.0e8 * ((k0 + 1) as f64);
        // Force i=2 (k0=2) negative w update to trigger rng reseed branch.
        band.hr[iw] = if i == 2 { -5.0e4 } else { 5.0e2 };
    }

    let mut model_off = model.clone();
    let mut wk_off = wk_init.clone();
    let (dxxt_off, dxxc_off, stats_off) =
        apply_corrections(&mut model_off, &dc, &mut wk_off, &band, 0.3, false);
    assert!(stats_off.is_none());

    let mut model_on = model;
    let mut wk_on = wk_init;
    let (dxxt_on, dxxc_on, stats_on) =
        apply_corrections(&mut model_on, &dc, &mut wk_on, &band, 0.3, true);
    assert!(stats_on.is_some());

    assert_eq!(dxxt_on.to_bits(), dxxt_off.to_bits());
    assert_eq!(dxxc_on.to_bits(), dxxc_off.to_bits());
    for k in 0..nz {
        assert_eq!(model_on.t[k].to_bits(), model_off.t[k].to_bits());
        assert_eq!(model_on.ln_t[k].to_bits(), model_off.ln_t[k].to_bits());
        assert_eq!(model_on.r[k].to_bits(), model_off.r[k].to_bits());
        assert_eq!(model_on.v[k].to_bits(), model_off.v[k].to_bits());
        assert_eq!(
            model_on.aux.rsp.erad_rsp[k].to_bits(),
            model_off.aux.rsp.erad_rsp[k].to_bits()
        );
        assert_eq!(
            model_on.aux.rsp.et_rsp[k].to_bits(),
            model_off.aux.rsp.et_rsp[k].to_bits()
        );
        assert_eq!(
            model_on.aux.rsp.fr_rsp[k].to_bits(),
            model_off.aux.rsp.fr_rsp[k].to_bits()
        );
        assert_eq!(wk_on.w[k].to_bits(), wk_off.w[k].to_bits());
    }
    assert_eq!(
        model_on.aux.rsp.rng.next_f64().to_bits(),
        model_off.aux.rsp.rng.next_f64().to_bits()
    );
}
