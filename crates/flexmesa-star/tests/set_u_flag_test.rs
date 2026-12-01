// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `StarModel::set_u_flag` (`star_set_u_flag`,
//! `star/private/set_flags.f90:122-219`). Expected values are worked by hand
//! from upstream's column operations.

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp)]

use flexmesa_star::{StarControls, StarJobControls, StarModel, VarLayout};

fn populate_test_hydro_fields(model: &mut StarModel) {
    let nz = model.nz;
    for k in 0..nz {
        let kf = f64::from(u32::try_from(k + 1).expect("nz fits u32"));
        model.lnd[k] = 1.0 + 0.1 * kf;
        model.ln_t[k] = 15.0 + 0.1 * kf;
        model.ln_r[k] = 24.0 - 0.1 * kf;
        model.lum[k] = 1.0e33 * kf;
        model.lnd_start[k] = 0.9 + 0.1 * kf;
        model.ln_t_start[k] = 14.9 + 0.1 * kf;
        model.ln_r_start[k] = 23.9 - 0.1 * kf;
        model.lum_start[k] = 0.9e33 * kf;
    }
}

fn fill_xh_start_from_model(model: &mut StarModel, hp_vals: &[f64]) {
    let nvar = model.layout.nvar_hydro;
    model.xh_start.resize(model.nz * nvar, 0.0);
    for k in 0..model.nz {
        let base = k * nvar;
        model.xh_start[base + model.layout.i_lnd] = model.lnd_start[k];
        model.xh_start[base + model.layout.i_lnt] = model.ln_t_start[k];
        model.xh_start[base + model.layout.i_lnr] = model.ln_r_start[k];
        model.xh_start[base + model.layout.i_lum] = model.lum_start[k];
        if let Some(iv) = model.layout.i_v {
            model.xh_start[base + iv] = model.v_start[k];
        }
        if let Some(iu) = model.layout.i_u {
            model.xh_start[base + iu] = model.u_start[k];
        }
        if let Some(iw) = model.layout.i_w {
            model.xh_start[base + iw] = model.aux.rsp.w_start[k];
        }
        if let Some(ihp) = model.layout.i_hp {
            model.xh_start[base + ihp] = hp_vals[k];
        }
        if let Some(ia) = model.layout.i_alpha_rti {
            model.xh_start[base + ia] = model.aux.alpha_rti_start[k];
        }
    }
}

fn check_static_columns(model: &StarModel) {
    let nvar = model.layout.nvar_hydro;
    for k in 0..model.nz {
        let b = k * nvar;
        assert_eq!(model.xh[b + model.layout.i_lnd], model.lnd[k]);
        assert_eq!(model.xh[b + model.layout.i_lnt], model.ln_t[k]);
        assert_eq!(model.xh[b + model.layout.i_lnr], model.ln_r[k]);
        assert_eq!(model.xh[b + model.layout.i_lum], model.lum[k]);
        assert_eq!(model.xh_start[b + model.layout.i_lnd], model.lnd_start[k]);
        assert_eq!(model.xh_start[b + model.layout.i_lum], model.lum_start[k]);
    }
}

fn model_with(v_flag: bool, u_flag: bool) -> StarModel {
    let ctrl = StarControls {
        v_flag,
        u_flag,
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(4, vec![1], StarJobControls::default(), ctrl);
    populate_test_hydro_fields(&mut model);
    model.generations = 2;
    model.v = vec![10.0, 20.0, 40.0, 100.0];
    model.v_start = vec![1.0, 2.0, 3.0, 4.0];
    model.v_old = vec![5.0, 6.0, 7.0, 8.0];
    model.u = vec![-1.0, -2.0, -3.0, -4.0];
    model.u_start = vec![-5.0, -6.0, -7.0, -8.0];
    model.u_old = vec![-9.0, -10.0, -11.0, -12.0];
    model.v_center = 42.0;
    model.aux.need_to_setvars = false;
    model.pack_xh();
    fill_xh_start_from_model(&mut model, &[]);
    model
}

#[test]
fn test_set_u_flag_unchanged_flag_leaves_model_untouched() {
    let mut model = model_with(false, true);
    let xh = model.xh.clone();
    model.set_u_flag(true).expect("no-op");
    assert_eq!(model.xh, xh);
    assert!(!model.aux.need_to_setvars);
}

#[test]
fn test_set_u_flag_on_from_v_flag_averages_faces_and_drops_v_column() {
    let mut model = model_with(true, false);
    model.set_u_flag(true).expect("enable u_flag from v_flag");

    // `u(k) = (v(k) + v(k+1))/2`, `u(nz) = (v(nz) + v_center)/2`
    // (`set_flags.f90:165-171`), then `set_v_flag(.false.)` (`:184-186`).
    assert!(model.controls.u_flag);
    assert!(!model.controls.v_flag);
    assert!(model.aux.need_to_setvars);
    let expected = VarLayout::with_flags(1, false, true, false, false);
    assert_eq!(model.layout.i_u, expected.i_u);
    assert_eq!(model.layout.i_v, None);
    assert_eq!(model.layout.nvar_hydro, 5);
    assert_eq!(model.u, vec![15.0, 30.0, 70.0, 71.0]);
    // `s% u_start` is untouched (`set_flags.f90:122-219` never sets it).
    assert_eq!(model.u_start, vec![-5.0, -6.0, -7.0, -8.0]);
    assert_eq!(model.u_old, vec![0.0; 4]);
    assert_eq!(model.v, vec![10.0, 20.0, 40.0, 100.0]);
    assert_eq!(model.v_start, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(model.v_old, vec![0.0; 4]);
    assert_eq!(model.v_center, 42.0);
    assert_eq!(model.aux.u_face_ad.len(), 4);
    assert_eq!(model.aux.p_face_ad.len(), 4);
    for k in 0..4 {
        assert_eq!(model.xh[k * 5 + 4], model.u[k]);
        assert_eq!(model.xh_start[k * 5 + 4], 0.0);
    }
    check_static_columns(&model);
}

#[test]
fn test_set_u_flag_on_without_v_flag_inserts_zero_column() {
    let mut model = model_with(false, false);
    model
        .set_u_flag(true)
        .expect("enable u_flag from hydrostatic");

    // `s% xh(i_u, 1:nz) = 0` (`set_flags.f90:172-176`).
    assert!(model.controls.u_flag);
    assert_eq!(model.layout.i_u, Some(4));
    assert_eq!(model.layout.nvar_hydro, 5);
    assert_eq!(model.u, vec![0.0; 4]);
    // `s% u_start` is untouched (`set_flags.f90:122-219` never sets it).
    assert_eq!(model.u_start, vec![-5.0, -6.0, -7.0, -8.0]);
    assert_eq!(model.u_old, vec![0.0; 4]);
    for k in 0..4 {
        assert_eq!(model.xh[k * 5 + 4], 0.0);
    }
    check_static_columns(&model);
}

#[test]
fn test_set_u_flag_off_deletes_column_and_keeps_u_values() {
    let mut model = model_with(false, true);
    model.set_u_flag(false).expect("disable u_flag");

    // `del(s% xh)`, `del(s% xh_start)` (`set_flags.f90:146-150`).
    assert!(!model.controls.u_flag);
    assert!(model.aux.need_to_setvars);
    assert_eq!(model.layout.i_u, None);
    assert_eq!(model.layout.nvar_hydro, 4);
    assert_eq!(model.xh.len(), 16);
    assert_eq!(model.xh_start.len(), 16);
    assert_eq!(model.u, vec![-1.0, -2.0, -3.0, -4.0]);
    assert_eq!(model.u_start, vec![-5.0, -6.0, -7.0, -8.0]);
    assert_eq!(model.u_old, vec![0.0; 4]);
    check_static_columns(&model);
}
