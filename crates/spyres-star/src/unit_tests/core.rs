// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `spyres-star` (Waves 4.1, 4.2, and 4.3).

use crate::*;
use spyres_const::{MixingType, M_SUN, SECYER};

#[test]
fn test_star_ad_order1_shifts_and_chain_rule_match_analytic_derivatives() {
    let lnd_00 = StarAdOrder1::variable(2.0, I_LND_00);
    let lnt_00 = StarAdOrder1::variable(16.0, I_LNT_00);
    let f_cell = (lnd_00 * 1.5 + lnt_00 * 0.5).exp();
    let expected_val = spyres_math::exp(2.0_f64 * 1.5 + 16.0 * 0.5);
    assert!((f_cell.val - expected_val).abs() <= 1.0e-12 * expected_val);
    assert!(
        (f_cell.d1[I_LND_00] - 1.5 * expected_val).abs()
            <= 1.0e-12 * expected_val
    );
    assert!(
        (f_cell.d1[I_LNT_00] - 0.5 * expected_val).abs()
            <= 1.0e-12 * expected_val
    );

    let shifted_m1 = f_cell.shift_m1();
    assert_eq!(shifted_m1.d1[I_LND_M1], f_cell.d1[I_LND_00]);
    assert_eq!(shifted_m1.d1[I_LNT_M1], f_cell.d1[I_LNT_00]);
    assert_eq!(shifted_m1.d1[I_LND_00], 0.0);

    let shifted_p1 = f_cell.shift_p1();
    assert_eq!(shifted_p1.d1[I_LND_P1], f_cell.d1[I_LND_00]);
    assert_eq!(shifted_p1.d1[I_LNT_P1], f_cell.d1[I_LNT_00]);
    assert_eq!(shifted_p1.d1[I_LND_00], 0.0);
}

#[test]
fn test_zams_4msun_star_test_interpolation_and_initial_timestep() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        ..StarControls::default()
    };
    let job = StarJobControls::default();

    let yrs = yrs_for_init_timestep(4.0);
    assert!((yrs - 3125.0).abs() <= 1.0e-12);

    let model = load_zams_model(controls, job).expect("load 4 Msun ZAMS model");
    assert_eq!(model.nz, 2464);
    assert_eq!(model.species, 8);
    assert!((model.mstar - 4.0 * M_SUN).abs() <= 1.0e-12 * model.mstar);
    assert!((model.dt - 3125.0 * SECYER).abs() <= 1.0e-12 * model.dt);
    assert!((model.q[0] - 1.0).abs() <= 1.0e-15);

    let dq_sum: f64 = model.dq.iter().sum();
    assert!((dq_sum - 1.0).abs() <= 1.0e-14);
    for k in [0, model.nz / 2, model.nz - 1] {
        let xa_sum: f64 = model.cell_xa(k).iter().sum();
        assert!((xa_sum - 1.0).abs() <= 1.0e-14);
    }
}

#[test]
fn test_mod_and_photo_roundtrip_preserve_state() {
    let controls = StarControls {
        initial_mass: 1.0,
        ..StarControls::default()
    };
    let job = StarJobControls::default();
    let model = load_zams_model(controls.clone(), job.clone())
        .expect("load 1 Msun ZAMS");

    let mod_text = write_mod_string(&model).expect("write .mod");
    let model_from_mod = read_mod_str(&mod_text, controls.clone(), job.clone())
        .expect("read .mod");
    assert_eq!(model_from_mod.nz, model.nz);
    assert_eq!(model_from_mod.species, model.species);
    for k in [0, model.nz / 2, model.nz - 1] {
        assert!((model_from_mod.lnd[k] - model.lnd[k]).abs() <= 1.0e-14);
        assert!((model_from_mod.ln_t[k] - model.ln_t[k]).abs() <= 1.0e-14);
        assert!((model_from_mod.ln_r[k] - model.ln_r[k]).abs() <= 1.0e-14);
        assert!(
            (model_from_mod.lum[k] - model.lum[k]).abs()
                <= 1.0e-14 * model.lum[k].abs().max(1.0)
        );
    }

    let photo_bytes = write_photo_bytes(&model);
    let model_from_photo =
        read_photo_bytes(&photo_bytes, controls, job).expect("read .photo");
    assert_eq!(model_from_photo.lnd, model.lnd);
    assert_eq!(model_from_photo.ln_t, model.ln_t);
    assert_eq!(model_from_photo.ln_r, model.ln_r);
    assert_eq!(model_from_photo.lum, model.lum);
    assert_eq!(model_from_photo.dq, model.dq);
    assert_eq!(model_from_photo.xa, model.xa);
}

#[test]
fn test_set_hydro_vars_on_4msun_zams_model_populates_convective_core() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let job = StarJobControls::default();
    let mut model = load_zams_model(controls, job).expect("load 4 Msun");

    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");

    let k_center = model.nz - 1;
    assert!(model.peos[k_center] > 1.0e16);
    assert!(model.t[k_center] > 2.0e7);
    assert!(model.eps_nuc[k_center] > 100.0);
    // `set_vars` does not evaluate the surface BC; the equations do
    // (`star/private/hydro_eqns.f90:838`).
    crate::hydro::brunt_surf::eval_surf_bc(&mut model).expect("surface BC");
    assert!(model.teff > 1.0e4 && model.teff < 2.5e4);
    assert!(model.ln_peos_surf_ad.val.is_finite());
    assert!(model.ln_t_surf_ad.val.is_finite());

    let n_conv_core = (model.nz - 200..model.nz)
        .filter(|&k| model.mixing_type[k] == MixingType::ConvectiveMixing)
        .count();
    assert!(n_conv_core > 50);
}

#[test]
fn test_build_pre_ms_model_1msun_converges_to_convective_polytrope() {
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let job = StarJobControls {
        create_pre_ms_model: true,
        pre_ms_d_log10_p: 0.04,
        ..StarJobControls::default()
    };

    let mut model =
        build_pre_ms_model(controls, job).expect("build 1 Msun pre-MS");
    assert!(model.nz > 50);
    set_hydro_vars(&mut model, true, true).expect("set_hydro_vars on pre-MS");
    assert!(model.t[model.nz - 1] > 2.5e5);
    assert!(model.peos[model.nz - 1] > model.peos[0]);
}

#[test]
fn test_henyey_jacobian_blocks_match_central_finite_differences() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let job = StarJobControls::default();
    let mut model = load_zams_model(controls, job).expect("load 4 Msun");
    model.dt = 1.0;
    set_hydro_vars(&mut model, false, false).expect("init hydro vars");
    model.save_start_values().expect("save_start_values");
    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);

    let eps = 1.0e-7;
    for include_chem in [false, true] {
        let sys = eval_henyey_equations(&mut model, include_chem)
            .expect("eval equations");
        let nvar = sys.nvar;
        let blk_sz = nvar * nvar;
        let check_blk = |blk: &[f64],
                         sys_p: &HenyeySystem,
                         sys_m: &HenyeySystem,
                         k_eq: usize,
                         i_equ: usize,
                         j_var: usize,
                         j_ref: Option<(usize, f64)>,
                         name: &str| {
            // Columns are derivatives with respect to `x / x_scale`; a step
            // of `eps * scale_j` on `e_j - e_ref` gives
            // `blk_j - (scale_j / scale_ref) * blk_ref`.
            let idx_eq = k_eq * nvar + i_equ;
            let fd = (sys_p.equ[idx_eq] - sys_m.equ[idx_eq]) / (2.0 * eps);
            let mut ad = blk[k_eq * blk_sz + i_equ * nvar + j_var];
            if let Some((j_ref, ratio)) = j_ref {
                ad -= ratio * blk[k_eq * blk_sz + i_equ * nvar + j_ref];
            }
            let tol = 5.0e-5 * ad.abs().max(fd.abs()).max(1.0);
            assert!(
                (ad - fd).abs() <= tol,
                "{name} mismatch (chem={include_chem}) at k={k_eq}, \
                 equ={i_equ}, var={j_var}: ad={ad}, fd={fd}"
            );
        };

        let nvar_hydro = model.layout.nvar_hydro;
        let k_list = if include_chem {
            vec![model.nz - 2]
        } else {
            vec![0, model.nz / 2, model.nz - 1]
        };
        for k_var in k_list {
            // `set_basic_vars` clamps `xa` to [0, 1] and renormalizes when
            // |sum - 1| > 1e-12 (`star/private/hydro_vars.f90:746-754`), so a
            // lone `xa` perturbation of this size would be rescaled. Chemistry
            // columns are therefore perturbed along `e_j - e_ref` (sum
            // preserved) and compared with `ad_j - ad_ref`, where `ref` is the
            // most abundant isotope of the zone.
            let j_ref = (nvar_hydro..nvar).max_by(|&a, &b| {
                model.xa[k_var * model.species + a - nvar_hydro].total_cmp(
                    &model.xa[k_var * model.species + b - nvar_hydro],
                )
            });
            for j_var in 0..nvar {
                let j_ref = if j_var < nvar_hydro { None } else { j_ref };
                if j_ref == Some(j_var) {
                    continue;
                }
                let scale = sys.x_scale[k_var * nvar + j_var];
                let ref_pair =
                    j_ref.map(|r| (r, scale / sys.x_scale[k_var * nvar + r]));
                let delta = eps * scale;
                // A negative step on an isotope with `xa < delta` would be
                // clamped to 0 by `set_basic_vars`, so those columns cannot
                // be checked by central differences.
                if j_var >= nvar_hydro
                    && model.xa[k_var * model.species + j_var - nvar_hydro]
                        < 10.0 * delta
                {
                    continue;
                }

                let perturb = |sign: f64| -> HenyeySystem {
                    let mut m = model.clone();
                    if j_var < nvar_hydro {
                        m.xh[k_var * nvar_hydro + j_var] += sign * delta;
                        m.unpack_xh();
                        m.set_m_grav_and_grav().expect("set_m_grav_and_grav");
                    } else {
                        let j_iso = j_var - nvar_hydro;
                        m.xa[k_var * m.species + j_iso] += sign * delta;
                        if let Some(j_ref) = j_ref {
                            m.xa[k_var * m.species + j_ref - nvar_hydro] -=
                                sign * delta;
                        }
                    }
                    eval_henyey_equations(&mut m, include_chem)
                        .expect("perturbed eval")
                };
                let sys_p = perturb(1.0);
                let sys_m = perturb(-1.0);

                let i_start = if j_var < nvar_hydro { 0 } else { nvar_hydro };
                for i_equ in i_start..nvar {
                    check_blk(
                        &sys.dblk, &sys_p, &sys_m, k_var, i_equ, j_var,
                        ref_pair, "dblk",
                    );
                    if k_var + 1 < model.nz {
                        check_blk(
                            &sys.lblk,
                            &sys_p,
                            &sys_m,
                            k_var + 1,
                            i_equ,
                            j_var,
                            ref_pair,
                            "lblk",
                        );
                    }
                    if k_var > 0 {
                        check_blk(
                            &sys.ublk,
                            &sys_p,
                            &sys_m,
                            k_var - 1,
                            i_equ,
                            j_var,
                            ref_pair,
                            "ublk",
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "10-yr step on a coarse (d_log10_P = 0.15) pre-MS model ends singular with the upstream pre-MS builder; setup not run in MESA; tracked in #154"]
fn test_solve_henyey_step_converges_on_perturbed_model() {
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        solver_max_tries_before_reject: 25,
        ..StarControls::default()
    };
    let job = StarJobControls {
        create_pre_ms_model: true,
        pre_ms_d_log10_p: 0.15,
        ..StarJobControls::default()
    };
    let mut model = build_pre_ms_model(controls, job).expect("build pre-MS");
    model.dt = 10.0 * SECYER;
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    model.save_start_values().expect("save_start_values");
    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);

    let mut model_thomas = model.clone();
    let report_bcyclic =
        solve_henyey_step(&mut model, false, true).expect("solve bcyclic");
    assert!(
        report_bcyclic.converged,
        "expected bcyclic convergence, got {report_bcyclic:?}"
    );
    let (tol_rn, _, _, _) = crate::solver::henyey::active_solver_tolerances(
        &model,
        report_bcyclic.iterations,
    );
    assert!(report_bcyclic.residual_norm <= tol_rn);

    let report_thomas = solve_henyey_step(&mut model_thomas, false, false)
        .expect("solve thomas");
    assert!(
        report_thomas.converged,
        "expected thomas convergence, got {report_thomas:?}"
    );
    for k in 0..model.nz {
        let diff_d = (model.lnd[k] - model_thomas.lnd[k]).abs();
        assert!(
            diff_d <= 1.0e-6,
            "bcyclic vs thomas lnd mismatch at zone {k}: diff={diff_d}"
        );
        let diff_t = (model.ln_t[k] - model_thomas.ln_t[k]).abs();
        assert!(
            diff_t <= 1.0e-6,
            "bcyclic vs thomas ln_t mismatch at zone {k}: diff={diff_t}"
        );
    }

    model.save_start_values().expect("save_start_values");

    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);
    let report_chem =
        solve_henyey_step(&mut model, true, true).expect("solve coupled");
    assert!(
        report_chem.converged,
        "expected coupled hydro+chem convergence, got {report_chem:?}"
    );
}

#[test]
fn test_convective_boundaries_overshoot_diffusion_and_winds_conserve_mass() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let job = StarJobControls::default();
    let mut model = load_zams_model(controls, job).expect("load 4 Msun");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");

    clean_mixing_glitches(&mut model, 1.0, 0.1);
    let n_bdy = locate_convection_boundaries(&mut model)
        .expect("locate_convection_boundaries");
    assert_eq!(model.aux.mixing.cz_bdy_dq.len(), model.nz);
    assert_eq!(n_bdy, 5);

    let ov_cfg = OvershootConfig::default();
    crate::mix::overshoot::apply_overshoot_configs(&mut model, &[ov_cfg])
        .expect("apply_overshoot_configs");
    let n_ov = model
        .mixing_type
        .iter()
        .filter(|&&m| m == MixingType::OvershootMixing)
        .count();
    assert!(n_ov > 0);

    compute_convection_sigmas(&mut model, 1.0e8, 1.0, 1.0e10).unwrap();
    let dxdt_mix = eval_dxdt_mix(&model);
    for j in 0..model.species {
        let net_mass_rate: f64 = (0..model.nz)
            .map(|k| model.dm[k] * dxdt_mix[k * model.species + j])
            .sum();
        let scale: f64 = (0..model.nz)
            .map(|k| (model.dm[k] * dxdt_mix[k * model.species + j]).abs())
            .sum::<f64>()
            .max(1.0);
        assert!(net_mass_rate.abs() <= 1.0e-12 * scale);
    }

    let mdot =
        set_mdot(&mut model, WindScheme::Dutch, DutchLowTScheme::DeJager, 1.0);
    assert!(mdot < 0.0);
    let delta_m = -1.0e-6 * M_SUN;
    do_adjust_mass(&mut model, delta_m, None, 0.99, 0.95)
        .expect("do_adjust_mass");
    let dq_sum: f64 = model.dq.iter().sum();
    assert!((dq_sum - 1.0).abs() <= 1.0e-14);
}

#[test]
fn test_remesh_timestep_evolve_and_history_preserve_invariants() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        mesh_delta_coeff: 0.5,
        varcontrol_target: 1.0e-3,
        max_model_number: Some(3),
        ..StarControls::default()
    };
    let job = StarJobControls {
        create_pre_ms_model: true,
        pre_ms_d_log10_p: 0.15,
        ..StarJobControls::default()
    };
    let mut model = build_pre_ms_model(controls, job).expect("build pre-MS");
    model.dt = 10.0 * SECYER;
    model.dt_next = model.dt;
    set_hydro_vars(&mut model, false, false).expect("init hydro");

    let mass_h1_before: f64 = (0..model.nz)
        .map(|k| model.dm[k] * model.xa[k * model.species])
        .sum();
    let (n_splits, _n_merges) =
        do_adjust_mesh(&mut model, &MeshFunctionConfig::default())
            .expect("do_adjust_mesh");
    assert!(n_splits > 0);
    let mass_h1_after: f64 = (0..model.nz)
        .map(|k| model.dm[k] * model.xa[k * model.species])
        .sum();
    assert!((mass_h1_after - mass_h1_before).abs() <= 1.0e-12 * mass_h1_before);

    let reports =
        star_evolve(&mut model, 5, false, false, true).expect("star_evolve");
    // A new pre-MS model starts at model_number 0 (`star/private/init.f90:676`,
    // #359), so reaching `max_model_number = 3` takes three steps.
    assert_eq!(reports.len(), 3);
    assert_eq!(model.model_number, 3);
    assert!(model.star_age > 0.0);

    let h_row = extract_history_row(&model).expect("extract_history_row");
    assert_eq!(h_row.model_number, 3);
    let h_str = format_history_row(&h_row);
    assert!(h_str.contains('3'));
    let prof_str = format_profile_string(&model);
    assert!(prof_str.contains("photosphere_L"));
}

#[test]
fn test_do1_energy_eqn_time_centers_non_nuc_neu() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    model.dt = 100.0;
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    model.save_start_values().expect("save_start_values");
    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);

    let k = model.nz - 1;
    let x_scale = compute_x_scale(&model, false);
    let mut sys_base =
        HenyeySystem::new(model.nz, model.layout.nvar_hydro, x_scale.clone());
    do1_energy_eqn(&model, k, false, &mut sys_base).expect("energy eqn");

    let delta_neu = 1.0e4_f64;
    let mut model_trial = model.clone();
    model_trial.non_nuc_neu[k] += delta_neu;
    let mut sys_trial =
        HenyeySystem::new(model.nz, model.layout.nvar_hydro, x_scale);
    do1_energy_eqn(&model_trial, k, false, &mut sys_trial).expect("energy eqn");

    let i_equ = model.layout.i_dlne_dt;
    let idx = k * model.layout.nvar_hydro + i_equ;
    let scal = model.dt / model.energy_start[k].max(1.0);
    let expected_diff = -0.5 * delta_neu * scal;
    let actual_diff = sys_trial.equ[idx] - sys_base.equ[idx];
    assert!(
        (actual_diff - expected_diff).abs() <= 1.0e-12 * expected_diff.abs(),
        "expected time-centered 0.5*delta_neu shift {expected_diff}, got {actual_diff}"
    );
}

#[test]
fn test_default_star_controls_zbase_sentinel_and_wind_surface_z_fallback() {
    assert_eq!(StarControls::default().zbase, -1.0);

    let mut m_uninit =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load ZAMS with default controls");
    assert_eq!(m_uninit.kap_config.zbase, -1.0);
    let err = set_hydro_vars(&mut m_uninit, true, true)
        .expect_err("Type 2 opacities must reject default zbase = -1.0");
    assert!(format!("{err}").contains("zbase"));

    // With Type 2 off and kap_config.zbase = -1.0, hot winds use surface 1-X-Y
    // rather than solar Z = 0.02 (`star/private/winds.f90:336-341`).
    let mut m_lowz = load_zams_model(
        StarControls {
            initial_mass: 20.0,
            hot_wind_full_on_t: 1.0e4,
            cool_wind_full_on_t: 9.0e3,
            vink_scaling_factor: 1.0,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("20 Msun ZAMS");
    m_lowz.controls.mix_wind.hot_wind_scheme = String::from("Vink");
    m_lowz.kap_config.use_type2_opacities = false;
    m_lowz.kap_config.use_zbase_for_type1 = false;
    for k in 0..m_lowz.nz {
        let row = m_lowz.cell_xa_mut(k);
        row.fill(0.0);
        row[0] = 0.758; // h1
        row[2] = 0.240; // he4 -> surface Z = 0.002 (0.1 Z_solar)
        row[3] = 0.002; // c12
    }
    m_lowz.finish_init_model().expect("finish_init_model");
    set_hydro_vars(&mut m_lowz, true, true).expect("Type 1 hydro_vars");
    // `finish_load_model` ends in `do_report`, whose `set_phot_info` sets
    // `Teff` (`star/private/report.f90:327`); `set_vars` does not.
    crate::io::report_utils::set_phot_info(&mut m_lowz);
    let mut m_solarz = m_lowz.clone();
    m_solarz.kap_config.zbase = 0.02;

    let mdot_lowz =
        crate::winds::driver::do_set_mdot(&mut m_lowz).expect("mdot lowz");
    let mdot_solarz =
        crate::winds::driver::do_set_mdot(&mut m_solarz).expect("mdot solarz");
    assert!(mdot_lowz < 0.0 && mdot_solarz < 0.0);
    assert!(
        mdot_lowz.abs() < 0.5 * mdot_solarz.abs(),
        "surface Z=0.002 Vink wind ({mdot_lowz:e}) must be weaker than Zbase=0.02 ({mdot_solarz:e})"
    );
}

#[test]
fn test_tdc_mlt_vc_old_preserved_across_pre_step_remesh_and_mod_roundtrip() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        mesh_delta_coeff: 2.5,
        okay_to_remesh: true,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("4 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    star_evolve_step(&mut model, false, false, true).expect("step 1");
    assert!(model.aux.have_mlt_vc);

    let vc_after_step1 = model.mlt_vc.clone();
    let xq_after_step1 = model.xq.clone();
    assert!(vc_after_step1.iter().any(|&v| v > 0.0));

    // 1. Active remesh (`ns1 + nm1 > 0`) interpolates face `mlt_vc` onto new `xq`
    // without prematurely stepping TDC before `save_old_values()`.
    model.aux.okay_to_set_mlt_vc = false;
    model.controls.okay_to_remesh = true;
    model.controls.mesh_delta_coeff = 2.5;
    let dt1 = model.dt;
    let (ns1, nm1, _) =
        crate::evolve::support::remesh_star_before_step(&mut model, dt1)
            .expect("active remesh");
    assert!(ns1 + nm1 > 0);
    assert_ne!(model.nz, xq_after_step1.len());
    // 2. Converge mesh adaptation, then verify a 0-split/0-merge pre-step call
    // runs `set_hydro_vars` while `okay_to_set_mlt_vc == false` and leaves
    // `model.mlt_vc` byte-identical.
    for _ in 0..8 {
        let (s, m, _) =
            crate::evolve::support::remesh_star_before_step(&mut model, dt1)
                .expect("converge remesh");
        if s + m == 0 {
            break;
        }
    }
    let vc_settled = model.mlt_vc.clone();
    let (ns0, nm0, _) =
        crate::evolve::support::remesh_star_before_step(&mut model, dt1)
            .expect("no-op remesh on already-adapted mesh");
    assert_eq!((ns0, nm0), (0, 0));
    assert_eq!(
        model.mlt_vc, vc_settled,
        "set_hydro_vars inside remesh_star_before_step must not overwrite mlt_vc"
    );
    model.save_old_values();
    assert_eq!(model.aux.mlt_vc_old, model.mlt_vc);
    assert!(model.aux.mlt_vc_old.iter().any(|&v| v > 0.0));

    // Radiative .mod roundtrip with mlt_vc == 0 still preserves have_mlt_vc = true.
    model.mlt_vc.fill(0.0);
    model.aux.have_mlt_vc = true;
    let mod_txt = write_mod_string(&model).expect("write radiative .mod");
    let reloaded =
        read_mod_str(&mod_txt, model.controls.clone(), model.job.clone())
            .expect("read radiative .mod");
    assert!(reloaded.aux.have_mlt_vc);
}

#[test]
fn test_verify_photo_restart_parity_succeeds_after_max_age_termination() {
    use crate::inlist::runner::verify_photo_restart_parity;

    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        okay_to_remesh: false,
        ..StarControls::default()
    };
    let mut base = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    set_hydro_vars(&mut base, false, false).expect("init hydro");
    star_evolve_step(&mut base, false, false, true).expect("step 1");
    assert!(base.star_age > 0.0);

    // 1. Model sitting at `max_age` with `dt_next = 0.0` (clipped by
    // `pick_next_timestep`): direct `star_evolve_step` returns `Terminated`,
    // while `verify_photo_restart_parity` clears age caps on its clones.
    let mut at_max_age = base.clone();
    at_max_age.controls.max_age = at_max_age.star_age;
    at_max_age.dt_next = 0.0;
    let mut direct = at_max_age.clone();
    let direct_err = star_evolve_step(&mut direct, false, false, true)
        .expect_err("direct step at max_age must terminate");
    assert!(
        matches!(
            direct_err,
            StarError::Terminated { ref reason, .. } if reason == "max_age"
        ),
        "unexpected direct error at max_age: {direct_err:?}"
    );
    let (c1, c2) = verify_photo_restart_parity(&at_max_age, 1)
        .expect("photo restart parity must succeed at max_age");
    assert_eq!(c1, c2);
    assert_eq!(at_max_age.controls.max_age, at_max_age.star_age);

    // 2. Model sitting at `max_age_in_days` with positive `dt_next` (clipped
    // in `prepare_for_new_step`).
    let mut at_max_days = base.clone();
    at_max_days.controls.ts_stop.max_age_in_days =
        at_max_days.time_sec / spyres_const::SECDAY;
    let (d1, d2) = verify_photo_restart_parity(&at_max_days, 1)
        .expect("photo restart parity must succeed at max_age_in_days");
    assert_eq!(d1, d2);

    // 3. Model sitting at `max_age_in_seconds`.
    let mut at_max_secs = base;
    at_max_secs.controls.max_age_in_seconds = Some(at_max_secs.time_sec);
    let (s1, s2) = verify_photo_restart_parity(&at_max_secs, 1)
        .expect("photo restart parity must succeed at max_age_in_seconds");
    assert_eq!(s1, s2);
}

/// `prepare_for_new_step` calls `set_phot_info` after `set_vars_if_needed`
/// (`star/private/evolve.f90:1891-1893`), and `new_generation` then stores
/// that `Teff` as `Teff_old` (`star/private/evolve_support.f90:94`), which
/// the `delta_lgTeff` and `delta_HR` timestep limits read
/// (`star/private/timestep.f90:1270-1271, 1998-2000`). `set_vars` does not
/// set `Teff`, so a stale value before the step must not reach `Teff_old`.
#[test]
fn test_teff_old_is_the_prepare_for_new_step_photosphere_teff() {
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    star_evolve_step(&mut model, false, false, true).expect("first step");
    // `L(1)` and `r(1)` do not change before `new_generation` without a
    // remesh, and `tau_factor = 1` puts the photosphere at the surface.
    assert!(model.controls.tau_factor >= 1.0);
    let expected =
        crate::io::report_utils::eval_photosphere_info(&model).black_body_t;
    model.teff = -1.0;
    let rep =
        star_evolve_step(&mut model, false, false, true).expect("second step");
    assert!(rep.converged);
    assert_eq!(
        model.aux.step_hist.teff_old.to_bits(),
        expected.to_bits(),
        "Teff_old {} vs prepare_for_new_step Teff {expected}",
        model.aux.step_hist.teff_old
    );
}

/// `cached_photosphere_info` errors when `model.photosphere` is unset,
/// `set_phot_info` populates `model.photosphere`, mutating radii later (as in
/// `do_adjust_mass`) without calling `set_phot_info` leaves
/// `cached_photosphere_info` at the cached snapshot while
/// `eval_photosphere_info` reflects the live mesh
/// (`star/private/star_utils.f90:1094-1125`), and `PrimaryStateBuffer` restores
/// `model.teff` without restoring `model.photosphere` (`evolve_support.f90:147-240`).
#[test]
fn test_cached_photosphere_info_tracks_last_set_phot_info_and_buffer() {
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    assert!(model.photosphere.is_none());
    assert!(matches!(
        crate::io::report_utils::cached_photosphere_info(&model),
        Err(crate::controls::controls::StarError::InvalidInput(_))
    ));

    let teff = crate::io::report_utils::set_phot_info(&mut model);
    let snap = crate::io::report_utils::cached_photosphere_info(&model)
        .expect("cached photosphere after set_phot_info");
    assert_eq!(model.teff.to_bits(), teff.to_bits());
    assert_eq!(snap.black_body_t.to_bits(), teff.to_bits());

    let buf = PrimaryStateBuffer::from_model(&model);
    model.r[0] *= 0.99;
    model.ln_r[0] = spyres_math::log(model.r[0]);
    let cached_after = crate::io::report_utils::cached_photosphere_info(&model)
        .expect("cached photosphere stays at snapshot");
    let live_after = crate::io::report_utils::eval_photosphere_info(&model);
    assert_eq!(cached_after.r_rsun.to_bits(), snap.r_rsun.to_bits());
    assert_ne!(cached_after.r_rsun.to_bits(), live_after.r_rsun.to_bits());

    // Simulate a subsequent `set_phot_info` before retry rollback:
    // `PrimaryStateBuffer` restores `teff` (`evolve_support.f90:167`), while
    // `photosphere` remains at the last `set_phot_info` snapshot.
    let updated_teff = crate::io::report_utils::set_phot_info(&mut model);
    assert_ne!(updated_teff.to_bits(), teff.to_bits());
    buf.restore_into(&mut model).expect("restore_into");
    assert_eq!(model.teff.to_bits(), teff.to_bits());
    assert_eq!(
        crate::io::report_utils::cached_photosphere_info(&model)
            .expect("photosphere survives PrimaryStateBuffer restore")
            .r_rsun
            .to_bits(),
        live_after.r_rsun.to_bits()
    );

    model.photosphere = None;
    buf.restore_into(&mut model)
        .expect("restore_into when None");
    assert!(matches!(
        crate::io::report_utils::cached_photosphere_info(&model),
        Err(crate::controls::controls::StarError::InvalidInput(_))
    ));
}

#[test]
fn test_do_set_mdot_with_extras_requires_cache_and_reads_cached_photosphere() {
    struct CaptureWindExtras(std::cell::Cell<Option<f64>>);
    impl crate::inlist::runner::StarExtras for CaptureWindExtras {
        fn other_wind(
            &self,
            _model: &StarModel,
            l: f64,
            _m: f64,
            _r: f64,
            _t: f64,
        ) -> Result<Option<f64>, StarError> {
            self.0.set(Some(l));
            Ok(Some(1.0e-7))
        }
    }

    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    let extras = CaptureWindExtras(std::cell::Cell::new(None));

    let err = crate::winds::driver::do_set_mdot_with_extras(&mut model, &extras)
        .expect_err("unset photosphere cache must fail");
    assert!(
        matches!(err, StarError::InvalidInput(ref m) if m.contains("photosphere cache is empty"))
    );

    // `star/private/winds.f90:81-84,345` + `report.f90:327`: reads cached `L_phot`.
    crate::io::report_utils::set_phot_info(&mut model);
    let cached = crate::io::report_utils::cached_photosphere_info(&model)
        .expect("cached photosphere");
    model.controls.use_other_wind = true;
    model.controls.mix_wind.hot_wind_scheme = String::from("other");
    model.controls.cool_wind_rgb_scheme = String::from("other");
    model.controls.cool_wind_agb_scheme = String::from("other");
    let expected_l = cached.l_lsun * spyres_const::L_SUN;
    let mdot_before =
        crate::winds::driver::do_set_mdot_with_extras(&mut model, &extras)
            .expect("cached other_wind mdot");
    assert_eq!(extras.0.get().map(f64::to_bits), Some(expected_l.to_bits()));

    model.lum[0] *= 4.0;
    let live = crate::io::report_utils::eval_photosphere_info(&model);
    assert_ne!(live.l_lsun.to_bits(), cached.l_lsun.to_bits());
    extras.0.set(None);
    let mdot_after =
        crate::winds::driver::do_set_mdot_with_extras(&mut model, &extras)
            .expect("cached mdot ignores mutated lum[0]");
    assert_eq!(mdot_after.to_bits(), mdot_before.to_bits());
    assert_eq!(extras.0.get().map(f64::to_bits), Some(expected_l.to_bits()));

    // `winds.f90:81-84` uses `s% mstar` and `s% Teff` without synthetic
    // fallbacks: setting `mstar = 0.0` or `teff = 0.0` fails loudly.
    let mut bad_m = model.clone();
    bad_m.mstar = 0.0;
    assert!(matches!(
        crate::winds::driver::do_set_mdot_with_extras(&mut bad_m, &extras),
        Err(StarError::InvalidInput(_))
    ));
    let mut bad_t = model;
    bad_t.teff = 0.0;
    assert!(matches!(
        crate::winds::driver::do_set_mdot_with_extras(&mut bad_t, &extras),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_mdot_redo_iwind_uses_live_get_phot_info_l() {
    struct CaptureWindExtras(std::cell::Cell<Option<f64>>);
    impl crate::inlist::runner::StarExtras for CaptureWindExtras {
        fn other_wind(
            &self,
            _model: &StarModel,
            l: f64,
            _m: f64,
            _r: f64,
            _t: f64,
        ) -> Result<Option<f64>, StarError> {
            self.0.set(Some(l));
            Ok(Some(1.0e-7))
        }
    }

    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    model.controls.rotation_flag = false;
    model.controls.mix_wind.max_mdot_redo_cnt = 1;
    model.controls.max_tries_for_implicit_wind = 1;
    model.controls.iwind_tolerance = 1.0e-3;
    model.controls.iwind_lambda = 0.5;
    model.controls.use_other_wind = true;
    model.controls.mix_wind.hot_wind_scheme = String::from("other");
    model.controls.cool_wind_rgb_scheme = String::from("other");
    model.controls.cool_wind_agb_scheme = String::from("other");
    model.mstar_dot = -2.0e-7 * M_SUN / SECYER;

    // With empty cache, `select_mdot_action` (`evolve.f90:800-801`) still runs
    // and passes live `get_phot_info(..., ph_L, ...)`.
    let mut extras = CaptureWindExtras(std::cell::Cell::new(None));
    let live0 = crate::io::report_utils::eval_photosphere_info(&model);
    let mut st0 = crate::winds::mdot_redo::MdotRedoState::setup(&mut model);
    assert!(matches!(
        st0.select_action_with_extras(&mut model, SECYER, &mut extras)
            .expect("iwind without cache"),
        crate::winds::mdot_redo::SelectMdotAction::RedoWithMdot(_)
    ));
    assert_eq!(
        extras.0.get().map(f64::to_bits),
        Some(live0.l_erg.to_bits())
    );

    // With stale cached `photosphere`, end-of-step `iwind` still reads live `lum[0]`.
    crate::io::report_utils::set_phot_info(&mut model);
    model.lum[0] *= 4.0;
    let live_shifted = crate::io::report_utils::eval_photosphere_info(&model);
    assert_ne!(live_shifted.l_erg.to_bits(), live0.l_erg.to_bits());
    extras.0.set(None);
    model.mstar_dot = -2.0e-7 * M_SUN / SECYER;
    let mut st1 = crate::winds::mdot_redo::MdotRedoState::setup(&mut model);
    assert!(matches!(
        st1.select_action_with_extras(&mut model, SECYER, &mut extras)
            .expect("iwind ignores stale cache"),
        crate::winds::mdot_redo::SelectMdotAction::RedoWithMdot(_)
    ));
    assert_eq!(
        extras.0.get().map(f64::to_bits),
        Some(live_shifted.l_erg.to_bits())
    );
}

#[test]
fn test_pulse_gyre_saio_and_step_report_photosphere_paths() {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init hydro");

    assert!(crate::pulse::gyre_data::GyreDataInput::from_model(&model).is_err());
    let mut strict_model = model.clone();
    strict_model.nz = 1;
    strict_model.controls.tau_factor = 1.0;
    assert!(matches!(
        crate::pulse::exporters::get_saio_data_strict(
            &strict_model,
            false,
            false,
        ),
        Err(crate::pulse::write::PulseWriteError::Upstream(msg))
            if msg.contains("photosphere")
    ));
    assert!(matches!(
        crate::pulse::exporters::export_saio(&model, true, false),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        crate::pulse::exporters::export_pulse_by_format(&model, "saio", true),
        Err(StarError::InvalidInput(_))
    ));

    model.controls.tau_factor = 1.0;
    crate::io::report_utils::set_phot_info(&mut model);
    crate::io::report_utils::set_phot_info(&mut strict_model);
    let cached = crate::io::report_utils::cached_photosphere_info(&model)
        .expect("cached photosphere");
    let saio_before = crate::pulse::exporters::export_saio(&model, true, false)
        .expect("export_saio");

    // Shift live photospheric radius via `tau_factor < 1` without mutating interior
    // mesh arrays read by `export_saio` (on `nz == 1`, shift `strict_model.r[0]`).
    model.controls.tau_factor = 0.01;
    strict_model.r[0] *= 2.0;
    let live = crate::io::report_utils::eval_photosphere_info(&model);
    assert_ne!(live.r_rsun.to_bits(), cached.r_rsun.to_bits());

    let gyre_in = crate::pulse::gyre_data::GyreDataInput::from_model(&model)
        .expect("GyreDataInput");
    assert_eq!(gyre_in.photosphere_r.to_bits(), cached.r_rsun.to_bits());
    let (saio_global, _) = crate::pulse::exporters::get_saio_data_strict(
        &strict_model,
        false,
        false,
    )
    .expect("get_saio_data_strict");
    assert_eq!(
        saio_global[2].to_bits(),
        spyres_math::log10(cached.r_rsun).to_bits()
    );
    assert_eq!(
        crate::pulse::exporters::export_saio(&model, true, false)
            .expect("cached export_saio"),
        saio_before
    );
    // `StepReportContext::compute` (`report.f90:327`) calls `set_phot_info` live.
    let rep_ctx = crate::io::report_utils::StepReportContext::compute(&model)
        .expect("StepReportContext::compute");
    assert_eq!(rep_ctx.phot.r_rsun.to_bits(), live.r_rsun.to_bits());
    assert_ne!(rep_ctx.phot.r_rsun.to_bits(), cached.r_rsun.to_bits());
}

/// Inside a mass-losing rotating step with `premix_omega = .true.`, `other_torque`
/// at `premix_omega` runs after `do_adjust_mass` and before any solver
/// `set_Teff_info_for_eqns` call (`star/private/evolve.f90:590-627`).
/// `cached_photosphere_info` therefore retains the pre-`do_adjust_mass`
/// photospheric radius set in `set_start_of_step_info` (`:409`, `report.f90:327`),
/// rather than the shifted live `r(1)/Rsun`.
#[test]
fn test_premix_omega_other_torque_reads_cached_pre_adjust_mass_photosphere() {
    struct TorqueRecorder {
        calls: std::cell::RefCell<Vec<(f64, f64)>>,
    }
    impl crate::inlist::runner::StarExtras for TorqueRecorder {
        fn other_torque(&self, model: &StarModel) -> Option<Vec<f64>> {
            let cached = crate::io::report_utils::cached_photosphere_info(model)
                .expect("cached photosphere")
                .r_rsun;
            let live = crate::io::report_utils::eval_photosphere_info(model).r_rsun;
            self.calls.borrow_mut().push((cached, live));
            Some(vec![0.0; model.nz])
        }
    }

    let mut controls = StarControls {
        initial_mass: 15.0,
        initial_z: 0.02,
        zbase: 0.02,
        mass_change: -1.0e-5,
        rotation_flag: true,
        d_omega_flag: true,
        use_other_torque: true,
        ..StarControls::default()
    };
    controls.mix_wind.premix_omega = true;

    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("15 Msun ZAMS");
    crate::init::relax::apply_uniform_rotation(&mut model, 1.0e-5);
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    let init_r = crate::io::report_utils::set_phot_info(&mut model);
    assert!(init_r > 0.0);
    let expected_pre_step_r =
        crate::io::report_utils::cached_photosphere_info(&model)
            .expect("cached photosphere")
            .r_rsun;
    model.save_old_values();
    model.save_start_values().expect("save_start_values");

    let mut recorder = TorqueRecorder {
        calls: std::cell::RefCell::new(Vec::new()),
    };
    let rep = crate::evolve::evolve::star_evolve_step_with_extras(
        &mut model,
        false,
        false,
        true,
        &mut recorder,
    )
    .expect("step converges");
    assert!(rep.converged);
    let calls = recorder.calls.borrow();
    assert!(
        calls.len() >= 2,
        "expected premix and post-Henyey other_torque calls"
    );
    let (premix_cached_r, premix_live_r) = calls[0];
    assert_ne!(
        premix_cached_r.to_bits(),
        premix_live_r.to_bits(),
        "do_adjust_mass must shift live surface radius relative to cached"
    );
    assert_eq!(
        premix_cached_r.to_bits(),
        expected_pre_step_r.to_bits(),
        "premix_omega other_torque must see pre-do_adjust_mass photosphere_r"
    );
}

/// With `okay_to_remesh` and not the first model of the run, upstream calls
/// `set_start_of_step_info(s, 'before do_mesh')` (`star/private/evolve.f90:
/// 1882-1885`), whose `set_gradT_excess_alpha` (`evolve.f90:1790-1793`)
/// smooths against the previous `gradT_excess_alpha_old`; `new_generation`
/// then stores that result as `gradT_excess_alpha_old`
/// (`evolve_support.f90:104`), and the try's `set_start_of_step_info`
/// (`evolve.f90:409`) smooths once more.
///
/// The controls `gradT_excess_lambda1 = 0` and `gradT_excess_beta1 = 1d3`
/// put every model in the `lambda >= lambda1`, `beta <= beta1` branch, so
/// the unsmoothed alpha is 1 (`turb_info.f90:472-474`). With
/// `gradT_excess_age_fraction = f = 0.5` and no `gradT_excess_max_change`,
/// each call gives `alpha = (1 - f) + f*alpha_old` from the stored
/// `alpha_old`, not from the current alpha (`turb_info.f90:501-504`).
/// Starting from `alpha = 0`, `alpha_old = 0.5`: step A, before `do_mesh`
/// `0.5 + 0.5*0.5 = 0.75`, stored as `alpha_old`, then
/// `0.5 + 0.5*0.75 = 0.875`; step B, before `do_mesh`
/// `0.5 + 0.5*0.75 = 0.875`, stored as `alpha_old`, then
/// `0.5 + 0.5*0.875 = 0.9375`. All values are exact in binary. Without the
/// `before do_mesh` call `new_generation` would store the alpha of the
/// previous try, so step A would give `alpha_old = 0` and `alpha = 0.5`.
#[test]
fn test_gradt_excess_alpha_old_takes_before_do_mesh_alpha_over_two_steps() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        okay_to_remesh: true,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("4 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    star_evolve_step(&mut model, true, false, true).expect("first step");
    assert_eq!(model.generations, 2);
    assert!(!model.doing_first_model_of_run);

    let mw = &mut model.controls.mix_wind;
    mw.okay_to_reduce_gradt_excess = true;
    mw.gradt_excess_max_center_h1 = 1.0;
    mw.gradt_excess_min_center_he4 = 0.0;
    mw.gradt_excess_lambda1 = 0.0;
    mw.gradt_excess_beta1 = 1.0e3;
    mw.gradt_excess_age_fraction = 0.5;
    mw.gradt_excess_max_change = -1.0;
    model.aux.mixing.gradt_excess_alpha = 0.0;
    model.aux.mixing.gradt_excess_alpha_old = 0.5;

    for (step, (want_old, want_alpha)) in
        [(0.75_f64, 0.875_f64), (0.875, 0.9375)].into_iter().enumerate()
    {
        let rep = star_evolve_step(&mut model, true, false, true)
            .unwrap_or_else(|e| panic!("step {step}: {e}"));
        // A retry restarts the smoothing from a different `alpha_old`
        // (`evolve_support.rs`, `apply_step_pre_physics_with_extras`).
        assert_eq!(rep.retries, 0, "step {step} must not retry");
        assert_eq!(
            model.aux.mixing.gradt_excess_alpha_old.to_bits(),
            want_old.to_bits(),
            "step {step}: alpha_old"
        );
        assert_eq!(
            model.aux.mixing.gradt_excess_alpha.to_bits(),
            want_alpha.to_bits(),
            "step {step}: alpha"
        );
    }
}

/// `set_start_of_step_info(s, 'before do_mesh')` (`star/private/evolve.f90:
/// 1757-1800, 1884`) stores `total_angular_momentum` on the mesh before
/// `do_mesh` (`:1773`), and `new_generation` copies that value into
/// `total_angular_momentum_old` (`evolve_support.f90:93`); the same call
/// zeroes `edv` (`:1771`) and stores `starting_T_center` and `prev_Ledd`
/// (`:1784, 1787`). It leaves `power_he_burn` alone: `do_report` does not
/// call `set_power_info` (`report.f90:139-732`), so `power_he_burn_old`
/// (read by the `delta_lgL_He_limit` check, `timestep.f90:1046`) keeps the
/// end-of-step value of the previous step (`evolve.f90:715`).
///
/// In a run the end-of-step `total_angular_momentum` (`evolve.f90:717`)
/// holds the same value on the same mesh; the test clears it so that only
/// the `before do_mesh` call can supply the pre-remesh value. Without that
/// call `new_generation` would store the total on the remeshed mesh, which
/// differs because the remesh conserves J only to `1d-2`
/// (`adjust_mesh.f90:497-498`).
#[test]
fn test_before_do_mesh_start_of_step_info_sets_total_angular_momentum_old_from_pre_remesh_mesh(
) {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        rotation_flag: true,
        okay_to_remesh: true,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("4 Msun ZAMS");
    let denom = f64::from(u32::try_from(model.nz - 1).expect("nz"));
    for (k, om) in model.omega.iter_mut().enumerate() {
        let frac = f64::from(u32::try_from(k).expect("k")) / denom;
        // The scale only has to make the remesh change the total J, which
        // the precondition below checks: with 1.2e-4 the remap conserved it
        // to the bit once the step's rotation refreshes followed upstream
        // (issue #782), so 1.21e-4 is used.
        *om = 1.21e-4 * (1.0 + 1.5 * frac);
    }
    crate::hydro::rotation::use_xh_to_update_i_rot_and_j_rot(&mut model);
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    let rep =
        star_evolve_step(&mut model, true, false, true).expect("first step");
    assert_eq!(rep.retries, 0, "first step must not retry");
    assert!(!model.doing_first_model_of_run);

    let j_pre = crate::hydro::rotation::total_angular_momentum(&model);
    assert!(j_pre > 0.0);
    let t_center_pre = model.t[model.nz - 1];
    let power_he_burn_pre = model.aux.step_hist.power_he_burn;
    model.aux.step_hist.total_angular_momentum = None;
    model.aux.step_hist.starting_t_center = None;
    model.aux.step_hist.prev_ledd = None;
    model.aux.edv.resize(model.nz * model.species, 1.0);
    model.aux.edv.fill(1.0);

    // Finer mesh so `do_mesh` splits cells.
    model.controls.mesh_delta_coeff = 0.5;
    let dt_prev = model.dt;
    let (ns, nm, _) =
        crate::evolve::support::remesh_star_before_step(&mut model, dt_prev)
            .expect("remesh");
    assert!(ns + nm > 0, "the remesh must change the mesh");
    let j_post = crate::hydro::rotation::total_angular_momentum(&model);
    assert_ne!(
        j_post.to_bits(),
        j_pre.to_bits(),
        "precondition: the remesh changes the total angular momentum"
    );

    let sh = &model.aux.step_hist;
    assert_eq!(
        sh.total_angular_momentum.map(f64::to_bits),
        Some(j_pre.to_bits())
    );
    assert_eq!(
        sh.starting_t_center.map(f64::to_bits),
        Some(t_center_pre.to_bits())
    );
    assert!(sh.prev_ledd.is_some_and(|l| l > 0.0));
    assert!(model.aux.edv.iter().all(|&v| v == 0.0));
    assert_eq!(sh.power_he_burn.to_bits(), power_he_burn_pre.to_bits());

    model.save_old_values();
    let sh = &model.aux.step_hist;
    assert_eq!(
        sh.total_angular_momentum_old.map(f64::to_bits),
        Some(j_pre.to_bits()),
        "new_generation must copy the before-do_mesh total"
    );
    assert_eq!(sh.power_he_burn_old.to_bits(), power_he_burn_pre.to_bits());
}

/// `set_vars_if_needed` at the end of `prepare_for_new_step`
/// (`star/private/evolve.f90:1891`) recomputes `rho = exp(lnd)` after the
/// `use_xh_to_set_rho_to_dm_div_dV` reset has changed `lnd` only, so
/// `update_radius` reads the reset density; with `need_to_setvars = false`
/// it does nothing; `have_new_generation` is restored.
#[test]
fn test_set_vars_for_new_step_refreshes_rho_after_lnd_reset_and_respects_flag()
{
    let controls = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    let nz = model.nz;
    // Simulate the reset: change lnd without touching rho.
    for k in 0..nz {
        model.lnd[k] += 1.0e-6;
    }
    model.pack_xh();
    let stale = model.rho.clone();
    model.aux.mixing.have_new_generation = true;

    model.aux.need_to_setvars = false;
    crate::evolve::support::set_vars_for_new_step(&mut model).expect("skip");
    assert_eq!(model.rho, stale);

    model.aux.need_to_setvars = true;
    crate::evolve::support::set_vars_for_new_step(&mut model).expect("set_vars");
    for k in 0..nz {
        assert_eq!(
            model.rho[k].to_bits(),
            spyres_math::exp(model.lnd[k]).to_bits(),
            "rho(k={}) must be exp(lnd)",
            k + 1
        );
    }
    assert!(model.aux.mixing.have_new_generation);
}

struct ExitAtRelaxHook {
    exit_in_check_at_step: Option<usize>,
    exit_in_finish_at_step: Option<usize>,
    steps_seen: usize,
}

impl crate::init::relax_driver::RelaxHooks for ExitAtRelaxHook {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        crate::init::relax_driver::setup_before_relax(model);
        model.controls.ts_stop.max_timestep = 10.0 * SECYER;
        model.controls.max_years_for_timestep = 10.0;
        model.dt_next = 10.0 * SECYER;
        Ok(())
    }

    fn check_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<crate::init::relax_driver::RelaxHookResult, StarError> {
        self.steps_seen += 1;
        if self.exit_in_check_at_step == Some(self.steps_seen) {
            Ok(crate::init::relax_driver::RelaxHookResult::Terminate(
                String::from(crate::init::relax_driver::RELAX_FINISHED_OKAY),
            ))
        } else {
            Ok(crate::init::relax_driver::RelaxHookResult::KeepGoing)
        }
    }

    fn finish_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<crate::init::relax_driver::RelaxHookResult, StarError> {
        if self.exit_in_finish_at_step == Some(self.steps_seen) {
            Ok(crate::init::relax_driver::RelaxHookResult::Terminate(
                String::from(crate::init::relax_driver::RELAX_FINISHED_OKAY),
            ))
        } else {
            Ok(crate::init::relax_driver::RelaxHookResult::KeepGoing)
        }
    }
}

#[test]
fn test_1011_do_internal_evolve_clears_first_model_only_at_finish_step() {
    let base_controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut base = load_zams_model(base_controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    crate::hydro::vars::set_hydro_vars(&mut base, false, false)
        .expect("set_hydro_vars");
    base.dt_next = 10.0 * SECYER;

    // `check_model` exit on step 1 exits `evolve_loop` before
    // `finish_step` (`star/private/relax.f90:4074, 4085, 4114`), leaving
    // `doing_first_model_of_run = true`.
    let mut m_check = base.clone();
    m_check.doing_first_model_of_run = true;
    m_check.aux.step_hist.need_to_update_history_now = true;
    let mut h_check = ExitAtRelaxHook {
        exit_in_check_at_step: Some(1),
        exit_in_finish_at_step: None,
        steps_seen: 0,
    };
    crate::init::relax_driver::do_internal_evolve(
        &mut m_check,
        &mut h_check,
        true,
        &mut DefaultStarExtras,
    )
    .expect("check_model exit");
    assert!(m_check.doing_first_model_of_run);
    assert!(m_check.aux.step_hist.need_to_update_history_now);

    // `finish_model` exit on step 1 also exits before `finish_step`
    // (`star/private/relax.f90:4101-4102, 4114`).
    let mut m_finish = base.clone();
    m_finish.doing_first_model_of_run = true;
    m_finish.aux.step_hist.need_to_update_history_now = true;
    let mut h_finish = ExitAtRelaxHook {
        exit_in_check_at_step: None,
        exit_in_finish_at_step: Some(1),
        steps_seen: 0,
    };
    crate::init::relax_driver::do_internal_evolve(
        &mut m_finish,
        &mut h_finish,
        true,
        &mut DefaultStarExtras,
    )
    .expect("finish_model exit");
    assert!(m_finish.doing_first_model_of_run);
    assert!(m_finish.aux.step_hist.need_to_update_history_now);

    // Step 1 reaches `finish_step` (`doing_first_model_of_run = false`),
    // then step 2's `prepare_for_new_step` clears `need_to_update_history_now`
    // (`evolve.f90:1942, 2366`) before exiting on step 2 `check_model`.
    let mut m_two = base;
    m_two.controls.output.history_interval = 10;
    m_two.doing_first_model_of_run = true;
    m_two.aux.step_hist.need_to_update_history_now = true;
    let mut h_two = ExitAtRelaxHook {
        exit_in_check_at_step: Some(2),
        exit_in_finish_at_step: None,
        steps_seen: 0,
    };
    crate::init::relax_driver::do_internal_evolve(
        &mut m_two,
        &mut h_two,
        true,
        &mut DefaultStarExtras,
    )
    .expect("two-step relax exit");
    assert!(!m_two.doing_first_model_of_run);
    assert!(!m_two.aux.step_hist.need_to_update_history_now);
}

struct FinishStepNumRelaxExtras {
    trigger_model: usize,
    num_relax_steps: isize,
    done: bool,
}

impl StarExtras for FinishStepNumRelaxExtras {
    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if !self.done && model.model_number == self.trigger_model {
            self.done = true;
            if let Err(e) = crate::init::relax_driver::do_relax_num_steps(
                model,
                self.num_relax_steps,
                10.0 * SECYER,
                &mut DefaultStarExtras,
            ) {
                return ExtrasDirective::Error(e.to_string());
            }
        }
        ExtrasDirective::KeepGoing
    }
}

fn run_post_relax_interval_case(
    label: &str,
    history_interval: usize,
    num_relax_steps: isize,
) -> Vec<f64> {
    let base = std::env::temp_dir().join(format!(
        "spyres_star_1011_cadence_{label}_{}",
        std::process::id()
    ));
    let case_dir = base.join("case");
    let out_dir = base.join("out");
    std::fs::create_dir_all(&case_dir).expect("mkdir case");
    std::fs::create_dir_all(&out_dir).expect("mkdir out");
    std::fs::write(
        case_dir.join("history_columns.list"),
        "model_number\nstar_age\nstar_mass\n",
    )
    .expect("write history_columns.list");
    std::fs::write(
        case_dir.join("inlist"),
        format!(
            "&star_job\n\
               set_initial_model_number = .true.\n\
               initial_model_number = 0\n\
             /\n\
             &kap\n\
               Zbase = 0.02d0\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
               initial_z = 0.02d0\n\
               history_interval = {history_interval}\n\
               write_profiles_flag = .false.\n\
               max_model_number = 9\n\
             /\n"
        ),
    )
    .expect("write inlist");
    let bundle =
        InlistBundle::from_file(&case_dir.join("inlist")).expect("bundle");
    let mut extras = FinishStepNumRelaxExtras {
        trigger_model: 6,
        num_relax_steps,
        done: false,
    };
    let mut model = crate::init::job_init::init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut extras,
    )
    .expect("init model");
    let mut lw = crate::StarLogsWriter::for_stage(
        &model,
        &case_dir,
        &out_dir,
        None,
        Some(false),
    )
    .expect("logs writer");
    let rep = crate::inlist::runner::run_inlist_stage_with_logs(
        &mut model,
        &bundle,
        &mut extras,
        None,
        Some(&mut lw),
    )
    .expect("run stage");
    assert_eq!(rep.termination_code, "max_model_number");
    let tbl =
        crate::read_mesa_log_file(&out_dir.join("LOGS").join("history.data"))
            .expect("read history.data");
    let models = tbl.column("model_number").expect("model_number").to_vec();
    let _ = std::fs::remove_dir_all(&base);
    models
}

#[test]
fn test_1011_post_relax_cadence_overwrites_interval_row_per_evolve_1942() {
    // On model 6 (`history_interval = 3`), `do_one_check_model` arms
    // `need_to_update_history_now = true`. Running `do_relax_num_steps(2)`
    // in `extras_finish_step` runs relax steps 7 and 8; step 8's
    // `prepare_for_new_step` clears `need_to_update_history_now = false`
    // (`evolve.f90:1942`) and `8 % 3 != 0` (`do_one_utils.f90:514-534`),
    // so `star_finish_step` (`evolve.f90:2325`) skips main step 6.
    assert_eq!(
        run_post_relax_interval_case("skip6", 3, 2),
        vec![1.0, 3.0, 9.0]
    );

    // When the final relax step (`model 8`) satisfies `mod(8, 2) == 0`,
    // `do_bare_bones_check_model` re-arms `need_to_update_history_now = true`
    // while `do_history_file = false` (`relax.f90:3986`) keeps it armed
    // until main `star_finish_step`, which writes model 6.
    assert_eq!(
        run_post_relax_interval_case("keep6", 2, 2),
        vec![1.0, 2.0, 4.0, 6.0, 8.0, 9.0]
    );
}

#[test]
fn test_1011_abnormal_rel_e_err_writes_no_history_row_on_step_and_cap_zero() {
    for &(label, max_steps_cap, history_interval_override) in &[
        ("step_default", Some(5_usize), None),
        ("step_override", Some(5_usize), Some(1_usize)),
        ("cap0_default", Some(0_usize), None),
        ("cap0_override", Some(0_usize), Some(1_usize)),
    ] {
        struct DirGuard(std::path::PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let base = std::env::temp_dir().join(format!(
            "spyres_star_1011_abnormal_{label}_{}",
            std::process::id()
        ));
        let _guard = DirGuard(base.clone());
        let case_dir = base.join("case");
        let out_dir = base.join("out");
        std::fs::create_dir_all(&case_dir).expect("mkdir case");
        std::fs::create_dir_all(&out_dir).expect("mkdir out");
        std::fs::write(
            case_dir.join("history_columns.list"),
            "model_number\nstar_age\n",
        )
        .expect("write history_columns.list");
        std::fs::write(
            case_dir.join("inlist"),
            "&star_job\n\
             /\n\
             &kap\n\
               Zbase = 0.02d0\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
               initial_z = 0.02d0\n\
               history_interval = 1\n\
               write_profiles_flag = .false.\n\
               max_abs_rel_run_E_err = 1.0d-30\n\
             /\n",
        )
        .expect("write inlist");
        let bundle =
            InlistBundle::from_file(&case_dir.join("inlist")).expect("bundle");
        let mut extras = DefaultStarExtras;
        let mut model = crate::init::job_init::init_or_update_model_from_bundle(
            &bundle,
            None,
            &mut extras,
        )
        .expect("init model");
        crate::hydro::vars::set_hydro_vars(&mut model, false, false)
            .expect("set_hydro_vars");
        model.aux.total_energy = -1.0e48;
        model.aux.cumulative_energy_error = 1.0e40;
        model.aux.step_hist.cumulative_energy_error_old = 1.0e40;
        model.aux.step_hist.need_to_update_history_now = true;
        let mut lw = crate::StarLogsWriter::for_stage(
            &model,
            &case_dir,
            &out_dir,
            history_interval_override,
            Some(false),
        )
        .expect("logs writer");
        let rep = crate::inlist::runner::run_inlist_stage_with_logs(
            &mut model,
            &bundle,
            &mut extras,
            max_steps_cap,
            Some(&mut lw),
        )
        .expect("run stage");
        assert_eq!(
            rep.termination_code, "exceeded max abs rel_run_E_err",
            "{label}"
        );
        assert!(
            !out_dir.join("LOGS").join("history.data").exists(),
            "{label}: abnormal termination must skip history write (`run_star_support.f90:254,740-744`)"
        );
    }
}

#[test]
fn test_1011_run_stage_redo_latches_report_flags_and_profile_cadence() {
    struct DirGuard(std::path::PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let base = std::env::temp_dir().join(format!(
        "spyres_star_1011_stage_latch_{}",
        std::process::id()
    ));
    let _guard = DirGuard(base.clone());
    let (case_dir, out_dir) = (base.join("case"), base.join("out"));
    std::fs::create_dir_all(&case_dir).expect("mkdir case");
    std::fs::create_dir_all(&out_dir).expect("mkdir out");
    std::fs::write(case_dir.join("history_columns.list"), "model_number\nstar_age\n")
        .expect("history_columns.list");
    std::fs::write(case_dir.join("profile_columns.list"), "zone\nlogRho\n")
        .expect("profile_columns.list");
    std::fs::write(
        case_dir.join("inlist"),
        "&star_job\n\
           set_initial_model_number = .true.\n\
           initial_model_number = 0\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 2.0d0\n\
           initial_z = 0.02d0\n\
           history_interval = 50\n\
           profile_interval = 2\n\
           terminal_interval = 1\n\
           write_profiles_flag = .true.\n\
           num_trace_history_values = 1\n\
         /\n",
    )
    .expect("inlist");
    let bundle = InlistBundle::from_file(&case_dir.join("inlist")).expect("bundle");
    let mut extras = DefaultStarExtras;
    let mut probe =
        crate::init::job_init::init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("probe init");
    let mut model = probe.clone();
    probe.dt = 1.0 * SECYER;
    probe.dt_next = probe.dt;
    star_evolve_step(&mut probe, false, false, true).expect("probe warmup");
    probe.dt = 1.0e5 * SECYER;
    probe.dt_next = probe.dt;
    let h1_init = center_avg_x_by_name(&probe, "h1").expect("h1 init");
    star_evolve_step(&mut probe, false, false, true).expect("probe step");
    let drop = h1_init - center_avg_x_by_name(&probe, "h1").expect("h1 after");

    model.dt = 1.0 * SECYER;
    model.dt_next = model.dt;
    let mut lw = StarLogsWriter::for_stage(&model, &case_dir, &out_dir, None, None)
        .expect("logs writer");
    let mut stepper = crate::inlist::runner::StageStepper::begin(
        &mut model, &bundle, &mut extras, Some(10), Some(&mut lw),
    )
    .expect("begin");

    assert!(!stepper.step(&mut model, &mut extras, Some(&mut lw)).expect("step 1"));
    model.dt = 1.0 * SECYER;
    model.dt_next = model.dt;
    assert!(!stepper.step(&mut model, &mut extras, Some(&mut lw)).expect("step 2"));
    let hist_2 =
        read_mesa_log_file(&out_dir.join("LOGS").join("history.data")).expect("hist 2");
    let idx_2 = read_profiles_index_file(&out_dir.join("LOGS").join("profiles.index"))
        .expect("idx 2");
    assert_eq!(hist_2.column("model_number"), Some(&[1.0][..]));
    assert_eq!(idx_2.entries.len(), 2);

    model.dt = 1.0e5 * SECYER;
    model.dt_next = model.dt;
    model.controls.output.need_to_set_history_names_etc = true;
    model.controls.xa_central_lower_limit_species = vec![String::from("h1")];
    model.controls.xa_central_lower_limit = vec![h1_init - 0.70 * drop];
    model.controls.ts_stop.when_to_stop_atol = 0.05 * drop;
    model.controls.ts_stop.when_to_stop_rtol = 0.0;
    assert!(!stepper.step(&mut model, &mut extras, Some(&mut lw)).expect("step 3"));
    assert!(model.num_redos >= 1 && !model.controls.output.need_to_set_history_names_etc);
    let hist_3 =
        read_mesa_log_file(&out_dir.join("LOGS").join("history.data")).expect("hist 3");
    let idx_3 = read_profiles_index_file(&out_dir.join("LOGS").join("profiles.index"))
        .expect("idx 3");
    assert_eq!(hist_3.column("model_number"), Some(&[1.0, 3.0][..]));
    assert_eq!(idx_3.entries.len(), 3);
    assert_eq!(idx_3.entries[2].priority, 2);
}
