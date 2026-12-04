// SPDX-License-Identifier: GPL-3.0-or-later
//! The surface removal that relaxes to a trimmed model, at MESA `26.4.1`:
//! `do_relax_to_star_cut` (`star/private/remove_shells.f90:1156-1404`), reached
//! from `do_remove_surface` when `remove_surface_by_relax_to_star_cut` is set
//! (`remove_shells.f90:1024-1035`) and from `star_relax_to_star_cut`
//! (`star/public/star_lib.f90:2540-2550`).
//!
//! The routine saves the composition and entropy profiles of the cells from
//! `k_remove` inward, loads a ZAMS model of the mass interior to that cell on
//! `basic.net`, restores the net, and relaxes the new model onto the saved
//! profiles with `do_relax_composition` and `do_relax_entropy`.

use std::path::Path;

use spyres_const::{AVO, KERG, M_SUN};

use crate::controls::controls::StarError;
use crate::inlist::runner::StarExtras;
use crate::micro::micro::change_model_network_with_adjust;
use crate::state::model::StarModel;
use crate::init::relax_comp::CompositionProfile;
use crate::init::relax_entropy::{do_relax_entropy, RelaxEntropyTarget};
use crate::init::relax_mass_comp::do_relax_composition;
use crate::init::job_init::prepare_new_model_for_relax;
use crate::init::zams::{load_zams_model_from_catalog, ZamsCatalog};

/// Net that the ZAMS model is loaded on (`remove_shells.f90:1303`).
const ZAMS_NET: &str = "basic.net";

/// `do_remove_surface_at_cell_k` (`star/private/remove_shells.f90:729-740`),
/// the routine behind `star_remove_surface_at_cell_k`, followed by
/// `do_remove_surface` (`remove_shells.f90:996-1035`): removes the cells
/// outside `k_remove` (1-based; the cell `k_remove` becomes the outermost).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `remove_surface_by_relax_to_star_cut`
/// is not set, because only the relaxing removal is ported (`#153` tracks the
/// mesh-pruning removal), and the errors of [`do_relax_to_star_cut`].
pub fn remove_surface_at_cell_k(
    model: &mut StarModel,
    k_remove: usize,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    // `if (k <= 1) return` (`remove_shells.f90:738`), and
    // `surface_k == 1` in `do_remove_surface` (`remove_shells.f90:1012-1015`).
    if k_remove <= 1 {
        return Ok(());
    }
    if !model.job.remove_surface_by_relax_to_star_cut {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface without remove_surface_by_relax_to_star_cut \
             (do_prune_mesh_surface, star/private/remove_shells.f90:1037-1149) \
             is not ported (#153)",
        )));
    }
    // `remove_shells.f90:1024-1030`: upstream sets `ierr = -1` and stops.
    if model.r_center != 0.0 {
        return Err(StarError::InvalidInput(String::from(
            "remove surface currently requires model with inner boundary at \
             true center of star (star/private/remove_shells.f90:1025-1029)",
        )));
    }
    let (do_jrot, do_entropy, turn_off) = (
        model.job.remove_surface_do_jrot,
        model.job.remove_surface_do_entropy,
        model.job.remove_surface_turn_off_energy_sources_and_sinks,
    );
    do_relax_to_star_cut(
        model, k_remove, do_jrot, do_entropy, turn_off, search_dir, extras,
    )
}

/// The entropy profile that `do_relax_to_star_cut` saves for the entropy
/// relax, `entropy(:) = s% entropy(k_remove:s% nz)*avo*kerg`
/// (`star/private/remove_shells.f90:1253-1255`), for the cells from the
/// 0-based cell `kr` inward (erg g^-1 K^-1, shape `(nz - kr,)`).
///
/// Upstream reads `s% entropy` as `do_report` last left it,
/// `exp(lnS)/(avo*kerg)` in $k_B$ per baryon (`star/private/report.f90:278`;
/// `do_report` runs in `finish_load_model`, `read_model.f90:198`,
/// `set_start_of_step_info`, `evolve.f90:1774`, and at step end,
/// `evolve.f90:721`). Both roundings (`/ (AVO * KERG)` then `* AVO * KERG`)
/// are preserved.
fn saved_entropy_profile(model: &StarModel, kr: usize) -> Vec<f64> {
    model.entropy[kr..model.nz]
        .iter()
        .map(|&s| s * AVO * KERG)
        .collect()
}

/// `do_relax_to_star_cut` (`star/private/remove_shells.f90:1156-1404`):
/// relaxes `model` to a model whose outermost cell is the current cell
/// `k_remove` (1-based), keeping the composition and, with `do_entropy`, the
/// entropy of the cells that remain.
///
/// `turn_off_energy_sources_and_sinks` zeroes `non_nuc_neu_factor` and
/// `eps_nuc_factor` and zeros `num_trace_history_values` during the relaxes
/// (`remove_shells.f90:1321`, restored at `:1388`), while preserving
/// `need_to_set_history_names_etc` and `need_to_update_history_now` across the
/// ZAMS reload. The ZAMS model is built fresh rather than reloaded into the
/// old arrays, so state that upstream leaves in place (`dt_next`, the solver
/// counters, the energy error and heating sums) is carried over by hand.
/// `star_age` is not carried over:
/// the load's `finish_load_model` derives it from `time = 0` and
/// `model_number = 0` (`do_report`, `star/private/report.f90:215-223`), each
/// relax restores the value it found (`restore_stuff`,
/// `star/private/relax.f90:4245`), and only `time` is restored at the end
/// (`remove_shells.f90:1386`), so `star_age` is `0` until the next
/// `do_report`.
///
/// As upstream, the velocity flags are restored afterwards, and `v` and `u`
/// restart at zero (`remove_shells.f90:1373-1382`). `RTI_flag` is not
/// restored (#533). Rotation comes back only with `do_jrot`, which relaxes
/// `j_rot` to the saved profile with `do_relax_angular_momentum` after the
/// composition relax (`:1327-1342`); without it the model stays
/// non-rotating (`:1277-1280`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `k_remove` is outside `1..=nz`
/// (upstream would index outside the arrays), when `initial_mass` of the
/// cut lies outside the ZAMS catalog (`get_zams_model` would run
/// `do_relax_mass`, `#154`), and the errors of the net change and the
/// relaxes.
pub fn do_relax_to_star_cut(
    model: &mut StarModel,
    k_remove: usize,
    do_jrot: bool,
    do_entropy: bool,
    turn_off_energy_sources_and_sinks: bool,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if k_remove < 1 || k_remove > nz {
        return Err(StarError::InvalidInput(format!(
            "do_relax_to_star_cut: k_remove = {k_remove} is outside 1..={nz} \
             (star/private/remove_shells.f90:1206-1222)"
        )));
    }
    // `rotation_flag = do_jrot .and. s% rotation_flag` (`remove_shells.f90:1210-1214`).
    let rotation_flag = do_jrot && model.controls.rotation_flag;
    let tap = crate::io::phase_tap::RelaxScope::enter("star_cut", model);
    crate::io::phase_tap::relax_sub_kind("star_cut", "cut_pre", model);
    let kr = k_remove - 1;
    let species = model.species;
    let num_pts = nz - kr;

    // `remove_shells.f90:1191-1205`.
    let eps_nuc_factor = model.controls.eps_nuc_factor;
    let non_nuc_neu_factor = model.controls.non_nuc_neu_factor;
    let net_name = model.job.net_name.clone();
    let num_trace_history_values =
        model.controls.output.num_trace_history_values;
    let need_to_set_history_names_etc =
        model.controls.output.need_to_set_history_names_etc;
    let need_to_update_history_now =
        model.aux.step_hist.need_to_update_history_now;
    let time = model.time_sec;
    let model_number = model.model_number;
    let cumulative_energy_error = model.aux.cumulative_energy_error;
    let cumulative_extra_heating = model.aux.step_hist.cumulative_extra_heating;

    // Cell-centered exterior mass fraction of the remaining mass
    // (`remove_shells.f90:1218-1222`).
    let q_cut = model.q[kr];
    let mut xq = Vec::with_capacity(num_pts);
    xq.push(model.dq[kr] / 2.0 / q_cut);
    for j in 1..num_pts {
        xq.push(
            xq[j - 1] + (model.dq[kr + j] + model.dq[kr + j - 1]) / q_cut / 2.0,
        );
    }
    // `xa(:,:) = s% xa(:,k_remove:s% nz)` (`remove_shells.f90:1248`).
    let xa = model.xa[kr * species..nz * species].to_vec();
    let entropy = saved_entropy_profile(model, kr);
    // `j_rot(:) = s% j_rot(k_remove:s% nz)` (`remove_shells.f90:1249-1251`).
    let j_rot = rotation_flag.then(|| model.j_rot[kr..nz].to_vec());
    let profile = CompositionProfile {
        num_pts,
        species,
        xq: xq.clone(),
        xa,
    };
    // Built before the model is touched so that a bad profile leaves it as
    // it was (`interp_pm` errors, `relax.f90:803-804`).
    let entropy_target = if do_entropy {
        Some(RelaxEntropyTarget::new(&xq, &entropy)?)
    } else {
        None
    };

    // The ZAMS model of the mass inside the cut, with the velocity,
    // rotation and RTI flags off (`remove_shells.f90:1257-1281`). `v_flag`
    // and `u_flag` come back below.
    let v_flag = model.controls.v_flag;
    let u_flag = model.controls.u_flag;
    let have_mlt_vc = model.aux.have_mlt_vc;
    let photo_interval = model.controls.output.photo_interval;
    let initial = (
        model.controls.initial_z,
        model.controls.initial_y,
        model.controls.initial_mass,
    );
    let mut controls = model.controls.clone();
    controls.v_flag = false;
    controls.u_flag = false;
    // Upstream saves `RTI_flag` but never restores it (#533).
    controls.rti_flag = false;
    controls.rotation_flag = false;
    // `set_rotation_flag(id, .false., ierr)` also turns `w_div_wc_flag` and
    // `j_rot_flag` off (`star/private/set_flags.f90:766-772`), and the
    // `set_rotation_flag(id, .true., ierr)` after the composition relax turns
    // them back on only with `use_w_div_wc_flag_with_rotation` (`:775-783`,
    // not ported, #505; default `.false.`). The ZAMS model is built without
    // the `w_div_wc` variable and the run goes on without it. The call runs
    // only `if (s% rotation_flag)` (`remove_shells.f90:1278-1279`), so a model
    // already without rotation keeps its `w_div_wc_flag`.
    if model.controls.rotation_flag {
        controls.w_div_wc_flag = false;
    }
    controls.output.photo_interval = 10_000_000;
    controls.initial_z = 0.02;
    controls.initial_y = 0.28;
    controls.initial_mass = model.m[kr] / M_SUN;
    let mut job = model.job.clone();
    job.net_name = String::from(ZAMS_NET);
    let mut new =
        load_zams_model_from_catalog(ZamsCatalog::builtin(), controls, job)?;
    if new.controls.initial_mass != model.m[kr] / M_SUN {
        return Err(StarError::InvalidInput(format!(
            "do_relax_to_star_cut: the cut mass {} Msun is outside the ZAMS \
             catalog, where get_zams_model relaxes the mass with \
             do_relax_mass (star/private/init_model.f90:119-126, #154)",
            model.m[kr] / M_SUN
        )));
    }

    // State that upstream keeps in `s` across `load_zams_model`.
    // `other_star_info` is nullified only when the star is created
    // (`star/private/init.f90:265`); `load_zams_model` allocates new,
    // uninitialised arrays for `s` and leaves it alone, so the next remesh
    // still receives the storage the last remesh before the cut kept
    // (`adjust_mesh.f90:302-319`, `DECISIONS #83`). `s% prev_mesh_nz = 0`
    // just before the load (`star/private/remove_shells.f90:1301`), so the
    // new storage has ZAMS `nz + nz_alloc_extra` faces
    // (`init_model.f90:102-103`, `alloc.f90:486-489`).
    new.aux.remesh_omega_storage =
        std::mem::take(&mut model.aux.remesh_omega_storage);
    new.aux.remesh_omega_storage.mark_fresh_load(0, new.nz);
    // `s% gradT_excess_alpha` and `s% gradT_excess_alpha_old` are set to 0
    // only when the star is allocated (`star/private/init.f90:701-702`, in
    // `set_starting_star_data` from `alloc_star_data`), so they keep the
    // values of the last step before the cut; the first relax step's
    // `set_vars_if_needed` reads the old alpha before `set_gradT_excess_alpha`
    // sets a new one (`star/private/evolve.f90:1769, 1791`).
    new.aux.mixing.gradt_excess_alpha = model.aux.mixing.gradt_excess_alpha;
    new.aux.mixing.gradt_excess_alpha_old =
        model.aux.mixing.gradt_excess_alpha_old;
    new.eos_config = model.eos_config;
    new.kap_config = model.kap_config.clone();
    new.star_age_old = model.star_age_old;
    // The `&controls` namelist variables live in `ctrls_io`, not in the
    // star, so a load leaves them as the last read set them
    // (`star/private/ctrls_io.f90:600-711`).
    new.controls_namelist = model.controls_namelist.take();
    new.total_num_solver_iterations = model.total_num_solver_iterations;
    new.total_num_solver_calls = model.total_num_solver_calls;
    // `num_retries` is zeroed only when the star is allocated
    // (`set_starting_star_data`, `star/private/init.f90:500, 739`), not by
    // `load_zams_model`, so the run's count carries across the cut.
    new.num_retries = model.num_retries;
    // `dt_next` stays unless it is not positive, and `model_builder` then
    // limits it by `max_years_for_timestep` (`init.f90:1018-1022, 1068-1069`).
    if model.dt_next > 0.0 {
        new.dt_next = model.dt_next;
    }
    new.dt = 0.0;
    if new.controls.max_years_for_timestep > 0.0 {
        new.dt_next = new
            .dt_next
            .min(spyres_const::SECYER * new.controls.max_years_for_timestep);
    }
    // `s% model_number = 0` and `s% time = 0` for the relaxes
    // (`remove_shells.f90:1203-1205`); `load_zams_model` leaves the
    // existing `need_to_set_history_names_etc` / `need_to_update_history_now`
    // flags in place (`remove_shells.f90:1306`).
    new.controls.output.need_to_set_history_names_etc =
        need_to_set_history_names_etc;
    new.aux.step_hist.need_to_update_history_now = need_to_update_history_now;
    new.model_number = 0;
    new.time_sec = 0.0;
    *model = new;

    // `change_net(id, .true., net_name)` (`remove_shells.f90:1309-1311`).
    change_model_network_with_adjust(model, &net_name, search_dir, true)?;
    // `load_zams_model` ends in `finish_load_model`.
    prepare_new_model_for_relax(model, extras)?;
    model.aux.have_mlt_vc = have_mlt_vc;
    crate::io::phase_tap::relax_sub_kind("star_cut", "cut_zams_net", model);

    if turn_off_energy_sources_and_sinks {
        model.controls.non_nuc_neu_factor = 0.0;
        model.controls.eps_nuc_factor = 0.0;
    }

    model.controls.output.num_trace_history_values = 0;
    do_relax_composition(
        model,
        model.job.num_steps_to_relax_composition,
        &profile,
        extras,
    )?;
    crate::io::phase_tap::relax_sub_kind("star_cut", "cut_post_comp", model);
    // Rotation back on, then relax `j_rot` to the saved profile
    // (`remove_shells.f90:1327-1342`).
    if let Some(j_rot) = j_rot {
        crate::controls::job_rotation::set_flags_rotation_flag_on(model);
        crate::hydro::rotation::set_rotation_info(model, false);
        crate::rotation::mix_info::set_rotation_mixing_info(model)?;
        let job = &model.job;
        let config = crate::init::relax_mass_comp::RelaxAngularMomentumConfig {
            timescale_for_relax_angular_momentum: job
                .timescale_for_relax_angular_momentum,
            max_dt_for_relax_angular_momentum: job
                .max_dt_for_relax_angular_momentum,
            num_timescales_for_relax_angular_momentum: job
                .num_timescales_for_relax_angular_momentum,
            constant_omega_center: job
                .relax_angular_momentum_constant_omega_center,
        };
        let max_steps = job.max_steps_to_relax_angular_momentum;
        crate::init::relax_mass_comp::do_relax_angular_momentum(
            model, max_steps, &j_rot, &xq, config, extras,
        )?;
        crate::io::phase_tap::relax_sub_kind("star_cut", "cut_post_jrot", model);
    }
    if let Some(target) = entropy_target {
        let max_steps = model.job.max_steps_to_relax_entropy;
        do_relax_entropy(model, max_steps, target, extras)?;
        crate::io::phase_tap::relax_sub_kind("star_cut", "cut_post_entropy", model);
    }

    // `s% generations = 1`, then the velocity flags come back with zero
    // velocities (`set_v_flag`, `set_u_flag`; `remove_shells.f90:1373-1382`).
    model.generations = 1;
    let nz_new = model.nz;
    if v_flag {
        model.controls.v_flag = true;
        model.v = vec![0.0; nz_new];
        model.v_start = vec![0.0; nz_new];
        model.v_center = 0.0;
    }
    if u_flag {
        model.controls.u_flag = true;
        model.u = vec![0.0; nz_new];
        model.u_start = vec![0.0; nz_new];
    }
    model.layout = crate::controls::controls::VarLayout::from_controls(
        model.species,
        &model.controls,
    );

    // `remove_shells.f90:1384-1402`.
    model.doing_first_model_of_run = false;
    model.time_sec = time;
    model.model_number = model_number;
    model.controls.output.num_trace_history_values = num_trace_history_values;
    model.aux.cumulative_energy_error = cumulative_energy_error;
    model.aux.step_hist.cumulative_extra_heating = cumulative_extra_heating;
    model.controls.non_nuc_neu_factor = non_nuc_neu_factor;
    model.controls.eps_nuc_factor = eps_nuc_factor;
    (
        model.controls.initial_z,
        model.controls.initial_y,
        model.controls.initial_mass,
    ) = initial;
    model.controls.output.photo_interval = photo_interval;
    model.aux.need_to_setvars = true;
    crate::io::phase_tap::relax_sub_kind("star_cut", "cut_post_restore", model);
    tap.exit(model);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::controls::{StarControls, StarJobControls};
    use crate::inlist::runner::DefaultStarExtras;

    /// A 1 Msun ZAMS model whose composition varies smoothly with `q`
    /// (`X_{h1}` raised by `0.1 (1 - q)`, `X_{he4}` lowered to match), set up
    /// as `prepare_new_model_for_relax` leaves a model for a relax.
    fn graded_zams_model() -> StarModel {
        let mut model = crate::init::zams::load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS should load");
        let sp = model.species;
        let h1 = model.iso_names.iter().position(|n| n == "h1").unwrap();
        let he4 = model.iso_names.iter().position(|n| n == "he4").unwrap();
        for k in 0..model.nz {
            let d = 0.1 * (1.0 - model.q[k]);
            model.xa[k * sp + h1] += d;
            model.xa[k * sp + he4] -= d;
        }
        model.job.num_steps_to_relax_composition = 2;
        model.job.max_steps_to_relax_entropy = 3;
        model
    }

    fn h1_index(model: &StarModel) -> usize {
        model.iso_names.iter().position(|n| n == "h1").unwrap()
    }

    #[test]
    fn cut_keeps_mass_composition_and_restores_run_state() {
        let mut model = graded_zams_model();
        prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
            .expect("prepare");
        model.job.remove_surface_by_relax_to_star_cut = true;
        let kr = 300;
        let m_cut = model.m[kr - 1];
        let q_cut = model.q[kr - 1];
        let h1 = h1_index(&model);
        let sp = model.species;
        let x_h1_cut = model.xa[(kr - 1) * sp + h1];
        let x_h1_center = model.xa[(model.nz - 1) * sp + h1];
        let nz_old = model.nz;
        model.model_number = 7;
        model.star_age = 3.5e6;
        model.time_sec = 11.0;
        model.dt_next = 1.0e3;
        model.num_retries = 9;
        model.controls_namelist =
            Some(crate::controls::read_controls::ControlsNamelist {
                section: crate::inlist::parser::SectionControls::default(),
                allow_unsupported_controls: false,
            });
        let before = (
            model.model_number,
            model.time_sec,
            model.controls.initial_z,
            model.controls.initial_y,
            model.controls.initial_mass,
            model.controls.eps_nuc_factor,
            model.controls.non_nuc_neu_factor,
            model.controls.output.photo_interval,
            model.job.net_name.clone(),
            model.dt_next,
        );

        remove_surface_at_cell_k(&mut model, kr, None, &mut DefaultStarExtras)
            .expect("relax to star cut");

        assert!(model.nz < nz_old);
        // The new model holds the mass interior to the cut.
        assert!((model.mstar - m_cut).abs() <= 1.0e-12 * m_cut);
        assert!(model.m_center == 0.0 && model.r_center == 0.0);
        // `do_relax_composition` sets the new cells to the saved profile.
        let sp_new = model.species;
        assert_eq!(sp_new, sp);
        let x_surf = model.xa[h1];
        let x_cent = model.xa[(model.nz - 1) * sp_new + h1];
        assert!((x_surf - x_h1_cut).abs() <= 2.0e-3, "{x_surf} {x_h1_cut}");
        assert!(
            (x_cent - x_h1_center).abs() <= 2.0e-3,
            "{x_cent} {x_h1_center}"
        );
        assert!(q_cut > 0.99, "the cut keeps nearly all the mass");
        // State restored by `remove_shells.f90:1384-1402` and carried over.
        let after = (
            model.model_number,
            model.time_sec,
            model.controls.initial_z,
            model.controls.initial_y,
            model.controls.initial_mass,
            model.controls.eps_nuc_factor,
            model.controls.non_nuc_neu_factor,
            model.controls.output.photo_interval,
            model.job.net_name.clone(),
            model.dt_next,
        );
        assert_eq!(before, after);
        // Only `time` is restored (`remove_shells.f90:1386`): `star_age` is
        // the `0` the load derived from `time = 0` and `model_number = 0`.
        assert_eq!(model.star_age.to_bits(), 0.0_f64.to_bits());
        assert!(!model.doing_first_model_of_run);
        assert_eq!(model.generations, 1);
        assert!(model.aux.need_to_setvars);
        assert!(model.aux.relax_entropy.is_none());
        // The `&controls` namelist state survives the load
        // (`star/private/ctrls_io.f90:600-711`), for a later
        // `star_read_controls`.
        assert!(model.controls_namelist.is_some());
        // `num_retries` keeps the run's count (`init.f90:500, 739`).
        assert_eq!(model.num_retries, 9);
    }

    /// Records `(gradT_excess_alpha, gradT_excess_alpha_old)` at the first
    /// `other_alpha_mlt` call, then stops the cut.
    struct RecordGradtExcessAlpha(std::sync::Mutex<Option<(f64, f64)>>);

    impl crate::state::hydro_state::StarModelHook for RecordGradtExcessAlpha {
        fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
            let mut seen = self.0.lock().expect("recorder lock");
            seen.get_or_insert((
                model.aux.mixing.gradt_excess_alpha,
                model.aux.mixing.gradt_excess_alpha_old,
            ));
            Err(StarError::InvalidInput(String::from("recorded")))
        }
    }

    struct AlphaRecorderExtras(crate::state::hydro_state::StarModelHookHandle);

    impl crate::inlist::runner::StarExtras for AlphaRecorderExtras {
        fn other_alpha_mlt_handle(
            &self,
        ) -> Option<crate::state::hydro_state::StarModelHookHandle> {
            Some(self.0.clone())
        }
    }

    /// `gradT_excess_alpha` and `gradT_excess_alpha_old` are zeroed only
    /// when the star is allocated (`star/private/init.f90:701-702`), so the
    /// first `set_vars` on the model inside the cut sees the values from
    /// before the cut.
    #[test]
    fn cut_carries_gradt_excess_alpha_into_the_first_set_vars_after_the_load() {
        let mut model = graded_zams_model();
        prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
            .expect("prepare");
        model.aux.mixing.gradt_excess_alpha = 0.375;
        model.aux.mixing.gradt_excess_alpha_old = 0.25;
        model.controls.use_other_alpha_mlt = true;
        let recorder = std::sync::Arc::new(RecordGradtExcessAlpha(
            std::sync::Mutex::new(None),
        ));
        let mut extras = AlphaRecorderExtras(
            crate::state::hydro_state::StarModelHookHandle(recorder.clone()),
        );
        let err = do_relax_to_star_cut(
            &mut model,
            300,
            false,
            false,
            false,
            None,
            &mut extras,
        )
        .expect_err("the recorder stops the cut");
        assert!(err.to_string().contains("recorded"), "{err}");
        let seen = recorder.0.lock().expect("recorder lock").expect("called");
        assert_eq!(seen.0.to_bits(), 0.375_f64.to_bits());
        assert_eq!(seen.1.to_bits(), 0.25_f64.to_bits());
    }

    /// `entropy(:) = s% entropy(k_remove:nz)*avo*kerg` with `s% entropy =
    /// exp(lnS)/(avo*kerg)` from `do_report` (`remove_shells.f90:1253-1255`,
    /// `report.f90:278`): the saved target is the cgs entropy `exp(lnS)`
    /// with upstream's two roundings, not `exp(lnS)*avo*kerg`.
    #[test]
    fn saved_entropy_is_report_entropy_times_avo_kerg_in_cgs() {
        let mut model = graded_zams_model();
        prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
            .expect("prepare");
        let kr = 299;
        let saved = saved_entropy_profile(&model, kr);
        assert_eq!(saved.len(), model.nz - kr);
        for (j, &s) in saved.iter().enumerate() {
            let ln_s = model.ln_s[kr + j];
            let report = spyres_math::exp(ln_s) / (AVO * KERG);
            assert_eq!(s.to_bits(), (report * AVO * KERG).to_bits(), "{j}");
            // `prepare_new_model_for_relax` ends in `do_report_entropy`, so
            // `model.entropy` holds `exp(lnS)/(AVO*KERG)` (`report.f90:278`).
            assert_eq!(
                report.to_bits(),
                model.entropy[kr + j].to_bits(),
                "{j}"
            );
            // Within rounding of the cgs `exp(lnS)` that `set_vars` stores.
            let cgs = spyres_math::exp(ln_s);
            assert!((s - cgs).abs() <= 4.0 * f64::EPSILON * cgs, "{j}");
        }
    }

    #[test]
    fn cut_without_entropy_relax_skips_the_entropy_hook() {
        let mut model = graded_zams_model();
        prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
            .expect("prepare");
        do_relax_to_star_cut(
            &mut model,
            300,
            false,
            false,
            false,
            None,
            &mut DefaultStarExtras,
        )
        .expect("composition-only cut");
        assert!(model.aux.relax_entropy.is_none());
        assert!(!model.controls.use_other_energy);
    }

    /// `load_zams_model` leaves `other_star_info` alone (it is nullified only
    /// when the star is created, `star/private/init.f90:265`) and allocates
    /// new, uninitialised arrays for the star (`alloc.f90:414-420`), so the
    /// recycled storage comes through the cut unchanged and the star's own
    /// storage is fresh (`DECISIONS #83`). Remeshing is off during the
    /// relaxes, so nothing swaps them.
    #[test]
    fn cut_keeps_the_recycled_storage_and_marks_the_star_storage_fresh() {
        let mut model = graded_zams_model();
        model.controls.okay_to_remesh = false;
        prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
            .expect("prepare");
        let held: Vec<f64> = (0..model.nz)
            .map(|k| 1.0e-6 * (1.0 + f64::from(u32::try_from(k).expect("k"))))
            .collect();
        let nz_before = model.nz;
        let spare = crate::rotation::recycled_omega::OmegaStorage::from_values(held);
        model
            .aux
            .remesh_omega_storage
            .set_spare(Some(spare.clone()));
        do_relax_to_star_cut(
            &mut model,
            300,
            false,
            false,
            false,
            None,
            &mut DefaultStarExtras,
        )
        .expect("composition-only cut");
        let st = &model.aux.remesh_omega_storage;
        assert_eq!(st.spare(), Some(&spare));
        let active = st.active().expect("fresh star storage");
        assert_eq!(active.written(), 0);
        // `s% prev_mesh_nz = 0` before the load (`remove_shells.f90:1301`).
        assert_eq!(
            active.capacity(),
            model.nz + crate::rotation::recycled_omega::NZ_ALLOC_EXTRA
        );
        // Here the ZAMS mesh is not smaller than the pre-cut one, so this
        // check does not tell `0` from the pre-cut `nz`; the unit test of
        // `mark_fresh_load` does (`recycled_omega::tests`).
        assert!(nz_before <= model.nz);
    }

    #[test]
    fn cut_rejects_bad_requests_and_leaves_the_model_unchanged() {
        let mut model = graded_zams_model();
        let nz = model.nz;
        let run = |model: &mut StarModel, k, jrot| {
            do_relax_to_star_cut(
                model,
                k,
                jrot,
                true,
                true,
                None,
                &mut DefaultStarExtras,
            )
        };
        assert!(run(&mut model, 0, false).is_err());
        assert!(run(&mut model, nz + 1, false).is_err());
        // The innermost cell holds a mass below the ZAMS catalog.
        assert!(run(&mut model, nz, false).is_err());
        assert_eq!(model.nz, nz);
    }

    /// With `do_jrot` on a rotating star, rotation comes back on and
    /// `do_relax_angular_momentum` relaxes `j_rot` toward the saved profile
    /// (`remove_shells.f90:1327-1342`); without `do_jrot` the model stays
    /// non-rotating (`:1277-1280`).
    #[test]
    fn cut_with_do_jrot_relaxes_angular_momentum_and_keeps_rotation() {
        let rotating = || {
            let mut model = graded_zams_model();
            prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
                .expect("prepare");
            crate::controls::job_rotation::set_flags_rotation_flag_on(&mut model);
            crate::init::relax::apply_uniform_rotation(&mut model, 1.0e-6);
            // Few steps of the angular-momentum relax keep the test short.
            model.job.max_steps_to_relax_angular_momentum = 3;
            model
        };
        let kr = 300;

        let mut model = rotating();
        let j_target = model.j_rot[kr - 1];
        // `set_rotation_flag(id, .false.)` turns `w_div_wc_flag` off for the
        // cut (`set_flags.f90:766-772`), and it stays off after it.
        model.controls.w_div_wc_flag = true;
        do_relax_to_star_cut(
            &mut model,
            kr,
            true,
            false,
            true,
            None,
            &mut DefaultStarExtras,
        )
        .expect("cut with do_jrot");
        assert!(model.controls.rotation_flag);
        assert!(!model.controls.w_div_wc_flag);
        assert_eq!(model.j_rot.len(), model.nz);
        assert!(model.j_rot.iter().all(|j| j.is_finite()));
        // The surface cell's `j_rot` has moved from the zero
        // `set_rotation_flag` leaves toward the saved value.
        assert!(model.j_rot[0] > 0.0 && model.j_rot[0] <= j_target);

        let mut model = rotating();
        do_relax_to_star_cut(
            &mut model,
            kr,
            false,
            false,
            true,
            None,
            &mut DefaultStarExtras,
        )
        .expect("cut without do_jrot");
        assert!(!model.controls.rotation_flag);
    }

    #[test]
    fn remove_surface_dispatch_follows_upstream_guards() {
        let mut model = graded_zams_model();
        let nz = model.nz;
        let mut ex = DefaultStarExtras;
        // `k <= 1` returns without a job control (`remove_shells.f90:738`).
        remove_surface_at_cell_k(&mut model, 1, None, &mut ex).unwrap();
        remove_surface_at_cell_k(&mut model, 0, None, &mut ex).unwrap();
        // The mesh-pruning removal is not ported.
        assert!(remove_surface_at_cell_k(&mut model, 5, None, &mut ex).is_err());
        model.job.remove_surface_by_relax_to_star_cut = true;
        model.r_center = 1.0e8;
        let e = remove_surface_at_cell_k(&mut model, 5, None, &mut ex)
            .unwrap_err()
            .to_string();
        assert!(e.contains("true center"), "{e}");
        assert_eq!(model.nz, nz);
    }
}
