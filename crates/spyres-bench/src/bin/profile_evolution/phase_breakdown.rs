// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-step subsystem timing records, JSON serialization, and `StarExtras`
//! phase probe collector (`#168`).

use spyres_math::exp10;
use spyres_star::controls::controls::StarError;
use spyres_star::inlist::runner::{ExtrasDirective, StarExtras};
use spyres_star::io::history_cols_legacy::HistoryRow;
use spyres_star::state::model::StarModel;

use crate::json_fmt::JsonObjectBuilder;
use crate::step_profiler::{measure_step_kernels_on_probe, StepKernelSample};

/// Accumulated phase timings and call counts across a full evolution.
#[derive(Debug, Clone, Default)]
pub struct PhaseBreakdown {
    pub eos_sec: f64,
    pub kap_sec: f64,
    pub neu_sec: f64,
    pub net_sec: f64,
    pub net_and_jacobian_sec: f64,
    pub turbulence_sec: f64,
    pub equation_assembly_sec: f64,
    pub block_solve_sec: f64,
    pub remesh_sec: f64,
    pub direct_bookkeeping_measured_sec: f64,
    pub bookkeeping_and_copies_sec: f64,
    pub bottom_up_total_sec: f64,
    pub reference_evolve_wall_sec: f64,
    pub eos_eval_calls: usize,
    pub kap_eval_calls: usize,
    pub neu_eval_calls: usize,
    pub net_jac_eval_calls: usize,
    pub mlt_eval_calls: usize,
    pub assembly_calls: usize,
    pub linear_solve_calls: usize,
    pub remesh_plan_calls: usize,
    pub remesh_applied_calls: usize,
    pub saved_micro_eval_sec: f64,
    pub pre150_full_clone_every_step_sec: f64,
    pub post150_lazy_primary_buf_sec: f64,
}

impl PhaseBreakdown {
    /// Serializes this phase breakdown as a JSON object string.
    #[must_use]
    pub fn to_json(&self, steps: usize, indent: usize) -> String {
        let denom = self.reference_evolve_wall_sec.max(1.0e-12);
        let steps_f = (steps.max(1)) as f64;
        let mut obj = JsonObjectBuilder::new(indent);
        obj.field_f64(
            "reference_evolve_wall_sec",
            self.reference_evolve_wall_sec,
        );
        obj.field_f64("bottom_up_total_sec", self.bottom_up_total_sec);
        obj.field_f64("eos_sec", self.eos_sec);
        obj.field_f64("eos_share_pct", 100.0 * self.eos_sec / denom);
        obj.field_f64("kap_sec", self.kap_sec);
        obj.field_f64("kap_share_pct", 100.0 * self.kap_sec / denom);
        obj.field_f64("neu_sec", self.neu_sec);
        obj.field_f64("net_sec", self.net_sec);
        obj.field_f64("net_and_jacobian_sec", self.net_and_jacobian_sec);
        obj.field_f64(
            "net_and_jacobian_share_pct",
            100.0 * self.net_and_jacobian_sec / denom,
        );
        obj.field_f64("turbulence_sec", self.turbulence_sec);
        obj.field_f64(
            "turbulence_share_pct",
            100.0 * self.turbulence_sec / denom,
        );
        obj.field_f64("equation_assembly_sec", self.equation_assembly_sec);
        obj.field_f64(
            "equation_assembly_share_pct",
            100.0 * self.equation_assembly_sec / denom,
        );
        obj.field_f64("block_solve_sec", self.block_solve_sec);
        obj.field_f64(
            "block_solve_share_pct",
            100.0 * self.block_solve_sec / denom,
        );
        obj.field_f64("remesh_sec", self.remesh_sec);
        obj.field_f64("remesh_share_pct", 100.0 * self.remesh_sec / denom);
        obj.field_f64(
            "direct_bookkeeping_measured_sec",
            self.direct_bookkeeping_measured_sec,
        );
        obj.field_f64(
            "bookkeeping_and_copies_sec",
            self.bookkeeping_and_copies_sec,
        );
        obj.field_f64(
            "bookkeeping_and_copies_share_pct",
            100.0 * self.bookkeeping_and_copies_sec / denom,
        );
        obj.field_usize("eos_eval_calls", self.eos_eval_calls);
        obj.field_usize("kap_eval_calls", self.kap_eval_calls);
        obj.field_usize("neu_eval_calls", self.neu_eval_calls);
        obj.field_usize("net_jac_eval_calls", self.net_jac_eval_calls);
        obj.field_usize("mlt_eval_calls", self.mlt_eval_calls);
        obj.field_usize("assembly_calls", self.assembly_calls);
        obj.field_usize("linear_solve_calls", self.linear_solve_calls);
        obj.field_usize("remesh_plan_calls", self.remesh_plan_calls);
        obj.field_usize("remesh_applied_calls", self.remesh_applied_calls);
        obj.field_f64(
            "eos_evals_per_accepted_step",
            (self.eos_eval_calls as f64) / steps_f,
        );
        obj.field_f64(
            "kap_evals_per_accepted_step",
            (self.kap_eval_calls as f64) / steps_f,
        );
        obj.field_f64(
            "neu_evals_per_accepted_step",
            (self.neu_eval_calls as f64) / steps_f,
        );
        obj.field_f64(
            "net_jac_evals_per_accepted_step",
            (self.net_jac_eval_calls as f64) / steps_f,
        );
        obj.field_f64(
            "mlt_evals_per_accepted_step",
            (self.mlt_eval_calls as f64) / steps_f,
        );
        obj.field_f64(
            "assembly_calls_per_accepted_step",
            (self.assembly_calls as f64) / steps_f,
        );
        obj.field_f64(
            "linear_solves_per_accepted_step",
            (self.linear_solve_calls as f64) / steps_f,
        );
        obj.field_f64("saved_micro_eval_sec", self.saved_micro_eval_sec);
        obj.field_f64(
            "pre150_full_clone_every_step_sec",
            self.pre150_full_clone_every_step_sec,
        );
        obj.field_f64(
            "post150_lazy_primary_buf_sec",
            self.post150_lazy_primary_buf_sec,
        );
        obj.finish()
    }
}

/// Complete telemetry record for a single `star/test_suite/<case>` run.
#[derive(Debug, Clone)]
pub struct CaseProfileRecord {
    pub case_name: String,
    pub numerics_mode: String,
    pub rayon_threads: usize,
    pub allow_unsupported_controls: bool,
    pub n_controls_ignored: usize,
    pub ignored_controls: Vec<String>,
    pub run_mode: String,
    pub net_name: String,
    pub termination_code: String,
    pub warmup_wall_sec: f64,
    pub init_wall_sec: f64,
    pub evolve_wall_sec: f64,
    pub total_wall_sec: f64,
    pub steps_taken: usize,
    pub total_zone_steps: usize,
    pub total_zone_newton_iters: usize,
    pub initial_zones: usize,
    pub final_zones: usize,
    pub species: usize,
    pub nvar_coupled: usize,
    pub total_newton_iterations: usize,
    pub accepted_step_newton_iterations: usize,
    pub total_solver_calls: usize,
    pub total_retries: usize,
    pub total_redos: usize,
    pub remesh_applied_steps: usize,
    pub micro_cache_hits: usize,
    pub micro_cache_misses: usize,
    pub photo_checksum: u64,
    pub star_model_heap_bytes: usize,
    pub primary_state_buffer_heap_bytes: usize,
    pub current_rss_kib: usize,
    pub peak_rss_kib: usize,
    pub final_history: HistoryRow,
    pub phases: Option<PhaseBreakdown>,
}

impl CaseProfileRecord {
    /// Serializes this record as a formatted JSON object.
    #[must_use]
    pub fn to_json(&self) -> String {
        let steps_f = (self.steps_taken.max(1)) as f64;
        let zs_f = (self.total_zone_steps.max(1)) as f64;
        let nit_f = (self.total_newton_iterations.max(1)) as f64;
        let znit_f = (self.total_zone_newton_iters.max(1)) as f64;
        let mut obj = JsonObjectBuilder::new(0);
        obj.field_str("case", &self.case_name);
        obj.field_str("numerics_mode", &self.numerics_mode);
        obj.field_usize("rayon_threads", self.rayon_threads);
        obj.field_bool(
            "allow_unsupported_controls",
            self.allow_unsupported_controls,
        );
        obj.field_usize("n_controls_ignored", self.n_controls_ignored);
        obj.field_str_array("ignored_controls", &self.ignored_controls);
        obj.field_str("run_mode", &self.run_mode);
        obj.field_str("net_name", &self.net_name);
        obj.field_str("termination_code", &self.termination_code);
        obj.field_f64("warmup_wall_sec", self.warmup_wall_sec);
        obj.field_f64("init_wall_sec", self.init_wall_sec);
        obj.field_f64("evolve_wall_sec", self.evolve_wall_sec);
        obj.field_f64("total_wall_sec", self.total_wall_sec);
        obj.field_f64(
            "wall_ms_per_step",
            1000.0 * self.evolve_wall_sec / steps_f,
        );
        obj.field_f64(
            "wall_us_per_zone_step",
            1.0e6 * self.evolve_wall_sec / zs_f,
        );
        obj.field_f64(
            "wall_ms_per_newton_iter",
            1000.0 * self.evolve_wall_sec / nit_f,
        );
        obj.field_f64(
            "wall_us_per_zone_newton_iter",
            1.0e6 * self.evolve_wall_sec / znit_f,
        );
        obj.field_usize("steps_taken", self.steps_taken);
        obj.field_usize("total_zone_steps", self.total_zone_steps);
        obj.field_usize(
            "total_zone_newton_iters",
            self.total_zone_newton_iters,
        );
        obj.field_usize("initial_zones", self.initial_zones);
        obj.field_usize("final_zones", self.final_zones);
        obj.field_f64("mean_zones", (self.total_zone_steps as f64) / steps_f);
        obj.field_usize("species", self.species);
        obj.field_usize("nvar_coupled", self.nvar_coupled);
        obj.field_usize(
            "total_newton_iterations",
            self.total_newton_iterations,
        );
        obj.field_usize(
            "accepted_step_newton_iterations",
            self.accepted_step_newton_iterations,
        );
        obj.field_f64(
            "newton_iters_per_step",
            (self.total_newton_iterations as f64) / steps_f,
        );
        obj.field_usize("total_solver_calls", self.total_solver_calls);
        obj.field_usize("total_retries", self.total_retries);
        obj.field_usize("total_redos", self.total_redos);
        obj.field_usize("remesh_applied_steps", self.remesh_applied_steps);
        obj.field_usize("micro_cache_hits", self.micro_cache_hits);
        obj.field_usize("micro_cache_misses", self.micro_cache_misses);
        obj.field_f64(
            "micro_cache_hits_per_step",
            (self.micro_cache_hits as f64) / steps_f,
        );
        obj.field_f64(
            "micro_cache_misses_per_step",
            (self.micro_cache_misses as f64) / steps_f,
        );
        obj.field_hex_u64("photo_checksum", self.photo_checksum);
        obj.field_usize("star_model_heap_bytes", self.star_model_heap_bytes);
        obj.field_usize(
            "primary_state_buffer_heap_bytes",
            self.primary_state_buffer_heap_bytes,
        );
        obj.field_usize("current_rss_kib", self.current_rss_kib);
        obj.field_usize("peak_rss_kib", self.peak_rss_kib);
        obj.field_f64("final_star_age_yr", self.final_history.star_age);
        obj.field_f64("final_log_l", self.final_history.log_l);
        obj.field_f64("final_log_teff", self.final_history.log_teff);
        obj.field_f64("final_teff_k", exp10(self.final_history.log_teff));
        obj.field_f64("final_log_r", self.final_history.log_r);
        obj.field_f64("final_log_center_t", self.final_history.log_center_t);
        obj.field_f64(
            "final_log_center_rho",
            self.final_history.log_center_rho,
        );
        obj.field_f64("final_center_h1", self.final_history.center_h1);
        obj.field_f64("final_center_he4", self.final_history.center_he4);
        if let Some(ref ph) = self.phases {
            obj.field_raw("phases", &ph.to_json(self.steps_taken, 2));
        }
        obj.finish()
    }
}
#[derive(Default)]
pub(super) struct ProfileExtras {
    with_phase_profile: bool,
    do_remesh: bool,
    pub(super) total_zone_steps: usize,
    pub(super) total_zone_newton_iters: usize,
    pub(super) remesh_applied_steps: usize,
    prev_hits: usize,
    prev_misses: usize,
    prev_solver_iters: usize,
    prev_retries: usize,
    prev_nz: usize,
    pre_state_for_probe: Option<StarModel>,
    last_probe_sample: Option<StepKernelSample>,
    pub(super) phases: PhaseBreakdown,
    pub(super) probe_error: Option<String>,
}

impl ProfileExtras {
    pub(super) fn new(with_phase_profile: bool) -> Self {
        Self {
            with_phase_profile,
            ..Self::default()
        }
    }

    pub(super) fn reset_stage(&mut self, model: &StarModel) {
        self.do_remesh = model.controls.okay_to_remesh
            && model.controls.mesh_delta_coeff > 0.0;
        self.prev_hits = model.micro_cache_hits;
        self.prev_misses = model.micro_cache_misses;
        self.prev_solver_iters = model.total_num_solver_iterations;
        self.prev_retries = model.num_retries;
        self.prev_nz = model.nz;
        self.pre_state_for_probe = None;
        self.last_probe_sample = None;
    }

    fn record_post_step_hydro(
        &mut self,
        d_hits: usize,
        d_misses: usize,
        sample: &StepKernelSample,
    ) {
        let miss_f = d_misses as f64;
        let hit_f = d_hits as f64;
        let hydro_calls = d_misses + d_hits;
        self.phases.eos_sec += miss_f * sample.eos_sec;
        self.phases.kap_sec += miss_f * sample.kap_sec;
        self.phases.neu_sec += miss_f * sample.neu_sec;
        self.phases.net_sec += miss_f * sample.net_jac_sec;
        self.phases.turbulence_sec += (hydro_calls as f64) * sample.turb_sec;
        let raw_micro = sample.eos_sec
            + sample.kap_sec
            + sample.neu_sec
            + sample.net_jac_sec;
        self.phases.saved_micro_eval_sec +=
            hit_f * (raw_micro - sample.cache_hit_copy_sec).max(0.0);
        self.phases.direct_bookkeeping_measured_sec +=
            hit_f * sample.cache_hit_copy_sec;
        self.phases.eos_eval_calls += d_misses;
        self.phases.kap_eval_calls += d_misses;
        self.phases.neu_eval_calls += d_misses;
        self.phases.net_jac_eval_calls += d_misses;
        self.phases.mlt_eval_calls += hydro_calls;
    }
}

impl StarExtras for ProfileExtras {
    fn extras_start_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if self.with_phase_profile {
            self.pre_state_for_probe = Some(model.clone());
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let d_solver_iters = model
            .total_num_solver_iterations
            .saturating_sub(self.prev_solver_iters);
        let d_retries = model.num_retries.saturating_sub(self.prev_retries);
        self.prev_solver_iters = model.total_num_solver_iterations;
        self.prev_retries = model.num_retries;
        self.total_zone_steps += model.nz;
        self.total_zone_newton_iters += model.nz * d_solver_iters;

        if self.with_phase_profile {
            let d_hits = model.micro_cache_hits.saturating_sub(self.prev_hits);
            let d_misses =
                model.micro_cache_misses.saturating_sub(self.prev_misses);
            self.prev_hits = model.micro_cache_hits;
            self.prev_misses = model.micro_cache_misses;
            if let Some(pre_m) = self.pre_state_for_probe.take() {
                let did_remap = pre_m.nz != model.nz || pre_m.dq != model.dq;
                if did_remap {
                    self.remesh_applied_steps += 1;
                }
                match measure_step_kernels_on_probe(
                    &pre_m,
                    self.do_remesh,
                    did_remap,
                ) {
                    Ok(sample) => {
                        let n_asm = 1 + d_solver_iters + d_retries;
                        let n_lin = d_solver_iters;
                        self.record_post_step_hydro(d_hits, d_misses, &sample);
                        self.phases.equation_assembly_sec +=
                            (n_asm as f64) * sample.assembly_sec;
                        self.phases.block_solve_sec +=
                            (n_lin as f64) * sample.block_solve_sec;
                        if self.do_remesh {
                            self.phases.remesh_plan_calls += 1;
                            self.phases.remesh_sec += sample.remesh_plan_sec
                                + sample.remesh_remap_sec;
                            self.phases.pre150_full_clone_every_step_sec +=
                                sample.star_clone_sec;
                        }
                        if did_remap {
                            self.phases.remesh_applied_calls += 1;
                            self.phases.post150_lazy_primary_buf_sec +=
                                sample.primary_buf_sec;
                        }
                        self.phases.direct_bookkeeping_measured_sec += sample
                            .step_bookkeeping_sec
                            + if did_remap {
                                sample.primary_buf_sec
                            } else {
                                0.0
                            };
                        self.phases.assembly_calls += n_asm;
                        self.phases.linear_solve_calls += n_lin;
                        self.last_probe_sample = Some(sample);
                    }
                    Err(err) => {
                        self.probe_error = Some(format!("phase probe: {err}"));
                        return ExtrasDirective::Error(format!(
                            "phase probe failed: {err}"
                        ));
                    }
                }
            }
        } else if model.nz != self.prev_nz {
            self.remesh_applied_steps += 1;
        }
        self.prev_nz = model.nz;
        ExtrasDirective::KeepGoing
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        if let Some(ref err) = self.probe_error {
            return Err(StarError::ConvergenceFailure(err.clone()));
        }
        if self.with_phase_profile {
            let d_hits = model.micro_cache_hits.saturating_sub(self.prev_hits);
            let d_misses =
                model.micro_cache_misses.saturating_sub(self.prev_misses);
            self.prev_hits = model.micro_cache_hits;
            self.prev_misses = model.micro_cache_misses;
            if d_hits > 0 || d_misses > 0 {
                if let Some(sample) = self.last_probe_sample.take() {
                    self.record_post_step_hydro(d_hits, d_misses, &sample);
                    self.last_probe_sample = Some(sample);
                }
            }
        }
        Ok(())
    }
}
