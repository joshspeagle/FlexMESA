// SPDX-License-Identifier: GPL-3.0-or-later
//! Buffered line writer and phase-event state machine for `SPYRES_PHASE_TAP`.

use std::env;
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufWriter, Write as IoWrite};
use std::sync::{Mutex, OnceLock};

use super::filter::TapFilter;
use super::{
    hash_f64_slice, hash_i64_iter, hash_optional_f64, push_hex, push_u64_hex,
    zone_xa1,
};
use crate::io::stepdump::current_star_id;
use crate::mesh::remap::{CellType, StandardMeshPlan};
use crate::state::model::StarModel;

pub(super) struct TapCore {
    filter: TapFilter,
    out: Box<dyn IoWrite + Send>,
    stage: usize,
    seq: u64,
    pub(super) relax_stack: Vec<String>,
    buf: String,
}

impl TapCore {
    pub(super) fn new(filter: TapFilter, out: Box<dyn IoWrite + Send>) -> Self {
        Self {
            filter,
            out,
            stage: 0,
            seq: 0,
            relax_stack: Vec::new(),
            buf: String::with_capacity(512),
        }
    }

    pub(super) fn write_header(&mut self) {
        let _ = writeln!(self.out, "# phase_tap_format: 1");
        let _ = self.out.flush();
    }

    pub(super) fn begin_stage(&mut self) {
        self.stage += 1;
        let _ = writeln!(self.out, "RUN");
        let _ = self.out.flush();
    }

    fn current_stage(&self) -> usize {
        if self.stage == 0 {
            1
        } else {
            self.stage
        }
    }

    fn should_emit(&self, phase: &str, model_number: usize) -> bool {
        let phase_ok = match phase {
            "relax" => self.filter.emit_relax,
            "remesh" => self.filter.emit_remesh,
            "amr" => self.filter.emit_amr,
            _ => false,
        };
        phase_ok
            && self.filter.stage_matches(self.current_stage())
            && self.filter.model_matches(model_number)
    }

    fn next_seq(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }

    fn write_buf_line(&mut self) {
        self.buf.push('\n');
        let _ = self.out.write_all(self.buf.as_bytes());
        let _ = self.out.flush();
    }

    fn push_zone_lines(
        &mut self,
        tag: &str,
        stage_tag: &str,
        model: &StarModel,
    ) {
        let nz = model.nz;
        let zones = self.filter.selected_zones(nz);
        if zones.is_empty() {
            return;
        }
        let star_id = current_star_id();
        let has_v = model.controls.v_flag && model.v.len() >= nz;
        let has_u = model.controls.u_flag && model.u.len() >= nz;
        let has_rot = model.controls.rotation_flag
            && model.omega.len() >= nz
            && model.j_rot.len() >= nz;
        for k in zones {
            let k0 = k - 1;
            let seq = self.next_seq();
            self.buf.clear();
            let _ = write!(
                self.buf,
                "{tag} {star_id} {seq} {stage_tag} {} {nz} {k}",
                model.model_number
            );
            push_hex(&mut self.buf, model.dq[k0]);
            push_hex(&mut self.buf, model.lnd[k0]);
            push_hex(&mut self.buf, model.ln_t[k0]);
            push_hex(&mut self.buf, model.ln_r[k0]);
            push_hex(&mut self.buf, model.lum[k0]);
            push_hex(&mut self.buf, if has_v { model.v[k0] } else { 0.0 });
            push_hex(&mut self.buf, if has_u { model.u[k0] } else { 0.0 });
            push_hex(
                &mut self.buf,
                if has_rot { model.omega[k0] } else { 0.0 },
            );
            push_hex(
                &mut self.buf,
                if has_rot { model.j_rot[k0] } else { 0.0 },
            );
            push_hex(&mut self.buf, zone_xa1(model, k0));
            self.write_buf_line();
        }
    }

    pub(super) fn emit_relax_boundary(
        &mut self,
        tag: &str,
        kind: &str,
        depth: usize,
        model: &StarModel,
    ) {
        if !self.should_emit("relax", model.model_number) {
            return;
        }
        let nz = model.nz;
        let species = model.species;
        let seq = self.next_seq();
        let star_id = current_star_id();
        self.buf.clear();
        let _ = write!(
            self.buf,
            "{tag} {star_id} {seq} {kind} {depth} {} {nz} {species}",
            model.model_number
        );
        push_hex(&mut self.buf, model.mstar);
        push_hex(&mut self.buf, model.xmstar);
        push_hex(&mut self.buf, model.m_center);
        push_hex(&mut self.buf, model.r_center);
        push_hex(&mut self.buf, model.l_center);
        push_hex(&mut self.buf, model.v_center);
        push_hex(&mut self.buf, model.dt_next);
        push_hex(&mut self.buf, model.time_sec);
        push_hex(&mut self.buf, model.controls.tau_factor);
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.dq, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lnd, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_t, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lum, nz));
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(true, &model.xa, nz * species),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.omega, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.j_rot, nz),
        );
        self.write_buf_line();
        self.push_zone_lines("RELAX_ZONE", tag, model);
    }

    pub(super) fn emit_relax_sub(
        &mut self,
        kind: &str,
        substage: &str,
        depth: usize,
        model: &StarModel,
    ) {
        if !self.should_emit("relax", model.model_number) {
            return;
        }
        let nz = model.nz;
        let species = model.species;
        let seq = self.next_seq();
        let star_id = current_star_id();
        self.buf.clear();
        let _ = write!(
            self.buf,
            "RELAX_SUB {star_id} {seq} {kind} {substage} {depth} {} {nz}",
            model.model_number
        );
        push_hex(&mut self.buf, model.mstar);
        push_hex(&mut self.buf, model.xmstar);
        push_hex(&mut self.buf, model.m_center);
        push_hex(&mut self.buf, model.r_center);
        push_hex(&mut self.buf, model.l_center);
        push_hex(&mut self.buf, model.dt_next);
        push_hex(&mut self.buf, model.time_sec);
        push_hex(&mut self.buf, model.controls.tau_factor);
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.dq, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lnd, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_t, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lum, nz));
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(true, &model.xa, nz * species),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.omega, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.j_rot, nz),
        );
        self.write_buf_line();
    }

    pub(super) fn emit_remesh_enter(&mut self, model: &StarModel) {
        if !self.should_emit("remesh", model.model_number) {
            return;
        }
        let nz = model.nz;
        let species = model.species;
        let seq = self.next_seq();
        let star_id = current_star_id();
        self.buf.clear();
        let _ = write!(
            self.buf,
            "REMESH_ENTER {star_id} {seq} {} {nz} {}",
            model.model_number, model.aux.mesh_call_number
        );
        push_hex(&mut self.buf, model.dt);
        push_hex(&mut self.buf, model.mstar);
        push_hex(&mut self.buf, model.xmstar);
        push_hex(&mut self.buf, model.m_center);
        push_hex(&mut self.buf, model.r_center);
        push_hex(&mut self.buf, model.l_center);
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.dq, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lnd, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_t, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lum, nz));
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.v_flag, &model.v, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.u_flag, &model.u, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(true, &model.xa, nz * species),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.omega, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.j_rot, nz),
        );
        self.write_buf_line();
        self.push_zone_lines("REMESH_ZONE", "REMESH_ENTER", model);
    }

    pub(super) fn emit_remesh_plan(
        &mut self,
        model: &StarModel,
        plan: &StandardMeshPlan,
    ) {
        if !self.should_emit("remesh", model.model_number) {
            return;
        }
        let nz_new = plan.dq_new.len();
        let mut n_unchanged = 0_usize;
        let mut n_split = 0_usize;
        let mut n_merged = 0_usize;
        let mut n_revised = 0_usize;
        for &ct in &plan.cell_type {
            match ct {
                CellType::Unchanged => n_unchanged += 1,
                CellType::Split => n_split += 1,
                CellType::Merged => n_merged += 1,
                CellType::Revised => n_revised += 1,
            }
        }
        let seq = self.next_seq();
        let star_id = current_star_id();
        self.buf.clear();
        let _ = write!(
            self.buf,
            "REMESH_PLAN {star_id} {seq} {} {} {nz_new} {} \
             {n_unchanged} {n_split} {n_merged} {n_revised}",
            model.model_number, plan.nz_old, model.aux.mesh_call_number
        );
        push_u64_hex(&mut self.buf, hash_f64_slice(&plan.xq_old));
        push_u64_hex(&mut self.buf, hash_f64_slice(&plan.dq_new));
        push_u64_hex(&mut self.buf, hash_f64_slice(&plan.xq_new));
        push_u64_hex(
            &mut self.buf,
            hash_i64_iter(
                plan.comes_from
                    .iter()
                    .map(|&k0| i64::try_from(k0 + 1).unwrap_or(i64::MAX)),
            ),
        );
        push_u64_hex(
            &mut self.buf,
            hash_i64_iter(plan.cell_type.iter().map(|ct| match ct {
                CellType::Split => -1_i64,
                CellType::Unchanged => 0_i64,
                CellType::Merged => 1_i64,
                CellType::Revised => 2_i64,
            })),
        );
        push_u64_hex(
            &mut self.buf,
            hash_i64_iter(
                plan.which_gval
                    .iter()
                    .map(|&g| i64::try_from(g).unwrap_or(i64::MAX)),
            ),
        );
        self.write_buf_line();
    }

    pub(super) fn emit_remesh_sub(
        &mut self,
        substage: &str,
        model: &StarModel,
        energy_new: Option<&[f64]>,
        include_comp_arrays: bool,
    ) {
        if !self.should_emit("remesh", model.model_number) {
            return;
        }
        let nz = model.nz;
        let species = model.species;
        let has_lnt = substage == "post_lnt";
        let has_vel = substage != "post_lnr_lnd";
        let seq = self.next_seq();
        let star_id = current_star_id();
        self.buf.clear();
        let _ = write!(
            self.buf,
            "REMESH_SUB {star_id} {seq} {} {substage} {nz} {}",
            model.model_number, model.aux.mesh_call_number
        );
        push_hex(&mut self.buf, model.aux.mesh_adjust_ie_conservation);
        push_hex(&mut self.buf, model.aux.mesh_adjust_ke_conservation);
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.dq, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lnd, nz));
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(has_lnt, &model.ln_t, nz),
        );
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lum, nz));
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(has_vel && model.controls.v_flag, &model.v, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(has_vel && model.controls.u_flag, &model.u, nz),
        );
        push_u64_hex(
            &mut self.buf,
            energy_new.map_or(0, |e| hash_optional_f64(true, e, nz)),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(include_comp_arrays, &model.xa, nz * species),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(
                include_comp_arrays && model.controls.rotation_flag,
                &model.omega,
                nz,
            ),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(
                include_comp_arrays && model.controls.rotation_flag,
                &model.j_rot,
                nz,
            ),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(include_comp_arrays, &model.mlt_vc, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(include_comp_arrays, &model.d_mix, nz),
        );
        self.write_buf_line();
    }

    pub(super) fn emit_remesh_exit(&mut self, model: &StarModel) {
        if !self.should_emit("remesh", model.model_number) {
            return;
        }
        let nz = model.nz;
        let species = model.species;
        let seq = self.next_seq();
        let star_id = current_star_id();
        self.buf.clear();
        let _ = write!(
            self.buf,
            "REMESH_EXIT {star_id} {seq} {} {nz} {}",
            model.model_number, model.aux.mesh_call_number
        );
        push_hex(&mut self.buf, model.aux.mesh_adjust_ie_conservation);
        push_hex(&mut self.buf, model.aux.mesh_adjust_ke_conservation);
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.dq, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lnd, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_t, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lum, nz));
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.v_flag, &model.v, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.u_flag, &model.u, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(true, &model.xa, nz * species),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.omega, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.j_rot, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(
                model.controls.rotation_flag && model.controls.d_omega_flag,
                &model.aux.rotmix.d_omega,
                nz,
            ),
        );
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.mlt_vc, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.d_mix, nz));
        self.write_buf_line();
        self.push_zone_lines("REMESH_ZONE", "REMESH_EXIT", model);
    }

    pub(super) fn emit_amr_enter(
        &mut self,
        model: &StarModel,
        tau_center: f64,
        old_j: f64,
    ) {
        if !self.should_emit("amr", model.model_number) {
            return;
        }
        let nz = model.nz;
        let species = model.species;
        let seq = self.next_seq();
        let star_id = current_star_id();
        self.buf.clear();
        let _ = write!(
            self.buf,
            "AMR_ENTER {star_id} {seq} {} {nz} {}",
            model.model_number, model.aux.mesh_call_number
        );
        push_hex(&mut self.buf, tau_center);
        push_hex(&mut self.buf, old_j);
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.dq, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.dm, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lnd, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_t, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lum, nz));
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.v_flag, &model.v, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.u_flag, &model.u, nz),
        );
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.energy, nz));
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(true, &model.xa, nz * species),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.omega, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.j_rot, nz),
        );
        self.write_buf_line();
        self.push_zone_lines("AMR_ZONE", "AMR_ENTER", model);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_amr_split(
        &mut self,
        model: &StarModel,
        mode: &str,
        iter: usize,
        i_split_1based: usize,
        nz_before: usize,
    ) {
        if !self.should_emit("amr", model.model_number) {
            return;
        }
        let nz = model.nz;
        let species = model.species;
        let i0 = i_split_1based.saturating_sub(1);
        let ip0 = (i0 + 1).min(nz.saturating_sub(1));
        let seq = self.next_seq();
        let star_id = current_star_id();
        self.buf.clear();
        let _ = write!(
            self.buf,
            "AMR_SPLIT {star_id} {seq} {} {mode} {iter} {i_split_1based} \
             {nz_before} {nz}",
            model.model_number
        );
        push_hex(&mut self.buf, model.dm[i0]);
        push_hex(&mut self.buf, model.dm[ip0]);
        push_hex(&mut self.buf, model.r[i0]);
        push_hex(&mut self.buf, model.r[ip0]);
        push_hex(&mut self.buf, model.lnd[i0]);
        push_hex(&mut self.buf, model.lnd[ip0]);
        push_hex(&mut self.buf, model.ln_t[i0]);
        push_hex(&mut self.buf, model.ln_t[ip0]);
        push_hex(&mut self.buf, model.ln_r[i0]);
        push_hex(&mut self.buf, model.ln_r[ip0]);
        push_hex(&mut self.buf, model.lum[i0]);
        push_hex(&mut self.buf, model.lum[ip0]);
        push_hex(&mut self.buf, model.energy[i0]);
        push_hex(&mut self.buf, model.energy[ip0]);
        push_hex(&mut self.buf, zone_xa1(model, i0));
        push_hex(&mut self.buf, zone_xa1(model, ip0));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.dm, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lnd, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_t, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lum, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.energy, nz));
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(true, &model.xa, nz * species),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.j_rot, nz),
        );
        self.write_buf_line();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_amr_merge(
        &mut self,
        model: &StarModel,
        mode: &str,
        iter: usize,
        i_merge_1based: usize,
        nz_before: usize,
    ) {
        if !self.should_emit("amr", model.model_number) {
            return;
        }
        let nz = model.nz;
        let species = model.species;
        let i0 = i_merge_1based.saturating_sub(1);
        let seq = self.next_seq();
        let star_id = current_star_id();
        self.buf.clear();
        let _ = write!(
            self.buf,
            "AMR_MERGE {star_id} {seq} {} {mode} {iter} {i_merge_1based} \
             {nz_before} {nz}",
            model.model_number
        );
        push_hex(&mut self.buf, model.dm[i0]);
        push_hex(&mut self.buf, model.r[i0]);
        push_hex(&mut self.buf, model.lnd[i0]);
        push_hex(&mut self.buf, model.ln_t[i0]);
        push_hex(&mut self.buf, model.ln_r[i0]);
        push_hex(&mut self.buf, model.lum[i0]);
        push_hex(&mut self.buf, model.energy[i0]);
        push_hex(&mut self.buf, zone_xa1(model, i0));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.dm, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lnd, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_t, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lum, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.energy, nz));
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(true, &model.xa, nz * species),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.j_rot, nz),
        );
        self.write_buf_line();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_amr_exit(
        &mut self,
        model: &StarModel,
        nz_old: usize,
        num_split: usize,
        num_merge: usize,
        old_j: f64,
        new_j: f64,
    ) {
        if !self.should_emit("amr", model.model_number) {
            return;
        }
        let nz = model.nz;
        let species = model.species;
        let seq = self.next_seq();
        let star_id = current_star_id();
        self.buf.clear();
        let _ = write!(
            self.buf,
            "AMR_EXIT {star_id} {seq} {} {nz_old} {nz} {num_split} {num_merge} {}",
            model.model_number, model.aux.mesh_call_number
        );
        push_hex(&mut self.buf, old_j);
        push_hex(&mut self.buf, new_j);
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.dq, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.dm, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lnd, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_t, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.ln_r, nz));
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.lum, nz));
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.v_flag, &model.v, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.u_flag, &model.u, nz),
        );
        push_u64_hex(&mut self.buf, hash_optional_f64(true, &model.energy, nz));
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(true, &model.xa, nz * species),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.omega, nz),
        );
        push_u64_hex(
            &mut self.buf,
            hash_optional_f64(model.controls.rotation_flag, &model.j_rot, nz),
        );
        self.write_buf_line();
        self.push_zone_lines("AMR_ZONE", "AMR_EXIT", model);
    }
}

static STATE: OnceLock<Option<Mutex<TapCore>>> = OnceLock::new();

pub(super) fn state() -> Option<&'static Mutex<TapCore>> {
    STATE
        .get_or_init(|| {
            let path = env::var("SPYRES_PHASE_TAP").ok()?;
            let trimmed = path.trim();
            if trimmed.is_empty() {
                return None;
            }
            let file = File::create(trimmed)
                .unwrap_or_else(|e| panic!("SPYRES_PHASE_TAP={trimmed}: {e}"));
            let mut core = TapCore::new(
                TapFilter::from_env(),
                Box::new(BufWriter::new(file)),
            );
            core.write_header();
            Some(Mutex::new(core))
        })
        .as_ref()
}
