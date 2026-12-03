// SPDX-License-Identifier: GPL-3.0-or-later
//! Optional structured phase taps inside multi-stage operations:
//! stellar relaxations (`do_internal_evolve`, individual `do_relax_*`,
//! `do_relax_to_star_cut`), standard remeshing (`do_adjust_mesh` /
//! `do_mesh_adjust`), and split/merge AMR (`remesh_split_merge`).
//!
//! Disabled by default. Set `FLEXMESA_PHASE_TAP=/path/to/file.phasetap`
//! before running to write one-line IEEE-754 hexadecimal records matching the
//! MESA 26.4.1 overlay (`benchmarks/fortran_mesa/stepdumps/phase_tap_patch.py`).
//! When unset or empty, [`active`] returns `false` from an initialized
//! `OnceLock` with no allocations, formatting, or numerical changes.
//!
//! Optional filters (ignored when `FLEXMESA_PHASE_TAP` is unset):
//! - `FLEXMESA_PHASE_TAP_PHASES`: comma-separated subset of `relax`,
//!   `remesh`, `amr` (default: all active).
//! - `FLEXMESA_PHASE_TAP_STAGE`: 1-based stage/`RUN` index filter.
//! - `FLEXMESA_PHASE_TAP_FIRST` / `FLEXMESA_PHASE_TAP_LAST`: inclusive
//!   `model_number` bounds.
//! - `FLEXMESA_PHASE_TAP_ZONES`: `none`, `default` (`1,nz`), `all`, or
//!   comma-separated 1-based zone indices (with `mid` allowed).
//!
//! Timing and blind spots: Fortran emits `REMESH_ENTER` before planning
//! (including planner error paths), while Rust emits it after planning succeeds.
//! Rotate-left-1 XOR digests cannot localize zones and can collide; error
//! unwind paths without `*_EXIT`, state changes strictly between taps, and
//! unhashed fields or solver internals are not captured.

use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufWriter, Write as IoWrite};
use std::sync::{Mutex, OnceLock};

use crate::mesh_remap::{CellType, StandardMeshPlan};
use crate::model::StarModel;
use crate::stepdump::current_star_id;

/// Rotate-left-1 XOR digest over `f64` slices (`ieor(ishftc(acc, 1), bits)`).
#[must_use]
pub fn hash_f64_slice(vals: &[f64]) -> u64 {
    let mut acc = 0_u64;
    for &x in vals {
        acc = acc.rotate_left(1) ^ x.to_bits();
    }
    acc
}

/// Rotate-left-1 XOR digest over signed integers (`ieor(ishftc(acc, 1), int(v, i8))`).
#[must_use]
pub fn hash_i64_iter<I>(vals: I) -> u64
where
    I: IntoIterator<Item = i64>,
{
    let mut acc = 0_u64;
    for v in vals {
        acc = acc.rotate_left(1) ^ u64::from_ne_bytes(v.to_ne_bytes());
    }
    acc
}

fn hash_optional_f64(flag: bool, vals: &[f64], nz: usize) -> u64 {
    if flag && vals.len() >= nz {
        hash_f64_slice(&vals[..nz])
    } else {
        0
    }
}

fn zone_xa1(model: &StarModel, k0: usize) -> f64 {
    if model.species > 0 {
        let idx = k0 * model.species;
        model.xa.get(idx).copied().unwrap_or(0.0)
    } else {
        0.0
    }
}

fn push_hex(buf: &mut String, x: f64) {
    let _ = write!(buf, " {:016X}", x.to_bits());
}

fn push_u64_hex(buf: &mut String, bits: u64) {
    let _ = write!(buf, " {bits:016X}");
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ZoneSpec {
    None,
    Default,
    All,
}

#[derive(Debug, Clone)]
struct TapFilter {
    emit_relax: bool,
    emit_remesh: bool,
    emit_amr: bool,
    stage: Option<usize>,
    first_model: Option<usize>,
    last_model: Option<usize>,
    zone_mode: ZoneSpec,
    explicit_zones: Vec<isize>,
}

impl Default for TapFilter {
    fn default() -> Self {
        Self {
            emit_relax: true,
            emit_remesh: true,
            emit_amr: true,
            stage: None,
            first_model: None,
            last_model: None,
            zone_mode: ZoneSpec::Default,
            explicit_zones: Vec::new(),
        }
    }
}

impl TapFilter {
    fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = env::var("FLEXMESA_PHASE_TAP_PHASES") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let mut relax = false;
                let mut remesh = false;
                let mut amr = false;
                for tok in trimmed.split(',') {
                    match tok.trim().to_ascii_lowercase().as_str() {
                        "relax" => relax = true,
                        "remesh" => remesh = true,
                        "amr" => amr = true,
                        "all" => {
                            relax = true;
                            remesh = true;
                            amr = true;
                        }
                        _ => {}
                    }
                }
                cfg.emit_relax = relax;
                cfg.emit_remesh = remesh;
                cfg.emit_amr = amr;
            }
        }
        cfg.stage = env::var("FLEXMESA_PHASE_TAP_STAGE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0);
        cfg.first_model = env::var("FLEXMESA_PHASE_TAP_FIRST")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        cfg.last_model = env::var("FLEXMESA_PHASE_TAP_LAST")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        if let Ok(raw) = env::var("FLEXMESA_PHASE_TAP_ZONES") {
            cfg.apply_zone_spec(&raw);
        }
        cfg
    }

    fn apply_zone_spec(&mut self, raw: &str) {
        let trimmed = raw.trim().to_ascii_lowercase();
        if trimmed.is_empty() || trimmed == "default" {
            self.zone_mode = ZoneSpec::Default;
            self.explicit_zones.clear();
            return;
        }
        if trimmed == "none" {
            self.zone_mode = ZoneSpec::None;
            self.explicit_zones.clear();
            return;
        }
        if trimmed == "all" {
            self.zone_mode = ZoneSpec::All;
            self.explicit_zones.clear();
            return;
        }
        self.zone_mode = ZoneSpec::None;
        self.explicit_zones.clear();
        for tok in trimmed.split(',') {
            let t = tok.trim();
            if t == "nz" || t == "center" {
                self.explicit_zones.push(-1);
            } else if t == "mid" {
                self.explicit_zones.push(-2);
            } else if t == "surface" {
                self.explicit_zones.push(1);
            } else if let Some(k) = t.parse::<isize>().ok().filter(|&v| v >= 1)
            {
                self.explicit_zones.push(k);
            }
        }
    }

    fn stage_matches(&self, stage: usize) -> bool {
        self.stage.is_none_or(|target| stage == target)
    }

    fn model_matches(&self, model_number: usize) -> bool {
        if self.first_model.is_some_and(|first| model_number < first) {
            return false;
        }
        if self.last_model.is_some_and(|last| model_number > last) {
            return false;
        }
        true
    }

    fn selected_zones(&self, nz: usize) -> Vec<usize> {
        if nz == 0 {
            return Vec::new();
        }
        if self.explicit_zones.is_empty() {
            return match self.zone_mode {
                ZoneSpec::None => Vec::new(),
                ZoneSpec::Default => {
                    if nz == 1 {
                        vec![1]
                    } else {
                        vec![1, nz]
                    }
                }
                ZoneSpec::All => (1..=nz).collect(),
            };
        }
        let mut set = BTreeSet::new();
        for &code in &self.explicit_zones {
            let k = match code {
                -1 => nz,
                -2 => nz.div_ceil(2),
                pos if pos > 0 => usize::try_from(pos).unwrap_or(0),
                _ => continue,
            };
            if k >= 1 && k <= nz {
                set.insert(k);
            }
        }
        set.into_iter().collect()
    }
}

struct TapCore {
    filter: TapFilter,
    out: Box<dyn IoWrite + Send>,
    stage: usize,
    seq: u64,
    relax_stack: Vec<String>,
    buf: String,
}

impl TapCore {
    fn new(filter: TapFilter, out: Box<dyn IoWrite + Send>) -> Self {
        Self {
            filter,
            out,
            stage: 0,
            seq: 0,
            relax_stack: Vec::new(),
            buf: String::with_capacity(512),
        }
    }

    fn write_header(&mut self) {
        let _ = writeln!(self.out, "# phase_tap_format: 1");
        let _ = self.out.flush();
    }

    fn begin_stage(&mut self) {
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

    fn emit_relax_boundary(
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

    fn emit_relax_sub(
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

    fn emit_remesh_enter(&mut self, model: &StarModel) {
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

    fn emit_remesh_plan(&mut self, model: &StarModel, plan: &StandardMeshPlan) {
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

    fn emit_remesh_sub(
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

    fn emit_remesh_exit(&mut self, model: &StarModel) {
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

    fn emit_amr_enter(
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
    fn emit_amr_split(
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
    fn emit_amr_merge(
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
    fn emit_amr_exit(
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

fn state() -> Option<&'static Mutex<TapCore>> {
    STATE
        .get_or_init(|| {
            let path = env::var("FLEXMESA_PHASE_TAP").ok()?;
            let trimmed = path.trim();
            if trimmed.is_empty() {
                return None;
            }
            let file = File::create(trimmed).unwrap_or_else(|e| {
                panic!("FLEXMESA_PHASE_TAP={trimmed}: {e}")
            });
            let mut core = TapCore::new(
                TapFilter::from_env(),
                Box::new(BufWriter::new(file)),
            );
            core.write_header();
            Some(Mutex::new(core))
        })
        .as_ref()
}

/// Returns `true` when `FLEXMESA_PHASE_TAP` is configured and non-empty.
#[inline]
#[must_use]
pub fn active() -> bool {
    state().is_some()
}

/// Record a new `RUN` / execution stage when phase taps are enabled.
#[inline]
pub fn begin_stage() {
    let Some(m) = state() else { return };
    if let Ok(mut g) = m.lock() {
        g.begin_stage();
    }
}

/// RAII scope guard pairing `RELAX_ENTER` and `RELAX_EXIT` across early returns.
pub struct RelaxScope {
    active_kind: Option<&'static str>,
}

impl RelaxScope {
    /// Enter a named relax kind and emit `RELAX_ENTER` when active.
    #[inline]
    pub fn enter(kind: &'static str, model: &StarModel) -> Self {
        let Some(m) = state() else {
            return Self { active_kind: None };
        };
        let Ok(mut g) = m.lock() else {
            return Self { active_kind: None };
        };
        g.relax_stack.push(kind.to_owned());
        let depth = g.relax_stack.len();
        g.emit_relax_boundary("RELAX_ENTER", kind, depth, model);
        Self {
            active_kind: Some(kind),
        }
    }

    /// Explicitly emit `RELAX_EXIT` on completion and consume the guard.
    #[inline]
    pub fn exit(mut self, model: &StarModel) {
        let Some(kind) = self.active_kind.take() else {
            return;
        };
        let Some(m) = state() else { return };
        if let Ok(mut g) = m.lock() {
            let depth = g.relax_stack.len().max(1);
            g.emit_relax_boundary("RELAX_EXIT", kind, depth, model);
            let _ = g.relax_stack.pop();
        }
    }
}

impl Drop for RelaxScope {
    fn drop(&mut self) {
        let Some(_kind) = self.active_kind.take() else {
            return;
        };
        let Some(m) = state() else { return };
        if let Ok(mut g) = m.lock() {
            let _ = g.relax_stack.pop();
        }
    }
}

/// Emit `RELAX_SUB` for an internal relax checkpoint using the active kind stack.
#[inline]
pub fn relax_sub_current(substage: &str, model: &StarModel) {
    let Some(m) = state() else { return };
    if let Ok(mut g) = m.lock() {
        let kind = g
            .relax_stack
            .last()
            .cloned()
            .unwrap_or_else(|| String::from("internal"));
        let depth = g.relax_stack.len().max(1);
        g.emit_relax_sub(&kind, substage, depth, model);
    }
}

/// Emit `RELAX_SUB` for an explicit relax kind (`star_cut` sub-stages).
#[inline]
pub fn relax_sub_kind(kind: &str, substage: &str, model: &StarModel) {
    let Some(m) = state() else { return };
    if let Ok(mut g) = m.lock() {
        let depth = g.relax_stack.len().max(1);
        g.emit_relax_sub(kind, substage, depth, model);
    }
}

/// Emit `REMESH_ENTER` when standard remeshing starts.
#[inline]
pub fn remesh_enter(model: &StarModel) {
    let Some(m) = state() else { return };
    if let Ok(mut g) = m.lock() {
        g.emit_remesh_enter(model);
    }
}

/// Emit `REMESH_PLAN` after `do_mesh_plan` / `set_types_of_new_cells`.
#[inline]
pub fn remesh_plan(model: &StarModel, plan: &StandardMeshPlan) {
    let Some(m) = state() else { return };
    if let Ok(mut g) = m.lock() {
        g.emit_remesh_plan(model, plan);
    }
}

/// Emit `REMESH_SUB` after a remapping sub-phase inside `do_mesh_adjust`.
#[inline]
pub fn remesh_sub(
    substage: &str,
    model: &StarModel,
    energy_new: Option<&[f64]>,
    include_comp_arrays: bool,
) {
    let Some(m) = state() else { return };
    if let Ok(mut g) = m.lock() {
        g.emit_remesh_sub(substage, model, energy_new, include_comp_arrays);
    }
}

/// Emit `REMESH_EXIT` at the end of standard remeshing.
#[inline]
pub fn remesh_exit(model: &StarModel) {
    let Some(m) = state() else { return };
    if let Ok(mut g) = m.lock() {
        g.emit_remesh_exit(model);
    }
}

/// Emit `AMR_ENTER` at the start of `remesh_split_merge`.
#[inline]
pub fn amr_enter(model: &StarModel, tau_center: f64, old_j: f64) {
    let Some(m) = state() else { return };
    if let Ok(mut g) = m.lock() {
        g.emit_amr_enter(model, tau_center, old_j);
    }
}

/// Emit `AMR_SPLIT` right after `do_split` completes.
#[inline]
pub fn amr_split(
    model: &StarModel,
    mode: &str,
    iter: usize,
    i_split_1based: usize,
    nz_before: usize,
) {
    let Some(m) = state() else { return };
    if let Ok(mut g) = m.lock() {
        g.emit_amr_split(model, mode, iter, i_split_1based, nz_before);
    }
}

/// Emit `AMR_MERGE` right after `do_merge` completes.
#[inline]
pub fn amr_merge(
    model: &StarModel,
    mode: &str,
    iter: usize,
    i_merge_1based: usize,
    nz_before: usize,
) {
    let Some(m) = state() else { return };
    if let Ok(mut g) = m.lock() {
        g.emit_amr_merge(model, mode, iter, i_merge_1based, nz_before);
    }
}

/// Emit `AMR_EXIT` at the end of `remesh_split_merge`.
#[inline]
pub fn amr_exit(
    model: &StarModel,
    nz_old: usize,
    num_split: usize,
    num_merge: usize,
    old_j: f64,
    new_j: f64,
) {
    let Some(m) = state() else { return };
    if let Ok(mut g) = m.lock() {
        g.emit_amr_exit(model, nz_old, num_split, num_merge, old_j, new_j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StarControls, StarJobControls};
    use std::io;
    use std::sync::Arc;

    #[derive(Clone, Default)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);

    impl IoWrite for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().expect("buf").extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn make_test_model(nz: usize) -> StarModel {
        let mut m = StarModel::new(
            nz,
            vec![1, 2],
            StarJobControls::default(),
            StarControls::default(),
        );
        m.model_number = 7;
        m.mstar = 2.0e33;
        m.xmstar = 1.99e33;
        m.m_center = 1.0e31;
        m.r_center = 1.0e8;
        m.l_center = 1.0e32;
        m.v_center = 0.0;
        m.dt = 1.0e5;
        m.dt_next = 2.0e5;
        m.time_sec = 3.0e6;
        m.controls.tau_factor = 1.0;
        let nz_f = f64::from(u32::try_from(nz).expect("small nz"));
        for k in 0..nz {
            let kf = f64::from(u32::try_from(k).expect("small k"));
            m.dq[k] = 1.0 / nz_f;
            m.dm[k] = m.xmstar * m.dq[k];
            m.r[k] = 1.0e10 + (nz_f - kf) * 1.0e9;
            m.lnd[k] = -10.0 - kf;
            m.ln_t[k] = 14.0 + 0.1 * kf;
            m.ln_r[k] = 23.0 + 0.1 * kf;
            m.lum[k] = 1.0e34;
            m.energy[k] = 1.0e14;
            m.xa[k * 2] = 0.7;
            m.xa[k * 2 + 1] = 0.3;
            m.mlt_vc[k] = 1.0e4;
            m.d_mix[k] = 1.0e8;
        }
        m
    }

    #[test]
    fn hash_matches_fortran_bitwise_formula_and_is_order_sensitive() {
        let a = [1.0_f64, -2.5_f64, 0.0_f64, -0.0_f64];
        let b = [-2.5_f64, 1.0_f64, 0.0_f64, -0.0_f64];
        let h_a = hash_f64_slice(&a);
        let h_b = hash_f64_slice(&b);
        assert_ne!(h_a, h_b);
        assert_eq!(hash_f64_slice(&[-0.0_f64]), 0x8000_0000_0000_0000);
        let h_int = hash_i64_iter([-1_i64, 2_i64, 0_i64, 1_i64]);
        assert_ne!(h_int, hash_i64_iter([2_i64, -1_i64, 0_i64, 1_i64]));
    }

    #[test]
    fn tap_core_emits_relax_remesh_and_amr_records_with_filters() {
        let shared = SharedBuf::default();
        let mut filter = TapFilter {
            stage: Some(2),
            ..TapFilter::default()
        };
        filter.apply_zone_spec("1,mid,nz");
        let mut core = TapCore::new(filter, Box::new(shared.clone()));
        core.write_header();

        let model = make_test_model(4);
        core.begin_stage();
        // Stage 1 is filtered out.
        core.emit_relax_boundary("RELAX_ENTER", "comp", 1, &model);
        core.begin_stage();
        // Stage 2 is emitted.
        core.emit_relax_boundary("RELAX_ENTER", "star_cut", 1, &model);
        core.emit_relax_sub("comp", "before_evolve", 2, &model);
        core.emit_relax_boundary("RELAX_EXIT", "star_cut", 1, &model);

        core.emit_remesh_enter(&model);
        let plan = StandardMeshPlan {
            nz_old: 4,
            dq_old: model.dq.clone(),
            raw_dq_old: model.dq.clone(),
            xq_old: vec![0.0, 0.25, 0.5, 0.75],
            dq_new: model.dq.clone(),
            xq_new: vec![0.0, 0.25, 0.5, 0.75],
            comes_from: vec![0, 1, 2, 3],
            which_gval: vec![1, 1, 2, 3],
            cell_type: vec![
                CellType::Unchanged,
                CellType::Split,
                CellType::Merged,
                CellType::Revised,
            ],
            num_splits: 1,
            num_merges: 1,
            xa_already_cleaned: false,
        };
        core.emit_remesh_plan(&model, &plan);
        core.emit_remesh_sub("post_lnr_lnd", &model, None, false);
        core.emit_remesh_sub("post_lnt", &model, Some(&model.energy), true);
        core.emit_remesh_exit(&model);

        core.emit_amr_enter(&model, 10.0, 0.0);
        core.emit_amr_split(&model, "iter", 1, 2, 3);
        core.emit_amr_merge(&model, "emerg", 1, 1, 5);
        core.emit_amr_exit(&model, 3, 2, 1, 0.0, 0.0);

        let text = String::from_utf8(shared.0.lock().expect("buf").clone())
            .expect("utf8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "# phase_tap_format: 1");
        assert_eq!(lines[1], "RUN");
        assert_eq!(lines[2], "RUN");
        assert!(lines.iter().any(|l| l.starts_with("RELAX_ENTER 1 ")));
        assert!(lines.iter().any(|l| l.starts_with("RELAX_SUB 1 ")));
        assert!(lines.iter().any(|l| l.starts_with("RELAX_EXIT 1 ")));
        assert!(lines.iter().any(|l| l.starts_with("RELAX_ZONE 1 ")));
        assert!(lines.iter().any(|l| l.starts_with("REMESH_PLAN 1 ")));
        let sub_lnr = lines
            .iter()
            .find(|l| l.contains(" post_lnr_lnd "))
            .expect("post_lnr_lnd");
        let lnr_toks: Vec<&str> = sub_lnr.split_whitespace().collect();
        assert_eq!(lnr_toks[11], "0000000000000000");
        assert_eq!(lnr_toks[14], "0000000000000000");
        let sub_lnt = lines
            .iter()
            .find(|l| l.contains(" post_lnt "))
            .expect("post_lnt");
        let lnt_toks: Vec<&str> = sub_lnt.split_whitespace().collect();
        assert_ne!(lnt_toks[11], "0000000000000000");
        assert!(lines.iter().any(|l| l.starts_with("REMESH_EXIT 1 ")));
        assert!(lines.iter().any(|l| l.starts_with("AMR_SPLIT 1 ")));
        assert!(lines.iter().any(|l| l.starts_with("AMR_MERGE 1 ")));
        assert!(lines.iter().any(|l| l.starts_with("AMR_EXIT 1 ")));
    }
}
