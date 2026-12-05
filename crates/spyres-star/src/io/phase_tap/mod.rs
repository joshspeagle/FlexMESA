// SPDX-License-Identifier: GPL-3.0-or-later
//! Optional structured phase taps inside multi-stage operations:
//! stellar relaxations (`do_internal_evolve`, individual `do_relax_*`,
//! `do_relax_to_star_cut`), standard remeshing (`do_adjust_mesh` /
//! `do_mesh_adjust`), and split/merge AMR (`remesh_split_merge`).
//!
//! Disabled by default. Set `SPYRES_PHASE_TAP=/path/to/file.phasetap`
//! before running to write one-line IEEE-754 hexadecimal records matching the
//! MESA 26.4.1 overlay (`benchmarks/fortran_mesa/stepdumps/phase_tap_patch.py`).
//! When unset or empty, [`active`] returns `false` from an initialized
//! `OnceLock` with no allocations, formatting, or numerical changes.
//!
//! Optional filters (ignored when `SPYRES_PHASE_TAP` is unset):
//! - `SPYRES_PHASE_TAP_PHASES`: comma-separated subset of `relax`,
//!   `remesh`, `amr` (default: all active).
//! - `SPYRES_PHASE_TAP_STAGE`: 1-based stage/`RUN` index filter.
//! - `SPYRES_PHASE_TAP_FIRST` / `SPYRES_PHASE_TAP_LAST`: inclusive
//!   `model_number` bounds.
//! - `SPYRES_PHASE_TAP_ZONES`: `none`, `default` (`1,nz`), `all`, or
//!   comma-separated 1-based zone indices (with `mid` allowed).
//!
//! Timing and blind spots: Fortran emits `REMESH_ENTER` before planning
//! (including planner error paths), while Rust emits it after planning succeeds.
//! Rotate-left-1 XOR digests cannot localize zones and can collide; error
//! unwind paths without `*_EXIT`, state changes strictly between taps, and
//! unhashed fields or solver internals are not captured.

use std::fmt::Write as FmtWrite;

use crate::mesh::remap::StandardMeshPlan;
use crate::state::model::StarModel;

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

pub(super) fn hash_optional_f64(flag: bool, vals: &[f64], nz: usize) -> u64 {
    if flag && vals.len() >= nz {
        hash_f64_slice(&vals[..nz])
    } else {
        0
    }
}

pub(super) fn zone_xa1(model: &StarModel, k0: usize) -> f64 {
    if model.species > 0 {
        let idx = k0 * model.species;
        model.xa.get(idx).copied().unwrap_or(0.0)
    } else {
        0.0
    }
}

pub(super) fn push_hex(buf: &mut String, x: f64) {
    let _ = write!(buf, " {:016X}", x.to_bits());
}

pub(super) fn push_u64_hex(buf: &mut String, bits: u64) {
    let _ = write!(buf, " {bits:016X}");
}

mod filter;
mod tap;

use self::tap::state;

/// Returns `true` when `SPYRES_PHASE_TAP` is configured and non-empty.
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
    use std::io::{self, Write as IoWrite};
    use std::sync::{Arc, Mutex};

    use super::filter::TapFilter;
    use super::tap::TapCore;
    use super::*;
    use crate::mesh::remap::CellType;
    use crate::{StarControls, StarJobControls};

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
