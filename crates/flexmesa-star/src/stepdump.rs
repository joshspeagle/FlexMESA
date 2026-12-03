// SPDX-License-Identifier: GPL-3.0-or-later
//! Opt-in solver step dumps in the record layout of the instrumented MESA
//! 26.4.1 overlay (`benchmarks/fortran_mesa/stepdumps/stepdump_patch.py`,
//! `#372`), so that a FlexMESA run can be compared record by record with
//! MESA's.
//!
//! Disabled unless the environment variable `FLEXMESA_STEPDUMP` names an
//! output file. Records are written for the first `FLEXMESA_STEPDUMP_STEPS`
//! (default 3) distinct model numbers of each star, from model number
//! `FLEXMESA_STEPDUMP_FIRST` on when that is set (a window later in the run).
//!
//! Two optional selectors place the window as the MESA overlay does.
//! `FLEXMESA_STEPDUMP_OCCURRENCE` (default 1, used with `..._FIRST`) opens
//! the window at the K-th crossing of the first model, since a relax phase
//! restarts the model number. A crossing is either a rise of the model number
//! from below the first model to it or past it, or a restart (the model
//! number drops) that lands at or above it, so the first model of an evolve
//! phase after a relax phase can open a window. `FLEXMESA_STEPDUMP_STAGE`
//! (1-based, default every stage) dumps only the S-th stage that reaches the
//! solver: each `./rn` stage is a separate MESA process, and the overlay
//! counts the processes that write a `RUN` record. Callers mark a stage boundary with
//! [`begin_stage`]; [`stop_after_window`] and [`selected_stage_ended`] tell
//! the driver nothing later is dumped. Without a stage selector the counters
//! run over the whole trace, as before.
//!
//! A `RESTART id model previous stage` record (FlexMESA only; the comparison
//! skips it) is written whenever a star's model number drops within one
//! dumped stage, whether or not the window is open, so a reader can tell
//! that the case restarts its numbering in-process (a relax phase) before or
//! inside the window; `stage` is the 1-based stage as counted for
//! `FLEXMESA_STEPDUMP_STAGE`. A window that never opens (a first model past
//! the run) turns the dump into a scan of the restarts of a whole run. The
//! header line `# restarts: recorded` marks a dump that writes these
//! records.
//!
//! The dump only reads solver state: it changes no value, branch or order of
//! arithmetic.
//!
//! Every floating-point value is written as the upper-case hexadecimal of its
//! IEEE-754 binary64 bits (Fortran `Z16.16`); zone, iteration and equation
//! indices are 1-based, as upstream prints them. The star id follows MESA's
//! `s% id` (1 for a single star or a binary's donor, 2 for its accretor) and
//! is set by the caller with [`with_star_id`].

use std::cell::Cell;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::sync::{Mutex, OnceLock};

const MAX_IDS: usize = 16;

thread_local! {
    static CURRENT_ID: Cell<usize> = const { Cell::new(1) };
}

/// Which models of which stage a window covers (pure bookkeeping, no I/O).
struct Selector {
    first_model: usize,
    /// `FLEXMESA_STEPDUMP_FIRST` was set (the window is gated on it).
    first_set: bool,
    /// Window opens at this crossing of `first_model` (a rise to it or a
    /// restart that lands at or above it).
    occurrence: usize,
    /// 1-based stage to dump, or 0 for every stage.
    stage_sel: usize,
    /// Stages that have reached the solver so far.
    run_count: usize,
    /// The current stage has been counted in `run_count`.
    stage_counted: bool,
    prev_model: [Option<usize>; MAX_IDS],
    crossings: [usize; MAX_IDS],
    /// Last model number seen per star in the dumped stages, for `RESTART`.
    last_seen: [Option<usize>; MAX_IDS],
}

impl Selector {
    /// Returns `true` when this stage was just counted as a new process.
    fn count_stage(&mut self) -> bool {
        if self.stage_counted {
            return false;
        }
        self.stage_counted = true;
        self.run_count += 1;
        true
    }

    /// Returns whether a record of `model` for star `slot` lies in the
    /// selected stage and past the opening of the window.
    fn admit(&mut self, slot: usize, model: usize) -> bool {
        if self.stage_sel > 0 && self.run_count != self.stage_sel {
            return false;
        }
        if self.first_set && self.prev_model[slot] != Some(model) {
            // A crossing is a rise from below the first model or a restart
            // (the model number drops) that lands at or above it, as in the
            // MESA overlay (`stepdump_patch.py`).
            if model >= self.first_model
                && self.prev_model[slot]
                    .is_none_or(|p| p < self.first_model || model < p)
            {
                self.crossings[slot] += 1;
            }
            self.prev_model[slot] = Some(model);
        }
        if self.first_set && self.crossings[slot] < self.occurrence {
            return false;
        }
        model >= self.first_model
    }

    /// Forgets the model history of every star (a new process).
    fn reset_models(&mut self) {
        self.prev_model = [None; MAX_IDS];
        self.crossings = [0; MAX_IDS];
        self.last_seen = [None; MAX_IDS];
    }

    /// Forgets the last model numbers seen: each stage is its own process,
    /// so a stage starting below the previous one's last model is no
    /// restart.
    fn forget_seen(&mut self) {
        self.last_seen = [None; MAX_IDS];
    }

    /// Returns the previous model number when `model` of star `slot` is a
    /// drop of the numbering (a restart) within a dumped stage.
    fn note_restart(&mut self, slot: usize, model: usize) -> Option<usize> {
        if self.stage_sel > 0 && self.run_count != self.stage_sel {
            return None;
        }
        let prev = self.last_seen[slot];
        if prev == Some(model) {
            return None;
        }
        self.last_seen[slot] = Some(model);
        prev.filter(|&p| model < p)
    }
}

struct DumpState {
    file: File,
    nmax: usize,
    sel: Selector,
    nseen: [usize; MAX_IDS],
    last_model: [Option<usize>; MAX_IDS],
    /// Bitmask of solver schemas (`1 << 0` = Henyey `star_solver`,
    /// `1 << 1` = `RSP` `HYD`) whose `NAMES`/`EQNAMES` headers have already been
    /// emitted for each star slot in this stage, matching Fortran's separate
    /// `sd_named` / `sd_rsp_named` `save` flags.
    named_mask: [u8; MAX_IDS],
    /// Star has had its `nmax` models; nothing more is written for it, as in
    /// the MESA overlay. A relax restarts at model 0, so a later step can
    /// repeat the last dumped model number.
    finished: [bool; MAX_IDS],
    done: bool,
}

static DUMP: OnceLock<Option<Mutex<DumpState>>> = OnceLock::new();

fn dump() -> Option<&'static Mutex<DumpState>> {
    DUMP.get_or_init(|| {
        let path = std::env::var("FLEXMESA_STEPDUMP").ok()?;
        if path.trim().is_empty() {
            return None;
        }
        let nmax = std::env::var("FLEXMESA_STEPDUMP_STEPS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(3);
        let first_env = std::env::var("FLEXMESA_STEPDUMP_FIRST")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let first_model = first_env.unwrap_or(0);
        let occurrence = env_count("FLEXMESA_STEPDUMP_OCCURRENCE", 1).max(1);
        let stage_sel = env_count("FLEXMESA_STEPDUMP_STAGE", 0);
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path.trim())
            .ok()?;
        let first_text = first_env.map_or_else(
            || String::from("first of the run"),
            |m| m.to_string(),
        );
        let stage_text = if stage_sel == 0 {
            String::from("all")
        } else {
            stage_sel.to_string()
        };
        let _ = writeln!(file, "# first_model: {first_text}");
        let _ = writeln!(file, "# steps_per_star: {nmax}");
        let _ = writeln!(file, "# occurrence: {occurrence}");
        let _ = writeln!(file, "# stage: {stage_text}");
        let _ = writeln!(file, "# restarts: recorded");
        let _ = writeln!(file, "RUN");
        Some(Mutex::new(DumpState {
            file,
            nmax,
            sel: Selector {
                first_model,
                first_set: first_env.is_some(),
                occurrence,
                stage_sel,
                run_count: 0,
                stage_counted: false,
                prev_model: [None; MAX_IDS],
                crossings: [0; MAX_IDS],
                last_seen: [None; MAX_IDS],
            },
            nseen: [0; MAX_IDS],
            last_model: [None; MAX_IDS],
            named_mask: [0; MAX_IDS],
            finished: [false; MAX_IDS],
            done: false,
        }))
    })
    .as_ref()
}

fn env_count(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

/// Marks the start of a `./rn` stage (one MESA process). The stage counts
/// toward `FLEXMESA_STEPDUMP_STAGE` once it reaches the solver, as a MESA
/// process counts once it writes its `RUN` record.
pub fn begin_stage() {
    let Some(mtx) = dump() else { return };
    if let Ok(mut st) = mtx.lock() {
        st.sel.stage_counted = false;
    }
}

/// Returns `true` once the selected stage's window is complete, so the step
/// loop can stop: nothing later is dumped. Always `false` without
/// `FLEXMESA_STEPDUMP_STAGE`.
#[must_use]
pub fn stop_after_window() -> bool {
    let Some(mtx) = dump() else { return false };
    let Ok(st) = mtx.lock() else { return false };
    st.sel.stage_sel > 0 && st.sel.run_count >= st.sel.stage_sel && st.done
}

/// Returns `true` when the stage that just ended was the selected one,
/// whether or not its window was complete: later stages are not dumped.
#[must_use]
pub fn selected_stage_ended() -> bool {
    let Some(mtx) = dump() else { return false };
    let Ok(st) = mtx.lock() else { return false };
    st.sel.stage_sel > 0 && st.sel.run_count >= st.sel.stage_sel
}

/// Returns `true` when `FLEXMESA_STEPDUMP` is set, so callers can skip
/// assembling record arguments otherwise.
#[must_use]
pub fn active() -> bool {
    dump().is_some()
}

/// Returns the current thread's active MESA `s% id` (`1` by default).
#[must_use]
pub(crate) fn current_star_id() -> usize {
    CURRENT_ID.with(Cell::get)
}

/// Runs `f` with the dump's star id set to `id` (MESA `s% id`).
pub fn with_star_id<R>(id: usize, f: impl FnOnce() -> R) -> R {
    let prev = CURRENT_ID.with(|c| c.replace(id));
    let out = f();
    CURRENT_ID.with(|c| c.set(prev));
    out
}

/// Decides whether a record of `model` is written and passes the open file.
///
/// `f` receives the file, the star id and whether this is the first record
/// of this model for this star. Returns without calling `f` when the dump is
/// off or this star has already had its `FLEXMESA_STEPDUMP_STEPS` models.
pub fn record(
    model: usize,
    names: impl FnOnce() -> (Vec<String>, Vec<String>, usize, usize, usize),
    f: impl FnOnce(&mut String, usize, bool),
) {
    record_kind(1, model, names, f);
}

/// Variant of [`record`] tagged with a solver schema `kind` (`1` = Henyey
/// `star_solver`, `2` = `RSP` `HYD`) so each schema emits its
/// `NAMES`/`EQNAMES` header once per star slot per stage, matching Fortran.
pub fn record_kind(
    kind: u8,
    model: usize,
    names: impl FnOnce() -> (Vec<String>, Vec<String>, usize, usize, usize),
    f: impl FnOnce(&mut String, usize, bool),
) {
    let Some(mtx) = dump() else { return };
    let id = CURRENT_ID.with(Cell::get);
    let Ok(mut st) = mtx.lock() else { return };
    if id == 0 || id > MAX_IDS {
        return;
    }
    let slot = id - 1;
    let new_stage = st.sel.count_stage();
    if new_stage {
        st.sel.forget_seen();
    }
    if new_stage && st.sel.stage_sel > 0 {
        // A new process: its models are counted afresh.
        st.sel.reset_models();
        st.nseen = [0; MAX_IDS];
        st.last_model = [None; MAX_IDS];
        st.named_mask = [0; MAX_IDS];
        st.finished = [false; MAX_IDS];
    }
    if let Some(prev) = st.sel.note_restart(slot, model) {
        if !st.done {
            let stage = st.sel.run_count;
            let _ = writeln!(st.file, "RESTART {id} {model} {prev} {stage}");
        }
    }
    if !st.sel.admit(slot, model) {
        return;
    }
    if st.finished[slot] {
        return;
    }
    let mut new_model = false;
    if st.last_model[slot] != Some(model) {
        if st.nseen[slot] >= st.nmax {
            st.finished[slot] = true;
            if !st.done {
                st.done = true;
                let _ = writeln!(st.file, "DONE");
                let _ = st.file.flush();
            }
            return;
        }
        st.nseen[slot] += 1;
        st.last_model[slot] = Some(model);
        new_model = true;
    }
    let mut buf = String::new();
    if should_emit_names(&mut st.named_mask, slot, kind) {
        let (vars, equs, nvar_hydro, species, nz) = names();
        let _ = write!(
            buf,
            "NAMES {id} {} {nvar_hydro} {species} {nz}",
            vars.len()
        );
        for v in &vars {
            let _ = write!(buf, " {v}");
        }
        let _ = write!(buf, "\nEQNAMES {id} {}", equs.len());
        for e in &equs {
            let _ = write!(buf, " {e}");
        }
        buf.push('\n');
    }
    f(&mut buf, id, new_model);
    let _ = st.file.write_all(buf.as_bytes());
}

fn should_emit_names(mask: &mut [u8; MAX_IDS], slot: usize, kind: u8) -> bool {
    let bit = 1_u8
        .checked_shl(u32::from(kind.saturating_sub(1)))
        .unwrap_or(0);
    if bit == 0 || (mask[slot] & bit) != 0 {
        return false;
    }
    mask[slot] |= bit;
    true
}

/// Appends ` <hex>` for the IEEE-754 bits of `x` (Fortran `Z16.16`).
pub fn push_hex(buf: &mut String, x: f64) {
    let _ = write!(buf, " {:016X}", x.to_bits());
}

/// Appends one record line: `tag id model`, the integers in `ints`, the
/// values in `vals` as hex, then the integers in `tail`.
pub fn push_line(
    buf: &mut String,
    tag: &str,
    id: usize,
    model: usize,
    ints: &[i64],
    vals: &[f64],
    tail: &[i64],
) {
    let _ = write!(buf, "{tag} {id} {model}");
    for i in ints {
        let _ = write!(buf, " {i}");
    }
    for &v in vals {
        push_hex(buf, v);
    }
    for i in tail {
        let _ = write!(buf, " {i}");
    }
    buf.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selector(
        first: Option<usize>,
        occurrence: usize,
        stage: usize,
    ) -> Selector {
        Selector {
            first_model: first.unwrap_or(0),
            first_set: first.is_some(),
            occurrence,
            stage_sel: stage,
            run_count: 0,
            stage_counted: false,
            prev_model: [None; MAX_IDS],
            crossings: [0; MAX_IDS],
            last_seen: [None; MAX_IDS],
        }
    }

    #[test]
    fn test_note_restart_reports_each_drop_once_and_ignores_repeats() {
        let mut sel = selector(Some(70), 1, 0);
        let seen = [1, 2, 2, 84, 1, 1, 2].map(|m| sel.note_restart(0, m));
        assert_eq!(seen, [None, None, None, None, Some(84), None, None]);
    }

    #[test]
    fn test_note_restart_without_stage_selector_ignores_stage_boundaries() {
        let mut sel = selector(Some(1_000_000), 1, 0);
        assert!(sel.count_stage());
        assert_eq!([1, 9].map(|m| sel.note_restart(0, m)), [None, None]);
        sel.stage_counted = false;
        assert!(sel.count_stage());
        sel.forget_seen();
        let seen = [1, 4, 2].map(|m| sel.note_restart(0, m));
        assert_eq!(seen, [None, None, Some(4)]);
        assert_eq!(sel.run_count, 2);
    }

    #[test]
    fn test_note_restart_skips_unselected_stages_and_resets_per_process() {
        let mut sel = selector(None, 1, 2);
        assert!(sel.count_stage());
        assert_eq!([5, 1].map(|m| sel.note_restart(0, m)), [None, None]);
        sel.stage_counted = false;
        assert!(sel.count_stage());
        sel.reset_models();
        let seen = [5, 1].map(|m| sel.note_restart(0, m));
        assert_eq!(seen, [None, Some(5)]);
    }

    #[test]
    fn test_admit_opens_window_at_second_rise_of_model_number() {
        let mut sel = selector(Some(70), 2, 0);
        // First phase climbs through 70; the second restarts and rises again.
        let first_phase = [68, 69, 70, 71].map(|m| sel.admit(0, m));
        assert_eq!(first_phase, [false; 4]);
        let second_phase = [1, 2, 69, 70, 71].map(|m| sel.admit(0, m));
        assert_eq!(second_phase, [false, false, false, true, true]);
    }

    #[test]
    fn test_admit_counts_restart_landing_at_first_model_as_new_crossing() {
        // Relax phase 1..4, then the evolve phase restarts at model 1: with
        // first model 1 the restart is the second crossing.
        let mut sel = selector(Some(1), 2, 0);
        let relax = [1, 2, 3, 4].map(|m| sel.admit(0, m));
        assert_eq!(relax, [false; 4]);
        let evolve = [1, 2, 3].map(|m| sel.admit(0, m));
        assert_eq!(evolve, [true; 3]);
        assert_eq!(sel.crossings[0], 2);
    }

    #[test]
    fn test_admit_counts_restart_above_first_model_once_per_drop() {
        // A restart from 40 down to 20 with first model 10 is a crossing; the
        // rise that follows is not another one.
        let mut sel = selector(Some(10), 2, 0);
        let first = [9, 10, 40].map(|m| sel.admit(0, m));
        assert_eq!(first, [false; 3]);
        let second = [20, 21, 22].map(|m| sel.admit(0, m));
        assert_eq!(second, [true; 3]);
        assert_eq!(sel.crossings[0], 2);
    }

    #[test]
    fn test_admit_restart_below_first_model_counts_only_at_the_next_rise() {
        let mut sel = selector(Some(5), 3, 0);
        for m in [1, 5, 6, 2, 5, 6] {
            assert!(!sel.admit(0, m));
        }
        assert_eq!(sel.crossings[0], 2);
        // A repeated model number (a retry or redo) is not a crossing.
        assert!(!sel.admit(0, 6));
        assert_eq!(sel.crossings[0], 2);
    }

    #[test]
    fn test_admit_counts_crossings_per_star_slot() {
        let mut sel = selector(Some(1), 2, 0);
        for m in [1, 2, 1] {
            sel.admit(0, m);
        }
        assert_eq!(sel.crossings[0], 2);
        assert_eq!(sel.crossings[1], 0);
        assert!(!sel.admit(1, 1));
        assert_eq!(sel.crossings[1], 1);
    }

    #[test]
    fn test_admit_without_first_model_admits_every_model() {
        let mut sel = selector(None, 3, 0);
        assert!([0, 1, 2].iter().all(|&m| sel.admit(0, m)));
    }

    #[test]
    fn test_admit_dumps_only_the_selected_stage() {
        let mut sel = selector(None, 1, 2);
        assert!(sel.count_stage());
        assert!(!sel.admit(0, 1));
        sel.stage_counted = false;
        assert!(sel.count_stage());
        assert!(sel.admit(0, 1));
        assert!(!sel.count_stage());
    }

    #[test]
    fn test_push_hex_matches_fortran_z16_16_upper_case_with_leading_zeros() {
        let mut s = String::new();
        push_hex(&mut s, 1.0);
        push_hex(&mut s, -0.0);
        push_hex(&mut s, 0.0);
        assert_eq!(s, " 3FF0000000000000 8000000000000000 0000000000000000");
    }

    #[test]
    fn test_push_line_orders_ints_hex_values_then_tail_ints() {
        let mut s = String::new();
        push_line(&mut s, "CORR", 1, 7, &[2], &[1.0, -2.0], &[734, -1]);
        assert_eq!(s, "CORR 1 7 2 3FF0000000000000 C000000000000000 734 -1\n");
    }

    #[test]
    fn test_named_mask_emits_each_solver_header_once_per_stage() {
        let mut mask = [0_u8; MAX_IDS];
        let mut seen =
            [1_u8, 2, 1, 2].map(|k| should_emit_names(&mut mask, 0, k));
        assert_eq!(seen, [true, true, false, false]);
        // Independent star slot emits its own headers once.
        assert!(should_emit_names(&mut mask, 1, 1));
        assert!(!should_emit_names(&mut mask, 1, 1));
        // Stage boundary reset clears per-process header flags as Fortran does.
        mask = [0_u8; MAX_IDS];
        seen = [1_u8, 2, 1, 2].map(|k| should_emit_names(&mut mask, 0, k));
        assert_eq!(seen, [true, true, false, false]);
    }
}
