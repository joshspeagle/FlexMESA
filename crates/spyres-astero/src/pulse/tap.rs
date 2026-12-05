// SPDX-License-Identifier: GPL-3.0-or-later
//! Opt-in `SPYRES_PULSE_TAP` mode comparison recorder
//! (infrastructure, no upstream counterpart).

use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::pulse::gyre_support::OscResult;

/// Number of ADIPLS evaluations recorded by [`pulse_tap_write`].
static PULSE_TAP_EVAL: AtomicUsize = AtomicUsize::new(0);

/// Start a new [`pulse_tap_write`] evaluation (a model handed to GYRE).
pub(crate) fn pulse_tap_begin_eval() {
    PULSE_TAP_EVAL.fetch_add(1, Ordering::SeqCst);
}

/// Opt-in, write-only record of every mode ADIPLS or GYRE returns to the
/// astero driver, in the column names of the MESA 26.4.1 pulse tap
/// (`scripts/mesa_reference/pulse_tap_adipls.f90`, `pulse_tap_gyre.f90`,
/// `pulse_tap/modes.tsv`), so a SPYRES run's oscillation calls can be
/// compared with MESA's call by call
/// (`benchmarks/fortran_mesa/gyre_pulse_data/compare_pulse_live_run.py`).
///
/// Disabled unless the environment variable `SPYRES_PULSE_TAP` names a
/// directory; rows are appended to `modes.tsv` there. Modes are written in
/// the order the code stores them (for ADIPLS, before the sort by
/// frequency), with `code` set to `adipls` or `gyre`. A new evaluation starts
/// whenever a model is stored for ADIPLS or handed to GYRE
/// ([`pulse_tap_begin_eval`]); MESA's tap starts one when the model passed
/// to `adipls` changes, or at each GYRE `set_model`. Floating-point values are the lower-case hexadecimal of
/// their binary64 bits, as in MESA's `*_bits` columns. The tap only reads the
/// results: it changes no value, branch or order of arithmetic, and a write
/// error is ignored (a lost row shows as a one-sided call in the comparison).
/// The evaluation counter is process-wide, so one run per process.
pub(crate) fn pulse_tap_write(
    code: &str,
    model_number: usize,
    stored: bool,
    modes: &[OscResult],
) {
    let Some(dir) = std::env::var_os("SPYRES_PULSE_TAP") else {
        return;
    };
    let eval_id = if stored {
        PULSE_TAP_EVAL.fetch_add(1, Ordering::SeqCst) + 1
    } else {
        PULSE_TAP_EVAL.load(Ordering::SeqCst)
    };
    let path = Path::new(&dir).join("modes.tsv");
    let mut text = String::new();
    if !path.exists() {
        text.push_str(
            "code\teval_id\tmodel_number\tl\tm\tn_pg\tfreq_uHz_bits\t\
             inertia_bits\tgrowth_rate_rad_s_bits\n",
        );
    }
    for m in modes {
        let _ = writeln!(
            text,
            "{code}\t{eval_id}\t{model_number}\t{}\t{}\t{}\t0x{:016x}\t\
             0x{:016x}\t0x{:016x}",
            m.el,
            m.em,
            m.order,
            m.cyclic_freq.to_bits(),
            m.inertia.to_bits(),
            m.growth_rate.to_bits()
        );
    }
    if let Ok(mut f) =
        fs::OpenOptions::new().create(true).append(true).open(&path)
    {
        let _ = f.write_all(text.as_bytes());
    }
}
