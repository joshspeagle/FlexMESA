# SPDX-License-Identifier: GPL-3.0-or-later
"""The `ierr` MESA keeps after `other_eos_results` (`star/other_physics_hooks`).

`my_other_eos_results` never sets its `intent(out)` `ierr`
(`star/test_suite/other_physics_hooks/src/run_star_extras.f90:275-305`), and
`eos/private/eosdt_eval.f90:256-261` returns it. The committed MESA `26.4.1`
tap in `benchmarks/fortran_mesa/eos_ierr_tap/` records the value after every
call of a full run; FlexMESA reproduces it as `0` (`#827`). This test reads
the recorded measurement and does not rerun MESA.
"""

from __future__ import annotations

import pathlib
import re

DATA_DIR = (
    pathlib.Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "fortran_mesa"
    / "eos_ierr_tap"
)
TAP = DATA_DIR / "other_physics_hooks_eos_ierr_tap_mesa_26_4_1.txt"
HISTORY = DATA_DIR / "history_comparison.txt"
PATCH = DATA_DIR / "eos_ierr_tap.patch"


def test_tap_patch_only_counts_ierr_after_the_hook_call() -> None:
    text = PATCH.read_text(encoding="utf-8")
    assert "eos/private/eosdt_eval.f90" in text
    assert "ierr_tap_calls = ierr_tap_calls + 1" in text
    assert "if (ierr /= 0) then" in text


def test_mesa_hook_leaves_ierr_zero_after_every_call() -> None:
    lines = TAP.read_text(encoding="utf-8").splitlines()
    summary = [ln for ln in lines if ln.startswith("SUMMARY ")]
    assert len(summary) == 1, lines
    m = re.fullmatch(r"SUMMARY calls=(\d+) nonzero=(\d+)", summary[0])
    assert m is not None, summary[0]
    calls, nonzero = int(m.group(1)), int(m.group(2))
    assert calls > 0
    assert calls == 3_493_905
    assert nonzero == 0
    assert not [ln for ln in lines if ln.startswith("NONZERO ")]


def test_tapped_run_history_equals_the_stored_reference() -> None:
    text = HISTORY.read_text(encoding="utf-8")
    assert "missing: []" in text
    assert "rows: reference 156 run 156" in text
    assert "differing rows: 0" in text
