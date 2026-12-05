# SPDX-License-Identifier: GPL-3.0-or-later
"""Level-2 hex probes for ``const``, ``binary``, and ``math``."""

from __future__ import annotations

import pathlib

from spyres import _rust, binary, constants
from spyres.testing.probes import _hex_helpers


def _probe_const(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "const")
    ulps = [
        _hex_helpers.ulp_distance(a, r["raw_bits_hex"])
        for a, r in zip(_rust.const_probe_values(), rows, strict=True)
    ]
    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (
        len(rows),
        checked,
        zeros,
        max_u,
        "All 23 CGS constants of the Rust `spyres-const` crate.",
    )


def _probe_binary(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "binary")
    dt1, _ = binary.pick_next_timestep_rl(
        donor_time_step_yr=10.0,
        max_timestep_sec=10.0,
        rl_gap_old_donor=-0.102,
        rl_gap_donor=-0.100,
        fr=0.01,
        fr_limit=0.01,
        fr_dt_limit=0.0,
        dt_softening_factor=0.0,
        time_delta_coeff=1.0,
    )
    dt2, _ = binary.pick_next_timestep_rl(
        donor_time_step_yr=10.0,
        max_timestep_sec=10.0,
        rl_gap_old_donor=-0.102,
        rl_gap_donor=-0.100,
        fr=0.01,
        fr_limit=0.01,
        fr_dt_limit=0.0,
        dt_softening_factor=0.0,
        time_delta_coeff=0.5,
    )
    actual = [
        dt1 / constants.SECYER,
        dt2 / constants.SECYER,
        binary.eval_l2_mass_loss_fraction(
            20.0, 10.0, 0.001, 2.0, 0.1, 1.3 / 2.4
        ),
        binary.eval_l2_mass_loss_fraction(
            20.0, 10.0, 0.0001, 2.0, 0.1, 1.3 / 2.4
        ),
        binary.eval_l2_mass_loss_fraction(20.0, 18.0, 0.0, 304.0, 0.1, 0.64),
    ]
    ulps = [
        _hex_helpers.ulp_distance(a, r["raw_bits_hex"])
        for a, r in zip(actual, rows, strict=True)
    ]
    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (
        len(rows),
        checked,
        zeros,
        max_u,
        "All 5 RL timestep & L2 mass-loss checks.",
    )


def _probe_math(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "math")
    eval_map: dict[str, float] = {}
    ulps: list[int] = []
    for row in rows:
        if row["label"] == "Function Value (x=":
            x = _hex_helpers.raw_hex_to_float64(row["raw_bits_hex"])
            eval_map = dict(_rust.math_test_suite_eval(x))
            continue
        ulps.append(
            _hex_helpers.ulp_distance(
                eval_map[row["label"]], row["raw_bits_hex"]
            )
        )
    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (
        checked,
        checked,
        zeros,
        max_u,
        "All 99 CRMATH evaluations (33 functions at x={0.1,0.2,0.4}) of math.",
    )
