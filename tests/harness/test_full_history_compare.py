# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for ``spyres.testing.compare.history``."""

from __future__ import annotations

import json
import math
import pathlib
import struct

import numpy as np
import pytest

from spyres.data import fetch
from spyres.testing.compare.history import (
    case_diff as fhc_case_diff,
)
from spyres.testing.compare.history import (
    cli as fhc_cli,
)
from spyres.testing.compare.history import (
    diff as fhc_diff,
)
from spyres.testing.compare.history import (
    loader as fhc_loader,
)
from spyres.testing.compare.history import (
    report as fhc_report,
)
from spyres.testing.compare.history import (
    types as fhc_types,
)
from spyres.testing.harness import gap_markers


def _write_mesa_log(
    path: pathlib.Path,
    col_names: list[str],
    rows: list[list[float]],
    *,
    header_fields: dict[str, str] | None = None,
    raw_rows: list[list[str]] | None = None,
) -> pathlib.Path:
    """Write a minimal 6-line MESA-format ASCII history file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = {"version_number": '"r26.4.1"', "burn_min1": "50.0"}
    if header_fields:
        fields.update(header_fields)
    h_idxs = " ".join(f"{i:12d}" for i in range(1, len(fields) + 1))
    h_names = " ".join(f"{k:>12s}" for k in fields)
    h_vals = " ".join(f"{v:>12s}" for v in fields.values())
    c_idxs = " ".join(f"{i:24d}" for i in range(1, len(col_names) + 1))
    c_names = " ".join(f"{c:>24s}" for c in col_names)
    lines = [h_idxs, h_names, h_vals, "", c_idxs, c_names]
    if raw_rows is not None:
        for r_toks in raw_rows:
            lines.append(" ".join(f"{t:>24s}" for t in r_toks))
    else:
        for row in rows:
            lines.append(" ".join(f"{val:24.16e}" for val in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _flip_lowest_bit(val: float) -> float:
    """Return a float differing from ``val`` by exactly 1 ULP."""
    bits = struct.unpack("<Q", struct.pack("<d", val))[0]
    flipped = bits ^ 1
    return float(struct.unpack("<d", struct.pack("<Q", flipped))[0])


def test_load_full_history_file_preserves_duplicates_and_raw_names(
    tmp_path: pathlib.Path,
) -> None:
    """Duplicate columns, raw names, and twin_studies rows stay lossless."""
    path = _write_mesa_log(
        tmp_path / "history.data",
        ["model_number", "log_cntr_T", "co_core_mass", "co_core_mass"],
        raw_rows=[
            ["1.0000000000000000D+00", "7.5-00", "1.10E+00", "1.20E+00"],
            ["1.0000000000000000D+00", "7.6-00", "1.30E+00", "1.40E+00"],
            ["2.0000000000000000D+00", "7.7-00", "1.50E+00", "1.60E+00"],
        ],
        rows=[],
    )
    tbl = fhc_loader.load_full_history_file(path)
    assert tbl.num_rows == 3
    assert tbl.column_names == (
        "model_number",
        "log_cntr_T",
        "co_core_mass",
        "co_core_mass#2",
    )
    np.testing.assert_array_equal(
        tbl.column_values[0], np.array([1.0, 1.0, 2.0])
    )
    np.testing.assert_array_equal(
        tbl.column_values[2], np.array([1.1, 1.3, 1.5])
    )
    np.testing.assert_array_equal(
        tbl.column_values[3], np.array([1.2, 1.4, 1.6])
    )
    assert tbl.mesa_version_number == "r26.4.1"


def test_load_full_history_file_supports_synthetic_tsv(
    tmp_path: pathlib.Path,
) -> None:
    """Two-line and commented TSV fixtures load without aliasing/scrubbing."""
    tsv_path = tmp_path / "fixture.tsv"
    tsv_path.write_text(
        "# comment line\n"
        "model_number\tlog_cntr_T\tco_core_mass\tco_core_mass\n"
        "1\t7.5\t0.1\t0.2\n"
        "1\t7.6\t0.3\t0.4\n",
        encoding="utf-8",
    )
    tbl = fhc_loader.load_full_history_file(tsv_path)
    assert tbl.num_rows == 2
    assert tbl.column_names == (
        "model_number",
        "log_cntr_T",
        "co_core_mass",
        "co_core_mass#2",
    )
    np.testing.assert_array_equal(tbl.column_values[0], np.array([1.0, 1.0]))
    np.testing.assert_array_equal(tbl.column_values[3], np.array([0.2, 0.4]))


def test_compare_history_files_bit_identical_and_byte_flag(
    tmp_path: pathlib.Path,
) -> None:
    """Identical values are bit_identical even if ASCII formatting differs."""
    ref_p = _write_mesa_log(
        tmp_path / "ref" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.5], [2.0, 1.4]],
    )
    run_same = _write_mesa_log(
        tmp_path / "same" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.5], [2.0, 1.4]],
    )
    run_refmt = _write_mesa_log(
        tmp_path / "refmt" / "history.data",
        ["model_number", "star_mass"],
        [],
        raw_rows=[["1", "1.50D+00"], ["2", "1.40D+00"]],
    )

    same_res = fhc_case_diff.compare_history_files(ref_p, run_same)
    assert same_res.status == "bit_identical"
    assert same_res.bit_identical is True
    assert same_res.byte_identical is True
    assert same_res.identical_rows == 2
    assert same_res.identical_cols == 2
    assert same_res.first_diff is None

    refmt_res = fhc_case_diff.compare_history_files(ref_p, run_refmt)
    assert refmt_res.status == "bit_identical"
    assert refmt_res.bit_identical is True
    assert refmt_res.byte_identical is False


def test_compare_history_files_reports_ulp_sign_zero_and_non_finite(
    tmp_path: pathlib.Path,
) -> None:
    """Value, signed-zero, zero-ref, and non-finite metrics are exact."""
    val_ulp = _flip_lowest_bit(2.0)
    ref_p = _write_mesa_log(
        tmp_path / "ref.data",
        ["model_number", "a", "b", "c", "d"],
        [
            [1.0, 0.0, 0.0, 2.0, 1.0],
            [2.0, 0.0, 0.0, val_ulp, 1.0],
        ],
    )
    run_p = _write_mesa_log(
        tmp_path / "run.data",
        ["model_number", "a", "b", "c", "d"],
        [
            [1.0, -0.0, 0.0, 2.0, 1.0],
            [2.0, 0.0, 1e-12, val_ulp, float("nan")],
        ],
    )
    # Force ref row 1 col c back to 2.0 while run has 1-ULP diff on row 0/1.
    ref_tbl = fhc_loader.load_full_history_file(ref_p)
    run_tbl = fhc_loader.load_full_history_file(run_p)
    ref_vals = list(ref_tbl.column_values)
    ref_vals[3] = np.array([2.0, 2.0], dtype=np.float64)
    ref_tbl = fhc_types.FullHistoryTable(
        header=ref_tbl.header,
        column_names=ref_tbl.column_names,
        column_values=tuple(ref_vals),
        num_rows=ref_tbl.num_rows,
        mesa_version_number=ref_tbl.mesa_version_number,
    )

    res = fhc_diff.compare_history_tables(ref_tbl, run_tbl)
    assert res.status == "diverged"
    assert res.bit_identical is False
    assert res.identical_rows == 0
    assert res.identical_cols == 1  # only model_number matches everywhere
    assert res.differing_columns == ("a", "b", "c", "d")
    assert res.first_diff is not None
    assert res.first_diff.kind == "value"
    assert res.first_diff.row_index == 0
    assert res.first_diff.column == "a"
    assert res.first_diff.ulp_diff == 0
    assert res.first_diff.rel_diff == 0.0
    assert res.max_rel_diff_per_col["a"] == 0.0
    assert res.max_rel_diff_per_col["b"] is None
    assert res.max_ulp_diff_per_col["c"] == 1
    assert math.isinf(res.max_abs_diff_per_col["d"])
    assert res.max_rel_diff_per_col["d"] is None
    assert res.max_ulp_diff_per_col["d"] is None


def test_sparse_vs_dense_alignment_and_exact_row_match(
    tmp_path: pathlib.Path,
) -> None:
    """Default exact_row_match rejects extra/swapped rows; opt-out is subset."""
    ref_p = _write_mesa_log(
        tmp_path / "ref.data",
        ["model_number", "log_L"],
        [[5.0, 1.0], [10.0, 2.0]],
    )
    run_p = _write_mesa_log(
        tmp_path / "run.data",
        ["model_number", "log_L"],
        [[1.0, 0.2], [5.0, 1.0], [6.0, 1.2], [10.0, 2.0]],
    )
    default_res = fhc_case_diff.compare_history_files(ref_p, run_p)
    assert default_res.status == "diverged"
    assert default_res.bit_identical is False
    assert default_res.first_diff is not None
    assert default_res.first_diff.kind == "row_count_mismatch"
    assert fhc_cli.main(["--ref", str(ref_p), "--run", str(run_p)]) == 2

    # Timing-style: 2 ref rows vs 50 run rows fails by default.
    timing_ref = _write_mesa_log(
        tmp_path / "timing_ref.data",
        ["model_number", "x"],
        [[1.0, 1.0], [50.0, 50.0]],
    )
    timing_run = _write_mesa_log(
        tmp_path / "timing_run.data",
        ["model_number", "x"],
        [[float(i), float(i)] for i in range(1, 51)],
    )
    timing_comp = fhc_case_diff.compare_case_runs(
        timing_ref, timing_run, suite="star", case="timing"
    )
    assert timing_comp.status == "diverged"
    assert timing_comp.bit_identical is False

    subset_res = fhc_case_diff.compare_history_files(
        ref_p, run_p, exact_row_match=False
    )
    assert subset_res.status == "subset_identical"
    assert subset_res.bit_identical is False
    assert subset_res.compared_rows == 2
    assert subset_res.identical_rows == 2
    assert (
        fhc_cli.main(
            ["--ref", str(ref_p), "--run", str(run_p), "--no-exact-row-match"]
        )
        == 3
    )

    # Argparse usage errors must exit 1 (never collide with exit code 2).
    with pytest.raises(SystemExit) as exc_info:
        fhc_cli.main(["--unknown-invalid-flag"])
    assert exc_info.value.code == 1

    # Swapped rows (1 <-> 10) must fail under both strict and subset modes.
    swap_ref = _write_mesa_log(
        tmp_path / "swap_ref.data",
        ["model_number", "log_L"],
        [[1.0, 1.0], [10.0, 2.0]],
    )
    swap_run = _write_mesa_log(
        tmp_path / "swap_run.data",
        ["model_number", "log_L"],
        [[10.0, 2.0], [1.0, 1.0]],
    )
    swap_strict = fhc_case_diff.compare_history_files(swap_ref, swap_run)
    assert swap_strict.status == "diverged"
    assert swap_strict.first_diff is not None
    assert swap_strict.first_diff.kind == "row_order_mismatch"
    swap_subset = fhc_case_diff.compare_history_files(
        swap_ref, swap_run, exact_row_match=False
    )
    assert swap_subset.status == "diverged"
    assert swap_subset.first_diff is not None
    assert swap_subset.first_diff.kind == "row_order_mismatch"


def test_identical_and_mismatched_non_finite_values(
    tmp_path: pathlib.Path,
) -> None:
    """Matching NaN/+Inf/-Inf count as equal; mismatched non-finite diverge."""
    ref_eq = _write_mesa_log(
        tmp_path / "nf_ref.data",
        ["model_number", "n", "pinf", "minf"],
        [[1.0, float("nan"), float("inf"), float("-inf")]],
    )
    run_eq = _write_mesa_log(
        tmp_path / "nf_run.data",
        ["model_number", "n", "pinf", "minf"],
        [[1.0, float("nan"), float("inf"), float("-inf")]],
    )
    eq_comp = fhc_case_diff.compare_case_runs(
        ref_eq, run_eq, suite="star", case="nf_eq"
    )
    assert eq_comp.status == "bit_identical"
    assert eq_comp.bit_identical is True
    assert eq_comp.identical_rows == 1
    assert eq_comp.identical_cols == 4
    json.dumps(fhc_types.comparison_to_dict(eq_comp), allow_nan=False)

    run_bad_sign = _write_mesa_log(
        tmp_path / "nf_sign.data",
        ["model_number", "n", "pinf", "minf"],
        [[1.0, float("nan"), float("-inf"), float("-inf")]],
    )
    bad_comp = fhc_case_diff.compare_case_runs(
        ref_eq, run_bad_sign, suite="star", case="nf_diff"
    )
    assert bad_comp.status == "diverged"
    assert bad_comp.first_diff is not None
    assert bad_comp.first_diff.kind == "non_finite"
    assert bad_comp.first_diff.column == "pinf"


def test_row_and_column_mismatch_kinds(tmp_path: pathlib.Path) -> None:
    """Missing/extra rows and columns are diagnosed distinctly."""
    ref_p = _write_mesa_log(
        tmp_path / "ref.data",
        ["model_number", "ref_only", "shared"],
        [[1.0, 10.0, 1.0], [2.0, 20.0, 2.0]],
    )
    run_extra = _write_mesa_log(
        tmp_path / "extra.data",
        ["model_number", "shared", "run_only"],
        [[1.0, 1.0, 9.0], [2.0, 2.0, 9.0], [3.0, 3.0, 9.0]],
    )
    res_extra = fhc_case_diff.compare_history_files(ref_p, run_extra)
    assert res_extra.status == "diverged"
    assert res_extra.columns_only_in_ref == ("ref_only",)
    assert res_extra.columns_only_in_run == ("run_only",)
    assert res_extra.identical_rows == 0
    assert res_extra.first_diff is not None
    assert res_extra.first_diff.kind == "row_count_mismatch"
    res_extra_subset = fhc_case_diff.compare_history_files(
        ref_p, run_extra, exact_row_match=False
    )
    assert res_extra_subset.first_diff is not None
    assert res_extra_subset.first_diff.kind == "extra_run_rows"

    run_short = _write_mesa_log(
        tmp_path / "short.data",
        ["model_number", "ref_only", "shared"],
        [[1.0, 10.0, 1.0]],
    )
    res_short = fhc_case_diff.compare_history_files(ref_p, run_short)
    assert res_short.first_diff is not None
    assert res_short.first_diff.kind == "missing_run_row"


def test_twin_studies_duplicate_model_number_count_check(
    tmp_path: pathlib.Path,
) -> None:
    """Duplicate model_number occurrences must match count on both sides."""
    ref_p = _write_mesa_log(
        tmp_path / "ref.data",
        ["model_number", "star_mass"],
        [[10.0, 1.0], [10.0, 2.0]],
    )
    run_extra = _write_mesa_log(
        tmp_path / "run.data",
        ["model_number", "star_mass"],
        [[10.0, 1.0], [10.0, 2.0], [10.0, 3.0]],
    )
    res = fhc_case_diff.compare_history_files(ref_p, run_extra)
    assert res.status == "diverged"
    assert res.first_diff is not None
    assert res.first_diff.kind == "row_count_mismatch"
    assert res.first_diff.model_number == 10


def test_prefix_only_window_before_sparse_ref_and_mixed_parts(
    tmp_path: pathlib.Path,
) -> None:
    """Short prefix runs before sparse MESA rows do not false-fail exit 2."""
    ref_dir = tmp_path / "ref"
    run_dir = tmp_path / "run"
    _write_mesa_log(
        ref_dir / "binary_history.data",
        ["model_number", "period_days"],
        [[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [10.0, 4.0]],
    )
    _write_mesa_log(
        ref_dir / "LOGS1" / "history.data",
        ["model_number", "star_mass"],
        [[5.0, 10.0], [10.0, 9.9]],
    )
    _write_mesa_log(
        run_dir / "binary_history.data",
        ["model_number", "period_days"],
        [[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]],
    )
    _write_mesa_log(
        run_dir / "LOGS1" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 10.0], [2.0, 10.0], [3.0, 10.0]],
    )

    comp = fhc_case_diff.compare_case_runs(
        ref_dir, run_dir, suite="binary", case="double_bh", prefix_only=True
    )
    assert comp.status == "prefix_identical"
    assert comp.bit_identical is False
    assert comp.prefix_only is True
    assert comp.first_diff is None
    assert comp.parts[1].part == "LOGS1/history.data"
    assert comp.parts[1].status == "no_history"
    assert comp.parts[1].first_diff is not None
    assert comp.parts[1].first_diff.kind == "no_overlap"
    assert (
        fhc_cli.main(
            [
                "--suite",
                "binary",
                "--case",
                "double_bh",
                "--ref",
                str(ref_dir),
                "--run",
                str(run_dir),
                "--prefix-only",
            ]
        )
        == 3
    )

    # Vacuous single-part run before ref_min_model exits 2 (never 0).
    rc = fhc_cli.main(
        [
            "--ref",
            str(ref_dir / "LOGS1" / "history.data"),
            "--run",
            str(run_dir / "LOGS1" / "history.data"),
            "--prefix-only",
        ]
    )
    assert rc == 2

    # Deleting LOGS1 under --prefix-only must fail with exit 2.
    (run_dir / "LOGS1" / "history.data").unlink()
    rc_del = fhc_cli.main(
        [
            "--suite",
            "binary",
            "--case",
            "double_bh",
            "--ref",
            str(ref_dir),
            "--run",
            str(run_dir),
            "--prefix-only",
        ]
    )
    assert rc_del == 2
    del_comp = fhc_case_diff.compare_case_runs(
        ref_dir, run_dir, suite="binary", case="double_bh", prefix_only=True
    )
    assert del_comp.status == "diverged"
    assert del_comp.first_diff is not None
    assert del_comp.first_diff.kind == "missing_run_file"

    # Window starting past MESA's final row still diverges cleanly.
    past_p = _write_mesa_log(
        tmp_path / "past.data",
        ["model_number", "star_mass"],
        [[20.0, 9.0], [21.0, 9.0]],
    )
    past_res = fhc_case_diff.compare_history_files(
        ref_dir / "LOGS1" / "history.data", past_p, prefix_only=True
    )
    assert past_res.status == "diverged"
    assert past_res.first_diff is not None
    assert past_res.first_diff.kind == "no_overlap"


def test_map_history_multipart_v4_stage_logs_and_astero_tracks(
    tmp_path: pathlib.Path,
) -> None:
    """Multi-part, map_history, v4 stage_logs, and astero tracks work."""
    ref_star = tmp_path / "ref_star"
    run_star = tmp_path / "run_star"
    for root in (ref_star, run_star):
        _write_mesa_log(
            root / "LOGS_start" / "history.data",
            ["model_number", "star_mass"],
            [[1.0, 1.0]],
        )
        _write_mesa_log(
            root / "LOGS_end" / "history.data",
            ["model_number", "star_mass"],
            [[2.0, 0.9]],
        )
        _write_mesa_log(
            root / "LOGS_end" / "map_history.data",
            ["model_number", "star_mass"],
            [[3.0, 0.8]],
        )
        _write_mesa_log(
            root / "stage_logs" / "part_01_init" / "history.data",
            ["model_number", "star_mass"],
            [[1.0, 1.0]],
        )
    (ref_star / "case_result.json").write_text(
        json.dumps(
            {
                "history_files": [
                    "LOGS_start/history.data",
                    "LOGS_end/history.data",
                ]
            }
        ),
        encoding="utf-8",
    )
    comp = fhc_case_diff.compare_case_runs(
        ref_star, run_star, suite="star", case="mp"
    )
    assert comp.status == "bit_identical"
    assert comp.bit_identical is True
    assert comp.judged_part == "LOGS_end/history.data"
    assert comp.total_ref_rows == 4
    assert comp.identical_rows == 4
    assert "stage_logs/part_01_init/history.data" in [
        p.part for p in comp.parts
    ]

    # Asymmetric stage_logs fails cleanly as error (exit 1).
    ref_only_sl = tmp_path / "ref_only_sl"
    _write_mesa_log(
        ref_only_sl / "LOGS" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
    )
    _write_mesa_log(
        ref_only_sl / "stage_logs" / "part_01_init" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
    )
    run_no_sl = tmp_path / "run_no_sl"
    _write_mesa_log(
        run_no_sl / "LOGS" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
    )
    asym_comp = fhc_case_diff.compare_case_runs(
        ref_only_sl, run_no_sl, suite="star", case="asym"
    )
    assert asym_comp.status == "error"
    assert asym_comp.first_diff is not None
    assert asym_comp.first_diff.kind == "asymmetric_stage_logs"

    # Extra run history file (plus run-only stage_logs) fails exit 2.
    _write_mesa_log(
        run_no_sl / "LOGS_extra" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
    )
    extra_comp = fhc_case_diff.compare_case_runs(
        run_no_sl,
        run_no_sl,
        suite="star",
        case="extra",
        part_pairs=None,
    )
    assert extra_comp.status == "bit_identical"

    ref_plain = tmp_path / "ref_plain"
    run_extra = tmp_path / "run_extra_files"
    _write_mesa_log(
        ref_plain / "LOGS" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
    )
    _write_mesa_log(
        run_extra / "LOGS" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
    )
    _write_mesa_log(
        run_extra / "LOGS_extra" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
    )
    ex_res = fhc_case_diff.compare_case_runs(
        ref_plain, run_extra, suite="star", case="extra"
    )
    assert ex_res.status == "diverged"
    assert ex_res.extra_run_files == ("LOGS_extra/history.data",)
    assert ex_res.first_diff is not None
    assert ex_res.first_diff.kind == "extra_run_file"

    # Early-stopped prefix_only trace compares reached stage cleanly.
    ref_no_sl = tmp_path / "ref_no_sl"
    _write_mesa_log(
        ref_no_sl / "LOGS_start" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
    )
    _write_mesa_log(
        ref_no_sl / "LOGS_end" / "history.data",
        ["model_number", "star_mass"],
        [[2.0, 0.9]],
    )
    (ref_no_sl / "case_result.json").write_text(
        json.dumps(
            {
                "history_files": [
                    "LOGS_start/history.data",
                    "LOGS_end/history.data",
                ]
            }
        ),
        encoding="utf-8",
    )
    early_run = tmp_path / "early_run"
    _write_mesa_log(
        early_run / "LOGS_start" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
    )
    early_comp = fhc_case_diff.compare_case_runs(
        ref_no_sl, early_run, suite="star", case="mp", prefix_only=True
    )
    assert early_comp.status == "prefix_identical"
    assert early_comp.bit_identical is False
    assert len(early_comp.parts) == 1

    # Astero with v4 full-column ref/tracks/track_0001.data.
    ref_ast = tmp_path / "ref_ast"
    run_ast = tmp_path / "run_ast"
    _write_mesa_log(
        ref_ast / "LOGS" / "history.data",
        ["model_number", "delta_nu", "delta_nu"],
        [[1.0, 100.0, 101.0]],
    )
    _write_mesa_log(
        ref_ast / "tracks" / "track_0001.data",
        ["model_number", "delta_nu"],
        [[1.0, 100.0]],
    )
    _write_mesa_log(
        run_ast / "LOGS" / "history.data",
        ["model_number", "delta_nu", "delta_nu"],
        [[1.0, 100.0, 101.0]],
    )
    _write_mesa_log(
        run_ast / "sample_0001_history.data",
        ["model_number", "delta_nu"],
        [[1.0, 100.0]],
    )
    ast_comp = fhc_case_diff.compare_case_runs(
        ref_ast, run_ast, suite="astero", case="grid"
    )
    assert ast_comp.status == "bit_identical"
    assert [p.part for p in ast_comp.parts] == [
        "LOGS/history.data",
        "track_0001",
    ]
    assert ast_comp.parts[1].reference_kind == "full"

    # --no-astero-tracks must NEVER emit bit_identical; emits subset (exit 3).
    no_trk = fhc_case_diff.compare_case_runs(
        ref_ast,
        run_ast,
        suite="astero",
        case="grid",
        include_astero_tracks=False,
    )
    assert no_trk.status == "subset_identical"
    assert no_trk.bit_identical is False
    assert no_trk.include_astero_tracks is False
    assert (
        fhc_cli.main(
            [
                "--suite",
                "astero",
                "--case",
                "grid",
                "--ref",
                str(ref_ast),
                "--run",
                str(run_ast),
                "--no-astero-tracks",
            ]
        )
        == 3
    )
    no_trk_json = json.dumps(
        fhc_types.comparison_to_dict(no_trk), allow_nan=False
    )
    assert fhc_types.comparison_from_dict(json.loads(no_trk_json)) == no_trk
    assert "include_astero_tracks=False" in fhc_report.format_report(no_trk)


def test_header_scalar_bit_identity_and_ignored_metadata(
    tmp_path: pathlib.Path,
) -> None:
    """Physics/version header scalars require 0-ULP; metadata ignored."""
    base_hdr = {
        "version_number": '"r26.4.1"',
        "compiler": '"gfortran"',
        "build": '"15.2.0"',
        "MESA_SDK_version": '"x86_64-linux-26.6.1"',
        "math_backend": '"CRMATH"',
        "date": '"20261115"',
        "burn_min1": "50.0",
        "msun": "1.9884098706980504e+33",
    }
    prov_hdr = {
        **base_hdr,
        "compiler": '"rustc"',
        "build": '"spyres"',
        "MESA_SDK_version": '"spyres-0.1"',
        "math_backend": '"strict"',
        "date": '"20260401"',
    }
    ref_p = _write_mesa_log(
        tmp_path / "hdr_ref" / "LOGS" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
        header_fields=base_hdr,
    )
    run_prov = _write_mesa_log(
        tmp_path / "hdr_prov" / "LOGS" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
        header_fields=prov_hdr,
    )
    prov_comp = fhc_case_diff.compare_case_runs(
        ref_p.parent.parent,
        run_prov.parent.parent,
        suite="star",
        case="hdr_ok",
    )
    assert prov_comp.status == "bit_identical"
    assert prov_comp.bit_identical is True
    assert not prov_comp.header_diffs
    assert fhc_cli.main(["--ref", str(ref_p), "--run", str(run_prov)]) == 0
    assert (
        fhc_cli.main(
            ["--ref", str(ref_p), "--run", str(run_prov), "--strict-headers"]
        )
        == 2
    )

    for key, bad_val in (
        ("msun", "1.9884098706980506e+33"),
        ("burn_min1", "51.0"),
        ("version_number", '"r26.4.0"'),
    ):
        bad_dir = tmp_path / f"hdr_bad_{key}"
        _write_mesa_log(
            bad_dir / "LOGS" / "history.data",
            ["model_number", "star_mass"],
            [[1.0, 1.0]],
            header_fields={**prov_hdr, key: bad_val},
        )
        res = fhc_case_diff.compare_case_runs(
            ref_p.parent.parent, bad_dir, suite="star", case=f"bad_{key}"
        )
        assert res.status == "diverged"
        assert res.bit_identical is False
        assert len(res.header_diffs) == 1
        assert res.header_diffs[0].key == key
        assert res.first_diff is not None
        assert res.first_diff.kind == "header_mismatch"
        assert (
            fhc_cli.main(
                [
                    "--ref",
                    str(ref_p),
                    "--run",
                    str(bad_dir / "LOGS" / "history.data"),
                ]
            )
            == 2
        )
        raw_j = json.dumps(fhc_types.comparison_to_dict(res), allow_nan=False)
        assert fhc_types.comparison_from_dict(json.loads(raw_j)) == res
        assert "header_diff:" in fhc_report.format_report(res)

    miss_dir = tmp_path / "hdr_missing_key"
    less_hdr = {k: v for k, v in prov_hdr.items() if k != "msun"}
    _write_mesa_log(
        miss_dir / "LOGS" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
        header_fields=less_hdr,
    )
    miss_res = fhc_case_diff.compare_case_runs(
        ref_p.parent.parent, miss_dir, suite="star", case="hdr_miss"
    )
    assert miss_res.status == "diverged"
    assert miss_res.header_diffs[0].kind == "missing_in_run"
    assert miss_res.header_diffs[0].key == "msun"


def test_no_history_artifact_case_and_json_roundtrip_and_cli(
    tmp_path: pathlib.Path,
) -> None:
    """Zero-step artifacts exit 2; extra files diverge; JSON round-trips."""
    ref_dir = tmp_path / "ref_empty"
    run_dir = tmp_path / "run_empty"
    ref_dir.mkdir()
    run_dir.mkdir()
    (ref_dir / "case_result.json").write_text(
        json.dumps({"history_files": []}), encoding="utf-8"
    )
    empty_comp = fhc_case_diff.compare_case_runs(
        ref_dir, run_dir, suite="star", case="rsp_check_2nd_crossing"
    )
    assert empty_comp.status == "no_history"
    assert empty_comp.bit_identical is False
    assert empty_comp.judged_part is None
    assert "no_history" in fhc_report.format_report(empty_comp)
    assert fhc_cli.main(["--ref", str(ref_dir), "--run", str(run_dir)]) == 2

    # Run writes history where reference had none -> diverged, exit 2.
    run_nonempty = tmp_path / "run_nonempty"
    _write_mesa_log(
        run_nonempty / "LOGS" / "history.data",
        ["model_number", "x"],
        [[1.0, 1.0]],
    )
    unexp_comp = fhc_case_diff.compare_case_runs(
        ref_dir, run_nonempty, suite="star", case="rsp_check_2nd_crossing"
    )
    assert unexp_comp.status == "diverged"
    assert unexp_comp.extra_run_files == ("LOGS/history.data",)
    assert unexp_comp.first_diff is not None
    assert unexp_comp.first_diff.kind == "extra_run_file"
    assert (
        fhc_cli.main(["--ref", str(ref_dir), "--run", str(run_nonempty)]) == 2
    )

    # JSON round-trip with NaN / Inf and CLI exit codes + --batch-dir.
    ref_f = _write_mesa_log(
        tmp_path / "batch_ref" / "history.data",
        ["model_number", "x"],
        [[1.0, 1.0], [2.0, 2.0]],
    )
    run_f = _write_mesa_log(
        tmp_path / "batch_run" / "history.data",
        ["model_number", "x"],
        [[1.0, 1.0], [2.0, float("nan")]],
    )
    div_comp = fhc_case_diff.compare_case_runs(
        ref_f, run_f, suite="star", case="nan_case"
    )
    raw_json = json.dumps(
        fhc_types.comparison_to_dict(div_comp), allow_nan=False
    )
    restored = fhc_types.comparison_from_dict(json.loads(raw_json))
    assert restored.status == "diverged"
    assert restored.prefix_only is False
    assert restored.exact_row_match is True
    assert restored.first_diff is not None
    assert restored.first_diff.kind == "non_finite"
    assert isinstance(restored.first_diff.run_value, float)
    assert math.isnan(restored.first_diff.run_value)
    assert math.isinf(restored.max_abs_diff_per_col["x"])
    rep = fhc_report.format_report(div_comp)
    assert "exact_row_match=True" in rep
    assert "top differing columns" in rep

    run_inf = _write_mesa_log(
        tmp_path / "batch_inf" / "history.data",
        ["model_number", "x"],
        [[1.0, 1.0], [2.0, float("inf")]],
    )
    inf_comp = fhc_case_diff.compare_case_runs(
        ref_f, run_inf, suite="star", case="inf"
    )
    inf_json = json.dumps(
        fhc_types.comparison_to_dict(inf_comp), allow_nan=False
    )
    assert fhc_types.comparison_from_dict(json.loads(inf_json)) == inf_comp

    out_json = tmp_path / "out.json"
    rc_div = fhc_cli.main(
        [
            "--ref",
            str(ref_f),
            "--run",
            str(run_f),
            "--json-out",
            str(out_json),
        ]
    )
    assert rc_div == 2
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["status"] == "diverged"
    assert loaded["prefix_only"] is False
    assert loaded["exact_row_match"] is True

    rc_err = fhc_cli.main(["--ref", str(ref_f)])
    assert rc_err == 1


def _write_mesa_log_with_header(
    path: pathlib.Path,
    hdr_keys: list[str],
    hdr_vals: list[str],
    col_names: list[str],
    rows: list[list[float]],
) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h_idxs = " ".join(f"{i:24d}" for i in range(1, len(hdr_keys) + 1))
    h_names = " ".join(f"{k:>24s}" for k in hdr_keys)
    h_vals = " ".join(f"{v:>24s}" for v in hdr_vals)
    c_idxs = " ".join(f"{i:24d}" for i in range(1, len(col_names) + 1))
    c_names = " ".join(f"{c:>24s}" for c in col_names)
    lines = [h_idxs, h_names, h_vals, "", c_idxs, c_names]
    for row in rows:
        lines.append(" ".join(f"{val:24.16e}" for val in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_full_run_history_and_compare_detects_map_history_header_diff(
    tmp_path: pathlib.Path,
) -> None:
    """Joined map_history.data header scalars are compared strictly."""
    ref_hist = _write_mesa_log_with_header(
        tmp_path / "ref" / "LOGS" / "history.data",
        ["version_number", "initial_mass"],
        ['"r26.4.1"', "1.0000000000000000E+00"],
        ["model_number", "star_age"],
        [[1.0, 0.0], [2.0, 1.0e5]],
    )
    _write_mesa_log_with_header(
        tmp_path / "ref" / "LOGS" / "map_history.data",
        ["version_number", "initial_mass"],
        ['"r26.4.1"', "1.0000000000000000E+00"],
        ["model_number", "star_age"],
        [[3.0, 2.0e5], [4.0, 3.0e5]],
    )
    run_hist = _write_mesa_log_with_header(
        tmp_path / "run" / "LOGS" / "history.data",
        ["version_number", "initial_mass"],
        ['"r26.4.1"', "1.0000000000000000E+00"],
        ["model_number", "star_age"],
        [[1.0, 0.0], [2.0, 1.0e5]],
    )
    _write_mesa_log_with_header(
        tmp_path / "run" / "LOGS" / "map_history.data",
        ["version_number", "initial_mass"],
        ['"r26.4.1"', "1.5000000000000000E+00"],
        ["model_number", "star_age"],
        [[3.0, 2.0e5], [4.0, 3.0e5]],
    )

    loaded_ref = fhc_loader.load_full_run_history(ref_hist)
    assert (
        dict(loaded_ref.extra_headers)["map_history.data"]["initial_mass"]
        == 1.0
    )
    cmp_res = fhc_case_diff.compare_history_files(ref_hist, run_hist)
    assert cmp_res.status == "diverged"
    assert cmp_res.bit_identical is False
    assert cmp_res.first_diff is not None
    assert cmp_res.first_diff.kind == "header_mismatch"
    assert cmp_res.first_diff.column == "map_history.data:initial_mass"
    assert cmp_res.first_diff.ref_value == 1.0
    assert cmp_res.first_diff.run_value == 1.5
    assert any(
        d.key == "map_history.data:initial_mass" for d in cmp_res.header_diffs
    )


def test_cli_batch_dir_summarizes_and_writes_json(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch CLI evaluates cases, counts missing run dirs as errors."""
    cache_root = tmp_path / "mesa_cache"
    runs_root = cache_root / "runs" / "star"
    work_root = tmp_path / "work"

    _write_mesa_log(
        runs_root / "make_zams" / "LOGS" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0], [2.0, 1.0]],
    )
    _write_mesa_log(
        work_root / "star" / "make_zams" / "LOGS" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0], [2.0, 1.0]],
    )
    _write_mesa_log(
        runs_root / "timing" / "LOGS" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 2.0]],
    )
    _write_mesa_log(
        work_root / "star" / "timing" / "LOGS" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 2.5]],
    )

    monkeypatch.setattr(fetch, "resolve_mesa_histories_dir", lambda: cache_root)
    out_json = tmp_path / "batch.json"
    rc = fhc_cli.main(
        [
            "--batch-dir",
            str(work_root),
            "--cases",
            "star/make_zams",
            "star/timing",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 2
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["summary"] == {
        "total": 2,
        "bit_identical": 1,
        "prefix_identical": 0,
        "subset_identical": 0,
        "diverged": 1,
        "error": 0,
        "no_history": 0,
    }
    assert [c["case"] for c in data["cases"]] == ["make_zams", "timing"]

    # Missing run dir inside --batch-dir must be recorded as an error (exit 1).
    err_json = tmp_path / "batch_err.json"
    rc_miss = fhc_cli.main(
        [
            "--batch-dir",
            str(work_root),
            "--cases",
            "star/make_zams",
            "star/make_env",
            "--json-out",
            str(err_json),
        ]
    )
    assert rc_miss == 1
    err_data = json.loads(err_json.read_text(encoding="utf-8"))
    assert err_data["summary"]["error"] == 1
    assert {c["case"]: c["status"] for c in err_data["cases"]} == {
        "make_env": "error",
        "make_zams": "bit_identical",
    }

    # Batch exit precedence: partial-identical exits 3, diverged > 3, error > 2.
    assert (
        fhc_cli.main(
            [
                "--batch-dir",
                str(work_root),
                "--cases",
                "star/make_zams",
                "--no-exact-row-match",
            ]
        )
        == 3
    )
    assert (
        fhc_cli.main(
            [
                "--batch-dir",
                str(work_root),
                "--cases",
                "star/make_zams",
                "star/timing",
                "--no-exact-row-match",
            ]
        )
        == 2
    )


@pytest.mark.parametrize(
    ("suite", "case", "expected_status"),
    [
        ("star", "ppisn", "bit_identical"),
        ("star", "twin_studies", "bit_identical"),
        ("star", "rsp_Delta_Scuti", "bit_identical"),
        ("star", "rsp_check_2nd_crossing", "no_history"),
        ("binary", "double_bh", "bit_identical"),
        ("astero", "fast_from_file", "bit_identical"),
    ],
)
def test_self_comparison_against_cached_mesa_26_4_1_runs(
    suite: str,
    case: str,
    expected_status: str,
    tmp_path: pathlib.Path,
) -> None:
    """Self-compare cached MESA 26.4.1 fixtures for lossless parsing."""
    try:
        hist_dir = fetch.resolve_mesa_histories_dir()
    except FileNotFoundError:
        hist_dir = pathlib.Path("missing_mesa_histories")
    runs_dir = hist_dir / "runs" / suite / case
    sentinel = runs_dir / "case_result.json"
    if not gap_markers.require_upstream_file(
        sentinel, label=f"mesa-histories {suite}/{case}"
    ):
        return
    tracks_dir: pathlib.Path | None = None
    run_target = runs_dir
    if suite == "astero":
        cand_tracks = runs_dir / "tracks"
        if not gap_markers.require_upstream_file(
            cand_tracks / "track_0001.data",
            label=f"mesa-histories v4 {suite}/{case} tracks",
        ):
            return
        run_copy = tmp_path / "ast_run"
        run_copy.mkdir(parents=True)
        (run_copy / "LOGS").mkdir()
        (run_copy / "LOGS" / "history.data").write_bytes(
            (runs_dir / "LOGS" / "history.data").read_bytes()
        )
        for tp in sorted(cand_tracks.glob("track_*.data")):
            idx = tp.stem.split("_", 1)[1]
            (run_copy / f"sample_{idx}_history.data").write_bytes(
                tp.read_bytes()
            )
        run_target = run_copy

    comp = fhc_case_diff.compare_case_runs(
        runs_dir,
        run_target,
        suite=suite,
        case=case,
        astero_tracks_dir=tracks_dir,
        include_astero_tracks=True,
    )
    assert comp.status == expected_status
    if expected_status == "bit_identical":
        assert comp.bit_identical is True
        assert comp.byte_identical is True
        assert comp.identical_rows == comp.total_ref_rows > 0
        assert comp.identical_cols == comp.total_ref_cols > 0
    else:
        assert comp.bit_identical is False
        assert not comp.parts
        assert (
            fhc_cli.main(
                [
                    "--suite",
                    suite,
                    "--case",
                    case,
                    "--ref",
                    str(runs_dir),
                    "--run",
                    str(run_target),
                ]
            )
            == 2
        )


def _sample_part(
    *,
    bit_identical: bool = True,
    columns_only_in_ref: tuple[str, ...] = (),
    differing_columns: tuple[str, ...] = (),
    header_diffs: tuple[fhc_types.HeaderDiff, ...] = (),
    error: str = "",
) -> fhc_types.PartComparison:
    """Build a synthetic ``PartComparison`` fixture for slim-codec tests."""
    cols = ("model_number", "log_L", "log_Teff")
    abs_map = {c: (1.0e-5 if c in differing_columns else 0.0) for c in cols}
    rel_map: dict[str, float | None] = {
        c: (1.0e-5 if c in differing_columns else 0.0) for c in cols
    }
    ulp_map: dict[str, int | None] = {
        c: (16 if c in differing_columns else 0) for c in cols
    }
    return fhc_types.PartComparison(
        part="LOGS/history.data",
        ref_path="LOGS/history.data",
        run_path="LOGS/history.data",
        reference_kind="full",
        status="bit_identical" if bit_identical else "diverged",
        bit_identical=bit_identical,
        byte_identical=bit_identical,
        ref_rows=4,
        run_rows=4,
        compared_rows=4,
        identical_rows=4 if bit_identical else 3,
        ref_columns=cols,
        run_columns=cols,
        columns_only_in_ref=columns_only_in_ref,
        columns_only_in_run=(),
        shared_cols=len(cols),
        identical_cols=len(cols) - len(differing_columns),
        first_diff=None,
        max_abs_diff_per_col=abs_map,
        max_rel_diff_per_col=rel_map,
        max_ulp_diff_per_col=ulp_map,
        differing_columns=differing_columns,
        error=error,
        header_diffs=header_diffs,
    )


def _wrap_full_from_part(
    part: fhc_types.PartComparison,
    *,
    extra_run_files: tuple[str, ...] = (),
) -> fhc_types.FullHistoryComparison:
    """Wrap one ``PartComparison`` into a ``FullHistoryComparison``."""
    return fhc_types.FullHistoryComparison(
        suite="star",
        case="demo",
        status=part.status,
        bit_identical=part.bit_identical,
        byte_identical=part.byte_identical,
        judged_part=part.part,
        identical_rows=part.identical_rows,
        total_ref_rows=part.ref_rows,
        total_run_rows=part.run_rows,
        compared_rows=part.compared_rows,
        identical_cols=part.identical_cols,
        total_ref_cols=part.total_ref_cols,
        total_run_cols=part.total_run_cols,
        columns_only_in_ref=part.columns_only_in_ref,
        columns_only_in_run=part.columns_only_in_run,
        first_diff=part.first_diff,
        max_abs_diff_per_col=dict(part.max_abs_diff_per_col),
        max_rel_diff_per_col=dict(part.max_rel_diff_per_col),
        max_ulp_diff_per_col=dict(part.max_ulp_diff_per_col),
        differing_columns=part.differing_columns,
        parts=(part,),
        error=part.error,
        extra_run_files=extra_run_files,
        header_diffs=part.header_diffs,
    )


def test_part_comparison_total_col_counts_survive_slim_round_trip() -> None:
    """Slimmed parts preserve total column counts across JSON round-trip."""
    part = _sample_part(bit_identical=True)
    full = _wrap_full_from_part(part)

    raw_part = fhc_types.part_comparison_to_dict(part, slim_bit_identical=True)
    for omitted in (
        "ref_columns",
        "run_columns",
        "columns_only_in_ref",
        "columns_only_in_run",
        "header_diffs",
        "max_abs_diff_per_col",
        "max_rel_diff_per_col",
        "max_ulp_diff_per_col",
        "differing_columns",
        "ignored_header_keys",
        "error",
    ):
        assert omitted not in raw_part
    assert raw_part["total_ref_cols"] == 3
    assert raw_part["total_run_cols"] == 3

    restored_part = fhc_types.part_comparison_from_dict(raw_part)
    assert restored_part.ref_columns == ()
    assert restored_part.run_columns == ()
    assert restored_part.total_ref_cols == 3
    assert restored_part.total_run_cols == 3
    assert restored_part.ignored_header_keys == tuple(
        sorted(fhc_types.DEFAULT_IGNORED_HEADER_KEYS)
    )

    raw_full = fhc_types.comparison_to_dict(full, slim_bit_identical=True)
    assert "max_abs_diff_per_col" not in raw_full
    assert "ignored_header_keys" not in raw_full
    restored_full = fhc_types.comparison_from_dict(raw_full)
    assert restored_full.total_ref_cols == 3
    assert restored_full.total_run_cols == 3
    assert restored_full.parts[0].total_ref_cols == 3
    assert restored_full.parts[0].total_run_cols == 3
    assert "cols=3/3 (run=3)" in fhc_report.format_report(restored_full)


def test_slim_bit_identical_preserves_non_qualifying_cases_byte_for_byte() -> (
    None
):
    """Non-bit-identical or diagnostic cases stay byte-for-byte identical."""
    hdr = fhc_types.HeaderDiff(
        part="LOGS/history.data",
        key="version_number",
        kind="value",
        ref_value="26.4.1",
        run_value="26.4.0",
    )
    non_qualifying = [
        _wrap_full_from_part(
            _sample_part(bit_identical=False, differing_columns=("log_L",))
        ),
        _wrap_full_from_part(
            _sample_part(
                bit_identical=True, columns_only_in_ref=("missing_col",)
            )
        ),
        _wrap_full_from_part(
            _sample_part(bit_identical=True, differing_columns=("log_L",))
        ),
        _wrap_full_from_part(
            _sample_part(bit_identical=True, header_diffs=(hdr,))
        ),
        _wrap_full_from_part(_sample_part(bit_identical=True, error="boom")),
        _wrap_full_from_part(
            _sample_part(bit_identical=True),
            extra_run_files=("LOGS/unexpected.data",),
        ),
    ]
    for fc in non_qualifying:
        full_json = json.dumps(
            fhc_types.comparison_to_dict(fc), allow_nan=False
        )
        slim_json = json.dumps(
            fhc_types.comparison_to_dict(fc, slim_bit_identical=True),
            allow_nan=False,
        )
        assert slim_json == full_json
        for part in fc.parts:
            assert json.dumps(
                fhc_types.part_comparison_to_dict(
                    part, slim_bit_identical=not bool(fc.extra_run_files)
                ),
                allow_nan=False,
            ) == json.dumps(
                fhc_types.part_comparison_to_dict(part), allow_nan=False
            ) or bool(fc.extra_run_files)
