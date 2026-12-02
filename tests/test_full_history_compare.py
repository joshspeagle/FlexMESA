# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for ``flexmesa.testing.full_history_compare``."""

from __future__ import annotations

import json
import math
import pathlib
import struct

import numpy as np
import pytest

import flexmesa.testing.full_history_compare as fhc
from flexmesa.data import fetch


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


def _has_cached_mesa_runs() -> bool:
    """Return True when the local MESA 26.4.1 ``runs/`` cache exists."""
    try:
        runs_dir = fetch.resolve_mesa_histories_dir() / "runs"
    except FileNotFoundError:
        return False
    return (runs_dir / "star" / "ppisn" / "LOGS" / "history.data").is_file()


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
    tbl = fhc.load_full_history_file(path)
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
    tbl = fhc.load_full_history_file(tsv_path)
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

    same_res = fhc.compare_history_files(ref_p, run_same)
    assert same_res.status == "bit_identical"
    assert same_res.bit_identical is True
    assert same_res.byte_identical is True
    assert same_res.identical_rows == 2
    assert same_res.identical_cols == 2
    assert same_res.first_diff is None

    refmt_res = fhc.compare_history_files(ref_p, run_refmt)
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
    ref_tbl = fhc.load_full_history_file(ref_p)
    run_tbl = fhc.load_full_history_file(run_p)
    ref_vals = list(ref_tbl.column_values)
    ref_vals[3] = np.array([2.0, 2.0], dtype=np.float64)
    ref_tbl = fhc.FullHistoryTable(
        header=ref_tbl.header,
        column_names=ref_tbl.column_names,
        column_values=tuple(ref_vals),
        num_rows=ref_tbl.num_rows,
        mesa_version_number=ref_tbl.mesa_version_number,
    )

    res = fhc.compare_history_tables(ref_tbl, run_tbl)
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
    """Dense interval=1 runs align to sparse MESA rows unless exact match."""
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
    default_res = fhc.compare_history_files(ref_p, run_p)
    assert default_res.status == "bit_identical"
    assert default_res.compared_rows == 2
    assert default_res.identical_rows == 2

    strict_res = fhc.compare_history_files(ref_p, run_p, exact_row_match=True)
    assert strict_res.status == "diverged"
    assert strict_res.first_diff is not None
    assert strict_res.first_diff.kind == "row_count_mismatch"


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
    res_extra = fhc.compare_history_files(ref_p, run_extra)
    assert res_extra.status == "diverged"
    assert res_extra.columns_only_in_ref == ("ref_only",)
    assert res_extra.columns_only_in_run == ("run_only",)
    assert res_extra.identical_rows == 0
    assert res_extra.first_diff is not None
    assert res_extra.first_diff.kind == "extra_run_rows"

    run_short = _write_mesa_log(
        tmp_path / "short.data",
        ["model_number", "ref_only", "shared"],
        [[1.0, 10.0, 1.0]],
    )
    res_short = fhc.compare_history_files(ref_p, run_short)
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
    res = fhc.compare_history_files(ref_p, run_extra)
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

    comp = fhc.compare_case_runs(
        ref_dir, run_dir, suite="binary", case="double_bh", prefix_only=True
    )
    assert comp.status == "bit_identical"
    assert comp.bit_identical is True
    assert comp.first_diff is None
    assert comp.parts[1].part == "LOGS1/history.data"
    assert comp.parts[1].status == "no_history"
    assert comp.parts[1].first_diff is not None
    assert comp.parts[1].first_diff.kind == "no_overlap"

    # Single-part case stopping before ref_min_model yields no_history, exit 0.
    rc = fhc.main(
        [
            "--ref",
            str(ref_dir / "LOGS1" / "history.data"),
            "--run",
            str(run_dir / "LOGS1" / "history.data"),
            "--prefix-only",
        ]
    )
    assert rc == 0

    # Window starting past MESA's final row still diverges cleanly.
    past_p = _write_mesa_log(
        tmp_path / "past.data",
        ["model_number", "star_mass"],
        [[20.0, 9.0], [21.0, 9.0]],
    )
    past_res = fhc.compare_history_files(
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
    comp = fhc.compare_case_runs(ref_star, run_star, suite="star", case="mp")
    assert comp.status == "bit_identical"
    assert comp.bit_identical is True
    assert comp.judged_part == "LOGS_end/history.data"
    assert comp.total_ref_rows == 4
    assert comp.identical_rows == 4
    assert "stage_logs/part_01_init/history.data" in [
        p.part for p in comp.parts
    ]

    # Early-stopped prefix_only trace ignores unreached LOGS_end cleanly.
    early_run = tmp_path / "early_run"
    _write_mesa_log(
        early_run / "LOGS_start" / "history.data",
        ["model_number", "star_mass"],
        [[1.0, 1.0]],
    )
    early_comp = fhc.compare_case_runs(
        ref_star, early_run, suite="star", case="mp", prefix_only=True
    )
    assert early_comp.status == "bit_identical"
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
    ast_comp = fhc.compare_case_runs(
        ref_ast, run_ast, suite="astero", case="grid"
    )
    assert ast_comp.status == "bit_identical"
    assert [p.part for p in ast_comp.parts] == [
        "LOGS/history.data",
        "track_0001",
    ]
    assert ast_comp.parts[1].reference_kind == "full"


def test_no_history_artifact_case_and_json_roundtrip_and_cli(
    tmp_path: pathlib.Path,
) -> None:
    """Zero-step artifacts yield no_history and JSON round-trips strictly."""
    ref_dir = tmp_path / "ref_empty"
    run_dir = tmp_path / "run_empty"
    ref_dir.mkdir()
    run_dir.mkdir()
    (ref_dir / "case_result.json").write_text(
        json.dumps({"history_files": []}), encoding="utf-8"
    )
    empty_comp = fhc.compare_case_runs(
        ref_dir, run_dir, suite="star", case="rsp_check_2nd_crossing"
    )
    assert empty_comp.status == "no_history"
    assert empty_comp.bit_identical is False
    assert empty_comp.judged_part is None
    assert "no_history" in fhc.format_report(empty_comp)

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
    div_comp = fhc.compare_case_runs(
        ref_f, run_f, suite="star", case="nan_case"
    )
    raw_json = json.dumps(fhc.comparison_to_dict(div_comp), allow_nan=False)
    restored = fhc.comparison_from_dict(json.loads(raw_json))
    assert restored.status == "diverged"
    assert restored.first_diff is not None
    assert restored.first_diff.kind == "non_finite"
    assert isinstance(restored.first_diff.run_value, float)
    assert math.isnan(restored.first_diff.run_value)
    assert math.isinf(restored.max_abs_diff_per_col["x"])
    assert "top differing columns" in fhc.format_report(div_comp)

    run_inf = _write_mesa_log(
        tmp_path / "batch_inf" / "history.data",
        ["model_number", "x"],
        [[1.0, 1.0], [2.0, float("inf")]],
    )
    inf_comp = fhc.compare_case_runs(ref_f, run_inf, suite="star", case="inf")
    inf_json = json.dumps(fhc.comparison_to_dict(inf_comp), allow_nan=False)
    assert fhc.comparison_from_dict(json.loads(inf_json)) == inf_comp

    out_json = tmp_path / "out.json"
    rc_div = fhc.main(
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

    rc_err = fhc.main(["--ref", str(ref_f)])
    assert rc_err == 1


def test_cli_batch_dir_summarizes_and_writes_json(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch CLI mode evaluates selected manifest cases and writes JSON."""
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
    rc = fhc.main(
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
        "diverged": 1,
        "error": 0,
        "no_history": 0,
    }
    assert [c["case"] for c in data["cases"]] == ["make_zams", "timing"]


@pytest.mark.skipif(
    not _has_cached_mesa_runs(),
    reason="cached mesa_histories runs/ directory not available",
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
    runs_dir = fetch.resolve_mesa_histories_dir() / "runs" / suite / case
    tracks_dir: pathlib.Path | None = None
    run_target = runs_dir
    if suite == "astero":
        cand_tracks = fetch.resolve_mesa_astero_tracks_dir() / "astero" / case
        if cand_tracks.is_dir():
            tracks_dir = cand_tracks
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

    comp = fhc.compare_case_runs(
        runs_dir,
        run_target,
        suite=suite,
        case=case,
        astero_tracks_dir=tracks_dir,
        include_astero_tracks=(tracks_dir is not None),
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
