# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of upstream's photo-restart check and SPYRES's status for it."""

from __future__ import annotations

import os
import pathlib

import pytest

from spyres.testing.harness import _case_verdict, _verdict_types
from spyres.testing.harness import case_manifest as cm
from spyres.testing.harness import photo_restart as pr
from spyres.testing.harness.cli import harness as cli_harness

_DO1 = """\
# Slow cases
do_one ppisn "Successful test: evolved 100 days" "final.mod" x150
do_one 1M_pre_ms_to_wd "stop because log_L <= limit" "final.mod" auto
do_one 1.4M_ms_op_mono "successfully used OP_mono opacities" skip skip
#do_one commented_out "x" "final.mod" auto
do_one no_photo "test string"
"""


def test_do1_lines_give_each_case_its_final_model_and_restart_photo() -> None:
    got = pr.parse_do1_test_source(_DO1)
    assert set(got) == {
        "ppisn",
        "1M_pre_ms_to_wd",
        "1.4M_ms_op_mono",
        "no_photo",
    }
    assert got["ppisn"] == pr.RestartDirective("ppisn", "final.mod", "x150")
    assert got["1M_pre_ms_to_wd"].photo == "auto"
    assert got["1M_pre_ms_to_wd"].restarts
    assert not got["1.4M_ms_op_mono"].restarts
    assert got["no_photo"].photo == ""
    assert not got["no_photo"].restarts


def _write_photos(d: pathlib.Path, names: list[str]) -> None:
    """Write ``names`` oldest first, one second apart in modification time."""
    d.mkdir()
    for idx, name in enumerate(names):
        p = d / name
        p.write_bytes(b"photo")
        os.utime(p, ns=(10**9 * (100 + idx),) * 2)


def test_auto_photo_is_the_third_newest_by_modification_time(
    tmp_path: pathlib.Path,
) -> None:
    _write_photos(tmp_path / "photos", ["x100", "x050", "x150", "x200"])
    assert pr.antepenultimate_photo(tmp_path / "photos") == "x050"


def test_auto_photo_with_fewer_than_three_files_is_the_oldest(
    tmp_path: pathlib.Path,
) -> None:
    _write_photos(tmp_path / "photos", ["x100", "x200"])
    assert pr.antepenultimate_photo(tmp_path / "photos") == "x100"
    assert pr.antepenultimate_photo(tmp_path / "missing") is None


def test_binary_auto_photo_reads_b_files_and_drops_the_prefix(
    tmp_path: pathlib.Path,
) -> None:
    _write_photos(
        tmp_path / "photos",
        ["b_x100", "1_x100", "b_x150", "b_x200", "b_x250", "1_x250"],
    )
    assert pr.antepenultimate_photo(tmp_path / "photos", binary=True) == "x150"


def _history(path: pathlib.Path, models: list[int], tag: str = "") -> None:
    header = [
        "  1  2",
        "  version_number  compile",
        '  "r26.4.1"  "x"',
        "",
        "  1  2",
        "  model_number  star_age",
    ]
    rows = [f"  {m}  {m * 1.5}{tag if m == models[-1] else ''}" for m in models]
    path.write_text("\n".join(header + rows) + "\n", encoding="utf-8")


def _runs(tmp_path: pathlib.Path) -> tuple[pathlib.Path, ...]:
    full_mod, re_mod = tmp_path / "full.mod", tmp_path / "re.mod"
    full_mod.write_bytes(b"model")
    re_mod.write_bytes(b"model")
    full_h, re_h = tmp_path / "full.data", tmp_path / "re.data"
    _history(full_h, [1, 2, 3, 4, 5])
    _history(re_h, [4, 5])
    return full_mod, re_mod, full_h, re_h


def test_restart_matching_model_and_rows_after_the_photo_passes(
    tmp_path: pathlib.Path,
) -> None:
    full_mod, re_mod, full_h, re_h = _runs(tmp_path)
    assert pr.compare_restart(full_mod, re_mod, full_h, re_h, 3).status == (
        "pass"
    )


def test_restart_with_a_different_final_model_byte_fails(
    tmp_path: pathlib.Path,
) -> None:
    full_mod, re_mod, full_h, re_h = _runs(tmp_path)
    re_mod.write_bytes(b"modeL")
    got = pr.compare_restart(full_mod, re_mod, full_h, re_h, 3)
    assert got.status == "fail"
    assert "final model" in got.reason


def test_restart_with_a_different_history_row_fails(
    tmp_path: pathlib.Path,
) -> None:
    full_mod, re_mod, full_h, re_h = _runs(tmp_path)
    _history(re_h, [4, 5], tag="1")
    got = pr.compare_restart(full_mod, re_mod, full_h, re_h, 3)
    assert got.status == "fail"
    assert "row 2" in got.reason


def test_restart_that_stops_early_fails_on_row_count(
    tmp_path: pathlib.Path,
) -> None:
    full_mod, re_mod, full_h, re_h = _runs(tmp_path)
    _history(re_h, [4])
    got = pr.compare_restart(full_mod, re_mod, full_h, re_h, 3)
    assert got.status == "fail"
    assert "1 history rows" in got.reason


def test_restart_without_a_final_model_fails(tmp_path: pathlib.Path) -> None:
    full_mod, re_mod, full_h, re_h = _runs(tmp_path)
    re_mod.unlink()
    got = pr.compare_restart(full_mod, re_mod, full_h, re_h, 3)
    assert (got.status, got.reason) == (
        "fail",
        "restart wrote no final model",
    )


def test_case_upstream_restarts_is_unsupported_and_skip_is_not_restarted() -> (
    None
):
    d = pr.parse_do1_test_source(_DO1)
    got = pr.check_status(d["ppisn"])
    assert (got.status, got.photo) == ("unsupported", "x150")
    assert got.reason == pr.UNSUPPORTED_REASON
    assert pr.check_status(d["1.4M_ms_op_mono"]).status == (
        "not restarted upstream"
    )


def test_case_missing_from_do1_test_source_is_unknown_not_skipped() -> None:
    got = pr.check_status(None)
    assert got.status == "unknown"
    assert got.reason == "case not in do1_test_source"


def test_missing_do1_test_source_raises_instead_of_reporting_no_restart(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "star" / "test_suite").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="do1_test_source"):
        pr.load_restart_directives(tmp_path, "star")
    rec = _executed("ppisn")
    with pytest.raises(FileNotFoundError):
        cli_harness._with_photo_restart([rec], str(tmp_path))


def test_harness_flag_attaches_each_executed_case_its_restart_status(
    tmp_path: pathlib.Path,
) -> None:
    for suite in ("star", "binary", "astero"):
        (tmp_path / suite / "test_suite").mkdir(parents=True)
    (tmp_path / "star" / "test_suite" / "do1_test_source").write_text(
        _DO1, encoding="utf-8"
    )
    rec_ppisn = _executed("ppisn")
    rec_skip = _executed("1.4M_ms_op_mono")
    got = cli_harness._with_photo_restart([rec_ppisn, rec_skip], str(tmp_path))
    assert got[0].photo_restart == pr.check_status(
        pr.RestartDirective("ppisn", "final.mod", "x150")
    )
    assert got[1].photo_restart is not None
    assert got[1].photo_restart.status == "not restarted upstream"


def _executed(case: str) -> _verdict_types.CaseHarnessRecord:
    manifest = cm.load_case_manifest()
    entry = next(e for e in manifest.cases if e.key == ("star", case))
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case=case,
        status="error",
        termination_code="",
        steps=0,
        retries=0,
        wall_time_sec=0.0,
        peak_rss_gb=0.0,
        history_path=None,
        numerics_mode="strict",
    )
    return _case_verdict.evaluate_case_record(
        entry, cm.load_known_gaps(), outcome
    )
