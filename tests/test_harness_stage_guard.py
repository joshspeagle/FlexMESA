# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the stage guard, wall time per step, and binary step counts."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import time
from typing import Literal

import pytest

from spyres import _rust
from spyres.testing.harness import (
    _case_verdict,
    _step_gate,
    _verdict_types,
    case_manifest,
    report_json,
    report_sections,
    runner_paths,
    stage_steps,
)

_REF = "# test\nmodel_number\tstar_age\tlog_L\n1\t1.0e6\t0.0\n2\t2.0e6\t0.1\n"
_RUN = "# test\nmodel_number\tstar_age\tlog_L\n1\t1.0e6\t0.0\n"


def _fake_stages(monkeypatch: pytest.MonkeyPatch, mods: list[str]) -> None:
    stages = [("do_one", f"inlist_{i}", m) for i, m in enumerate(mods)]
    stages.insert(1, ("cp", "a.mod", "b.mod"))
    monkeypatch.setattr(
        _rust,
        "star_parse_rn_stages",
        lambda case_dir, skip_optional: stages,
    )


def _spec(
    suite: Literal["star", "binary", "astero"] = "star",
) -> case_manifest.CaseManifestEntry:
    return case_manifest.CaseManifestEntry(
        suite=suite,
        case="demo",
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"log_L": 0.02},
        track_tolerances={"log_L": 0.10},
        reference_status="mesa_26_4_1",
        reference_path="ref.tsv",
    )


def _outcome(
    run: pathlib.Path, **kwargs: object
) -> _verdict_types.TraceRunOutcome:
    base: dict[str, object] = {
        "suite": "star",
        "case": "demo",
        "status": "timeout",
        "termination_code": "timeout",
        "steps": 1,
        "retries": 0,
        "wall_time_sec": 600.0,
        "peak_rss_gb": 0.2,
        "history_path": run,
        "error_message": "timeout",
        "numerics_mode": "strict",
    }
    base.update(kwargs)
    return _verdict_types.TraceRunOutcome(**base)  # type: ignore[arg-type]


@pytest.fixture
def files(tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / "ref.tsv").write_text(_REF, encoding="utf-8")
    (tmp_path / "run.tsv").write_text(_RUN, encoding="utf-8")
    return tmp_path


def test_stage_progress_of_a_returned_report_names_the_stages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A run that returned stage model numbers ended in the last of them."""
    _fake_stages(monkeypatch, ["a.mod", "b.mod", "c.mod"])
    progress = runner_paths.stage_progress
    assert progress("star", tmp_path, True, 0, (10, 20)) == (3, 2)
    assert progress("star", tmp_path, True, 0, (10, 20, 30)) == (3, 3)
    # An ok run without stage numbers is taken to have run every stage.
    assert progress("star", tmp_path, True, 0, ()) == (3, 3)
    assert progress("binary", tmp_path, True, 0, None) == (0, None)


def test_stage_progress_of_a_cut_off_run_reads_fresh_stage_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The run ended in the first stage whose output model is not new."""
    _fake_stages(monkeypatch, ["a.mod", "b.mod", "c.mod"])
    started = time.time_ns()
    old = tmp_path / "a.mod"
    old.write_text("old", encoding="utf-8")
    stale_ns = started - 10**10
    os.utime(old, ns=(stale_ns, stale_ns))
    progress = runner_paths.stage_progress
    assert progress("star", tmp_path, True, started, None) == (3, 1)
    old.write_text("new", encoding="utf-8")
    assert progress("star", tmp_path, True, started, None) == (3, 2)
    (tmp_path / "b.mod").write_text("new", encoding="utf-8")
    assert progress("star", tmp_path, True, started, None) == (3, 3)


def test_stage_progress_without_a_declared_model_is_not_established(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A stage with no output model decides nothing about the stage."""
    _fake_stages(monkeypatch, ["a.mod", "", "c.mod"])
    (tmp_path / "a.mod").write_text("new", encoding="utf-8")
    assert runner_paths.stage_progress("star", tmp_path, True, 0, None) == (
        3,
        None,
    )


def test_run_that_ended_before_the_final_stage_is_not_compared(
    files: pathlib.Path,
) -> None:
    """The partial history of stage 4 is not scored against stage 5."""
    run = files / "run.tsv"
    early = _case_verdict.evaluate_case_record(
        _spec(),
        {},
        _outcome(run, stages_total=5, stage_reached=4),
        root_dir=files,
    )
    assert early.comparison is None
    assert early.verdict == "inconclusive (timeout)"
    assert early.is_undeclared_failure is False
    assert "ended in stage 4 of 5" in early.error_message
    assert "not compared" in early.error_message
    assert (early.stages_total, early.stage_reached) == (5, 4)

    unknown = _case_verdict.evaluate_case_record(
        _spec(),
        {},
        _outcome(run, stages_total=5, stage_reached=None),
        root_dir=files,
    )
    assert unknown.comparison is None
    assert "stage not established" in unknown.error_message

    final = _case_verdict.evaluate_case_record(
        _spec(),
        {},
        _outcome(run, stages_total=5, stage_reached=5),
        root_dir=files,
    )
    assert final.comparison is not None
    assert "not compared" not in final.error_message

    single = _case_verdict.evaluate_case_record(
        _spec(), {}, _outcome(run), root_dir=files
    )
    assert single.comparison is not None


def test_stage_fields_round_trip_through_the_report_row(
    files: pathlib.Path,
) -> None:
    """A stored early row is not compared again when it is re-evaluated."""
    rec = _case_verdict.evaluate_case_record(
        _spec(),
        {},
        _outcome(files / "run.tsv", stages_total=5, stage_reached=4),
        root_dir=files,
    )
    row = report_json.record_to_dict(rec)
    assert row["stages_total"] == 5
    assert row["stage_reached"] == 4
    legacy = report_json.record_to_dict(
        dataclasses.replace(rec, stages_total=0, stage_reached=None)
    )
    assert "stages_total" not in legacy
    assert "stage_reached" not in legacy


def test_wall_time_per_step_is_reported_but_not_in_a_normalized_baseline(
    files: pathlib.Path,
) -> None:
    """The field is null without a step and absent once wall time is zeroed."""
    rec = _case_verdict.evaluate_case_record(
        _spec(), {}, _outcome(files / "run.tsv", steps=4), root_dir=files
    )
    assert report_json.record_to_dict(rec)["wall_time_per_step_sec"] == 150.0
    no_step = dataclasses.replace(rec, steps=0)
    assert report_json.record_to_dict(no_step)["wall_time_per_step_sec"] is None
    zeroed = dataclasses.replace(rec, wall_time_sec=0.0)
    assert "wall_time_per_step_sec" not in report_json.record_to_dict(zeroed)


def test_time_budget_section_lists_only_measured_timeouts(
    files: pathlib.Path,
) -> None:
    """A slow runner shows as a large wall time per step."""
    rec = _case_verdict.evaluate_case_record(
        _spec(), {}, _outcome(files / "run.tsv", steps=4), root_dir=files
    )
    text = "\n".join(report_sections._render_time_budget_section([rec]))
    assert "Wall per step" in text
    assert "150.00" in text
    zeroed = dataclasses.replace(rec, wall_time_sec=0.0)
    assert report_sections._render_time_budget_section([zeroed]) == []


def test_steps_cell_pairs_stage_models_for_a_multi_stage_case(
    files: pathlib.Path,
) -> None:
    """A save-and-load case shows both stage lists, not 7266 next to 7216."""
    rec = _case_verdict.evaluate_case_record(
        _spec(), {}, _outcome(files / "run.tsv", steps=4), root_dir=files
    )
    single = dataclasses.replace(rec, steps=378, mesa_steps=378)
    assert report_sections._fmt_steps_pair(single) == "378 (378)"
    one_stage = dataclasses.replace(
        single, stage_steps=(388,), mesa_stage_steps=(388,)
    )
    assert report_sections._fmt_steps_pair(one_stage) == "378 (378)"
    two = dataclasses.replace(
        rec,
        steps=7266,
        mesa_steps=7216,
        stage_steps=(50, 7216),
        mesa_stage_steps=(50, 7216),
    )
    assert report_sections._fmt_steps_pair(two) == "[50, 7216] ([50, 7216])"
    no_run_stages = dataclasses.replace(two, stage_steps=())
    assert report_sections._fmt_steps_pair(no_run_stages) == "- ([50, 7216])"


def test_retries_cell_pairs_all_stage_totals_for_a_multi_stage_case(
    files: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MESA's side sums the stage-end counts, as SPYRES's sums its stages.

    `star/1M_pre_ms_to_wd` ends its five MESA stages at num_retries
    0, 0, 50, 2 and 10; its last history row says 10, SPYRES's total 62.
    """
    monkeypatch.setattr(
        report_sections,
        "_mesa_stage_retries_table",
        lambda: {("star", "demo"): (0, 0, 50, 2, 10)},
    )
    rec = _case_verdict.evaluate_case_record(
        _spec(), {}, _outcome(files / "run.tsv", steps=4), root_dir=files
    )
    multi = dataclasses.replace(
        rec,
        retries=62,
        mesa_retries=10,
        mesa_stage_steps=(1, 295, 11578, 12129, 12558),
    )
    assert report_sections._fmt_retries_pair(multi) == "62 (62)"
    single = dataclasses.replace(multi, mesa_stage_steps=(12558,))
    assert report_sections._fmt_retries_pair(single) == "62 (10)"
    unknown = dataclasses.replace(multi, case="other")
    assert report_sections._fmt_retries_pair(unknown) == "62 (-)"


def test_mesa_stage_retries_skip_cases_without_one_value_per_stage(
    tmp_path: pathlib.Path,
) -> None:
    """A case whose stage_retries do not line up with its stages is left out."""
    src = tmp_path / "mesa_stage_steps.json"
    src.write_text(
        '{"cases": {"star/a": {"stage_steps": [5, 9], "stage_retries": '
        '[1, 2]}, "star/b": {"stage_steps": [7], "stage_retries": []}}}',
        encoding="utf-8",
    )
    table = stage_steps.load_mesa_stage_retries(src)
    assert table == {("star", "a"): (1, 2)}


def test_mesa_stage_retries_subtract_the_count_a_continued_stage_carries(
    tmp_path: pathlib.Path,
) -> None:
    """A stage that keeps the previous count adds only its own retries.

    pisn's `inlist_to_end_core_c_burn` sets `set_initial_number_retries =
    .false.`, so MESA's count at its end includes the stage before it.
    """
    src = tmp_path / "mesa_stage_steps.json"
    src.write_text(
        '{"cases": {"star/a": {"stage_steps": [5, 9, 12], "stage_retries": '
        '[3, 7, 2], "stage_retries_continued": [false, true, false]}, '
        '"star/b": {"stage_steps": [5, 9], "stage_retries": [3, 7]}}}',
        encoding="utf-8",
    )
    table = stage_steps.load_mesa_stage_retries(src)
    assert table == {("star", "a"): (3, 4, 2), ("star", "b"): (3, 7)}
    assert sum(table[("star", "a")]) == 9


def test_stage_retries_taken_rejects_a_continued_first_stage() -> None:
    """The first stage has no earlier stage in the run to carry from."""
    assert stage_steps.stage_retries_taken((4, 6), (False, True)) == (4, 2)
    with pytest.raises(ValueError, match="first stage"):
        stage_steps.stage_retries_taken((4, 6), (True, False))
    with pytest.raises(ValueError, match="flags"):
        stage_steps.stage_retries_taken((4, 6), (False,))


@pytest.fixture
def binary_mesa_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("binary", "demo"): (1022,)},
    )


def _binary_record(
    files: pathlib.Path, steps: int = 1022, **kwargs: object
) -> _verdict_types.CaseHarnessRecord:
    return _case_verdict.evaluate_case_record(
        _spec("binary"),
        {},
        _outcome(
            files / "run.tsv",
            suite="binary",
            status="ok",
            termination_code="max_age",
            steps=steps,
            error_message="",
            **kwargs,
        ),
        enforce_step_counts=True,
        root_dir=files,
    )


@pytest.mark.usefixtures("binary_mesa_stages")
def test_binary_step_count_uses_binary_model_number_not_star_1(
    files: pathlib.Path,
) -> None:
    """Star 1 stopped at 888 steps while the binary took 1022 (#693).

    MESA's table records the binary model number at termination for a
    binary run, so the gate compares SPYRES's binary model number with it
    even when the report also names star 1's final model number.
    """
    with_star1 = _binary_record(
        files, star1_final_model_number=888, star1_retries=7
    )
    assert with_star1.stage_steps == (1022,)
    assert with_star1.retries == 7
    assert not with_star1.step_count_differs
    assert "step count differs" not in with_star1.error_message

    without = _binary_record(files)
    assert without.stage_steps == (1022,)
    assert not without.step_count_differs

    short = _binary_record(files, steps=888)
    assert short.stage_steps == (888,)
    assert short.step_count_differs
    assert "step count differs from MESA at stage 1" in short.error_message


@pytest.mark.usefixtures("binary_mesa_stages")
def test_stored_step_note_is_replaced_when_mesa_table_changes(
    files: pathlib.Path,
) -> None:
    """A re-judged stored row keeps only the note for the current table."""
    rec = _case_verdict.evaluate_case_record(
        _spec("binary"),
        {},
        _outcome(
            files / "run.tsv",
            suite="binary",
            status="ok",
            termination_code="max_age",
            steps=1024,
            error_message=(
                "step count differs from MESA at stage 1 (1024 vs 888); "
                "final values out of tolerance"
            ),
        ),
        enforce_step_counts=True,
        root_dir=files,
    )
    assert "(1024 vs 888)" not in rec.error_message
    assert "final values out of tolerance" in rec.error_message
    assert "step count differs from MESA at stage 1 (1024 vs 1022)" in (
        rec.error_message
    )
