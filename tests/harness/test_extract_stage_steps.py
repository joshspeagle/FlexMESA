# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the MESA stage-step extractor's run-kind rules (#693)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from types import ModuleType

import pytest

from spyres.testing.compare import history_types

REPO = pathlib.Path(__file__).resolve().parents[2]
EXTRACTOR = REPO / "scripts" / "mesa_reference" / "extract_stage_steps.py"
TABLE = REPO / "benchmarks" / "history_harness" / "mesa_stage_steps.json"


def _load(name: str, path: pathlib.Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ess = _load("extract_stage_steps", EXTRACTOR)


def _summary(retries: int, steps: int) -> str:
    """Return a summary line as `test_suite_extras.inc:102` writes it."""
    return (
        f"\n{'runtime (minutes), retries, steps':>50}{1.64:12.2f}"
        f"{retries:10d}{steps:10d}\n"
    )


_RESET = f"{'set_initial_number_retries':>40}{0:12d}\n"

_TWIN_STARS = (
    " read inlist_multi_stars_job\n"
    " stop_when_1st_finishes F\n"
    " num_stars           2\n"
    + _RESET
    + _RESET
    + " stars have reached stopping age\n"
    + "terminated evolution: forced_stop\n"
    + _summary(0, 80)
    + "terminated evolution: forced_stop\n"
    + _summary(0, 80)
)
_TWIN = _TWIN_STARS + _summary(0, 80)

_BINARY = (
    _RESET
    + _RESET
    + " save photos/b_1000, photos/1_1000, photos/2_1000 for model  1000\n"
    + "save LOGS2/profile21.data for model 1022\n"
    + " save photos/b_x022, photos/1_x022, photos/2_x022 for model  1022\n"
    + _summary(6, 888)
)


def test_multi_star_run_drops_trailing_aggregate_summary_line() -> None:
    """Two stars give two stages; the repeated third line is not one."""
    rows = ess.stage_rows("star", _TWIN, "star/twin_studies")
    assert rows.summary_steps == [80, 80, 80]
    assert rows.steps == [80, 80]
    assert rows.retries == [0, 0]
    assert rows.continued == [False, False]


def test_multi_star_run_with_unexpected_summary_count_raises() -> None:
    """A multi-star log without num_stars + 1 summary lines fails loudly."""
    with pytest.raises(ValueError, match="expected 3"):
        ess.stage_rows("star", _TWIN_STARS, "star/twin_studies")


def test_multi_star_aggregate_that_does_not_repeat_last_star_raises() -> None:
    """The trailing line must be star N's, as upstream passes its pointer."""
    text = _TWIN_STARS + _summary(0, 81)
    with pytest.raises(ValueError, match="does not repeat"):
        ess.stage_rows("star", text, "star/twin_studies")


def test_binary_run_uses_binary_model_number_not_star_1_count() -> None:
    """double_bh prints star 1's 888 while the binary ends at model 1022."""
    rows = ess.stage_rows("binary", _BINARY, "binary/double_bh")
    assert rows.summary_steps == [888]
    assert rows.steps == [1022]
    assert rows.retries == [6]
    assert rows.continued == [False]


def test_binary_run_without_a_final_photo_line_raises() -> None:
    """No binary model number to read means no silent fallback to star 1."""
    with pytest.raises(ValueError, match="no binary photo line"):
        ess.stage_rows("binary", _RESET + _summary(0, 5), "binary/x")


def test_sequential_stage_without_reset_line_continues_previous_count() -> None:
    """Only a stage that printed no reset carries the previous count."""
    text = (
        _RESET + _summary(3, 100) + _RESET + _summary(1, 200) + _summary(9, 300)
    )
    rows = ess.stage_rows("star", text, "star/demo")
    assert rows.steps == [100, 200, 300]
    assert rows.retries == [3, 1, 9]
    assert rows.continued == [False, False, True]


def _write_run(
    runs: pathlib.Path,
    label: str,
    text: str,
    stage_steps: list[int],
    history: str | None = None,
) -> None:
    out = runs / label
    out.mkdir(parents=True)
    (out / "out.txt").write_text(text, encoding="utf-8")
    result = {
        "status": "ok",
        "stage_runs": [{"steps": n} for n in stage_steps],
        "history_files": [],
    }
    (out / "case_result.json").write_text(json.dumps(result), "utf-8")
    if history is not None:
        (out / "binary_history.data").write_text(history, encoding="utf-8")


def test_extract_writes_two_star_and_binary_model_rows(
    tmp_path: pathlib.Path,
) -> None:
    """case_result.json lists every summary line; the table lists stages."""
    runs = tmp_path / "runs"
    _write_run(runs, "star/twin_studies", _TWIN, [80, 80, 80])
    _write_run(
        runs,
        "binary/double_bh",
        _BINARY,
        [888],
        history="model_number age\n1000 1.0\n1022 2.0\n",
    )
    cases = ess.extract(runs)["cases"]
    assert cases["star/twin_studies"]["stage_steps"] == [80, 80]
    assert cases["star/twin_studies"]["stage_retries"] == [0, 0]
    assert cases["binary/double_bh"]["stage_steps"] == [1022]
    assert cases["binary/double_bh"]["stage_retries_continued"] == [False]


def test_extract_rejects_binary_photo_model_that_misses_history(
    tmp_path: pathlib.Path,
) -> None:
    """The photo model must equal binary_history.data's last model."""
    runs = tmp_path / "runs"
    _write_run(
        runs,
        "binary/double_bh",
        _BINARY,
        [888],
        history="model_number age\n1000 1.0\n1021 2.0\n",
    )
    with pytest.raises(ValueError, match=r"binary_history\.data last row"):
        ess.extract(runs)


def test_committed_binary_rows_match_reference_history_final_model() -> None:
    """Every binary row ends at its reference history's last model."""
    from spyres.testing.harness import _reference_paths

    cases = json.loads(TABLE.read_text(encoding="utf-8"))["cases"]
    binaries = sorted(k for k in cases if k.startswith("binary/"))
    assert len(binaries) == 8
    for label in binaries:
        suite, case = label.split("/", 1)
        ref = _reference_paths.resolve_full_reference_history_path(suite, case)
        assert ref is not None, label
        tbl = history_types.load_history_file(ref)
        last = round(float(tbl.columns["model_number"][-1]))
        assert cases[label]["stage_steps"] == [last], label


def test_committed_twin_studies_row_lists_two_stars() -> None:
    """twin_studies (num_stars = 2) has one stage per star."""
    row = json.loads(TABLE.read_text(encoding="utf-8"))["cases"][
        "star/twin_studies"
    ]
    assert row["stage_steps"] == [80, 80]
    assert row["stage_retries"] == [0, 0]
