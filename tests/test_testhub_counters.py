# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of SPYRES's per-stage counters beside MESA's ``testhub.yml``."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any

from spyres.testing.harness import (
    _case_verdict,
    _verdict_types,
    report_json,
    report_sections,
    testhub_counters,
)
from spyres.testing.harness import case_manifest as cm

REPO = pathlib.Path(__file__).resolve().parents[1]


def _stage(
    inlist: str, model: int, retries: int, iters: int, calls: int | None
) -> dict[str, Any]:
    """Return one ``stages`` entry as ``trace_star_case`` reports it."""
    return {
        "inlist_name": inlist,
        "model_number": model,
        "num_retries": retries,
        "total_num_solver_iterations": iters,
        "total_num_solver_calls": calls,
    }


def _block(inlist: str, block: int = 1, **vals: Any) -> dict[str, Any]:
    """Return one ``mesa_testhub_26_4_1.json`` block."""
    base = {
        "inlist": inlist,
        "block": block,
        "complete": True,
        "model_number": 50,
        "num_retries": 0,
        "steps": 50,
        "retries": 0,
        "redos": 0,
        "solver_calls_made": 50,
        "solver_calls_failed": 0,
        "solver_iterations": 354,
    }
    base.update(vals)
    return base


def test_report_stages_with_counters_become_stage_counters_in_order() -> None:
    rep = {
        "stages": [
            _stage("inlist_a", 84, 0, 758, 331),
            {"inlist_name": "inlist_setup_only", "model_number": 0},
            _stage("inlist_b", 127, 1, 742, None),
        ]
    }
    got = testhub_counters.counters_from_report(rep)
    assert [c.inlist for c in got] == ["inlist_a", "inlist_b"]
    assert got[0].as_dict() == {
        "model_number": 84,
        "num_retries": 0,
        "solver_calls_made": 331,
        "solver_iterations": 758,
    }
    assert got[1].solver_calls_made is None


def test_worker_payload_round_trips_through_counters_to_report() -> None:
    counters = testhub_counters.counters_from_report(
        {"stages": [_stage("inlist_a", 3, 2, 9, None)]}
    )
    payload = json.loads(
        json.dumps(testhub_counters.counters_to_report(counters))
    )
    assert (
        testhub_counters.counters_from_report({"stages": payload}) == counters
    )


def test_stage_pairs_with_same_inlist_and_reports_no_difference() -> None:
    run = testhub_counters.counters_from_report(
        {"stages": [_stage("inlist_timing_header", 50, 0, 354, 50)]}
    )
    pairs = testhub_counters.pair_stages(
        run, [[_block("inlist_timing_header")]]
    )
    assert len(pairs) == 1
    assert pairs[0].mesa is not None
    assert pairs[0].differences() == ()
    out = pairs[0].to_dict()
    assert out["differs"] == []
    assert out["mesa"]["steps"] == 50


def test_differing_iterations_are_listed_and_missing_rsp_calls_are_not() -> (
    None
):
    run = testhub_counters.counters_from_report(
        {"stages": [_stage("inlist_rsp", 50, 0, 400, None)]}
    )
    (pair,) = testhub_counters.pair_stages(run, [[_block("inlist_rsp")]])
    assert pair.differences() == ("solver_iterations",)


def test_skipped_mesa_inlist_is_passed_over_when_pairing_by_name() -> None:
    run = testhub_counters.counters_from_report(
        {"stages": [_stage("inlist_last", 50, 0, 354, 50)]}
    )
    lines = [[_block("inlist_first")], [_block("inlist_last")]]
    (pair,) = testhub_counters.pair_stages(run, lines)
    assert pair.mesa is not None
    assert pair.mesa["inlist"] == "inlist_last"


def test_unmatched_multi_block_and_unfinished_blocks_are_not_paired() -> None:
    run = testhub_counters.counters_from_report(
        {
            "stages": [
                _stage("inlist", 80, 0, 1, 1),
                _stage("inlist_x", 1, 0, 1, 1),
                _stage("inlist_part", 1, 0, 1, 1),
            ]
        }
    )
    lines = [
        [_block("inlist", 1), _block("inlist", 2)],
        [_block("inlist_part", complete=False)],
    ]
    pairs = testhub_counters.pair_stages(run, lines)
    assert [p.mesa for p in pairs] == [None, None, None]
    assert "2 blocks" in pairs[0].note
    assert "no MESA block" in pairs[1].note
    assert "did not finish" in pairs[2].note


def test_committed_table_groups_multi_star_copies_into_one_inlist_line() -> (
    None
):
    table = testhub_counters.load_mesa_testhub()
    twin = table[("star", "twin_studies")]
    assert [len(line) for line in twin] == [3]
    planets = table[("star", "make_planets")]
    assert [line[0]["inlist"] for line in planets] == [
        "inlist_create_header",
        "inlist_core_header",
        "inlist_evolve_header",
    ]


def _record(counters: tuple[testhub_counters.StageCounters, ...]) -> Any:
    manifest = cm.load_case_manifest()
    gaps = cm.load_known_gaps()
    entry = next(e for e in manifest.cases if e.key == ("star", "timing"))
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case="timing",
        status="ok",
        termination_code="xa_central_lower_limit",
        steps=50,
        retries=0,
        wall_time_sec=1.0,
        peak_rss_gb=1.0,
        history_path=None,
        stage_counters=counters,
        numerics_mode="strict",
    )
    return _case_verdict.evaluate_case_record(entry, gaps, outcome)


def test_case_row_carries_stage_counters_and_stored_row_restores_them() -> None:
    counters = testhub_counters.counters_from_report(
        {"stages": [_stage("inlist_timing_header", 50, 0, 355, 50)]}
    )
    rec = _record(counters)
    row = report_json.record_to_dict(rec)
    assert row["stage_counters"][0]["spyres"]["solver_iterations"] == 355
    assert row["stage_counters"][0]["mesa"]["solver_iterations"] == 354
    assert row["stage_counters"][0]["differs"] == ["solver_iterations"]
    back = testhub_counters.counters_from_dicts(row["stage_counters"])
    assert back == counters


def test_case_table_shows_counters_side_by_side_and_marks_differences() -> None:
    counters = testhub_counters.counters_from_report(
        {"stages": [_stage("inlist_timing_header", 50, 0, 355, 50)]}
    )
    rec = _record(counters)
    md = "\n".join(report_sections._render_stage_counter_section([rec]))
    assert "## Per-stage counters beside MESA's `testhub.yml`" in md
    assert "| 50 / 50 | 0 / 0 | 50 / 50 | 355 / 354 (differs) |" in md


def test_case_table_has_no_counter_section_without_counters() -> None:
    rec = dataclasses.replace(_record(()), stage_counters=())
    assert report_sections._render_stage_counter_section([rec]) == []
