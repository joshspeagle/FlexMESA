# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of per-case on-demand data bundles and memory ceilings.

A case manifest entry may name the on-demand data bundles it reads
(``data_bundles``) and a resident-memory ceiling above the run's
(``max_rss_gb``). ``flexmesa harness run --list-bundles`` prints the bundles
of the cases a run (or one shard of it) would execute, so a CI job fetches
only those; a case with its own higher ceiling runs with that ceiling and
with no other case at the same time.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import pathlib
import threading
import time
from typing import Any

import pytest

from flexmesa.data import fetch
from flexmesa.testing import case_manifest, harness_runner, trace_cli

OP4STARS = "op_mono_op4stars"
MASTER_GRID = "op_mono_master_grid"
OP_MONO = ("star", "1.4M_ms_op_mono")
LEVITATION = ("star", "radiative_levitation")
#: The selection arguments of the nightly campaign's shards.
CAMPAIGN_SELECT = [
    "--preset",
    "all",
    "--numerics-mode",
    "strict",
    "--enforce-step-counts",
    "--step-cap-factor",
    "1.5",
    "--timeout-sec",
    "1800",
    "--no-reference-timeout-sec",
    "1800",
]


@pytest.fixture(scope="module")
def manifest() -> case_manifest.HarnessManifest:
    return case_manifest.load_case_manifest()


def _list_bundles(argv: list[str]) -> tuple[int, list[str]]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = trace_cli.harness_main(["run", *argv, "--list-bundles"])
    return rc, out.getvalue().splitlines()


# --- manifest fields -------------------------------------------------------


def test_op_mono_cases_declare_their_bundles_and_memory_ceiling(
    manifest: case_manifest.HarnessManifest,
) -> None:
    """The two OP mono cases name the OP data and run with a 12 GB ceiling."""
    by_key = manifest.by_key()
    assert by_key[OP_MONO].data_bundles == (OP4STARS, MASTER_GRID)
    assert by_key[LEVITATION].data_bundles == (OP4STARS,)
    assert by_key[OP_MONO].max_rss_gb == 12.0
    assert by_key[LEVITATION].max_rss_gb == 12.0
    others = [e for e in manifest.cases if e.key not in (OP_MONO, LEVITATION)]
    assert all(not e.data_bundles and e.max_rss_gb is None for e in others)


def test_declared_bundles_are_on_demand_bundles_with_an_environment(
    manifest: case_manifest.HarnessManifest,
) -> None:
    """Each declared bundle is fetched on demand and exports its variable."""
    bundles = {b.name: b for b in fetch.load_bundles_manifest()[2]}
    declared = {n for e in manifest.cases for n in e.data_bundles}
    assert declared == {OP4STARS, MASTER_GRID}
    for name in declared:
        assert bundles[name].on_demand
        assert bundles[name].environment_variable


def _one_case_manifest(tmp_path: pathlib.Path, extra: str) -> pathlib.Path:
    path = tmp_path / "case_manifest.toml"
    path.write_text(
        '[metadata]\nmesa_release = "26.4.1"\n\n'
        '[[cases]]\nsuite = "star"\ncase = "x"\n'
        'reference_status = "no_reference_yet"\n'
        'required_termination = "max_age"\n' + extra,
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ('data_bundles = ["no_such_bundle"]\n', "not on-demand"),
        ('data_bundles = ["mesa_histories"]\n', "not on-demand"),
        (f'data_bundles = ["{OP4STARS}", "{OP4STARS}"]\n', "repeats"),
        (f'data_bundles = "{OP4STARS}"\n', "list of names"),
        ("max_rss_gb = 0.0\n", "positive"),
        ("max_rss_gb = -3\n", "positive"),
        ('max_rss_gb = "12"\n', "number"),
        ("max_rss_gb = true\n", "number"),
    ],
)
def test_manifest_rejects_invalid_bundle_or_memory_fields(
    tmp_path: pathlib.Path, extra: str, match: str
) -> None:
    """A wrong bundle name or a non-positive ceiling fails the load."""
    path = _one_case_manifest(tmp_path, extra)
    with pytest.raises(ValueError, match=match):
        case_manifest.load_case_manifest(path)


def test_manifest_without_the_fields_keeps_the_run_defaults(
    tmp_path: pathlib.Path,
) -> None:
    """An entry without the fields needs no bundle and keeps the run cap."""
    entry = case_manifest.load_case_manifest(
        _one_case_manifest(tmp_path, "")
    ).cases[0]
    assert entry.data_bundles == ()
    assert entry.max_rss_gb is None


# --- per-case memory ceiling -----------------------------------------------


@pytest.mark.parametrize(
    ("run_cap", "case_cap", "expected", "alone"),
    [
        (5.5, None, 5.5, False),
        (5.5, 12.0, 12.0, True),
        (14.0, 12.0, 14.0, False),
        (12.0, 12.0, 12.0, False),
        (None, 12.0, None, True),
        (None, None, None, False),
    ],
)
def test_case_ceiling_is_the_larger_and_a_raised_case_runs_alone(
    manifest: case_manifest.HarnessManifest,
    run_cap: float | None,
    case_cap: float | None,
    expected: float | None,
    alone: bool,
) -> None:
    """A manifest ceiling above the run's replaces it and isolates the case."""
    entry = dataclasses.replace(manifest.by_key()[OP_MONO], max_rss_gb=case_cap)
    ns = argparse.Namespace(max_rss_gb=run_cap)
    assert trace_cli._case_rss_cap(ns, entry) == expected
    assert trace_cli._runs_alone(ns, entry) is alone


def _run_namespace(jobs: int) -> argparse.Namespace:
    return argparse.Namespace(
        jobs=jobs,
        deadline_sec=None,
        mesa_dir=None,
        max_steps=None,
        numerics_mode="strict",
        allow_unsupported_controls=False,
        extras_factory=None,
        timeout_sec=600.0,
        max_rss_gb=5.5,
        early_stop_interval_sec=1.0,
        enforce_step_counts=True,
        step_cap_factor=None,
        no_reference_timeout_sec=1800.0,
        short_budget_keys=frozenset(),
        case_budget_table={},
        budgets={},
        early_stop_on_divergence=False,
        stop_on_excess_steps=False,
    )


@pytest.mark.parametrize("jobs", [1, 2, 3])
def test_raised_ceiling_case_never_overlaps_another_case(
    manifest: case_manifest.HarnessManifest,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    jobs: int,
) -> None:
    """The OP mono cases run alone at 12 GB; the rest share workers at 5.5."""
    by_key = manifest.by_key()
    others = [e for e in manifest.cases if e.max_rss_gb is None][:5]
    selected = [others[0], by_key[OP_MONO], *others[1:3], by_key[LEVITATION]]
    selected += others[3:]
    lock = threading.Lock()
    running: set[tuple[str, str]] = set()
    overlaps: list[tuple[tuple[str, str], frozenset[tuple[str, str]]]] = []
    caps: dict[tuple[str, str], float | None] = {}
    peak = [0]

    def fake_execute(
        entry: case_manifest.CaseManifestEntry, *args: Any
    ) -> harness_runner.CaseHarnessRecord:
        with lock:
            running.add(entry.key)
            peak[0] = max(peak[0], len(running))
            caps[entry.key] = args[8]
        time.sleep(0.02)
        with lock:
            overlaps.append((entry.key, frozenset(running)))
            running.discard(entry.key)
        return harness_runner.evaluate_case_record(entry, {}, None)

    monkeypatch.setattr(trace_cli, "_execute_one_entry", fake_execute)
    records = trace_cli._run_selected_entries(
        selected, {}, tmp_path, _run_namespace(jobs), None
    )
    assert [r.case for r in records] == [e.case for e in selected]
    for key, seen in overlaps:
        if key in (OP_MONO, LEVITATION):
            assert seen == {key}
    assert caps[OP_MONO] == caps[LEVITATION] == 12.0
    assert all(caps[e.key] == 5.5 for e in others)
    if jobs > 1:
        assert peak[0] > 1  # the other cases still share the workers


# --- bundle listing --------------------------------------------------------


def test_list_bundles_of_single_cases() -> None:
    """--cases lists the case's bundles, sorted, and nothing for the rest."""
    assert _list_bundles(["--cases", "star/1.4M_ms_op_mono"]) == (
        0,
        [MASTER_GRID, OP4STARS],
    )
    assert _list_bundles(["--cases", "star/radiative_levitation"]) == (
        0,
        [OP4STARS],
    )
    assert _list_bundles(["--cases", "star/high_z"]) == (0, [])


def test_list_bundles_follows_the_campaign_shard_plan(
    manifest: case_manifest.HarnessManifest,
) -> None:
    """Each shard lists the bundles of exactly the cases it would run."""
    ns = trace_cli._build_harness_parser().parse_args(
        ["run", *CAMPAIGN_SELECT, "--shard", "1/16"]
    )
    selected = trace_cli._select_entries(
        manifest, "all", None, frozenset(), {}, 600.0
    )
    plan = trace_cli._shard_plan(ns, selected)
    union: set[str] = set()
    for i, part in enumerate(plan, start=1):
        rc, names = _list_bundles([*CAMPAIGN_SELECT, "--shard", f"{i}/16"])
        assert rc == 0
        assert names == sorted({n for e in part for n in e.data_bundles})
        union.update(names)
    assert union == {OP4STARS, MASTER_GRID}
