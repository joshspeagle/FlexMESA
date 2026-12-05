# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of per-case on-demand data bundles and memory ceilings.

A case manifest entry may name the on-demand data bundles it reads
(``data_bundles``) and a resident-memory ceiling above the run's
(``max_rss_gb``). ``spyres harness run --list-bundles`` prints the bundles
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
import re
import threading
import time
from typing import Any

import pytest

from spyres.data import fetch
from spyres.testing.harness import (
    _case_verdict,
    _verdict_types,
    case_manifest,
    report_json,
)
from spyres.testing.harness.cli import (
    common as cli_common,
)
from spyres.testing.harness.cli import (
    harness as cli_harness,
)
from spyres.testing.harness.cli import (
    trace as cli_trace,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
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
        rc = cli_harness.harness_main(["run", *argv, "--list-bundles"])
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
    """Under the flag a higher manifest ceiling applies and isolates a case."""
    entry = dataclasses.replace(manifest.by_key()[OP_MONO], max_rss_gb=case_cap)
    ns = argparse.Namespace(max_rss_gb=run_cap, case_rss_ceilings=True)
    assert cli_harness._case_rss_cap(ns, entry) == expected
    assert cli_harness._runs_alone(ns, entry) is alone


@pytest.mark.parametrize("run_cap", [5.5, None])
def test_manifest_ceiling_is_ignored_without_the_flag(
    manifest: case_manifest.HarnessManifest, run_cap: float | None
) -> None:
    """Without --case-rss-ceilings a case keeps the run's ceiling."""
    entry = manifest.by_key()[LEVITATION]
    ns = argparse.Namespace(max_rss_gb=run_cap, case_rss_ceilings=False)
    assert cli_harness._case_rss_cap(ns, entry) == run_cap
    assert not cli_harness._runs_alone(ns, entry)


@pytest.mark.parametrize("flag", ["--case-rss-ceilings", None])
def test_harness_and_trace_parsers_default_the_flag_off(
    flag: str | None,
) -> None:
    """Both commands accept the flag, and it is off unless given."""
    extra = [flag] if flag else []
    run_ns = cli_harness._build_harness_parser().parse_args(["run", *extra])
    trace_ns = cli_trace._build_trace_parser().parse_args(
        ["star", "x", "--out", "o", *extra]
    )
    assert run_ns.case_rss_ceilings is trace_ns.case_rss_ceilings is bool(flag)


def _run_namespace(jobs: int, ceilings: bool = True) -> argparse.Namespace:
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
        case_rss_ceilings=ceilings,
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


def _run_with_intervals(
    manifest: case_manifest.HarnessManifest,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    ns: argparse.Namespace,
) -> tuple[
    list[case_manifest.CaseManifestEntry],
    list[_verdict_types.CaseHarnessRecord],
    dict[tuple[str, str], tuple[float, float]],
    dict[tuple[str, str], float | None],
]:
    """Run eight cases (two OP cases among them) with a stubbed executor.

    Returns the selection, the records, each case's ``(start, end)``
    monotonic interval and the ceiling each case was given.
    """
    by_key = manifest.by_key()
    others = [e for e in manifest.cases if e.max_rss_gb is None][:6]
    selected = [others[0], by_key[OP_MONO], *others[1:3], by_key[LEVITATION]]
    selected += others[3:]
    lock = threading.Lock()
    spans: dict[tuple[str, str], tuple[float, float]] = {}
    caps: dict[tuple[str, str], float | None] = {}

    def fake_execute(
        entry: case_manifest.CaseManifestEntry, *args: Any
    ) -> _verdict_types.CaseHarnessRecord:
        start = time.monotonic()
        time.sleep(0.03)
        end = time.monotonic()
        with lock:
            spans[entry.key] = (start, end)
            caps[entry.key] = args[8]
        return _case_verdict.evaluate_case_record(entry, {}, None)

    monkeypatch.setattr(cli_harness, "_execute_one_entry", fake_execute)
    records = cli_harness._run_selected_entries(
        selected, {}, tmp_path, ns, None
    )
    return selected, records, spans, caps


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


@pytest.mark.parametrize("jobs", [1, 2, 3])
def test_raised_ceiling_case_never_overlaps_another_case(
    manifest: case_manifest.HarnessManifest,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    jobs: int,
) -> None:
    """The OP cases run alone at 12 GB; the rest share workers at 5.5."""
    selected, records, spans, caps = _run_with_intervals(
        manifest, tmp_path, monkeypatch, _run_namespace(jobs)
    )
    assert [r.case for r in records] == [e.case for e in selected]
    for op in (OP_MONO, LEVITATION):
        for key, span in spans.items():
            if key != op:
                assert not _overlap(spans[op], span), (op, key)
    rest = [k for k in spans if k not in (OP_MONO, LEVITATION)]
    assert caps[OP_MONO] == caps[LEVITATION] == 12.0
    assert all(caps[k] == 5.5 for k in rest)
    if jobs > 1:  # the other cases still share the workers
        assert any(
            _overlap(spans[a], spans[b]) for a in rest for b in rest if a < b
        )
    by_case = {(r.suite, r.case): r for r in records}
    assert by_case[OP_MONO].max_rss_gb == 12.0
    assert by_case[rest[0]].max_rss_gb == 5.5
    row = report_json.record_to_dict(by_case[LEVITATION])
    assert row["max_rss_gb"] == 12.0
    err = capsys.readouterr().err
    assert "star/1.4M_ms_op_mono: memory ceiling raised to 12 GB" in err
    assert "star/radiative_levitation: memory ceiling raised to 12 GB" in err


def test_without_the_flag_op_cases_share_workers_at_the_run_ceiling(
    manifest: case_manifest.HarnessManifest,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The local budget holds: every case gets 5.5 GB and none is isolated."""
    _, records, _, caps = _run_with_intervals(
        manifest, tmp_path, monkeypatch, _run_namespace(2, ceilings=False)
    )
    assert set(caps.values()) == {5.5}
    assert {r.max_rss_gb for r in records} == {5.5}
    assert "memory ceiling raised" not in capsys.readouterr().err


def test_normalized_baseline_omits_the_case_ceiling(
    manifest: case_manifest.HarnessManifest,
) -> None:
    """The committed baseline stays free of run-dependent ceilings."""
    entry = manifest.by_key()[OP_MONO]
    rec = dataclasses.replace(
        _case_verdict.evaluate_case_record(entry, {}, None), max_rss_gb=12.0
    )
    payload = report_json.build_deterministic_baseline_payload(manifest, [rec])
    assert all("max_rss_gb" not in row for row in payload["cases"])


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
    ns = cli_harness._build_harness_parser().parse_args(
        ["run", *CAMPAIGN_SELECT, "--shard", "1/16"]
    )
    selected = cli_common._select_entries(
        manifest, "all", None, frozenset(), {}, 600.0
    )
    plan = cli_common._shard_plan(ns, selected)
    union: set[str] = set()
    for i, part in enumerate(plan, start=1):
        rc, names = _list_bundles([*CAMPAIGN_SELECT, "--shard", f"{i}/16"])
        assert rc == 0
        assert names == sorted({n for e in part for n in e.data_bundles})
        union.update(names)
    assert union == {OP4STARS, MASTER_GRID}


# --- campaign shard workflow ----------------------------------------------

#: Options of ``spyres harness run`` that change which cases a shard runs.
PACKING_FLAGS = (
    "--preset",
    "--cases",
    "--shard",
    "--step-cap-factor",
    "--no-reference-timeout-sec",
    "--timeout-sec",
    "--case-budgets",
)


def _workflow_steps(text: str) -> list[str]:
    """Split a workflow's text into its steps, dropping comment lines."""
    parts = re.split(r"\n(?=      - name: )", text)
    return [
        "\n".join(
            ln for ln in part.splitlines() if not ln.lstrip().startswith("#")
        )
        for part in parts[1:]
    ]


def test_campaign_shard_lists_bundles_with_the_run_selection() -> None:
    """The bundle listing and the run read one HARNESS_SELECT, so they agree.

    The workflow is read as text (the project carries no YAML parser): the
    job's folded ``HARNESS_SELECT`` block holds every packing flag, the
    fetch step passes it whole, and the run step adds none of its own.
    """
    path = REPO / ".github" / "workflows" / "campaign-shard.yml"
    text = path.read_text(encoding="utf-8")
    block = re.search(r"\n      HARNESS_SELECT: >-\n((?:        .*\n)+)", text)
    assert block is not None
    select = block.group(1).split()
    for flag in ("--preset", "--shard", "--step-cap-factor", "--timeout-sec"):
        assert flag in select
    assert "--no-reference-timeout-sec" in select
    steps = _workflow_steps(text)
    fetch_steps = [s for s in steps if "fetch-case-bundles" in s]
    assert len(fetch_steps) == 1
    assert re.search(
        r"^ +harness-args: \$\{\{ env\.HARNESS_SELECT \}\}$",
        fetch_steps[0],
        re.MULTILINE,
    )
    run_steps = [s for s in steps if "spyres harness run" in s]
    assert len(run_steps) == 1
    assert "$HARNESS_SELECT" in run_steps[0]
    for step in (fetch_steps[0], run_steps[0]):
        words = set(step.split())
        assert not words & set(PACKING_FLAGS), step
    assert "--case-rss-ceilings" in run_steps[0].split()


def test_campaign_rust_ignored_fetches_op_mono_and_runs_kap_serially() -> None:
    """``rust-ignored-campaign`` fetches OP-mono bundles and serializes kap."""
    path = REPO / ".github" / "workflows" / "campaign.yml"
    text = path.read_text(encoding="utf-8")

    match = re.search(
        r"\n  rust-ignored-campaign:\n(.*?)\n  strict-determinism-uncapped:\n",
        text,
        re.DOTALL,
    )
    assert match is not None
    job_text = match.group(1)

    assert OP4STARS in job_text
    assert MASTER_GRID in job_text
    assert "${{ runner.temp }}/spyres-op-mono" in job_text
    assert "SPYRES_DATA_URL" in job_text
    assert "from spyres.data import fetch" in job_text
    assert "spyres data fetch" in job_text
    assert "fetch.bundle_environment" in job_text
    assert "MESA_OP_MONO_DATA_PATH" in job_text
    assert "MESA_OP_MONO_MASTER_GRID" in job_text
    assert "GITHUB_ENV" in job_text
    assert re.search(
        r"cargo test -p spyres-kap\b[^\n]*\\\s*\n\s*"
        r"-- --ignored --test-threads=1\b",
        job_text,
    )
    assert re.search(
        r"cargo test -p spyres-star\b[^\n]*\n\s*"
        r"-- --ignored --test-threads=1\b",
        job_text,
    )
    # Capture stdout/stderr inside libtest so `test <name> ... ok|FAILED` stays
    # on one contiguous line for known_gaps_gate.parse_cargo_test_outcomes.
    assert "--nocapture" not in job_text
    for log_name in (
        "eos_ignored.log",
        "campaign_ignored.log",
        "kap_ignored.log",
        "star_ignored.log",
    ):
        assert f'--cargo-ignored-log "$LOG_DIR/{log_name}"' in job_text

    assert "rust_ignored_only:" in text
    assert "!inputs.rust_ignored_only" in text
    assert "!inputs.rust_ignored_only" not in job_text
