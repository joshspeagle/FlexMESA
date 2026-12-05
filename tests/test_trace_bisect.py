# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of ``spyres trace bisect`` (window choice, narrowing, report).

The dumps are synthetic: model ``m`` of MESA has the ``dt`` bits ``m``, and
SPYRES agrees up to a chosen first differing model, from which its ``dt``
bits are ``m + 2**40``. The command runner is replaced by one that writes
the dumps ``spyres trace --compare`` and ``run_stepdumps.py`` would write.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence

import pytest

from spyres.testing.harness import _bisect_windows as bw
from spyres.testing.harness import trace_bisect as tb
from spyres.testing.harness.cli import trace as cli_trace

CASE = "toy"
SHIFT = 1 << 40


def _dump_text(
    models: Sequence[int],
    first: int | None,
    shift_from: int | None = None,
    zone_shift: bool = False,
    stars: dict[int, int | None] | None = None,
    flex: bool = False,
    restart: str | None = None,
) -> str:
    """Returns a synthetic dump.

    Args:
        models: Model numbers written for every star.
        first: ``# first_model`` (``None``: the first models of the run).
        shift_from: Star 1 differs from this model on (``stars`` unset).
        zone_shift: The difference is in ``STATE`` ``lnT``, not ``CALL dt``.
        stars: Star id -> first differing model (``None``: never).
        flex: Write the SPYRES ``# restarts: recorded`` header line.
        restart: A ``RESTART`` record to write before the records.
    """
    stars = {1: shift_from} if stars is None else stars
    head = [
        f"# case: star/{CASE}",
        f"# steps_per_star: {len(models)}",
        f"# first_model: {'first of the run' if first is None else first}",
        "# occurrence: 1",
        "# stage: 1",
    ]
    if flex:
        head.append("# restarts: recorded")
    head.append("RUN")
    if restart is not None:
        head.append(restart)
    for star, from_m in stars.items():
        head.append(f"NAMES {star} 2 2 0 1 lnd lnT")
        head.append(f"EQNAMES {star} 2 equ1 equ2")
        for m in models:
            differs = from_m is not None and m >= from_m
            dt = m + (SHIFT if differs and not zone_shift else 0)
            lnt = 7 + (SHIFT if differs and zone_shift else 0)
            head.append(f"CALL {star} {m} {dt:016X} {0:016X} {0:016X} 1 1")
            head.append(f"STATE {star} {m} 1 {5:016X} {lnt:016X}")
    head.append("DONE")
    return "\n".join(head) + "\n"


def _write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _arg(cmd: Sequence[str], name: str) -> str:
    return cmd[list(cmd).index(name) + 1]


class FakeRunner:
    """Writes the dumps the real commands would write, and logs them.

    Attributes:
        first_diff: Star 1's first differing model.
        zone_shift: See :func:`_dump_text`.
        stars: Per-star first differing models (overrides ``first_diff``).
        status: ``status=`` of the trace summary line.
        last_model: SPYRES writes no model past this one (a run ended or
            cut short).
        restart: ``RESTART`` record SPYRES writes.
        header: SPYRES writes ``# restarts: recorded``.
        mesa_restart: The MESA window drops its numbering inside.
        scan_restart: ``RESTART`` record the whole-run scan writes.
    """

    def __init__(
        self,
        first_diff: int,
        zone_shift: bool = False,
        stars: dict[int, int | None] | None = None,
        status: str = "ok",
        last_model: int | None = None,
        restart: str | None = None,
        header: bool = True,
        mesa_restart: bool = False,
        scan_restart: str | None = None,
    ) -> None:
        self.first_diff = first_diff
        self.zone_shift = zone_shift
        self.stars = stars
        self.status = status
        self.last_model = last_model
        self.restart = restart
        self.header = header
        self.mesa_restart = mesa_restart
        self.scan_restart = scan_restart
        self.calls: list[list[str]] = []

    def __call__(
        self, cmd: Sequence[str], env: dict[str, str] | None
    ) -> tuple[int, str]:
        self.calls.append(list(cmd))
        scan = (env or {}).get("SPYRES_STEPDUMP")
        if scan is not None:
            lines = ["# case: star/toy", "# first_model: 1000000000000"]
            if self.header:
                lines.append("# restarts: recorded")
            lines.append("RUN")
            if self.scan_restart is not None:
                lines.append(self.scan_restart)
            _write(pathlib.Path(scan), "\n".join(lines) + "\n")
        if "harness" in cmd:
            return 1, ""  # writes no report
        if "trace" in cmd and "--compare" not in cmd:
            return 0, f"suite=star case={CASE} status={self.status} x=1\n"
        if "trace" in cmd:
            mesa = pathlib.Path(_arg(cmd, "--compare"))
            span = bw.dump_models(mesa)
            assert span is not None
            top = span[1] if self.last_model is None else self.last_model
            flex_models = range(span[0], min(span[1], top) + 1)
            out = pathlib.Path(_arg(cmd, "--out")) / "spyres.stepdump"
            _write(
                out,
                _dump_text(
                    flex_models,
                    None,
                    self.first_diff,
                    self.zone_shift,
                    self.stars,
                    flex=self.header,
                    restart=self.restart,
                ),
            )
            code = 0 if self.status == "ok" else 1
            return code, f"suite=star case={CASE} status={self.status} x=1\n"
        first = int(_arg(cmd, "--first-model"))
        steps = int(_arg(cmd, "--steps"))
        out = pathlib.Path(_arg(cmd, "--out")) / "star" / f"{CASE}.stepdump"
        models = list(range(first, first + steps))
        if self.mesa_restart:
            models = [*models[:2], first, *models[3:]]
        stars = None if self.stars is None else dict.fromkeys(self.stars)
        _write(out, _dump_text(models, first, stars=stars))
        return 0, ""

    def kinds(self) -> list[str]:
        """Returns ``scan``, ``trace``, ``harness`` or ``mesa`` per call."""
        out = []
        for c in self.calls:
            if "harness" in c:
                out.append("harness")
            elif "trace" in c:
                out.append("trace" if "--compare" in c else "scan")
            else:
                out.append("mesa")
        return out


def _bisect(
    tmp: pathlib.Path,
    runner: FakeRunner,
    mesa: bool = True,
    max_window: int = 100,
) -> tb.Bisect:
    return tb.Bisect(
        suite="star",
        case=CASE,
        stage=1,
        work=tmp / "work",
        flex_cmd=["python", "-m", "spyres.cli"],
        flex_env={},
        trace_args=[],
        mesa_cmd=["run_stepdumps"] if mesa else None,
        roots=[(tmp / "bundle", "bundle")],
        max_window=max_window,
        run=runner,
    )


def _bundle(tmp: pathlib.Path, first: int | None, steps: int) -> None:
    start = 1 if first is None else first
    name = "start" if first is None else f"w{first}"
    _write(
        tmp / "bundle" / name / "star" / f"{CASE}.stepdump",
        _dump_text(range(start, start + steps), first),
    )


def test_difference_inside_start_window_is_found_without_mesa_runs(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _bundle(tmp_path, None, 3)
    runner = FakeRunner(first_diff=2)
    assert _bisect(tmp_path, runner).bisect(10) == tb.EXIT_FOUND
    assert runner.kinds() == ["scan", "trace"]
    out = capsys.readouterr().out
    assert "first differing model: 2 (model 1 agrees)" in out
    assert "the timestep differs at this model: CALL dt" in out
    assert f"({2:016X})" in out and f"({2 + SHIFT:016X})" in out


def test_difference_at_first_model_of_run_is_reported_as_such(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _bundle(tmp_path, None, 3)
    runner = FakeRunner(first_diff=1)
    assert _bisect(tmp_path, runner).bisect(10) == tb.EXIT_FOUND
    assert "model: 1 (the first model of the run)" in capsys.readouterr().out


def test_bundle_windows_narrow_then_one_covering_mesa_window_finishes(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _bundle(tmp_path, None, 3)
    for first in (67, 135, 202):
        _bundle(tmp_path, first, 3)
    runner = FakeRunner(first_diff=230)
    assert _bisect(tmp_path, runner).bisect(270) == tb.EXIT_FOUND
    kinds = runner.kinds()
    assert kinds.count("mesa") == 1 and kinds[-2:] == ["mesa", "trace"]
    mesa_cmd = runner.calls[kinds.index("mesa")]
    # The last agreeing bundle model is 204; the window covers 205..270.
    assert _arg(mesa_cmd, "--first-model") == "205"
    assert _arg(mesa_cmd, "--steps") == "66"
    assert "first differing model: 230 (model 229 agrees)" in (
        capsys.readouterr().out
    )


def test_probe_order_starts_nearest_the_middle_of_the_interval(
    tmp_path: pathlib.Path,
) -> None:
    for first in (67, 135, 202):
        _bundle(tmp_path, first, 3)
    runner = FakeRunner(first_diff=136)
    assert _bisect(tmp_path, runner).bisect(270) == tb.EXIT_FOUND
    traced = [_arg(c, "--compare") for c in runner.calls if "--compare" in c]
    assert "w135" in traced[0]
    assert runner.kinds() == ["scan", "trace"]


def test_interval_wider_than_max_window_is_probed_at_its_midpoint(
    tmp_path: pathlib.Path,
) -> None:
    runner = FakeRunner(first_diff=40)
    job = _bisect(tmp_path, runner, max_window=20)
    assert job.bisect(101) == tb.EXIT_FOUND
    firsts = [
        int(_arg(c, "--first-model"))
        for c, k in zip(runner.calls, runner.kinds(), strict=True)
        if k == "mesa"
    ]
    # (0, 101]: midpoint 50 differs at its first model; (0, 50) holds more
    # than 20 models: midpoint 25 agrees through 27; (27, 50) still holds
    # 22: midpoint 38 differs at its third model, 40, after 38 and 39 agree.
    assert firsts == [50, 25, 38]


def test_without_mesa_runner_the_needed_window_is_printed(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = FakeRunner(first_diff=5)
    job = _bisect(tmp_path, runner, mesa=False)
    assert job.bisect(11) == tb.EXIT_NEEDS_MESA
    out = capsys.readouterr().out
    assert "MESA window needed" in out
    assert "--first-model 1 --steps 11" in out
    assert runner.kinds() == ["scan"]


def test_second_run_resumes_from_work_dir_without_repeating_probes(
    tmp_path: pathlib.Path,
) -> None:
    for first in (67, 135, 202):
        _bundle(tmp_path, first, 3)
    first_run = FakeRunner(first_diff=230)
    job = _bisect(tmp_path, first_run, mesa=False)
    assert job.bisect(270) == tb.EXIT_NEEDS_MESA
    n_traces = first_run.kinds().count("trace")
    state = json.loads((tmp_path / "work" / tb.STATE_NAME).read_text())
    # Windows 135 then 202 agree; 67 lies below the interval by then.
    assert len(state["probes"]) == n_traces == 2
    # Make the printed window, as its MESA run would, and resume.
    mesa = FakeRunner(first_diff=230)
    mesa(["run_stepdumps", *job.mesa_command(bw.Window(205, 66, 1, 1))], None)
    second = FakeRunner(first_diff=230)
    assert _bisect(tmp_path, second, mesa=False).bisect(270) == tb.EXIT_FOUND
    assert second.kinds() == ["trace"]


def test_work_dir_of_another_case_is_refused(tmp_path: pathlib.Path) -> None:
    _bundle(tmp_path, None, 3)
    assert _bisect(tmp_path, FakeRunner(5)).bisect(10) == tb.EXIT_FOUND
    other = _bisect(tmp_path, FakeRunner(5))
    other.stage = 2
    assert other.bisect(10) == tb.EXIT_FAILED


def test_agreeing_covering_window_reports_no_difference(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = FakeRunner(first_diff=10_000)
    assert _bisect(tmp_path, runner).bisect(8) == tb.EXIT_NO_DIFFERENCE
    assert "no step-dump difference through model 8" in (
        capsys.readouterr().out
    )


def test_report_names_record_zone_field_and_both_hex_values(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _bundle(tmp_path, None, 3)
    runner = FakeRunner(first_diff=3, zone_shift=True)
    assert _bisect(tmp_path, runner).bisect(10) == tb.EXIT_FOUND
    out = capsys.readouterr().out
    assert "zone in STATE zone 1" in out
    assert "field: lnT" in out
    assert f"({7:016X})" in out and f"({7 + SHIFT:016X})" in out
    assert "the timestep differs" not in out


def test_find_windows_keeps_only_the_stage_and_occurrence(
    tmp_path: pathlib.Path,
) -> None:
    _bundle(tmp_path, None, 3)
    _bundle(tmp_path, 40, 3)
    text = _dump_text(range(50, 53), 50).replace("# stage: 1", "# stage: 2")
    _write(tmp_path / "bundle" / "s2" / "star" / f"{CASE}.stepdump", text)
    roots = [(tmp_path / "bundle", "bundle")]
    ids = [w.window_id for w in bw.find_windows("star", CASE, 1, 1, roots)]
    assert ids == ["s1_k1_m0_n3", "s1_k1_m40_n3"]
    ids = [w.window_id for w in bw.find_windows("star", CASE, 2, 1, roots)]
    assert ids == ["s2_k1_m50_n3"]
    assert bw.find_windows("star", CASE, 1, 2, roots) == []


def test_bounds_update_keeps_agreeing_models_of_differing_window() -> None:
    b = bw.Bounds(0, 100)
    b.update(bw.Probe("a", 10, 12, None, None, ""))
    assert (b.lo, b.hi, b.found()) == (12, 100, False)
    b.update(bw.Probe("b", 60, 62, 60, 0, ""))
    assert (b.lo, b.hi, b.found()) == (12, 60, False)
    b.update(bw.Probe("c", 13, 59, 31, 18, ""))
    assert (b.lo, b.hi, b.found()) == (30, 31, True)


def test_harness_report_first_diverging_step_is_read(
    tmp_path: pathlib.Path,
) -> None:
    rows = {
        "cases": [
            {"suite": "star", "case": "x", "comparison": None},
            {
                "suite": "star",
                "case": CASE,
                "comparison": {"first_diverging_step": 269},
            },
        ]
    }
    path = _write(tmp_path / "h.json", json.dumps(rows))
    assert bw.first_diverging_model(path, "star", CASE) == 269
    with pytest.raises(ValueError, match="no diverging history row"):
        bw.first_diverging_model(path, "star", "x")


def test_trace_bisect_subcommand_parses_target_and_rejects_bad_one() -> None:
    ns = tb.build_parser().parse_args(
        ["star/ns_h", "--work-dir", "w", "--stage", "2"]
    )
    assert (ns.target, ns.stage, ns.max_window) == ("star/ns_h", 2, 100)
    with pytest.raises(SystemExit):
        cli_trace.trace_main(["bisect", "ns_h", "--work-dir", "w"])


def test_flex_restart_record_refuses_the_case_naming_it(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _bundle(tmp_path, None, 3)
    runner = FakeRunner(first_diff=2, restart="RESTART 1 1 84")
    assert _bisect(tmp_path, runner).bisect(10) == tb.EXIT_UNSUPPORTED
    out = capsys.readouterr().out
    assert f"star/{CASE} stage 1 restarts its model numbers" in out
    assert "star 1 model 84 -> 1" in out
    assert not (tmp_path / "work" / tb.STATE_NAME).exists()


def test_mesa_window_with_a_drop_in_numbering_refuses_the_case(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = FakeRunner(first_diff=5, mesa_restart=True)
    assert _bisect(tmp_path, runner).bisect(11) == tb.EXIT_UNSUPPORTED
    assert "MESA dump" in capsys.readouterr().out
    assert runner.kinds() == ["scan", "mesa"]


def test_flex_dump_without_restart_header_needs_assume_no_restarts(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _bundle(tmp_path, None, 3)
    runner = FakeRunner(first_diff=2, header=False)
    assert _bisect(tmp_path, runner).bisect(10) == tb.EXIT_UNSUPPORTED
    assert "--assume-no-restarts" in capsys.readouterr().out
    job = _bisect(tmp_path, FakeRunner(first_diff=2, header=False))
    job.assume_no_restarts = True
    assert job.bisect(10) == tb.EXIT_FOUND


def test_binary_difference_is_the_earliest_model_over_both_stars(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Star 1 differs from model 9, star 2 already from model 6.
    runner = FakeRunner(first_diff=0, stars={1: 9, 2: 6})
    assert _bisect(tmp_path, runner).bisect(11) == tb.EXIT_FOUND
    out = capsys.readouterr().out
    assert "first differing model: 6 (model 5 agrees)" in out
    assert "first divergence: star 2, model #6" in out


def test_first_divergence_by_model_prefers_lower_star_on_a_tie() -> None:
    from spyres.testing.compare import stepdump_compare as sc

    mesa = sc.parse_dump(_dump_text(range(1, 4), 1, stars={1: None, 2: None}))
    flex = sc.parse_dump(_dump_text(range(1, 4), 1, stars={1: 2, 2: 2}))
    div = bw.first_divergence_by_model(mesa, flex)
    assert div is not None and (div.star, div.mesa_model) == (1, 2)


def test_killed_flex_run_with_truncated_dump_fails_and_records_nothing(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _bundle(tmp_path, None, 3)
    runner = FakeRunner(first_diff=99, status="timeout", last_model=1)
    assert _bisect(tmp_path, runner).bisect(10) == tb.EXIT_FAILED
    out = capsys.readouterr().out
    assert "did not finish (status timeout" in out
    assert "first differing model" not in out
    assert not (tmp_path / "work" / tb.STATE_NAME).exists()


def test_flex_run_ended_by_the_engine_compares_as_a_missing_model(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _bundle(tmp_path, None, 3)
    runner = FakeRunner(first_diff=99, status="ok", last_model=2)
    assert _bisect(tmp_path, runner).bisect(10) == tb.EXIT_FOUND
    out = capsys.readouterr().out
    assert "first differing model: 3 (model 2 agrees)" in out
    assert "missing in model" in out


def test_trace_status_reads_the_summary_line() -> None:
    out = "noise\nsuite=star case=x status=oom_killed term=none steps=3\n"
    assert tb.trace_status(out) == "oom_killed"
    assert tb.trace_status("no summary") is None


def test_missing_mesa_dumps_dir_and_unfetched_bundle_are_errors(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("SPYRES_DATA_DIR", str(tmp_path / "data"))
    argv = ["star/ns_h", "--work-dir", str(tmp_path / "w"), "--stage", "1"]
    argv += ["--first-div-model", "5"]
    assert tb.main(argv) == tb.EXIT_FAILED
    assert "bundle mesa_stepdumps is not fetched" in capsys.readouterr().out
    skip = ["--skip-bundle", "mesa_stepdumps", "mesa_stepdump_windows"]
    missing = ["--mesa-dumps", str(tmp_path / "absent")]
    assert tb.main([*argv, *skip, *missing]) == tb.EXIT_FAILED
    assert "is not a directory" in capsys.readouterr().out


def test_run_prefix_wraps_harness_and_trace_commands(
    tmp_path: pathlib.Path,
) -> None:
    _bundle(tmp_path, None, 3)
    runner = FakeRunner(first_diff=2)
    job = _bisect(tmp_path, runner)
    job.run_prefix = ["wrap", "--wait", "--"]
    assert job.bisect(10) == tb.EXIT_FOUND
    assert job.harness_bound([]) is None
    assert all(c[:3] == ["wrap", "--wait", "--"] for c in runner.calls)


def test_scan_restart_in_the_bisected_stage_refuses_before_any_probe(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _bundle(tmp_path, None, 3)
    runner = FakeRunner(first_diff=2, scan_restart="RESTART 1 1 84 1")
    assert _bisect(tmp_path, runner).bisect(10) == tb.EXIT_UNSUPPORTED
    assert "star 1 model 84 -> 1 in stage 1" in capsys.readouterr().out
    assert runner.kinds() == ["scan"]


def test_scan_restart_in_another_stage_does_not_refuse(
    tmp_path: pathlib.Path,
) -> None:
    _bundle(tmp_path, None, 3)
    runner = FakeRunner(first_diff=2, scan_restart="RESTART 1 1 84 2")
    assert _bisect(tmp_path, runner).bisect(10) == tb.EXIT_FOUND


def test_harness_run_by_the_bisect_carries_the_restart_scan(
    tmp_path: pathlib.Path,
) -> None:
    runner = FakeRunner(first_diff=2)
    job = _bisect(tmp_path, runner)
    assert job.harness_bound([]) is None
    assert (tmp_path / "work" / tb.SCAN_NAME).is_file()
    job.scan_restarts()
    assert runner.kinds() == ["harness"]
