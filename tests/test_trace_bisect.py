# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of ``flexmesa trace bisect`` (window choice, narrowing, report).

The dumps are synthetic: model ``m`` of MESA has the ``dt`` bits ``m``, and
FlexMESA agrees up to a chosen first differing model, from which its ``dt``
bits are ``m + 2**40``. The command runner is replaced by one that writes
the dumps ``flexmesa trace --compare`` and ``run_stepdumps.py`` would write.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence

import pytest

from flexmesa.testing import _bisect_windows as bw
from flexmesa.testing import trace_bisect as tb
from flexmesa.testing import trace_cli

CASE = "toy"
SHIFT = 1 << 40


def _dump_text(
    models: Sequence[int],
    first: int | None,
    shift_from: int | None = None,
    zone_shift: bool = False,
) -> str:
    head = [
        f"# case: star/{CASE}",
        f"# steps_per_star: {len(models)}",
        f"# first_model: {'first of the run' if first is None else first}",
        "# occurrence: 1",
        "# stage: 1",
        "RUN",
        "NAMES 1 2 2 0 1 lnd lnT",
        "EQNAMES 1 2 equ1 equ2",
    ]
    for m in models:
        differs = shift_from is not None and m >= shift_from
        dt = m + (SHIFT if differs and not zone_shift else 0)
        lnt = 7 + (SHIFT if differs and zone_shift else 0)
        head.append(f"CALL 1 {m} {dt:016X} {0:016X} {0:016X} 1 1")
        head.append(f"STATE 1 {m} 1 {5:016X} {lnt:016X}")
    head.append("DONE")
    return "\n".join(head) + "\n"


def _write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _arg(cmd: Sequence[str], name: str) -> str:
    return cmd[list(cmd).index(name) + 1]


class FakeRunner:
    """Writes the dumps the real commands would write, and logs them."""

    def __init__(self, first_diff: int, zone_shift: bool = False) -> None:
        self.first_diff = first_diff
        self.zone_shift = zone_shift
        self.calls: list[list[str]] = []

    def __call__(self, cmd: Sequence[str], env: dict[str, str] | None) -> int:
        self.calls.append(list(cmd))
        if "trace" in cmd:
            mesa = pathlib.Path(_arg(cmd, "--compare"))
            span = bw.dump_models(mesa)
            assert span is not None
            models = range(span[0], span[1] + 1)
            out = pathlib.Path(_arg(cmd, "--out")) / "flexmesa.stepdump"
            _write(
                out,
                _dump_text(models, None, self.first_diff, self.zone_shift),
            )
            return 0
        first = int(_arg(cmd, "--first-model"))
        steps = int(_arg(cmd, "--steps"))
        out = pathlib.Path(_arg(cmd, "--out")) / "star" / f"{CASE}.stepdump"
        _write(out, _dump_text(range(first, first + steps), first))
        return 0

    def kinds(self) -> list[str]:
        return ["trace" if "trace" in c else "mesa" for c in self.calls]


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
        occurrence=1,
        work=tmp / "work",
        flex_cmd=["python", "-m", "flexmesa.cli"],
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
    assert runner.kinds() == ["trace"]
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
    traced = [_arg(c, "--compare") for c in runner.calls if "trace" in c]
    assert "w135" in traced[0]
    assert runner.kinds() == ["trace"]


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
    assert runner.calls == []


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
        trace_cli.trace_main(["bisect", "ns_h", "--work-dir", "w"])
