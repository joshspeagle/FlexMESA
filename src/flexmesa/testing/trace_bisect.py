# SPDX-License-Identifier: GPL-3.0-or-later
"""``flexmesa trace bisect``: the first model whose step dump differs.

The history harness reports the first model at which a tracked history
column leaves its tolerance (``first_diverging_step``). The step dumps
(``benchmarks/fortran_mesa/stepdumps``) hold the solver records of a window
of models bit for bit, and the first bit-level difference usually comes many
models earlier. This module narrows the interval between the last model
known to agree and the first model known (or, from the harness, assumed) to
differ:

1. The upper bound is the harness's first diverging model ``D`` plus one
   (the history row of model ``D`` is written after its step, so a difference
   in the timestep it chooses first appears in the ``dt`` of model ``D + 1``).
2. MESA dumps already on disk are probed first, nearest the middle of the
   interval first: the start-of-run dump of the ``mesa_stepdumps`` bundle,
   the windows of the ``mesa_stepdump_windows`` bundle, and the windows an
   earlier bisect wrote to its work directory. Each probe runs FlexMESA with
   ``flexmesa trace --compare`` over the same window.
3. When no dump on disk falls in the interval, one MESA window is made: a
   window covering the whole interval when it holds at most
   ``max_window`` models (one MESA run gives the answer), else a short
   window at its midpoint.

A probe whose window agrees moves the lower bound to its last model. A probe
that differs moves the upper bound to the first differing model, and the
lower bound to the model before it when an earlier model of the same window
agrees. The search ends when the two bounds are adjacent, or the differing
model is the first model of the run. It assumes a difference, once present,
persists into later models (a later window cannot agree after an earlier one
differed); a difference that disappears again is reported where it was
found, not necessarily where it began. For a binary the first differing
model is the earliest over both stars.

Windows open at the first crossing of their first model, which is exact only
while a stage's model numbers never restart. A case whose numbering restarts
in-process (a relax phase, then the evolve phase) is refused: FlexMESA's dump
records each drop as a ``RESTART`` record, the harness run (or one scan run)
carries a dump that records them for the whole run, and a drop inside any
window's dump also refuses. A FlexMESA run that was stopped or failed
(timeout, memory limit, worker error) ends the bisect without recording that
window; a run the engine ended early compares as a missing model.

Every command is printed before it runs. The work directory keeps the
harness report, the MESA windows, the FlexMESA dumps and a ``state.json`` of
finished probes, so an interrupted or stopped bisect resumes where it left
off, and the same inputs probe the same windows in the same order.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence

from flexmesa.testing._bisect_windows import (
    Bounds,
    Probe,
    Window,
    choose_known,
    dump_models,
    find_windows,
    first_diverging_model,
    format_result,
    plan_window,
    probe_of,
    restart_evidence,
)

__all__ = [
    "EXIT_FAILED",
    "EXIT_FOUND",
    "EXIT_NEEDS_MESA",
    "EXIT_NO_DIFFERENCE",
    "EXIT_UNSUPPORTED",
    "STATE_NAME",
    "Bisect",
    "Bounds",
    "Probe",
    "Window",
    "build_parser",
    "main",
]

EXIT_FOUND = 0
EXIT_FAILED = 1
EXIT_NEEDS_MESA = 3
EXIT_NO_DIFFERENCE = 4
EXIT_UNSUPPORTED = 5
# Trace outcomes of a run that was stopped or failed, not one the engine
# ended (harness_runner.TraceRunOutcome.status).
KILLED_STATUSES = frozenset({"timeout", "oom_killed", "error"})
STATE_NAME = "state.json"
SCAN_NAME = "restarts.stepdump"
# A first model no run reaches: the dump writes only RESTART records.
_SCAN_FIRST = "1000000000000"
# Printed in place of the directory options when MESA is not run here.
_MESA_PLACEHOLDER = (
    "python",
    "benchmarks/fortran_mesa/stepdumps/run_stepdumps.py",
    "--mesa-dir",
    "$MESA_DIR",
    "--mesasdk-root",
    "$MESASDK_ROOT",
    "--scratch",
    "<overlay scratch>",
)

Runner = Callable[[Sequence[str], dict[str, str] | None], tuple[int, str]]


def _run_printed(
    cmd: Sequence[str], env: dict[str, str] | None
) -> tuple[int, str]:
    """Prints a command, runs it, and echoes and returns its output.

    Args:
        cmd: The command.
        env: Environment additions, printed before the command.

    Returns:
        The exit status and the standard output.
    """
    extra = ""
    if env:
        extra = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        extra += " "
    print(f"$ {extra}{shlex.join(cmd)}", flush=True)
    full = None if not env else {**os.environ, **env}
    lines: list[str] = []
    with subprocess.Popen(
        list(cmd), env=full, stdout=subprocess.PIPE, text=True
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            lines.append(line)
    return proc.returncode, "".join(lines)


def trace_status(stdout: str) -> str | None:
    """Returns the ``status=`` field of ``flexmesa trace``'s summary line.

    Args:
        stdout: Output of one ``flexmesa trace`` run.

    Returns:
        ``ok``, ``timeout``, ``oom_killed``, ``error`` (or another status),
        or ``None`` when no summary line was printed.
    """
    for line in stdout.splitlines():
        if line.startswith("suite=") and " status=" in line:
            return line.split(" status=", 1)[1].split()[0]
    return None


class BisectStop(Exception):
    """Ends a bisect early with an exit status and a message.

    Attributes:
        code: Exit status.
        message: Printed reason.
    """

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclasses.dataclass
class Bisect:
    """One bisect of one case, with its work directory.

    Attributes:
        suite: Suite of the case.
        case: Case name.
        stage: Stage to bisect. Windows open at the first crossing of their
            first model, which is exact only without in-process restarts;
            a case with restarts is refused (see :meth:`probe`).
        work: Work directory.
        flex_cmd: Command prefix running ``flexmesa`` (``python -m
            flexmesa.cli``); ``trace`` and ``harness`` arguments are added.
        flex_env: Environment additions for FlexMESA (``PYTHONPATH``).
        trace_args: Extra ``flexmesa trace`` arguments.
        run_prefix: Command prefix for the harness and trace runs (a
            scheduler wrapper).
        assume_no_restarts: Skip the whole-run restart scan and accept
            FlexMESA dumps without the ``# restarts: recorded`` header (a
            build from before ``RESTART`` records), trusting that the case
            has no in-process restarts. ``RESTART`` records and drops seen
            in a window's dumps still refuse the case.
        mesa_cmd: Command prefix running ``run_stepdumps.py`` with its
            directory options, or ``None`` when MESA windows are not made
            here (the bisect stops and prints the command).
        roots: Directories searched for MESA dumps, besides the work one.
        max_window: See :func:`plan_window`.
        probe_steps: See :func:`plan_window`.
        ignore: Record types or columns left out of the comparison.
        run: Command runner (prints and runs).
    """

    suite: str
    case: str
    stage: int
    work: pathlib.Path
    flex_cmd: list[str]
    flex_env: dict[str, str]
    trace_args: list[str]
    mesa_cmd: list[str] | None
    roots: list[tuple[pathlib.Path, str]]
    run_prefix: list[str] = dataclasses.field(default_factory=list)
    assume_no_restarts: bool = False
    max_window: int = 100
    probe_steps: int = 3
    ignore: frozenset[str] = frozenset()
    run: Runner = _run_printed

    def _state(self) -> dict[str, object]:
        path = self.work / STATE_NAME
        if path.is_file():
            state: dict[str, object] = json.loads(path.read_text("utf-8"))
            return state
        return {}

    def _save(self, state: dict[str, object]) -> None:
        self.work.mkdir(parents=True, exist_ok=True)
        tmp = self.work / (STATE_NAME + ".tmp")
        tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
        tmp.replace(self.work / STATE_NAME)

    def _identity(self) -> dict[str, object]:
        return {
            "case": f"{self.suite}/{self.case}",
            "stage": self.stage,
            "flexmesa": self.flex_cmd,
            "flexmesa_env": self.flex_env,
            "trace_args": self.trace_args,
            "ignore": sorted(self.ignore),
        }

    def harness_bound(self, harness_args: Sequence[str]) -> int | None:
        """Returns the harness's first diverging model, running it if needed.

        Args:
            harness_args: Extra ``flexmesa harness run`` arguments.

        Returns:
            The model, or ``None`` when the harness run failed.
        """
        report = self.work / "harness.json"
        if not report.is_file():
            cmd = [
                *self.run_prefix,
                *self.flex_cmd,
                "harness",
                "run",
                "--cases",
                f"{self.suite}/{self.case}",
                "--numerics-mode",
                "strict",
                "--work-dir",
                str(self.work / "harness"),
                "--json-out",
                str(report),
                *harness_args,
            ]
            self.work.mkdir(parents=True, exist_ok=True)
            self.run(cmd, self._scan_env())
            if not report.is_file():
                return None
        return first_diverging_model(report, self.suite, self.case)

    def _scan_env(self) -> dict[str, str]:
        """Returns the FlexMESA environment with the restart scan on.

        The dump's window never opens, so it holds only the header and the
        ``RESTART`` records of every stage of the run.
        """
        scan = self.work / SCAN_NAME
        scan.unlink(missing_ok=True)
        return {
            **self.flex_env,
            "FLEXMESA_STEPDUMP": str(scan),
            "FLEXMESA_STEPDUMP_FIRST": _SCAN_FIRST,
            "FLEXMESA_STEPDUMP_STEPS": "1",
            "FLEXMESA_STEPDUMP_OCCURRENCE": "1",
            "FLEXMESA_STEPDUMP_STAGE": "0",
        }

    def scan_restarts(self) -> None:
        """Refuses the case when FlexMESA's run restarts the stage's numbering.

        The scan comes from the harness run the bisect made, or else from one
        ``flexmesa trace`` run of the case with the scan on (a full run).

        Raises:
            BisectStop: When the scan run did not finish, the build does not
                record restarts, or the stage restarts.
        """
        scan = self.work / SCAN_NAME
        if not scan.is_file():
            cmd = [
                *self.run_prefix,
                *self.flex_cmd,
                "trace",
                self.suite,
                self.case,
                "--out",
                str(self.work / "scan"),
                *self.trace_args,
            ]
            self.work.mkdir(parents=True, exist_ok=True)
            code, stdout = self.run(cmd, self._scan_env())
            status = trace_status(stdout)
            if status is None or status in KILLED_STATUSES:
                scan.unlink(missing_ok=True)
                raise BisectStop(
                    EXIT_FAILED,
                    "error: the FlexMESA restart scan run did not finish "
                    f"(status {status}, exit {code}); raise --timeout-sec "
                    "or pass --assume-no-restarts",
                )
            if not scan.is_file():
                raise BisectStop(
                    EXIT_FAILED,
                    f"error: the restart scan wrote no {scan} (exit {code})",
                )
        self.check_restarts(scan, "FlexMESA scan", flex_side=True)

    def _mesa_dump(self, w: Window) -> pathlib.Path:
        return (
            self.work
            / "mesa"
            / w.window_id
            / self.suite
            / (f"{self.case}.stepdump")
        )

    def mesa_command(self, w: Window) -> list[str]:
        """Returns the ``run_stepdumps.py`` arguments that make window ``w``.

        Args:
            w: A planned window.

        Returns:
            The window arguments, after :attr:`mesa_cmd` when it is set.
        """
        assert w.first_model is not None
        return [
            *(self.mesa_cmd or _MESA_PLACEHOLDER),
            "--out",
            str(self.work / "mesa" / w.window_id),
            "--stage",
            str(w.stage),
            "--occurrence",
            "1",
            "--first-model",
            str(w.first_model),
            "--steps",
            str(w.steps),
            "--jobs",
            "1",
            "--cases",
            f"{self.suite}/{self.case}",
        ]

    def probe(self, w: Window) -> Probe:
        """Runs FlexMESA over window ``w`` and compares.

        Args:
            w: A window with a MESA dump.

        Returns:
            The probe. A FlexMESA run that the engine ended early (a
            termination before the window's last model) compares as a
            ``missing`` difference.

        Raises:
            BisectStop: When the run was stopped or failed (timeout, memory
                limit, worker error: its dump may be cut short and decides
                nothing), wrote no dump, or the case restarts its model
                numbers in-process.
        """
        assert w.path is not None
        out = self.work / "flex" / w.window_id
        cmd = [
            *self.run_prefix,
            *self.flex_cmd,
            "trace",
            self.suite,
            self.case,
            "--out",
            str(out),
            "--compare",
            str(w.path),
            "--stage",
            str(w.stage),
            "--occurrence",
            "1",
            *self.trace_args,
        ]
        code, stdout = self.run(cmd, self.flex_env)
        status = trace_status(stdout)
        if status is None or status in KILLED_STATUSES:
            raise BisectStop(
                EXIT_FAILED,
                f"error: the FlexMESA run of window {w.window_id} did not "
                f"finish (status {status}, exit {code}); its dump decides "
                "nothing. Raise --timeout-sec or --max-rss-gb and run the "
                "bisect again.",
            )
        flex = out / "flexmesa.stepdump"
        if not flex.is_file():
            raise BisectStop(
                EXIT_FAILED, f"error: FlexMESA wrote no dump (exit {code})"
            )
        self.check_restarts(flex, "FlexMESA", flex_side=True)
        return probe_of(w.window_id, w.path, flex, self.ignore)

    def check_restarts(
        self, path: pathlib.Path, who: str, flex_side: bool = False
    ) -> None:
        """Refuses a case whose model numbers restart in-process.

        A window opens at the first crossing of its first model; with a
        restart (a relax phase, then the evolve phase) that crossing can lie
        in another phase than the harness compares, so the bisect does not
        handle such cases.

        Args:
            path: A step dump.
            who: ``MESA`` or ``FlexMESA``, for the message.
            flex_side: The dump is FlexMESA's, which records every restart
                of the stage (``RESTART``) before and inside the window.

        Raises:
            BisectStop: With :data:`EXIT_UNSUPPORTED` on a restart, or when
                a FlexMESA dump does not record restarts and
                :attr:`assume_no_restarts` is not set.
        """
        found = restart_evidence(path, self.stage)
        if found is not None:
            raise BisectStop(
                EXIT_UNSUPPORTED,
                f"error: {self.suite}/{self.case} stage {self.stage} "
                f"restarts its model numbers in-process ({who} dump {path}: "
                f"{found}); flexmesa trace bisect does not support restarted "
                "numbering. Compare windows by hand with flexmesa trace "
                "--compare --occurrence (stepdumps/README.md).",
            )
        if flex_side and not self.assume_no_restarts:
            with path.open(encoding="utf-8") as fh:
                head = [ln for ln in fh if ln.startswith("#")]
            if "# restarts: recorded\n" not in head:
                raise BisectStop(
                    EXIT_UNSUPPORTED,
                    f"error: the FlexMESA dump {path} does not record "
                    "restarts (a build before RESTART records), so the "
                    "bisect cannot tell whether "
                    f"{self.suite}/{self.case} restarts its model numbers; "
                    "pass --assume-no-restarts if it does not.",
                )

    def bisect(self, upper: int) -> int:
        """Runs the bisection below the harness's first diverging model.

        Args:
            upper: First model assumed to differ (harness model plus one).

        Returns:
            :data:`EXIT_FOUND`, :data:`EXIT_FAILED`,
            :data:`EXIT_NEEDS_MESA` or :data:`EXIT_NO_DIFFERENCE`.
        """
        try:
            return self._bisect(upper)
        except BisectStop as stop:
            print(stop.message)
            return stop.code

    def _bisect(self, upper: int) -> int:
        state = self._state()
        ident = self._identity()
        if state and state.get("identity") != ident:
            print(
                f"error: {self.work} holds a bisect of other inputs "
                f"({state.get('identity')}); use another --work-dir"
            )
            return EXIT_FAILED
        if not self.assume_no_restarts:
            self.scan_restarts()
        raw = state.get("probes", {})
        done: dict[str, Probe] = {}
        if isinstance(raw, dict):
            done = {k: Probe(**v) for k, v in raw.items()}
        bounds = Bounds(0, upper)
        known = find_windows(
            self.suite,
            self.case,
            self.stage,
            1,
            [*self.roots, (self.work / "mesa", "work")],
        )
        spans: list[tuple[Window, tuple[int, int]]] = []
        for w in known:
            assert w.path is not None
            span = dump_models(w.path)
            if span is None:
                continue
            self.check_restarts(w.path, "MESA")
            spans.append((w, span))
            if w.first_model is None:
                bounds.run_first = span[0]
                bounds.lo = max(bounds.lo, span[0] - 1)
        by_id = {w.window_id: w for w, _ in spans}
        print(
            f"bisect {self.suite}/{self.case} stage {self.stage}: models "
            f"({bounds.lo}, {bounds.hi}]; "
            f"{len(spans)} MESA window(s) on disk"
        )
        for pid in sorted(done, key=lambda p: done[p].first):
            bounds.update(done[pid])
        while not bounds.found():
            if bounds.lo >= bounds.hi:
                print(
                    f"no step-dump difference through model {bounds.lo}; "
                    f"the history diverges at model {upper - 1}"
                )
                return EXIT_NO_DIFFERENCE
            known_w = choose_known(spans, set(done), bounds)
            if known_w is not None:
                w = known_w
            else:
                planned = plan_window(
                    bounds,
                    self.stage,
                    1,
                    self.max_window,
                    self.probe_steps,
                )
                if planned.window_id in done:
                    print(f"error: window {planned.window_id} probed twice")
                    return EXIT_FAILED
                path = self._mesa_dump(planned)
                cmd = self.mesa_command(planned)
                if not path.is_file():
                    if self.mesa_cmd is None:
                        print(
                            "MESA window needed (run it, then run this "
                            f"bisect again):\n$ {' '.join(cmd)}"
                        )
                        return EXIT_NEEDS_MESA
                    self.run(cmd, None)
                span = dump_models(path) if path.is_file() else None
                if span is None:
                    print(f"error: MESA wrote no records to {path}")
                    return EXIT_FAILED
                self.check_restarts(path, "MESA")
                w = dataclasses.replace(planned, path=path)
                spans.append((w, span))
                by_id[w.window_id] = w
            probe = self.probe(w)
            done[w.window_id] = probe
            bounds.update(probe)
            verdict = (
                "agrees"
                if probe.div_model is None
                else f"differs from model {probe.div_model}"
            )
            print(
                f"window {w.window_id} (models {probe.first}..{probe.last}) "
                f"{verdict}; interval ({bounds.lo}, {bounds.hi}]"
            )
            self._save(
                {
                    "identity": ident,
                    "probes": {
                        k: dataclasses.asdict(v) for k, v in done.items()
                    },
                }
            )
        print(format_result(bounds, by_id), end="")
        return EXIT_FOUND


def build_parser() -> argparse.ArgumentParser:
    """Returns the ``flexmesa trace bisect`` argument parser."""
    p = argparse.ArgumentParser(
        prog="flexmesa trace bisect",
        description=(
            "Find the first model at which FlexMESA's step dump differs from "
            "MESA 26.4.1's, below the harness's first diverging history row, "
            "by comparing windows of step dumps. Exit status: 0 when the "
            "first differing model is found, 1 on a failed run, 3 when a "
            "MESA window is needed and --mesa-dir is not given (the command "
            "is printed; run it and run the bisect again), 4 when the "
            "windows up to the harness's model agree, 5 when the case "
            "restarts its model numbers in-process (not supported)."
        ),
    )
    p.add_argument("target", help="Case as <suite>/<case>.")
    p.add_argument(
        "--work-dir",
        required=True,
        help="Work directory; a second run with it resumes.",
    )
    p.add_argument(
        "--stage",
        type=int,
        default=None,
        help="Stage to bisect (1-based, as trace --stage). Default: the "
        "last ./rn stage of a star case (the harness compares the final "
        "stage's history), else 1.",
    )
    p.add_argument(
        "--assume-no-restarts",
        action="store_true",
        help="Skip the whole-run restart scan and accept FlexMESA dumps "
        "that do not record restarts (a build from before RESTART records), "
        "trusting that the case does not restart its model numbers "
        "in-process. Without it the scan comes from the harness run the "
        "bisect makes, or else from one extra full FlexMESA run.",
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--first-div-model",
        type=int,
        default=None,
        help="First diverging history model, instead of the harness.",
    )
    src.add_argument(
        "--harness-json",
        default=None,
        help="A 'flexmesa harness run --json-out' report holding the case; "
        "default: run the harness for the case into the work directory.",
    )
    p.add_argument(
        "--flexmesa-src",
        default=None,
        help="PYTHONPATH for the FlexMESA under test (a worktree's src with "
        "its built extension); default: this interpreter's flexmesa.",
    )
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--timeout-sec", type=float, default=1800.0)
    p.add_argument("--max-rss-gb", type=float, default=6.0)
    p.add_argument("--allow-unsupported-controls", action="store_true")
    p.add_argument(
        "--mesa-dumps",
        nargs="*",
        default=[],
        help="More directories holding MESA dumps (<suite>/<case>.stepdump "
        "or <window>/<suite>/<case>.stepdump).",
    )
    p.add_argument(
        "--skip-bundle",
        nargs="*",
        default=[],
        choices=("mesa_stepdumps", "mesa_stepdump_windows"),
        help="Bundles not to search; without this a bundle that is not "
        "fetched is an error.",
    )
    p.add_argument(
        "--run-prefix",
        default="",
        help="Command prefix for the harness and trace runs (a scheduler "
        "wrapper), split as a shell would. On a shared machine pass the "
        "same compute reservation the runs need by hand.",
    )
    p.add_argument("--mesa-dir", default=None)
    p.add_argument("--mesasdk-root", default=None)
    p.add_argument(
        "--mesa-scratch",
        default=None,
        help="run_stepdumps.py --scratch (the overlay is built there once "
        "and reused).",
    )
    p.add_argument(
        "--mesa-prefix",
        default="",
        help="Command prefix for MESA runs (a scheduler wrapper), split as "
        "a shell would.",
    )
    p.add_argument("--max-window", type=int, default=100)
    p.add_argument("--probe-steps", type=int, default=3)
    p.add_argument("--ignore", nargs="*", default=[])
    return p


def _default_stage(suite: str, case: str) -> int:
    """Returns the last ``./rn`` stage of a star case, else 1."""
    if suite != "star":
        return 1
    from flexmesa import _rust
    from flexmesa.testing import harness_runner

    case_dir = harness_runner.resolve_case_dir(suite, case)
    rn = _rust.star_parse_rn_stages(str(case_dir), True)
    return max(1, sum(1 for st in rn if st[0] == "do_one"))


def main(argv: list[str]) -> int:
    """Runs ``flexmesa trace bisect``.

    Args:
        argv: Arguments after ``flexmesa trace bisect``.

    Returns:
        Exit status (see :func:`build_parser`).
    """
    parser = build_parser()
    ns = parser.parse_args(argv)
    suite, _, case = str(ns.target).partition("/")
    if suite not in ("star", "binary", "astero") or not case:
        parser.error("target must be <suite>/<case>")
    if ns.mesa_dir is not None and (
        ns.mesasdk_root is None or ns.mesa_scratch is None
    ):
        parser.error("--mesa-dir needs --mesasdk-root and --mesa-scratch")
    from flexmesa.data import fetch
    from flexmesa.testing import case_manifest

    data = fetch.resolve_data_dir()
    roots: list[tuple[pathlib.Path, str]] = []
    for name in ("mesa_stepdumps", "mesa_stepdump_windows"):
        if name in ns.skip_bundle:
            continue
        if not (data / name).is_dir():
            print(
                f"error: bundle {name} is not fetched ({data / name}); run "
                f"'flexmesa data fetch --bundle {name}' or pass "
                f"--skip-bundle {name}"
            )
            return EXIT_FAILED
        roots.append((data / name, name))
    for d in ns.mesa_dumps:
        if not pathlib.Path(d).is_dir():
            print(f"error: --mesa-dumps {d} is not a directory")
            return EXIT_FAILED
        roots.append((pathlib.Path(d), "--mesa-dumps"))
    mesa_cmd: list[str] | None = None
    if ns.mesa_dir is not None:
        script = (
            case_manifest.repo_root()
            / "benchmarks"
            / "fortran_mesa"
            / "stepdumps"
            / "run_stepdumps.py"
        )
        scratch = pathlib.Path(ns.mesa_scratch).resolve()
        mesa_cmd = [
            *shlex.split(ns.mesa_prefix),
            sys.executable,
            str(script),
            "--mesa-dir",
            ns.mesa_dir,
            "--mesasdk-root",
            ns.mesasdk_root,
            "--scratch",
            str(scratch),
            "--timeout-sec",
            str(int(ns.timeout_sec)),
        ]
        if (scratch / "mesa_overlay").is_dir():
            mesa_cmd.append("--reuse-overlay")
    trace_args = [
        "--numerics-mode",
        "strict",
        "--timeout-sec",
        str(ns.timeout_sec),
        "--max-rss-gb",
        str(ns.max_rss_gb),
    ]
    if ns.allow_unsupported_controls:
        trace_args.append("--allow-unsupported-controls")
    flex_env = {}
    if ns.flexmesa_src is not None:
        flex_env["PYTHONPATH"] = str(pathlib.Path(ns.flexmesa_src).resolve())
    stage = ns.stage if ns.stage is not None else _default_stage(suite, case)
    job = Bisect(
        suite=suite,
        case=case,
        stage=stage,
        work=pathlib.Path(ns.work_dir).resolve(),
        flex_cmd=[ns.python, "-m", "flexmesa.cli"],
        flex_env=flex_env,
        trace_args=trace_args,
        mesa_cmd=mesa_cmd,
        roots=roots,
        run_prefix=shlex.split(ns.run_prefix),
        assume_no_restarts=bool(ns.assume_no_restarts),
        max_window=ns.max_window,
        probe_steps=ns.probe_steps,
        ignore=frozenset(ns.ignore),
    )
    if ns.first_div_model is not None:
        model: int | None = ns.first_div_model
    elif ns.harness_json is not None:
        model = first_diverging_model(
            pathlib.Path(ns.harness_json), suite, case
        )
    else:
        model = job.harness_bound(
            [
                "--timeout-sec",
                str(ns.timeout_sec),
                "--max-rss-gb",
                str(ns.max_rss_gb),
            ]
        )
    if model is None:
        print("error: the harness run wrote no report")
        return EXIT_FAILED
    print(f"harness: first diverging history model {model}")
    return job.bisect(model + 1)
