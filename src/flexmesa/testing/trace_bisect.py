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
found, not necessarily where it began.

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
)

__all__ = [
    "EXIT_FAILED",
    "EXIT_FOUND",
    "EXIT_NEEDS_MESA",
    "EXIT_NO_DIFFERENCE",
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
STATE_NAME = "state.json"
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

Runner = Callable[[Sequence[str], dict[str, str] | None], int]


def _run_printed(cmd: Sequence[str], env: dict[str, str] | None) -> int:
    """Prints a command, with its environment additions, and runs it."""
    extra = ""
    if env:
        extra = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        extra += " "
    print(f"$ {extra}{shlex.join(cmd)}", flush=True)
    full = None if not env else {**os.environ, **env}
    return subprocess.run(list(cmd), env=full, check=False).returncode


@dataclasses.dataclass
class Bisect:
    """One bisect of one case, with its work directory.

    Attributes:
        suite: Suite of the case.
        case: Case name.
        stage: Stage to bisect.
        occurrence: Occurrence of the window first model.
        work: Work directory.
        flex_cmd: Command prefix running ``flexmesa`` (``python -m
            flexmesa.cli``); ``trace`` and ``harness`` arguments are added.
        flex_env: Environment additions for FlexMESA (``PYTHONPATH``).
        trace_args: Extra ``flexmesa trace`` arguments.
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
    occurrence: int
    work: pathlib.Path
    flex_cmd: list[str]
    flex_env: dict[str, str]
    trace_args: list[str]
    mesa_cmd: list[str] | None
    roots: list[tuple[pathlib.Path, str]]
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
            "occurrence": self.occurrence,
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
            self.run(cmd, self.flex_env)
            if not report.is_file():
                return None
        return first_diverging_model(report, self.suite, self.case)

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
            str(w.occurrence),
            "--first-model",
            str(w.first_model),
            "--steps",
            str(w.steps),
            "--jobs",
            "1",
            "--cases",
            f"{self.suite}/{self.case}",
        ]

    def probe(self, w: Window) -> Probe | None:
        """Runs FlexMESA over window ``w`` and compares.

        Args:
            w: A window with a MESA dump.

        Returns:
            The probe, or ``None`` when FlexMESA wrote no dump.
        """
        assert w.path is not None
        out = self.work / "flex" / w.window_id
        cmd = [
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
            str(w.occurrence),
            *self.trace_args,
        ]
        status = self.run(cmd, self.flex_env)
        flex = out / "flexmesa.stepdump"
        if not flex.is_file():
            print(f"error: FlexMESA wrote no dump (exit {status})")
            return None
        return probe_of(w.window_id, w.path, flex, self.ignore)

    def bisect(self, upper: int) -> int:
        """Runs the bisection below the harness's first diverging model.

        Args:
            upper: First model assumed to differ (harness model plus one).

        Returns:
            :data:`EXIT_FOUND`, :data:`EXIT_FAILED`,
            :data:`EXIT_NEEDS_MESA` or :data:`EXIT_NO_DIFFERENCE`.
        """
        state = self._state()
        ident = self._identity()
        if state and state.get("identity") != ident:
            print(
                f"error: {self.work} holds a bisect of other inputs "
                f"({state.get('identity')}); use another --work-dir"
            )
            return EXIT_FAILED
        raw = state.get("probes", {})
        done: dict[str, Probe] = {}
        if isinstance(raw, dict):
            done = {k: Probe(**v) for k, v in raw.items()}
        bounds = Bounds(0, upper)
        known = find_windows(
            self.suite,
            self.case,
            self.stage,
            self.occurrence,
            [*self.roots, (self.work / "mesa", "work")],
        )
        spans: list[tuple[Window, tuple[int, int]]] = []
        for w in known:
            assert w.path is not None
            span = dump_models(w.path)
            if span is None:
                continue
            spans.append((w, span))
            if w.first_model is None:
                bounds.run_first = span[0]
                bounds.lo = max(bounds.lo, span[0] - 1)
        by_id = {w.window_id: w for w, _ in spans}
        print(
            f"bisect {self.suite}/{self.case} stage {self.stage} occurrence "
            f"{self.occurrence}: models ({bounds.lo}, {bounds.hi}]; "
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
                    self.occurrence,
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
                w = dataclasses.replace(planned, path=path)
                spans.append((w, span))
                by_id[w.window_id] = w
            probe = self.probe(w)
            if probe is None:
                return EXIT_FAILED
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
            "windows up to the harness's model agree."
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
    p.add_argument("--occurrence", type=int, default=1)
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
    roots = [
        (data / "mesa_stepdumps", "mesa_stepdumps"),
        (data / "mesa_stepdump_windows", "mesa_stepdump_windows"),
        *((pathlib.Path(d), "--mesa-dumps") for d in ns.mesa_dumps),
    ]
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
        occurrence=ns.occurrence,
        work=pathlib.Path(ns.work_dir).resolve(),
        flex_cmd=[ns.python, "-m", "flexmesa.cli"],
        flex_env=flex_env,
        trace_args=trace_args,
        mesa_cmd=mesa_cmd,
        roots=roots,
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
