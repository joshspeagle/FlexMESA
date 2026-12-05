# SPDX-License-Identifier: GPL-3.0-or-later
"""Guarded execution and verdict evaluation for upstream MESA trajectories.

Executes ``star``, ``binary``, and ``astero`` test-suite cases with optional
wall-clock and resident-memory limits while preserving incrementally flushed
``LOGS/history.data`` and ``binary_history.data`` files on disk, then evaluates
verdicts against ``case_manifest.toml`` and ``known_gaps.toml``.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

from spyres import _dispatch, _rust, _stage_logs_runner
from spyres.data import fetch
from spyres.testing.compare import history_compare
from spyres.testing.harness import (
    baseline_regression,
    case_manifest,
    early_stop,
    regenerated_inputs,
    testhub_counters,
)
from spyres.testing.harness._case_verdict import (
    CaseHarnessRecord,
    TraceRunOutcome,
    _sanitize_error_message,
    count_unsupported_controls,
    evaluate_case_record,
    extract_reference_run_stats,
    is_unsupported_controls_rejection,
    load_full_reference_history,
    numbered_track_files,
    resolve_binary_component_reference_paths,
    resolve_full_reference_case_dir,
    resolve_full_reference_history_path,
    resolve_full_reference_history_paths,
    resolve_reference_history_path,
)

__all__ = [
    "STEP_OVERRUN_STATUS",
    "CaseHarnessRecord",
    "TraceRunOutcome",
    "_sanitize_error_message",
    "count_unsupported_controls",
    "evaluate_case_record",
    "extract_reference_run_stats",
    "history_model_span",
    "history_steps",
    "is_unsupported_controls_rejection",
    "load_full_reference_history",
    "locate_track_histories",
    "locate_written_history",
    "proc_rss_gb",
    "resolve_binary_component_reference_paths",
    "resolve_case_dir",
    "resolve_effective_numerics_mode",
    "resolve_full_reference_case_dir",
    "resolve_full_reference_history_path",
    "resolve_full_reference_history_paths",
    "resolve_mesa_test_root",
    "resolve_reference_history_path",
    "run_case_with_diagnostic",
    "run_trace_inprocess",
    "run_traced_case",
]


def resolve_effective_numerics_mode(
    numerics_mode: str | None = None,
) -> str:
    """Resolve effective ``"strict"``/``"fast"`` mode from arg, env, or process.

    Args:
        numerics_mode: Optional explicit mode override (``"strict"`` or
            ``"fast"``). When ``None``, inspects ``SPYRES_NUMERICS_MODE``
            and falls back to :func:`spyres.get_numerics_mode`.

    Returns:
        Canonical lowercase mode string (``"strict"`` or ``"fast"``).

    Raises:
        ValueError: If ``numerics_mode`` or ``SPYRES_NUMERICS_MODE`` is not
            ``"strict"`` or ``"fast"``.
    """
    if numerics_mode is not None:
        return _dispatch.validate_numerics_mode(numerics_mode)
    env_raw = os.environ.get("SPYRES_NUMERICS_MODE", "").strip()
    if env_raw:
        return _dispatch.validate_numerics_mode(
            env_raw, label="SPYRES_NUMERICS_MODE"
        )
    return _dispatch.validate_numerics_mode(
        str(_dispatch.get_numerics_mode()), label="active numerics_mode"
    )


def resolve_mesa_test_root(
    mesa_dir: pathlib.Path | str | None = None,
) -> pathlib.Path:
    """Locate and validate the unpacked MESA test-suite root directory.

    Args:
        mesa_dir: Optional explicit root directory path.

    Returns:
        Resolved ``pathlib.Path`` containing ``star/test_suite``.

    Raises:
        FileNotFoundError: If the resolved directory does not contain
            ``star/test_suite``.
    """
    cand = fetch.resolve_mesa_test_inputs_dir(mesa_dir)
    if (cand / "star" / "test_suite").is_dir():
        return cand
    if mesa_dir is None:
        fallback = (
            pathlib.Path.home() / ".cache" / "spyres" / "mesa_test_inputs"
        )
        if (fallback / "star" / "test_suite").is_dir():
            return fallback.resolve()
    msg = (
        f"MESA test inputs not found at {cand}; set MESA_DIR or run "
        "'spyres data fetch --include-test-inputs'"
    )
    raise FileNotFoundError(msg)


def resolve_case_dir(
    suite: str,
    case_or_path: str,
    mesa_dir: pathlib.Path | str | None = None,
) -> pathlib.Path:
    """Resolve a case name or filesystem path to an existing directory.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case_or_path: Case directory name (such as ``"1.3M_ms_high_Z"``) or
            explicit directory path.
        mesa_dir: Optional MESA test-inputs root override.

    Returns:
        Resolved ``pathlib.Path`` to the case directory. For a case name whose
        manifest entry declares ``[[cases.regenerated_inputs]]``, a staged
        copy with those files replaced (``DECISIONS #93``); an explicit
        directory path is returned as given.

    Raises:
        FileNotFoundError: If the target case directory does not exist, the
            case manifest is not found, or a declared regenerated input is
            missing.
        ValueError: If a regenerated input's SHA-256 differs from the
            manifest.
    """
    direct = pathlib.Path(case_or_path)
    if direct.is_dir() and (
        (direct / "rn").is_file() or any(direct.glob("inlist*"))
    ):
        return direct.resolve()
    base = resolve_mesa_test_root(mesa_dir)
    target = base / suite / "test_suite" / case_or_path
    if not target.is_dir():
        raise FileNotFoundError(f"missing {suite} case directory: {target}")
    target = target.resolve()
    manifest_path = case_manifest.default_manifest_path()
    if not manifest_path.is_file():
        # Without the manifest nothing says whether the case replaces a
        # shipped input (DECISIONS #93), so the shipped directory is not a
        # safe answer.
        raise FileNotFoundError(
            f"case manifest not found at {manifest_path}: cannot tell "
            f"whether {suite}/{case_or_path} declares regenerated inputs; "
            "run from a SPYRES checkout or pass the case directory path"
        )
    entry = (
        case_manifest.load_case_manifest(manifest_path)
        .by_key()
        .get((suite, case_or_path))
    )
    if entry is None or not entry.regenerated_inputs:
        return target
    return regenerated_inputs.stage_case_dir(
        suite, target, entry.regenerated_inputs, case_manifest.repo_root()
    )


def _proc_rss_kb(pid: int) -> int:
    status_file = pathlib.Path(f"/proc/{pid}/status")
    if status_file.is_file():
        try:
            for line in status_file.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
        except (OSError, ValueError, IndexError):
            return 0
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return int(out) if out else 0
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def proc_rss_gb(pid: int) -> float:
    """Return the resident set size of ``pid`` in gigabytes (``GB``).

    Args:
        pid: Operating-system process identifier.

    Returns:
        Resident memory in ``GB`` (``0.0`` if the process has exited).
    """
    return _proc_rss_kb(pid) / 1.0e6


#: Seconds between polls of a running case by its monitor (``DECISIONS #69``).
MONITOR_INTERVAL_SEC = 10.0
#: File names of the per-track ``astero`` search histories (``#430``).
RUN_TRACK_GLOB = "sample_[0-9][0-9][0-9][0-9]_history.data"
RUN_TRACK_RE = re.compile(r"^sample_(\d{4})_history\.data$")


def stage_model_numbers(rep: dict[str, Any]) -> tuple[int, ...]:
    """Return the model number at the end of each stage of a trace report.

    Args:
        rep: Report of a ``star`` trace (``stages[*].model_number``).

    Returns:
        The per-stage model numbers; empty for reports without stages.
    """
    return tuple(
        int(st["model_number"])
        for st in rep.get("stages", ())
        if "model_number" in st
    )


#: File-system timestamps trail ``time.time_ns()`` by a few milliseconds.
_MTIME_SLACK_NS = 2_000_000_000


def stage_progress(
    suite: str,
    case_dir: pathlib.Path,
    skip_optional: bool,
    started_ns: int,
    completed: tuple[int, ...] | None,
) -> tuple[int, int | None]:
    """Return the stages of a ``star`` case and the stage a run ended in.

    A run that returned its report names its stages itself. A run cut off by
    a budget or an error did not, so the stage is read from the stage output
    models of the ``rn`` script: stage ``k`` is complete when its ``.mod``
    was written after the run started (within a 2 s timestamp slack), and
    the run ended in the first stage whose declared ``.mod`` is missing or
    older.

    Args:
        suite: Suite name; only ``"star"`` has stages.
        case_dir: Upstream case directory holding the stage output models.
        skip_optional: Whether the run skipped the optional stages.
        started_ns: Wall-clock start of the run (``time.time_ns()``).
        completed: Model number at the end of each completed stage from the
            run report, or ``None`` when the run returned no report.

    Returns:
        ``(stages_total, stage_reached)``. ``stages_total`` is ``0`` for a
        case with at most one stage, and ``stage_reached`` is the 1-based
        stage the run ended in, or ``None`` when the run does not establish
        it (a stage without a declared output model decides nothing).
    """
    if suite != "star":
        return 0, None
    try:
        rn = _rust.star_parse_rn_stages(str(case_dir), skip_optional)
    except (ValueError, RuntimeError, OSError):
        return 0, None
    stages = [st for st in rn if st[0] == "do_one"]
    total = len(stages)
    if total <= 1:
        return 0, None
    if completed is not None:
        return total, min(len(completed), total) if completed else total
    for idx, (_, _, out_mod) in enumerate(stages):
        if not out_mod:
            return total, None
        written = case_dir / out_mod
        try:
            fresh = written.stat().st_mtime_ns >= started_ns - _MTIME_SLACK_NS
        except OSError:
            fresh = False
        if not fresh:
            return total, idx + 1
    return total, total


def _opt_int(value: Any) -> int | None:
    """Return ``int(value)``, or ``None`` when the run report has no value."""
    return None if value is None else int(value)


def _sole_history(out_target: pathlib.Path) -> bool:
    """Return whether exactly one ``history.data`` exists under the output.

    A partial history decides nothing when several stages wrote their own
    file, because the final comparison reads the last one.
    """
    if not out_target.is_dir():
        return False
    return (
        sum(
            1
            for p in out_target.rglob("history.data")
            if "stage_logs" not in p.relative_to(out_target).parts
        )
        == 1
    )


#: Bytes read from the end of a history file to find its last row.
_TAIL_BYTES = 65536

#: Run status of a case stopped by the step cap (``DECISIONS #90``).
STEP_OVERRUN_STATUS = baseline_regression.STEP_OVERRUN_STATUS


def history_model_span(path: pathlib.Path) -> tuple[int, int] | None:
    """Return the first and last ``model_number`` of a history file.

    Reads only the column-name line (line 6 of MESA's six-line header), the
    first data row and the end of the file, so polling a long history stays
    cheap. A row still being written (no trailing newline) is ignored.

    Args:
        path: A ``history.data`` or ``binary_history.data`` file.

    Returns:
        ``(first, last)`` model numbers, or ``None`` when the file has no
        ``model_number`` column or no complete data row yet.
    """

    def model_of(line: bytes, names: list[bytes], col: int) -> int | None:
        fields = line.split()
        if len(fields) != len(names):
            return None
        try:
            return round(float(fields[col]))
        except ValueError:
            return None

    try:
        with path.open("rb") as fh:
            header = [fh.readline() for _ in range(6)]
            names = header[5].split()
            if b"model_number" not in names:
                return None
            col = names.index(b"model_number")
            body_start = fh.tell()
            first_line = fh.readline()
            size = path.stat().st_size
            fh.seek(max(body_start, size - _TAIL_BYTES))
            tail = fh.read()
    except (OSError, IndexError):
        return None
    if not first_line.endswith(b"\n"):
        return None
    first = model_of(first_line, names, col)
    if first is None:
        return None
    for line in reversed(tail.split(b"\n")[:-1]):
        last = model_of(line, names, col)
        if last is not None:
            return first, last
    return None


def history_steps(path: pathlib.Path) -> int | None:
    """Return the steps a history records: last minus first model, plus one.

    A stage that starts from a loaded model writes its first row at the
    loaded model number plus one, so this counts the steps of that stage
    alone (``DECISIONS #90``).

    Args:
        path: A ``history.data`` or ``binary_history.data`` file.

    Returns:
        The step count, or ``None`` when the file has no complete row.
    """
    span = history_model_span(path)
    return None if span is None else span[1] - span[0] + 1


def _clear_stale_history_outputs(
    out_target: pathlib.Path,
    is_logs_dir: bool,
) -> None:
    if not is_logs_dir:
        out_target.unlink(missing_ok=True)
        return
    if not out_target.is_dir():
        return
    stage_logs_dir = out_target / "stage_logs"
    if stage_logs_dir.is_dir():
        shutil.rmtree(stage_logs_dir)
    for name in (
        "history.data",
        history_compare.MAP_HISTORY_NAME,
        "binary_history.data",
        RUN_TRACK_GLOB,
    ):
        for stale in out_target.rglob(name):
            if stale.is_file():
                stale.unlink(missing_ok=True)


def locate_track_histories(
    out_target: pathlib.Path,
    is_logs_dir: bool,
) -> tuple[pathlib.Path, ...]:
    """Locate the per-track histories of an ``astero`` search run (``#430``).

    The ``astero`` driver writes every track it evolves to
    ``<astero_results_directory>/sample_NNNN_history.data``, numbering
    tracks from 1 in evaluation order whether or not the search accepted
    them, while MESA keeps only the last track in ``LOGS/history.data``.

    Args:
        out_target: Output file or root directory passed to the tracer.
        is_logs_dir: True when ``out_target`` is a directory root.

    Returns:
        Track histories ordered by track number; empty when there are none.

    Raises:
        ValueError: If track histories sit in more than one directory or
            their numbers are not exactly ``1..N``.
    """
    if not is_logs_dir or not out_target.is_dir():
        return ()
    dirs = {p.parent for p in out_target.rglob(RUN_TRACK_GLOB) if p.is_file()}
    if not dirs:
        return ()
    if len(dirs) > 1:
        raise ValueError(
            f"track histories in {len(dirs)} directories under {out_target}"
        )
    return numbered_track_files(dirs.pop(), RUN_TRACK_RE)


def locate_written_history(
    suite: str,
    out_target: pathlib.Path,
    is_logs_dir: bool,
) -> pathlib.Path | None:
    """Locate the emitted history file, including partial interrupted tracks.

    Selects the most recently modified history file under ``out_target`` so
    multi-stage cases whose final stage uses a custom ``log_directory`` win
    over preliminary stages.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        out_target: Output file or root directory passed to the tracer.
        is_logs_dir: True when ``out_target`` is a directory root.

    Returns:
        Path to the non-empty history file if present, else ``None``.
    """
    if not is_logs_dir:
        if out_target.is_file() and out_target.stat().st_size > 0:
            return out_target
        return None
    if not out_target.is_dir():
        return None

    if suite == "binary":
        primary = out_target / "binary_history.data"
        pattern = "binary_history.data"
    else:
        primary = out_target / "LOGS" / "history.data"
        pattern = "history.data"

    candidates = [
        p
        for p in out_target.rglob(pattern)
        if p.is_file()
        and p.stat().st_size > 0
        and not p.name.startswith("sample_")
        and "stage_logs" not in p.relative_to(out_target).parts
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda p: (p.stat().st_mtime_ns, p == primary),
    )


def _extract_run_history_telemetry(
    hist: pathlib.Path | None,
    suite: str,
) -> tuple[int, int | None, int | None, float | None]:
    """Return ``(rows, retries, iters_sum, mean_iters)`` from ``hist``."""
    if hist is None or not hist.is_file():
        return 0, None, None, None
    try:
        tbl = history_compare.load_run_history(hist)
    except (ValueError, OSError):
        return 0, None, None, None
    stats = history_compare.extract_history_run_stats(tbl, suite)
    retries = stats.retries
    iters_sum = stats.iters_sum
    mean_iters = stats.mean_iters
    if suite == "binary" and (retries is None or iters_sum is None):
        logs1 = hist.parent / "LOGS1" / "history.data"
        if logs1.is_file():
            try:
                c_tbl = history_compare.load_history_file(logs1)
                c_stats = history_compare.extract_history_run_stats(
                    c_tbl, "star"
                )
                if retries is None:
                    retries = c_stats.retries
                if iters_sum is None:
                    iters_sum = c_stats.iters_sum
                    mean_iters = c_stats.mean_iters
            except (ValueError, OSError):
                pass
    return tbl.num_rows, retries, iters_sum, mean_iters


def load_extras_factory(spec: str | None) -> Any:
    """Resolve an ``'module.path:callable'`` test-side extras factory spec."""
    raw = (spec or "").strip()
    if not raw:
        return None
    if ":" not in raw:
        raise ValueError(
            f"extras_factory must use 'module:callable' syntax, got {spec!r}"
        )
    mod_name, attr_name = raw.split(":", 1)
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError:
        candidates = [
            pathlib.Path.cwd(),
            pathlib.Path(__file__).resolve().parents[4],
        ]
        for cand in candidates:
            if (cand / "tests").is_dir():
                s_cand = str(cand)
                if s_cand not in sys.path:
                    sys.path.insert(0, s_cand)
        mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)


def run_trace_inprocess(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = False,
    write_profiles: bool = False,
    is_logs_dir: bool = True,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras_factory: str | None = None,
    extras: Any = None,
) -> dict[str, Any]:
    """Invoke the compiled Safe Rust tracer directly in the current process.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case_dir: Path to the upstream case directory.
        out_target: Output directory or explicit history file path.
        max_steps: Optional non-negative per-stage step cap.
        skip_optional: Skip optional multi-stage setup stages when True.
        respect_intervals: Honor ``history_interval`` instead of every step.
        write_profiles: Enable writing radial ``profileN.data`` files.
        is_logs_dir: Treat ``out_target`` as a root directory when True.
        numerics_mode: Arithmetic mode (``"strict"`` or ``"fast"``; defaults
            to active ``SPYRES_NUMERICS_MODE`` / process mode).
        allow_unsupported_controls: Bypass strict namelist rejection of
            unread, unused, or unimplemented MESA controls when True.
        extras_factory: Optional ``'module:callable'`` specification returning
            test-side extras handlers from ``(suite, case_dir)``.
        extras: Explicit pre-built test-side extras callback object; overrides
            ``extras_factory`` when provided.

    Returns:
        Raw telemetry dictionary returned by ``spyres._rust``.

    Raises:
        ValueError: If ``max_steps < 0``, ``numerics_mode`` is invalid,
            ``suite`` is unknown, or ``"astero"`` extras lack ``set_param``
            or ``set_constraint_value``.
    """
    if max_steps is not None and max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}")
    eff_mode = resolve_effective_numerics_mode(numerics_mode)
    if is_logs_dir:
        out_target.mkdir(parents=True, exist_ok=True)
    else:
        out_target.parent.mkdir(parents=True, exist_ok=True)

    factory: Any = None
    if extras is None and extras_factory:
        factory = load_extras_factory(extras_factory)

    c_str = str(case_dir)
    o_str = str(out_target)
    if suite == "star":
        return _stage_logs_runner.run_star_case_with_stage_logs(
            case_dir,
            out_target,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=write_profiles,
            is_logs_dir=is_logs_dir,
            numerics_mode=eff_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            extras=extras,
            extras_resolver=(
                (lambda cdir: factory(suite, cdir))
                if factory is not None
                else None
            ),
        )
    resolved_extras = extras
    if resolved_extras is None and factory is not None:
        resolved_extras = factory(suite, case_dir)
    if suite == "binary":
        return dict(
            _rust.trace_binary_case(
                c_str,
                o_str,
                max_steps=max_steps,
                respect_intervals=respect_intervals,
                is_logs_dir=is_logs_dir,
                numerics_mode=eff_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                extras=resolved_extras,
            )
        )
    if suite == "astero":
        return dict(
            _rust.trace_astero_case(
                c_str,
                o_str,
                max_steps_per_stage=max_steps,
                skip_optional=skip_optional,
                respect_intervals=respect_intervals,
                write_profiles=write_profiles,
                is_logs_dir=is_logs_dir,
                numerics_mode=eff_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                extras=resolved_extras,
            )
        )
    raise ValueError(f"unsupported suite {suite!r}")


_RUST_WORKER_BOOTSTRAP = "\n".join(
    [
        "import argparse, json, os, pathlib",
        "from spyres import _rust, _stage_logs_runner",
        "p = argparse.ArgumentParser(prog='spyres-trace-worker')",
        "p.add_argument('_tag')",
        "p.add_argument('suite')",
        "p.add_argument('case_dir')",
        "p.add_argument('out_target')",
        "p.add_argument('meta_json')",
        "g = p.add_mutually_exclusive_group(required=True)",
        "g.add_argument('--is-logs-dir', action='store_true')",
        "g.add_argument('--explicit-file', action='store_true')",
        "p.add_argument('--max-steps', type=int, default=None)",
        "p.add_argument('--full-stages', action='store_true')",
        "p.add_argument('--respect-intervals', action='store_true')",
        "p.add_argument('--write-profiles', action='store_true')",
        "p.add_argument('--numerics-mode', choices=('strict', 'fast'),",
        "               default='strict')",
        "p.add_argument('--allow-unsupported-controls', action='store_true')",
        "ns = p.parse_args()",
        "if ns.max_steps is not None and ns.max_steps < 0:",
        "    raise ValueError(f'max_steps must be >= 0, got {ns.max_steps}')",
        "out = pathlib.Path(ns.out_target)",
        "(out if ns.is_logs_dir else out.parent).mkdir(",
        "    parents=True, exist_ok=True",
        ")",
        "if ns.suite == 'star':",
        "    rep = _stage_logs_runner.run_star_case_with_stage_logs(",
        "        pathlib.Path(ns.case_dir), out,",
        "        max_steps=ns.max_steps,",
        "        skip_optional=not ns.full_stages,",
        "        respect_intervals=ns.respect_intervals,",
        "        write_profiles=ns.write_profiles,",
        "        is_logs_dir=bool(ns.is_logs_dir),",
        "        numerics_mode=ns.numerics_mode,",
        "        allow_unsupported_controls=bool(",
        "            ns.allow_unsupported_controls",
        "        ),",
        "    )",
        "elif ns.suite == 'binary':",
        "    rep = dict(_rust.trace_binary_case(",
        "        ns.case_dir, ns.out_target,",
        "        max_steps=ns.max_steps,",
        "        respect_intervals=ns.respect_intervals,",
        "        is_logs_dir=bool(ns.is_logs_dir),",
        "        numerics_mode=ns.numerics_mode,",
        "        allow_unsupported_controls=bool(",
        "            ns.allow_unsupported_controls",
        "        ),",
        "        extras=None,",
        "    ))",
        "elif ns.suite == 'astero':",
        "    rep = dict(_rust.trace_astero_case(",
        "        ns.case_dir, ns.out_target,",
        "        max_steps_per_stage=ns.max_steps,",
        "        skip_optional=not ns.full_stages,",
        "        respect_intervals=ns.respect_intervals,",
        "        write_profiles=ns.write_profiles,",
        "        is_logs_dir=bool(ns.is_logs_dir),",
        "        numerics_mode=ns.numerics_mode,",
        "        allow_unsupported_controls=bool(",
        "            ns.allow_unsupported_controls",
        "        ),",
        "    ))",
        "else:",
        "    raise ValueError(f'unsupported suite {ns.suite!r}')",
        "rss_kb = 0",
        "try:",
        "    txt = pathlib.Path(f'/proc/{os.getpid()}/status').read_text(",
        "        encoding='utf-8'",
        "    )",
        "    for line in txt.splitlines():",
        "        if line.startswith('VmRSS:'):",
        "            parts = line.split()",
        "            if len(parts) >= 2 and parts[1].isdigit():",
        "                rss_kb = int(parts[1])",
        "            break",
        "except OSError:",
        "    pass",
        "payload = {",
        "    'termination_code': rep.get('termination_code', ''),",
        "    'total_steps': int(rep.get('total_steps', 0)),",
        "    'stage_steps': [",
        "        int(st['model_number'])",
        "        for st in rep.get('stages', ())",
        "        if 'model_number' in st",
        "    ],",
        "    'stage_counters': [",
        "        {k: st.get(k) for k in (",
        "            'inlist_name', 'model_number', 'num_retries',",
        "            'total_num_solver_iterations', 'total_num_solver_calls',",
        "        )}",
        "        for st in rep.get('stages', ())",
        "        if 'num_retries' in st",
        "    ],",
        "    'total_retries': int(",
        "        rep.get('total_retries', rep.get('binary_retries', 0))",
        "    ),",
        "    'rss_gb': rss_kb / 1.0e6,",
        "}",
        "for key in ('status', 'error', 'error_message'):",
        "    if rep.get(key) is not None:",
        "        payload[key] = str(rep[key])",
        "for key in ('star1_final_model_number', 'star1_retries'):",
        "    if rep.get(key) is not None:",
        "        payload[key] = int(rep[key])",
        "pathlib.Path(ns.meta_json).write_text(",
        "    json.dumps(payload, allow_nan=False), encoding='utf-8'",
        ")",
    ]
)


def _build_worker_env(
    worker_tmp: pathlib.Path,
    numerics_mode: str,
    *,
    rust_only: bool = False,
) -> dict[str, str]:
    env = os.environ.copy()
    src_root = str(pathlib.Path(__file__).resolve().parents[3])
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{src_root}{os.pathsep}{existing_py}" if existing_py else src_root
    )
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.setdefault("PYTHONWARNINGS", "ignore::RuntimeWarning:runpy")
    env["SPYRES_NUMERICS_MODE"] = numerics_mode
    if rust_only:
        env["SPYRES_WORKER_RUST_ONLY"] = "1"
    else:
        env.pop("SPYRES_WORKER_RUST_ONLY", None)
    # Data that upstream locates through environment variables (the OP mono
    # data, `star/job/run_star_support.f90:407-417`) comes from the installed
    # on-demand bundles unless the caller already set the variable.
    for var, path in fetch.bundle_environment().items():
        if not env.get(var, "").strip():
            env[var] = path
    tmp_str = str(worker_tmp)
    env["TMPDIR"] = tmp_str
    env["TEMP"] = tmp_str
    env["TMP"] = tmp_str
    return env


def _kill_worker_group(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.kill()
    proc.wait()


def _has_active_extras_handler(
    suite: str,
    case_dir: pathlib.Path,
    extras_factory: str | None,
) -> bool:
    """Return True when ``extras_factory`` resolves to a live handler."""
    if not extras_factory or not extras_factory.strip():
        return False
    try:
        factory = load_extras_factory(extras_factory)
        return factory is not None and factory(suite, case_dir) is not None
    except (AttributeError, ImportError, ValueError):
        # Defer malformed factory diagnostics to the normal worker path.
        return True


def _run_traced_worker(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    is_logs_dir: bool,
    numerics_mode: str,
    allow_unsupported_controls: bool,
    extras_factory: str | None,
    timeout_sec: float | None,
    max_rss_gb: float | None,
    t0: float,
    started_ns: int = 0,
    monitor: early_stop.RunMonitor | None = None,
    monitor_interval_sec: float = MONITOR_INTERVAL_SEC,
    step_cap: int | None = None,
) -> TraceRunOutcome:
    case_name = case_dir.name
    with tempfile.TemporaryDirectory(prefix="spyres_worker_") as meta_dir:
        meta_root = pathlib.Path(meta_dir)
        worker_tmp = meta_root / "tmp"
        worker_tmp.mkdir(parents=True, exist_ok=True)
        meta_json = meta_root / "result.json"
        stderr_path = meta_root / "stderr.log"
        # The worker's terminal output is kept for cases whose artifact
        # declares a stdout reference (#925), then echoed as before.
        stdout_path = meta_root / "stdout.log"

        use_rust_only = not _has_active_extras_handler(
            suite, case_dir, extras_factory
        )
        if use_rust_only:
            cmd = [
                sys.executable,
                "-c",
                _RUST_WORKER_BOOTSTRAP,
                "_worker",
                suite,
                str(case_dir),
                str(out_target),
                str(meta_json),
                "--is-logs-dir" if is_logs_dir else "--explicit-file",
                "--numerics-mode",
                numerics_mode,
            ]
        else:
            cmd = [
                sys.executable,
                "-m",
                "spyres.testing.harness.trace_cli",
                "_worker",
                suite,
                str(case_dir),
                str(out_target),
                str(meta_json),
                "--is-logs-dir" if is_logs_dir else "--explicit-file",
                "--numerics-mode",
                numerics_mode,
            ]
        if max_steps is not None:
            cmd.extend(["--max-steps", str(max_steps)])
        if not skip_optional:
            cmd.append("--full-stages")
        if respect_intervals:
            cmd.append("--respect-intervals")
        if write_profiles:
            cmd.append("--write-profiles")
        if allow_unsupported_controls:
            cmd.append("--allow-unsupported-controls")
        if not use_rust_only and extras_factory:
            cmd.extend(["--extras-factory", extras_factory])

        cap_kb = int(max_rss_gb * 1.0e6) if max_rss_gb is not None else None
        peak_kb = 0
        kill_status = ""
        stop_message = ""
        next_poll = t0 + monitor_interval_sec
        worker_env = _build_worker_env(
            worker_tmp, numerics_mode, rust_only=use_rust_only
        )

        with (
            stderr_path.open("w", encoding="utf-8") as err_fh,
            stdout_path.open("w", encoding="utf-8") as out_fh,
            subprocess.Popen(
                cmd,
                stdout=out_fh,
                stderr=err_fh,
                env=worker_env,
                start_new_session=(os.name == "posix"),
            ) as proc,
        ):
            try:
                while proc.poll() is None:
                    peak_kb = max(peak_kb, _proc_rss_kb(proc.pid))
                    elapsed = time.monotonic() - t0
                    if timeout_sec is not None and elapsed > timeout_sec:
                        kill_status = "timeout"
                    elif cap_kb is not None and peak_kb > cap_kb:
                        kill_status = "oom_killed"
                    elif (monitor is not None or step_cap is not None) and (
                        time.monotonic() >= next_poll
                    ):
                        next_poll = time.monotonic() + monitor_interval_sec
                        live = locate_written_history(
                            suite, out_target, is_logs_dir
                        )
                        taken = (
                            history_steps(live)
                            if step_cap is not None and live is not None
                            else None
                        )
                        request = (
                            monitor(live)
                            if monitor is not None
                            and live is not None
                            and _sole_history(out_target)
                            else None
                        )
                        if (
                            taken is not None
                            and step_cap is not None
                            and (taken > step_cap)
                        ):
                            # The newest history is the stage now running;
                            # its steps are counted from its first row, so
                            # a stage loaded at a high model number is not
                            # credited with earlier models (DECISIONS #90).
                            kill_status = STEP_OVERRUN_STATUS
                            stop_message = (
                                f"step overrun: {taken} steps in the running "
                                f"history passed the step cap {step_cap}"
                            )
                        elif request is not None:
                            kill_status = request.status
                            stop_message = request.message
                    if kill_status:
                        _kill_worker_group(proc)
                        break
                    try:
                        proc.wait(timeout=0.2)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                _kill_worker_group(proc)
            retcode = proc.returncode

        wall = time.monotonic() - t0
        hist = locate_written_history(suite, out_target, is_logs_dir)
        hist_rows, hist_retries, hist_iters, hist_mean_iters = (
            _extract_run_history_telemetry(hist, suite)
        )
        err_text = stderr_path.read_text(
            encoding="utf-8", errors="replace"
        ).strip()
        stdout_text = stdout_path.read_text(encoding="utf-8", errors="replace")
        if stdout_text:
            sys.stdout.write(stdout_text)
            sys.stdout.flush()
        payload_ok = retcode == 0 and meta_json.is_file() and not kill_status
        payload: dict[str, Any] = (
            json.loads(meta_json.read_text(encoding="utf-8"))
            if payload_ok
            else {}
        )
        n_stages, reached = stage_progress(
            suite,
            case_dir,
            skip_optional,
            started_ns,
            (
                tuple(int(n) for n in payload.get("stage_steps", ()))
                if payload_ok
                else None
            ),
        )

        if kill_status:
            return TraceRunOutcome(
                suite=suite,
                case=case_name,
                status=kill_status,
                termination_code=kill_status,
                steps=hist_rows,
                retries=hist_retries if hist_retries is not None else 0,
                wall_time_sec=wall,
                peak_rss_gb=peak_kb / 1.0e6,
                history_path=hist,
                error_message=(
                    stop_message
                    or (err_text[-400:] if err_text else kill_status)
                ),
                iters=hist_iters,
                mean_iters=hist_mean_iters,
                stages_total=n_stages,
                stage_reached=reached,
                stdout_text=stdout_text,
                numerics_mode=numerics_mode,
            )

        if payload_ok:
            rep_retries = int(payload.get("total_retries", 0))
            if (
                suite == "binary"
                and rep_retries == 0
                and hist_retries is not None
            ):
                rep_retries = hist_retries
            return TraceRunOutcome(
                suite=suite,
                case=case_name,
                status=str(payload.get("status") or "ok"),
                termination_code=str(payload.get("termination_code", "")),
                steps=int(payload.get("total_steps", 0)),
                stage_steps=tuple(
                    int(n) for n in payload.get("stage_steps", ())
                ),
                retries=rep_retries,
                wall_time_sec=wall,
                peak_rss_gb=max(
                    peak_kb / 1.0e6, float(payload.get("rss_gb", 0.0))
                ),
                history_path=hist,
                error_message=str(
                    payload.get("error_message") or payload.get("error") or ""
                ),
                iters=hist_iters,
                mean_iters=hist_mean_iters,
                stages_total=n_stages,
                stage_reached=reached,
                stdout_text=stdout_text,
                star1_final_model_number=_opt_int(
                    payload.get("star1_final_model_number")
                ),
                star1_retries=_opt_int(payload.get("star1_retries")),
                stage_counters=testhub_counters.counters_from_report(
                    {"stages": payload.get("stage_counters", ())}
                ),
                numerics_mode=numerics_mode,
            )

        return TraceRunOutcome(
            suite=suite,
            case=case_name,
            status="error",
            termination_code="",
            steps=hist_rows,
            retries=hist_retries if hist_retries is not None else 0,
            wall_time_sec=wall,
            peak_rss_gb=peak_kb / 1.0e6,
            history_path=hist,
            stages_total=n_stages,
            stage_reached=reached,
            stdout_text=stdout_text,
            error_message=(
                _summarize_worker_error(err_text)
                if err_text
                else f"exit={retcode}"
            ),
            n_controls_ignored=(
                count_unsupported_controls(err_text)
                if is_unsupported_controls_rejection(err_text)
                else 0
            ),
            iters=hist_iters,
            mean_iters=hist_mean_iters,
            numerics_mode=numerics_mode,
        )


def run_traced_case(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = False,
    write_profiles: bool = False,
    is_logs_dir: bool = True,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras_factory: str | None = None,
    timeout_sec: float | None = None,
    max_rss_gb: float | None = None,
    monitor: early_stop.RunMonitor | None = None,
    monitor_interval_sec: float = MONITOR_INTERVAL_SEC,
    step_cap: int | None = None,
) -> TraceRunOutcome:
    """Execute one upstream case with optional wall-time and RSS guards.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case_dir: Path to the upstream case directory.
        out_target: Output directory or explicit history file path.
        max_steps: Optional non-negative per-stage step cap.
        skip_optional: Skip optional setup stages when True.
        respect_intervals: Honor ``history_interval`` instead of every step.
        write_profiles: Enable writing radial ``profileN.data`` files.
        is_logs_dir: Treat ``out_target`` as a root directory when True.
        numerics_mode: Arithmetic mode (``"strict"`` or ``"fast"``; defaults
            to active ``SPYRES_NUMERICS_MODE`` / process mode).
        allow_unsupported_controls: Bypass strict namelist rejection of
            unread, unused, or unimplemented MESA controls when True.
        extras_factory: Optional ``'module:callable'`` specification returning
            test-side extras handlers from ``(suite, case_dir)``.
        timeout_sec: Optional wall-clock timeout in seconds (``s``).
        max_rss_gb: Optional resident-memory ceiling in gigabytes (``GB``).
        monitor: Optional polling hook (``early_stop.EarlyStopMonitor``)
            called with the partial history every ``monitor_interval_sec``
            while the case runs. A ``StopRequest`` stops the case with its
            ``status`` (``"timeout"`` for a step bound, ``"diverged"`` for
            an early divergence stop). Used only with a time or memory
            guard.
        monitor_interval_sec: Seconds between polls.
        step_cap: Optional step cap: the case is stopped with status
            ``"step_overrun"`` once the newest history it has written
            records more steps than this (last minus first model number,
            plus one; ``DECISIONS #90``). Polled every
            ``monitor_interval_sec`` and only in a worker process.

    Returns:
        ``TraceRunOutcome`` summarizing execution status, termination, resource
        usage, emitted history path, and (for ``astero``) the per-track
        search histories.

    Raises:
        ValueError: If ``max_steps < 0`` or ``numerics_mode`` is invalid.
    """
    if max_steps is not None and max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}")
    eff_mode = resolve_effective_numerics_mode(numerics_mode)
    _clear_stale_history_outputs(out_target, is_logs_dir)
    outcome = _run_traced_case_once(
        suite,
        case_dir,
        out_target,
        max_steps=max_steps,
        skip_optional=skip_optional,
        respect_intervals=respect_intervals,
        write_profiles=write_profiles,
        is_logs_dir=is_logs_dir,
        numerics_mode=eff_mode,
        allow_unsupported_controls=allow_unsupported_controls,
        extras_factory=extras_factory,
        timeout_sec=timeout_sec,
        max_rss_gb=max_rss_gb,
        monitor=monitor,
        monitor_interval_sec=monitor_interval_sec,
        step_cap=step_cap,
    )
    if suite != "astero":
        return outcome
    try:
        tracks = locate_track_histories(out_target, is_logs_dir)
    except ValueError as err:
        msg = f"{outcome.error_message}; {err}".strip("; ")
        return dataclasses.replace(outcome, error_message=msg)
    return dataclasses.replace(outcome, track_history_paths=tracks)


def _run_traced_case_once(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    is_logs_dir: bool,
    numerics_mode: str,
    allow_unsupported_controls: bool,
    extras_factory: str | None,
    timeout_sec: float | None,
    max_rss_gb: float | None,
    monitor: early_stop.RunMonitor | None = None,
    monitor_interval_sec: float = MONITOR_INTERVAL_SEC,
    step_cap: int | None = None,
) -> TraceRunOutcome:
    """Run one case once, without the stale-output clearing of the caller."""
    eff_mode = resolve_effective_numerics_mode(numerics_mode)
    case_name = case_dir.name
    t0 = time.monotonic()
    started_ns = time.time_ns()

    if (
        timeout_sec is not None
        or max_rss_gb is not None
        or step_cap is not None
    ):
        return _run_traced_worker(
            suite,
            case_dir,
            out_target,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=write_profiles,
            is_logs_dir=is_logs_dir,
            numerics_mode=eff_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            extras_factory=extras_factory,
            timeout_sec=timeout_sec,
            max_rss_gb=max_rss_gb,
            t0=t0,
            started_ns=started_ns,
            monitor=monitor,
            monitor_interval_sec=monitor_interval_sec,
            step_cap=step_cap,
        )

    # The in-process path does not capture stdout (stdout_text stays None),
    # so a case declaring an artifact stdout_reference is reported
    # `missing` here; `harness run` always takes the worker path (#925).
    try:
        rep = run_trace_inprocess(
            suite,
            case_dir,
            out_target,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=write_profiles,
            is_logs_dir=is_logs_dir,
            numerics_mode=eff_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            extras_factory=extras_factory,
        )
        wall = time.monotonic() - t0
        hist = locate_written_history(suite, out_target, is_logs_dir)
        _, hist_retries, hist_iters, hist_mean_iters = (
            _extract_run_history_telemetry(hist, suite)
        )
        n_stages, reached = stage_progress(
            suite,
            case_dir,
            skip_optional,
            started_ns,
            stage_model_numbers(rep) if suite == "star" else None,
        )
        rep_retries = int(
            rep.get("total_retries", rep.get("binary_retries", 0))
        )
        if suite == "binary" and rep_retries == 0 and hist_retries is not None:
            rep_retries = hist_retries
        return TraceRunOutcome(
            suite=suite,
            case=case_name,
            status=str(rep.get("status") or "ok"),
            termination_code=str(rep.get("termination_code", "")),
            steps=int(rep.get("total_steps", 0)),
            stage_steps=stage_model_numbers(rep),
            stages_total=n_stages,
            stage_reached=reached,
            star1_final_model_number=_opt_int(
                rep.get("star1_final_model_number")
            ),
            star1_retries=_opt_int(rep.get("star1_retries")),
            stage_counters=(
                testhub_counters.counters_from_report(rep)
                if suite == "star"
                else ()
            ),
            retries=rep_retries,
            wall_time_sec=wall,
            peak_rss_gb=proc_rss_gb(os.getpid()),
            history_path=hist,
            error_message=str(
                rep.get("error_message") or rep.get("error") or ""
            ),
            iters=hist_iters,
            mean_iters=hist_mean_iters,
            numerics_mode=eff_mode,
        )
    except BaseException as err:
        if isinstance(err, (KeyboardInterrupt, SystemExit, GeneratorExit)):
            raise
        wall = time.monotonic() - t0
        hist = locate_written_history(suite, out_target, is_logs_dir)
        hist_rows, hist_retries, hist_iters, hist_mean_iters = (
            _extract_run_history_telemetry(hist, suite)
        )
        n_stages, reached = stage_progress(
            suite, case_dir, skip_optional, started_ns, None
        )
        return TraceRunOutcome(
            suite=suite,
            case=case_name,
            status="error",
            termination_code="",
            steps=hist_rows,
            stages_total=n_stages,
            stage_reached=reached,
            retries=hist_retries if hist_retries is not None else 0,
            wall_time_sec=wall,
            peak_rss_gb=proc_rss_gb(os.getpid()),
            history_path=hist,
            error_message=str(err),
            n_controls_ignored=(
                count_unsupported_controls(str(err))
                if is_unsupported_controls_rejection(str(err))
                else 0
            ),
            iters=hist_iters,
            mean_iters=hist_mean_iters,
            numerics_mode=eff_mode,
        )


def _summarize_worker_error(err_text: str, limit: int = 500) -> str:
    """Return the final error line of a worker's stderr, cut to ``limit``.

    The last non-empty line of a Python traceback is the exception itself,
    which is the part worth keeping. A long line (for example a list of
    unsupported controls) is cut at the end so that its start, which says
    what kind of error it is, survives.

    Args:
        err_text: Full captured stderr of the worker process.
        limit: Maximum number of characters to keep.

    Returns:
        The summarized message, at most ``limit`` characters long.
    """
    lines = [ln for ln in err_text.splitlines() if ln.strip()]
    if not lines:
        return ""
    last = lines[-1].strip()
    if len(last) > limit:
        return last[: limit - 3] + "..."
    return last


def run_case_with_diagnostic(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None = None,
    respect_intervals: bool = True,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras_factory: str | None = None,
    timeout_sec: float | None = None,
    max_rss_gb: float | None = None,
    monitor: early_stop.RunMonitor | None = None,
    monitor_interval_sec: float = MONITOR_INTERVAL_SEC,
    step_cap: int | None = None,
    deadline: float | None = None,
) -> TraceRunOutcome:
    """Run one case strictly, then diagnostically if strict rejects it.

    The case is first run under strict ``#147`` control validation. If that
    run stops because the inlists set upstream controls ``SPYRES`` does not
    support, the case is run a second time with those controls ignored, so
    the table still reports steps, termination and deviations. The returned
    outcome of such a rerun has ``controls_ignored`` set, which bars it from
    a ``pass`` verdict in ``evaluate_case_record``.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case_dir: Path to the upstream case directory.
        out_target: Output root directory for the run.
        max_steps: Optional non-negative per-stage step cap.
        respect_intervals: Honor ``history_interval`` instead of writing every
            step (default True so strict harness runs match MESA row cadence).
        numerics_mode: Arithmetic mode (``"strict"`` or ``"fast"``).
        allow_unsupported_controls: Skip the strict run and go straight to
            the diagnostic run when True.
        extras_factory: Optional ``'module:callable'`` specification returning
            test-side extras handlers from ``(suite, case_dir)``.
        timeout_sec: Optional wall-clock timeout in seconds (``s``), applied
            to each of the two runs separately.
        max_rss_gb: Optional resident-memory ceiling in gigabytes (``GB``).
        monitor: Optional polling hook applied to each of the two runs (see
            ``run_traced_case``).
        monitor_interval_sec: Seconds between polls.
        step_cap: Optional step cap applied to each of the two runs (see
            ``run_traced_case``).
        deadline: Optional end of the whole harness run (``time.monotonic``
            seconds). The diagnostic rerun gets at most the time left before
            it; when none is left the strict outcome is returned as a
            ``"timeout"`` (inconclusive, ``DECISIONS #90``).

    Returns:
        The strict ``TraceRunOutcome`` when strict validation accepted the
        inlists (whatever happened afterwards), otherwise the outcome of the
        diagnostic rerun.
    """
    strict_message = ""
    n_ignored = 0
    if not allow_unsupported_controls:
        strict = run_traced_case(
            suite,
            case_dir,
            out_target,
            max_steps=max_steps,
            respect_intervals=respect_intervals,
            numerics_mode=numerics_mode,
            allow_unsupported_controls=False,
            extras_factory=extras_factory,
            timeout_sec=timeout_sec,
            max_rss_gb=max_rss_gb,
            monitor=monitor,
            monitor_interval_sec=monitor_interval_sec,
            step_cap=step_cap,
        )
        rejected = strict.status == "error" and (
            strict.n_controls_ignored > 0
            or is_unsupported_controls_rejection(strict.error_message)
        )
        if not rejected:
            return strict
        strict_message = strict.error_message
        n_ignored = strict.n_controls_ignored or count_unsupported_controls(
            strict.error_message
        )
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0.0:
                return dataclasses.replace(
                    strict,
                    status="timeout",
                    termination_code="timeout",
                    error_message=(
                        "deadline reached before the diagnostic rerun; "
                        + strict.error_message
                    ),
                )
            timeout_sec = (
                left if timeout_sec is None else min(timeout_sec, left)
            )
    diag = run_traced_case(
        suite,
        case_dir,
        out_target,
        max_steps=max_steps,
        respect_intervals=respect_intervals,
        numerics_mode=numerics_mode,
        allow_unsupported_controls=True,
        extras_factory=extras_factory,
        timeout_sec=timeout_sec,
        max_rss_gb=max_rss_gb,
        monitor=monitor,
        monitor_interval_sec=monitor_interval_sec,
        step_cap=step_cap,
    )
    return dataclasses.replace(
        diag,
        controls_ignored=True,
        n_controls_ignored=n_ignored,
        strict_rejection=strict_message,
    )
