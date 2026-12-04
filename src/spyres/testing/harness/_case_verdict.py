# SPDX-License-Identifier: GPL-3.0-or-later
"""Governed verdict evaluation and reference-path resolution for ``#143``.

Evaluates trajectory runs against ``case_manifest.toml`` and
``known_gaps.toml``, enforcing ``r26.4.1`` header provenance, pulsation
scaffolding tags (``#170``, ``#171``), and library-extras tracking (``#148``).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
import re

import numpy as np

from spyres.data import fetch
from spyres.testing.compare import (
    artifact_compare,
    full_history_compare,
    history_compare,
)
from spyres.testing.harness import (
    case_manifest,
    photo_restart,
    testhub_counters,
)
from spyres.testing.harness import stage_steps as stage_steps_mod

MASS_LOSS_AUGMENT_COLUMNS: tuple[str, ...] = (
    "log_abs_mdot",
    "star_mdot",
    "lg_wind_mdot_1",
    "lg_wind_mdot_2",
)
AUGMENT_REFERENCE_COLUMNS: tuple[str, ...] = (
    MASS_LOSS_AUGMENT_COLUMNS + history_compare.ENERGY_ERROR_COLUMNS
)


@dataclasses.dataclass(frozen=True)
class TraceRunOutcome:
    """Execution telemetry from a ``star``, ``binary``, or ``astero`` run.

    Attributes:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case: Case directory name.
        status: Execution status (``"ok"``, ``"error"``, ``"timeout"``,
            ``"oom_killed"``, ``"diverged"`` for a case stopped by
            ``--early-stop-on-divergence``, ``DECISIONS #69``, or
            ``"step_overrun"`` for a case stopped by the step cap,
            ``DECISIONS #90``).
        termination_code: Observed termination code (or empty string on crash).
        steps: Total evolutionary steps completed before exit.
        retries: Total step retries recorded.
        wall_time_sec: Elapsed wall-clock time in seconds (``s``).
        peak_rss_gb: Peak resident memory of the worker in gigabytes (``GB``).
        history_path: Path to the emitted ``history.data`` or
            ``binary_history.data`` file if present on disk, else ``None``.
        error_message: Diagnostic error string when ``status != "ok"``.
        controls_ignored: True when the run used the ``#147`` opt-out and
            continued past unsupported controls. Such a run is diagnostic
            only and can never produce a ``pass`` verdict.
        n_controls_ignored: Number of unsupported controls and sections the
            strict run named before stopping (``0`` when unknown).
        strict_rejection: Message of the strict run that stopped on
            unsupported controls, when this outcome is its diagnostic rerun.
        iters: Cumulative Newton solver iterations across logged final-stage
            steps, or ``None`` when ``num_iters`` is unavailable.
        mean_iters: Mean Newton solver iterations per logged final-stage step,
            or ``None`` when ``num_iters`` is unavailable.
        track_history_paths: Per-track ``astero`` search histories
            (``sample_NNNN_history.data``) ordered by track number, the last
            one possibly cut short when the run did not finish (``#430``).
        stage_steps: Model number at the end of each ``star`` stage the run
            completed (empty when not reported), compared with MESA's stage
            by stage (``DECISIONS #69``).
        stages_total: Number of ``do_one`` stages the ``rn`` script runs under
            the harness (``0`` when not a multi-stage ``star`` run).
        stage_reached: 1-based stage the run ended in, or ``None`` when the
            run does not establish it (``stages_total > 1`` only).
        star1_final_model_number: Final model number of star 1 of a binary
            run, when the run report provides it.
        star1_retries: Retry count of star 1 of a binary run, when the run
            report provides it.
        stage_counters: Run counters at the end of each ``star`` stage the
            run completed, for comparison with MESA's ``testhub.yml``
            counters (:mod:`spyres.testing.harness.testhub_counters`).
        stdout_text: The worker's standard output, compared with a declared
            artifact ``stdout_reference`` (``#925``); ``None`` when the run
            did not capture it.
        numerics_mode: Arithmetic mode used for the run (``"strict"`` or
            ``"fast"``). Only ``"strict"`` runs can qualify as ``pass``.
    """

    suite: str
    case: str
    status: str
    termination_code: str
    steps: int
    retries: int
    wall_time_sec: float
    peak_rss_gb: float
    history_path: pathlib.Path | None
    error_message: str = ""
    controls_ignored: bool = False
    n_controls_ignored: int = 0
    strict_rejection: str = ""
    iters: int | None = None
    mean_iters: float | None = None
    track_history_paths: tuple[pathlib.Path, ...] = ()
    stage_steps: tuple[int, ...] = ()
    stages_total: int = 0
    stage_reached: int | None = None
    star1_final_model_number: int | None = None
    star1_retries: int | None = None
    stage_counters: tuple[testhub_counters.StageCounters, ...] = ()
    stdout_text: str | None = None
    numerics_mode: str = "unknown"

    @property
    def final_stage_reached(self) -> bool:
        """Return whether the history is that of the final stage.

        A multi-stage run that ended earlier, or that does not establish the
        stage it ended in, holds the partial history of another stage, which
        must not be scored against the reference of the final stage.
        """
        return self.stages_total <= 1 or self.stage_reached == self.stages_total


_UNSUPPORTED_COUNT_RE = re.compile(
    r"unsupported control\(s\) \((\d+)(?: total)?"
)
_UNSUPPORTED_SECTIONS_RE = re.compile(
    r"unsupported upstream namelist section\(s\): ([^;()]+)"
)


def is_unsupported_controls_rejection(message: str) -> bool:
    """Return whether ``message`` is a strict ``#147`` control rejection.

    Only rejections that the opt-out can continue past qualify. Unknown or
    misspelled controls and sections fail with or without the opt-out.

    Args:
        message: Error text of a failed run.

    Returns:
        True when the run stopped only on unsupported upstream controls or
        namelist sections.
    """
    if "unknown" in message:
        return False
    return bool(
        _UNSUPPORTED_COUNT_RE.search(message)
        or _UNSUPPORTED_SECTIONS_RE.search(message)
    )


def count_unsupported_controls(message: str) -> int:
    """Count the unsupported controls and sections named in ``message``.

    Args:
        message: Error text of a strict ``#147`` control rejection.

    Returns:
        Number of unsupported controls plus unsupported namelist sections in
        the stage inlist that stopped the run (later stages are not scanned).
    """
    total = 0
    m_ctrl = _UNSUPPORTED_COUNT_RE.search(message)
    if m_ctrl is not None:
        total += int(m_ctrl.group(1))
    m_sec = _UNSUPPORTED_SECTIONS_RE.search(message)
    if m_sec is not None:
        total += sum(1 for tok in m_sec.group(1).split(",") if tok.strip())
    return total


@dataclasses.dataclass(frozen=True)
class CaseHarnessRecord:
    """Manifest, execution, and trajectory-comparison record for one case."""

    suite: str
    case: str
    reference_status: str
    reference_path: str
    required_termination: str
    verdict: str
    executed: bool
    run_status: str
    observed_termination: str
    termination_matches: bool
    steps: int
    retries: int
    wall_time_sec: float
    peak_rss_gb: float
    known_gap_issue: str
    known_gap_reason: str
    comparison: history_compare.HistoryComparison | None
    error_message: str = ""
    is_undeclared_failure: bool = False
    is_stale_known_gap: bool = False
    controls_ignored: bool = False
    n_controls_ignored: int = 0
    strict_rejection: str = ""
    extras_unported_issue: str = ""
    component_comparisons: dict[str, history_compare.HistoryComparison] = (
        dataclasses.field(default_factory=dict)
    )
    has_component_error: bool = False
    iters: int | None = None
    mean_iters: float | None = None
    mesa_steps: int | None = None
    final_stage_steps: int | None = None
    mesa_retries: int | None = None
    mesa_total_steps: int | None = None
    mesa_total_retries: int | None = None
    mesa_iters: int | None = None
    mesa_mean_iters: float | None = None
    mesa_iters_rows: int = 0
    stage_steps: tuple[int, ...] = ()
    mesa_stage_steps: tuple[int, ...] = ()
    stages_total: int = 0
    stage_reached: int | None = None
    star1_final_model_number: int | None = None
    artifact_comparison: artifact_compare.ArtifactComparison | None = None
    stage_counters: tuple[testhub_counters.StageCounters, ...] = ()
    photo_restart: photo_restart.RestartCheck | None = None
    # Effective resident-memory ceiling (GB) the case ran with; None when
    # unknown (a record rebuilt from a report or a normalized baseline).
    max_rss_gb: float | None = None
    full_comparison: full_history_compare.FullHistoryComparison | None = None
    numerics_mode: str = "unknown"

    @property
    def bit_identical(self) -> bool | None:
        """Return bit-identity verdict when measured, else ``None``."""
        if (
            not self.executed
            or self.numerics_mode != "strict"
            or self.reference_status == "no_reference_yet"
            or self.verdict == "unmeasured (pre-strict)"
        ):
            return None
        if self.reference_status == "mesa_26_4_1_artifact":
            if self.artifact_comparison is None:
                return None
            return bool(
                self.artifact_comparison.ok
                and self.artifact_comparison.byte_identical
            )
        if self.full_comparison is None:
            return None
        return bool(
            self.full_comparison.bit_identical
            and all(
                p.reference_kind != "thinned_track"
                for p in self.full_comparison.parts
            )
        )

    @property
    def first_diff(self) -> full_history_compare.FirstDiff | None:
        """Return the earliest full-history mismatch, if measured."""
        if self.full_comparison is None:
            return None
        return self.full_comparison.first_diff

    @property
    def is_tolerance_pass(self) -> bool:
        """Return whether the record is a non-identical tolerance pass."""
        return self.verdict.startswith("tolerance pass")

    @property
    def stage_counter_pairs(
        self,
    ) -> tuple[testhub_counters.StageCounterPair, ...]:
        """Return each stage's counters with MESA's ``testhub.yml`` block."""
        if not self.stage_counters:
            return ()
        lines = _mesa_testhub_table().get((self.suite, self.case), ())
        return testhub_counters.pair_stages(self.stage_counters, lines)

    @property
    def stage_step_deltas(self) -> tuple[stage_steps_mod.StageDelta, ...]:
        """Return the aligned per-stage step counts of the run and MESA."""
        return stage_steps_mod.stage_deltas(
            self.stage_steps, self.mesa_stage_steps
        )

    @property
    def step_count_differs(self) -> bool:
        """Return whether any aligned stage ends at another model than MESA.

        A run that reports fewer stages than MESA, or that was cut short
        (status other than ``ok``), is not compared.
        """
        return self.run_status == "ok" and bool(
            first_step_difference(self.stage_steps, self.mesa_stage_steps)
        )

    @property
    def is_within_tolerances(self) -> bool:
        """Return whether primary and component comparisons meet tolerances."""
        return (
            self.comparison is not None
            and self.comparison.within_final_tolerances
            and self.comparison.within_track_tolerances
            and not self.has_component_error
            and all(
                comp.within_final_tolerances and comp.within_track_tolerances
                for comp in self.component_comparisons.values()
            )
        )

    @property
    def is_diagnostic(self) -> bool:
        """Return whether the run did not do what upstream's case does.

        A run is diagnostic when it continued past unsupported controls
        (``DECISIONS #26``), ran without its upstream extras logic
        (``extras_status = "unported"``, ``DECISIONS #32``), or ran outside
        ``strict`` numerics mode (``DECISIONS #103``). A diagnostic run is
        never counted as strict and never passes.
        """
        return (
            self.controls_ignored
            or bool(self.extras_unported_issue)
            or (self.executed and self.numerics_mode != "strict")
        )

    @property
    def run_mode(self) -> str:
        """Label of how the reported run was made.

        Returns:
            ``"-"`` when the case was not run, ``"strict"`` for a run that
            passed strict control validation and executed its upstream
            extras logic, and otherwise ``"diagnostic (...)"`` naming each
            reason: ``"N controls ignored"`` for a rerun that continued past
            unsupported controls and ``"extras unported: #NNN"`` for a case
            whose upstream extras logic SPYRES does not execute.
        """
        if not self.executed:
            return "-"
        reasons: list[str] = []
        if self.numerics_mode != "strict":
            reasons.append(f"numerics_mode={self.numerics_mode}")
        if self.controls_ignored:
            reasons.append(
                f"{self.n_controls_ignored} controls ignored"
                if self.n_controls_ignored > 0
                else "controls ignored"
            )
        if self.extras_unported_issue:
            reasons.append(f"extras unported: {self.extras_unported_issue}")
        if not reasons:
            return "strict"
        return f"diagnostic ({'; '.join(reasons)})"


def resolve_reference_history_path(
    reference_path: str,
    root_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve ``reference_path`` against ``root_dir``, repo root, or cache."""
    if not reference_path:
        raise FileNotFoundError("empty reference_path")
    candidates: list[pathlib.Path] = []
    if root_dir is not None:
        candidates.append(root_dir / reference_path)
    candidates.append(case_manifest.repo_root() / reference_path)
    candidates.append(fetch.resolve_mesa_histories_dir() / reference_path)
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"missing reference history {reference_path!r} "
        "(run 'spyres data fetch --include-test-inputs')"
    )


def resolve_full_reference_case_dir(
    suite: str,
    case: str,
    root_dir: pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Return ``runs/<suite>/<case>`` directory when present, else ``None``."""
    roots: list[pathlib.Path] = []
    if root_dir is not None:
        roots.append(root_dir)
    roots.extend(
        [case_manifest.repo_root(), fetch.resolve_mesa_histories_dir()]
    )
    for rroot in roots:
        cand = rroot / "runs" / suite / case
        if cand.is_dir():
            return cand
    return None


def resolve_binary_component_reference_paths(
    case: str,
    root_dir: pathlib.Path | None = None,
) -> dict[str, pathlib.Path]:
    """Locate stored ``LOGS1``/``LOGS2`` component reference tracks."""
    repo = case_manifest.repo_root()
    if root_dir is not None and root_dir.resolve() != repo.resolve():
        # The fetched bundle holds the binary references: keep it as the
        # fallback for an overridden root, as `resolve_reference_history_path`
        # does (#409).
        search_roots = [root_dir, fetch.resolve_mesa_histories_dir()]
    else:
        search_roots = [repo, fetch.resolve_mesa_histories_dir()]

    found: dict[str, pathlib.Path] = {}
    for comp_name in ("LOGS1", "LOGS2"):
        for sroot in search_roots:
            cand = sroot / "runs" / "binary" / case / comp_name / "history.data"
            if cand.is_file():
                found[comp_name] = cand
                break
    return found


def resolve_full_reference_history_paths(
    suite: str,
    case: str,
    root_dir: pathlib.Path | None = None,
) -> list[pathlib.Path]:
    """Locate the un-thinned MESA ``26.4.1`` history file in ``runs/``.

    Only consults the host ``mesa_histories`` cache when ``root_dir`` is
    ``None`` or matches the repository root so hermetic tests under temporary
    directories remain isolated.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case: Upstream test-case directory name.
        root_dir: Optional root directory override.

    Returns:
        Paths of the full MESA history files of the final stage in model
        order (``history.data`` then ``map_history.data`` where MESA switched
        files, ``DECISIONS #78``), or ``binary_history.data``; ``[]`` if none
        is available.
    """
    repo = case_manifest.repo_root()
    if root_dir is not None and root_dir.resolve() != repo.resolve():
        # The fetched bundle holds the binary references: keep it as the
        # fallback for an overridden root, as `resolve_reference_history_path`
        # does (#409).
        search_roots = [root_dir, fetch.resolve_mesa_histories_dir()]
    else:
        search_roots = [repo, fetch.resolve_mesa_histories_dir()]

    for sroot in search_roots:
        case_root = sroot / "runs" / suite / case
        if not case_root.is_dir():
            continue
        if suite == "binary":
            cand = case_root / "binary_history.data"
            if cand.is_file():
                return [cand]
            continue
        result_json = case_root / "case_result.json"
        if result_json.is_file():
            try:
                raw = json.loads(result_json.read_text(encoding="utf-8"))
                hfiles = raw.get("history_files", [])
                if isinstance(hfiles, list) and hfiles:
                    cand = case_root / str(hfiles[-1])
                    if cand.is_file():
                        paths = [cand]
                        if suite == "star":
                            extra = cand.parent / "map_history.data"
                            if extra.is_file():
                                paths.append(extra)
                        return paths
            except (OSError, ValueError):
                pass
        cand = case_root / "LOGS" / "history.data"
        if cand.is_file():
            paths = [cand]
            extra = cand.parent / "map_history.data"
            if suite == "star" and extra.is_file():
                paths.append(extra)
            return paths
    return []


def resolve_full_reference_history_path(
    suite: str,
    case: str,
    *,
    root_dir: pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Return the first full MESA history file of a case, if available.

    Args:
        suite: Suite name.
        case: Upstream test-case directory name.
        root_dir: Optional root directory override.

    Returns:
        The first path of `resolve_full_reference_history_paths`, else
        ``None``. Use that function for a run whose history spans files.
    """
    paths = resolve_full_reference_history_paths(suite, case, root_dir=root_dir)
    return paths[0] if paths else None


def load_full_reference_history(
    paths: list[pathlib.Path],
) -> history_compare.HistoryTable:
    """Load and concatenate the history files of one MESA run in order.

    Args:
        paths: Non-empty ordered paths from
            `resolve_full_reference_history_paths`.

    Returns:
        One table with ``float64`` columns of shape ``(n_models,)``.

    Raises:
        ValueError: If the files do not share one column set.
    """
    tables = [history_compare.load_history_file(p) for p in paths]
    return history_compare.join_history_tables(tables)


TRACK_REFERENCE_RE = re.compile(r"^track_(\d{4})\.data$")
TRACK_PREFIX_SUFFIX = "_prefix"


def track_key(index: int, *, prefix: bool = False) -> str:
    """Return the comparison key of search track ``index`` (``#430``).

    Args:
        index: 1-based track number in the order the search evolved them.
        prefix: True when the ``SPYRES`` track was cut short and is
            compared with the matching prefix of the MESA track.

    Returns:
        ``"track_NNNN"``, with ``"_prefix"`` appended for a prefix comparison.
    """
    return f"track_{index:04d}" + (TRACK_PREFIX_SUFFIX if prefix else "")


def numbered_track_files(
    directory: pathlib.Path,
    pattern: re.Pattern[str],
) -> tuple[pathlib.Path, ...]:
    """List the files of ``directory`` whose names number tracks ``1..N``.

    Args:
        directory: Directory to scan.
        pattern: Regular expression whose first group is the track number.

    Returns:
        Matching files ordered by track number.

    Raises:
        ValueError: If the track numbers are not exactly ``1..N``.
    """
    found: dict[int, pathlib.Path] = {}
    for path in directory.iterdir():
        match = pattern.match(path.name)
        if match is not None and path.is_file():
            found[int(match.group(1))] = path
    numbers = sorted(found)
    if numbers != list(range(1, len(numbers) + 1)):
        raise ValueError(
            f"{directory.name}: track files are not numbered 1..N: {numbers}"
        )
    return tuple(found[n] for n in numbers)


def resolve_track_reference_paths(
    track_reference_dir: str,
    root_dir: pathlib.Path | None = None,
) -> tuple[pathlib.Path, ...]:
    """Resolve the per-track MESA references of an ``astero`` search case.

    Manifest ``runs/astero/<case>/tracks`` entries resolve against the full
    ``mesa-histories-v4`` bundle (``spyres data fetch --include-test-inputs``,
    ``#430``, ``DECISIONS #103``) so all 53 history columns are compared. A
    missing bundle is an error: the caller fails the case loudly instead of
    skipping the comparison or falling back to thinned tracks.

    Args:
        track_reference_dir: Manifest ``track_reference_dir`` value (typically
            ``"runs/astero/<case>/tracks"``).
        root_dir: Optional root directory tried before the bundle when it is
            not the repository root (hermetic tests).

    Returns:
        ``track_0001.data`` ... ``track_NNNN.data`` in track order.

    Raises:
        FileNotFoundError: If no candidate directory holds track files.
        ValueError: If the track numbers are not exactly ``1..N``.
    """
    candidates: list[pathlib.Path] = []
    repo = case_manifest.repo_root()
    norm = track_reference_dir.replace("\\", "/")
    if root_dir is not None and root_dir.resolve() != repo.resolve():
        candidates.append(root_dir / track_reference_dir)
    candidates.append(repo / track_reference_dir)
    if norm.startswith("runs/"):
        candidates.append(
            fetch.resolve_mesa_histories_dir() / track_reference_dir
        )
    for cand in candidates:
        if cand.is_dir():
            paths = numbered_track_files(cand, TRACK_REFERENCE_RE)
            if paths:
                return paths
    raise FileNotFoundError(
        f"missing per-track references {track_reference_dir!r} "
        "(run 'spyres data fetch --include-test-inputs')"
    )


def _history_prefix(
    tbl: history_compare.HistoryTable,
    xcol: str,
    x_end: float,
) -> history_compare.HistoryTable:
    """Keep the rows of ``tbl`` with ``xcol <= x_end`` (at least one row)."""
    keep = np.asarray(tbl.columns[xcol] <= x_end)
    if not keep.any():
        keep = np.zeros(tbl.num_rows, dtype=bool)
        keep[0] = True
    return dataclasses.replace(
        tbl,
        columns={k: v[keep] for k, v in tbl.columns.items()},
        num_rows=int(keep.sum()),
    )


def compare_search_tracks(
    spec: case_manifest.CaseManifestEntry,
    ref_paths: tuple[pathlib.Path, ...],
    run_paths: tuple[pathlib.Path, ...],
    *,
    run_complete: bool,
    expected_version: str,
) -> tuple[dict[str, history_compare.HistoryComparison], list[str]]:
    """Compare ``SPYRES`` search track ``i`` with MESA search track ``i``.

    MESA's ``astero`` search evolves one track per objective evaluation and
    rewrites ``LOGS/history.data`` each time, so a history comparison is like
    for like only between tracks with the same number (``#430``). A finished
    run is compared track by track and must have run as many tracks as MESA.
    In an unfinished run (cut by a step cap, time or memory budget, or an
    error) every track before the last is complete and the last one is
    compared with the matching prefix of the MESA track, ending at the last
    ``independent_var`` value the run reached.

    Args:
        spec: Manifest entry supplying ``independent_var`` and tolerances.
        ref_paths: MESA per-track references in track order.
        run_paths: ``SPYRES`` per-track histories in track order.
        run_complete: True when the run finished uncapped with status
            ``"ok"``, so its last track is complete.
        expected_version: MESA ``version_number`` every reference must carry.

    Returns:
        ``(comparisons, errors)``: comparisons keyed by :func:`track_key`,
        and messages for track-count mismatches and unreadable complete
        tracks.

    Raises:
        ValueError: If a reference lacks the expected MESA version header.
        KeyError: If a reference lacks ``spec.independent_var``.
    """
    comps: dict[str, history_compare.HistoryComparison] = {}
    errors: list[str] = []
    n_ref, n_run = len(ref_paths), len(run_paths)
    if n_run > n_ref or (run_complete and n_run != n_ref):
        errors.append(f"SPYRES ran {n_run} search tracks, MESA {n_ref}")
    xcol = spec.independent_var
    for idx in range(1, min(n_ref, n_run) + 1):
        is_prefix = not run_complete and idx == n_run
        ref_tbl = history_compare.load_history_file(ref_paths[idx - 1])
        if (
            not ref_tbl.provenance_comment
            and ref_tbl.mesa_version_number != expected_version
        ):
            raise ValueError(
                f"{spec.case} track {idx}: expected MESA version_number "
                f"{expected_version!r}, got {ref_tbl.mesa_version_number!r}"
            )
        if xcol not in ref_tbl.columns:
            raise KeyError(
                f"{spec.case} track {idx}: missing independent_var {xcol!r}"
            )
        try:
            run_tbl = history_compare.load_history_file(run_paths[idx - 1])
            if is_prefix:
                if run_tbl.num_rows == 0 or xcol not in run_tbl.columns:
                    continue
                ref_tbl = _history_prefix(
                    ref_tbl, xcol, float(run_tbl.columns[xcol][-1])
                )
            comps[track_key(idx, prefix=is_prefix)] = (
                history_compare.compare_histories(ref_tbl, run_tbl, spec)
            )
        except (OSError, ValueError, KeyError) as err:
            if is_prefix:
                # A track cut off while its first rows were being written
                # holds nothing to compare yet.
                continue
            err_s = _sanitize_error_message(str(err))
            errors.append(f"track {idx} compare error: {err_s}")
    return comps, errors


def _augment_ref_columns(
    ref_tbl: history_compare.HistoryTable,
    spec: case_manifest.CaseManifestEntry,
    expected_ver: str,
    root_dir: pathlib.Path | None,
) -> history_compare.HistoryTable:
    """Merge mass-loss and energy columns from cached MESA ``26.4.1`` runs."""
    if spec.reference_status != "mesa_26_4_1":
        return ref_tbl
    if all(col in ref_tbl.columns for col in AUGMENT_REFERENCE_COLUMNS):
        return ref_tbl
    full_paths = resolve_full_reference_history_paths(
        spec.suite, spec.case, root_dir=root_dir
    )
    if not full_paths:
        return ref_tbl
    try:
        full_tbl = load_full_reference_history(full_paths)
    except (OSError, ValueError):
        return ref_tbl
    if (
        not full_tbl.provenance_comment
        and full_tbl.mesa_version_number != expected_ver
    ):
        return ref_tbl
    if full_tbl.num_rows != ref_tbl.num_rows:
        return ref_tbl
    if (
        "model_number" in ref_tbl.columns
        and "model_number" in full_tbl.columns
        and not np.array_equal(
            ref_tbl.columns["model_number"], full_tbl.columns["model_number"]
        )
    ):
        return ref_tbl
    extra = {
        col: full_tbl.columns[col]
        for col in AUGMENT_REFERENCE_COLUMNS
        if col in full_tbl.columns and col not in ref_tbl.columns
    }
    if not extra:
        return ref_tbl
    merged_cols = dict(ref_tbl.columns)
    merged_cols.update(extra)
    return dataclasses.replace(ref_tbl, columns=merged_cols)


def extract_reference_run_stats(
    spec: case_manifest.CaseManifestEntry,
    *,
    root_dir: pathlib.Path | None = None,
    ref_tbl: history_compare.HistoryTable | None = None,
) -> history_compare.HistoryRunStats:
    """Extract MESA ``26.4.1`` step, retry, and iteration counts for ``spec``.

    For ``binary`` cases whose ``binary_history.data`` omits ``num_retries``
    or ``num_iters``, supplements missing fields from ``LOGS1/history.data``
    when available.
    """
    if not has_history_reference(spec):
        return history_compare.HistoryRunStats()
    tbl = ref_tbl
    if tbl is None:
        try:
            ref_file = resolve_reference_history_path(
                spec.reference_path, root_dir=root_dir
            )
            tbl = history_compare.load_history_file(ref_file)
        except (FileNotFoundError, OSError, ValueError):
            return history_compare.HistoryRunStats()

    stats = history_compare.extract_history_run_stats(tbl, spec.suite)
    if spec.suite == "binary" and (
        stats.retries is None or stats.iters_sum is None
    ):
        comp_refs = resolve_binary_component_reference_paths(
            spec.case, root_dir=root_dir
        )
        logs1 = comp_refs.get("LOGS1")
        if logs1 is not None:
            try:
                c_tbl = history_compare.load_history_file(logs1)
                c_stats = history_compare.extract_history_run_stats(
                    c_tbl, "star"
                )
                stats = history_compare.HistoryRunStats(
                    steps=stats.steps,
                    retries=(
                        stats.retries
                        if stats.retries is not None
                        else c_stats.retries
                    ),
                    iters_sum=(
                        stats.iters_sum
                        if stats.iters_sum is not None
                        else c_stats.iters_sum
                    ),
                    mean_iters=(
                        stats.mean_iters
                        if stats.mean_iters is not None
                        else c_stats.mean_iters
                    ),
                    iters_rows=(
                        stats.iters_rows
                        if stats.iters_sum is not None
                        else c_stats.iters_rows
                    ),
                )
            except (OSError, ValueError):
                pass
    return stats


def _opt_nonneg_int(val: object) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int) and val >= 0:
        return val
    return None


def extract_reference_total_counts(
    spec: case_manifest.CaseManifestEntry,
    *,
    root_dir: pathlib.Path | None = None,
    ref_file: pathlib.Path | None = None,
    mesa_stats: history_compare.HistoryRunStats | None = None,
    mesa_stages: tuple[int, ...] | None = None,
) -> tuple[int | None, int | None]:
    """Return ``(mesa_total_steps, mesa_total_retries)`` across all stages.

    For multi-stage cases, MESA's ``LOGS/history.data`` spans only the final
    stage, whereas ``case_result.json`` records ``total_steps_all_stages`` and
    ``total_retries_all_stages``. When ``case_result.json`` is unavailable, a
    multi-stage case never substitutes final-stage steps for total steps.
    """
    if not has_history_reference(spec):
        return None, None
    repo = case_manifest.repo_root()
    base = repo if root_dir is None else root_dir
    stages = _mesa_stage_steps(spec.key) if mesa_stages is None else mesa_stages

    cand_case_dir: pathlib.Path | None = None
    if ref_file is not None:
        inferred = _infer_ref_case_dir(ref_file, spec.suite, spec.case)
        if (inferred / "case_result.json").is_file():
            cand_case_dir = inferred
    elif (
        base / "runs" / spec.suite / spec.case / "case_result.json"
    ).is_file():
        cand_case_dir = base / "runs" / spec.suite / spec.case
    elif base.resolve() == repo.resolve():
        cand_case_dir = resolve_full_reference_case_dir(
            spec.suite, spec.case, root_dir=base
        )

    cr_steps: int | None = None
    cr_retries: int | None = None
    if cand_case_dir is not None:
        cr_path = cand_case_dir / "case_result.json"
        if cr_path.is_file():
            try:
                raw_cr = json.loads(cr_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw_cr = None
            if isinstance(raw_cr, dict):
                cr_steps = _opt_nonneg_int(raw_cr.get("total_steps_all_stages"))
                cr_retries = _opt_nonneg_int(
                    raw_cr.get("total_retries_all_stages")
                )

    stats = mesa_stats
    if cr_steps is None and len(stages) <= 1:
        if stats is None:
            stats = extract_reference_run_stats(spec, root_dir=base)
        cr_steps = stats.steps

    if cr_retries is None:
        if len(stages) > 1 and base.resolve() == repo.resolve():
            per_stage = stage_steps_mod.load_mesa_stage_retries().get(spec.key)
            if per_stage is not None:
                cr_retries = sum(per_stage)
        elif len(stages) <= 1:
            if stats is None:
                stats = extract_reference_run_stats(spec, root_dir=base)
            cr_retries = stats.retries

    return cr_steps, cr_retries


def _sanitize_error_message(msg: str) -> str:
    if not msg:
        return ""
    cleaned = msg
    for raw_dir, token in (
        (str(fetch.resolve_mesa_test_inputs_dir()), "$MESA_DIR"),
        (str(fetch.resolve_mesa_histories_dir()), "$SPYRES_HISTORIES_DIR"),
        (str(fetch.resolve_data_dir()), "$SPYRES_DATA_DIR"),
        (str(case_manifest.repo_root()), "<repo>"),
        (str(pathlib.Path.home()), "~"),
    ):
        if raw_dir:
            cleaned = cleaned.replace(raw_dir, token)
    cleaned = re.sub(r"/(?:tmp|var/folders)/[^\s:'\")\]]+", "<tmpdir>", cleaned)
    cleaned = re.sub(r"/(?:home|Users|mnt)/[^\s:'\")\]]+", "<path>", cleaned)
    return cleaned


def first_step_difference(run: tuple[int, ...], mesa: tuple[int, ...]) -> str:
    """Describe the first stage that ends at another model than MESA's.

    Args:
        run: SPYRES's model number at the end of each stage.
        mesa: MESA's model number at the end of each stage.

    Returns:
        ``"step count differs from MESA at stage S (N vs M)"``, or ``""``
        when nothing was reported or every aligned stage agrees. A stage
        MESA does not have counts as a difference.
    """
    if not run or not mesa:
        return ""
    for d in stage_steps_mod.stage_deltas(run, mesa):
        if d.delta != 0:
            return (
                f"step count differs from MESA at stage {d.stage} "
                f"({d.run} vs {d.mesa if d.mesa is not None else 'none'})"
            )
    return ""


def enforced_step_difference(
    run: tuple[int, ...], mesa: tuple[int, ...]
) -> str:
    """Describe why a run fails the exact step-count gate (``DECISIONS #70``).

    Unlike :func:`first_step_difference`, which only reports, the gate
    fails closed: every MESA stage must have a SPYRES stage that ends at
    the same model number, so missing counts on either side and a different
    number of stages are failures.

    Args:
        run: SPYRES's model number at the end of each stage.
        mesa: MESA's model number at the end of each stage.

    Returns:
        The first difference, or ``""`` when both list the same stages and
        every stage ends at MESA's model number.
    """
    if not mesa:
        return "no MESA stage step count to compare with"
    if not run:
        return "no SPYRES stage step count to compare with MESA"
    diff = first_step_difference(run, mesa)
    if diff:
        return diff
    if len(run) != len(mesa):
        return (
            f"stage count differs from MESA ({len(run)} vs {len(mesa)} stages)"
        )
    return ""


_STEP_NOTE_PREFIXES = (
    "step count differs from MESA at stage ",
    "stage count differs from MESA (",
    "no MESA stage step count to compare with",
    "no SPYRES stage step count to compare with MESA",
)


def _drop_step_notes(message: str) -> str:
    """Remove the step-count notes this module adds from ``message``.

    Args:
        message: ``"; "``-joined error notes of a record.

    Returns:
        ``message`` without the notes written by
        :func:`first_step_difference` and :func:`enforced_step_difference`.
    """
    parts = [p for p in message.split("; ") if p]
    return "; ".join(p for p in parts if not p.startswith(_STEP_NOTE_PREFIXES))


@functools.cache
def _mesa_stage_table() -> dict[tuple[str, str], tuple[int, ...]]:
    return stage_steps_mod.load_mesa_stage_steps()


@functools.cache
def _mesa_testhub_table() -> testhub_counters.MesaTesthubTable:
    return testhub_counters.load_mesa_testhub()


def _mesa_stage_steps(key: tuple[str, str]) -> tuple[int, ...]:
    return _mesa_stage_table().get(key, ())


def has_history_reference(spec: case_manifest.CaseManifestEntry) -> bool:
    """Return whether ``spec`` has a stored `MESA` history to compare with.

    A case judged by its artifact (``mesa_26_4_1_artifact``, ``#606``) has a
    reference file but no history.
    """
    return bool(spec.reference_path) and spec.reference_status not in (
        "no_reference_yet",
        "mesa_26_4_1_artifact",
    )


def _infer_run_case_dir(history_path: pathlib.Path) -> pathlib.Path:
    if history_path.parent.name.startswith("LOGS"):
        return history_path.parent.parent
    return history_path.parent


def _infer_ref_case_dir(
    ref_file: pathlib.Path, suite: str, case: str
) -> pathlib.Path:
    for parent in (ref_file.parent, *ref_file.parents):
        if parent.name == case and parent.parent.name == suite:
            return parent
    if ref_file.parent.name.startswith("LOGS"):
        return ref_file.parent.parent
    return ref_file.parent


def _resolve_astero_tracks_dir(
    spec: case_manifest.CaseManifestEntry,
    ref_case_dir: pathlib.Path,
    base: pathlib.Path,
) -> pathlib.Path | None:
    if not spec.track_reference_dir:
        return None
    if (ref_case_dir / "tracks").is_dir():
        return None
    norm = spec.track_reference_dir.replace("\\", "/")
    if norm.startswith("runs/"):
        for cand in (
            base / spec.track_reference_dir,
            fetch.resolve_mesa_histories_dir() / spec.track_reference_dir,
        ):
            if cand.is_dir():
                return cand
    return None


def _evaluate_full_history_comparison(
    spec: case_manifest.CaseManifestEntry,
    outcome: TraceRunOutcome,
    base: pathlib.Path,
    ref_file: pathlib.Path | None,
    stage_ok: bool,
    *,
    max_steps: int | None,
    exact_row_match: bool,
    precomputed_full_comparison: (
        full_history_compare.FullHistoryComparison | None
    ),
    preserve_legacy_verdict: str | None,
) -> full_history_compare.FullHistoryComparison | None:
    if precomputed_full_comparison is not None:
        return precomputed_full_comparison
    if preserve_legacy_verdict is not None:
        return None
    if (
        spec.reference_status == "mesa_26_4_1_artifact"
        or spec.artifact is not None
        or not has_history_reference(spec)
        or not stage_ok
        or outcome.history_path is None
    ):
        return None

    run_file = outcome.history_path
    norm_ref = spec.reference_path.replace("\\", "/")
    is_runs_ref = norm_ref.startswith("runs/")
    is_runs_layout = (
        run_file.name == "binary_history.data"
        or run_file.parent.name.startswith("LOGS")
    )

    if ref_file is None:
        ref_file = resolve_reference_history_path(
            spec.reference_path, root_dir=base
        )

    if is_runs_ref and is_runs_layout:
        ref_case_dir = _infer_ref_case_dir(ref_file, spec.suite, spec.case)
        run_case_dir = _infer_run_case_dir(run_file)
        if (
            spec.suite == "astero"
            and spec.track_reference_dir.replace("\\", "/").startswith("runs/")
            and not (ref_case_dir / "tracks").is_dir()
        ):
            missing_dir = ref_case_dir / "tracks"
            return full_history_compare.FullHistoryComparison(
                suite=spec.suite,
                case=spec.case,
                status="error",
                bit_identical=False,
                byte_identical=False,
                judged_part=None,
                identical_rows=0,
                total_ref_rows=0,
                total_run_rows=0,
                compared_rows=0,
                identical_cols=0,
                total_ref_cols=0,
                total_run_cols=0,
                columns_only_in_ref=(),
                columns_only_in_run=(),
                first_diff=full_history_compare.FirstDiff(
                    part="tracks",
                    kind="missing_ref_file",
                    model_number=None,
                    row_index=-1,
                    run_row_index=None,
                    column="",
                    ref_value=str(missing_dir),
                    run_value=None,
                    abs_diff=None,
                    rel_diff=None,
                    ulp_diff=None,
                ),
                max_abs_diff_per_col={},
                max_rel_diff_per_col={},
                max_ulp_diff_per_col={},
                differing_columns=(),
                parts=(),
                error=f"missing full astero tracks directory: {missing_dir}",
            )
        tdir = _resolve_astero_tracks_dir(spec, ref_case_dir, base)
        comp = full_history_compare.compare_case_runs(
            ref_case_dir,
            run_case_dir,
            suite=spec.suite,
            case=spec.case,
            astero_tracks_dir=tdir,
            include_astero_tracks=True,
            prefix_only=max_steps is not None,
            exact_row_match=exact_row_match,
        )
        if spec.suite == "star" and spec.case != "twin_studies":
            is_multi = outcome.stages_total > 1 or len(outcome.stage_steps) > 1
            has_sl = any(
                p.part == "stage_logs" or p.part.startswith("stage_logs/")
                for p in comp.parts
            )
            distinct_logs = (
                sum(
                    1
                    for p in comp.parts
                    if p.part.startswith("LOGS")
                    and p.part.endswith("/history.data")
                )
                > 1
            )
            if is_multi and not has_sl and not distinct_logs:
                err_msg = (
                    "stage_logs directory missing on both ref and run sides "
                    "for multi-part shared-LOGS star case"
                )
                sl_diff = full_history_compare.FirstDiff(
                    part="stage_logs",
                    kind="missing_ref_file",
                    model_number=None,
                    row_index=-1,
                    run_row_index=None,
                    column="",
                    ref_value=str(ref_case_dir / "stage_logs"),
                    run_value=None,
                    abs_diff=None,
                    rel_diff=None,
                    ulp_diff=None,
                )
                sl_part = full_history_compare.PartComparison(
                    part="stage_logs",
                    ref_path=str(ref_case_dir / "stage_logs"),
                    run_path=str(run_case_dir / "stage_logs"),
                    reference_kind="full",
                    status="error",
                    bit_identical=False,
                    byte_identical=False,
                    ref_rows=0,
                    run_rows=0,
                    compared_rows=0,
                    identical_rows=0,
                    ref_columns=(),
                    run_columns=(),
                    columns_only_in_ref=(),
                    columns_only_in_run=(),
                    shared_cols=0,
                    identical_cols=0,
                    first_diff=sl_diff,
                    max_abs_diff_per_col={},
                    max_rel_diff_per_col={},
                    max_ulp_diff_per_col={},
                    error=err_msg,
                )
                return dataclasses.replace(
                    comp,
                    status="error",
                    bit_identical=False,
                    first_diff=comp.first_diff or sl_diff,
                    parts=(*comp.parts, sl_part),
                    error="; ".join(filter(None, [comp.error, err_msg])),
                )
        return comp

    if is_runs_ref:
        err_msg = (
            f"runs/ reference {norm_ref!r} requires a runs-layout output "
            f"(LOGS*/history.data or binary_history.data), "
            f"got {run_file.name!r}"
        )
        return full_history_compare.FullHistoryComparison(
            suite=spec.suite,
            case=spec.case,
            status="error",
            bit_identical=False,
            byte_identical=False,
            judged_part=None,
            identical_rows=0,
            total_ref_rows=0,
            total_run_rows=0,
            compared_rows=0,
            identical_cols=0,
            total_ref_cols=0,
            total_run_cols=0,
            columns_only_in_ref=(),
            columns_only_in_run=(),
            first_diff=full_history_compare.FirstDiff(
                part=run_file.name,
                kind="missing_run_dir",
                model_number=None,
                row_index=-1,
                run_row_index=None,
                column="",
                ref_value=norm_ref,
                run_value=str(run_file),
                abs_diff=None,
                rel_diff=None,
                ulp_diff=None,
            ),
            max_abs_diff_per_col={},
            max_rel_diff_per_col={},
            max_ulp_diff_per_col={},
            differing_columns=(),
            parts=(),
            error=err_msg,
        )

    part_pairs: list[tuple[str, pathlib.Path, pathlib.Path]] = []
    if spec.track_reference_dir:
        try:
            ref_tracks = resolve_track_reference_paths(
                spec.track_reference_dir, root_dir=base
            )
        except (FileNotFoundError, ValueError):
            ref_tracks = ()
        run_tracks = outcome.track_history_paths
        run_dir_fallback = run_file.parent
        for idx, ref_tp in enumerate(ref_tracks, start=1):
            label = track_key(idx)
            run_tp = (
                run_tracks[idx - 1]
                if idx - 1 < len(run_tracks)
                else run_dir_fallback / f"sample_{idx:04d}_history.data"
            )
            part_pairs.append((label, ref_tp, run_tp))
    else:
        primary_part = (
            "binary_history.data" if spec.suite == "binary" else ref_file.name
        )
        part_pairs.append((primary_part, ref_file, run_file))
        if spec.suite == "binary":
            comp_refs = resolve_binary_component_reference_paths(
                spec.case, root_dir=base
            )
            for cname in sorted(comp_refs):
                run_cpath = run_file.parent / cname / "history.data"
                if (
                    run_cpath.is_file()
                    or run_file.name == "binary_history.data"
                ):
                    part_pairs.append(
                        (f"{cname}/history.data", comp_refs[cname], run_cpath)
                    )

    return full_history_compare.compare_case_runs(
        None,
        run_file.parent,
        suite=spec.suite,
        case=spec.case,
        part_pairs=part_pairs,
        include_astero_tracks=True,
        prefix_only=max_steps is not None,
        exact_row_match=exact_row_match,
    )


def evaluate_case_record(
    spec: case_manifest.CaseManifestEntry,
    known_gaps: dict[tuple[str, str], case_manifest.KnownGapSpec],
    outcome: TraceRunOutcome | None,
    *,
    max_steps: int | None = None,
    root_dir: pathlib.Path | None = None,
    precomputed_comparison: history_compare.HistoryComparison | None = None,
    precomputed_component_comparisons: (
        dict[str, history_compare.HistoryComparison] | None
    ) = None,
    precomputed_has_component_error: bool = False,
    precomputed_mesa_stats: history_compare.HistoryRunStats | None = None,
    enforce_step_counts: bool = False,
    artifact_comparison: artifact_compare.ArtifactComparison | None = None,
    precomputed_full_comparison: (
        full_history_compare.FullHistoryComparison | None
    ) = None,
    preserve_legacy_verdict: str | None = None,
    respect_intervals: bool = True,
) -> CaseHarnessRecord:
    """Combine manifest metadata, run outcome, and comparison into a verdict.

    With ``enforce_step_counts`` a run that would pass but ends a stage at
    another model number than MESA, reports another number of stages, or
    has no per-stage counts on either side is ``fail (step count)``
    (``DECISIONS #70``, :func:`enforced_step_difference`). Without it the
    difference is only reported (``DECISIONS #69``).

    An ``astero`` search case with a manifest ``track_reference_dir`` is
    compared track by track (:func:`compare_search_tracks`, ``#430``): the
    per-track comparisons go to ``component_comparisons`` and the first
    track's comparison is the record's primary ``comparison``.

    A case with ``reference_status = "mesa_26_4_1_artifact"`` (``#606``)
    takes no evolution steps. It passes only when ``artifact_comparison``
    (the run's file against the committed `MESA` file) is within every
    declared tolerance, the run took exactly ``artifact.required_steps``
    steps, and it ended with the required termination. Failures use the
    ordinary wording and the first field out of tolerance goes in the
    error message. For other statuses the comparison is only attached to
    the record.
    """
    gap = known_gaps.get(spec.key)
    gap_issue = gap.issue if gap is not None else ""
    gap_reason = gap.reason if gap is not None else ""
    base = case_manifest.repo_root() if root_dir is None else root_dir
    mesa_stats = precomputed_mesa_stats

    if outcome is None:
        if mesa_stats is None:
            mesa_stats = extract_reference_run_stats(spec, root_dir=base)
        mesa_total_steps, mesa_total_retries = extract_reference_total_counts(
            spec,
            root_dir=base,
            mesa_stats=mesa_stats,
            mesa_stages=_mesa_stage_steps(spec.key),
        )
        if spec.reference_status == "no_reference_yet":
            verdict = "no reference yet"
        elif spec.reference_status == "interim_0b2e6bb":
            verdict = "interim reference (not run)"
        else:
            verdict = "not run"

        return CaseHarnessRecord(
            suite=spec.suite,
            case=spec.case,
            reference_status=spec.reference_status,
            reference_path=spec.reference_path,
            required_termination=spec.required_termination,
            verdict=verdict,
            executed=False,
            run_status="not_run",
            observed_termination="",
            termination_matches=False,
            steps=0,
            retries=0,
            wall_time_sec=0.0,
            peak_rss_gb=0.0,
            known_gap_issue=gap_issue,
            known_gap_reason=gap_reason,
            comparison=None,
            mesa_steps=mesa_stats.steps,
            mesa_retries=mesa_stats.retries,
            mesa_total_steps=mesa_total_steps,
            mesa_total_retries=mesa_total_retries,
            mesa_iters=mesa_stats.iters_sum,
            mesa_mean_iters=mesa_stats.mean_iters,
            mesa_iters_rows=mesa_stats.iters_rows,
        )

    term_ok = case_manifest.termination_matches(
        spec.required_termination, outcome.termination_code
    )
    # The history of a multi-stage run that did not reach its final stage is
    # that of an earlier stage; the reference is the final stage's, so the
    # two are not compared (no column verdict either way).
    stage_ok = outcome.final_stage_reached
    comp: history_compare.HistoryComparison | None = (
        history_compare.re_evaluate_comparison(precomputed_comparison, spec)
        if precomputed_comparison is not None and stage_ok
        else None
    )
    comp_err = _sanitize_error_message(outcome.error_message)
    if not stage_ok and has_history_reference(spec):
        where = (
            f"ended in stage {outcome.stage_reached} of {outcome.stages_total}"
            if outcome.stage_reached is not None
            else f"stage not established ({outcome.stages_total} stages)"
        )
        note = (
            f"run {where}; history not compared with the final-stage "
            "MESA reference"
        )
        if note not in comp_err:
            comp_err = "; ".join(filter(None, [comp_err, note]))
    run_iters = outcome.iters
    run_mean_iters = outcome.mean_iters
    run_final_steps: int | None = None
    ref_file: pathlib.Path | None = None

    if comp is None and has_history_reference(spec) and stage_ok:
        ref_file = resolve_reference_history_path(
            spec.reference_path, root_dir=base
        )
        ref_tbl = history_compare.load_run_history(ref_file)
        expected_ver = fetch.load_upstream_reference().version_number
        if (
            spec.reference_status == "mesa_26_4_1"
            and not ref_tbl.provenance_comment
            and ref_tbl.mesa_version_number != expected_ver
        ):
            raise ValueError(
                f"{spec.reference_path}: expected MESA version_number "
                f"{expected_ver!r}, got {ref_tbl.mesa_version_number!r}"
            )
        if spec.independent_var not in ref_tbl.columns:
            raise KeyError(
                f"{spec.reference_path}: missing independent_var "
                f"{spec.independent_var!r}"
            )
        if mesa_stats is None:
            mesa_stats = extract_reference_run_stats(
                spec, root_dir=base, ref_tbl=ref_tbl
            )
        ref_tbl = _augment_ref_columns(ref_tbl, spec, expected_ver, base)
        # An astero search case with per-track references is compared track
        # by track below: its LOGS/history.data holds a different track than
        # the reference at reference_path (#430).
        if outcome.history_path is not None and not spec.track_reference_dir:
            try:
                run_tbl = history_compare.load_run_history(outcome.history_path)
                if run_iters is None or run_final_steps is None:
                    r_stats = history_compare.extract_history_run_stats(
                        run_tbl, spec.suite
                    )
                    if run_iters is None:
                        run_iters = r_stats.iters_sum
                        run_mean_iters = r_stats.mean_iters
                    if run_final_steps is None:
                        run_final_steps = r_stats.steps
                comp = history_compare.compare_histories(ref_tbl, run_tbl, spec)
            except (OSError, ValueError, KeyError) as err:
                err_s = _sanitize_error_message(str(err))
                comp_err = f"{comp_err}; compare error: {err_s}".strip("; ")
    elif mesa_stats is None:
        mesa_stats = extract_reference_run_stats(spec, root_dir=base)
    if (
        (run_iters is None or (run_final_steps is None and stage_ok))
        and outcome.history_path is not None
        and outcome.history_path.is_file()
    ):
        try:
            r_tbl = history_compare.load_run_history(outcome.history_path)
            r_stats = history_compare.extract_history_run_stats(
                r_tbl, spec.suite
            )
            if run_iters is None:
                run_iters = r_stats.iters_sum
                run_mean_iters = r_stats.mean_iters
            if stage_ok and run_final_steps is None:
                run_final_steps = r_stats.steps
        except (OSError, ValueError):
            pass

    comp_map: dict[str, history_compare.HistoryComparison] = {}
    has_comp_err = precomputed_has_component_error
    if precomputed_component_comparisons is not None:
        track_mode = bool(spec.track_reference_dir)
        comp_map = {
            cname: history_compare.re_evaluate_comparison(
                ccomp, spec if track_mode else spec.component_spec(cname)
            )
            for cname, ccomp in precomputed_component_comparisons.items()
        }
    elif (
        spec.track_reference_dir
        and spec.reference_status == "mesa_26_4_1"
        and precomputed_comparison is None
        and (outcome.track_history_paths or outcome.history_path is not None)
    ):
        comp_map, track_errors = compare_search_tracks(
            spec,
            resolve_track_reference_paths(
                spec.track_reference_dir, root_dir=base
            ),
            outcome.track_history_paths,
            run_complete=outcome.status == "ok" and max_steps is None,
            expected_version=fetch.load_upstream_reference().version_number,
        )
        if track_errors:
            comp_err = "; ".join([comp_err, *track_errors]).strip("; ")
            has_comp_err = True
        comp = comp_map.get(track_key(1)) or comp_map.get(
            track_key(1, prefix=True)
        )
    elif (
        spec.suite == "binary"
        and has_history_reference(spec)
        and outcome.history_path is not None
    ):
        expected_ver_c = fetch.load_upstream_reference().version_number
        comp_refs = resolve_binary_component_reference_paths(
            spec.case, root_dir=base
        )
        for cname, ref_cpath in comp_refs.items():
            cspec = spec.component_spec(cname, str(ref_cpath))
            ref_ctbl = history_compare.load_history_file(ref_cpath)
            if (
                spec.reference_status == "mesa_26_4_1"
                and not ref_ctbl.provenance_comment
                and ref_ctbl.mesa_version_number != expected_ver_c
            ):
                raise ValueError(
                    f"{spec.case}/{cname}: expected MESA version_number "
                    f"{expected_ver_c!r}, got {ref_ctbl.mesa_version_number!r}"
                )
            if cspec.independent_var not in ref_ctbl.columns:
                raise KeyError(
                    f"{spec.case}/{cname}: missing independent_var "
                    f"{cspec.independent_var!r}"
                )
            run_cpath = outcome.history_path.parent / cname / "history.data"
            if run_cpath.is_file():
                try:
                    run_ctbl = history_compare.load_history_file(run_cpath)
                    comp_map[cname] = history_compare.compare_histories(
                        ref_ctbl, run_ctbl, cspec
                    )
                except (OSError, ValueError, KeyError) as err:
                    err_s = _sanitize_error_message(str(err))
                    comp_err = (
                        f"{comp_err}; {cname} compare error: {err_s}".strip(
                            "; "
                        )
                    )
                    has_comp_err = True
            elif outcome.history_path.name == "binary_history.data":
                comp_err = f"{comp_err}; missing {cname}/history.data".strip(
                    "; "
                )
                has_comp_err = True

    # A run that continued past unsupported controls (#147 opt-out) did not
    # do what the inlist asks. Its numbers are diagnostic and it can never
    # satisfy the tolerance condition of any verdict.
    if spec.reference_status == "mesa_26_4_1_artifact" and spec.artifact:
        # Both sides take zero steps (DECISIONS #70): a different count, or
        # a missing or differing file, is a failure with its own message.
        steps_ok = outcome.steps == spec.artifact.required_steps
        art_notes = []
        if not steps_ok:
            art_notes.append(
                f"run took {outcome.steps} steps, MESA "
                f"{spec.artifact.required_steps}"
            )
        if artifact_comparison is None:
            art_notes.append("artifact not compared")
        elif not artifact_comparison.ok:
            art_notes.append(artifact_comparison.message)
        # A stored row re-judged at merge already carries these notes in
        # its error message; append each note once so merging is idempotent.
        # A note can itself contain "; ", so match it as a delimited run.
        padded = f"; {comp_err}; "
        art_notes = [n for n in art_notes if f"; {n}; " not in padded]
        if art_notes:
            comp_err = "; ".join(filter(None, [comp_err, *art_notes]))
        tol_ok = (
            artifact_comparison is not None
            and artifact_comparison.ok
            and steps_ok
            and not outcome.controls_ignored
        )
    else:
        tol_ok = (
            comp is not None
            and comp.within_final_tolerances
            and comp.within_track_tolerances
            and not has_comp_err
            and all(
                c.within_final_tolerances and c.within_track_tolerances
                for c in comp_map.values()
            )
            and not outcome.controls_ignored
        )
    smoke_note = " (controls ignored)" if outcome.controls_ignored else ""
    run_stages = outcome.stage_steps
    mesa_stages = _mesa_stage_steps(spec.key)
    if (
        not run_stages
        and spec.suite != "star"
        and len(mesa_stages) == 1
        and outcome.history_path is not None
    ):
        # Binary and astero reports carry no per-stage model numbers; a
        # single-stage MESA run is compared by total steps. For a binary
        # run that is the binary model number at termination, which is
        # what mesa_stage_steps.json records for binaries: star 1's count,
        # which MESA's binary suite prints
        # (binary/job/binary_test_suite_extras.inc:126-127), stops early
        # when star 1 becomes a point mass (binary/double_bh: 888 of 1022;
        # DECISIONS #84).
        run_stages = (outcome.steps,)
    step_diff = (
        first_step_difference(run_stages, mesa_stages)
        if outcome.status == "ok" and max_steps is None
        else ""
    )
    if enforce_step_counts:
        # A stored row carries the step notes of the MESA table it was
        # judged against; drop them so it is judged against the current one.
        comp_err = _drop_step_notes(comp_err)
    if enforce_step_counts and step_diff and step_diff not in comp_err:
        comp_err = "; ".join(filter(None, [comp_err, step_diff]))
    # The enforced gate fails closed: missing stage counts or a different
    # number of stages cannot pass. An artifact case has its own exact step
    # check (``artifact.required_steps``).
    step_gate = (
        enforced_step_difference(run_stages, mesa_stages)
        if enforce_step_counts
        and outcome.status == "ok"
        and max_steps is None
        and spec.reference_status == "mesa_26_4_1"
        else ""
    )
    is_undeclared = False
    is_stale_gap = False

    full_comp = _evaluate_full_history_comparison(
        spec,
        outcome,
        base,
        ref_file,
        stage_ok,
        max_steps=max_steps,
        exact_row_match=respect_intervals,
        precomputed_full_comparison=precomputed_full_comparison,
        preserve_legacy_verdict=preserve_legacy_verdict,
    )

    if max_steps is not None:
        mode_note = (
            f" (numerics_mode={outcome.numerics_mode})"
            if outcome.numerics_mode != "strict"
            else ""
        )
        if outcome.status == "ok":
            verdict = f"smoke: {outcome.steps} steps{mode_note}{smoke_note}"
        else:
            verdict = (
                f"smoke: {outcome.status} ({outcome.steps} steps)"
                f"{mode_note}{smoke_note}"
            )
    elif spec.reference_status == "no_reference_yet":
        verdict = "no reference yet"
    elif spec.reference_status == "interim_0b2e6bb":
        if outcome.numerics_mode != "strict":
            verdict = f"diagnostic (numerics_mode={outcome.numerics_mode})"
            is_undeclared = True
        elif outcome.status in ("timeout", "oom_killed"):
            verdict = f"interim reference ({outcome.status})"
        elif outcome.status != "ok" or comp is None:
            verdict = "interim reference (run failed)"
        elif not term_ok:
            verdict = "interim reference (wrong termination)"
        elif tol_ok:
            verdict = "interim reference (within tol)"
        else:
            verdict = "interim reference (outside tol)"
        if outcome.numerics_mode != "strict":
            pass
        elif verdict == "interim reference (within tol)":
            is_stale_gap = gap is not None
        else:
            is_undeclared = gap is None
    elif outcome.numerics_mode != "strict":
        # DECISIONS #103: non-strict runs can never pass and are recorded as
        # diagnostic.
        verdict = f"diagnostic (numerics_mode={outcome.numerics_mode})"
        is_undeclared = True
    else:
        has_missing_stage_logs = full_comp is not None and (
            (
                full_comp.first_diff is not None
                and full_comp.first_diff.kind == "asymmetric_stage_logs"
            )
            or any(
                p.part == "stage_logs"
                or (
                    p.first_diff is not None
                    and p.first_diff.kind == "asymmetric_stage_logs"
                )
                for p in full_comp.parts
            )
        )
        if outcome.status == "ok" and term_ok and tol_ok:
            if spec.uses_pulsation_scaffolding:
                verdict = f"scaffolding ({spec.scaffolding_issue})"
            elif spec.uses_library_extras or spec.extras_status == "unported":
                # A case whose upstream extras logic is not executed did not
                # run what upstream runs, so it cannot count as passing.
                if gap is not None:
                    verdict = f"declared gap ({gap.issue})"
                else:
                    verdict = "fail (undeclared)"
                    is_undeclared = True
            elif step_gate:
                # Within every tolerance but another step count than MESA,
                # or no per-stage counts to compare (DECISIONS #70): not a
                # pass.
                if step_gate not in comp_err:
                    comp_err = "; ".join(filter(None, [comp_err, step_gate]))
                if gap is not None:
                    verdict = f"declared gap ({gap.issue})"
                else:
                    verdict = "fail (step count)"
                    is_undeclared = True
            elif preserve_legacy_verdict in (
                "pass",
                "unmeasured (pre-strict)",
            ):
                # Stored pre-DECISIONS-#103 baseline rows lacking bit-identity
                # evidence cannot count as passes (DECISIONS #103).
                verdict = "unmeasured (pre-strict)"
                is_stale_gap = False
            else:
                if (
                    spec.reference_status == "mesa_26_4_1_artifact"
                    and spec.artifact
                ):
                    strict_identical = (
                        artifact_comparison is not None
                        and artifact_comparison.ok
                        and artifact_comparison.byte_identical
                    )
                    full_io_error = False
                else:
                    strict_identical = (
                        full_comp is not None
                        and full_comp.status == "bit_identical"
                        and full_comp.bit_identical
                        and all(
                            p.reference_kind != "thinned_track"
                            for p in full_comp.parts
                        )
                    )
                    full_io_error = full_comp is not None and (
                        full_comp.status in ("error", "no_history")
                        or has_missing_stage_logs
                    )

                strict_step_diff = (
                    enforced_step_difference(run_stages, mesa_stages)
                    if (
                        strict_identical
                        and not has_missing_stage_logs
                        and max_steps is None
                        and spec.reference_status == "mesa_26_4_1"
                    )
                    else ""
                )
                if strict_step_diff:
                    if strict_step_diff not in comp_err:
                        comp_err = "; ".join(
                            filter(None, [comp_err, strict_step_diff])
                        )
                    if gap is not None:
                        verdict = f"declared gap ({gap.issue})"
                    else:
                        verdict = "fail (step count)"
                        is_undeclared = True
                elif strict_identical and not has_missing_stage_logs:
                    verdict = "pass"
                    is_stale_gap = gap is not None
                elif full_io_error:
                    if full_comp is not None and full_comp.error:
                        err_s = _sanitize_error_message(full_comp.error)
                        if err_s and err_s not in comp_err:
                            comp_err = "; ".join(
                                filter(None, [comp_err, err_s])
                            )
                    elif (
                        full_comp is not None
                        and full_comp.status == "no_history"
                        and "no history comparison rows" not in comp_err
                    ):
                        comp_err = "; ".join(
                            filter(
                                None, [comp_err, "no history comparison rows"]
                            )
                        )
                    if has_missing_stage_logs:
                        # A multi-part shared-LOGS case lacking stage_logs/ on
                        # either side must fail explicitly (never 'diverged' or
                        # pass).
                        verdict = "fail (missing stage_logs)"
                        is_undeclared = True
                    elif gap is not None:
                        verdict = f"declared gap ({gap.issue})"
                    else:
                        verdict = "fail (undeclared)"
                        is_undeclared = True
                else:
                    if (
                        full_comp is not None
                        and full_comp.error
                        and spec.reference_status != "mesa_26_4_1_artifact"
                    ):
                        err_s = _sanitize_error_message(full_comp.error)
                        if err_s and err_s not in comp_err:
                            comp_err = "; ".join(
                                filter(None, [comp_err, err_s])
                            )
                    if (
                        spec.reference_status == "mesa_26_4_1_artifact"
                        and artifact_comparison is not None
                        and not artifact_comparison.byte_identical
                        and artifact_comparison.message
                        and artifact_comparison.message not in comp_err
                    ):
                        comp_err = "; ".join(
                            filter(
                                None, [comp_err, artifact_comparison.message]
                            )
                        )
                    if gap is not None:
                        verdict = f"tolerance pass ({gap.issue})"
                        is_stale_gap = False
                    else:
                        verdict = "fail (not bit-identical)"
                        is_undeclared = True
        elif has_missing_stage_logs:
            if full_comp is not None and full_comp.error:
                err_s = _sanitize_error_message(full_comp.error)
                if err_s and err_s not in comp_err:
                    comp_err = "; ".join(filter(None, [comp_err, err_s]))
            verdict = "fail (missing stage_logs)"
            is_undeclared = True
        elif gap is not None:
            verdict = f"declared gap ({gap.issue})"
        elif outcome.status in ("timeout", "oom_killed"):
            # A run cut off by its time or memory budget is inconclusive: it
            # never counts as passing, and the baseline gate checks it as a
            # prefix of the committed row (DECISIONS #59).
            verdict = f"inconclusive ({outcome.status})"
        elif outcome.status == "diverged":
            # Stopped by --early-stop-on-divergence: a tracked column was
            # already out of its along-track tolerance, so the case cannot
            # pass (DECISIONS #69). The column and age are in the message.
            verdict = "fail (early stop)"
            is_undeclared = True
        elif outcome.status == "step_overrun":
            # Stopped by the step cap: the run passed 1.5 x MESA's step
            # count, so it cannot take MESA's step count (DECISIONS #70) and
            # fails outright rather than being inconclusive (DECISIONS #90).
            verdict = "fail (step overrun)"
            is_undeclared = True
        else:
            verdict = "fail (undeclared)"
            is_undeclared = True

    mesa_total_steps, mesa_total_retries = extract_reference_total_counts(
        spec,
        root_dir=base,
        ref_file=ref_file,
        mesa_stats=mesa_stats,
        mesa_stages=mesa_stages,
    )
    total_counts = (mesa_total_steps, mesa_total_retries)

    return CaseHarnessRecord(
        suite=spec.suite,
        case=spec.case,
        reference_status=spec.reference_status,
        reference_path=spec.reference_path,
        required_termination=spec.required_termination,
        verdict=verdict,
        executed=True,
        run_status=outcome.status,
        observed_termination=outcome.termination_code,
        termination_matches=term_ok,
        steps=outcome.steps,
        retries=(
            outcome.star1_retries
            if spec.suite == "binary" and outcome.star1_retries is not None
            else outcome.retries
        ),
        wall_time_sec=outcome.wall_time_sec,
        peak_rss_gb=outcome.peak_rss_gb,
        known_gap_issue=gap_issue,
        known_gap_reason=gap_reason,
        comparison=comp,
        error_message=comp_err,
        is_undeclared_failure=is_undeclared,
        is_stale_known_gap=is_stale_gap,
        controls_ignored=outcome.controls_ignored,
        n_controls_ignored=outcome.n_controls_ignored,
        strict_rejection=_sanitize_error_message(outcome.strict_rejection),
        extras_unported_issue=(
            spec.extras_issue if spec.extras_status == "unported" else ""
        ),
        component_comparisons=comp_map,
        has_component_error=has_comp_err,
        iters=run_iters,
        mean_iters=run_mean_iters,
        stage_steps=run_stages,
        mesa_stage_steps=mesa_stages,
        stages_total=outcome.stages_total,
        stage_reached=outcome.stage_reached,
        star1_final_model_number=outcome.star1_final_model_number,
        artifact_comparison=artifact_comparison,
        stage_counters=outcome.stage_counters,
        mesa_steps=mesa_stats.steps if mesa_stats is not None else None,
        final_stage_steps=run_final_steps,
        mesa_retries=mesa_stats.retries if mesa_stats is not None else None,
        mesa_total_steps=total_counts[0],
        mesa_total_retries=total_counts[1],
        mesa_iters=mesa_stats.iters_sum if mesa_stats is not None else None,
        mesa_mean_iters=(
            mesa_stats.mean_iters if mesa_stats is not None else None
        ),
        mesa_iters_rows=(
            mesa_stats.iters_rows if mesa_stats is not None else 0
        ),
        full_comparison=full_comp,
        numerics_mode=outcome.numerics_mode,
    )
