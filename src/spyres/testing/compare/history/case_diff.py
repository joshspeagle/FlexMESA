# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-part file and case-level full-history run comparison."""

from __future__ import annotations

import pathlib
from collections.abc import Collection, Sequence

from spyres.data import fetch
from spyres.testing.compare.history import diff as _hist_diff
from spyres.testing.compare.history import loader as _hist_loader
from spyres.testing.compare.history import types as _hist_types


def _history_file_group(
    path: pathlib.Path,
    *,
    join_map_history: bool,
) -> list[pathlib.Path]:
    """Return ``[path]`` plus sibling ``map_history.data`` when appropriate."""
    files = [path]
    if join_map_history and path.name == "history.data":
        extra = path.parent / _hist_types.MAP_HISTORY_NAME
        if extra.is_file():
            files.append(extra)
    return files


def compare_history_files(
    ref_path: pathlib.Path | str,
    run_path: pathlib.Path | str,
    *,
    part: str = "history.data",
    join_map_history: bool = True,
    reference_kind: _hist_types.ReferenceKind = "full",
    prefix_only: bool = False,
    exact_row_match: bool = True,
    ignored_header_keys: Collection[
        str
    ] = _hist_types.DEFAULT_IGNORED_HEADER_KEYS,
) -> _hist_types.PartComparison:
    """Load and compare a reference history file against a run history file.

    Args:
        ref_path: Reference MESA history file path.
        run_path: Candidate SPYRES history file path.
        part: Relative part label reported in outputs.
        join_map_history: Join sibling ``map_history.data`` when present.
        reference_kind: ``"full"`` or ``"thinned_track"``.
        prefix_only: Compare only the model range covered by the run.
        exact_row_match: Require 1-to-1 row counts and model numbers.
        ignored_header_keys: Header metadata keys excluded from scalar checks
            (default excludes ``date``, ``compiler``, ``build``,
            ``MESA_SDK_version``, ``math_backend``).

    Returns:
        ``PartComparison`` describing bit-identity and differences.
    """
    rp = pathlib.Path(ref_path)
    fp = pathlib.Path(run_path)
    if not rp.is_file():
        return _hist_diff._error_part(
            part,
            str(rp),
            str(fp),
            reference_kind,
            "missing_ref_file",
            f"missing reference history file: {rp}",
            status="error",
        )
    if not fp.is_file():
        return _hist_diff._error_part(
            part,
            str(rp),
            str(fp),
            reference_kind,
            "missing_run_file",
            f"missing run history file: {fp}",
            status="error",
        )
    try:
        ref_tbl = _hist_loader.load_full_run_history(
            rp, join_map_history=join_map_history
        )
    except (OSError, ValueError) as exc:
        return _hist_diff._error_part(
            part,
            str(rp),
            str(fp),
            reference_kind,
            "parse_error",
            f"failed to load reference {rp}: {exc}",
            status="error",
        )
    try:
        run_tbl = _hist_loader.load_full_run_history(
            fp, join_map_history=join_map_history
        )
    except (OSError, ValueError) as exc:
        return _hist_diff._error_part(
            part,
            str(rp),
            str(fp),
            reference_kind,
            "parse_error",
            f"failed to load run {fp}: {exc}",
            status="error",
            ref_table=ref_tbl,
        )

    byte_eq = _hist_loader._files_byte_identical(
        _history_file_group(rp, join_map_history=join_map_history),
        _history_file_group(fp, join_map_history=join_map_history),
    )
    return _hist_diff.compare_history_tables(
        ref_tbl,
        run_tbl,
        part=part,
        ref_path=str(rp),
        run_path=str(fp),
        reference_kind=reference_kind,
        byte_identical=byte_eq,
        prefix_only=prefix_only,
        exact_row_match=exact_row_match,
        ignored_header_keys=ignored_header_keys,
    )


def _locate_run_file_for_part(
    run_dir: pathlib.Path,
    part_rel: str,
    total_parts: int,
    *,
    is_astero_track: bool,
) -> pathlib.Path | None:
    """Resolve the candidate SPYRES history path for ``part_rel``."""
    if is_astero_track:
        idx = int(part_rel.split("_", 1)[1])
        fname = f"sample_{idx:04d}_history.data"
        direct = run_dir / fname
        if direct.is_file():
            return direct
        matches = sorted(p for p in run_dir.rglob(fname) if p.is_file())
        return matches[0] if matches else None

    if run_dir.is_file():
        return run_dir if total_parts == 1 else None

    direct = run_dir / part_rel
    if direct.is_file():
        return direct

    if total_parts == 1 and part_rel.endswith("history.data"):
        flat = run_dir / "history.data"
        if flat.is_file():
            return flat
        logs_flat = run_dir / "LOGS" / "history.data"
        if logs_flat.is_file():
            return logs_flat
    return None


def _scan_run_history_files(
    run_root: pathlib.Path,
    *,
    include_tracks: bool = True,
) -> list[pathlib.Path]:
    """Return sorted deduplicated history files present inside ``run_root``."""
    if not run_root.is_dir():
        return []
    seen: dict[pathlib.Path, pathlib.Path] = {}

    def _add(cand: pathlib.Path) -> None:
        if cand.is_file():
            seen.setdefault(cand.resolve(), cand)

    for single in (
        "binary_history.data",
        "history.data",
        _hist_types.MAP_HISTORY_NAME,
    ):
        _add(run_root / single)
    for pattern in (
        "LOGS*/history.data",
        f"LOGS*/{_hist_types.MAP_HISTORY_NAME}",
        "part_*/LOGS*/history.data",
        f"part_*/LOGS*/{_hist_types.MAP_HISTORY_NAME}",
        "stage_logs/part_*/history.data",
        f"stage_logs/part_*/{_hist_types.MAP_HISTORY_NAME}",
        "stage_logs/part_*/LOGS*/history.data",
    ):
        for match in sorted(run_root.glob(pattern)):
            _add(match)
    if include_tracks:
        for match in sorted(run_root.glob("tracks/track_*.data")):
            if _hist_types._TRACK_RE.match(match.name):
                _add(match)
        for match in sorted(run_root.rglob("sample_*_history.data")):
            if _hist_types._SAMPLE_RE.match(match.name):
                _add(match)
    return sorted(
        seen.values(), key=lambda p: p.relative_to(run_root).as_posix()
    )


def _aggregate_case_comparison(
    suite: str,
    case: str,
    parts: tuple[_hist_types.PartComparison, ...],
    judged_part: str | None,
    *,
    prefix_only: bool = False,
    exact_row_match: bool = True,
    extra_run_files: tuple[str, ...] = (),
    ignored_header_keys: Collection[
        str
    ] = _hist_types.DEFAULT_IGNORED_HEADER_KEYS,
    include_astero_tracks: bool = True,
) -> _hist_types.FullHistoryComparison:
    """Aggregate per-part comparisons into a ``FullHistoryComparison``."""
    ignored_sorted = tuple(sorted(set(ignored_header_keys)))
    if not parts:
        status_empty: _hist_types.StatusType = (
            "diverged" if extra_run_files else "no_history"
        )
        return _hist_types.FullHistoryComparison(
            suite=suite,
            case=case,
            status=status_empty,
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
            first_diff=None,
            max_abs_diff_per_col={},
            max_rel_diff_per_col={},
            max_ulp_diff_per_col={},
            differing_columns=(),
            parts=(),
            error="",
            prefix_only=prefix_only,
            exact_row_match=exact_row_match,
            extra_run_files=extra_run_files,
            header_diffs=(),
            ignored_header_keys=ignored_sorted,
            include_astero_tracks=include_astero_tracks,
        )

    multi = len(parts) > 1

    def _key(part_name: str, col: str) -> str:
        return f"{part_name}:{col}" if multi else col

    only_ref: list[str] = []
    only_run: list[str] = []
    max_abs: dict[str, float] = {}
    max_rel: dict[str, float | None] = {}
    max_ulp: dict[str, int | None] = {}
    diff_cols: list[str] = []
    errors: list[str] = []
    all_header_diffs: list[_hist_types.HeaderDiff] = []

    for p in parts:
        all_header_diffs.extend(p.header_diffs)

    has_err = any(p.status == "error" for p in parts)
    has_div = (
        any(p.status == "diverged" for p in parts)
        or bool(extra_run_files)
        or bool(all_header_diffs)
    )
    active_parts = [p for p in parts if p.status != "no_history"]
    compared_total = sum(p.compared_rows for p in parts)
    status: _hist_types.StatusType
    if has_err:
        status = "error"
    elif has_div:
        status = "diverged"
    elif not active_parts or compared_total == 0:
        status = "no_history"
    elif prefix_only or any(
        p.status == "prefix_identical" for p in active_parts
    ):
        status = "prefix_identical"
    elif (
        (not exact_row_match)
        or (not include_astero_tracks)
        or any(p.status == "subset_identical" for p in active_parts)
    ):
        status = "subset_identical"
    else:
        status = "bit_identical"

    all_bit = status == "bit_identical"
    all_byte = (
        status in ("bit_identical", "prefix_identical", "subset_identical")
        and bool(active_parts)
        and all(p.byte_identical for p in parts)
    )

    first_diff: _hist_types.FirstDiff | None = None
    for p in parts:
        if p.error:
            errors.append(f"{p.part}: {p.error}")
        if (
            first_diff is None
            and p.first_diff is not None
            and (p.status in ("diverged", "error") or status == "no_history")
        ):
            first_diff = p.first_diff
        for c in p.columns_only_in_ref:
            only_ref.append(_key(p.part, c))
        for c in p.columns_only_in_run:
            only_run.append(_key(p.part, c))
        for c in p.differing_columns:
            diff_cols.append(_key(p.part, c))
        for c, v in p.max_abs_diff_per_col.items():
            max_abs[_key(p.part, c)] = v
        for c, v_rel in p.max_rel_diff_per_col.items():
            max_rel[_key(p.part, c)] = v_rel
        for c, v_ulp in p.max_ulp_diff_per_col.items():
            max_ulp[_key(p.part, c)] = v_ulp

    return _hist_types.FullHistoryComparison(
        suite=suite,
        case=case,
        status=status,
        bit_identical=all_bit,
        byte_identical=all_byte,
        judged_part=judged_part,
        identical_rows=sum(p.identical_rows for p in parts),
        total_ref_rows=sum(p.ref_rows for p in parts),
        total_run_rows=sum(p.run_rows for p in parts),
        compared_rows=compared_total,
        identical_cols=sum(p.identical_cols for p in parts),
        total_ref_cols=sum(p.total_ref_cols for p in parts),
        total_run_cols=sum(p.total_run_cols for p in parts),
        columns_only_in_ref=tuple(only_ref),
        columns_only_in_run=tuple(only_run),
        first_diff=first_diff,
        max_abs_diff_per_col=max_abs,
        max_rel_diff_per_col=max_rel,
        max_ulp_diff_per_col=max_ulp,
        differing_columns=tuple(diff_cols),
        parts=parts,
        error="; ".join(errors),
        prefix_only=prefix_only,
        exact_row_match=exact_row_match,
        extra_run_files=extra_run_files,
        header_diffs=tuple(all_header_diffs),
        ignored_header_keys=ignored_sorted,
        include_astero_tracks=include_astero_tracks,
    )


def _extra_run_file_part(
    rel: str,
    run_fp: pathlib.Path,
) -> _hist_types.PartComparison:
    """Build a ``diverged`` ``PartComparison`` for an unexpected run file."""
    run_cols: tuple[str, ...] = ()
    run_rows = 0
    try:
        tbl = _hist_loader.load_full_history_file(run_fp)
        run_cols = tbl.column_names
        run_rows = tbl.num_rows
    except (OSError, ValueError):
        pass
    return _hist_types.PartComparison(
        part=rel,
        ref_path=None,
        run_path=str(run_fp),
        reference_kind="full",
        status="diverged",
        bit_identical=False,
        byte_identical=False,
        ref_rows=0,
        run_rows=run_rows,
        compared_rows=0,
        identical_rows=0,
        ref_columns=(),
        run_columns=run_cols,
        columns_only_in_ref=(),
        columns_only_in_run=run_cols,
        shared_cols=0,
        identical_cols=0,
        first_diff=_hist_types.FirstDiff(
            part=rel,
            kind="extra_run_file",
            model_number=None,
            row_index=-1,
            run_row_index=0,
            column="",
            ref_value="absent",
            run_value=rel,
            abs_diff=None,
            rel_diff=None,
            ulp_diff=None,
        ),
        max_abs_diff_per_col={},
        max_rel_diff_per_col={},
        max_ulp_diff_per_col={},
        differing_columns=(),
        error="",
    )


def compare_case_runs(
    ref_dir: pathlib.Path | str | None,
    run_dir: pathlib.Path | str,
    *,
    suite: str = "",
    case: str = "",
    part_pairs: Sequence[tuple[str, pathlib.Path | str, pathlib.Path | str]]
    | None = None,
    astero_tracks_dir: pathlib.Path | str | None = None,
    include_astero_tracks: bool = True,
    prefix_only: bool = False,
    exact_row_match: bool = True,
    ignored_header_keys: Collection[
        str
    ] = _hist_types.DEFAULT_IGNORED_HEADER_KEYS,
) -> _hist_types.FullHistoryComparison:
    """Compare all history parts of a SPYRES run against MESA ``26.4.1``.

    Args:
        ref_dir: Reference case directory (or single history file). When
            ``None`` and ``part_pairs`` is ``None``, resolves
            ``<mesa_histories>/runs/<suite>/<case>``.
        run_dir: Candidate SPYRES output directory (or single history file).
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case: Case name.
        part_pairs: Optional explicit sequence of
            ``(part_label, ref_path, run_path)`` tuples overriding automatic
            part discovery.
        astero_tracks_dir: Optional directory holding ``track_NNNN.data``.
        include_astero_tracks: Whether to compare per-track ``astero`` search
            files when available. When False, emits ``"subset_identical"``
            (never ``"bit_identical"``).
        prefix_only: When True, compare covered ``model_number`` ranges and
            reached parts only (for partial/windowed ``trace`` runs; emits
            ``"prefix_identical"`` with ``bit_identical=False`` when matching).
        exact_row_match: When True (default), enforce 1-to-1 row counts and
            ``model_number`` ordering (for ``--respect-intervals`` runs). When
            False, emits ``"subset_identical"`` with ``bit_identical=False``.
        ignored_header_keys: Header metadata keys excluded from bit-for-bit
            scalar comparison. Defaults to ``DEFAULT_IGNORED_HEADER_KEYS``
            (``date``, ``compiler``, ``build``, ``MESA_SDK_version``,
            ``math_backend``).

    Returns:
        Aggregated ``FullHistoryComparison`` covering every resolved part.
    """
    if part_pairs is not None:
        parts = tuple(
            compare_history_files(
                rp,
                fp,
                part=label,
                prefix_only=prefix_only,
                exact_row_match=exact_row_match,
                ignored_header_keys=ignored_header_keys,
            )
            for label, rp, fp in part_pairs
        )
        judged = parts[-1].part if parts else None
        if suite == "binary":
            for p in parts:
                if p.part == "binary_history.data":
                    judged = p.part
                    break
        return _aggregate_case_comparison(
            suite,
            case,
            parts,
            judged,
            prefix_only=prefix_only,
            exact_row_match=exact_row_match,
            ignored_header_keys=ignored_header_keys,
            include_astero_tracks=include_astero_tracks,
        )

    try:
        resolved_parts, has_history = _hist_loader.resolve_case_reference_parts(
            suite,
            case,
            ref_dir=ref_dir,
            astero_tracks_dir=astero_tracks_dir,
            include_astero_tracks=include_astero_tracks,
        )
    except FileNotFoundError as exc:
        err_part = _hist_diff._error_part(
            "LOGS/history.data",
            str(ref_dir) if ref_dir is not None else None,
            str(run_dir),
            "full",
            "missing_ref_file",
            str(exc),
            status="error",
        )
        return _aggregate_case_comparison(
            suite,
            case,
            (err_part,),
            None,
            prefix_only=prefix_only,
            exact_row_match=exact_row_match,
            ignored_header_keys=ignored_header_keys,
            include_astero_tracks=include_astero_tracks,
        )

    run_root = pathlib.Path(run_dir)
    if ref_dir is None and suite and case:
        rdir = fetch.resolve_mesa_histories_dir() / "runs" / suite / case
    elif ref_dir is not None:
        rdir = pathlib.Path(ref_dir)
    else:
        rdir = run_root

    if not run_root.exists():
        err_part = _hist_diff._error_part(
            "LOGS/history.data",
            str(rdir),
            str(run_root),
            "full",
            "missing_run_dir",
            f"missing run path: {run_root}",
            status="error",
        )
        return _aggregate_case_comparison(
            suite,
            case,
            (err_part,),
            None,
            prefix_only=prefix_only,
            exact_row_match=exact_row_match,
            ignored_header_keys=ignored_header_keys,
            include_astero_tracks=include_astero_tracks,
        )

    ref_has_stage_logs = rdir.is_dir() and (rdir / "stage_logs").is_dir()
    run_has_stage_logs = (
        run_root.is_dir() and (run_root / "stage_logs").is_dir()
    )
    asym_parts: list[_hist_types.PartComparison] = []
    if (
        rdir.is_dir()
        and run_root.is_dir()
        and (ref_has_stage_logs != run_has_stage_logs)
    ):
        asym_parts.append(
            _hist_diff._error_part(
                "stage_logs",
                str(rdir / "stage_logs") if ref_has_stage_logs else None,
                str(run_root / "stage_logs") if run_has_stage_logs else None,
                "full",
                "asymmetric_stage_logs",
                "stage_logs directory exists on only one side",
                status="error",
            )
        )

    if not has_history:
        extra_fps = _scan_run_history_files(
            run_root, include_tracks=include_astero_tracks
        )
        extra_rels = tuple(
            fp.relative_to(run_root).as_posix() for fp in extra_fps
        )
        extra_parts = [
            _extra_run_file_part(rel, fp)
            for rel, fp in zip(extra_rels, extra_fps, strict=True)
        ]
        return _aggregate_case_comparison(
            suite,
            case,
            tuple([*asym_parts, *extra_parts]),
            None,
            prefix_only=prefix_only,
            exact_row_match=exact_row_match,
            extra_run_files=extra_rels,
            ignored_header_keys=ignored_header_keys,
            include_astero_tracks=include_astero_tracks,
        )

    stage_parts: list[_hist_loader._ResolvedPart] = []
    if ref_has_stage_logs and run_has_stage_logs:
        existing = {rp.part for rp in resolved_parts}
        for sub in sorted((rdir / "stage_logs").glob("part_*/history.data")):
            rel = sub.relative_to(rdir).as_posix()
            if rel not in existing:
                stage_parts.append(
                    _hist_loader._ResolvedPart(
                        part=rel,
                        ref_path=sub,
                        reference_kind="full",
                        is_judged=False,
                    )
                )
    if stage_parts:
        resolved_parts = [*stage_parts, *resolved_parts]

    n_main = sum(1 for rp in resolved_parts if not rp.part.startswith("track_"))
    judged_name = next((rp.part for rp in resolved_parts if rp.is_judged), None)
    located = [
        _locate_run_file_for_part(
            run_root,
            rp.part,
            n_main,
            is_astero_track=rp.part.startswith("track_"),
        )
        for rp in resolved_parts
    ]
    is_concurrent_binary = suite == "binary" or any(
        rp.part
        in (
            "binary_history.data",
            "LOGS1/history.data",
            "LOGS2/history.data",
        )
        for rp in resolved_parts
    )
    last_found_idx = max(
        (idx for idx, fp in enumerate(located) if fp is not None),
        default=None,
    )

    part_results: list[_hist_types.PartComparison] = []
    consumed_run_files: set[pathlib.Path] = set()

    for idx, (rp, run_fp) in enumerate(
        zip(resolved_parts, located, strict=True)
    ):
        is_track = rp.part.startswith("track_")
        if run_fp is None:
            if (
                prefix_only
                and not is_concurrent_binary
                and last_found_idx is not None
                and idx > last_found_idx
            ):
                continue
            expected = (
                run_root / f"sample_{rp.part.split('_')[1]}_history.data"
                if is_track
                else run_root / rp.part
            )
            miss_status: _hist_types.PartStatusType = (
                "diverged" if prefix_only else "error"
            )
            part_results.append(
                _hist_diff._error_part(
                    rp.part,
                    str(rp.ref_path),
                    str(expected),
                    rp.reference_kind,
                    "missing_run_file",
                    f"missing run history for {rp.part}: {expected}",
                    status=miss_status,
                )
            )
            continue

        consumed_run_files.add(run_fp.resolve())
        ref_has_map = (
            not is_track
            and rp.ref_path.name == "history.data"
            and (rp.ref_path.parent / _hist_types.MAP_HISTORY_NAME).is_file()
        )
        if ref_has_map:
            run_map_fp = run_fp.parent / _hist_types.MAP_HISTORY_NAME
            if run_map_fp.is_file():
                consumed_run_files.add(run_map_fp.resolve())

        part_results.append(
            compare_history_files(
                rp.ref_path,
                run_fp,
                part=rp.part,
                join_map_history=ref_has_map,
                reference_kind=rp.reference_kind,
                prefix_only=prefix_only,
                exact_row_match=exact_row_match,
                ignored_header_keys=ignored_header_keys,
            )
        )

    part_results.extend(asym_parts)

    unexpected_files: list[str] = []
    if run_root.is_dir():
        for extra_fp in _scan_run_history_files(
            run_root, include_tracks=include_astero_tracks
        ):
            if extra_fp.resolve() not in consumed_run_files:
                rel = extra_fp.relative_to(run_root).as_posix()
                unexpected_files.append(rel)
                part_results.append(_extra_run_file_part(rel, extra_fp))

    present_parts = {p.part for p in part_results}
    if judged_name is not None and judged_name not in present_parts:
        judged_name = part_results[-1].part if part_results else None

    return _aggregate_case_comparison(
        suite,
        case,
        tuple(part_results),
        judged_name,
        prefix_only=prefix_only,
        exact_row_match=exact_row_match,
        extra_run_files=tuple(unexpected_files),
        ignored_header_keys=ignored_header_keys,
        include_astero_tracks=include_astero_tracks,
    )
