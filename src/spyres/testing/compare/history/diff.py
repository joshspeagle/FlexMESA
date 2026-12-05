# SPDX-License-Identifier: GPL-3.0-or-later
"""Row, header, and IEEE-754 table comparison for full history logs."""

from __future__ import annotations

import math
from collections.abc import Collection

import numpy as np

from spyres.testing.compare.history import types as _hist_types


def _error_part(
    part: str,
    ref_path: str | None,
    run_path: str | None,
    reference_kind: _hist_types.ReferenceKind,
    kind: _hist_types.DiffKind,
    message: str,
    *,
    status: _hist_types.PartStatusType = "error",
    ref_table: _hist_types.FullHistoryTable | None = None,
    run_table: _hist_types.FullHistoryTable | None = None,
) -> _hist_types.PartComparison:
    """Build a failed or errored ``PartComparison`` with ``FirstDiff``."""
    ref_cols = ref_table.column_names if ref_table is not None else ()
    run_cols = run_table.column_names if run_table is not None else ()
    only_ref = tuple(c for c in ref_cols if c not in set(run_cols))
    only_run = tuple(c for c in run_cols if c not in set(ref_cols))
    return _hist_types.PartComparison(
        part=part,
        ref_path=ref_path,
        run_path=run_path,
        reference_kind=reference_kind,
        status=status,
        bit_identical=False,
        byte_identical=False,
        ref_rows=ref_table.num_rows if ref_table is not None else 0,
        run_rows=run_table.num_rows if run_table is not None else 0,
        compared_rows=0,
        identical_rows=0,
        ref_columns=ref_cols,
        run_columns=run_cols,
        columns_only_in_ref=only_ref,
        columns_only_in_run=only_run,
        shared_cols=len(set(ref_cols) & set(run_cols)),
        identical_cols=0,
        first_diff=_hist_types.FirstDiff(
            part=part,
            kind=kind,
            model_number=None,
            row_index=-1,
            run_row_index=None,
            column="",
            ref_value=message if kind == "missing_run_file" else None,
            run_value=None,
            abs_diff=None,
            rel_diff=None,
            ulp_diff=None,
        ),
        max_abs_diff_per_col={},
        max_rel_diff_per_col={},
        max_ulp_diff_per_col={},
        differing_columns=(),
        error=message,
    )


def _align_rows(
    ref: _hist_types.FullHistoryTable,
    run: _hist_types.FullHistoryTable,
    part: str,
    *,
    prefix_only: bool,
    exact_row_match: bool,
) -> tuple[
    list[int],
    list[int],
    list[int | None],
    _hist_types.FirstDiff | None,
    _hist_types.FirstDiff | None,
    bool,
]:
    """Align reference and run row indices by ``model_number`` (or position).

    Returns:
        ``(aligned_ref_indices, aligned_run_indices, aligned_models,
        early_row_diff, trailing_row_diff, vacuous_window)``.
    """
    ref_map = ref.column_index()
    run_map = run.column_index()
    if "model_number" not in ref_map or "model_number" not in run_map:
        n_shared = min(ref.num_rows, run.num_rows)
        indices = list(range(n_shared))
        models: list[int | None] = [None] * n_shared
        early: _hist_types.FirstDiff | None = None
        trailing: _hist_types.FirstDiff | None = None
        if not prefix_only and run.num_rows < ref.num_rows:
            early = _hist_types.FirstDiff(
                part=part,
                kind="missing_run_row",
                model_number=None,
                row_index=run.num_rows,
                run_row_index=None,
                column="row",
                ref_value=ref.num_rows,
                run_value=run.num_rows,
                abs_diff=float(ref.num_rows - run.num_rows),
                rel_diff=None,
                ulp_diff=None,
            )
        elif not prefix_only and run.num_rows > ref.num_rows:
            trailing = _hist_types.FirstDiff(
                part=part,
                kind="extra_run_rows",
                model_number=None,
                row_index=-1,
                run_row_index=ref.num_rows,
                column="row",
                ref_value=ref.num_rows,
                run_value=run.num_rows,
                abs_diff=float(run.num_rows - ref.num_rows),
                rel_diff=None,
                ulp_diff=None,
            )
        return indices, indices, models, early, trailing, False

    ref_m_vec = ref.column_values[ref_map["model_number"]]
    run_m_vec = run.column_values[run_map["model_number"]]
    if not np.all(np.isfinite(ref_m_vec)) or not np.all(np.isfinite(run_m_vec)):
        bad_diff = _hist_types.FirstDiff(
            part=part,
            kind="non_finite",
            model_number=None,
            row_index=0,
            run_row_index=0,
            column="model_number",
            ref_value=None,
            run_value=None,
            abs_diff=None,
            rel_diff=None,
            ulp_diff=None,
        )
        return [], [], [], bad_diff, None, False

    ref_models = [round(float(v)) for v in ref_m_vec]
    run_models = [round(float(v)) for v in run_m_vec]

    run_by_model: dict[int, list[int]] = {}
    for r_idx, m_num in enumerate(run_models):
        run_by_model.setdefault(m_num, []).append(r_idx)

    if prefix_only:
        min_m = min(run_models)
        max_m = max(run_models)
        target_ref = [
            i for i, m_num in enumerate(ref_models) if min_m <= m_num <= max_m
        ]
        if not target_ref:
            no_ov = _hist_types.FirstDiff(
                part=part,
                kind="no_overlap",
                model_number=ref_models[0],
                row_index=0,
                run_row_index=0,
                column="model_number",
                ref_value=f"[{ref_models[0]}..{ref_models[-1]}]",
                run_value=f"[{min_m}..{max_m}]",
                abs_diff=None,
                rel_diff=None,
                ulp_diff=None,
            )
            vacuous = min_m <= max(ref_models)
            return [], [], [], no_ov, None, vacuous
    else:
        target_ref = list(range(ref.num_rows))

    aligned_ref: list[int] = []
    aligned_run: list[int] = []
    aligned_models: list[int | None] = []
    occ_seen: dict[int, int] = {}
    early_missing: _hist_types.FirstDiff | None = None

    for ref_i in target_ref:
        m_num = ref_models[ref_i]
        occ = occ_seen.get(m_num, 0)
        occ_seen[m_num] = occ + 1
        cands = run_by_model.get(m_num, [])
        if occ < len(cands):
            aligned_ref.append(ref_i)
            aligned_run.append(cands[occ])
            aligned_models.append(m_num)
        elif early_missing is None:
            early_missing = _hist_types.FirstDiff(
                part=part,
                kind="missing_run_row",
                model_number=m_num,
                row_index=ref_i,
                run_row_index=None,
                column="model_number",
                ref_value=m_num,
                run_value=None,
                abs_diff=None,
                rel_diff=None,
                ulp_diff=None,
            )

    trailing_diff: _hist_types.FirstDiff | None = None
    # Check unexpected extra rows at any aligned model_number (e.g. un-scrubbed
    # backup or extra multi-star row).
    for m_num, ref_cnt in occ_seen.items():
        cands = run_by_model.get(m_num, [])
        if len(cands) > ref_cnt:
            trailing_diff = _hist_types.FirstDiff(
                part=part,
                kind="row_count_mismatch",
                model_number=m_num,
                row_index=-1,
                run_row_index=cands[ref_cnt],
                column="model_number",
                ref_value=ref_cnt,
                run_value=len(cands),
                abs_diff=float(len(cands) - ref_cnt),
                rel_diff=None,
                ulp_diff=None,
            )
            break

    if trailing_diff is None and early_missing is None:
        if not prefix_only and exact_row_match:
            if run_models != ref_models:
                first_extra_pos = next(
                    (
                        idx
                        for idx, (rm, fm) in enumerate(
                            zip(ref_models, run_models, strict=False)
                        )
                        if rm != fm
                    ),
                    min(len(ref_models), len(run_models)),
                )
                extra_m = (
                    run_models[first_extra_pos]
                    if first_extra_pos < len(run_models)
                    else None
                )
                if len(run_models) == len(ref_models):
                    ref_m = ref_models[first_extra_pos]
                    trailing_diff = _hist_types.FirstDiff(
                        part=part,
                        kind="row_order_mismatch",
                        model_number=extra_m,
                        row_index=first_extra_pos,
                        run_row_index=first_extra_pos,
                        column="model_number",
                        ref_value=ref_m,
                        run_value=extra_m,
                        abs_diff=(
                            float(abs(extra_m - ref_m))
                            if extra_m is not None
                            else None
                        ),
                        rel_diff=None,
                        ulp_diff=None,
                    )
                else:
                    trailing_diff = _hist_types.FirstDiff(
                        part=part,
                        kind="row_count_mismatch",
                        model_number=extra_m,
                        row_index=first_extra_pos
                        if first_extra_pos < len(ref_models)
                        else -1,
                        run_row_index=first_extra_pos
                        if first_extra_pos < len(run_models)
                        else None,
                        column="model_number",
                        ref_value=len(ref_models),
                        run_value=len(run_models),
                        abs_diff=float(abs(len(run_models) - len(ref_models))),
                        rel_diff=None,
                        ulp_diff=None,
                    )
        else:
            for pos in range(1, len(aligned_run)):
                if aligned_run[pos] <= aligned_run[pos - 1]:
                    trailing_diff = _hist_types.FirstDiff(
                        part=part,
                        kind="row_order_mismatch",
                        model_number=aligned_models[pos],
                        row_index=aligned_ref[pos],
                        run_row_index=aligned_run[pos],
                        column="model_number",
                        ref_value=aligned_models[pos - 1],
                        run_value=aligned_models[pos],
                        abs_diff=None,
                        rel_diff=None,
                        ulp_diff=None,
                    )
                    break
            if trailing_diff is None and not prefix_only:
                ref_last_m = ref_models[-1]
                for run_i, rm in enumerate(run_models):
                    if rm > ref_last_m:
                        trailing_diff = _hist_types.FirstDiff(
                            part=part,
                            kind="extra_run_rows",
                            model_number=rm,
                            row_index=-1,
                            run_row_index=run_i,
                            column="model_number",
                            ref_value=ref_last_m,
                            run_value=rm,
                            abs_diff=float(rm - ref_last_m),
                            rel_diff=None,
                            ulp_diff=None,
                        )
                        break

    return (
        aligned_ref,
        aligned_run,
        aligned_models,
        early_missing,
        trailing_diff,
        False,
    )


def _compare_aligned_columns(
    ref: _hist_types.FullHistoryTable,
    run: _hist_types.FullHistoryTable,
    part: str,
    aligned_ref: list[int],
    aligned_run: list[int],
    aligned_models: list[int | None],
    shared_cols: list[str],
    has_missing_ref_cols: bool,
) -> tuple[
    int,
    int,
    dict[str, float],
    dict[str, float | None],
    dict[str, int | None],
    tuple[str, ...],
    _hist_types.FirstDiff | None,
]:
    """Compare shared columns across aligned rows using ``uint64`` bits."""
    ref_map = ref.column_index()
    run_map = run.column_index()
    n_aligned = len(aligned_ref)
    if n_aligned == 0:
        return 0, 0, {}, {}, {}, (), None

    ref_idx_arr = np.asarray(aligned_ref, dtype=np.intp)
    run_idx_arr = np.asarray(aligned_run, dtype=np.intp)

    row_all_ok = np.ones(n_aligned, dtype=bool)
    max_abs: dict[str, float] = {}
    max_rel: dict[str, float | None] = {}
    max_ulp: dict[str, int | None] = {}
    diff_cols: list[str] = []
    identical_cols = 0

    best_key: tuple[int, int] | None = None
    best_diff: _hist_types.FirstDiff | None = None

    for col_ord, col in enumerate(shared_cols):
        r_vec = ref.column_values[ref_map[col]][ref_idx_arr]
        f_vec = run.column_values[run_map[col]][run_idx_arr]
        r_bits = r_vec.view(np.uint64)
        f_bits = f_vec.view(np.uint64)
        finite_mask = np.isfinite(r_vec) & np.isfinite(f_vec)
        equal_mask = (r_bits == f_bits) | (np.isnan(r_vec) & np.isnan(f_vec))
        diff_mask = ~equal_mask

        if not bool(diff_mask.any()):
            identical_cols += 1
            max_abs[col] = 0.0
            max_rel[col] = 0.0
            max_ulp[col] = 0
            continue

        diff_cols.append(col)
        row_all_ok &= ~diff_mask
        bad_pos = np.flatnonzero(diff_mask)
        r_bad = r_vec[bad_pos]
        f_bad = f_vec[bad_pos]
        bad_finite = finite_mask[bad_pos]

        if bool(bad_finite.all()):
            abs_d = np.abs(f_bad - r_bad)
            max_abs[col] = float(np.max(abs_d))
            nz = r_bad != 0.0
            if bool((nz | (f_bad == 0.0)).all()):
                safe_den = np.where(nz, np.abs(r_bad), 1.0)
                rel_vals = np.where(nz, abs_d / safe_den, 0.0)
                max_rel[col] = float(np.max(rel_vals))
            else:
                max_rel[col] = None
            ulps = _hist_types._ordered_ulp_distances(
                r_bits[bad_pos],
                f_bits[bad_pos],
            )
            max_ulp[col] = int(np.max(ulps))
        else:
            max_abs[col] = float("inf")
            max_rel[col] = None
            max_ulp[col] = None

        first_pos = int(bad_pos[0])
        ref_row_i = aligned_ref[first_pos]
        cand_key = (ref_row_i, col_ord)
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            rv = float(r_vec[first_pos])
            fv = float(f_vec[first_pos])
            both_fin = math.isfinite(rv) and math.isfinite(fv)
            abs_v = abs(fv - rv) if both_fin else float("inf")
            if both_fin and rv != 0.0:
                rel_v: float | None = abs_v / abs(rv)
            elif both_fin and fv == 0.0:
                rel_v = 0.0
            else:
                rel_v = None
            best_diff = _hist_types.FirstDiff(
                part=part,
                kind="value" if both_fin else "non_finite",
                model_number=aligned_models[first_pos],
                row_index=ref_row_i,
                run_row_index=aligned_run[first_pos],
                column=col,
                ref_value=rv,
                run_value=fv,
                abs_diff=abs_v,
                rel_diff=rel_v,
                ulp_diff=_hist_types._scalar_ulp_distance(rv, fv),
            )

    identical_rows = 0 if has_missing_ref_cols else int(np.sum(row_all_ok))
    return (
        identical_rows,
        identical_cols,
        max_abs,
        max_rel,
        max_ulp,
        tuple(diff_cols),
        best_diff,
    )


def _compare_header_dicts(
    ref_hdr: dict[str, str | int | float],
    run_hdr: dict[str, str | int | float],
    part: str,
    ignored_keys: set[str],
    diffs: list[_hist_types.HeaderDiff],
    *,
    key_prefix: str = "",
) -> None:
    """Compare non-ignored header scalar dicts bit-for-bit."""
    for key in sorted((set(ref_hdr) | set(run_hdr)) - ignored_keys):
        out_key = f"{key_prefix}{key}"
        in_ref = key in ref_hdr
        in_run = key in run_hdr
        if not in_run:
            diffs.append(
                _hist_types.HeaderDiff(
                    part=part,
                    key=out_key,
                    kind="missing_in_run",
                    ref_value=ref_hdr[key],
                    run_value=None,
                )
            )
            continue
        if not in_ref:
            diffs.append(
                _hist_types.HeaderDiff(
                    part=part,
                    key=out_key,
                    kind="missing_in_ref",
                    ref_value=None,
                    run_value=run_hdr[key],
                )
            )
            continue

        rv = ref_hdr[key]
        fv = run_hdr[key]
        if isinstance(rv, float) and isinstance(fv, float):
            if (math.isnan(rv) and math.isnan(fv)) or (
                _hist_types._float_bits(rv) == _hist_types._float_bits(fv)
            ):
                continue
            both_fin = math.isfinite(rv) and math.isfinite(fv)
            abs_v = abs(fv - rv) if both_fin else float("inf")
            if both_fin and rv != 0.0:
                rel_v: float | None = abs_v / abs(rv)
            elif both_fin and fv == 0.0:
                rel_v = 0.0
            else:
                rel_v = None
            diffs.append(
                _hist_types.HeaderDiff(
                    part=part,
                    key=out_key,
                    kind="value" if both_fin else "non_finite",
                    ref_value=rv,
                    run_value=fv,
                    abs_diff=abs_v,
                    rel_diff=rel_v,
                    ulp_diff=_hist_types._scalar_ulp_distance(rv, fv),
                )
            )
        elif (
            isinstance(rv, int)
            and not isinstance(rv, bool)
            and isinstance(fv, int)
            and not isinstance(fv, bool)
        ):
            if rv != fv:
                abs_i = float(abs(fv - rv))
                rel_i: float | None = abs_i / abs(rv) if rv != 0 else None
                diffs.append(
                    _hist_types.HeaderDiff(
                        part=part,
                        key=out_key,
                        kind="value",
                        ref_value=rv,
                        run_value=fv,
                        abs_diff=abs_i,
                        rel_diff=rel_i,
                    )
                )
        elif isinstance(rv, str) and isinstance(fv, str):
            if rv != fv:
                diffs.append(
                    _hist_types.HeaderDiff(
                        part=part,
                        key=out_key,
                        kind="value",
                        ref_value=rv,
                        run_value=fv,
                    )
                )
        else:
            diffs.append(
                _hist_types.HeaderDiff(
                    part=part,
                    key=out_key,
                    kind="type_mismatch",
                    ref_value=rv,
                    run_value=fv,
                )
            )


def _compare_headers(
    ref: _hist_types.FullHistoryTable,
    run: _hist_types.FullHistoryTable,
    part: str,
    ignored_header_keys: Collection[str],
) -> tuple[tuple[_hist_types.HeaderDiff, ...], tuple[str, ...]]:
    """Compare non-ignored MESA header scalars (and joined extra headers)."""
    ignored_keys = set(ignored_header_keys)
    ignored_sorted = tuple(sorted(ignored_keys))
    diffs: list[_hist_types.HeaderDiff] = []

    _compare_header_dicts(
        ref.header, run.header, part, ignored_keys, diffs, key_prefix=""
    )
    ref_extra = dict(ref.extra_headers)
    run_extra = dict(run.extra_headers)
    for label in sorted(set(ref_extra) | set(run_extra)):
        if label not in run_extra:
            _compare_header_dicts(
                ref_extra[label],
                {},
                part,
                ignored_keys,
                diffs,
                key_prefix=f"{label}:",
            )
            if not any(d.key.startswith(f"{label}:") for d in diffs):
                diffs.append(
                    _hist_types.HeaderDiff(
                        part=part,
                        key=label,
                        kind="missing_in_run",
                        ref_value="present",
                        run_value=None,
                    )
                )
        elif label not in ref_extra:
            _compare_header_dicts(
                {},
                run_extra[label],
                part,
                ignored_keys,
                diffs,
                key_prefix=f"{label}:",
            )
            if not any(d.key.startswith(f"{label}:") for d in diffs):
                diffs.append(
                    _hist_types.HeaderDiff(
                        part=part,
                        key=label,
                        kind="missing_in_ref",
                        ref_value=None,
                        run_value="present",
                    )
                )
        else:
            _compare_header_dicts(
                ref_extra[label],
                run_extra[label],
                part,
                ignored_keys,
                diffs,
                key_prefix=f"{label}:",
            )
    return tuple(diffs), ignored_sorted


def compare_history_tables(
    ref: _hist_types.FullHistoryTable,
    run: _hist_types.FullHistoryTable,
    *,
    part: str = "history.data",
    ref_path: str | None = None,
    run_path: str | None = None,
    reference_kind: _hist_types.ReferenceKind = "full",
    byte_identical: bool = False,
    prefix_only: bool = False,
    exact_row_match: bool = True,
    ignored_header_keys: Collection[
        str
    ] = _hist_types.DEFAULT_IGNORED_HEADER_KEYS,
) -> _hist_types.PartComparison:
    """Compare two loaded ``FullHistoryTable`` objects bit-for-bit.

    Args:
        ref: Reference ``FullHistoryTable`` with shape ``(n_ref,)`` columns.
        run: Candidate run ``FullHistoryTable`` with shape ``(n_run,)`` cols.
        part: Relative part name for reporting.
        ref_path: Optional reference path string stored on the result.
        run_path: Optional run path string stored on the result.
        reference_kind: ``"full"`` or ``"thinned_track"``.
        byte_identical: Precomputed raw-file byte-equality flag (covering
            headers and column ordering in addition to data cells).
        prefix_only: When True, compare only reference rows whose
            ``model_number`` lies inside the run's covered range (for partial or
            windowed ``trace --compare`` runs; emits ``"prefix_identical"``
            with ``bit_identical=False`` when matching).
        exact_row_match: When True (default), require 1-to-1 row counts and
            ``model_number`` ordering without extra or reordered run rows. When
            False, emits ``"subset_identical"`` with ``bit_identical=False``.
        ignored_header_keys: Header metadata keys excluded from scalar
            comparison. Defaults to ``DEFAULT_IGNORED_HEADER_KEYS`` (``date``,
            ``compiler``, ``build``, ``MESA_SDK_version``, ``math_backend``).

    Returns:
        Populated ``PartComparison`` dataclass.
    """
    if ref.num_rows == 0:
        return _error_part(
            part,
            ref_path,
            run_path,
            reference_kind,
            "empty_history",
            "reference history has zero rows",
            status="error",
            ref_table=ref,
            run_table=run,
        )
    if run.num_rows == 0:
        return _error_part(
            part,
            ref_path,
            run_path,
            reference_kind,
            "empty_history",
            "run history has zero rows",
            status="diverged",
            ref_table=ref,
            run_table=run,
        )

    header_diffs, ignored_sorted = _compare_headers(
        ref, run, part, ignored_header_keys
    )
    ref_names = set(ref.column_names)
    run_names = set(run.column_names)
    shared_cols = [c for c in ref.column_names if c in run_names]
    only_ref = tuple(c for c in ref.column_names if c not in run_names)
    only_run = tuple(c for c in run.column_names if c not in ref_names)

    (
        aligned_ref,
        aligned_run,
        aligned_models,
        early_row_diff,
        trailing_diff,
        vacuous_window,
    ) = _align_rows(
        ref,
        run,
        part,
        prefix_only=prefix_only,
        exact_row_match=exact_row_match,
    )
    compared_rows = len(aligned_ref)
    (
        identical_rows,
        identical_cols,
        max_abs,
        max_rel,
        max_ulp,
        diff_cols,
        best_val_diff,
    ) = _compare_aligned_columns(
        ref,
        run,
        part,
        aligned_ref,
        aligned_run,
        aligned_models,
        shared_cols,
        bool(only_ref),
    )

    first_diff: _hist_types.FirstDiff | None = None
    if vacuous_window and only_ref:
        first_diff = _hist_types.FirstDiff(
            part=part,
            kind="missing_column",
            model_number=None,
            row_index=-1,
            run_row_index=None,
            column=only_ref[0],
            ref_value="present",
            run_value="absent",
            abs_diff=None,
            rel_diff=None,
            ulp_diff=None,
        )
    elif vacuous_window and only_run:
        first_diff = _hist_types.FirstDiff(
            part=part,
            kind="extra_column",
            model_number=None,
            row_index=-1,
            run_row_index=None,
            column=only_run[0],
            ref_value="absent",
            run_value="present",
            abs_diff=None,
            rel_diff=None,
            ulp_diff=None,
        )
    elif vacuous_window and header_diffs:
        hd0 = header_diffs[0]
        first_diff = _hist_types.FirstDiff(
            part=part,
            kind="header_mismatch",
            model_number=None,
            row_index=-1,
            run_row_index=None,
            column=hd0.key,
            ref_value=hd0.ref_value,
            run_value=hd0.run_value,
            abs_diff=hd0.abs_diff,
            rel_diff=hd0.rel_diff,
            ulp_diff=hd0.ulp_diff,
        )
    elif early_row_diff is not None and (
        best_val_diff is None
        or early_row_diff.row_index < best_val_diff.row_index
    ):
        first_diff = early_row_diff
    elif (
        trailing_diff is not None
        and trailing_diff.row_index >= 0
        and (
            best_val_diff is None
            or trailing_diff.row_index < best_val_diff.row_index
        )
    ):
        first_diff = trailing_diff
    elif best_val_diff is not None:
        first_diff = best_val_diff
    elif trailing_diff is not None:
        first_diff = trailing_diff
    elif only_ref:
        first_diff = _hist_types.FirstDiff(
            part=part,
            kind="missing_column",
            model_number=None,
            row_index=-1,
            run_row_index=None,
            column=only_ref[0],
            ref_value="present",
            run_value="absent",
            abs_diff=None,
            rel_diff=None,
            ulp_diff=None,
        )
    elif only_run:
        first_diff = _hist_types.FirstDiff(
            part=part,
            kind="extra_column",
            model_number=None,
            row_index=-1,
            run_row_index=None,
            column=only_run[0],
            ref_value="absent",
            run_value="present",
            abs_diff=None,
            rel_diff=None,
            ulp_diff=None,
        )
    elif header_diffs:
        hd0 = header_diffs[0]
        first_diff = _hist_types.FirstDiff(
            part=part,
            kind="header_mismatch",
            model_number=None,
            row_index=-1,
            run_row_index=None,
            column=hd0.key,
            ref_value=hd0.ref_value,
            run_value=hd0.run_value,
            abs_diff=hd0.abs_diff,
            rel_diff=hd0.rel_diff,
            ulp_diff=hd0.ulp_diff,
        )

    is_vacuous = (
        vacuous_window and not only_ref and not only_run and not header_diffs
    )
    all_values_match = (
        not is_vacuous
        and first_diff is None
        and not header_diffs
        and not only_ref
        and not only_run
        and compared_rows > 0
        and early_row_diff is None
        and trailing_diff is None
    )
    status: _hist_types.PartStatusType
    if is_vacuous:
        status = "no_history"
    elif not all_values_match:
        status = "diverged"
    elif prefix_only:
        status = "prefix_identical"
    elif not exact_row_match:
        status = "subset_identical"
    else:
        status = "bit_identical"
    return _hist_types.PartComparison(
        part=part,
        ref_path=ref_path,
        run_path=run_path,
        reference_kind=reference_kind,
        status=status,
        bit_identical=(status == "bit_identical"),
        byte_identical=byte_identical,
        ref_rows=ref.num_rows,
        run_rows=run.num_rows,
        compared_rows=compared_rows,
        identical_rows=identical_rows,
        ref_columns=ref.column_names,
        run_columns=run.column_names,
        columns_only_in_ref=only_ref,
        columns_only_in_run=only_run,
        shared_cols=len(shared_cols),
        identical_cols=identical_cols,
        first_diff=first_diff,
        max_abs_diff_per_col=max_abs,
        max_rel_diff_per_col=max_rel,
        max_ulp_diff_per_col=max_ulp,
        differing_columns=diff_cols,
        error="",
        header_diffs=header_diffs,
        ignored_header_keys=ignored_sorted,
    )
