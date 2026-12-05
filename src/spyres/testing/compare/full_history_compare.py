# SPDX-License-Identifier: GPL-3.0-or-later
"""Full-history bit-identity comparator against MESA ``26.4.1`` ``runs/``.

Compares parsed IEEE-754 ``float64`` data values across every row, column, and
part of a ``SPYRES`` run's MESA-format history logs (``LOGS*/history.data``,
``map_history.data``, ``binary_history.data``, ``LOGS1/``/``LOGS2/``, and
``astero`` search tracks) against stored reference outputs without column
aliasing or duplicate-row dropping. By default ``exact_row_match=True``
enforces identical row counts and ``model_number`` ordering (with zero extra
run history files or asymmetric ``stage_logs``), while raw ASCII header text
and column ordering are tracked separately via ``byte_identical``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import re
import struct
import sys
from collections.abc import Collection, Sequence
from typing import Any, Literal, NoReturn, cast

import numpy as np

from spyres import _rust
from spyres.data import fetch
from spyres.testing.compare import golden
from spyres.testing.harness import case_manifest

__all__ = [
    "DEFAULT_IGNORED_HEADER_KEYS",
    "EXIT_PARTIAL_IDENTICAL",
    "DiffKind",
    "FirstDiff",
    "FullHistoryComparison",
    "FullHistoryTable",
    "HeaderDiff",
    "HeaderDiffKind",
    "PartComparison",
    "PartStatusType",
    "ReferenceKind",
    "StatusType",
    "compare_case_runs",
    "compare_history_files",
    "compare_history_tables",
    "comparison_from_dict",
    "comparison_to_dict",
    "format_report",
    "join_full_history_tables",
    "load_full_history_file",
    "load_full_run_history",
    "main",
    "part_comparison_from_dict",
    "part_comparison_to_dict",
    "resolve_case_reference_parts",
]

EXIT_PARTIAL_IDENTICAL: int = 3
DEFAULT_IGNORED_HEADER_KEYS: frozenset[str] = frozenset(
    {
        "date",
        "compiler",
        "build",
        "MESA_SDK_version",
        "math_backend",
    }
)
StatusType = Literal[
    "bit_identical",
    "prefix_identical",
    "subset_identical",
    "diverged",
    "error",
    "no_history",
]
PartStatusType = StatusType
ReferenceKind = Literal["full", "thinned_track"]
HeaderDiffKind = Literal[
    "value",
    "missing_in_run",
    "missing_in_ref",
    "type_mismatch",
    "non_finite",
]
_VALID_STATUSES: frozenset[str] = frozenset(
    {
        "bit_identical",
        "prefix_identical",
        "subset_identical",
        "diverged",
        "error",
        "no_history",
    }
)
_VALID_REF_KINDS: frozenset[str] = frozenset({"full", "thinned_track"})
_VALID_HEADER_DIFF_KINDS: frozenset[str] = frozenset(
    {
        "value",
        "missing_in_run",
        "missing_in_ref",
        "type_mismatch",
        "non_finite",
    }
)
DiffKind = Literal[
    "value",
    "header_mismatch",
    "missing_run_row",
    "extra_run_rows",
    "row_count_mismatch",
    "row_order_mismatch",
    "missing_column",
    "extra_column",
    "missing_run_file",
    "missing_ref_file",
    "missing_run_dir",
    "extra_run_file",
    "asymmetric_stage_logs",
    "empty_history",
    "non_finite",
    "no_overlap",
    "parse_error",
]

MAP_HISTORY_NAME: str = "map_history.data"
_SIGN_BIT: np.uint64 = np.uint64(1 << 63)
_MAG_MASK: np.uint64 = np.uint64((1 << 63) - 1)
_TRACK_RE = re.compile(r"^track_(\d{4})\.data$")
_SAMPLE_RE = re.compile(r"^sample_(\d{4})_history\.data$")


@dataclasses.dataclass(frozen=True)
class FullHistoryTable:
    """Lossless positional representation of a 6-line MESA history file.

    Preserves raw column names (disambiguating repeated column names with
    ``#2``, ``#3``, ...) and all rows without scrubbing equal
    ``model_number`` rows from multi-star runs such as ``twin_studies``.

    Attributes:
        header: Scalar header metadata from lines 2 and 3 of the MESA file.
        column_names: Positional canonical column labels of length ``n_cols``.
        column_values: Tuple of 1D ``float64`` arrays of shape ``(n_models,)``
            in MESA output units (ages in ``yr``, masses in ``M_sun``,
            logarithmic quantities in ``dex``), aligned 1-to-1 with
            ``column_names``.
        num_rows: Number of data rows ``n_models``.
        mesa_version_number: ``version_number`` token from the header.
        extra_headers: Ordered ``(label, header)`` pairs from continuation
            files (such as ``map_history.data``) joined after the primary
            table.
    """

    header: dict[str, str | int | float]
    column_names: tuple[str, ...]
    column_values: tuple[np.ndarray, ...]
    num_rows: int
    mesa_version_number: str = ""
    extra_headers: tuple[tuple[str, dict[str, str | int | float]], ...] = ()

    def column_index(self) -> dict[str, int]:
        """Return a mapping from canonical column label to positional index."""
        return {name: idx for idx, name in enumerate(self.column_names)}


@dataclasses.dataclass(frozen=True)
class FirstDiff:
    """Earliest difference found between a reference history and a run history.

    Attributes:
        part: History part label (for example ``"LOGS/history.data"`` or
            ``"binary_history.data"``).
        kind: Category of mismatch (``"value"``, ``"header_mismatch"``,
            ``"missing_run_row"``, ``"extra_run_rows"``,
            ``"row_count_mismatch"``, ``"row_order_mismatch"``,
            ``"missing_column"``, ``"extra_column"``, ``"missing_run_file"``,
            ``"missing_ref_file"``, ``"missing_run_dir"``,
            ``"extra_run_file"``, ``"asymmetric_stage_logs"``,
            ``"empty_history"``, ``"non_finite"``, ``"no_overlap"``, or
            ``"parse_error"``).
        model_number: Evolutionary ``model_number`` at the divergence, or
            ``None`` for file-level or column-header mismatches.
        row_index: 0-based reference row index, or ``-1`` if not tied to a
            reference row.
        run_row_index: 0-based run row index, or ``None`` if absent.
        column: Differing column or header label, or empty string for
            row/file diffs.
        ref_value: Reference scalar value (or descriptor string), else ``None``.
        run_value: Candidate run scalar value (or descriptor), else ``None``.
        abs_diff: Absolute difference ``|run_value - ref_value|``, else
            ``None``.
        rel_diff: Relative difference ``abs_diff / |ref_value|`` when
            ``ref_value != 0``, ``0.0`` when both are zero, else ``None``.
        ulp_diff: IEEE-754 binary64 ULP distance when both values are finite,
            else ``None``.
    """

    part: str
    kind: str
    model_number: int | None
    row_index: int
    run_row_index: int | None
    column: str
    ref_value: float | int | str | None
    run_value: float | int | str | None
    abs_diff: float | None
    rel_diff: float | None
    ulp_diff: int | None


@dataclasses.dataclass(frozen=True)
class HeaderDiff:
    """Mismatch on a single non-ignored MESA history header scalar.

    Attributes:
        part: History part label.
        key: Header scalar name (for example ``"msun"`` or
            ``"version_number"``).
        kind: Mismatch category (``"value"``, ``"missing_in_run"``,
            ``"missing_in_ref"``, ``"type_mismatch"``, or ``"non_finite"``).
        ref_value: Reference header value, or ``None`` when absent.
        run_value: Candidate run header value, or ``None`` when absent.
        abs_diff: Absolute difference for numeric values, else ``None``.
        rel_diff: Relative difference for numeric values, else ``None``.
        ulp_diff: IEEE-754 binary64 ULP distance for finite floats, else
            ``None``.
    """

    part: str
    key: str
    kind: HeaderDiffKind
    ref_value: float | int | str | None
    run_value: float | int | str | None
    abs_diff: float | None = None
    rel_diff: float | None = None
    ulp_diff: int | None = None


@dataclasses.dataclass(frozen=True)
class PartComparison:
    """Bit-identity comparison summary for one history part.

    Attributes:
        part: Relative part label (for example ``"LOGS/history.data"``).
        ref_path: Reference file path string, or ``None`` for in-memory tables.
        run_path: Candidate run file path string, or ``None`` when absent.
        reference_kind: ``"full"`` for full-column references or
            ``"thinned_track"`` for thinned ``astero`` search track files.
        status: ``"bit_identical"``, ``"prefix_identical"``,
            ``"subset_identical"``, ``"diverged"``, ``"error"``, or
            ``"no_history"``.
        bit_identical: True iff all reference columns, rows, and values match
            bit-for-bit across all parsed IEEE-754 ``float64`` cells under
            ``prefix_only=False`` and ``exact_row_match=True`` (header text and
            column ordering are tracked separately by ``byte_identical``).
        byte_identical: True iff the underlying reference and run ASCII files
            are byte-for-byte identical (including headers and column order).
        ref_rows: Total data rows in the reference table.
        run_rows: Total data rows in the candidate run table.
        compared_rows: Number of reference rows aligned against the run.
        identical_rows: Number of aligned reference rows where every reference
            column is present and bit-identical.
        ref_columns: Ordered canonical column labels in the reference table.
        run_columns: Ordered canonical column labels in the run table.
        columns_only_in_ref: Columns present in reference only.
        columns_only_in_run: Columns present in run only.
        shared_cols: Count of aligned columns present on both sides.
        identical_cols: Count of shared columns identical on all compared rows.
        first_diff: Earliest discrepancy in this part, or ``None``.
        max_abs_diff_per_col: Maximum absolute difference per shared column.
        max_rel_diff_per_col: Maximum relative difference per shared column, or
            ``None`` when a non-identical cell occurs at ``ref_value == 0``.
        max_ulp_diff_per_col: Maximum IEEE-754 ULP distance per shared column,
            or ``None`` when a differing value is non-finite.
        differing_columns: Ordered shared columns with at least one difference.
        error: Diagnostic error message when ``status == "error"``.
        header_diffs: Non-ignored MESA header scalar discrepancies.
        ignored_header_keys: Sorted tuple of excluded header metadata keys
            (default excludes ``date``, ``compiler``, ``build``,
            ``MESA_SDK_version``, ``math_backend``).
    """

    part: str
    ref_path: str | None
    run_path: str | None
    reference_kind: ReferenceKind
    status: PartStatusType
    bit_identical: bool
    byte_identical: bool
    ref_rows: int
    run_rows: int
    compared_rows: int
    identical_rows: int
    ref_columns: tuple[str, ...]
    run_columns: tuple[str, ...]
    columns_only_in_ref: tuple[str, ...]
    columns_only_in_run: tuple[str, ...]
    shared_cols: int
    identical_cols: int
    first_diff: FirstDiff | None
    max_abs_diff_per_col: dict[str, float]
    max_rel_diff_per_col: dict[str, float | None]
    max_ulp_diff_per_col: dict[str, int | None]
    differing_columns: tuple[str, ...] = ()
    error: str = ""
    header_diffs: tuple[HeaderDiff, ...] = ()
    ignored_header_keys: tuple[str, ...] = tuple(
        sorted(DEFAULT_IGNORED_HEADER_KEYS)
    )

    @property
    def total_ref_cols(self) -> int:
        """Total column count in the reference table."""
        return len(self.ref_columns)

    @property
    def total_run_cols(self) -> int:
        """Total column count in the candidate run table."""
        return len(self.run_columns)


@dataclasses.dataclass(frozen=True)
class FullHistoryComparison:
    """Case-level full-history bit-identity result across all parts.

    Attributes:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case: Case directory name.
        status: ``"bit_identical"``, ``"prefix_identical"``,
            ``"subset_identical"``, ``"diverged"``, ``"error"``, or
            ``"no_history"``.
        bit_identical: True iff ``parts`` is non-empty, ``prefix_only=False``,
            ``exact_row_match=True``, zero ``extra_run_files``, zero asymmetric
            ``stage_logs``, and every part has ``bit_identical == True``. Header
            text and column order are tracked separately via
            ``byte_identical``.
        byte_identical: True iff ``parts`` is non-empty and every part file is
            byte-for-byte identical on disk (header, order, and rows).
        judged_part: Primary/final part label, or ``None`` if no history parts.
        identical_rows: Sum of ``identical_rows`` across ``parts``.
        total_ref_rows: Sum of ``ref_rows`` across ``parts``.
        total_run_rows: Sum of ``run_rows`` across ``parts``.
        compared_rows: Sum of ``compared_rows`` across ``parts``.
        identical_cols: Sum of ``identical_cols`` across ``parts``.
        total_ref_cols: Sum of ``total_ref_cols`` across ``parts``.
        total_run_cols: Sum of ``total_run_cols`` across ``parts``.
        columns_only_in_ref: Columns present in reference only (bare column
            names when ``len(parts) == 1``, else ``"<part>:<col>"``).
        columns_only_in_run: Columns present in run only (same naming rule).
        first_diff: Earliest discrepancy across ``parts``, or ``None``.
        max_abs_diff_per_col: Max absolute difference per column (same naming).
        max_rel_diff_per_col: Max relative difference per column (same naming).
        max_ulp_diff_per_col: Max ULP difference per column (same naming).
        differing_columns: Differing shared column keys across ``parts``.
        parts: Ordered tuple of ``PartComparison`` results.
        error: Diagnostic error summary if any part errored.
        prefix_only: Whether prefix/windowed comparison mode was enabled.
        exact_row_match: Whether strict 1-to-1 row count and ordering held.
        extra_run_files: Relative run-side history files absent from reference.
        header_diffs: Aggregated non-ignored header scalar discrepancies.
        ignored_header_keys: Sorted tuple of excluded build/run metadata keys.
        include_astero_tracks: Whether per-track ``astero`` search files were
            included in the comparison.
    """

    suite: str
    case: str
    status: StatusType
    bit_identical: bool
    byte_identical: bool
    judged_part: str | None
    identical_rows: int
    total_ref_rows: int
    total_run_rows: int
    compared_rows: int
    identical_cols: int
    total_ref_cols: int
    total_run_cols: int
    columns_only_in_ref: tuple[str, ...]
    columns_only_in_run: tuple[str, ...]
    first_diff: FirstDiff | None
    max_abs_diff_per_col: dict[str, float]
    max_rel_diff_per_col: dict[str, float | None]
    max_ulp_diff_per_col: dict[str, int | None]
    differing_columns: tuple[str, ...]
    parts: tuple[PartComparison, ...]
    error: str = ""
    prefix_only: bool = False
    exact_row_match: bool = True
    extra_run_files: tuple[str, ...] = ()
    header_diffs: tuple[HeaderDiff, ...] = ()
    ignored_header_keys: tuple[str, ...] = tuple(
        sorted(DEFAULT_IGNORED_HEADER_KEYS)
    )
    include_astero_tracks: bool = True


def _disambiguate_column_names(raw_names: Sequence[str]) -> tuple[str, ...]:
    """Preserve duplicate column names deterministically as ``name#2``, etc."""
    counts: dict[str, int] = {}
    out: list[str] = []
    for name in raw_names:
        occ = counts.get(name, 0) + 1
        counts[name] = occ
        out.append(name if occ == 1 else f"{name}#{occ}")
    return tuple(out)


def _float_bits(val: float) -> int:
    """Return IEEE-754 binary64 bit pattern for scalar ``val``."""
    return int(struct.unpack("<Q", struct.pack("<d", float(val)))[0])


def _scalar_ulp_distance(a: float, b: float) -> int | None:
    """Return exact ULP distance between two finite floats, or ``None``."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    ua = _float_bits(a)
    ub = _float_bits(b)
    sign_bit = 1 << 63
    mag_mask = sign_bit - 1
    if ((ua ^ ub) & sign_bit) == 0:
        return abs(ua - ub)
    return (ua & mag_mask) + (ub & mag_mask)


def _ordered_ulp_distances(
    ref_bits: np.ndarray,
    run_bits: np.ndarray,
) -> np.ndarray:
    """Compute vectorized IEEE-754 ULP distances for finite ``uint64`` arrays.

    Args:
        ref_bits: Reference ``uint64`` bit patterns of shape ``(n_models,)``.
        run_bits: Run ``uint64`` bit patterns of shape ``(n_models,)``.

    Returns:
        Array of ``uint64`` ULP distances of shape ``(n_models,)``.
    """
    same_sign = ((ref_bits ^ run_bits) & _SIGN_BIT) == 0
    same_dist = np.maximum(ref_bits, run_bits) - np.minimum(ref_bits, run_bits)
    opp_dist = (ref_bits & _MAG_MASK) + (run_bits & _MAG_MASK)
    return np.where(same_sign, same_dist, opp_dist)


def _json_safe_float(val: float | None) -> float | str | None:
    """Convert non-finite floats into JSON-safe strings."""
    if val is None:
        return None
    if math.isnan(val):
        return "nan"
    if math.isinf(val):
        return "inf" if val > 0.0 else "-inf"
    return val


def _json_safe_scalar(
    val: float | int | str | None,
) -> float | int | str | None:
    """Convert a scalar value for strict ``allow_nan=False`` JSON."""
    if isinstance(val, float):
        return _json_safe_float(val)
    return val


def _restore_json_float(val: Any) -> float:
    """Restore a float from ``_json_safe_float`` output."""
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "nan":
            return float("nan")
        if low in ("inf", "+inf", "infinity"):
            return float("inf")
        if low in ("-inf", "-infinity"):
            return float("-inf")
    return float(val)


def _restore_json_opt_float(val: Any) -> float | None:
    """Restore an optional float from JSON."""
    if val is None:
        return None
    return _restore_json_float(val)


def _parse_float_token(token: str) -> float:
    """Parse one float token, falling back to Fortran exponent syntax."""
    try:
        return float(token)
    except ValueError:
        return golden.parse_fortran_float(token)


def _load_tsv_history_file(fpath: pathlib.Path) -> FullHistoryTable:
    """Load a synthetic ``#``-commented or ``.tsv`` history table losslessly."""
    raw_lines = fpath.read_text(encoding="utf-8").splitlines()
    body = [ln for ln in raw_lines if ln.strip() and not ln.startswith("#")]
    if not body:
        raise ValueError(f"{fpath}: empty TSV history file")
    sep = "\t" if "\t" in body[0] else None
    raw_names = [
        n.strip()
        for n in (body[0].split(sep) if sep is not None else body[0].split())
    ]
    if not raw_names:
        raise ValueError(f"{fpath}: TSV history file has zero columns")
    col_names = _disambiguate_column_names(raw_names)
    rows: list[list[float]] = []
    for ln in body[1:]:
        parts = ln.split(sep) if sep is not None else ln.split()
        if len(parts) != len(col_names):
            raise ValueError(
                f"{fpath}: column count mismatch ({len(parts)} vs "
                f"{len(col_names)})"
            )
        rows.append([_parse_float_token(tok) for tok in parts])
    if not rows:
        col_vecs = tuple(np.empty(0, dtype=np.float64) for _ in col_names)
        return FullHistoryTable(
            header={},
            column_names=col_names,
            column_values=col_vecs,
            num_rows=0,
            mesa_version_number="",
        )
    matrix = np.asarray(rows, dtype=np.float64)
    col_vecs = tuple(
        np.ascontiguousarray(matrix[:, idx], dtype=np.float64)
        for idx in range(len(col_names))
    )
    return FullHistoryTable(
        header={},
        column_names=col_names,
        column_values=col_vecs,
        num_rows=len(rows),
        mesa_version_number="",
    )


def load_full_history_file(path: pathlib.Path | str) -> FullHistoryTable:
    """Load one 6-line MESA ASCII or synthetic TSV history file losslessly.

    Uses ``_rust.mesa_read_log_file`` for standard 6-line MESA logs and falls
    back to lossless TSV parsing for synthetic ``#``-prefixed or ``.tsv``
    fixtures, without column aliasing or multi-star row scrubbing.

    Args:
        path: Path to a MESA ``history.data``, ``map_history.data``,
            ``binary_history.data``, search track file, or synthetic ``.tsv``.

    Returns:
        ``FullHistoryTable`` with 1D ``float64`` arrays of shape
        ``(n_models,)`` in MESA output units.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file is malformed or lacks column headers.
    """
    fpath = pathlib.Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(f"missing history file: {fpath}")
    with fpath.open(encoding="utf-8") as fh:
        first_line = fh.readline()
    if not first_line:
        raise ValueError(f"{fpath}: empty history file")
    if (
        first_line.startswith("#")
        or "\t" in first_line
        or fpath.suffix.lower() == ".tsv"
    ):
        return _load_tsv_history_file(fpath)

    parsed = _rust.mesa_read_log_file(str(fpath))
    raw_names = [str(n) for n in parsed["column_names"]]
    if not raw_names:
        raise ValueError(f"{fpath}: history file has zero columns")
    col_names = _disambiguate_column_names(raw_names)
    col_vecs = tuple(
        np.ascontiguousarray(arr, dtype=np.float64)
        for arr in parsed["column_values"]
    )
    num_rows = int(parsed["num_rows"])
    hdr = {str(k): v for k, v in dict(parsed.get("header", {})).items()}
    mesa_ver = str(hdr.get("version_number", "")).strip()
    return FullHistoryTable(
        header=hdr,
        column_names=col_names,
        column_values=col_vecs,
        num_rows=num_rows,
        mesa_version_number=mesa_ver,
    )


def join_full_history_tables(
    tables: Sequence[FullHistoryTable],
    *,
    extra_labels: Sequence[str] = (),
) -> FullHistoryTable:
    """Concatenate ordered ``FullHistoryTable`` chunks from one run.

    Args:
        tables: Non-empty sequence of ``FullHistoryTable`` objects with
            identical positional column labels and shape ``(n_models,)``
            columns.
        extra_labels: Optional labels for ``tables[1:]`` headers preserved
            in ``extra_headers`` (defaulting to ``part_<idx>``).

    Returns:
        Single combined ``FullHistoryTable`` preserving all columns, rows,
        and continuation file headers.

    Raises:
        ValueError: If ``tables`` is empty, columns differ across files, or
            a continuation file's first ``model_number`` does not follow the
            previous file's final ``model_number``.
    """
    if not tables:
        raise ValueError("cannot join zero history tables")
    first = tables[0]
    if len(tables) == 1:
        return first
    for tbl in tables[1:]:
        if tbl.column_names != first.column_names:
            raise ValueError("history files of one run differ in columns")
    if "model_number" in first.column_names and all(
        t.num_rows > 0 for t in tables
    ):
        m_idx = first.column_names.index("model_number")
        last = float(first.column_values[m_idx][-1])
        for tbl in tables[1:]:
            head = float(tbl.column_values[m_idx][0])
            if head <= last:
                raise ValueError(
                    f"history file starts at model {head:g}, which does not "
                    f"follow model {last:g} of the file before it"
                )
            last = float(tbl.column_values[m_idx][-1])
    joined_vecs = tuple(
        np.ascontiguousarray(
            np.concatenate([t.column_values[idx] for t in tables]),
            dtype=np.float64,
        )
        for idx in range(len(first.column_names))
    )
    extras: list[tuple[str, dict[str, str | int | float]]] = list(
        first.extra_headers
    )
    for idx, tbl in enumerate(tables[1:], start=1):
        lbl = (
            extra_labels[idx - 1]
            if idx - 1 < len(extra_labels)
            else f"part_{idx}"
        )
        extras.append((lbl, tbl.header))
        extras.extend(tbl.extra_headers)
    return FullHistoryTable(
        header=first.header,
        column_names=first.column_names,
        column_values=joined_vecs,
        num_rows=sum(t.num_rows for t in tables),
        mesa_version_number=first.mesa_version_number,
        extra_headers=tuple(extras),
    )


def load_full_run_history(
    path: pathlib.Path | str,
    *,
    join_map_history: bool = True,
) -> FullHistoryTable:
    """Load a run history file, joining sibling ``map_history.data`` if present.

    Args:
        path: Path to ``history.data`` or ``binary_history.data``.
        join_map_history: When True and ``path`` is named ``history.data``,
            appends sibling ``map_history.data`` if present on disk.

    Returns:
        Combined ``FullHistoryTable`` with shape ``(n_models,)`` arrays.
    """
    fpath = pathlib.Path(path)
    primary = load_full_history_file(fpath)
    extra = fpath.parent / MAP_HISTORY_NAME
    if (
        not join_map_history
        or fpath.name != "history.data"
        or not extra.is_file()
    ):
        return primary
    return join_full_history_tables(
        [primary, load_full_history_file(extra)],
        extra_labels=(MAP_HISTORY_NAME,),
    )


def _files_byte_identical(
    ref_paths: Sequence[pathlib.Path],
    run_paths: Sequence[pathlib.Path],
) -> bool:
    """Return True iff the ordered reference and run file sequences match."""
    if len(ref_paths) != len(run_paths):
        return False
    for rp, fp in zip(ref_paths, run_paths, strict=True):
        if not (rp.is_file() and fp.is_file()):
            return False
        if rp.stat().st_size != fp.stat().st_size:
            return False
        if rp.read_bytes() != fp.read_bytes():
            return False
    return True


def _error_part(
    part: str,
    ref_path: str | None,
    run_path: str | None,
    reference_kind: ReferenceKind,
    kind: DiffKind,
    message: str,
    *,
    status: PartStatusType = "error",
    ref_table: FullHistoryTable | None = None,
    run_table: FullHistoryTable | None = None,
) -> PartComparison:
    """Build a failed or errored ``PartComparison`` with ``FirstDiff``."""
    ref_cols = ref_table.column_names if ref_table is not None else ()
    run_cols = run_table.column_names if run_table is not None else ()
    only_ref = tuple(c for c in ref_cols if c not in set(run_cols))
    only_run = tuple(c for c in run_cols if c not in set(ref_cols))
    return PartComparison(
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
        first_diff=FirstDiff(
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
    ref: FullHistoryTable,
    run: FullHistoryTable,
    part: str,
    *,
    prefix_only: bool,
    exact_row_match: bool,
) -> tuple[
    list[int],
    list[int],
    list[int | None],
    FirstDiff | None,
    FirstDiff | None,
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
        early: FirstDiff | None = None
        trailing: FirstDiff | None = None
        if not prefix_only and run.num_rows < ref.num_rows:
            early = FirstDiff(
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
            trailing = FirstDiff(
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
        bad_diff = FirstDiff(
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
            no_ov = FirstDiff(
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
    early_missing: FirstDiff | None = None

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
            early_missing = FirstDiff(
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

    trailing_diff: FirstDiff | None = None
    # Check unexpected extra rows at any aligned model_number (e.g. un-scrubbed
    # backup or extra multi-star row).
    for m_num, ref_cnt in occ_seen.items():
        cands = run_by_model.get(m_num, [])
        if len(cands) > ref_cnt:
            trailing_diff = FirstDiff(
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
                    trailing_diff = FirstDiff(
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
                    trailing_diff = FirstDiff(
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
                    trailing_diff = FirstDiff(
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
                        trailing_diff = FirstDiff(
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
    ref: FullHistoryTable,
    run: FullHistoryTable,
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
    FirstDiff | None,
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
    best_diff: FirstDiff | None = None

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
            ulps = _ordered_ulp_distances(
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
            best_diff = FirstDiff(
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
                ulp_diff=_scalar_ulp_distance(rv, fv),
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
    diffs: list[HeaderDiff],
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
                HeaderDiff(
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
                HeaderDiff(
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
                _float_bits(rv) == _float_bits(fv)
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
                HeaderDiff(
                    part=part,
                    key=out_key,
                    kind="value" if both_fin else "non_finite",
                    ref_value=rv,
                    run_value=fv,
                    abs_diff=abs_v,
                    rel_diff=rel_v,
                    ulp_diff=_scalar_ulp_distance(rv, fv),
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
                    HeaderDiff(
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
                    HeaderDiff(
                        part=part,
                        key=out_key,
                        kind="value",
                        ref_value=rv,
                        run_value=fv,
                    )
                )
        else:
            diffs.append(
                HeaderDiff(
                    part=part,
                    key=out_key,
                    kind="type_mismatch",
                    ref_value=rv,
                    run_value=fv,
                )
            )


def _compare_headers(
    ref: FullHistoryTable,
    run: FullHistoryTable,
    part: str,
    ignored_header_keys: Collection[str],
) -> tuple[tuple[HeaderDiff, ...], tuple[str, ...]]:
    """Compare non-ignored MESA header scalars (and joined extra headers)."""
    ignored_keys = set(ignored_header_keys)
    ignored_sorted = tuple(sorted(ignored_keys))
    diffs: list[HeaderDiff] = []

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
                    HeaderDiff(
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
                    HeaderDiff(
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
    ref: FullHistoryTable,
    run: FullHistoryTable,
    *,
    part: str = "history.data",
    ref_path: str | None = None,
    run_path: str | None = None,
    reference_kind: ReferenceKind = "full",
    byte_identical: bool = False,
    prefix_only: bool = False,
    exact_row_match: bool = True,
    ignored_header_keys: Collection[str] = DEFAULT_IGNORED_HEADER_KEYS,
) -> PartComparison:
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

    first_diff: FirstDiff | None = None
    if vacuous_window and only_ref:
        first_diff = FirstDiff(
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
        first_diff = FirstDiff(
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
        first_diff = FirstDiff(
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
        first_diff = FirstDiff(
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
        first_diff = FirstDiff(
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
        first_diff = FirstDiff(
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
    status: PartStatusType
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
    return PartComparison(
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


def _history_file_group(
    path: pathlib.Path,
    *,
    join_map_history: bool,
) -> list[pathlib.Path]:
    """Return ``[path]`` plus sibling ``map_history.data`` when appropriate."""
    files = [path]
    if join_map_history and path.name == "history.data":
        extra = path.parent / MAP_HISTORY_NAME
        if extra.is_file():
            files.append(extra)
    return files


def compare_history_files(
    ref_path: pathlib.Path | str,
    run_path: pathlib.Path | str,
    *,
    part: str = "history.data",
    join_map_history: bool = True,
    reference_kind: ReferenceKind = "full",
    prefix_only: bool = False,
    exact_row_match: bool = True,
    ignored_header_keys: Collection[str] = DEFAULT_IGNORED_HEADER_KEYS,
) -> PartComparison:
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
        return _error_part(
            part,
            str(rp),
            str(fp),
            reference_kind,
            "missing_ref_file",
            f"missing reference history file: {rp}",
            status="error",
        )
    if not fp.is_file():
        return _error_part(
            part,
            str(rp),
            str(fp),
            reference_kind,
            "missing_run_file",
            f"missing run history file: {fp}",
            status="error",
        )
    try:
        ref_tbl = load_full_run_history(rp, join_map_history=join_map_history)
    except (OSError, ValueError) as exc:
        return _error_part(
            part,
            str(rp),
            str(fp),
            reference_kind,
            "parse_error",
            f"failed to load reference {rp}: {exc}",
            status="error",
        )
    try:
        run_tbl = load_full_run_history(fp, join_map_history=join_map_history)
    except (OSError, ValueError) as exc:
        return _error_part(
            part,
            str(rp),
            str(fp),
            reference_kind,
            "parse_error",
            f"failed to load run {fp}: {exc}",
            status="error",
            ref_table=ref_tbl,
        )

    byte_eq = _files_byte_identical(
        _history_file_group(rp, join_map_history=join_map_history),
        _history_file_group(fp, join_map_history=join_map_history),
    )
    return compare_history_tables(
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


@dataclasses.dataclass(frozen=True)
class _ResolvedPart:
    part: str
    ref_path: pathlib.Path
    reference_kind: ReferenceKind
    is_judged: bool


def _discover_ref_history_files(
    ref_dir: pathlib.Path,
    suite: str,
) -> tuple[list[str], bool]:
    """Return ordered history relative paths in ``ref_dir`` and ``has_history``.

    Reads ``case_result.json["history_files"]`` when present; otherwise scans
    for ``binary_history.data``, ``LOGS*/history.data``, and
    ``part_*/LOGS*/history.data``.
    """
    cr_path = ref_dir / "case_result.json"
    if cr_path.is_file():
        raw = json.loads(cr_path.read_text(encoding="utf-8"))
        hfiles = [
            str(p) for p in raw.get("history_files", ()) if str(p).strip()
        ]
        if not hfiles:
            return [], False
        if suite == "binary" and "binary_history.data" in hfiles:
            ordered = ["binary_history.data"] + [
                h for h in hfiles if h != "binary_history.data"
            ]
            return ordered, True
        return hfiles, True

    found: list[str] = []
    if (ref_dir / "binary_history.data").is_file():
        found.append("binary_history.data")
    for sub in sorted(ref_dir.glob("LOGS*/history.data")):
        found.append(sub.relative_to(ref_dir).as_posix())
    for sub in sorted(ref_dir.glob("part_*/LOGS*/history.data")):
        found.append(sub.relative_to(ref_dir).as_posix())
    if not found and (ref_dir / "history.data").is_file():
        found.append("history.data")
    return found, bool(found)


def resolve_case_reference_parts(
    suite: str,
    case: str,
    *,
    ref_dir: pathlib.Path | str | None = None,
    astero_tracks_dir: pathlib.Path | str | None = None,
    include_astero_tracks: bool = True,
) -> tuple[list[_ResolvedPart], bool]:
    """Resolve ordered reference parts for a MESA ``26.4.1`` case directory.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case: Case directory name.
        ref_dir: Explicit reference directory or file; defaults to
            ``<mesa_histories>/runs/<suite>/<case>``.
        astero_tracks_dir: Optional directory containing ``track_NNNN.data``
            files for ``astero`` search cases.
        include_astero_tracks: Include per-track ``astero`` references when
            present.

    Returns:
        ``(parts, has_history)`` where ``has_history`` is False for
        zero-step artifact cases such as ``star/rsp_check_2nd_crossing``.
    """
    if ref_dir is None:
        rdir = fetch.resolve_mesa_histories_dir() / "runs" / suite / case
    else:
        rdir = pathlib.Path(ref_dir)

    if rdir.is_file():
        return [
            _ResolvedPart(
                part=rdir.name,
                ref_path=rdir,
                reference_kind="full",
                is_judged=True,
            )
        ], True
    if not rdir.is_dir():
        raise FileNotFoundError(f"missing reference case directory: {rdir}")

    rel_parts, has_history = _discover_ref_history_files(rdir, suite)
    if not has_history:
        return [], False

    judged_rel = rel_parts[0] if suite == "binary" else rel_parts[-1]
    resolved: list[_ResolvedPart] = [
        _ResolvedPart(
            part=rel,
            ref_path=rdir / rel,
            reference_kind="full",
            is_judged=(rel == judged_rel),
        )
        for rel in rel_parts
    ]

    if suite == "astero" and include_astero_tracks:
        tdir: pathlib.Path | None = None
        track_kind: ReferenceKind = "full"
        if astero_tracks_dir is not None:
            tdir = pathlib.Path(astero_tracks_dir)
        elif (rdir / "tracks").is_dir():
            tdir = rdir / "tracks"
        if tdir is not None and tdir.is_dir():
            tracks: dict[int, pathlib.Path] = {}
            for tp in tdir.iterdir():
                m = _TRACK_RE.match(tp.name)
                if m is not None and tp.is_file():
                    tracks[int(m.group(1))] = tp
            for idx in sorted(tracks):
                resolved.append(
                    _ResolvedPart(
                        part=f"track_{idx:04d}",
                        ref_path=tracks[idx],
                        reference_kind=track_kind,
                        is_judged=False,
                    )
                )

    return resolved, True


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

    for single in ("binary_history.data", "history.data", MAP_HISTORY_NAME):
        _add(run_root / single)
    for pattern in (
        "LOGS*/history.data",
        f"LOGS*/{MAP_HISTORY_NAME}",
        "part_*/LOGS*/history.data",
        f"part_*/LOGS*/{MAP_HISTORY_NAME}",
        "stage_logs/part_*/history.data",
        f"stage_logs/part_*/{MAP_HISTORY_NAME}",
        "stage_logs/part_*/LOGS*/history.data",
    ):
        for match in sorted(run_root.glob(pattern)):
            _add(match)
    if include_tracks:
        for match in sorted(run_root.glob("tracks/track_*.data")):
            if _TRACK_RE.match(match.name):
                _add(match)
        for match in sorted(run_root.rglob("sample_*_history.data")):
            if _SAMPLE_RE.match(match.name):
                _add(match)
    return sorted(
        seen.values(), key=lambda p: p.relative_to(run_root).as_posix()
    )


def _aggregate_case_comparison(
    suite: str,
    case: str,
    parts: tuple[PartComparison, ...],
    judged_part: str | None,
    *,
    prefix_only: bool = False,
    exact_row_match: bool = True,
    extra_run_files: tuple[str, ...] = (),
    ignored_header_keys: Collection[str] = DEFAULT_IGNORED_HEADER_KEYS,
    include_astero_tracks: bool = True,
) -> FullHistoryComparison:
    """Aggregate per-part comparisons into a ``FullHistoryComparison``."""
    ignored_sorted = tuple(sorted(set(ignored_header_keys)))
    if not parts:
        status_empty: StatusType = (
            "diverged" if extra_run_files else "no_history"
        )
        return FullHistoryComparison(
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
    all_header_diffs: list[HeaderDiff] = []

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
    status: StatusType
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

    first_diff: FirstDiff | None = None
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

    return FullHistoryComparison(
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
) -> PartComparison:
    """Build a ``diverged`` ``PartComparison`` for an unexpected run file."""
    run_cols: tuple[str, ...] = ()
    run_rows = 0
    try:
        tbl = load_full_history_file(run_fp)
        run_cols = tbl.column_names
        run_rows = tbl.num_rows
    except (OSError, ValueError):
        pass
    return PartComparison(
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
        first_diff=FirstDiff(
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
    ignored_header_keys: Collection[str] = DEFAULT_IGNORED_HEADER_KEYS,
) -> FullHistoryComparison:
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
        resolved_parts, has_history = resolve_case_reference_parts(
            suite,
            case,
            ref_dir=ref_dir,
            astero_tracks_dir=astero_tracks_dir,
            include_astero_tracks=include_astero_tracks,
        )
    except FileNotFoundError as exc:
        err_part = _error_part(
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
        err_part = _error_part(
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
    asym_parts: list[PartComparison] = []
    if (
        rdir.is_dir()
        and run_root.is_dir()
        and (ref_has_stage_logs != run_has_stage_logs)
    ):
        asym_parts.append(
            _error_part(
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

    stage_parts: list[_ResolvedPart] = []
    if ref_has_stage_logs and run_has_stage_logs:
        existing = {rp.part for rp in resolved_parts}
        for sub in sorted((rdir / "stage_logs").glob("part_*/history.data")):
            rel = sub.relative_to(rdir).as_posix()
            if rel not in existing:
                stage_parts.append(
                    _ResolvedPart(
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

    part_results: list[PartComparison] = []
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
            miss_status: PartStatusType = "diverged" if prefix_only else "error"
            part_results.append(
                _error_part(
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
            and (rp.ref_path.parent / MAP_HISTORY_NAME).is_file()
        )
        if ref_has_map:
            run_map_fp = run_fp.parent / MAP_HISTORY_NAME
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


def _first_diff_to_dict(diff: FirstDiff | None) -> dict[str, Any] | None:
    """Serialize ``FirstDiff`` into a JSON-safe dictionary."""
    if diff is None:
        return None
    return {
        "part": diff.part,
        "kind": diff.kind,
        "model_number": diff.model_number,
        "row_index": diff.row_index,
        "run_row_index": diff.run_row_index,
        "column": diff.column,
        "ref_value": _json_safe_scalar(diff.ref_value),
        "run_value": _json_safe_scalar(diff.run_value),
        "abs_diff": _json_safe_float(diff.abs_diff),
        "rel_diff": _json_safe_float(diff.rel_diff),
        "ulp_diff": diff.ulp_diff,
    }


def _first_diff_from_dict(raw: dict[str, Any] | None) -> FirstDiff | None:
    """Deserialize ``FirstDiff`` from ``_first_diff_to_dict``."""
    if raw is None:
        return None
    kind = str(raw["kind"])
    raw_ref = raw.get("ref_value")
    raw_run = raw.get("run_value")
    if kind in ("value", "non_finite"):
        raw_ref = _restore_json_opt_float(raw_ref)
        raw_run = _restore_json_opt_float(raw_run)
    return FirstDiff(
        part=str(raw["part"]),
        kind=kind,
        model_number=(
            int(raw["model_number"])
            if raw.get("model_number") is not None
            else None
        ),
        row_index=int(raw["row_index"]),
        run_row_index=(
            int(raw["run_row_index"])
            if raw.get("run_row_index") is not None
            else None
        ),
        column=str(raw["column"]),
        ref_value=raw_ref,
        run_value=raw_run,
        abs_diff=_restore_json_opt_float(raw.get("abs_diff")),
        rel_diff=_restore_json_opt_float(raw.get("rel_diff")),
        ulp_diff=(
            int(raw["ulp_diff"]) if raw.get("ulp_diff") is not None else None
        ),
    )


def _header_diff_to_dict(diff: HeaderDiff) -> dict[str, Any]:
    """Serialize ``HeaderDiff`` into a strict JSON-safe dictionary."""
    return {
        "part": diff.part,
        "key": diff.key,
        "kind": diff.kind,
        "ref_value": _json_safe_scalar(diff.ref_value),
        "run_value": _json_safe_scalar(diff.run_value),
        "abs_diff": _json_safe_float(diff.abs_diff),
        "rel_diff": _json_safe_float(diff.rel_diff),
        "ulp_diff": diff.ulp_diff,
    }


def _parse_header_diff_kind(value: Any) -> HeaderDiffKind:
    """Validate and narrow a serialized ``HeaderDiffKind`` value."""
    s = str(value)
    if s not in _VALID_HEADER_DIFF_KINDS:
        raise ValueError(f"invalid header diff kind: {s!r}")
    return cast(HeaderDiffKind, s)


def _header_diff_from_dict(raw: dict[str, Any]) -> HeaderDiff:
    """Deserialize ``HeaderDiff`` from ``_header_diff_to_dict``."""
    kind = _parse_header_diff_kind(raw["kind"])
    raw_ref = raw.get("ref_value")
    raw_run = raw.get("run_value")
    if kind == "non_finite":
        raw_ref = _restore_json_opt_float(raw_ref)
        raw_run = _restore_json_opt_float(raw_run)
    return HeaderDiff(
        part=str(raw["part"]),
        key=str(raw["key"]),
        kind=kind,
        ref_value=raw_ref,
        run_value=raw_run,
        abs_diff=_restore_json_opt_float(raw.get("abs_diff")),
        rel_diff=_restore_json_opt_float(raw.get("rel_diff")),
        ulp_diff=(
            int(raw["ulp_diff"]) if raw.get("ulp_diff") is not None else None
        ),
    )


def part_comparison_to_dict(part: PartComparison) -> dict[str, Any]:
    """Serialize a ``PartComparison`` into a strict JSON-safe dictionary."""
    return {
        "part": part.part,
        "ref_path": part.ref_path,
        "run_path": part.run_path,
        "reference_kind": part.reference_kind,
        "status": part.status,
        "bit_identical": part.bit_identical,
        "byte_identical": part.byte_identical,
        "ref_rows": part.ref_rows,
        "run_rows": part.run_rows,
        "compared_rows": part.compared_rows,
        "identical_rows": part.identical_rows,
        "total_ref_rows": part.ref_rows,
        "total_run_rows": part.run_rows,
        "ref_columns": list(part.ref_columns),
        "run_columns": list(part.run_columns),
        "total_ref_cols": part.total_ref_cols,
        "total_run_cols": part.total_run_cols,
        "columns_only_in_ref": list(part.columns_only_in_ref),
        "columns_only_in_run": list(part.columns_only_in_run),
        "shared_cols": part.shared_cols,
        "identical_cols": part.identical_cols,
        "first_diff": _first_diff_to_dict(part.first_diff),
        "header_diffs": [_header_diff_to_dict(h) for h in part.header_diffs],
        "ignored_header_keys": list(part.ignored_header_keys),
        "max_abs_diff_per_col": {
            k: _json_safe_float(v) for k, v in part.max_abs_diff_per_col.items()
        },
        "max_rel_diff_per_col": {
            k: _json_safe_float(v) for k, v in part.max_rel_diff_per_col.items()
        },
        "max_ulp_diff_per_col": dict(part.max_ulp_diff_per_col),
        "differing_columns": list(part.differing_columns),
        "error": part.error,
    }


def _parse_status(value: Any) -> StatusType:
    """Validate and narrow a serialized comparison status value."""
    s = str(value)
    if s not in _VALID_STATUSES:
        raise ValueError(f"invalid full_history_compare status: {s!r}")
    return cast(StatusType, s)


def _parse_ref_kind(value: Any) -> ReferenceKind:
    """Validate and narrow a serialized reference_kind value."""
    s = str(value)
    if s not in _VALID_REF_KINDS:
        raise ValueError(f"invalid reference_kind: {s!r}")
    return cast(ReferenceKind, s)


def part_comparison_from_dict(raw: dict[str, Any]) -> PartComparison:
    """Deserialize a ``PartComparison`` from ``part_comparison_to_dict``."""
    return PartComparison(
        part=str(raw["part"]),
        ref_path=(
            str(raw["ref_path"]) if raw.get("ref_path") is not None else None
        ),
        run_path=(
            str(raw["run_path"]) if raw.get("run_path") is not None else None
        ),
        reference_kind=_parse_ref_kind(raw.get("reference_kind", "full")),
        status=_parse_status(raw["status"]),
        bit_identical=bool(raw["bit_identical"]),
        byte_identical=bool(raw["byte_identical"]),
        ref_rows=int(raw["ref_rows"]),
        run_rows=int(raw["run_rows"]),
        compared_rows=int(raw["compared_rows"]),
        identical_rows=int(raw["identical_rows"]),
        ref_columns=tuple(str(c) for c in raw.get("ref_columns", ())),
        run_columns=tuple(str(c) for c in raw.get("run_columns", ())),
        columns_only_in_ref=tuple(
            str(c) for c in raw.get("columns_only_in_ref", ())
        ),
        columns_only_in_run=tuple(
            str(c) for c in raw.get("columns_only_in_run", ())
        ),
        shared_cols=int(raw["shared_cols"]),
        identical_cols=int(raw["identical_cols"]),
        first_diff=_first_diff_from_dict(raw.get("first_diff")),
        max_abs_diff_per_col={
            str(k): _restore_json_float(v)
            for k, v in dict(raw.get("max_abs_diff_per_col", {})).items()
        },
        max_rel_diff_per_col={
            str(k): _restore_json_opt_float(v)
            for k, v in dict(raw.get("max_rel_diff_per_col", {})).items()
        },
        max_ulp_diff_per_col={
            str(k): (int(v) if v is not None else None)
            for k, v in dict(raw.get("max_ulp_diff_per_col", {})).items()
        },
        differing_columns=tuple(
            str(c) for c in raw.get("differing_columns", ())
        ),
        error=str(raw.get("error", "")),
        header_diffs=tuple(
            _header_diff_from_dict(h) for h in raw.get("header_diffs", ())
        ),
        ignored_header_keys=tuple(
            str(k)
            for k in raw.get(
                "ignored_header_keys", sorted(DEFAULT_IGNORED_HEADER_KEYS)
            )
        ),
    )


def comparison_to_dict(comp: FullHistoryComparison) -> dict[str, Any]:
    """Serialize a ``FullHistoryComparison`` into a strict JSON-safe dict."""
    return {
        "suite": comp.suite,
        "case": comp.case,
        "status": comp.status,
        "bit_identical": comp.bit_identical,
        "byte_identical": comp.byte_identical,
        "prefix_only": comp.prefix_only,
        "exact_row_match": comp.exact_row_match,
        "include_astero_tracks": comp.include_astero_tracks,
        "ignored_header_keys": list(comp.ignored_header_keys),
        "judged_part": comp.judged_part,
        "identical_rows": comp.identical_rows,
        "total_ref_rows": comp.total_ref_rows,
        "total_run_rows": comp.total_run_rows,
        "compared_rows": comp.compared_rows,
        "identical_cols": comp.identical_cols,
        "total_ref_cols": comp.total_ref_cols,
        "total_run_cols": comp.total_run_cols,
        "columns_only_in_ref": list(comp.columns_only_in_ref),
        "columns_only_in_run": list(comp.columns_only_in_run),
        "extra_run_files": list(comp.extra_run_files),
        "header_diffs": [_header_diff_to_dict(h) for h in comp.header_diffs],
        "first_diff": _first_diff_to_dict(comp.first_diff),
        "max_abs_diff_per_col": {
            k: _json_safe_float(v) for k, v in comp.max_abs_diff_per_col.items()
        },
        "max_rel_diff_per_col": {
            k: _json_safe_float(v) for k, v in comp.max_rel_diff_per_col.items()
        },
        "max_ulp_diff_per_col": dict(comp.max_ulp_diff_per_col),
        "differing_columns": list(comp.differing_columns),
        "parts": [part_comparison_to_dict(p) for p in comp.parts],
        "error": comp.error,
    }


def comparison_from_dict(raw: dict[str, Any]) -> FullHistoryComparison:
    """Deserialize a ``FullHistoryComparison`` from ``comparison_to_dict``."""
    return FullHistoryComparison(
        suite=str(raw["suite"]),
        case=str(raw["case"]),
        status=_parse_status(raw["status"]),
        bit_identical=bool(raw["bit_identical"]),
        byte_identical=bool(raw["byte_identical"]),
        judged_part=(
            str(raw["judged_part"])
            if raw.get("judged_part") is not None
            else None
        ),
        identical_rows=int(raw["identical_rows"]),
        total_ref_rows=int(raw["total_ref_rows"]),
        total_run_rows=int(raw["total_run_rows"]),
        compared_rows=int(raw["compared_rows"]),
        identical_cols=int(raw["identical_cols"]),
        total_ref_cols=int(raw["total_ref_cols"]),
        total_run_cols=int(raw["total_run_cols"]),
        columns_only_in_ref=tuple(
            str(c) for c in raw.get("columns_only_in_ref", ())
        ),
        columns_only_in_run=tuple(
            str(c) for c in raw.get("columns_only_in_run", ())
        ),
        first_diff=_first_diff_from_dict(raw.get("first_diff")),
        max_abs_diff_per_col={
            str(k): _restore_json_float(v)
            for k, v in dict(raw.get("max_abs_diff_per_col", {})).items()
        },
        max_rel_diff_per_col={
            str(k): _restore_json_opt_float(v)
            for k, v in dict(raw.get("max_rel_diff_per_col", {})).items()
        },
        max_ulp_diff_per_col={
            str(k): (int(v) if v is not None else None)
            for k, v in dict(raw.get("max_ulp_diff_per_col", {})).items()
        },
        differing_columns=tuple(
            str(c) for c in raw.get("differing_columns", ())
        ),
        parts=tuple(part_comparison_from_dict(p) for p in raw.get("parts", ())),
        error=str(raw.get("error", "")),
        prefix_only=bool(raw.get("prefix_only", False)),
        exact_row_match=bool(raw.get("exact_row_match", True)),
        extra_run_files=tuple(str(f) for f in raw.get("extra_run_files", ())),
        header_diffs=tuple(
            _header_diff_from_dict(h) for h in raw.get("header_diffs", ())
        ),
        ignored_header_keys=tuple(
            str(k)
            for k in raw.get(
                "ignored_header_keys", sorted(DEFAULT_IGNORED_HEADER_KEYS)
            )
        ),
        include_astero_tracks=bool(raw.get("include_astero_tracks", True)),
    )


def format_report(comp: FullHistoryComparison) -> str:
    """Format a human-readable summary of a ``FullHistoryComparison``."""
    label = f"{comp.suite}/{comp.case}".strip("/") or "(files)"
    ignored_tag = (
        ",".join(comp.ignored_header_keys)
        if comp.ignored_header_keys
        else "none"
    )
    mode_tag = (
        f"prefix_only={comp.prefix_only} "
        f"exact_row_match={comp.exact_row_match} "
        f"include_astero_tracks={comp.include_astero_tracks} "
        f"ignored_header_keys={ignored_tag}"
    )
    if comp.status == "no_history" and not comp.parts:
        return (
            f"{label}: status=no_history ({mode_tag}; "
            f"0 history parts in reference)\n"
        )

    lines = [
        f"{label}: status={comp.status} ({mode_tag}) "
        f"rows={comp.identical_rows}/{comp.total_ref_rows} "
        f"(compared={comp.compared_rows}, run={comp.total_run_rows}) "
        f"cols={comp.identical_cols}/{comp.total_ref_cols} "
        f"(run={comp.total_run_cols})"
    ]
    if comp.error:
        lines.append(f"  error: {comp.error}")
    if comp.extra_run_files:
        lines.append(
            f"  extra_run_files ({len(comp.extra_run_files)}): "
            + ", ".join(comp.extra_run_files[:12])
        )
    for hd in comp.header_diffs[:10]:
        lines.append(
            f"  header_diff: part={hd.part} key={hd.key!r} kind={hd.kind} "
            f"ref={hd.ref_value!r} run={hd.run_value!r}"
        )
    if comp.first_diff is not None:
        d = comp.first_diff
        rel_str = (
            "n/a"
            if d.rel_diff is None
            else (
                f"{d.rel_diff:.3e}"
                if math.isfinite(d.rel_diff)
                else str(d.rel_diff)
            )
        )
        ulp_str = "n/a" if d.ulp_diff is None else str(d.ulp_diff)
        lines.append(
            f"  first_diff: part={d.part} kind={d.kind} "
            f"model={d.model_number} col={d.column!r} "
            f"ref={d.ref_value!r} run={d.run_value!r} "
            f"rel={rel_str} ulp={ulp_str}"
        )
    if comp.columns_only_in_ref:
        lines.append(
            f"  columns_only_in_ref ({len(comp.columns_only_in_ref)}): "
            + ", ".join(comp.columns_only_in_ref[:12])
        )
    if comp.columns_only_in_run:
        lines.append(
            f"  columns_only_in_run ({len(comp.columns_only_in_run)}): "
            + ", ".join(comp.columns_only_in_run[:12])
        )
    for p in comp.parts:
        if p.bit_identical:
            continue
        top = sorted(
            (
                (
                    col,
                    p.max_rel_diff_per_col.get(col),
                    p.max_abs_diff_per_col.get(col, 0.0),
                    p.max_ulp_diff_per_col.get(col),
                )
                for col in p.differing_columns
            ),
            key=lambda item: (
                float("inf")
                if item[1] is None or not math.isfinite(item[1])
                else item[1],
                item[2],
            ),
            reverse=True,
        )[:10]
        if top:
            lines.append(
                f"  part {p.part} top differing columns "
                f"({len(p.differing_columns)} total):"
            )
            for col, mrel, mabs, mulp in top:
                r_s = "none" if mrel is None else f"{mrel:.3e}"
                u_s = "none" if mulp is None else str(mulp)
                lines.append(
                    f"    {col}: max_rel={r_s} max_abs={mabs:.3e} max_ulp={u_s}"
                )
    return "\n".join(lines) + "\n"


class _CliParser(argparse.ArgumentParser):
    """ArgumentParser subclass exiting with code 1 on usage errors."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = _CliParser(
        prog="python -m spyres.testing.compare.full_history_compare",
        description=(
            "Compare SPYRES history logs bit-for-bit against MESA 26.4.1 "
            "full reference histories."
        ),
    )
    parser.add_argument(
        "--suite",
        choices=case_manifest.VALID_SUITES,
        default="",
        help="Suite name ('star', 'binary', or 'astero').",
    )
    parser.add_argument(
        "--case",
        default="",
        help="Case name (or '<suite>/<case>' when --suite is omitted).",
    )
    parser.add_argument(
        "--ref",
        default=None,
        help=(
            "Optional explicit reference directory or file. Defaults to "
            "<mesa_histories>/runs/<suite>/<case>."
        ),
    )
    parser.add_argument(
        "--run",
        default=None,
        help="SPYRES run directory or history file.",
    )
    parser.add_argument(
        "--batch-dir",
        default=None,
        help=(
            "Batch mode: work root containing <suite>/<case>/ subdirectories "
            "to compare."
        ),
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="Optional '<suite>/<case>' filter list for --batch-dir.",
    )
    parser.add_argument(
        "--astero-tracks-dir",
        default=None,
        help="Optional override directory for astero track_NNNN.data files.",
    )
    parser.add_argument(
        "--no-astero-tracks",
        action="store_true",
        help=(
            "Skip astero per-track checks and emit 'subset_identical' (exit 3)."
        ),
    )
    parser.add_argument(
        "--prefix-only",
        action="store_true",
        help="Compare only covered models and parts (emits exit 3 on match).",
    )
    parser.add_argument(
        "--exact-row-match",
        dest="exact_row_match",
        action="store_true",
        default=True,
        help="Require identical row counts and model ordering (default).",
    )
    parser.add_argument(
        "--no-exact-row-match",
        dest="exact_row_match",
        action="store_false",
        help=(
            "Diagnostic mode: check reference rows only and emit "
            "'subset_identical' (exit 3) instead of 'bit_identical'."
        ),
    )
    parser.add_argument(
        "--strict-headers",
        action="store_true",
        help=(
            "Also compare build/run provenance header keys (date, compiler, "
            "build, MESA_SDK_version, math_backend)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON to stdout.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Write machine-readable JSON output to this path.",
    )
    return parser


def _parse_suite_case(suite: str, case: str) -> tuple[str, str]:
    if not suite and "/" in case:
        s_part, _, c_part = case.partition("/")
        return s_part, c_part
    return suite, case


def _exit_code_for_status(status: StatusType) -> int:
    if status == "bit_identical":
        return 0
    if status in ("prefix_identical", "subset_identical"):
        return EXIT_PARTIAL_IDENTICAL
    if status in ("diverged", "no_history"):
        return 2
    return 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``full_history_compare``.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Exit code: ``0`` only when full ``bit_identical``; ``3``
        (``EXIT_PARTIAL_IDENTICAL``) when ``prefix_identical`` or
        ``subset_identical``; ``2`` on divergence or ``no_history``; ``1`` on
        error or invalid CLI usage.
    """
    ns = _build_cli_parser().parse_args(argv)
    ignored_keys: Collection[str] = (
        () if ns.strict_headers else DEFAULT_IGNORED_HEADER_KEYS
    )
    if ns.batch_dir is not None:
        batch_root = pathlib.Path(ns.batch_dir)
        manifest = case_manifest.load_case_manifest()
        wanted = set(ns.cases or ())
        results: list[FullHistoryComparison] = []
        for entry in manifest.cases:
            label = f"{entry.suite}/{entry.case}"
            if wanted and label not in wanted and entry.case not in wanted:
                continue
            rdir = batch_root / entry.suite / entry.case
            if not rdir.is_dir():
                miss_part = _error_part(
                    "LOGS/history.data",
                    None,
                    str(rdir),
                    "full",
                    "missing_run_dir",
                    f"missing run directory: {rdir}",
                    status="error",
                )
                results.append(
                    _aggregate_case_comparison(
                        entry.suite,
                        entry.case,
                        (miss_part,),
                        None,
                        prefix_only=bool(ns.prefix_only),
                        exact_row_match=bool(ns.exact_row_match),
                        ignored_header_keys=ignored_keys,
                        include_astero_tracks=not ns.no_astero_tracks,
                    )
                )
                continue
            results.append(
                compare_case_runs(
                    ns.ref,
                    rdir,
                    suite=entry.suite,
                    case=entry.case,
                    astero_tracks_dir=ns.astero_tracks_dir,
                    include_astero_tracks=not ns.no_astero_tracks,
                    prefix_only=bool(ns.prefix_only),
                    exact_row_match=bool(ns.exact_row_match),
                    ignored_header_keys=ignored_keys,
                )
            )
        payload: dict[str, Any] = {
            "summary": {
                "total": len(results),
                "bit_identical": sum(
                    1 for r in results if r.status == "bit_identical"
                ),
                "prefix_identical": sum(
                    1 for r in results if r.status == "prefix_identical"
                ),
                "subset_identical": sum(
                    1 for r in results if r.status == "subset_identical"
                ),
                "diverged": sum(1 for r in results if r.status == "diverged"),
                "error": sum(1 for r in results if r.status == "error"),
                "no_history": sum(
                    1 for r in results if r.status == "no_history"
                ),
            },
            "cases": [comparison_to_dict(r) for r in results],
        }
        txt = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        if ns.json_out:
            out_p = pathlib.Path(ns.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(txt, encoding="utf-8")
        if ns.json:
            sys.stdout.write(txt)
        else:
            for comp in results:
                sys.stdout.write(format_report(comp))
        if any(r.status == "error" for r in results):
            return 1
        if any(r.status in ("diverged", "no_history") for r in results):
            return 2
        if any(
            r.status in ("prefix_identical", "subset_identical")
            for r in results
        ):
            return EXIT_PARTIAL_IDENTICAL
        return 0 if results else 1

    if ns.run is None:
        print(
            "error: --run is required unless --batch-dir is given",
            file=sys.stderr,
        )
        return 1
    suite, case = _parse_suite_case(ns.suite, ns.case)
    if ns.ref is None and (not suite or not case):
        print(
            "error: pass --suite and --case (or --ref) to locate reference",
            file=sys.stderr,
        )
        return 1

    comp = compare_case_runs(
        ns.ref,
        ns.run,
        suite=suite,
        case=case,
        astero_tracks_dir=ns.astero_tracks_dir,
        include_astero_tracks=not ns.no_astero_tracks,
        prefix_only=bool(ns.prefix_only),
        exact_row_match=bool(ns.exact_row_match),
        ignored_header_keys=ignored_keys,
    )
    txt = json.dumps(comparison_to_dict(comp), indent=2, allow_nan=False) + "\n"
    if ns.json_out:
        out_p = pathlib.Path(ns.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt, encoding="utf-8")
    if ns.json:
        sys.stdout.write(txt)
    else:
        sys.stdout.write(format_report(comp))
    return _exit_code_for_status(comp.status)


if __name__ == "__main__":
    raise SystemExit(main())
