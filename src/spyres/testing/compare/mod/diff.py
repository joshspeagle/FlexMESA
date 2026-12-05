# SPDX-License-Identifier: GPL-3.0-or-later
"""Bitwise value, structural, and formatting comparator for ``.mod`` models."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from spyres.testing.compare.mod import types as _mod_types


def _compare_scalar_pair(
    key: str,
    sa: _mod_types.ModScalar,
    sb: _mod_types.ModScalar,
    *,
    allow_signed_zero: bool,
) -> tuple[_mod_types.ScalarDiff | None, bool]:
    if sa.kind == "int" and sb.kind == "int":
        if sa.int_val == sb.int_val:
            return None, False
        if sa.int_val is None or sb.int_val is None:
            raise _mod_types.ModParseError(
                f"Header key {key!r} missing integer value."
            )
        fa, fb = float(sa.int_val), float(sb.int_val)
        ba, bb = _mod_types.float_to_bits(fa), _mod_types.float_to_bits(fb)
        int_abs = float(abs(sa.int_val - sb.int_val))
        int_rel = int_abs / max(abs(fa), 1.0)
        return (
            _mod_types.ScalarDiff(
                key=key,
                a=sa,
                b=sb,
                ulps=_mod_types.ulp_distance(ba, bb),
                abs_diff=int_abs,
                rel_diff=int_rel,
                signed_zero_only=False,
            ),
            False,
        )

    if sa.kind == "float" and sb.kind == "float":
        if (
            sa.bits is None
            or sb.bits is None
            or sa.float_val is None
            or sb.float_val is None
        ):
            raise _mod_types.ModParseError(
                f"Header key {key!r} missing float bits."
            )
        if sa.bits == sb.bits:
            return None, False
        sz_only = _mod_types._is_signed_zero_pair(sa.bits, sb.bits)
        if allow_signed_zero and sz_only:
            return None, True
        ulps = _mod_types.ulp_distance(sa.bits, sb.bits)
        if math.isfinite(sa.float_val) and math.isfinite(sb.float_val):
            abs_val = abs(sa.float_val - sb.float_val)
            abs_d: float | None = abs_val
            rel_d: float | None = abs_val / max(abs(sa.float_val), 1e-300)
        else:
            abs_d = None
            rel_d = None
        return (
            _mod_types.ScalarDiff(
                key=key,
                a=sa,
                b=sb,
                ulps=ulps,
                abs_diff=abs_d,
                rel_diff=rel_d,
                signed_zero_only=sz_only,
            ),
            False,
        )

    if {sa.kind, sb.kind} == {"int", "float"}:
        fa_num: float | None = (
            float(sa.int_val)
            if sa.kind == "int" and sa.int_val is not None
            else sa.float_val
        )
        fb_num: float | None = (
            float(sb.int_val)
            if sb.kind == "int" and sb.int_val is not None
            else sb.float_val
        )
        if fa_num is not None and fb_num is not None:
            ba, bb = (
                _mod_types.float_to_bits(fa_num),
                _mod_types.float_to_bits(fb_num),
            )
            if ba == bb and (
                (sa.kind == "int" and int(fa_num) == sa.int_val)
                or (sb.kind == "int" and int(fb_num) == sb.int_val)
            ):
                return None, False
            sz_only = _mod_types._is_signed_zero_pair(ba, bb)
            if allow_signed_zero and sz_only:
                return None, True
            if math.isfinite(fa_num) and math.isfinite(fb_num):
                mixed_abs_val = abs(fa_num - fb_num)
                mixed_abs: float | None = mixed_abs_val
                mixed_rel: float | None = mixed_abs_val / max(
                    abs(fa_num), 1e-300
                )
            else:
                mixed_abs = None
                mixed_rel = None
            return (
                _mod_types.ScalarDiff(
                    key=key,
                    a=sa,
                    b=sb,
                    ulps=_mod_types.ulp_distance(ba, bb),
                    abs_diff=mixed_abs,
                    rel_diff=mixed_rel,
                    signed_zero_only=sz_only,
                ),
                False,
            )

    if sa.kind == "str" and sb.kind == "str" and sa.str_val == sb.str_val:
        return None, False

    return (
        _mod_types.ScalarDiff(
            key=key,
            a=sa,
            b=sb,
            ulps=None,
            abs_diff=None,
            rel_diff=None,
            signed_zero_only=False,
        ),
        False,
    )


def _compare_scalar_dicts(
    props_a: dict[str, _mod_types.ModScalar],
    props_b: dict[str, _mod_types.ModScalar],
    *,
    allow_signed_zero: bool,
    duplicate_keys_a: tuple[str, ...] = (),
    duplicate_keys_b: tuple[str, ...] = (),
) -> _mod_types.HeaderDiff:
    only_a = tuple(k for k in props_a if k not in props_b)
    only_b = tuple(k for k in props_b if k not in props_a)
    diffs: list[_mod_types.ScalarDiff] = []
    sz_matches = 0

    for key, sa in props_a.items():
        sb = props_b.get(key)
        if sb is None:
            continue
        diff, sz_waived = _compare_scalar_pair(
            key, sa, sb, allow_signed_zero=allow_signed_zero
        )
        if sz_waived:
            sz_matches += 1
        elif diff is not None:
            diffs.append(diff)

    return _mod_types.HeaderDiff(
        only_in_a=only_a,
        only_in_b=only_b,
        value_diffs=tuple(diffs),
        signed_zero_matches=sz_matches,
        duplicate_keys_a=duplicate_keys_a,
        duplicate_keys_b=duplicate_keys_b,
    )


def _header_diff_clean(hd: _mod_types.HeaderDiff) -> bool:
    return (
        not hd.only_in_a
        and not hd.only_in_b
        and not hd.value_diffs
        and not hd.duplicate_keys_a
        and not hd.duplicate_keys_b
    )


def _vectorized_ulp_distances(
    bits_a: npt.NDArray[np.uint64], bits_b: npt.NDArray[np.uint64]
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.bool_]]:
    """Compute exact IEEE-754 signed-magnitude ULP distances on ``uint64``."""
    sign = np.uint64(_mod_types.SIGN_BIT)
    exp = np.uint64(_mod_types.EXP_MASK)
    frac = np.uint64(_mod_types.FRAC_MASK)
    mag_mask = np.uint64(_mod_types.SIGN_BIT - 1)

    nan_a = ((bits_a & exp) == exp) & ((bits_a & frac) != np.uint64(0))
    nan_b = ((bits_b & exp) == exp) & ((bits_b & frac) != np.uint64(0))
    equal_bits = bits_a == bits_b
    nan_mask = (~equal_bits) & (nan_a | nan_b)

    def _mono_u64(arr: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
        nonneg = (arr & sign) == np.uint64(0)
        return np.where(
            nonneg,
            arr + sign,
            (sign - np.uint64(1)) - (arr & mag_mask),
        )

    ka = _mono_u64(bits_a)
    kb = _mono_u64(bits_b)
    ulps = np.where(
        equal_bits, np.uint64(0), np.where(ka >= kb, ka - kb, kb - ka)
    )
    return ulps, nan_mask


def _compare_zone_tables(
    ta: _mod_types.ZoneTable,
    tb: _mod_types.ZoneTable,
    *,
    section: str,
    allow_signed_zero: bool,
) -> _mod_types.ZoneTableDiff:
    set_b = set(tb.columns)
    set_a = set(ta.columns)
    only_in_a = tuple(c for c in ta.columns if c not in set_b)
    only_in_b = tuple(c for c in tb.columns if c not in set_a)
    common_cols = [c for c in ta.columns if c in set_b]
    nz_common = min(ta.nz, tb.nz)

    col_diffs: list[_mod_types.ColumnDiffSummary] = []
    sz_total = 0
    identical_cols = 0
    best_first: tuple[int, int, _mod_types.FirstZoneCellDiff] | None = None
    sign_u64 = np.uint64(_mod_types.SIGN_BIT)
    abs_mask_u64 = np.uint64(_mod_types.SIGN_BIT - 1)

    for col_order_idx, col in enumerate(common_cols):
        ba = ta.bits[col][:nz_common]
        bb = tb.bits[col][:nz_common]
        diff_mask = ba != bb
        sz_mask = (
            diff_mask
            & ((ba ^ bb) == sign_u64)
            & ((ba & abs_mask_u64) == np.uint64(0))
        )
        sz_col = int(np.count_nonzero(sz_mask))
        if allow_signed_zero and sz_col > 0:
            sz_total += sz_col
            diff_mask = diff_mask & ~sz_mask
            active_sz = sz_col
        else:
            active_sz = 0

        diff_idx = np.flatnonzero(diff_mask)
        if diff_idx.size == 0:
            identical_cols += 1
            continue

        ba_diff = ba[diff_idx]
        bb_diff = bb[diff_idx]
        va_diff = ta.values[col][diff_idx]
        vb_diff = tb.values[col][diff_idx]
        ulps_arr, nan_mask = _vectorized_ulp_distances(ba_diff, bb_diff)

        has_nan = bool(np.any(nan_mask))
        non_nan = ~nan_mask
        max_ulps = (
            int(np.max(ulps_arr[non_nan])) if bool(np.any(non_nan)) else None
        )

        finite_mask = np.isfinite(va_diff) & np.isfinite(vb_diff)
        if bool(np.any(finite_mask)):
            abs_arr = np.abs(va_diff[finite_mask] - vb_diff[finite_mask])
            denom = np.maximum(np.abs(va_diff[finite_mask]), 1e-300)
            rel_arr = abs_arr / denom
            max_abs_d: float | None = float(np.max(abs_arr))
            max_rel_d: float | None = float(np.max(rel_arr))
        else:
            max_abs_d = None
            max_rel_d = None

        first_pos = int(diff_idx[0])
        first_zone = (
            ta.zone_indices[first_pos]
            if first_pos < len(ta.zone_indices)
            else first_pos + 1
        )
        first_a = float(va_diff[0])
        first_b = float(vb_diff[0])
        first_bits_a = int(ba_diff[0])
        first_bits_b = int(bb_diff[0])
        first_ulps = None if bool(nan_mask[0]) else int(ulps_arr[0])

        if math.isfinite(first_a) and math.isfinite(first_b):
            cell_abs = abs(first_a - first_b)
            first_abs: float | None = cell_abs
            first_rel: float | None = cell_abs / max(abs(first_a), 1e-300)
        else:
            first_abs = None
            first_rel = None

        col_diffs.append(
            _mod_types.ColumnDiffSummary(
                section=section,
                column=col,
                n_diff=int(diff_idx.size),
                signed_zero_matches=active_sz,
                first_zone=first_zone,
                first_a=first_a,
                first_b=first_b,
                first_bits_a=first_bits_a,
                first_bits_b=first_bits_b,
                first_ulps=first_ulps,
                max_ulps=max_ulps,
                max_abs_diff=max_abs_d,
                max_rel_diff=max_rel_d,
                has_nan=has_nan,
            )
        )

        rank = (first_zone, col_order_idx)
        if best_first is None or rank < (best_first[0], best_first[1]):
            cell = _mod_types.FirstZoneCellDiff(
                section=section,
                zone=first_zone,
                column=col,
                a=first_a,
                b=first_b,
                bits_a=first_bits_a,
                bits_b=first_bits_b,
                ulps=first_ulps,
                abs_diff=first_abs,
                rel_diff=first_rel,
            )
            best_first = (first_zone, col_order_idx, cell)

    zone_indices_eq = ta.zone_indices == tb.zone_indices
    has_struct = (
        ta.nz != tb.nz
        or bool(only_in_a)
        or bool(only_in_b)
        or ta.columns != tb.columns
        or not zone_indices_eq
        or bool(ta.structural_issues)
        or bool(tb.structural_issues)
    )

    return _mod_types.ZoneTableDiff(
        nz_a=ta.nz,
        nz_b=tb.nz,
        columns_a=ta.columns,
        columns_b=tb.columns,
        columns_order_equal=ta.columns == tb.columns,
        columns_only_in_a=only_in_a,
        columns_only_in_b=only_in_b,
        common_columns_checked=len(common_cols),
        identical_columns=identical_cols,
        signed_zero_matches=sz_total,
        first_diff=best_first[2] if best_first is not None else None,
        column_diffs=tuple(col_diffs),
        zone_indices_equal=zone_indices_eq,
        structural_issues_a=ta.structural_issues,
        structural_issues_b=tb.structural_issues,
        has_structural_diff=has_struct,
    )


def _compare_previous_models(
    pa: _mod_types.PreviousModel | None,
    pb: _mod_types.PreviousModel | None,
    *,
    allow_signed_zero: bool,
) -> _mod_types.PreviousModelDiff:
    if pa is None and pb is None:
        empty_hd = _mod_types.HeaderDiff((), (), (), 0)
        return _mod_types.PreviousModelDiff(
            present_a=False,
            present_b=False,
            has_zones_a=False,
            has_zones_b=False,
            header_diff=empty_hd,
            comment_header_diff=empty_hd,
            zones_diff=None,
            trailing_a=(),
            trailing_b=(),
        )
    props_a = pa.properties if pa is not None else {}
    props_b = pb.properties if pb is not None else {}
    dups_a = pa.duplicate_keys if pa is not None else ()
    dups_b = pb.duplicate_keys if pb is not None else ()
    header_diff = _compare_scalar_dicts(
        props_a,
        props_b,
        allow_signed_zero=allow_signed_zero,
        duplicate_keys_a=dups_a,
        duplicate_keys_b=dups_b,
    )
    cprops_a = pa.comment_properties if pa is not None else {}
    cprops_b = pb.comment_properties if pb is not None else {}
    comment_header_diff = _compare_scalar_dicts(
        cprops_a,
        cprops_b,
        allow_signed_zero=allow_signed_zero,
    )
    zones_a = pa.zones if pa is not None else None
    zones_b = pb.zones if pb is not None else None
    zones_diff = (
        _compare_zone_tables(
            zones_a,
            zones_b,
            section="previous",
            allow_signed_zero=allow_signed_zero,
        )
        if zones_a is not None and zones_b is not None
        else None
    )
    return _mod_types.PreviousModelDiff(
        present_a=pa is not None,
        present_b=pb is not None,
        has_zones_a=zones_a is not None,
        has_zones_b=zones_b is not None,
        header_diff=header_diff,
        comment_header_diff=comment_header_diff,
        zones_diff=zones_diff,
        trailing_a=pa.trailing_lines if pa is not None else (),
        trailing_b=pb.trailing_lines if pb is not None else (),
    )


def _collect_scalar_format_entries(
    prefix: str,
    order_a: Sequence[str],
    props_a: dict[str, _mod_types.ModScalar],
    props_b: dict[str, _mod_types.ModScalar],
    out: list[_mod_types.TextDiffEntry],
) -> None:
    for key in order_a:
        sa = props_a.get(key)
        sb = props_b.get(key)
        if sa is None or sb is None:
            continue
        if sa.quoted != sb.quoted or sa.quote_char != sb.quote_char:
            out.append(
                _mod_types.TextDiffEntry(
                    kind="quoting",
                    location=f"{prefix}:{key}",
                    text_a=sa.raw_token,
                    text_b=sb.raw_token,
                )
            )
            continue
        val_diff, _ = _compare_scalar_pair(key, sa, sb, allow_signed_zero=False)
        if val_diff is None and sa.raw_token != sb.raw_token:
            out.append(
                _mod_types.TextDiffEntry(
                    kind="scalar_format",
                    location=f"{prefix}:{key}",
                    text_a=sa.raw_token,
                    text_b=sb.raw_token,
                )
            )


def _collect_zone_format_entries(
    section: str,
    ta: _mod_types.ZoneTable,
    tb: _mod_types.ZoneTable,
    out: list[_mod_types.TextDiffEntry],
) -> int:
    set_b = set(tb.columns)
    nz_common = min(ta.nz, tb.nz)
    total = 0
    for col in ta.columns:
        if col not in set_b:
            continue
        ba = ta.bits[col][:nz_common]
        bb = tb.bits[col][:nz_common]
        raw_a = ta.raw_tokens.get(col, ())
        raw_b = tb.raw_tokens.get(col, ())
        for row_idx in range(nz_common):
            if int(ba[row_idx]) == int(bb[row_idx]):
                tok_a = raw_a[row_idx] if row_idx < len(raw_a) else ""
                tok_b = raw_b[row_idx] if row_idx < len(raw_b) else ""
                if tok_a != tok_b:
                    total += 1
                    if len(out) < _mod_types._MAX_TEXT_DIFF_EXAMPLES:
                        z_id = (
                            ta.zone_indices[row_idx]
                            if row_idx < len(ta.zone_indices)
                            else row_idx + 1
                        )
                        out.append(
                            _mod_types.TextDiffEntry(
                                kind="zone_cell_format",
                                location=f"{section}:z{z_id}:{col}",
                                text_a=tok_a,
                                text_b=tok_b,
                            )
                        )
    return total


def _first_byte_diff(bytes_a: bytes, bytes_b: bytes) -> int | None:
    if bytes_a == bytes_b:
        return None
    limit = min(len(bytes_a), len(bytes_b))
    for idx in range(limit):
        if bytes_a[idx] != bytes_b[idx]:
            return idx
    return limit


def _compare_text_metadata(
    model_a: _mod_types.ModFile,
    model_b: _mod_types.ModFile,
) -> _mod_types.TextDiffSummary:
    byte_eq = model_a.raw_bytes == model_b.raw_bytes
    first_off = _first_byte_diff(model_a.raw_bytes, model_b.raw_bytes)
    ft_desc_diff = (
        model_a.file_type_description != model_b.file_type_description
    )
    comments_diff = model_a.comment_lines != model_b.comment_lines
    inline_diff = model_a.inline_comments != model_b.inline_comments
    hdr_order_diff = model_a.property_order != model_b.property_order
    prev_a = model_a.previous
    prev_b = model_b.previous
    prev_order_diff = (
        prev_a is not None
        and prev_b is not None
        and prev_a.property_order != prev_b.property_order
    )

    entries: list[_mod_types.TextDiffEntry] = []
    if ft_desc_diff:
        entries.append(
            _mod_types.TextDiffEntry(
                kind="file_type_description",
                location="file_type line",
                text_a=model_a.file_type_description,
                text_b=model_b.file_type_description,
            )
        )
    if comments_diff:
        entries.append(
            _mod_types.TextDiffEntry(
                kind="comments",
                location="comment lines",
                text_a=" | ".join(model_a.comment_lines) or "<none>",
                text_b=" | ".join(model_b.comment_lines) or "<none>",
            )
        )
    if inline_diff:
        all_ckeys = sorted(
            set(model_a.inline_comments) | set(model_b.inline_comments)
        )
        for ckey in all_ckeys:
            ca = model_a.inline_comments.get(ckey, "<none>")
            cb = model_b.inline_comments.get(ckey, "<none>")
            if ca != cb:
                entries.append(
                    _mod_types.TextDiffEntry(
                        kind="inline_comment",
                        location=f"header:{ckey}",
                        text_a=ca,
                        text_b=cb,
                    )
                )
    if hdr_order_diff:
        entries.append(
            _mod_types.TextDiffEntry(
                kind="header_order",
                location="header",
                text_a=", ".join(model_a.property_order),
                text_b=", ".join(model_b.property_order),
            )
        )
    if prev_order_diff and prev_a is not None and prev_b is not None:
        entries.append(
            _mod_types.TextDiffEntry(
                kind="previous_header_order",
                location="previous",
                text_a=", ".join(prev_a.property_order),
                text_b=", ".join(prev_b.property_order),
            )
        )

    _collect_scalar_format_entries(
        "header",
        model_a.property_order,
        model_a.properties,
        model_b.properties,
        entries,
    )
    if prev_a is not None and prev_b is not None:
        _collect_scalar_format_entries(
            "previous",
            prev_a.property_order,
            prev_a.properties,
            prev_b.properties,
            entries,
        )

    zone_fmt_count = _collect_zone_format_entries(
        "main", model_a.zones, model_b.zones, entries
    )
    prev_zone_fmt_count = (
        _collect_zone_format_entries(
            "previous", prev_a.zones, prev_b.zones, entries
        )
        if prev_a is not None
        and prev_b is not None
        and prev_a.zones is not None
        and prev_b.zones is not None
        else 0
    )

    if model_a.line_ending_style != model_b.line_ending_style:
        entries.append(
            _mod_types.TextDiffEntry(
                kind="line_endings",
                location="file",
                text_a=model_a.line_ending_style,
                text_b=model_b.line_ending_style,
            )
        )

    la = model_a.raw_lines
    lb = model_b.raw_lines
    max_lines = max(len(la), len(lb))
    raw_diff_count = 0
    for idx in range(max_lines):
        sa_line = la[idx] if idx < len(la) else "<EOF>"
        sb_line = lb[idx] if idx < len(lb) else "<EOF>"
        if sa_line != sb_line:
            raw_diff_count += 1
            if len(entries) < _mod_types._MAX_TEXT_DIFF_EXAMPLES:
                entries.append(
                    _mod_types.TextDiffEntry(
                        kind="raw_line",
                        location=f"line {idx + 1}",
                        text_a=sa_line,
                        text_b=sb_line,
                    )
                )

    return _mod_types.TextDiffSummary(
        byte_identical=byte_eq,
        raw_bytes_a=len(model_a.raw_bytes),
        raw_bytes_b=len(model_b.raw_bytes),
        line_endings_a=model_a.line_ending_style,
        line_endings_b=model_b.line_ending_style,
        first_byte_diff_offset=first_off,
        file_type_description_differs=ft_desc_diff,
        file_type_desc_a=model_a.file_type_description,
        file_type_desc_b=model_b.file_type_description,
        comments_differ=comments_diff,
        inline_comments_differ=inline_diff,
        header_order_differs=hdr_order_diff,
        header_order_a=model_a.property_order,
        header_order_b=model_b.property_order,
        previous_header_order_differs=prev_order_diff,
        zone_format_diff_count=zone_fmt_count,
        previous_zone_format_diff_count=prev_zone_fmt_count,
        raw_diff_line_count=raw_diff_count,
        entries=tuple(entries[: _mod_types._MAX_TEXT_DIFF_EXAMPLES]),
    )


def compare_mods(
    model_a: _mod_types.ModFile,
    model_b: _mod_types.ModFile,
    *,
    allow_signed_zero: bool = False,
    path_a: str | None = None,
    path_b: str | None = None,
) -> _mod_types.ModComparison:
    """Compare two parsed ``.mod`` models at byte and binary64 bit precision.

    Args:
        model_a: First parsed :class:`ModFile` (conventionally the reference).
        model_b: Second parsed :class:`ModFile` (conventionally the candidate).
        allow_signed_zero: If ``True``, treat ``-0.0`` and ``+0.0`` as equal
            for ``values_bit_identical`` while keeping ``byte_identical`` exact.
        path_a: Optional display path for model A.
        path_b: Optional display path for model B.

    Returns:
        Structured :class:`ModComparison` separating ``byte_identical``,
        ``values_bit_identical``, and ``text_differences``.
    """
    flag_diffs: list[str] = []
    if model_a.file_type != model_b.file_type:
        flags_a = _mod_types.decode_file_type_bits(model_a.file_type)
        flags_b = _mod_types.decode_file_type_bits(model_b.file_type)
        for flag in flags_a:
            if flag not in flags_b:
                flag_diffs.append(f"-{flag}")
        for flag in flags_b:
            if flag not in flags_a:
                flag_diffs.append(f"+{flag}")

    header_diff = _compare_scalar_dicts(
        model_a.properties,
        model_b.properties,
        allow_signed_zero=allow_signed_zero,
        duplicate_keys_a=model_a.duplicate_keys,
        duplicate_keys_b=model_b.duplicate_keys,
    )
    comment_header_diff = _compare_scalar_dicts(
        model_a.comment_properties,
        model_b.comment_properties,
        allow_signed_zero=allow_signed_zero,
    )
    zones_diff = _compare_zone_tables(
        model_a.zones,
        model_b.zones,
        section="main",
        allow_signed_zero=allow_signed_zero,
    )
    previous_diff = _compare_previous_models(
        model_a.previous, model_b.previous, allow_signed_zero=allow_signed_zero
    )
    text_diff = _compare_text_metadata(model_a, model_b)

    prev_zones_ok = previous_diff.has_zones_a == previous_diff.has_zones_b and (
        previous_diff.zones_diff is None
        or (
            not previous_diff.zones_diff.has_structural_diff
            and not previous_diff.zones_diff.column_diffs
        )
    )

    values_bit_identical = (
        model_a.file_type == model_b.file_type
        and _header_diff_clean(header_diff)
        and _header_diff_clean(comment_header_diff)
        and not zones_diff.has_structural_diff
        and not zones_diff.column_diffs
        and previous_diff.present_a == previous_diff.present_b
        and _header_diff_clean(previous_diff.header_diff)
        and _header_diff_clean(previous_diff.comment_header_diff)
        and prev_zones_ok
        and previous_diff.trailing_a == previous_diff.trailing_b
        and model_a.trailing_lines == model_b.trailing_lines
    )

    sz_waived = (
        header_diff.signed_zero_matches
        + comment_header_diff.signed_zero_matches
        + zones_diff.signed_zero_matches
        + previous_diff.header_diff.signed_zero_matches
        + previous_diff.comment_header_diff.signed_zero_matches
        + (
            previous_diff.zones_diff.signed_zero_matches
            if previous_diff.zones_diff is not None
            else 0
        )
    )

    return _mod_types.ModComparison(
        path_a=path_a,
        path_b=path_b,
        file_type_a=model_a.file_type,
        file_type_b=model_b.file_type,
        file_type_flag_diffs=tuple(flag_diffs),
        header_diff=header_diff,
        comment_header_diff=comment_header_diff,
        zones_diff=zones_diff,
        previous_diff=previous_diff,
        trailing_a=model_a.trailing_lines,
        trailing_b=model_b.trailing_lines,
        allow_signed_zero=allow_signed_zero,
        byte_identical=text_diff.byte_identical,
        values_bit_identical=values_bit_identical,
        text_differences=text_diff,
        signed_zero_waived_total=sz_waived,
    )
