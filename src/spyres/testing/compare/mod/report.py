# SPDX-License-Identifier: GPL-3.0-or-later
"""Human-readable report formatter for ``.mod`` file comparisons."""

from __future__ import annotations

from spyres.testing.compare.mod import types as _mod_types


def _fmt_scalar(scalar: _mod_types.ModScalar) -> str:
    if scalar.kind == "float" and scalar.bits is not None:
        return f"{scalar.float_val!r} ({scalar.bits:016X})"
    return scalar.raw_token


def _fmt_header_block(title: str, hd: _mod_types.HeaderDiff) -> list[str]:
    lines: list[str] = []
    if hd.duplicate_keys_a:
        lines.append(
            f"{title} duplicate keys in A: {', '.join(hd.duplicate_keys_a)}"
        )
    if hd.duplicate_keys_b:
        lines.append(
            f"{title} duplicate keys in B: {', '.join(hd.duplicate_keys_b)}"
        )
    if hd.only_in_a:
        lines.append(f"{title} only in A: {', '.join(hd.only_in_a)}")
    if hd.only_in_b:
        lines.append(f"{title} only in B: {', '.join(hd.only_in_b)}")
    if hd.value_diffs:
        lines.append(f"{title} diffs ({len(hd.value_diffs)}):")
        for sd in hd.value_diffs:
            ulp_txt = "NaN" if sd.ulps is None else f"{sd.ulps} ULP"
            rel_txt = (
                f", rel={sd.rel_diff:.3e}" if sd.rel_diff is not None else ""
            )
            sz_txt = " [signed zero]" if sd.signed_zero_only else ""
            lines.append(
                f"  {sd.key:28s} A={_fmt_scalar(sd.a)} | "
                f"B={_fmt_scalar(sd.b)} ({ulp_txt}{rel_txt}){sz_txt}"
            )
    return lines


def _fmt_zone_block(label: str, zd: _mod_types.ZoneTableDiff) -> list[str]:
    lines: list[str] = [
        f"{label} zones: nz_a={zd.nz_a}, nz_b={zd.nz_b}, "
        f"common_cols={zd.common_columns_checked}, "
        f"identical_cols={zd.identical_columns}, "
        f"columns_order_equal={zd.columns_order_equal}"
    ]
    if zd.structural_issues_a:
        for issue in zd.structural_issues_a:
            lines.append(f"  {label} A structural issue: {issue}")
    if zd.structural_issues_b:
        for issue in zd.structural_issues_b:
            lines.append(f"  {label} B structural issue: {issue}")
    if not zd.zone_indices_equal:
        lines.append(f"  {label} zone indices differ between A and B")
    if not zd.columns_order_equal:
        lines.append(f"  {label} columns A: {' '.join(zd.columns_a)}")
        lines.append(f"  {label} columns B: {' '.join(zd.columns_b)}")
    if zd.columns_only_in_a:
        lines.append(
            f"  {label} columns only in A: {', '.join(zd.columns_only_in_a)}"
        )
    if zd.columns_only_in_b:
        lines.append(
            f"  {label} columns only in B: {', '.join(zd.columns_only_in_b)}"
        )
    if zd.first_diff is not None:
        fd = zd.first_diff
        ulp_txt = "NaN" if fd.ulps is None else f"{fd.ulps} ULP"
        rel_txt = f"{fd.rel_diff:.3e}" if fd.rel_diff is not None else "NA"
        lines.append(
            f"  {label} first diff: zone {fd.zone} col {fd.column} "
            f"A={fd.a:.17e} ({fd.bits_a:016X}) | "
            f"B={fd.b:.17e} ({fd.bits_b:016X}) "
            f"[{ulp_txt}, rel={rel_txt}]"
        )
    if zd.column_diffs:
        lines.append(f"  {label} differing columns ({len(zd.column_diffs)}):")
        for cd in zd.column_diffs:
            max_ulp = "NaN" if cd.max_ulps is None else str(cd.max_ulps)
            max_rel = (
                f"{cd.max_rel_diff:.3e}"
                if cd.max_rel_diff is not None
                else "NA"
            )
            lines.append(
                f"    {cd.column:14s} first_zone={cd.first_zone:6d} "
                f"n_diff={cd.n_diff:6d} max_ulp={max_ulp:>18s} "
                f"max_rel={max_rel}"
            )
    return lines


def _fmt_text_diff_block(td: _mod_types.TextDiffSummary) -> list[str]:
    if td.byte_identical:
        return []
    lines: list[str] = [
        f"text differences: byte_identical=False, "
        f"bytes=({td.raw_bytes_a} vs {td.raw_bytes_b}), "
        f"first_byte_diff={td.first_byte_diff_offset}, "
        f"raw_diff_lines={td.raw_diff_line_count}, "
        f"zone_format_diffs={td.zone_format_diff_count}"
    ]
    for entry in td.entries:
        lines.append(
            f"  [{entry.kind}] {entry.location}: "
            f"A={entry.text_a!r} | B={entry.text_b!r}"
        )
    return lines


def format_report(cmp: _mod_types.ModComparison) -> str:
    """Format a concise human-readable report for a ``ModComparison``.

    Args:
        cmp: Comparison result produced by :func:`compare_mods`.

    Returns:
        Multi-line human-readable summary ending with a newline.
    """
    lines: list[str] = []
    if cmp.path_a is not None or cmp.path_b is not None:
        lines.append(f"A: {cmp.path_a or '<memory>'}")
        lines.append(f"B: {cmp.path_b or '<memory>'}")

    if cmp.byte_identical:
        lines.append(
            f"byte-identical .mod files (values_bit_identical=True, "
            f"file_type={cmp.file_type_a}, nz={cmp.zones_diff.nz_a}, "
            f"cols={len(cmp.zones_diff.columns_a)})"
        )
        return "\n".join(lines) + "\n"

    if cmp.values_bit_identical:
        sz_note = (
            f", {cmp.signed_zero_waived_total} signed-zero waived"
            if cmp.signed_zero_waived_total > 0
            else ""
        )
        lines.append(
            f"values bit-identical, text/formatting differs "
            f"(byte_identical=False, values_bit_identical=True, "
            f"file_type={cmp.file_type_a}, nz={cmp.zones_diff.nz_a}, "
            f"cols={len(cmp.zones_diff.columns_a)}{sz_note})"
        )
        lines.extend(_fmt_text_diff_block(cmp.text_differences))
        return "\n".join(lines) + "\n"

    lines.append(
        "values or structure differ "
        "(byte_identical=False, values_bit_identical=False)"
    )
    if cmp.file_type_a != cmp.file_type_b:
        delta = (
            f" ({', '.join(cmp.file_type_flag_diffs)})"
            if cmp.file_type_flag_diffs
            else ""
        )
        lines.append(
            f"file_type differs: A={cmp.file_type_a} vs B={cmp.file_type_b}"
            f"{delta}"
        )
    else:
        lines.append(f"file_type match: {cmp.file_type_a}")

    lines.extend(_fmt_header_block("header", cmp.header_diff))
    lines.extend(_fmt_header_block("comment-header", cmp.comment_header_diff))
    lines.extend(_fmt_zone_block("main", cmp.zones_diff))

    prev = cmp.previous_diff
    if prev.present_a or prev.present_b:
        if prev.present_a != prev.present_b:
            lines.append(
                f"previous model presence differs: A={prev.present_a}, "
                f"B={prev.present_b}"
            )
        else:
            lines.extend(_fmt_header_block("previous", prev.header_diff))
            lines.extend(
                _fmt_header_block("previous-comment", prev.comment_header_diff)
            )
            if prev.has_zones_a != prev.has_zones_b:
                lines.append(
                    f"previous model zone table presence differs: "
                    f"A={prev.has_zones_a}, B={prev.has_zones_b}"
                )
            elif prev.zones_diff is not None:
                lines.extend(_fmt_zone_block("previous", prev.zones_diff))
            if prev.trailing_a != prev.trailing_b:
                lines.append(
                    f"previous model trailing lines differ: "
                    f"len_a={len(prev.trailing_a)}, "
                    f"len_b={len(prev.trailing_b)}"
                )

    if cmp.trailing_a != cmp.trailing_b:
        lines.append(
            f"trailing lines differ: len_a={len(cmp.trailing_a)}, "
            f"len_b={len(cmp.trailing_b)}"
        )
    if cmp.signed_zero_waived_total > 0:
        lines.append(
            f"signed-zero cells/headers waived: {cmp.signed_zero_waived_total}"
        )
    lines.extend(_fmt_text_diff_block(cmp.text_differences))

    return "\n".join(lines) + "\n"
