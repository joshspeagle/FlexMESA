# SPDX-License-Identifier: GPL-3.0-or-later
"""Human-readable report formatting for full-history comparisons."""

from __future__ import annotations

import math

from spyres.testing.compare.history import types as _hist_types


def format_report(comp: _hist_types.FullHistoryComparison) -> str:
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
