#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-or-later
"""Inventory the `pgstar`/`pgbinary` panels MESA 26.4.1 test cases enable.

Scans every `inlist*` file in each `star`, `binary`, and `astero` test-suite
case directory of the bundled MESA `26.4.1` test inputs, collects the
`<Panel>_win_flag` / `<Panel>_file_flag` settings that are `.true.`, and the
history and profile columns the enabled panels name. The result is a
generated Markdown table, `notes/audit/pgstar_inventory_26_4_1.md`, that
orders the Python plotting work by how many cases need each panel (`#173`).

Counting rules:

* A case is any test-suite directory holding at least one `inlist*` file.
* All top-level `inlist*` files of the case are read, which covers the files
  that `read_extra_*_inlist` includes. Within one file, the last assignment of
  a key wins; across files, a key counts as enabled when any file enables it.
* A panel is enabled when its `_win_flag` or `_file_flag` is `.true.`.
  Numbered families (`Grid3`, `Profile_Panels2`) are folded into `<N>` rows.
* `pgstar_flag` / `pgbinary_flag` are reported separately because upstream
  suppresses all windows unless they are set.

Usage:
    python scripts/audit/pgstar_inventory.py --write
    python scripts/audit/pgstar_inventory.py --check
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spyres.data import fetch  # noqa: E402
from spyres.plotting.pgstar import coverage as pgstar_coverage  # noqa: E402
from spyres.schema import namelist  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "notes" / "audit" / "pgstar_inventory_26_4_1.md"
SUITES = ("star", "binary", "astero")
PLOT_BLOCKS = frozenset({"pgstar", "pgbinary"})
_FLAG_RE = re.compile(r"^(?P<stem>.+)_(?P<kind>win|file)_flag$")
_NUMBER_RE = re.compile(r"[1-9]$")
_GRID_NAME_RE = re.compile(r"^(?P<fam>grid[1-9])_plot_name$")
_HISTORY_FAMILIES = (
    "history_panels",
    "history_track",
    "summary_history",
    "color_magnitude",
    "text_summary",
    "rti",
    "dpg_dnu",
)
_PROFILE_FAMILIES = ("profile_panels", "summary_profile")
_COLUMN_SUFFIXES = (
    "_name",
    "_xaxis_name",
    "_yaxis_name",
    "_xname",
    "_yname",
    "_other_yname",
    "_other_yaxis_name",
)


def canonical_family(stem: str) -> str:
    """Return `Family<N>` for a flag stem, preserving upstream capitalization.

    Args:
        stem: Flag name without its `_win_flag` or `_file_flag` suffix.

    Returns:
        The stem with a trailing digit 1-9 replaced by `<N>`.
    """
    return _NUMBER_RE.sub("<N>", stem)


def _final_assignments(
    path: pathlib.Path,
) -> tuple[dict[tuple[str, str, str | None], object], bool]:
    """Read last-wins `(block, name, subscript) -> value` from one inlist.

    Args:
        path: Inlist file.

    Returns:
        The mapping (names lower-cased) and whether the file failed to parse.
    """
    try:
        blocks = namelist.parse_namelist_text(
            path.read_text(encoding="utf-8", errors="replace")
        )
    except ValueError:
        return {}, True
    out: dict[tuple[str, str, str | None], object] = {}
    for blk in blocks:
        for asg in blk.assignments:
            out[(blk.name.lower(), asg.name.lower(), asg.subscript)] = asg.value
    return out, False


def _column_family(key: str) -> str | None:
    """Return `history` or `profile` when `key` names an axis column."""
    for fam in _PROFILE_FAMILIES:
        if key.startswith(fam):
            return "profile"
    for fam in _HISTORY_FAMILIES:
        if key.startswith(fam):
            return "history"
    return None


def scan_case(case_dir: pathlib.Path) -> dict[str, object]:
    """Collect enabled panels and requested columns for one case.

    Args:
        case_dir: A test-suite case directory.

    Returns:
        Mapping with `panels` (family -> set of `win`/`file`), `grid_cells`
        (panel names placed in enabled `Grid<N>` windows), `columns`
        (`history`/`profile` -> column names), `pgstar_flag`, and
        `parse_failures`.
    """
    panels: dict[str, set[str]] = collections.defaultdict(set)
    grid_cells: set[str] = set()
    columns: dict[str, set[str]] = {"history": set(), "profile": set()}
    pgstar_flag = False
    failures = 0
    placed: set[str] = set()
    merged: dict[tuple[str, str, str | None], object] = {}
    for path in sorted(case_dir.glob("inlist*")):
        if not path.is_file():
            continue
        final, failed = _final_assignments(path)
        failures += int(failed)
        for (blk, name, sub), val in final.items():
            if name in ("pgstar_flag", "pgbinary_flag") and val is True:
                pgstar_flag = True
            if blk not in PLOT_BLOCKS:
                continue
            if _FLAG_RE.match(name) and sub is None and val is not True:
                continue
            merged[(blk, name, sub)] = val
    enabled_stems = {
        m["stem"].lower()
        for blk, name, sub in merged
        if sub is None and (m := _FLAG_RE.match(name))
    }
    for (_blk, name, sub), val in merged.items():
        match = _FLAG_RE.match(name)
        if match and sub is None:
            panels[match["stem"]].add(match["kind"])
            continue
        grid_match = _GRID_NAME_RE.match(name)
        if grid_match and sub is not None and isinstance(val, str):
            if grid_match["fam"] in enabled_stems and ":" not in sub:
                grid_cells.add(_NUMBER_RE.sub("<N>", val.strip()))
                placed.add(val.strip().lower())
    for (_blk, name, _sub), val in merged.items():
        fam = _column_family(name)
        if (
            fam is not None
            and isinstance(val, str)
            and name.endswith(_COLUMN_SUFFIXES)
            and val.strip()
        ):
            stem = re.match(r"^[a-z_]*?[a-z][1-9](?=_)|^[a-z]+(?=_)", name)
            key = stem[0] if stem else name
            if key in enabled_stems or key in placed:
                columns[fam].add(val.strip())
    return {
        "panels": {k: set(v) for k, v in panels.items()},
        "grid_cells": grid_cells,
        "columns": columns,
        "pgstar_flag": pgstar_flag,
        "parse_failures": failures,
    }


def _case_dirs(mesa_dir: pathlib.Path, suite: str) -> list[pathlib.Path]:
    """List case directories of one suite that hold `inlist*` files."""
    root = mesa_dir / suite / "test_suite"
    if not root.is_dir():
        return []
    return [
        d
        for d in sorted(root.iterdir())
        if d.is_dir() and any(d.glob("inlist*"))
    ]


def _panel_lookup(
    mesa_dir: pathlib.Path,
) -> dict[str, tuple[str, str]]:
    """Map lower-cased family (`grid<n>`) to `(status, builders)`."""
    report = pgstar_coverage.build_pgstar_coverage_report(mesa_dir)
    return {
        p.family.lower(): (p.status, p.spyres_builders) for p in report.panels
    }


def render(mesa_dir: pathlib.Path) -> str:
    """Render the inventory Markdown.

    Args:
        mesa_dir: Root of the unpacked MESA test inputs.

    Returns:
        Deterministic Markdown ending in a newline.
    """
    per_family: dict[str, dict[str, set[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )
    grid_cells: dict[str, set[str]] = collections.defaultdict(set)
    columns: dict[str, dict[str, set[str]]] = {
        "history": collections.defaultdict(set),
        "profile": collections.defaultdict(set),
    }
    totals: dict[str, int] = {}
    flagged: dict[str, int] = {}
    any_panel: dict[str, int] = {}
    failures = 0
    for suite in SUITES:
        cases = _case_dirs(mesa_dir, suite)
        totals[suite] = len(cases)
        flagged[suite] = 0
        any_panel[suite] = 0
        for case in cases:
            ident = f"{suite}/{case.name}"
            info = scan_case(case)
            failures += int(info["parse_failures"])  # type: ignore[call-overload]
            flagged[suite] += int(bool(info["pgstar_flag"]))
            panels = info["panels"]
            assert isinstance(panels, dict)
            any_panel[suite] += int(bool(panels))
            for stem, kinds in panels.items():
                fam = canonical_family(stem)
                per_family[fam][f"{suite}:any"].add(ident)
                for kind in kinds:
                    per_family[fam][f"{suite}:{kind}"].add(ident)
            cells = info["grid_cells"]
            assert isinstance(cells, set)
            for cell in cells:
                grid_cells[cell].add(ident)
            cols = info["columns"]
            assert isinstance(cols, dict)
            for kind, names in cols.items():
                for name in names:
                    columns[kind][name].add(ident)
    status = _panel_lookup(mesa_dir)

    lines = [
        "<!-- GENERATED BY `python scripts/audit/pgstar_inventory.py` "
        "(#173). DO NOT EDIT BY HAND. -->",
        "# MESA `26.4.1` Test-Suite `pgstar`/`pgbinary` Panel Inventory",
        "",
        "Generated mechanically from every `inlist*` file in each `star`, "
        "`binary`, and `astero` test-suite case of the bundled MESA `26.4.1` "
        "test inputs (`#173`). A panel counts for a case when its "
        "`<Panel>_win_flag` or `<Panel>_file_flag` is `.true.` in any of the "
        "case's inlists (last assignment wins within a file). `pgstar_flag` "
        "gates all windows upstream and is reported separately. The "
        "status column comes from `spyres.plotting.pgstar.coverage`.",
        "",
        "## Cases scanned",
        "",
        "| Suite | Cases | Cases enabling any panel | Cases setting "
        "`pgstar_flag`/`pgbinary_flag` `.true.` |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for suite in SUITES:
        lines.append(
            f"| {suite} | {totals[suite]} | {any_panel[suite]} | "
            f"{flagged[suite]} |"
        )
    lines += [
        "",
        f"Inlist files that failed to parse: {failures}.",
        "",
        "## Enabled panels by family",
        "",
        "Cases enabling the panel (window or file output), split by suite; "
        "`win`/`file` count cases enabling that output kind.",
        "",
        "| Family | Cases | star | binary | astero | win | file | "
        "Coverage status | Builders |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    def n_cases(fam: str, key: str) -> int:
        return len(per_family[fam].get(key, set()))

    def all_cases(fam: str) -> set[str]:
        out: set[str] = set()
        for suite in SUITES:
            out |= per_family[fam].get(f"{suite}:any", set())
        return out

    ordered = sorted(per_family, key=lambda f: (-len(all_cases(f)), f.lower()))
    for fam in ordered:
        win: set[str] = set()
        fil: set[str] = set()
        for suite in SUITES:
            win |= per_family[fam].get(f"{suite}:win", set())
            fil |= per_family[fam].get(f"{suite}:file", set())
        st, builders = status.get(fam.lower(), ("uncatalogued", "-"))
        lines.append(
            f"| `{fam}` | {len(all_cases(fam))} | "
            f"{n_cases(fam, 'star:any')} | {n_cases(fam, 'binary:any')} | "
            f"{n_cases(fam, 'astero:any')} | {len(win)} | {len(fil)} | "
            f"{st} | {', '.join(b.strip() for b in builders.split(','))}"
            " |"
        )
    lines += [
        "",
        "## Panels placed in enabled `Grid<N>` windows",
        "",
        "Cases whose enabled `Grid<N>` places the named panel in a cell.",
        "",
        "| Grid cell panel | Cases |",
        "| :--- | ---: |",
    ]
    for name, placed_in in sorted(
        grid_cells.items(), key=lambda kv: (-len(kv[1]), kv[0].lower())
    ):
        lines.append(f"| `{name}` | {len(placed_in)} |")
    for kind, title in (
        ("history", "History columns named by panel controls"),
        ("profile", "Profile columns named by panel controls"),
    ):
        lines += [
            "",
            f"## {title}",
            "",
            "Columns named in `History_Panels`, `History_Track`, "
            "`Text_Summary`, `Summary_History`, and similar axis controls "
            "(history), or `Profile_Panels` and `Summary_Profile` "
            "(profile), in any inlist of the case. Panels with fixed "
            "columns (`HR`, `TRho`, `Kipp`, `Abundance`, ...) are not "
            "listed here.",
            "",
            "| Column | Cases |",
            "| :--- | ---: |",
        ]
        for name, used_in in sorted(
            columns[kind].items(), key=lambda kv: (-len(kv[1]), kv[0])
        ):
            lines.append(f"| `{name}` | {len(used_in)} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesa-dir", default=None)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--write", action="store_true")
    ns = parser.parse_args(argv)
    text = render(fetch.resolve_mesa_test_inputs_dir(ns.mesa_dir))
    out = pathlib.Path(ns.out)
    if ns.check:
        if not out.is_file() or out.read_text(encoding="utf-8") != text:
            print(f"{out} is out of date", file=sys.stderr)
            return 1
        print("pgstar inventory OK")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
