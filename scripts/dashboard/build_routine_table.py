#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate or check the routine-level port table (#611).

Writes ``notes/audit/routine_table.md`` and ``notes/audit/routine_table.json``
from ``benchmarks/dashboard/routine_inventory.json`` and the ``routine_map``
entries of ``benchmarks/dashboard/port_manifest.toml``. With ``--check`` the
files are regenerated in memory and compared with the committed copies. No
MESA source is needed.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spyres.testing.inventory import (  # noqa: E402
    check_generated_outputs,
    routine_table,
)


def main(argv: list[str] | None = None) -> int:
    """Write or check the derived routine table files."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=pathlib.Path, default=REPO_ROOT)
    ap.add_argument("--check", action="store_true")
    ns = ap.parse_args(argv)
    root: pathlib.Path = ns.repo_root
    expected = routine_table.render_outputs(root)
    return check_generated_outputs(expected, repo_root=root, check=ns.check)


if __name__ == "__main__":
    raise SystemExit(main())
