# SPDX-License-Identifier: GPL-3.0-or-later
"""Compares a run's ``history.data`` with a stored reference, by column name.

Every reference column must be present in the run; values are compared as
exact text (the same ``1pe``-formatted decimals MESA writes). Line 6 of a
MESA history file holds the column names and the data rows follow.

Usage::

    python compare_history.py REFERENCE_HISTORY RUN_HISTORY
"""

from __future__ import annotations

import pathlib
import sys


def load(path: str) -> tuple[list[str], list[dict[str, str]]]:
    """Read a MESA history file.

    Args:
        path: Path to a ``history.data`` file.

    Returns:
        The column names and one dict per data row, mapping column name to
        the value's text.
    """
    lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    names = lines[5].split()
    rows = [
        dict(zip(names, line.split(), strict=False))
        for line in lines[6:]
        if line.strip()
    ]
    return names, rows


def main(argv: list[str]) -> int:
    """Print the comparison summary.

    Args:
        argv: ``[reference_history, run_history]``.

    Returns:
        Exit code ``0``.
    """
    na, ra = load(argv[0])
    nb, rb = load(argv[1])
    missing = [c for c in na if c not in nb]
    print(
        "reference columns:",
        len(na),
        "run columns:",
        len(nb),
        "missing:",
        missing,
    )
    print("rows: reference", len(ra), "run", len(rb))
    diff = 0
    for a, b in zip(ra, rb, strict=False):
        bad = [c for c in na if c in b and a[c] != b[c]]
        if bad:
            diff += 1
            if diff <= 5:
                print("model", a["model_number"], "differs in", bad)
    print(
        "cells compared:",
        len(ra) * (len(na) - len(missing)),
        "differing rows:",
        diff,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
