# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI entry point and file-level wrapper for ``spyres diff mod``."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Sequence
from typing import NoReturn

from spyres.testing.compare.mod import diff as _mod_diff
from spyres.testing.compare.mod import parser as _mod_parser
from spyres.testing.compare.mod import report as _mod_report
from spyres.testing.compare.mod import types as _mod_types


def compare_files(
    path_a: pathlib.Path | str,
    path_b: pathlib.Path | str,
    *,
    allow_signed_zero: bool = False,
) -> tuple[str, _mod_types.ModComparison]:
    """Load, compare, and format a report for two ``.mod`` files on disk.

    Args:
        path_a: Path to the first ``.mod`` file.
        path_b: Path to the second ``.mod`` file.
        allow_signed_zero: Whether ``-0.0`` and ``+0.0`` should be waived
            in ``values_bit_identical`` (tracked in
            ``signed_zero_waived_total``).

    Returns:
        Tuple ``(report_text, comparison)``.

    Raises:
        OSError: If either input file cannot be read.
        UnicodeDecodeError: If either file is not valid UTF-8.
        ModParseError: If either file violates ``.mod`` syntax.
    """
    pa = pathlib.Path(path_a)
    pb = pathlib.Path(path_b)
    mod_a = _mod_parser.load_mod(pa)
    mod_b = _mod_parser.load_mod(pb)
    cmp = _mod_diff.compare_mods(
        mod_a,
        mod_b,
        allow_signed_zero=allow_signed_zero,
        path_a=str(pa),
        path_b=str(pb),
    )
    return _mod_report.format_report(cmp), cmp


class _ModArgParser(argparse.ArgumentParser):
    """ArgumentParser mapping CLI usage errors to exit code ``1``."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def build_parser(prog: str = "spyres diff mod") -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``spyres diff mod``."""
    parser = _ModArgParser(
        prog=prog,
        description=(
            "Compare two MESA or SPYRES ASCII .mod files at exact byte and "
            "IEEE-754 binary64 bit precision."
        ),
        epilog=(
            "Exit codes: 0 = byte-identical, 2 = differs (value, structural, "
            "or text), 1 = error (usage, missing file, parse, or I/O)."
        ),
    )
    parser.add_argument("a_mod", help="Path to the first .mod file.")
    parser.add_argument("b_mod", help="Path to the second .mod file.")
    parser.add_argument(
        "--json-out",
        default=None,
        metavar="PATH",
        help="Optional output path for machine-readable JSON comparison.",
    )
    parser.add_argument(
        "--allow-signed-zero",
        action="store_true",
        help=(
            "Treat +0.0 and -0.0 as equal in values_bit_identical (still "
            "counted in signed_zero_matches and flagged as a text diff)."
        ),
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    prog: str = "spyres diff mod",
) -> int:
    """Execute the ``mod_compare`` CLI entry point.

    Args:
        argv: Argument list excluding the program name (default
            ``sys.argv[1:]``).
        prog: Program label shown in ``--help`` and usage messages.

    Returns:
        ``0`` when ``byte_identical``, ``2`` when differences are detected
        (value, structural, or text-only), and ``1`` on invalid arguments,
        missing input, parse failure, or I/O error.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    ns = build_parser(prog=prog).parse_args(args)
    try:
        report, cmp = compare_files(
            ns.a_mod,
            ns.b_mod,
            allow_signed_zero=bool(ns.allow_signed_zero),
        )
    except (OSError, UnicodeDecodeError, _mod_types.ModParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if ns.json_out is not None:
        try:
            out_path = pathlib.Path(ns.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(
                    _mod_types.comparison_to_dict(cmp),
                    indent=2,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )
        except (OSError, ValueError) as exc:
            print(
                f"error writing JSON report to {ns.json_out}: {exc}",
                file=sys.stderr,
            )
            return 1

    sys.stdout.write(report)
    return 0 if cmp.byte_identical else 2


if __name__ == "__main__":
    raise SystemExit(main())
