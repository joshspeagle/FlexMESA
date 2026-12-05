# SPDX-License-Identifier: GPL-3.0-or-later
"""Top-level ``spyres`` command-line interface."""

from __future__ import annotations

import argparse
import sys
from typing import NoReturn


class _DiffArgParser(argparse.ArgumentParser):
    """ArgumentParser mapping usage errors on ``spyres diff`` to exit 1."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _diff_main(argv: list[str]) -> int:
    """Dispatch ``spyres diff`` bitwise comparison subcommands."""
    if argv and argv[0] == "mod":
        from spyres.testing.compare.mod import cli as mod_cli

        return mod_cli.main(argv[1:], prog="spyres diff mod")

    parser = _DiffArgParser(
        prog="spyres diff",
        description="Compare MESA and SPYRES outputs byte- or bit-for-bit.",
    )
    sub = parser.add_subparsers(dest="diff_command")
    sub.add_parser(
        "mod",
        help="Compare two ASCII .mod files at byte and binary64 precision.",
    )
    parser.parse_args(argv)
    parser.print_help(sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    """Dispatch top-level ``spyres`` CLI subcommands.

    Args:
        argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit status (``0`` on success).
    """
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "data":
        from spyres.data import cli as data_cli

        return data_cli.main(args_list[1:])
    if args_list and args_list[0] == "trace":
        from spyres.testing.harness.cli import trace as cli_trace

        return cli_trace.trace_main(args_list[1:])
    if args_list and args_list[0] == "harness":
        from spyres.testing.harness.cli import harness as cli_harness

        return cli_harness.harness_main(args_list[1:])
    if args_list and args_list[0] == "diff":
        return _diff_main(args_list[1:])
    if args_list and args_list[0] == "dashboard":
        from spyres.testing.dashboard import dashboard

        return dashboard.dashboard_main(args_list[1:])
    if args_list and args_list[0] == "plot":
        from spyres.plotting import cli as plot_cli

        return plot_cli.main(args_list[1:])

    parser = argparse.ArgumentParser(
        prog="spyres",
        description="SPYRES command-line utilities.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the installed SPYRES version and exit.",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser(
        "data",
        help="Download, verify, or inspect SPYRES physics & test bundles.",
    )
    sub.add_parser(
        "trace",
        help="Run a star, binary, or astero case and stream MESA history logs.",
    )
    sub.add_parser(
        "harness",
        help="Generate the 106-case reference table or run trajectory gates.",
    )
    sub.add_parser(
        "diff",
        help="Compare MESA and SPYRES outputs bit- or cell-for-cell.",
    )
    sub.add_parser(
        "dashboard",
        help="Generate or validate the MESA 26.4.1 progress dashboard.",
    )
    sub.add_parser(
        "plot",
        help="Render MESA 26.4.1 comparison and radial profile figures.",
    )
    parsed = parser.parse_args(args_list)
    if parsed.version:
        import spyres
        from spyres.data import fetch

        ref = fetch.load_upstream_reference()
        print(f"{spyres.__version__} (upstream: {ref.summary_line()})")
        return 0
    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
