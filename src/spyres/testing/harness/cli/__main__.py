# SPDX-License-Identifier: GPL-3.0-or-later
"""Module entry point for ``python -m spyres.testing.harness.cli``."""

from __future__ import annotations

from spyres.testing.harness.cli import trace

if __name__ == "__main__":
    raise SystemExit(trace.trace_main())
