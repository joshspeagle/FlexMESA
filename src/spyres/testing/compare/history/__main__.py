# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI entry point for ``python -m spyres.testing.compare.history``."""

from __future__ import annotations

import sys

from spyres.testing.compare.history import cli

if __name__ == "__main__":
    sys.exit(cli.main())
