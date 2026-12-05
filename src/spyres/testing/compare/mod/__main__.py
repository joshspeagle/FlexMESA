# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI entry point for ``python -m spyres.testing.compare.mod``."""

from __future__ import annotations

import sys

from spyres.testing.compare.mod import cli

if __name__ == "__main__":
    sys.exit(cli.main())
