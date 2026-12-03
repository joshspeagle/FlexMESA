# SPDX-License-Identifier: GPL-3.0-or-later
"""Golden baseline parsing and numerical comparison utilities for FlexMESA.

This subpackage provides parsers and numerical assertion helpers for MESA's
standalone `<pkg>/test/test_output` reference files (`1pe24.16` scientific
format with standard `E` or Fortran `D` exponents).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flexmesa.testing import mod_compare, phase_tap_compare

from flexmesa.testing import (
    case_manifest,
    case_report,
    dashboard,
    golden,
    harness_runner,
    history_compare,
    known_gaps_gate,
    module_hex_gate,
    port_manifest,
    trace_cli,
)

__all__: list[str] = [
    "case_manifest",
    "case_report",
    "dashboard",
    "golden",
    "harness_runner",
    "history_compare",
    "known_gaps_gate",
    "mod_compare",
    "module_hex_gate",
    "phase_tap_compare",
    "port_manifest",
    "trace_cli",
]


def __getattr__(name: str) -> Any:
    """Lazily expose CLI testing modules so ``-m`` avoids ``RuntimeWarning``."""
    if name in ("mod_compare", "phase_tap_compare"):
        return importlib.import_module(f"flexmesa.testing.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
