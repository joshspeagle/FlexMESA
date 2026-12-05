# SPDX-License-Identifier: GPL-3.0-or-later
"""Physics table manifest, `.safetensors` memory-mapped loader, and converters.

Provides `SHA-256` checksum verification against `manifest.toml`, zero-copy
memory-mapped `.safetensors` loading, and ASCII-to-`.safetensors` converters for
MESA nuclear, abundance, and equation-of-state data tables (`isotopes.data`,
`lodders03.data`, and `helm_table.dat`).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spyres.data import cli, converters, fetch, loader, manifest, verify

__all__ = (
    "cli",
    "converters",
    "fetch",
    "loader",
    "manifest",
    "verify",
)

_SUBMODULES: frozenset[str] = frozenset(__all__)


def __getattr__(name: str) -> Any:
    """Lazily import ``spyres.data`` submodules on attribute access."""
    if name in _SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return the full ``spyres.data`` module surface."""
    return sorted(set(globals()) | set(__all__))
