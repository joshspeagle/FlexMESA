# SPDX-License-Identifier: GPL-3.0-or-later
"""Physics table manifest, `.safetensors` memory-mapped loader, and converters.

Provides `SHA-256` checksum verification against `manifest.toml`, zero-copy
memory-mapped `.safetensors` loading, and ASCII-to-`.safetensors` converters for
MESA nuclear, abundance, and equation-of-state data tables (`isotopes.data`,
`lodders03.data`, and `helm_table.dat`).
"""

from __future__ import annotations

from spyres.data import cli, converters, fetch, loader, manifest, verify

__all__ = (
    "cli",
    "converters",
    "fetch",
    "loader",
    "manifest",
    "verify",
)
