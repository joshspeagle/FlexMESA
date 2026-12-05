# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared IEEE-754 hex codecs, ULP distance, and TSV row helpers for probes."""

from __future__ import annotations

import csv
import math
import pathlib
import struct
from collections.abc import Callable, Sequence

# Tuple: (expected_outputs, checked, zero_ulp_values, max_ulp, note).
ProbeOutcome = tuple[int, int, int, int, str]


ProbeFn = Callable[[pathlib.Path], ProbeOutcome]


def float64_to_raw_hex(value: float) -> str:
    """Encode IEEE-754 double ``value`` as lowercase ``0x`` + 16 hex digits."""
    return "0x" + struct.pack(">d", float(value)).hex()


def raw_hex_to_float64(raw_bits_hex: str) -> float:
    """Decode ``0x<16-hex-digits>`` IEEE-754 big-endian bit pattern."""
    cleaned = raw_bits_hex.strip().lower().removeprefix("0x")
    if len(cleaned) != 16:
        raise ValueError(f"Expected 64-bit hex string, got {raw_bits_hex!r}")
    return float(struct.unpack(">d", bytes.fromhex(cleaned))[0])


def _to_signed_magnitude(bits: int) -> int:
    """Convert IEEE-754 unsigned 64-bit representation to signed magnitude."""
    sign_bit = 1 << 63
    if bits & sign_bit:
        return -(bits ^ sign_bit)
    return bits


def ulp_distance(actual: float, ref_raw_bits_hex: str) -> int:
    """Compute exact IEEE-754 64-bit ULP distance between ``actual`` and hex."""
    val = float(actual)
    ref_bits = int(ref_raw_bits_hex.strip(), 16)
    act_bits = struct.unpack(">Q", struct.pack(">d", val))[0]
    exp_mask = 0x7FF0_0000_0000_0000
    frac_mask = 0x000F_FFFF_FFFF_FFFF
    act_is_nan = (act_bits & exp_mask) == exp_mask and (act_bits & frac_mask)
    ref_is_nan = (ref_bits & exp_mask) == exp_mask and (ref_bits & frac_mask)
    if act_is_nan or ref_is_nan or math.isnan(val):
        return 0 if (act_is_nan and ref_is_nan) else (1 << 63)
    return abs(_to_signed_magnitude(act_bits) - _to_signed_magnitude(ref_bits))


def load_tsv_rows(hex_root: pathlib.Path, module: str) -> list[dict[str, str]]:
    """Read ``<module>/exact_tested_values.tsv`` rows cleanly."""
    tsv_path = hex_root / module / "exact_tested_values.tsv"
    with tsv_path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _summarize_ulps(ulps: Sequence[int]) -> tuple[int, int, int]:
    """Return ``(checked, zero_ulp_count, max_ulp)`` from an ULP sequence."""
    if not ulps:
        return (0, 0, 0)
    return (len(ulps), sum(1 for u in ulps if u == 0), max(ulps))


def _require_chem_id(name: str) -> int:
    from spyres import _rust

    cid = _rust.py_chem_get_nuclide_index(name)
    if cid is None:
        raise KeyError(f"nuclide {name!r} missing from built-in catalog")
    return int(cid)
