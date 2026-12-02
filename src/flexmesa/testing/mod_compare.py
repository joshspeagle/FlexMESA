# SPDX-License-Identifier: GPL-3.0-or-later
"""Bit-for-bit and byte-level comparator for MESA and FlexMESA ``.mod`` files.

Promotes and hardens the cell-by-cell ``modcmp`` comparison utility into
``flexmesa.testing``:

* Distinguishes exact file **byte equality** (``byte_identical``) from
  **IEEE-754 binary64 value/structure equality** (``values_bit_identical``),
  reporting formatting-only and metadata differences in ``text_differences``
  (including ``file_type`` description text, standalone and inline ``!``
  comments, header key ordering, quoting style, ``D`` vs ``E`` exponents,
  ``3.77D+02`` vs ``377`` spelling, whitespace, and line endings).
* Extracts and compares MESA's computed scalar values inside inline ``!``
  comments on ``xmstar``, ``R_center``, and ``L_center`` header lines
  (``star/private/write_model.f90:131-149``).
* Parses ``file_type`` bitfields (``star/private/read_model.f90:27-43``),
  multi-pair scalar header lines (``write_model.f90:170-174``), duplicate
  header keys, arbitrary zone column orderings without assuming a leading
  ``lnd`` column, structural zone mismatches (such as deleted cells or rows
  leaving ``n_shells`` unchanged), and structured ``previous model`` blocks.
* Exit codes follow CLI convention: ``0`` when ``byte_identical``, ``2`` when
  differences are detected (value, structural, or text-only), and ``1`` on
  usage, missing-input, parse, or I/O errors.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import re
import struct
import sys
from collections.abc import Sequence
from typing import Any, Literal, NoReturn

import numpy as np
import numpy.typing as npt

ScalarKind = Literal["int", "float", "str"]

SIGN_BIT: int = 1 << 63
EXP_MASK: int = 0x7FF0_0000_0000_0000
FRAC_MASK: int = 0x000F_FFFF_FFFF_FFFF
_MAX_TEXT_DIFF_EXAMPLES: int = 25

# Bit positions defined in ``star/private/read_model.f90:27-43``.
FILE_TYPE_BITS: dict[int, str] = {
    0: "zams_file",
    1: "lnPgas",
    2: "previous_model",
    3: "v",
    4: "omega",
    5: "mlt_vc",
    6: "RSP2",
    7: "alpha_RTI",
    9: "u",
    10: "D_omega",
    11: "am_nu_rot",
    12: "j_rot",
    15: "RSP",
    16: "no_L_basic_variable",
}

# Named derived scalars written in inline ``!`` comments by ``write_model.f90``.
_MESA_COMMENT_VALUE_NAMES: dict[str, tuple[str, ...]] = {
    "xmstar": ("core_mass_msun", "core_mass_grams"),
    "R_center": ("r_rsun", "avg_core_density"),
    "L_center": ("l_lsun", "avg_core_eps"),
}

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(
    r"^[+-]?(?:\d+\.(?:\d*)?|\.\d+)(?:[DdEe]?[+-]?\d+)?$"
    r"|^[+-]?\d+[DdEe][+-]?\d+$"
    r"|^[+-]?\d+[+-]\d+$"
)
_BARE_EXP_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d+)$")
_NONFINITE_FLOAT_TOKENS: frozenset[str] = frozenset(
    {
        "nan",
        "+nan",
        "-nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
    }
)


class ModParseError(ValueError):
    """Parse error for invalid or malformed MESA ``.mod`` files."""


@dataclasses.dataclass(frozen=True, slots=True)
class ModScalar:
    """Typed scalar value parsed from a ``.mod`` header or ``previous`` block.

    Attributes:
        kind: Value category (``"int"``, ``"float"``, or ``"str"``).
        raw: Raw trimmed string token (quotes removed for string literals).
        int_val: Parsed integer value when ``kind == "int"``.
        float_val: Parsed IEEE-754 double when ``kind == "float"`` (in the
            header field's own units, such as ``Msun``, ``yr``, ``s``, ``g``,
            or ``cm``).
        bits: Unsigned 64-bit IEEE-754 representation when ``kind == "float"``.
        str_val: String content when ``kind == "str"``.
        quoted: Whether the original token was quoted in the source file.
        quote_char: Enclosing quote character (``"'"`` or ``'"'``) if quoted.
    """

    kind: ScalarKind
    raw: str
    int_val: int | None = None
    float_val: float | None = None
    bits: int | None = None
    str_val: str | None = None
    quoted: bool = False
    quote_char: str | None = None

    @property
    def raw_token(self) -> str:
        """Exact lexical token text including enclosing quotes if present."""
        if self.quoted and self.quote_char is not None:
            return f"{self.quote_char}{self.raw}{self.quote_char}"
        return self.raw


@dataclasses.dataclass(frozen=True, slots=True)
class ZoneTable:
    """Per-zone arrays parsed from a ``.mod`` table section.

    Attributes:
        columns: Ordered zone column names (for example ``("lnd", "lnT",
            "lnR", "L", "dq", "h1", ...)``).
        nz: Number of parsed zone rows stored in each column array.
        bits: Mapping from column name to 1D ``uint64`` array of shape
            ``(nz,)`` storing exact IEEE-754 binary64 bit patterns.
        values: Mapping from column name to 1D ``float64`` array of shape
            ``(nz,)`` in the file's native units (typically CGS).
        raw_tokens: Mapping from column name to raw trimmed cell strings of
            length ``nz`` (``"<missing>"`` when a truncated row lacks cells).
        declared_nz: Header ``n_shells`` value if present, else ``None``.
        zone_indices: Parsed 1-based leading zone indices for each row.
        structural_issues: Structural anomalies encountered while reading the
            table (for example ``nz != declared_nz``, gaps in zone numbering,
            or rows with fewer/more values than ``len(columns)``).
    """

    columns: tuple[str, ...]
    nz: int
    bits: dict[str, npt.NDArray[np.uint64]]
    values: dict[str, npt.NDArray[np.float64]]
    raw_tokens: dict[str, tuple[str, ...]] = dataclasses.field(
        default_factory=dict
    )
    declared_nz: int | None = None
    zone_indices: tuple[int, ...] = ()
    structural_issues: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class PreviousModel:
    """Structured ``previous model`` block (``write_model.f90:218-231``).

    Attributes:
        properties: Scalar key-value pairs inside ``previous model`` (such as
            ``previous n_shells``, ``previous mass (grams)``,
            ``timestep (seconds)``, ``dt_next (seconds)``).
        property_order: Ordered list of scalar keys as encountered.
        duplicate_keys: Any repeated property keys within ``previous model``.
        comment_properties: Numeric scalars parsed from inline ``!`` comments
            inside ``previous model``.
        inline_comments: Mapping from property key to inline ``!`` comment text.
        comment_lines: Standalone ``!`` comment lines inside the block.
        zones: Optional prior-step zone table present in archived models, or
            ``None`` when only scalar properties are stored.
        trailing_lines: Any unparsed non-blank, non-comment lines following the
            ``previous model`` section.
    """

    properties: dict[str, ModScalar]
    property_order: tuple[str, ...] = ()
    duplicate_keys: tuple[str, ...] = ()
    comment_properties: dict[str, ModScalar] = dataclasses.field(
        default_factory=dict
    )
    inline_comments: dict[str, str] = dataclasses.field(default_factory=dict)
    comment_lines: tuple[str, ...] = ()
    zones: ZoneTable | None = None
    trailing_lines: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class ModFile:
    """Complete structured representation of a MESA ASCII ``.mod`` file.

    Attributes:
        comments: Leading ``!`` comment lines stripped of ``!`` for inspection.
        comment_lines: All standalone ``!`` comment lines in the main section
            before ``previous model``.
        file_type: Integer bitmask header (``read_model.f90:27-43``).
        file_type_description: Trailing description text on the ``file_type``
            line.
        properties: Scalar key-value properties preceding the zone table.
        property_order: Ordered scalar keys as encountered in the header.
        duplicate_keys: Any scalar keys appearing more than once in the header.
        comment_properties: Numeric scalars extracted from inline ``!``
            comments (such as ``xmstar`` core mass, ``R_center`` core radius /
            density, and ``L_center`` core luminosity / eps).
        inline_comments: Mapping from header key to raw inline ``!`` text.
        zones: Primary stellar structure and composition zone table.
        previous: Parsed ``previous model`` block if present, else ``None``.
        trailing_lines: Non-blank, non-comment lines outside ``previous``.
        raw_bytes: Exact raw bytes of the file (or UTF-8 encoding in memory).
        raw_lines: Lines from ``splitlines()`` before comment stripping.
        line_ending_style: Line ending signature (``"LF"``, ``"CRLF"``,
            ``"mixed"``, or ``"none"``).
    """

    comments: tuple[str, ...]
    file_type: int
    file_type_description: str
    properties: dict[str, ModScalar]
    zones: ZoneTable
    previous: PreviousModel | None = None
    trailing_lines: tuple[str, ...] = ()
    comment_lines: tuple[str, ...] = ()
    property_order: tuple[str, ...] = ()
    duplicate_keys: tuple[str, ...] = ()
    comment_properties: dict[str, ModScalar] = dataclasses.field(
        default_factory=dict
    )
    inline_comments: dict[str, str] = dataclasses.field(default_factory=dict)
    raw_bytes: bytes = b""
    raw_lines: tuple[str, ...] = ()
    line_ending_style: str = "LF"


@dataclasses.dataclass(frozen=True, slots=True)
class ScalarDiff:
    """Single differing scalar property between two ``.mod`` sections."""

    key: str
    a: ModScalar
    b: ModScalar
    ulps: int | None
    abs_diff: float | None
    rel_diff: float | None
    signed_zero_only: bool


@dataclasses.dataclass(frozen=True, slots=True)
class HeaderDiff:
    """Comparison summary for two scalar property dictionaries."""

    only_in_a: tuple[str, ...]
    only_in_b: tuple[str, ...]
    value_diffs: tuple[ScalarDiff, ...]
    signed_zero_matches: int
    duplicate_keys_a: tuple[str, ...] = ()
    duplicate_keys_b: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class ColumnDiffSummary:
    """Per-column cell difference summary across common zones.

    Attributes:
        section: Section label (``"main"`` or ``"previous"``).
        column: Column name in both tables.
        n_diff: Number of differing cells over ``1..min(nz_a, nz_b)``.
        signed_zero_matches: Cells differing only in ``+0.0`` vs ``-0.0`` sign
            bit that were waived when ``allow_signed_zero=True``.
        first_zone: Earliest 1-based zone index where this column differs.
        first_a: Value in file A at ``first_zone`` (file units).
        first_b: Value in file B at ``first_zone`` (file units).
        first_bits_a: IEEE-754 uint64 bits of ``first_a``.
        first_bits_b: IEEE-754 uint64 bits of ``first_b``.
        first_ulps: Signed-magnitude ULP distance at ``first_zone``, or
            ``None`` when either value is ``NaN``.
        max_ulps: Maximum ULP distance among non-``NaN`` differing cells, or
            ``None`` if all diffs involve ``NaN``.
        max_abs_diff: Maximum finite absolute difference, or ``None``.
        max_rel_diff: Maximum finite relative difference
            ``|a - b| / max(|a|, 1e-300)``, or ``None``.
        has_nan: True if any differing cell involves ``NaN``.
    """

    section: str
    column: str
    n_diff: int
    signed_zero_matches: int
    first_zone: int
    first_a: float
    first_b: float
    first_bits_a: int
    first_bits_b: int
    first_ulps: int | None
    max_ulps: int | None
    max_abs_diff: float | None
    max_rel_diff: float | None
    has_nan: bool


@dataclasses.dataclass(frozen=True, slots=True)
class FirstZoneCellDiff:
    """Earliest cell diff in row-major ``(zone, column_order_a)`` order."""

    section: str
    zone: int
    column: str
    a: float
    b: float
    bits_a: int
    bits_b: int
    ulps: int | None
    abs_diff: float | None
    rel_diff: float | None


@dataclasses.dataclass(frozen=True, slots=True)
class ZoneTableDiff:
    """Comparison summary between two ``ZoneTable`` structures."""

    nz_a: int
    nz_b: int
    columns_a: tuple[str, ...]
    columns_b: tuple[str, ...]
    columns_order_equal: bool
    columns_only_in_a: tuple[str, ...]
    columns_only_in_b: tuple[str, ...]
    common_columns_checked: int
    identical_columns: int
    signed_zero_matches: int
    first_diff: FirstZoneCellDiff | None
    column_diffs: tuple[ColumnDiffSummary, ...]
    zone_indices_equal: bool = True
    structural_issues_a: tuple[str, ...] = ()
    structural_issues_b: tuple[str, ...] = ()
    has_structural_diff: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class PreviousModelDiff:
    """Comparison summary for optional ``previous model`` blocks."""

    present_a: bool
    present_b: bool
    has_zones_a: bool
    has_zones_b: bool
    header_diff: HeaderDiff
    comment_header_diff: HeaderDiff
    zones_diff: ZoneTableDiff | None
    trailing_a: tuple[str, ...]
    trailing_b: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class TextDiffEntry:
    """Single formatting, metadata, or raw-text discrepancy entry."""

    kind: str
    location: str
    text_a: str
    text_b: str


@dataclasses.dataclass(frozen=True, slots=True)
class TextDiffSummary:
    """Summary of byte-level, formatting, comment, and ordering diffs."""

    byte_identical: bool
    raw_bytes_a: int
    raw_bytes_b: int
    line_endings_a: str
    line_endings_b: str
    first_byte_diff_offset: int | None
    file_type_description_differs: bool
    file_type_desc_a: str
    file_type_desc_b: str
    comments_differ: bool
    inline_comments_differ: bool
    header_order_differs: bool
    header_order_a: tuple[str, ...]
    header_order_b: tuple[str, ...]
    previous_header_order_differs: bool
    zone_format_diff_count: int
    previous_zone_format_diff_count: int
    raw_diff_line_count: int
    entries: tuple[TextDiffEntry, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ModComparison:
    """Byte-level and binary64 bitwise comparison between two ``.mod`` files."""

    path_a: str | None
    path_b: str | None
    file_type_a: int
    file_type_b: int
    file_type_flag_diffs: tuple[str, ...]
    header_diff: HeaderDiff
    comment_header_diff: HeaderDiff
    zones_diff: ZoneTableDiff
    previous_diff: PreviousModelDiff
    trailing_a: tuple[str, ...]
    trailing_b: tuple[str, ...]
    allow_signed_zero: bool
    byte_identical: bool
    values_bit_identical: bool
    text_differences: TextDiffSummary
    signed_zero_waived_total: int


def _is_nan_bits(bits: int) -> bool:
    return (bits & EXP_MASK) == EXP_MASK and (bits & FRAC_MASK) != 0


def _is_signed_zero_pair(bits_a: int, bits_b: int) -> bool:
    return (bits_a ^ bits_b) == SIGN_BIT and (bits_a & ~SIGN_BIT) == 0


def bits_to_float(bits: int) -> float:
    """Convert an unsigned 64-bit integer to an IEEE-754 ``float64``."""
    return float(struct.unpack("<d", struct.pack("<Q", bits))[0])


def float_to_bits(value: float) -> int:
    """Convert a Python ``float`` to its IEEE-754 ``binary64`` bit pattern."""
    return int(struct.unpack("<Q", struct.pack("<d", value))[0])


def _bits_ordered_key(bits: int) -> int:
    """Map binary64 bits to a sign-magnitude-ordered integer."""
    mag = bits & (SIGN_BIT - 1)
    return mag if (bits & SIGN_BIT) == 0 else -mag - 1


def ulp_distance(bits_a: int, bits_b: int) -> int | None:
    """Return signed-magnitude ULP distance between two IEEE-754 bit patterns.

    Uses the same signed-magnitude ordering as ``crates/flexmesa-replay``
    (``compare.rs:12-30``): ``+0.0`` and ``-0.0`` are 1 ULP apart, while
    identical bit patterns return ``0`` and asymmetric ``NaN`` pairs return
    ``None``.

    Args:
        bits_a: Unsigned 64-bit IEEE-754 representation of the first value.
        bits_b: Unsigned 64-bit IEEE-754 representation of the second value.

    Returns:
        Non-negative integer ULP distance, or ``None`` if one or both inputs are
        non-identical ``NaN`` patterns.
    """
    if bits_a == bits_b:
        return 0
    if _is_nan_bits(bits_a) or _is_nan_bits(bits_b):
        return None
    return abs(_bits_ordered_key(bits_a) - _bits_ordered_key(bits_b))


def decode_file_type_bits(file_type: int) -> tuple[str, ...]:
    """Decode a MESA ``.mod`` ``file_type`` bitmask into named flag labels.

    Args:
        file_type: Integer bitmask from the header line of a ``.mod`` file
            (``star/private/read_model.f90:27-43``).

    Returns:
        Ordered tuple of active flag names (with unknown bits formatted as
        ``"bit_<k>"``).
    """
    if file_type < 0:
        return (f"negative({file_type})",)
    flags: list[str] = []
    remaining = file_type
    bit = 0
    while remaining > 0:
        if remaining & 1:
            flags.append(FILE_TYPE_BITS.get(bit, f"bit_{bit}"))
        remaining >>= 1
        bit += 1
    return tuple(flags)


def _normalize_float_token(token: str) -> str:
    s = token.strip()
    lower = s.lower()
    if lower in _NONFINITE_FLOAT_TOKENS:
        return lower
    if not _FLOAT_RE.match(s):
        raise ModParseError(f"Invalid floating-point token {token!r}.")
    s = s.replace("D", "e").replace("d", "e")
    if "e" not in s and "E" not in s:
        bare = _BARE_EXP_RE.match(s)
        if bare is not None:
            s = f"{bare.group(1)}e{bare.group(2)}"
    return s


def parse_fortran_mod_float(token: str) -> tuple[float, int]:
    """Parse a Fortran or IEEE-754 float literal into ``(value, uint64_bits)``.

    Supports ``D``/``E`` exponents, Fortran missing-``E`` exponents such as
    ``-1.5-102``, ``-0.0``, ``NaN``, and ``Inf``.

    Args:
        token: Scalar numeric token from a MESA ``.mod`` file.

    Returns:
        Tuple ``(value, bits)`` where ``value`` is the binary64 ``float`` and
        ``bits`` is its unsigned 64-bit IEEE-754 integer pattern.

    Raises:
        ModParseError: If ``token`` is not a valid floating-point token.
    """
    normalized = _normalize_float_token(token)
    try:
        val = float(normalized)
    except ValueError as exc:
        raise ModParseError(
            f"Cannot parse floating-point token {token!r}."
        ) from exc
    return val, float_to_bits(val)


def _is_numeric_token(token: str) -> bool:
    stripped = token.strip()
    if _INT_RE.match(stripped) is not None:
        return True
    if stripped.lower() in _NONFINITE_FLOAT_TOKENS:
        return True
    return _FLOAT_RE.match(stripped) is not None


def _parse_scalar(
    token: str,
    *,
    quoted: bool = False,
    quote_char: str | None = None,
) -> ModScalar:
    if quoted:
        return ModScalar(
            kind="str",
            raw=token,
            str_val=token,
            quoted=True,
            quote_char=quote_char,
        )
    stripped = token.strip()
    if _INT_RE.match(stripped) is not None:
        return ModScalar(kind="int", raw=stripped, int_val=int(stripped))
    if (
        stripped.lower() in _NONFINITE_FLOAT_TOKENS
        or _FLOAT_RE.match(stripped) is not None
    ):
        val, bits = parse_fortran_mod_float(stripped)
        return ModScalar(kind="float", raw=stripped, float_val=val, bits=bits)
    return ModScalar(kind="str", raw=stripped, str_val=stripped)


def _split_inline_comment(line: str) -> tuple[str, str | None]:
    """Split ``line`` at the first unquoted ``!`` into ``(code, comment)``."""
    in_quote: str | None = None
    for idx, ch in enumerate(line):
        if ch in ("'", '"'):
            if in_quote == ch:
                in_quote = None
            elif in_quote is None:
                in_quote = ch
        elif ch == "!" and in_quote is None:
            return line[:idx], line[idx + 1 :]
    return line, None


def _extract_comment_scalars(
    anchor_key: str,
    comment_text: str,
) -> dict[str, ModScalar]:
    """Extract trailing numeric values from inline ``!`` comments.

    Parses computed fields emitted by ``write_model.f90:131-149`` on
    ``xmstar`` (``core_mass_msun``, ``core_mass_grams``), ``R_center``
    (``r_rsun``, ``avg_core_density``), and ``L_center`` (``l_lsun``,
    ``avg_core_eps``), plus any trailing numeric tokens on other property
    lines.
    """
    tokens = comment_text.strip().split()
    trailing: list[str] = []
    for tok in reversed(tokens):
        if _is_numeric_token(tok):
            trailing.append(tok)
        else:
            break
    trailing.reverse()
    if not trailing:
        return {}

    names = _MESA_COMMENT_VALUE_NAMES.get(anchor_key)
    extracted: dict[str, ModScalar] = {}
    if names is not None and len(trailing) == len(names):
        for suffix, tok in zip(names, trailing, strict=True):
            extracted[f"{anchor_key}!{suffix}"] = _parse_scalar(tok)
    else:
        for idx, tok in enumerate(trailing, start=1):
            extracted[f"{anchor_key}!comment_{idx}"] = _parse_scalar(tok)
    return extracted


def _tokenize_header_code(
    code: str, raw_line: str, line_no: int
) -> list[tuple[str, bool, str | None]]:
    """Tokenize comment-stripped header text into ``(token, quoted, qchar)``."""
    cleaned = code.strip()
    if not cleaned:
        return []
    tokens: list[tuple[str, bool, str | None]] = []
    idx = 0
    n = len(cleaned)
    while idx < n:
        while idx < n and cleaned[idx].isspace():
            idx += 1
        if idx >= n:
            break
        ch = cleaned[idx]
        if ch in ("'", '"'):
            quote = ch
            idx += 1
            start = idx
            while idx < n and cleaned[idx] != quote:
                idx += 1
            if idx >= n:
                raise ModParseError(
                    f"Line {line_no}: unclosed quoted literal {raw_line!r}."
                )
            tokens.append((cleaned[start:idx], True, quote))
            idx += 1
        else:
            start = idx
            while idx < n and not cleaned[idx].isspace():
                idx += 1
            tokens.append((cleaned[start:idx], False, None))
    return tokens


def _next_nonempty_line_index(lines: Sequence[str], start: int) -> int | None:
    idx = start
    while idx < len(lines):
        code, _ = _split_inline_comment(lines[idx])
        if code.strip():
            return idx
        idx += 1
    return None


def _is_column_header_candidate(
    tokens: Sequence[tuple[str, bool, str | None]],
    next_line: str | None,
    *,
    had_blank_since_props: bool,
) -> bool:
    if not tokens:
        return False
    if any(was_quoted for _, was_quoted, _ in tokens):
        return False
    raw_tokens = [tok for tok, _, _ in tokens]
    if raw_tokens == ["previous", "model"] or raw_tokens == ["previous"]:
        return False
    if any(_is_numeric_token(tok) for tok in raw_tokens):
        return False

    if next_line is not None:
        nxt_code, _ = _split_inline_comment(next_line)
        nxt_tokens = nxt_code.strip().split()
        if (
            nxt_tokens
            and _INT_RE.match(nxt_tokens[0]) is not None
            and all(_is_numeric_token(tok) for tok in nxt_tokens[1:])
        ):
            return True
        if nxt_tokens == ["previous", "model"] and had_blank_since_props:
            return bool(raw_tokens)

    if next_line is None and had_blank_since_props:
        return bool(raw_tokens)
    return False


def _is_previous_header_line(line: str) -> bool:
    code, _ = _split_inline_comment(line)
    return code.strip() in ("previous model", "previous")


def _record_scalar_entry(
    key: str,
    scalar: ModScalar,
    properties: dict[str, ModScalar],
    order: list[str],
    duplicates: list[str],
) -> None:
    if key in properties:
        if key not in duplicates:
            duplicates.append(key)
    else:
        order.append(key)
    properties[key] = scalar


def _parse_zone_table(
    lines: Sequence[str],
    start_idx: int,
    columns: Sequence[str],
    expected_nz: int | None,
    *,
    section_label: str,
) -> tuple[ZoneTable, int]:
    """Parse consecutive integer-indexed zone rows for a column header list."""
    if not columns:
        raise ModParseError(f"{section_label}: empty column header list.")
    seen: set[str] = set()
    for col in columns:
        if col in seen:
            raise ModParseError(
                f"{section_label}: duplicate column name {col!r}."
            )
        seen.add(col)

    ncols = len(columns)
    row_bits: list[list[int]] = [[] for _ in range(ncols)]
    row_vals: list[list[float]] = [[] for _ in range(ncols)]
    row_raws: list[list[str]] = [[] for _ in range(ncols)]
    zone_indices: list[int] = []
    structural_issues: list[str] = []
    idx = start_idx

    while idx < len(lines):
        raw_line = lines[idx]
        code, _ = _split_inline_comment(raw_line)
        stripped = code.strip()
        if not stripped:
            if expected_nz is None or len(zone_indices) >= expected_nz:
                break
            idx += 1
            continue
        if _is_previous_header_line(raw_line):
            break

        parts = stripped.split()
        if _INT_RE.match(parts[0]) is None:
            if expected_nz is None or len(zone_indices) >= expected_nz:
                break
            raise ModParseError(
                f"{section_label}: expected zone {len(zone_indices) + 1} at "
                f"line {idx + 1}, got {raw_line!r}."
            )

        if (
            expected_nz is not None
            and len(zone_indices) >= expected_nz
            and not all(_is_numeric_token(tok) for tok in parts[1:])
        ):
            break

        row_zone = int(parts[0])
        expected_zone = len(zone_indices) + 1
        if row_zone != expected_zone:
            structural_issues.append(
                f"{section_label}: expected zone index {expected_zone} at "
                f"line {idx + 1}, got {row_zone}."
            )
        if row_zone < 1:
            structural_issues.append(
                f"{section_label}: non-positive zone index {row_zone} at line "
                f"{idx + 1}."
            )

        nvals = len(parts) - 1
        if nvals != ncols:
            structural_issues.append(
                f"{section_label}: zone {row_zone} at line {idx + 1} has "
                f"{nvals} values, expected {ncols}."
            )

        for tok in parts[1:]:
            if not _is_numeric_token(tok):
                raise ModParseError(
                    f"{section_label}: invalid numeric token {tok!r} at zone "
                    f"{row_zone} line {idx + 1}."
                )

        for col_idx in range(ncols):
            if col_idx < nvals:
                tok = parts[1 + col_idx]
                val, bits = parse_fortran_mod_float(tok)
                row_vals[col_idx].append(val)
                row_bits[col_idx].append(bits)
                row_raws[col_idx].append(tok)
            else:
                row_vals[col_idx].append(math.nan)
                row_bits[col_idx].append(0)
                row_raws[col_idx].append("<missing>")

        zone_indices.append(row_zone)
        idx += 1

    zone_count = len(zone_indices)
    if expected_nz is not None and zone_count != expected_nz:
        structural_issues.append(
            f"{section_label}: declared n_shells={expected_nz}, but parsed "
            f"{zone_count} zone rows."
        )

    bits_by_col: dict[str, npt.NDArray[np.uint64]] = {}
    vals_by_col: dict[str, npt.NDArray[np.float64]] = {}
    raws_by_col: dict[str, tuple[str, ...]] = {}
    for col_idx, col_name in enumerate(columns):
        bits_by_col[col_name] = np.array(row_bits[col_idx], dtype=np.uint64)
        vals_by_col[col_name] = np.array(row_vals[col_idx], dtype=np.float64)
        raws_by_col[col_name] = tuple(row_raws[col_idx])

    return (
        ZoneTable(
            columns=tuple(columns),
            nz=zone_count,
            bits=bits_by_col,
            values=vals_by_col,
            raw_tokens=raws_by_col,
            declared_nz=expected_nz,
            zone_indices=tuple(zone_indices),
            structural_issues=tuple(structural_issues),
        ),
        idx,
    )


def _record_line_comment_metadata(
    anchor_key: str,
    comment_text: str | None,
    inline_comments: dict[str, str],
    comment_props: dict[str, ModScalar],
    comment_dups: list[str],
) -> None:
    if comment_text is None:
        return
    cleaned = comment_text.strip()
    inline_comments[anchor_key] = cleaned
    for ckey, cval in _extract_comment_scalars(anchor_key, cleaned).items():
        if ckey in comment_props and ckey not in comment_dups:
            comment_dups.append(ckey)
        comment_props[ckey] = cval


def _parse_previous_model(
    lines: Sequence[str], start_idx: int
) -> PreviousModel:
    """Parse a structured ``previous model`` block and optional zone table."""
    properties: dict[str, ModScalar] = {}
    prop_order: list[str] = []
    dup_keys: list[str] = []
    comment_props: dict[str, ModScalar] = {}
    comment_dups: list[str] = []
    inline_comments: dict[str, str] = {}
    comment_lines: list[str] = []
    prev_zones: ZoneTable | None = None
    trailing: list[str] = []
    idx = start_idx
    had_blank_since_props = False
    in_trailing = False

    while idx < len(lines):
        raw_line = lines[idx]
        if raw_line.lstrip().startswith("!"):
            comment_lines.append(raw_line.strip())
            idx += 1
            continue
        code, bang = _split_inline_comment(raw_line)
        stripped = code.strip()
        if not stripped:
            if properties:
                had_blank_since_props = True
            idx += 1
            continue

        if not in_trailing and prev_zones is None:
            tokens = _tokenize_header_code(code, raw_line, idx + 1)
            nxt_idx = _next_nonempty_line_index(lines, idx + 1)
            nxt_line = lines[nxt_idx] if nxt_idx is not None else None
            if _is_column_header_candidate(
                tokens, nxt_line, had_blank_since_props=had_blank_since_props
            ):
                cols = [tok for tok, _, _ in tokens]
                prev_nshells = properties.get("previous n_shells")
                expected_nz = (
                    prev_nshells.int_val
                    if prev_nshells is not None and prev_nshells.kind == "int"
                    else None
                )
                prev_zones, idx = _parse_zone_table(
                    lines,
                    idx + 1,
                    cols,
                    expected_nz,
                    section_label="previous model",
                )
                in_trailing = True
                continue

            if len(tokens) < 2:
                raise ModParseError(
                    f"previous model line {idx + 1}: expected key-value pair, "
                    f"got {raw_line!r}."
                )
            key = " ".join(tok for tok, _, _ in tokens[:-1])
            val_tok, val_quoted, val_qchar = tokens[-1]
            scalar = _parse_scalar(
                val_tok, quoted=val_quoted, quote_char=val_qchar
            )
            _record_scalar_entry(key, scalar, properties, prop_order, dup_keys)
            _record_line_comment_metadata(
                key, bang, inline_comments, comment_props, comment_dups
            )
            had_blank_since_props = False
            idx += 1
            continue

        trailing.append(stripped)
        idx += 1

    all_dups = tuple(dup_keys + [k for k in comment_dups if k not in dup_keys])
    return PreviousModel(
        properties=properties,
        property_order=tuple(prop_order),
        duplicate_keys=all_dups,
        comment_properties=comment_props,
        inline_comments=inline_comments,
        comment_lines=tuple(comment_lines),
        zones=prev_zones,
        trailing_lines=tuple(trailing),
    )


def _detect_line_ending_style(raw_bytes: bytes) -> str:
    has_crlf = b"\r\n" in raw_bytes
    stripped = raw_bytes.replace(b"\r\n", b"")
    has_lf = b"\n" in stripped
    if has_crlf and has_lf:
        return "mixed"
    if has_crlf:
        return "CRLF"
    if has_lf:
        return "LF"
    return "none"


def parse_mod(text: str, *, raw_bytes: bytes | None = None) -> ModFile:
    """Parse a MESA or FlexMESA ASCII ``.mod`` file into structured sections.

    Mirrors ``star/private/read_model.f90:240-518`` without assuming a leading
    ``lnd`` column name, preserves formatting/comment metadata for byte-exact
    checks, parses computed scalars inside ``!`` comments on ``xmstar``,
    ``R_center``, and ``L_center`` lines (``write_model.f90:131-149``), handles
    multi-pair property lines, detects duplicate header keys, captures
    structural zone anomalies as data rather than fatal parse errors, and
    separates ``previous model`` metadata from trailing lines.

    Args:
        text: Full UTF-8 contents of a ``.mod`` file.
        raw_bytes: Optional raw byte buffer read from disk (defaults to UTF-8
            encoding of ``text``).

    Returns:
        Structured :class:`ModFile`.

    Raises:
        ModParseError: If the file lacks a valid ``file_type`` header, lacks
            a zone column header, has unclosed quotes or unparseable float
            tokens, or has negative ``n_shells``.
    """
    payload_bytes = text.encode("utf-8") if raw_bytes is None else raw_bytes
    lines = text.splitlines()
    leading_comments: list[str] = []
    all_comments: list[str] = []
    idx = 0
    while idx < len(lines):
        raw = lines[idx].strip()
        if not raw:
            idx += 1
            continue
        if raw.startswith("!"):
            leading_comments.append(raw.lstrip("!").strip())
            all_comments.append(raw)
            idx += 1
            continue
        break

    if idx >= len(lines):
        raise ModParseError("Empty .mod file: missing file_type header.")

    ft_line = lines[idx].strip()
    ft_parts = ft_line.split(maxsplit=1)
    if _INT_RE.match(ft_parts[0]) is None:
        raise ModParseError(
            f"Line {idx + 1}: expected integer file_type header, got "
            f"{ft_line!r}."
        )
    file_type = int(ft_parts[0])
    file_type_desc = (
        ft_parts[1].lstrip("- ").strip() if len(ft_parts) > 1 else ""
    )
    idx += 1

    properties: dict[str, ModScalar] = {}
    prop_order: list[str] = []
    dup_keys: list[str] = []
    comment_props: dict[str, ModScalar] = {}
    comment_dups: list[str] = []
    inline_comments: dict[str, str] = {}
    had_blank_since_props = False
    columns: list[str] | None = None

    while idx < len(lines):
        raw_line = lines[idx]
        if raw_line.lstrip().startswith("!"):
            all_comments.append(raw_line.strip())
            idx += 1
            continue
        code, bang = _split_inline_comment(raw_line)
        stripped = code.strip()
        if not stripped:
            if properties:
                had_blank_since_props = True
            idx += 1
            continue

        tokens = _tokenize_header_code(code, raw_line, idx + 1)
        nxt_idx = _next_nonempty_line_index(lines, idx + 1)
        nxt_line = lines[nxt_idx] if nxt_idx is not None else None
        if _is_column_header_candidate(
            tokens, nxt_line, had_blank_since_props=had_blank_since_props
        ):
            columns = [tok for tok, _, _ in tokens]
            idx += 1
            break

        if len(tokens) % 2 != 0:
            raise ModParseError(
                f"Line {idx + 1}: expected key-value pair(s) in header, got "
                f"{raw_line!r}."
            )
        last_key = ""
        for pair_idx in range(0, len(tokens), 2):
            key_tok, key_quoted, _ = tokens[pair_idx]
            if key_quoted or _is_numeric_token(key_tok):
                raise ModParseError(
                    f"Line {idx + 1}: invalid property key {key_tok!r}."
                )
            val_tok, val_quoted, val_qchar = tokens[pair_idx + 1]
            scalar = _parse_scalar(
                val_tok, quoted=val_quoted, quote_char=val_qchar
            )
            _record_scalar_entry(
                key_tok, scalar, properties, prop_order, dup_keys
            )
            last_key = key_tok
        if last_key:
            _record_line_comment_metadata(
                last_key, bang, inline_comments, comment_props, comment_dups
            )
        had_blank_since_props = False
        idx += 1

    if columns is None:
        raise ModParseError("Malformed .mod file: missing zone column header.")

    nshells_scalar = properties.get("n_shells")
    expected_nz = (
        nshells_scalar.int_val
        if nshells_scalar is not None and nshells_scalar.kind == "int"
        else None
    )
    if expected_nz is not None and expected_nz < 0:
        raise ModParseError(f"Negative n_shells={expected_nz} in .mod header.")

    zones, idx = _parse_zone_table(
        lines, idx, columns, expected_nz, section_label="main"
    )

    previous: PreviousModel | None = None
    trailing: list[str] = []
    while idx < len(lines):
        raw_line = lines[idx]
        if raw_line.lstrip().startswith("!"):
            all_comments.append(raw_line.strip())
            idx += 1
            continue
        code, _ = _split_inline_comment(raw_line)
        stripped = code.strip()
        if not stripped:
            idx += 1
            continue
        if _is_previous_header_line(raw_line):
            previous = _parse_previous_model(lines, idx + 1)
            break
        trailing.append(stripped)
        idx += 1

    all_dups = tuple(dup_keys + [k for k in comment_dups if k not in dup_keys])
    return ModFile(
        comments=tuple(leading_comments),
        comment_lines=tuple(all_comments),
        file_type=file_type,
        file_type_description=file_type_desc,
        properties=properties,
        property_order=tuple(prop_order),
        duplicate_keys=all_dups,
        comment_properties=comment_props,
        inline_comments=inline_comments,
        zones=zones,
        previous=previous,
        trailing_lines=tuple(trailing),
        raw_bytes=payload_bytes,
        raw_lines=tuple(lines),
        line_ending_style=_detect_line_ending_style(payload_bytes),
    )


def load_mod(path: pathlib.Path | str) -> ModFile:
    """Load and parse a MESA or FlexMESA ``.mod`` file from disk.

    Args:
        path: Filesystem path to the ``.mod`` file.

    Returns:
        Parsed :class:`ModFile`.

    Raises:
        OSError: If the file cannot be read.
        UnicodeDecodeError: If the file is not valid UTF-8.
        ModParseError: If the file contents cannot be parsed.
    """
    file_path = pathlib.Path(path)
    raw_bytes = file_path.read_bytes()
    text = raw_bytes.decode("utf-8", errors="strict")
    return parse_mod(text, raw_bytes=raw_bytes)


def _compare_scalar_pair(
    key: str,
    sa: ModScalar,
    sb: ModScalar,
    *,
    allow_signed_zero: bool,
) -> tuple[ScalarDiff | None, bool]:
    if sa.kind == "int" and sb.kind == "int":
        if sa.int_val == sb.int_val:
            return None, False
        if sa.int_val is None or sb.int_val is None:
            raise ModParseError(f"Header key {key!r} missing integer value.")
        fa, fb = float(sa.int_val), float(sb.int_val)
        ba, bb = float_to_bits(fa), float_to_bits(fb)
        int_abs = float(abs(sa.int_val - sb.int_val))
        int_rel = int_abs / max(abs(fa), 1.0)
        return (
            ScalarDiff(
                key=key,
                a=sa,
                b=sb,
                ulps=ulp_distance(ba, bb),
                abs_diff=int_abs,
                rel_diff=int_rel,
                signed_zero_only=False,
            ),
            False,
        )

    if sa.kind == "float" and sb.kind == "float":
        if (
            sa.bits is None
            or sb.bits is None
            or sa.float_val is None
            or sb.float_val is None
        ):
            raise ModParseError(f"Header key {key!r} missing float bits.")
        if sa.bits == sb.bits:
            return None, False
        sz_only = _is_signed_zero_pair(sa.bits, sb.bits)
        if allow_signed_zero and sz_only:
            return None, True
        ulps = ulp_distance(sa.bits, sb.bits)
        if math.isfinite(sa.float_val) and math.isfinite(sb.float_val):
            abs_val = abs(sa.float_val - sb.float_val)
            abs_d: float | None = abs_val
            rel_d: float | None = abs_val / max(abs(sa.float_val), 1e-300)
        else:
            abs_d = None
            rel_d = None
        return (
            ScalarDiff(
                key=key,
                a=sa,
                b=sb,
                ulps=ulps,
                abs_diff=abs_d,
                rel_diff=rel_d,
                signed_zero_only=sz_only,
            ),
            False,
        )

    if {sa.kind, sb.kind} == {"int", "float"}:
        fa_num: float | None = (
            float(sa.int_val)
            if sa.kind == "int" and sa.int_val is not None
            else sa.float_val
        )
        fb_num: float | None = (
            float(sb.int_val)
            if sb.kind == "int" and sb.int_val is not None
            else sb.float_val
        )
        if fa_num is not None and fb_num is not None:
            ba, bb = float_to_bits(fa_num), float_to_bits(fb_num)
            if ba == bb and (
                (sa.kind == "int" and int(fa_num) == sa.int_val)
                or (sb.kind == "int" and int(fb_num) == sb.int_val)
            ):
                return None, False
            sz_only = _is_signed_zero_pair(ba, bb)
            if allow_signed_zero and sz_only:
                return None, True
            if math.isfinite(fa_num) and math.isfinite(fb_num):
                mixed_abs_val = abs(fa_num - fb_num)
                mixed_abs: float | None = mixed_abs_val
                mixed_rel: float | None = mixed_abs_val / max(
                    abs(fa_num), 1e-300
                )
            else:
                mixed_abs = None
                mixed_rel = None
            return (
                ScalarDiff(
                    key=key,
                    a=sa,
                    b=sb,
                    ulps=ulp_distance(ba, bb),
                    abs_diff=mixed_abs,
                    rel_diff=mixed_rel,
                    signed_zero_only=sz_only,
                ),
                False,
            )

    if sa.kind == "str" and sb.kind == "str" and sa.str_val == sb.str_val:
        return None, False

    return (
        ScalarDiff(
            key=key,
            a=sa,
            b=sb,
            ulps=None,
            abs_diff=None,
            rel_diff=None,
            signed_zero_only=False,
        ),
        False,
    )


def _compare_scalar_dicts(
    props_a: dict[str, ModScalar],
    props_b: dict[str, ModScalar],
    *,
    allow_signed_zero: bool,
    duplicate_keys_a: tuple[str, ...] = (),
    duplicate_keys_b: tuple[str, ...] = (),
) -> HeaderDiff:
    only_a = tuple(k for k in props_a if k not in props_b)
    only_b = tuple(k for k in props_b if k not in props_a)
    diffs: list[ScalarDiff] = []
    sz_matches = 0

    for key, sa in props_a.items():
        sb = props_b.get(key)
        if sb is None:
            continue
        diff, sz_waived = _compare_scalar_pair(
            key, sa, sb, allow_signed_zero=allow_signed_zero
        )
        if sz_waived:
            sz_matches += 1
        elif diff is not None:
            diffs.append(diff)

    return HeaderDiff(
        only_in_a=only_a,
        only_in_b=only_b,
        value_diffs=tuple(diffs),
        signed_zero_matches=sz_matches,
        duplicate_keys_a=duplicate_keys_a,
        duplicate_keys_b=duplicate_keys_b,
    )


def _header_diff_clean(hd: HeaderDiff) -> bool:
    return (
        not hd.only_in_a
        and not hd.only_in_b
        and not hd.value_diffs
        and not hd.duplicate_keys_a
        and not hd.duplicate_keys_b
    )


def _vectorized_ulp_distances(
    bits_a: npt.NDArray[np.uint64], bits_b: npt.NDArray[np.uint64]
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.bool_]]:
    """Compute exact IEEE-754 signed-magnitude ULP distances on ``uint64``."""
    sign = np.uint64(SIGN_BIT)
    exp = np.uint64(EXP_MASK)
    frac = np.uint64(FRAC_MASK)
    mag_mask = np.uint64(SIGN_BIT - 1)

    nan_a = ((bits_a & exp) == exp) & ((bits_a & frac) != np.uint64(0))
    nan_b = ((bits_b & exp) == exp) & ((bits_b & frac) != np.uint64(0))
    equal_bits = bits_a == bits_b
    nan_mask = (~equal_bits) & (nan_a | nan_b)

    def _mono_u64(arr: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
        nonneg = (arr & sign) == np.uint64(0)
        return np.where(
            nonneg,
            arr + sign,
            (sign - np.uint64(1)) - (arr & mag_mask),
        )

    ka = _mono_u64(bits_a)
    kb = _mono_u64(bits_b)
    ulps = np.where(
        equal_bits, np.uint64(0), np.where(ka >= kb, ka - kb, kb - ka)
    )
    return ulps, nan_mask


def _compare_zone_tables(
    ta: ZoneTable,
    tb: ZoneTable,
    *,
    section: str,
    allow_signed_zero: bool,
) -> ZoneTableDiff:
    set_b = set(tb.columns)
    set_a = set(ta.columns)
    only_in_a = tuple(c for c in ta.columns if c not in set_b)
    only_in_b = tuple(c for c in tb.columns if c not in set_a)
    common_cols = [c for c in ta.columns if c in set_b]
    nz_common = min(ta.nz, tb.nz)

    col_diffs: list[ColumnDiffSummary] = []
    sz_total = 0
    identical_cols = 0
    best_first: tuple[int, int, FirstZoneCellDiff] | None = None
    sign_u64 = np.uint64(SIGN_BIT)
    abs_mask_u64 = np.uint64(SIGN_BIT - 1)

    for col_order_idx, col in enumerate(common_cols):
        ba = ta.bits[col][:nz_common]
        bb = tb.bits[col][:nz_common]
        diff_mask = ba != bb
        sz_mask = (
            diff_mask
            & ((ba ^ bb) == sign_u64)
            & ((ba & abs_mask_u64) == np.uint64(0))
        )
        sz_col = int(np.count_nonzero(sz_mask))
        if allow_signed_zero and sz_col > 0:
            sz_total += sz_col
            diff_mask = diff_mask & ~sz_mask
            active_sz = sz_col
        else:
            active_sz = 0

        diff_idx = np.flatnonzero(diff_mask)
        if diff_idx.size == 0:
            identical_cols += 1
            continue

        ba_diff = ba[diff_idx]
        bb_diff = bb[diff_idx]
        va_diff = ta.values[col][diff_idx]
        vb_diff = tb.values[col][diff_idx]
        ulps_arr, nan_mask = _vectorized_ulp_distances(ba_diff, bb_diff)

        has_nan = bool(np.any(nan_mask))
        non_nan = ~nan_mask
        max_ulps = (
            int(np.max(ulps_arr[non_nan])) if bool(np.any(non_nan)) else None
        )

        finite_mask = np.isfinite(va_diff) & np.isfinite(vb_diff)
        if bool(np.any(finite_mask)):
            abs_arr = np.abs(va_diff[finite_mask] - vb_diff[finite_mask])
            denom = np.maximum(np.abs(va_diff[finite_mask]), 1e-300)
            rel_arr = abs_arr / denom
            max_abs_d: float | None = float(np.max(abs_arr))
            max_rel_d: float | None = float(np.max(rel_arr))
        else:
            max_abs_d = None
            max_rel_d = None

        first_pos = int(diff_idx[0])
        first_zone = (
            ta.zone_indices[first_pos]
            if first_pos < len(ta.zone_indices)
            else first_pos + 1
        )
        first_a = float(va_diff[0])
        first_b = float(vb_diff[0])
        first_bits_a = int(ba_diff[0])
        first_bits_b = int(bb_diff[0])
        first_ulps = None if bool(nan_mask[0]) else int(ulps_arr[0])

        if math.isfinite(first_a) and math.isfinite(first_b):
            cell_abs = abs(first_a - first_b)
            first_abs: float | None = cell_abs
            first_rel: float | None = cell_abs / max(abs(first_a), 1e-300)
        else:
            first_abs = None
            first_rel = None

        col_diffs.append(
            ColumnDiffSummary(
                section=section,
                column=col,
                n_diff=int(diff_idx.size),
                signed_zero_matches=active_sz,
                first_zone=first_zone,
                first_a=first_a,
                first_b=first_b,
                first_bits_a=first_bits_a,
                first_bits_b=first_bits_b,
                first_ulps=first_ulps,
                max_ulps=max_ulps,
                max_abs_diff=max_abs_d,
                max_rel_diff=max_rel_d,
                has_nan=has_nan,
            )
        )

        rank = (first_zone, col_order_idx)
        if best_first is None or rank < (best_first[0], best_first[1]):
            cell = FirstZoneCellDiff(
                section=section,
                zone=first_zone,
                column=col,
                a=first_a,
                b=first_b,
                bits_a=first_bits_a,
                bits_b=first_bits_b,
                ulps=first_ulps,
                abs_diff=first_abs,
                rel_diff=first_rel,
            )
            best_first = (first_zone, col_order_idx, cell)

    zone_indices_eq = ta.zone_indices == tb.zone_indices
    has_struct = (
        ta.nz != tb.nz
        or bool(only_in_a)
        or bool(only_in_b)
        or ta.columns != tb.columns
        or not zone_indices_eq
        or bool(ta.structural_issues)
        or bool(tb.structural_issues)
    )

    return ZoneTableDiff(
        nz_a=ta.nz,
        nz_b=tb.nz,
        columns_a=ta.columns,
        columns_b=tb.columns,
        columns_order_equal=ta.columns == tb.columns,
        columns_only_in_a=only_in_a,
        columns_only_in_b=only_in_b,
        common_columns_checked=len(common_cols),
        identical_columns=identical_cols,
        signed_zero_matches=sz_total,
        first_diff=best_first[2] if best_first is not None else None,
        column_diffs=tuple(col_diffs),
        zone_indices_equal=zone_indices_eq,
        structural_issues_a=ta.structural_issues,
        structural_issues_b=tb.structural_issues,
        has_structural_diff=has_struct,
    )


def _compare_previous_models(
    pa: PreviousModel | None,
    pb: PreviousModel | None,
    *,
    allow_signed_zero: bool,
) -> PreviousModelDiff:
    if pa is None and pb is None:
        empty_hd = HeaderDiff((), (), (), 0)
        return PreviousModelDiff(
            present_a=False,
            present_b=False,
            has_zones_a=False,
            has_zones_b=False,
            header_diff=empty_hd,
            comment_header_diff=empty_hd,
            zones_diff=None,
            trailing_a=(),
            trailing_b=(),
        )
    props_a = pa.properties if pa is not None else {}
    props_b = pb.properties if pb is not None else {}
    dups_a = pa.duplicate_keys if pa is not None else ()
    dups_b = pb.duplicate_keys if pb is not None else ()
    header_diff = _compare_scalar_dicts(
        props_a,
        props_b,
        allow_signed_zero=allow_signed_zero,
        duplicate_keys_a=dups_a,
        duplicate_keys_b=dups_b,
    )
    cprops_a = pa.comment_properties if pa is not None else {}
    cprops_b = pb.comment_properties if pb is not None else {}
    comment_header_diff = _compare_scalar_dicts(
        cprops_a,
        cprops_b,
        allow_signed_zero=allow_signed_zero,
    )
    zones_a = pa.zones if pa is not None else None
    zones_b = pb.zones if pb is not None else None
    zones_diff = (
        _compare_zone_tables(
            zones_a,
            zones_b,
            section="previous",
            allow_signed_zero=allow_signed_zero,
        )
        if zones_a is not None and zones_b is not None
        else None
    )
    return PreviousModelDiff(
        present_a=pa is not None,
        present_b=pb is not None,
        has_zones_a=zones_a is not None,
        has_zones_b=zones_b is not None,
        header_diff=header_diff,
        comment_header_diff=comment_header_diff,
        zones_diff=zones_diff,
        trailing_a=pa.trailing_lines if pa is not None else (),
        trailing_b=pb.trailing_lines if pb is not None else (),
    )


def _collect_scalar_format_entries(
    prefix: str,
    order_a: Sequence[str],
    props_a: dict[str, ModScalar],
    props_b: dict[str, ModScalar],
    out: list[TextDiffEntry],
) -> None:
    for key in order_a:
        sa = props_a.get(key)
        sb = props_b.get(key)
        if sa is None or sb is None:
            continue
        if sa.quoted != sb.quoted or sa.quote_char != sb.quote_char:
            out.append(
                TextDiffEntry(
                    kind="quoting",
                    location=f"{prefix}:{key}",
                    text_a=sa.raw_token,
                    text_b=sb.raw_token,
                )
            )
            continue
        val_diff, _ = _compare_scalar_pair(key, sa, sb, allow_signed_zero=False)
        if val_diff is None and sa.raw_token != sb.raw_token:
            out.append(
                TextDiffEntry(
                    kind="scalar_format",
                    location=f"{prefix}:{key}",
                    text_a=sa.raw_token,
                    text_b=sb.raw_token,
                )
            )


def _collect_zone_format_entries(
    section: str,
    ta: ZoneTable,
    tb: ZoneTable,
    out: list[TextDiffEntry],
) -> int:
    set_b = set(tb.columns)
    nz_common = min(ta.nz, tb.nz)
    total = 0
    for col in ta.columns:
        if col not in set_b:
            continue
        ba = ta.bits[col][:nz_common]
        bb = tb.bits[col][:nz_common]
        raw_a = ta.raw_tokens.get(col, ())
        raw_b = tb.raw_tokens.get(col, ())
        for row_idx in range(nz_common):
            if int(ba[row_idx]) == int(bb[row_idx]):
                tok_a = raw_a[row_idx] if row_idx < len(raw_a) else ""
                tok_b = raw_b[row_idx] if row_idx < len(raw_b) else ""
                if tok_a != tok_b:
                    total += 1
                    if len(out) < _MAX_TEXT_DIFF_EXAMPLES:
                        z_id = (
                            ta.zone_indices[row_idx]
                            if row_idx < len(ta.zone_indices)
                            else row_idx + 1
                        )
                        out.append(
                            TextDiffEntry(
                                kind="zone_cell_format",
                                location=f"{section}:z{z_id}:{col}",
                                text_a=tok_a,
                                text_b=tok_b,
                            )
                        )
    return total


def _first_byte_diff(bytes_a: bytes, bytes_b: bytes) -> int | None:
    if bytes_a == bytes_b:
        return None
    limit = min(len(bytes_a), len(bytes_b))
    for idx in range(limit):
        if bytes_a[idx] != bytes_b[idx]:
            return idx
    return limit


def _compare_text_metadata(
    model_a: ModFile,
    model_b: ModFile,
) -> TextDiffSummary:
    byte_eq = model_a.raw_bytes == model_b.raw_bytes
    first_off = _first_byte_diff(model_a.raw_bytes, model_b.raw_bytes)
    ft_desc_diff = (
        model_a.file_type_description != model_b.file_type_description
    )
    comments_diff = model_a.comment_lines != model_b.comment_lines
    inline_diff = model_a.inline_comments != model_b.inline_comments
    hdr_order_diff = model_a.property_order != model_b.property_order
    prev_a = model_a.previous
    prev_b = model_b.previous
    prev_order_diff = (
        prev_a is not None
        and prev_b is not None
        and prev_a.property_order != prev_b.property_order
    )

    entries: list[TextDiffEntry] = []
    if ft_desc_diff:
        entries.append(
            TextDiffEntry(
                kind="file_type_description",
                location="file_type line",
                text_a=model_a.file_type_description,
                text_b=model_b.file_type_description,
            )
        )
    if comments_diff:
        entries.append(
            TextDiffEntry(
                kind="comments",
                location="comment lines",
                text_a=" | ".join(model_a.comment_lines) or "<none>",
                text_b=" | ".join(model_b.comment_lines) or "<none>",
            )
        )
    if inline_diff:
        all_ckeys = sorted(
            set(model_a.inline_comments) | set(model_b.inline_comments)
        )
        for ckey in all_ckeys:
            ca = model_a.inline_comments.get(ckey, "<none>")
            cb = model_b.inline_comments.get(ckey, "<none>")
            if ca != cb:
                entries.append(
                    TextDiffEntry(
                        kind="inline_comment",
                        location=f"header:{ckey}",
                        text_a=ca,
                        text_b=cb,
                    )
                )
    if hdr_order_diff:
        entries.append(
            TextDiffEntry(
                kind="header_order",
                location="header",
                text_a=", ".join(model_a.property_order),
                text_b=", ".join(model_b.property_order),
            )
        )
    if prev_order_diff and prev_a is not None and prev_b is not None:
        entries.append(
            TextDiffEntry(
                kind="previous_header_order",
                location="previous",
                text_a=", ".join(prev_a.property_order),
                text_b=", ".join(prev_b.property_order),
            )
        )

    _collect_scalar_format_entries(
        "header",
        model_a.property_order,
        model_a.properties,
        model_b.properties,
        entries,
    )
    if prev_a is not None and prev_b is not None:
        _collect_scalar_format_entries(
            "previous",
            prev_a.property_order,
            prev_a.properties,
            prev_b.properties,
            entries,
        )

    zone_fmt_count = _collect_zone_format_entries(
        "main", model_a.zones, model_b.zones, entries
    )
    prev_zone_fmt_count = (
        _collect_zone_format_entries(
            "previous", prev_a.zones, prev_b.zones, entries
        )
        if prev_a is not None
        and prev_b is not None
        and prev_a.zones is not None
        and prev_b.zones is not None
        else 0
    )

    if model_a.line_ending_style != model_b.line_ending_style:
        entries.append(
            TextDiffEntry(
                kind="line_endings",
                location="file",
                text_a=model_a.line_ending_style,
                text_b=model_b.line_ending_style,
            )
        )

    la = model_a.raw_lines
    lb = model_b.raw_lines
    max_lines = max(len(la), len(lb))
    raw_diff_count = 0
    for idx in range(max_lines):
        sa_line = la[idx] if idx < len(la) else "<EOF>"
        sb_line = lb[idx] if idx < len(lb) else "<EOF>"
        if sa_line != sb_line:
            raw_diff_count += 1
            if len(entries) < _MAX_TEXT_DIFF_EXAMPLES:
                entries.append(
                    TextDiffEntry(
                        kind="raw_line",
                        location=f"line {idx + 1}",
                        text_a=sa_line,
                        text_b=sb_line,
                    )
                )

    return TextDiffSummary(
        byte_identical=byte_eq,
        raw_bytes_a=len(model_a.raw_bytes),
        raw_bytes_b=len(model_b.raw_bytes),
        line_endings_a=model_a.line_ending_style,
        line_endings_b=model_b.line_ending_style,
        first_byte_diff_offset=first_off,
        file_type_description_differs=ft_desc_diff,
        file_type_desc_a=model_a.file_type_description,
        file_type_desc_b=model_b.file_type_description,
        comments_differ=comments_diff,
        inline_comments_differ=inline_diff,
        header_order_differs=hdr_order_diff,
        header_order_a=model_a.property_order,
        header_order_b=model_b.property_order,
        previous_header_order_differs=prev_order_diff,
        zone_format_diff_count=zone_fmt_count,
        previous_zone_format_diff_count=prev_zone_fmt_count,
        raw_diff_line_count=raw_diff_count,
        entries=tuple(entries[:_MAX_TEXT_DIFF_EXAMPLES]),
    )


def compare_mods(
    model_a: ModFile,
    model_b: ModFile,
    *,
    allow_signed_zero: bool = False,
    path_a: str | None = None,
    path_b: str | None = None,
) -> ModComparison:
    """Compare two parsed ``.mod`` models at byte and binary64 bit precision.

    Args:
        model_a: First parsed :class:`ModFile` (conventionally the reference).
        model_b: Second parsed :class:`ModFile` (conventionally the candidate).
        allow_signed_zero: If ``True``, treat ``-0.0`` and ``+0.0`` as equal
            for ``values_bit_identical`` while keeping ``byte_identical`` exact.
        path_a: Optional display path for model A.
        path_b: Optional display path for model B.

    Returns:
        Structured :class:`ModComparison` separating ``byte_identical``,
        ``values_bit_identical``, and ``text_differences``.
    """
    flag_diffs: list[str] = []
    if model_a.file_type != model_b.file_type:
        flags_a = decode_file_type_bits(model_a.file_type)
        flags_b = decode_file_type_bits(model_b.file_type)
        for flag in flags_a:
            if flag not in flags_b:
                flag_diffs.append(f"-{flag}")
        for flag in flags_b:
            if flag not in flags_a:
                flag_diffs.append(f"+{flag}")

    header_diff = _compare_scalar_dicts(
        model_a.properties,
        model_b.properties,
        allow_signed_zero=allow_signed_zero,
        duplicate_keys_a=model_a.duplicate_keys,
        duplicate_keys_b=model_b.duplicate_keys,
    )
    comment_header_diff = _compare_scalar_dicts(
        model_a.comment_properties,
        model_b.comment_properties,
        allow_signed_zero=allow_signed_zero,
    )
    zones_diff = _compare_zone_tables(
        model_a.zones,
        model_b.zones,
        section="main",
        allow_signed_zero=allow_signed_zero,
    )
    previous_diff = _compare_previous_models(
        model_a.previous, model_b.previous, allow_signed_zero=allow_signed_zero
    )
    text_diff = _compare_text_metadata(model_a, model_b)

    prev_zones_ok = previous_diff.has_zones_a == previous_diff.has_zones_b and (
        previous_diff.zones_diff is None
        or (
            not previous_diff.zones_diff.has_structural_diff
            and not previous_diff.zones_diff.column_diffs
        )
    )

    values_bit_identical = (
        model_a.file_type == model_b.file_type
        and _header_diff_clean(header_diff)
        and _header_diff_clean(comment_header_diff)
        and not zones_diff.has_structural_diff
        and not zones_diff.column_diffs
        and previous_diff.present_a == previous_diff.present_b
        and _header_diff_clean(previous_diff.header_diff)
        and _header_diff_clean(previous_diff.comment_header_diff)
        and prev_zones_ok
        and previous_diff.trailing_a == previous_diff.trailing_b
        and model_a.trailing_lines == model_b.trailing_lines
    )

    sz_waived = (
        header_diff.signed_zero_matches
        + comment_header_diff.signed_zero_matches
        + zones_diff.signed_zero_matches
        + previous_diff.header_diff.signed_zero_matches
        + previous_diff.comment_header_diff.signed_zero_matches
        + (
            previous_diff.zones_diff.signed_zero_matches
            if previous_diff.zones_diff is not None
            else 0
        )
    )

    return ModComparison(
        path_a=path_a,
        path_b=path_b,
        file_type_a=model_a.file_type,
        file_type_b=model_b.file_type,
        file_type_flag_diffs=tuple(flag_diffs),
        header_diff=header_diff,
        comment_header_diff=comment_header_diff,
        zones_diff=zones_diff,
        previous_diff=previous_diff,
        trailing_a=model_a.trailing_lines,
        trailing_b=model_b.trailing_lines,
        allow_signed_zero=allow_signed_zero,
        byte_identical=text_diff.byte_identical,
        values_bit_identical=values_bit_identical,
        text_differences=text_diff,
        signed_zero_waived_total=sz_waived,
    )


def _json_safe_float(value: float | None) -> float | str | None:
    if value is None:
        return None
    if math.isfinite(value):
        return value
    if math.isnan(value):
        return "NaN"
    return "Inf" if value > 0 else "-Inf"


def _scalar_to_dict(scalar: ModScalar) -> dict[str, Any]:
    out: dict[str, Any] = {
        "kind": scalar.kind,
        "raw": scalar.raw,
        "quoted": scalar.quoted,
    }
    if scalar.kind == "int":
        out["value"] = scalar.int_val
    elif scalar.kind == "float":
        out["value"] = _json_safe_float(scalar.float_val)
        out["hex"] = f"{scalar.bits:016X}" if scalar.bits is not None else None
    else:
        out["value"] = scalar.str_val
    return out


def _header_diff_to_dict(diff: HeaderDiff) -> dict[str, Any]:
    return {
        "only_in_a": list(diff.only_in_a),
        "only_in_b": list(diff.only_in_b),
        "duplicate_keys_a": list(diff.duplicate_keys_a),
        "duplicate_keys_b": list(diff.duplicate_keys_b),
        "signed_zero_matches": diff.signed_zero_matches,
        "value_diffs": [
            {
                "key": sd.key,
                "a": _scalar_to_dict(sd.a),
                "b": _scalar_to_dict(sd.b),
                "ulps": sd.ulps,
                "abs_diff": _json_safe_float(sd.abs_diff),
                "rel_diff": _json_safe_float(sd.rel_diff),
                "signed_zero_only": sd.signed_zero_only,
            }
            for sd in diff.value_diffs
        ],
    }


def _zone_diff_to_dict(diff: ZoneTableDiff) -> dict[str, Any]:
    first = diff.first_diff
    return {
        "nz_a": diff.nz_a,
        "nz_b": diff.nz_b,
        "columns_a": list(diff.columns_a),
        "columns_b": list(diff.columns_b),
        "columns_order_equal": diff.columns_order_equal,
        "columns_only_in_a": list(diff.columns_only_in_a),
        "columns_only_in_b": list(diff.columns_only_in_b),
        "zone_indices_equal": diff.zone_indices_equal,
        "structural_issues_a": list(diff.structural_issues_a),
        "structural_issues_b": list(diff.structural_issues_b),
        "has_structural_diff": diff.has_structural_diff,
        "common_columns_checked": diff.common_columns_checked,
        "identical_columns": diff.identical_columns,
        "signed_zero_matches": diff.signed_zero_matches,
        "first_diff": (
            {
                "section": first.section,
                "zone": first.zone,
                "column": first.column,
                "a": _json_safe_float(first.a),
                "b": _json_safe_float(first.b),
                "hex_a": f"{first.bits_a:016X}",
                "hex_b": f"{first.bits_b:016X}",
                "ulps": first.ulps,
                "abs_diff": _json_safe_float(first.abs_diff),
                "rel_diff": _json_safe_float(first.rel_diff),
            }
            if first is not None
            else None
        ),
        "column_diffs": [
            {
                "section": cd.section,
                "column": cd.column,
                "n_diff": cd.n_diff,
                "signed_zero_matches": cd.signed_zero_matches,
                "first_zone": cd.first_zone,
                "first_a": _json_safe_float(cd.first_a),
                "first_b": _json_safe_float(cd.first_b),
                "first_hex_a": f"{cd.first_bits_a:016X}",
                "first_hex_b": f"{cd.first_bits_b:016X}",
                "first_ulps": cd.first_ulps,
                "max_ulps": cd.max_ulps,
                "max_abs_diff": _json_safe_float(cd.max_abs_diff),
                "max_rel_diff": _json_safe_float(cd.max_rel_diff),
                "has_nan": cd.has_nan,
            }
            for cd in diff.column_diffs
        ],
    }


def _text_diff_to_dict(td: TextDiffSummary) -> dict[str, Any]:
    return {
        "byte_identical": td.byte_identical,
        "raw_bytes_a": td.raw_bytes_a,
        "raw_bytes_b": td.raw_bytes_b,
        "line_endings_a": td.line_endings_a,
        "line_endings_b": td.line_endings_b,
        "first_byte_diff_offset": td.first_byte_diff_offset,
        "file_type_description_differs": td.file_type_description_differs,
        "file_type_desc_a": td.file_type_desc_a,
        "file_type_desc_b": td.file_type_desc_b,
        "comments_differ": td.comments_differ,
        "inline_comments_differ": td.inline_comments_differ,
        "header_order_differs": td.header_order_differs,
        "header_order_a": list(td.header_order_a),
        "header_order_b": list(td.header_order_b),
        "previous_header_order_differs": td.previous_header_order_differs,
        "zone_format_diff_count": td.zone_format_diff_count,
        "previous_zone_format_diff_count": td.previous_zone_format_diff_count,
        "raw_diff_line_count": td.raw_diff_line_count,
        "entries": [
            {
                "kind": entry.kind,
                "location": entry.location,
                "text_a": entry.text_a,
                "text_b": entry.text_b,
            }
            for entry in td.entries
        ],
    }


def comparison_verdict(cmp: ModComparison) -> str:
    """Return canonical verdict string for a :class:`ModComparison`."""
    if cmp.byte_identical:
        return "byte_identical"
    if cmp.values_bit_identical:
        return "values_bit_identical"
    return "differs"


def comparison_to_dict(cmp: ModComparison) -> dict[str, Any]:
    """Serialize a :class:`ModComparison` into an RFC-8259-safe dictionary."""
    prev = cmp.previous_diff
    return {
        "verdict": comparison_verdict(cmp),
        "byte_identical": cmp.byte_identical,
        "values_bit_identical": cmp.values_bit_identical,
        "path_a": cmp.path_a,
        "path_b": cmp.path_b,
        "allow_signed_zero": cmp.allow_signed_zero,
        "signed_zero_waived_total": cmp.signed_zero_waived_total,
        "file_type_a": cmp.file_type_a,
        "file_type_b": cmp.file_type_b,
        "file_type_flags_a": list(decode_file_type_bits(cmp.file_type_a)),
        "file_type_flags_b": list(decode_file_type_bits(cmp.file_type_b)),
        "file_type_flag_diffs": list(cmp.file_type_flag_diffs),
        "header": _header_diff_to_dict(cmp.header_diff),
        "comment_header": _header_diff_to_dict(cmp.comment_header_diff),
        "zones": _zone_diff_to_dict(cmp.zones_diff),
        "previous_model": {
            "present_a": prev.present_a,
            "present_b": prev.present_b,
            "has_zones_a": prev.has_zones_a,
            "has_zones_b": prev.has_zones_b,
            "header": _header_diff_to_dict(prev.header_diff),
            "comment_header": _header_diff_to_dict(prev.comment_header_diff),
            "zones": (
                _zone_diff_to_dict(prev.zones_diff)
                if prev.zones_diff is not None
                else None
            ),
            "trailing_a": list(prev.trailing_a),
            "trailing_b": list(prev.trailing_b),
        },
        "trailing_a": list(cmp.trailing_a),
        "trailing_b": list(cmp.trailing_b),
        "text_differences": _text_diff_to_dict(cmp.text_differences),
    }


def _fmt_scalar(scalar: ModScalar) -> str:
    if scalar.kind == "float" and scalar.bits is not None:
        return f"{scalar.float_val!r} ({scalar.bits:016X})"
    return scalar.raw_token


def _fmt_header_block(title: str, hd: HeaderDiff) -> list[str]:
    lines: list[str] = []
    if hd.duplicate_keys_a:
        lines.append(
            f"{title} duplicate keys in A: {', '.join(hd.duplicate_keys_a)}"
        )
    if hd.duplicate_keys_b:
        lines.append(
            f"{title} duplicate keys in B: {', '.join(hd.duplicate_keys_b)}"
        )
    if hd.only_in_a:
        lines.append(f"{title} only in A: {', '.join(hd.only_in_a)}")
    if hd.only_in_b:
        lines.append(f"{title} only in B: {', '.join(hd.only_in_b)}")
    if hd.value_diffs:
        lines.append(f"{title} diffs ({len(hd.value_diffs)}):")
        for sd in hd.value_diffs:
            ulp_txt = "NaN" if sd.ulps is None else f"{sd.ulps} ULP"
            rel_txt = (
                f", rel={sd.rel_diff:.3e}" if sd.rel_diff is not None else ""
            )
            sz_txt = " [signed zero]" if sd.signed_zero_only else ""
            lines.append(
                f"  {sd.key:28s} A={_fmt_scalar(sd.a)} | "
                f"B={_fmt_scalar(sd.b)} ({ulp_txt}{rel_txt}){sz_txt}"
            )
    return lines


def _fmt_zone_block(label: str, zd: ZoneTableDiff) -> list[str]:
    lines: list[str] = [
        f"{label} zones: nz_a={zd.nz_a}, nz_b={zd.nz_b}, "
        f"common_cols={zd.common_columns_checked}, "
        f"identical_cols={zd.identical_columns}, "
        f"columns_order_equal={zd.columns_order_equal}"
    ]
    if zd.structural_issues_a:
        for issue in zd.structural_issues_a:
            lines.append(f"  {label} A structural issue: {issue}")
    if zd.structural_issues_b:
        for issue in zd.structural_issues_b:
            lines.append(f"  {label} B structural issue: {issue}")
    if not zd.zone_indices_equal:
        lines.append(f"  {label} zone indices differ between A and B")
    if not zd.columns_order_equal:
        lines.append(f"  {label} columns A: {' '.join(zd.columns_a)}")
        lines.append(f"  {label} columns B: {' '.join(zd.columns_b)}")
    if zd.columns_only_in_a:
        lines.append(
            f"  {label} columns only in A: {', '.join(zd.columns_only_in_a)}"
        )
    if zd.columns_only_in_b:
        lines.append(
            f"  {label} columns only in B: {', '.join(zd.columns_only_in_b)}"
        )
    if zd.first_diff is not None:
        fd = zd.first_diff
        ulp_txt = "NaN" if fd.ulps is None else f"{fd.ulps} ULP"
        rel_txt = f"{fd.rel_diff:.3e}" if fd.rel_diff is not None else "NA"
        lines.append(
            f"  {label} first diff: zone {fd.zone} col {fd.column} "
            f"A={fd.a:.17e} ({fd.bits_a:016X}) | "
            f"B={fd.b:.17e} ({fd.bits_b:016X}) "
            f"[{ulp_txt}, rel={rel_txt}]"
        )
    if zd.column_diffs:
        lines.append(f"  {label} differing columns ({len(zd.column_diffs)}):")
        for cd in zd.column_diffs:
            max_ulp = "NaN" if cd.max_ulps is None else str(cd.max_ulps)
            max_rel = (
                f"{cd.max_rel_diff:.3e}"
                if cd.max_rel_diff is not None
                else "NA"
            )
            lines.append(
                f"    {cd.column:14s} first_zone={cd.first_zone:6d} "
                f"n_diff={cd.n_diff:6d} max_ulp={max_ulp:>18s} "
                f"max_rel={max_rel}"
            )
    return lines


def _fmt_text_diff_block(td: TextDiffSummary) -> list[str]:
    if td.byte_identical:
        return []
    lines: list[str] = [
        f"text differences: byte_identical=False, "
        f"bytes=({td.raw_bytes_a} vs {td.raw_bytes_b}), "
        f"first_byte_diff={td.first_byte_diff_offset}, "
        f"raw_diff_lines={td.raw_diff_line_count}, "
        f"zone_format_diffs={td.zone_format_diff_count}"
    ]
    for entry in td.entries:
        lines.append(
            f"  [{entry.kind}] {entry.location}: "
            f"A={entry.text_a!r} | B={entry.text_b!r}"
        )
    return lines


def format_report(cmp: ModComparison) -> str:
    """Format a concise human-readable report for a ``ModComparison``.

    Args:
        cmp: Comparison result produced by :func:`compare_mods`.

    Returns:
        Multi-line human-readable summary ending with a newline.
    """
    lines: list[str] = []
    if cmp.path_a is not None or cmp.path_b is not None:
        lines.append(f"A: {cmp.path_a or '<memory>'}")
        lines.append(f"B: {cmp.path_b or '<memory>'}")

    if cmp.byte_identical:
        lines.append(
            f"byte-identical .mod files (values_bit_identical=True, "
            f"file_type={cmp.file_type_a}, nz={cmp.zones_diff.nz_a}, "
            f"cols={len(cmp.zones_diff.columns_a)})"
        )
        return "\n".join(lines) + "\n"

    if cmp.values_bit_identical:
        sz_note = (
            f", {cmp.signed_zero_waived_total} signed-zero waived"
            if cmp.signed_zero_waived_total > 0
            else ""
        )
        lines.append(
            f"values bit-identical, text/formatting differs "
            f"(byte_identical=False, values_bit_identical=True, "
            f"file_type={cmp.file_type_a}, nz={cmp.zones_diff.nz_a}, "
            f"cols={len(cmp.zones_diff.columns_a)}{sz_note})"
        )
        lines.extend(_fmt_text_diff_block(cmp.text_differences))
        return "\n".join(lines) + "\n"

    lines.append(
        "values or structure differ "
        "(byte_identical=False, values_bit_identical=False)"
    )
    if cmp.file_type_a != cmp.file_type_b:
        delta = (
            f" ({', '.join(cmp.file_type_flag_diffs)})"
            if cmp.file_type_flag_diffs
            else ""
        )
        lines.append(
            f"file_type differs: A={cmp.file_type_a} vs B={cmp.file_type_b}"
            f"{delta}"
        )
    else:
        lines.append(f"file_type match: {cmp.file_type_a}")

    lines.extend(_fmt_header_block("header", cmp.header_diff))
    lines.extend(_fmt_header_block("comment-header", cmp.comment_header_diff))
    lines.extend(_fmt_zone_block("main", cmp.zones_diff))

    prev = cmp.previous_diff
    if prev.present_a or prev.present_b:
        if prev.present_a != prev.present_b:
            lines.append(
                f"previous model presence differs: A={prev.present_a}, "
                f"B={prev.present_b}"
            )
        else:
            lines.extend(_fmt_header_block("previous", prev.header_diff))
            lines.extend(
                _fmt_header_block("previous-comment", prev.comment_header_diff)
            )
            if prev.has_zones_a != prev.has_zones_b:
                lines.append(
                    f"previous model zone table presence differs: "
                    f"A={prev.has_zones_a}, B={prev.has_zones_b}"
                )
            elif prev.zones_diff is not None:
                lines.extend(_fmt_zone_block("previous", prev.zones_diff))
            if prev.trailing_a != prev.trailing_b:
                lines.append(
                    f"previous model trailing lines differ: "
                    f"len_a={len(prev.trailing_a)}, "
                    f"len_b={len(prev.trailing_b)}"
                )

    if cmp.trailing_a != cmp.trailing_b:
        lines.append(
            f"trailing lines differ: len_a={len(cmp.trailing_a)}, "
            f"len_b={len(cmp.trailing_b)}"
        )
    if cmp.signed_zero_waived_total > 0:
        lines.append(
            f"signed-zero cells/headers waived: {cmp.signed_zero_waived_total}"
        )
    lines.extend(_fmt_text_diff_block(cmp.text_differences))

    return "\n".join(lines) + "\n"


def compare_files(
    path_a: pathlib.Path | str,
    path_b: pathlib.Path | str,
    *,
    allow_signed_zero: bool = False,
) -> tuple[str, ModComparison]:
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
    mod_a = load_mod(pa)
    mod_b = load_mod(pb)
    cmp = compare_mods(
        mod_a,
        mod_b,
        allow_signed_zero=allow_signed_zero,
        path_a=str(pa),
        path_b=str(pb),
    )
    return format_report(cmp), cmp


class _ModArgParser(argparse.ArgumentParser):
    """ArgumentParser mapping CLI usage errors to exit code ``1``."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def build_parser(prog: str = "flexmesa diff mod") -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``flexmesa diff mod``."""
    parser = _ModArgParser(
        prog=prog,
        description=(
            "Compare two MESA or FlexMESA ASCII .mod files at exact byte and "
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
    prog: str = "flexmesa diff mod",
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
    except (OSError, UnicodeDecodeError, ModParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if ns.json_out is not None:
        try:
            out_path = pathlib.Path(ns.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(comparison_to_dict(cmp), indent=2, allow_nan=False)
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
