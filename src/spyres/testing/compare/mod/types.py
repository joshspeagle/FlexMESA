# SPDX-License-Identifier: GPL-3.0-or-later
"""Core dataclasses, IEEE-754 helpers, and JSON codecs for ``.mod`` files."""

from __future__ import annotations

import dataclasses
import math
import re
import struct
from typing import Any, Literal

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

    Uses the same signed-magnitude ordering as ``crates/spyres-replay``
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
