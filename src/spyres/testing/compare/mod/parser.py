# SPDX-License-Identifier: GPL-3.0-or-later
"""Strict MESA/SPYRES ASCII ``.mod`` parser and float token decoder."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from spyres.testing.compare.mod import types as _mod_types


def _normalize_float_token(token: str) -> str:
    s = token.strip()
    lower = s.lower()
    if lower in _mod_types._NONFINITE_FLOAT_TOKENS:
        return lower
    if not _mod_types._FLOAT_RE.match(s):
        raise _mod_types.ModParseError(
            f"Invalid floating-point token {token!r}."
        )
    s = s.replace("D", "e").replace("d", "e")
    if "e" not in s and "E" not in s:
        bare = _mod_types._BARE_EXP_RE.match(s)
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
        raise _mod_types.ModParseError(
            f"Cannot parse floating-point token {token!r}."
        ) from exc
    return val, _mod_types.float_to_bits(val)


def _is_numeric_token(token: str) -> bool:
    stripped = token.strip()
    if _mod_types._INT_RE.match(stripped) is not None:
        return True
    if stripped.lower() in _mod_types._NONFINITE_FLOAT_TOKENS:
        return True
    return _mod_types._FLOAT_RE.match(stripped) is not None


def _parse_scalar(
    token: str,
    *,
    quoted: bool = False,
    quote_char: str | None = None,
) -> _mod_types.ModScalar:
    if quoted:
        return _mod_types.ModScalar(
            kind="str",
            raw=token,
            str_val=token,
            quoted=True,
            quote_char=quote_char,
        )
    stripped = token.strip()
    if _mod_types._INT_RE.match(stripped) is not None:
        return _mod_types.ModScalar(
            kind="int", raw=stripped, int_val=int(stripped)
        )
    if (
        stripped.lower() in _mod_types._NONFINITE_FLOAT_TOKENS
        or _mod_types._FLOAT_RE.match(stripped) is not None
    ):
        val, bits = parse_fortran_mod_float(stripped)
        return _mod_types.ModScalar(
            kind="float", raw=stripped, float_val=val, bits=bits
        )
    return _mod_types.ModScalar(kind="str", raw=stripped, str_val=stripped)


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
) -> dict[str, _mod_types.ModScalar]:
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

    names = _mod_types._MESA_COMMENT_VALUE_NAMES.get(anchor_key)
    extracted: dict[str, _mod_types.ModScalar] = {}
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
                raise _mod_types.ModParseError(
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
            and _mod_types._INT_RE.match(nxt_tokens[0]) is not None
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
    scalar: _mod_types.ModScalar,
    properties: dict[str, _mod_types.ModScalar],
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
) -> tuple[_mod_types.ZoneTable, int]:
    """Parse consecutive integer-indexed zone rows for a column header list."""
    if not columns:
        raise _mod_types.ModParseError(
            f"{section_label}: empty column header list."
        )
    seen: set[str] = set()
    for col in columns:
        if col in seen:
            raise _mod_types.ModParseError(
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
        if _mod_types._INT_RE.match(parts[0]) is None:
            if expected_nz is None or len(zone_indices) >= expected_nz:
                break
            raise _mod_types.ModParseError(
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
                raise _mod_types.ModParseError(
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
        _mod_types.ZoneTable(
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
    comment_props: dict[str, _mod_types.ModScalar],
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
) -> _mod_types.PreviousModel:
    """Parse a structured ``previous model`` block and optional zone table."""
    properties: dict[str, _mod_types.ModScalar] = {}
    prop_order: list[str] = []
    dup_keys: list[str] = []
    comment_props: dict[str, _mod_types.ModScalar] = {}
    comment_dups: list[str] = []
    inline_comments: dict[str, str] = {}
    comment_lines: list[str] = []
    prev_zones: _mod_types.ZoneTable | None = None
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
                raise _mod_types.ModParseError(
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
    return _mod_types.PreviousModel(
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


def parse_mod(
    text: str, *, raw_bytes: bytes | None = None
) -> _mod_types.ModFile:
    """Parse a MESA or SPYRES ASCII ``.mod`` file into structured sections.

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
        raise _mod_types.ModParseError(
            "Empty .mod file: missing file_type header."
        )

    ft_line = lines[idx].strip()
    ft_parts = ft_line.split(maxsplit=1)
    if _mod_types._INT_RE.match(ft_parts[0]) is None:
        raise _mod_types.ModParseError(
            f"Line {idx + 1}: expected integer file_type header, got "
            f"{ft_line!r}."
        )
    file_type = int(ft_parts[0])
    file_type_desc = (
        ft_parts[1].lstrip("- ").strip() if len(ft_parts) > 1 else ""
    )
    idx += 1

    properties: dict[str, _mod_types.ModScalar] = {}
    prop_order: list[str] = []
    dup_keys: list[str] = []
    comment_props: dict[str, _mod_types.ModScalar] = {}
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
            raise _mod_types.ModParseError(
                f"Line {idx + 1}: expected key-value pair(s) in header, got "
                f"{raw_line!r}."
            )
        last_key = ""
        for pair_idx in range(0, len(tokens), 2):
            key_tok, key_quoted, _ = tokens[pair_idx]
            if key_quoted or _is_numeric_token(key_tok):
                raise _mod_types.ModParseError(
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
        raise _mod_types.ModParseError(
            "Malformed .mod file: missing zone column header."
        )

    nshells_scalar = properties.get("n_shells")
    expected_nz = (
        nshells_scalar.int_val
        if nshells_scalar is not None and nshells_scalar.kind == "int"
        else None
    )
    if expected_nz is not None and expected_nz < 0:
        raise _mod_types.ModParseError(
            f"Negative n_shells={expected_nz} in .mod header."
        )

    zones, idx = _parse_zone_table(
        lines, idx, columns, expected_nz, section_label="main"
    )

    previous: _mod_types.PreviousModel | None = None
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
    return _mod_types.ModFile(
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


def load_mod(path: pathlib.Path | str) -> _mod_types.ModFile:
    """Load and parse a MESA or SPYRES ``.mod`` file from disk.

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
