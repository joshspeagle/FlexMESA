# SPDX-License-Identifier: GPL-3.0-or-later
"""Parser and bitwise comparator for SPYRES and MESA ``26.4.1`` phase taps.

Reads ``SPYRES_PHASE_TAP`` records from ``phase_tap.rs`` and the matching
MESA ``26.4.1`` overlay (``stepdumps/phase_tap_patch.py``),
aligns events in sequence order per ``RUN`` stage and star, and reports the
first structural, integer, digest, or scalar IEEE-754 bitwise difference.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NoReturn

from spyres.testing.compare.stepdump_compare import bits_to_float, ulp_distance

EXIT_PARTIAL_IDENTICAL: int = 3
StatusType = Literal["bit-identical", "prefix_identical", "diverged"]

PHASE_TAGS: dict[str, str] = {
    "RELAX_ENTER": "relax",
    "RELAX_SUB": "relax",
    "RELAX_EXIT": "relax",
    "RELAX_ZONE": "relax",
    "REMESH_ENTER": "remesh",
    "REMESH_PLAN": "remesh",
    "REMESH_SUB": "remesh",
    "REMESH_EXIT": "remesh",
    "REMESH_ZONE": "remesh",
    "AMR_ENTER": "amr",
    "AMR_SPLIT": "amr",
    "AMR_MERGE": "amr",
    "AMR_EXIT": "amr",
    "AMR_ZONE": "amr",
}

_RELAX_BOUNDARY_HEX = (
    "mstar",
    "xmstar",
    "m_center",
    "r_center",
    "l_center",
    "v_center",
    "dt_next",
    "time",
    "tau_factor",
    "h_dq",
    "h_lnd",
    "h_lnT",
    "h_lnR",
    "h_L",
    "h_xa",
    "h_omega",
    "h_j_rot",
)

_RELAX_SUB_HEX = (
    "mstar",
    "xmstar",
    "m_center",
    "r_center",
    "l_center",
    "dt_next",
    "time",
    "tau_factor",
    "h_dq",
    "h_lnd",
    "h_lnT",
    "h_lnR",
    "h_L",
    "h_xa",
    "h_omega",
    "h_j_rot",
)

_ZONE_HEX = (
    "dq",
    "lnd",
    "lnT",
    "lnR",
    "L",
    "v",
    "u",
    "omega",
    "j_rot",
    "xa1",
)

_REMESH_ENTER_HEX = (
    "dt",
    "mstar",
    "xmstar",
    "m_center",
    "r_center",
    "l_center",
    "h_dq",
    "h_lnd",
    "h_lnT",
    "h_lnR",
    "h_L",
    "h_v",
    "h_u",
    "h_xa",
    "h_omega",
    "h_j_rot",
)

_REMESH_PLAN_HEX = (
    "h_xq_old",
    "h_dq_new",
    "h_xq_new",
    "h_comes_from",
    "h_cell_type",
    "h_which_gval",
)

_REMESH_SUB_HEX = (
    "ie_err",
    "ke_err",
    "h_dq",
    "h_lnd",
    "h_lnT",
    "h_lnR",
    "h_L",
    "h_v",
    "h_u",
    "h_energy",
    "h_xa",
    "h_omega",
    "h_j_rot",
    "h_mlt_vc",
    "h_d_mix",
)

_REMESH_EXIT_HEX = (
    "ie_err",
    "ke_err",
    "h_dq",
    "h_lnd",
    "h_lnT",
    "h_lnR",
    "h_L",
    "h_v",
    "h_u",
    "h_xa",
    "h_omega",
    "h_j_rot",
    "h_d_omega",
    "h_mlt_vc",
    "h_d_mix",
)

_AMR_ENTER_HEX = (
    "tau_center",
    "old_J",
    "h_dq",
    "h_dm",
    "h_r",
    "h_lnd",
    "h_lnT",
    "h_lnR",
    "h_L",
    "h_v",
    "h_u",
    "h_energy",
    "h_xa",
    "h_omega",
    "h_j_rot",
)

_AMR_SPLIT_HEX = (
    "dm_i",
    "dm_ip1",
    "r_i",
    "r_ip1",
    "lnd_i",
    "lnd_ip1",
    "lnT_i",
    "lnT_ip1",
    "lnR_i",
    "lnR_ip1",
    "L_i",
    "L_ip1",
    "energy_i",
    "energy_ip1",
    "xa1_i",
    "xa1_ip1",
    "h_dm",
    "h_r",
    "h_lnd",
    "h_lnT",
    "h_lnR",
    "h_L",
    "h_energy",
    "h_xa",
    "h_j_rot",
)

_AMR_MERGE_HEX = (
    "dm_i",
    "r_i",
    "lnd_i",
    "lnT_i",
    "lnR_i",
    "L_i",
    "energy_i",
    "xa1_i",
    "h_dm",
    "h_r",
    "h_lnd",
    "h_lnT",
    "h_lnR",
    "h_L",
    "h_energy",
    "h_xa",
    "h_j_rot",
)

_AMR_EXIT_HEX = (
    "old_J",
    "new_J",
    "h_dq",
    "h_dm",
    "h_r",
    "h_lnd",
    "h_lnT",
    "h_lnR",
    "h_L",
    "h_v",
    "h_u",
    "h_energy",
    "h_xa",
    "h_omega",
    "h_j_rot",
)


@dataclass(frozen=True)
class PhaseTapRecord:
    """One parsed phase-tap record from SPYRES or a MESA overlay."""

    tag: str
    phase: str
    stage: int
    star_id: int
    seq: int
    model_number: int
    kind: str
    meta: tuple[tuple[str, str], ...]
    fields: tuple[tuple[str, str], ...]
    line_no: int


@dataclass(frozen=True)
class TapDivergence:
    """First differing record or field between reference and run phase taps."""

    event_index: int
    stage: int
    star_id: int
    tag: str
    kind: str
    model_number: int
    field: str
    ref_hex: str
    run_hex: str
    ref_val: float | None
    run_val: float | None
    ulp: int | None


@dataclass(frozen=True)
class PhaseTapComparison:
    """Summary of comparing two phase-tap streams."""

    identical: bool
    ref_records: int
    run_records: int
    matched_records: int
    counts_by_tag: dict[str, int]
    first_diff: TapDivergence | None
    reason: str
    status: StatusType = "diverged"


def _norm_hex(tok: str) -> str:
    val = int(tok, 16)
    return f"{val:016X}"


def _is_digest_field(name: str) -> bool:
    return name.startswith("h_")


def _expected_len(parts: list[str], want: int, tag: str, line_no: int) -> None:
    if len(parts) != want:
        raise ValueError(
            f"line {line_no} ({tag}): expected {want} tokens, got {len(parts)}"
        )


def _pair_fields(
    names: tuple[str, ...], tokens: list[str]
) -> tuple[tuple[str, str], ...]:
    return tuple(
        (name, _norm_hex(tok)) for name, tok in zip(names, tokens, strict=True)
    )


def _parse_record(parts: list[str], stage: int, line_no: int) -> PhaseTapRecord:
    tag = parts[0]
    phase = PHASE_TAGS.get(tag)
    if phase is None:
        raise ValueError(f"line {line_no}: unknown record tag {tag!r}")
    star_id = int(parts[1])
    seq = int(parts[2])
    meta: tuple[tuple[str, str], ...]

    if tag in ("RELAX_ENTER", "RELAX_EXIT"):
        _expected_len(parts, 25, tag, line_no)
        meta = (
            ("depth", parts[4]),
            ("nz", parts[6]),
            ("species", parts[7]),
        )
        return PhaseTapRecord(
            tag=tag,
            phase=phase,
            stage=stage,
            star_id=star_id,
            seq=seq,
            model_number=int(parts[5]),
            kind=parts[3],
            meta=meta,
            fields=_pair_fields(_RELAX_BOUNDARY_HEX, parts[8:]),
            line_no=line_no,
        )
    if tag == "RELAX_SUB":
        _expected_len(parts, 24, tag, line_no)
        meta = (("depth", parts[5]), ("nz", parts[7]))
        return PhaseTapRecord(
            tag=tag,
            phase=phase,
            stage=stage,
            star_id=star_id,
            seq=seq,
            model_number=int(parts[6]),
            kind=f"{parts[3]}:{parts[4]}",
            meta=meta,
            fields=_pair_fields(_RELAX_SUB_HEX, parts[8:]),
            line_no=line_no,
        )
    if tag in ("RELAX_ZONE", "REMESH_ZONE", "AMR_ZONE"):
        _expected_len(parts, 17, tag, line_no)
        meta = (("nz", parts[5]), ("k", parts[6]))
        return PhaseTapRecord(
            tag=tag,
            phase=phase,
            stage=stage,
            star_id=star_id,
            seq=seq,
            model_number=int(parts[4]),
            kind=parts[3],
            meta=meta,
            fields=_pair_fields(_ZONE_HEX, parts[7:]),
            line_no=line_no,
        )
    if tag == "REMESH_ENTER":
        _expected_len(parts, 22, tag, line_no)
        meta = (("nz", parts[4]), ("mesh_call_number", parts[5]))
        return PhaseTapRecord(
            tag=tag,
            phase=phase,
            stage=stage,
            star_id=star_id,
            seq=seq,
            model_number=int(parts[3]),
            kind="enter",
            meta=meta,
            fields=_pair_fields(_REMESH_ENTER_HEX, parts[6:]),
            line_no=line_no,
        )
    if tag == "REMESH_PLAN":
        _expected_len(parts, 17, tag, line_no)
        meta = (
            ("nz_old", parts[4]),
            ("nz_new", parts[5]),
            ("mesh_call_number", parts[6]),
            ("n_unchanged", parts[7]),
            ("n_split", parts[8]),
            ("n_merged", parts[9]),
            ("n_revised", parts[10]),
        )
        return PhaseTapRecord(
            tag=tag,
            phase=phase,
            stage=stage,
            star_id=star_id,
            seq=seq,
            model_number=int(parts[3]),
            kind="plan",
            meta=meta,
            fields=_pair_fields(_REMESH_PLAN_HEX, parts[11:]),
            line_no=line_no,
        )
    if tag == "REMESH_SUB":
        _expected_len(parts, 22, tag, line_no)
        meta = (("nz", parts[5]), ("mesh_call_number", parts[6]))
        return PhaseTapRecord(
            tag=tag,
            phase=phase,
            stage=stage,
            star_id=star_id,
            seq=seq,
            model_number=int(parts[3]),
            kind=parts[4],
            meta=meta,
            fields=_pair_fields(_REMESH_SUB_HEX, parts[7:]),
            line_no=line_no,
        )
    if tag == "REMESH_EXIT":
        _expected_len(parts, 21, tag, line_no)
        meta = (("nz", parts[4]), ("mesh_call_number", parts[5]))
        return PhaseTapRecord(
            tag=tag,
            phase=phase,
            stage=stage,
            star_id=star_id,
            seq=seq,
            model_number=int(parts[3]),
            kind="exit",
            meta=meta,
            fields=_pair_fields(_REMESH_EXIT_HEX, parts[6:]),
            line_no=line_no,
        )
    if tag == "AMR_ENTER":
        _expected_len(parts, 21, tag, line_no)
        meta = (("nz", parts[4]), ("mesh_call_number", parts[5]))
        return PhaseTapRecord(
            tag=tag,
            phase=phase,
            stage=stage,
            star_id=star_id,
            seq=seq,
            model_number=int(parts[3]),
            kind="enter",
            meta=meta,
            fields=_pair_fields(_AMR_ENTER_HEX, parts[6:]),
            line_no=line_no,
        )
    if tag == "AMR_SPLIT":
        _expected_len(parts, 34, tag, line_no)
        meta = (
            ("iter", parts[5]),
            ("i_split", parts[6]),
            ("nz_before", parts[7]),
            ("nz_after", parts[8]),
        )
        return PhaseTapRecord(
            tag=tag,
            phase=phase,
            stage=stage,
            star_id=star_id,
            seq=seq,
            model_number=int(parts[3]),
            kind=parts[4],
            meta=meta,
            fields=_pair_fields(_AMR_SPLIT_HEX, parts[9:]),
            line_no=line_no,
        )
    if tag == "AMR_MERGE":
        _expected_len(parts, 26, tag, line_no)
        meta = (
            ("iter", parts[5]),
            ("i_merge", parts[6]),
            ("nz_before", parts[7]),
            ("nz_after", parts[8]),
        )
        return PhaseTapRecord(
            tag=tag,
            phase=phase,
            stage=stage,
            star_id=star_id,
            seq=seq,
            model_number=int(parts[3]),
            kind=parts[4],
            meta=meta,
            fields=_pair_fields(_AMR_MERGE_HEX, parts[9:]),
            line_no=line_no,
        )
    _expected_len(parts, 24, tag, line_no)
    meta = (
        ("nz_old", parts[4]),
        ("nz_new", parts[5]),
        ("num_split", parts[6]),
        ("num_merge", parts[7]),
        ("mesh_call_number", parts[8]),
    )
    return PhaseTapRecord(
        tag=tag,
        phase=phase,
        stage=stage,
        star_id=star_id,
        seq=seq,
        model_number=int(parts[3]),
        kind="exit",
        meta=meta,
        fields=_pair_fields(_AMR_EXIT_HEX, parts[9:]),
        line_no=line_no,
    )


def parse_phase_tap_text(text: str) -> tuple[PhaseTapRecord, ...]:
    """Parse phase-tap records from text."""
    records: list[PhaseTapRecord] = []
    stage = 0
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == "RUN":
            stage += 1
            continue
        parts = line.split()
        cur_stage = stage if stage > 0 else 1
        records.append(_parse_record(parts, cur_stage, line_no))
    return tuple(records)


def parse_phase_tap(source: str | pathlib.Path) -> tuple[PhaseTapRecord, ...]:
    """Parse phase-tap records from a file path or raw text."""
    if isinstance(source, pathlib.Path):
        return parse_phase_tap_text(source.read_text(encoding="utf-8"))
    if "\n" not in source and pathlib.Path(source).is_file():
        return parse_phase_tap_text(
            pathlib.Path(source).read_text(encoding="utf-8")
        )
    return parse_phase_tap_text(source)


def _compare_hex(
    name: str, ref_hex: str, run_hex: str, allow_signed_zero: bool
) -> tuple[bool, float | None, float | None, int | None]:
    if ref_hex == run_hex:
        return True, None, None, 0
    if _is_digest_field(name):
        return False, None, None, None
    ref_bits = int(ref_hex, 16)
    run_bits = int(run_hex, 16)
    ref_val = bits_to_float(ref_bits)
    run_val = bits_to_float(run_bits)
    if allow_signed_zero and ref_val == 0.0 and run_val == 0.0:
        return True, ref_val, run_val, 0
    return False, ref_val, run_val, ulp_distance(ref_bits, run_bits)


def compare_phase_taps(
    ref: Sequence[PhaseTapRecord] | pathlib.Path | str,
    run: Sequence[PhaseTapRecord] | pathlib.Path | str,
    *,
    phases: set[str] | None = None,
    ignore_fields: set[str] | None = None,
    allow_signed_zero: bool = False,
    prefix_only: bool = False,
) -> PhaseTapComparison:
    """Compare two phase-tap streams event by event in IEEE-754 hex.

    When ``prefix_only`` is True and the leading prefix matches, returns
    ``status="prefix_identical"`` with ``identical=False`` so partial traces are
    distinguished from full bit-identical runs.
    """
    ref_recs = (
        parse_phase_tap(ref)
        if isinstance(ref, (pathlib.Path, str))
        else tuple(ref)
    )
    run_recs = (
        parse_phase_tap(run)
        if isinstance(run, (pathlib.Path, str))
        else tuple(run)
    )
    if phases is not None:
        ref_recs = tuple(r for r in ref_recs if r.phase in phases)
        run_recs = tuple(r for r in run_recs if r.phase in phases)
    ignored = ignore_fields or set()

    counts: dict[str, int] = {}
    limit = min(len(ref_recs), len(run_recs))
    for idx in range(limit):
        a = ref_recs[idx]
        b = run_recs[idx]
        if (a.star_id, a.tag, a.kind, a.model_number) != (
            b.star_id,
            b.tag,
            b.kind,
            b.model_number,
        ):
            diff = TapDivergence(
                event_index=idx,
                stage=a.stage,
                star_id=a.star_id,
                tag=a.tag,
                kind=a.kind,
                model_number=a.model_number,
                field="event_identity",
                ref_hex=f"star={a.star_id} {a.tag}:{a.kind}@m{a.model_number}",
                run_hex=f"star={b.star_id} {b.tag}:{b.kind}@m{b.model_number}",
                ref_val=None,
                run_val=None,
                ulp=None,
            )
            return PhaseTapComparison(
                identical=False,
                ref_records=len(ref_recs),
                run_records=len(run_recs),
                matched_records=idx,
                counts_by_tag=counts,
                first_diff=diff,
                reason="record identity mismatch",
            )
        for (mk, mv), (_, rv) in zip(a.meta, b.meta, strict=True):
            if mk in ignored:
                continue
            if mv != rv:
                diff = TapDivergence(
                    event_index=idx,
                    stage=a.stage,
                    star_id=a.star_id,
                    tag=a.tag,
                    kind=a.kind,
                    model_number=a.model_number,
                    field=mk,
                    ref_hex=mv,
                    run_hex=rv,
                    ref_val=None,
                    run_val=None,
                    ulp=None,
                )
                return PhaseTapComparison(
                    identical=False,
                    ref_records=len(ref_recs),
                    run_records=len(run_recs),
                    matched_records=idx,
                    counts_by_tag=counts,
                    first_diff=diff,
                    reason=f"metadata mismatch in {mk}",
                )
        for (fk, ref_hex), (_, run_hex) in zip(a.fields, b.fields, strict=True):
            if fk in ignored:
                continue
            ok, ref_val, run_val, ulp = _compare_hex(
                fk, ref_hex, run_hex, allow_signed_zero
            )
            if not ok:
                diff = TapDivergence(
                    event_index=idx,
                    stage=a.stage,
                    star_id=a.star_id,
                    tag=a.tag,
                    kind=a.kind,
                    model_number=a.model_number,
                    field=fk,
                    ref_hex=ref_hex,
                    run_hex=run_hex,
                    ref_val=ref_val,
                    run_val=run_val,
                    ulp=ulp,
                )
                return PhaseTapComparison(
                    identical=False,
                    ref_records=len(ref_recs),
                    run_records=len(run_recs),
                    matched_records=idx,
                    counts_by_tag=counts,
                    first_diff=diff,
                    reason=f"value mismatch in {fk}",
                )
        counts[a.tag] = counts.get(a.tag, 0) + 1

    if not prefix_only and len(ref_recs) != len(run_recs):
        extra_src = (
            ref_recs[limit] if len(ref_recs) > limit else run_recs[limit]
        )
        diff = TapDivergence(
            event_index=limit,
            stage=extra_src.stage,
            star_id=extra_src.star_id,
            tag=extra_src.tag,
            kind=extra_src.kind,
            model_number=extra_src.model_number,
            field="record_count",
            ref_hex=str(len(ref_recs)),
            run_hex=str(len(run_recs)),
            ref_val=None,
            run_val=None,
            ulp=None,
        )
        return PhaseTapComparison(
            identical=False,
            ref_records=len(ref_recs),
            run_records=len(run_recs),
            matched_records=limit,
            counts_by_tag=counts,
            first_diff=diff,
            reason="record count mismatch",
            status="diverged",
        )

    if prefix_only:
        return PhaseTapComparison(
            identical=False,
            ref_records=len(ref_recs),
            run_records=len(run_recs),
            matched_records=limit,
            counts_by_tag=counts,
            first_diff=None,
            reason="prefix_identical",
            status="prefix_identical",
        )

    return PhaseTapComparison(
        identical=True,
        ref_records=len(ref_recs),
        run_records=len(run_recs),
        matched_records=limit,
        counts_by_tag=counts,
        first_diff=None,
        reason="bit-identical",
        status="bit-identical",
    )


def _json_float(val: float | None) -> float | str | None:
    if val is None or math.isfinite(val):
        return val
    return str(val)


def comparison_to_dict(cmp: PhaseTapComparison) -> dict[str, object]:
    """Serialize a :class:`PhaseTapComparison` into JSON-safe primitives."""
    diff_dict: dict[str, object] | None = None
    if cmp.first_diff is not None:
        d = cmp.first_diff
        diff_dict = {
            "event_index": d.event_index,
            "stage": d.stage,
            "star_id": d.star_id,
            "tag": d.tag,
            "kind": d.kind,
            "model_number": d.model_number,
            "field": d.field,
            "ref_hex": d.ref_hex,
            "run_hex": d.run_hex,
            "ref_val": _json_float(d.ref_val),
            "run_val": _json_float(d.run_val),
            "ulp": d.ulp,
        }
    return {
        "status": cmp.status,
        "identical": cmp.identical,
        "ref_records": cmp.ref_records,
        "run_records": cmp.run_records,
        "matched_records": cmp.matched_records,
        "counts_by_tag": dict(cmp.counts_by_tag),
        "reason": cmp.reason,
        "first_diff": diff_dict,
    }


def format_report(cmp: PhaseTapComparison) -> str:
    """Format a human-readable phase-tap comparison report."""
    lines = [
        f"status: {cmp.reason} "
        f"(matched {cmp.matched_records}; "
        f"ref={cmp.ref_records}, run={cmp.run_records})"
    ]
    if cmp.counts_by_tag:
        summary = ", ".join(
            f"{tag}={n}" for tag, n in sorted(cmp.counts_by_tag.items())
        )
        lines.append(f"matched_tags: {summary}")
    if cmp.first_diff is not None:
        d = cmp.first_diff
        lines.append(
            f"first_diff: event={d.event_index} stage={d.stage} "
            f"star={d.star_id} {d.tag}:{d.kind} model={d.model_number} "
            f"field={d.field}"
        )
        lines.append(
            f"  ref: {d.ref_hex}"
            + (f" ({d.ref_val!r})" if d.ref_val is not None else "")
        )
        lines.append(
            f"  run: {d.run_hex}"
            + (f" ({d.run_val!r})" if d.run_val is not None else "")
        )
        if d.ulp is not None:
            lines.append(f"  ulp: {d.ulp}")
    return "\n".join(lines)


class _ArgParser(argparse.ArgumentParser):
    """Map CLI argument errors to exit ``1`` instead of ``2``."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for comparing two ``.phasetap`` files.

    Returns ``0`` on full ``bit-identical`` streams, ``3``
    (``EXIT_PARTIAL_IDENTICAL``) when ``--prefix-only`` matches, ``2`` on
    any value, digest, count, or identity mismatch, and ``1`` on I/O, parse,
    or argument errors.
    """
    parser = _ArgParser(
        prog="python -m spyres.testing.compare.phase_tap_compare",
        description="Compare SPYRES and MESA phase-tap outputs bit for bit.",
    )
    parser.add_argument("ref", type=pathlib.Path, help="Reference phase tap.")
    parser.add_argument("run", type=pathlib.Path, help="Run phase tap.")
    parser.add_argument(
        "--phases",
        default=None,
        help="Comma-separated phases to compare (relax,remesh,amr).",
    )
    parser.add_argument(
        "--ignore",
        default=None,
        help="Comma-separated field names to ignore (e.g. time,h_omega).",
    )
    parser.add_argument(
        "--prefix-only",
        action="store_true",
        help="Compare only min(ref, run) leading records.",
    )
    parser.add_argument(
        "--allow-signed-zero",
        action="store_true",
        help="Treat +0.0 and -0.0 scalars as matching.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of text.",
    )
    args = parser.parse_args(argv)
    phases = (
        {p.strip() for p in args.phases.split(",") if p.strip()}
        if args.phases
        else None
    )
    ignore = (
        {f.strip() for f in args.ignore.split(",") if f.strip()}
        if args.ignore
        else None
    )
    try:
        cmp = compare_phase_taps(
            args.ref,
            args.run,
            phases=phases,
            ignore_fields=ignore,
            allow_signed_zero=args.allow_signed_zero,
            prefix_only=args.prefix_only,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    if args.json:
        print(json.dumps(comparison_to_dict(cmp), indent=2, allow_nan=False))
    else:
        print(format_report(cmp))
    if cmp.status == "bit-identical":
        return 0
    if cmp.status == "prefix_identical":
        return EXIT_PARTIAL_IDENTICAL
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
