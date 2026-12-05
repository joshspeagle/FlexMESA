# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for parsing and comparing SPYRES_PHASE_TAP outputs."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

from spyres.testing.compare import phase_tap_compare as ptc


def _hex(n: int) -> str:
    return f"{n:016X}"


def _valid_stream() -> str:
    h17 = " ".join([_hex(0x3FF0000000000000)] * 17)
    h16 = " ".join([_hex(0x3FF0000000000000)] * 16)
    h15 = " ".join([_hex(0x3FF0000000000000)] * 15)
    h13 = " ".join([_hex(0x3FF0000000000000)] * 13)
    h10 = " ".join([_hex(0x3FF0000000000000)] * 10)
    h6 = " ".join([_hex(i + 1) for i in range(6)])
    h25 = " ".join([_hex(0x3FF0000000000000)] * 25)
    return "\n".join(
        [
            "# phase_tap_format: 1",
            "RUN",
            f"RELAX_ENTER 1 1 star_cut 1 10 4 2 {h17}",
            f"RELAX_SUB 1 2 star_cut cut_pre 1 10 4 {h16}",
            f"RELAX_ZONE 1 3 RELAX_ENTER 10 4 1 {h10}",
            f"RELAX_EXIT 1 4 star_cut 1 10 4 2 {h17}",
            "RUN",
            f"REMESH_ENTER 1 5 11 4 1 {h16}",
            f"REMESH_PLAN 1 6 11 4 6 1 2 1 2 1 {h6}",
            f"REMESH_SUB 1 7 11 post_lnr_lnd 6 1 {h15}",
            f"REMESH_SUB 1 8 11 post_lnt 6 1 {h15}",
            f"REMESH_EXIT 1 9 11 6 1 {h15}",
            f"REMESH_ZONE 1 10 REMESH_EXIT 11 6 6 {h10}",
            f"AMR_ENTER 1 11 12 6 2 0000000000000000 0000000000000000 {h13}",
            f"AMR_SPLIT 1 12 12 iter 1 3 6 7 {h25}",
            f"AMR_MERGE 1 13 12 emerg 1 2 7 6 {h17}",
            f"AMR_EXIT 1 14 12 6 6 1 1 3 {h15}",
            f"AMR_ZONE 1 15 AMR_EXIT 12 6 1 {h10}",
        ]
    )


def test_parse_and_compare_identical_across_all_record_types() -> None:
    text = _valid_stream()
    recs = ptc.parse_phase_tap_text(text)
    assert len(recs) == 15
    assert recs[0].stage == 1
    assert recs[4].stage == 2
    cmp = ptc.compare_phase_taps(text, text)
    assert cmp.identical
    assert cmp.status == "bit-identical"
    assert cmp.matched_records == 15
    assert cmp.first_diff is None
    assert cmp.counts_by_tag["AMR_SPLIT"] == 1
    assert "bit-identical" in ptc.format_report(cmp)


def test_reports_first_scalar_ulp_and_digest_differences() -> None:
    ref = _valid_stream()
    lines = ref.splitlines()
    # Bump 1 ULP on scalar dt_next in RELAX_SUB (token index 13).
    parts = lines[3].split()
    parts[13] = _hex(0x3FF0000000000001)
    run_scalar = "\n".join([*lines[:3], " ".join(parts), *lines[4:]])
    cmp_scalar = ptc.compare_phase_taps(ref, run_scalar)
    assert not cmp_scalar.identical
    assert cmp_scalar.first_diff is not None
    assert cmp_scalar.first_diff.field == "dt_next"
    assert cmp_scalar.first_diff.ulp == 1
    assert cmp_scalar.first_diff.ref_val == 1.0

    # Flip 1 bit in h_dq_new digest on REMESH_PLAN (token index 12).
    lines2 = ref.splitlines()
    parts2 = lines2[8].split()
    parts2[12] = _hex(int(parts2[12], 16) ^ 1)
    run_hash = "\n".join([*lines2[:8], " ".join(parts2), *lines2[9:]])
    cmp_hash = ptc.compare_phase_taps(ref, run_hash)
    assert not cmp_hash.identical
    assert cmp_hash.first_diff is not None
    assert cmp_hash.first_diff.field == "h_dq_new"
    assert cmp_hash.first_diff.ulp is None


def test_filters_and_signed_zero_and_prefix_mode() -> None:
    ref = _valid_stream()
    lines = ref.splitlines()
    # Flip -0.0 in AMR_ENTER tau_center (token index 6).
    amr_idx = next(
        i for i, line in enumerate(lines) if line.startswith("AMR_ENTER ")
    )
    parts = lines[amr_idx].split()
    parts[6] = "8000000000000000"
    run = "\n".join([*lines[:amr_idx], " ".join(parts), *lines[amr_idx + 1 :]])

    assert not ptc.compare_phase_taps(ref, run).identical
    assert ptc.compare_phase_taps(ref, run, allow_signed_zero=True).identical
    assert ptc.compare_phase_taps(
        ref, run, phases={"relax", "remesh"}
    ).identical
    assert ptc.compare_phase_taps(
        ref, run, ignore_fields={"tau_center"}
    ).identical

    truncated = "\n".join(lines[:-2])
    cmp_full = ptc.compare_phase_taps(ref, truncated)
    assert not cmp_full.identical
    assert cmp_full.status == "diverged"
    cmp_prefix = ptc.compare_phase_taps(ref, truncated, prefix_only=True)
    assert not cmp_prefix.identical
    assert cmp_prefix.status == "prefix_identical"
    assert cmp_prefix.reason == "prefix_identical"
    assert cmp_prefix.first_diff is None
    assert "status: prefix_identical" in ptc.format_report(cmp_prefix)


def test_cli_exit_codes_and_json_output(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ref_p = tmp_path / "ref.phasetap"
    run_p = tmp_path / "run.phasetap"
    trunc_p = tmp_path / "trunc.phasetap"
    ref_p.write_text(_valid_stream(), encoding="utf-8")
    run_p.write_text(_valid_stream(), encoding="utf-8")
    trunc_p.write_text(
        "\n".join(_valid_stream().splitlines()[:-2]), encoding="utf-8"
    )

    assert ptc.main([str(ref_p), str(run_p), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["identical"] is True
    assert payload["status"] == "bit-identical"

    assert ptc.main([str(ref_p), str(trunc_p), "--prefix-only", "--json"]) == 3
    prefix_payload = json.loads(capsys.readouterr().out)
    assert prefix_payload["identical"] is False
    assert prefix_payload["status"] == "prefix_identical"
    assert ptc.EXIT_PARTIAL_IDENTICAL == 3

    lines = _valid_stream().splitlines()
    lines[2] = lines[2].replace("star_cut", "entropy")
    run_p.write_text("\n".join(lines), encoding="utf-8")
    assert ptc.main([str(ref_p), str(run_p)]) == 2
    out = capsys.readouterr().out
    assert "event_identity" in out

    assert ptc.main([str(tmp_path / "missing.phasetap"), str(run_p)]) == 1
    with pytest.raises(SystemExit) as exc:
        ptc.main([])
    assert exc.value.code == 1


def test_module_entrypoint_has_no_runpy_warning(
    tmp_path: pathlib.Path,
) -> None:
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "MPLCONFIGDIR": str(tmp_path / "mpl"),
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "spyres.testing.compare.phase_tap_compare",
            "--help",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "RuntimeWarning" not in proc.stderr
