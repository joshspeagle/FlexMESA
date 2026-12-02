# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and CLI tests for bitwise ``.mod`` comparison (`flexmesa diff mod`)."""

from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from flexmesa import cli
from flexmesa.testing import mod_compare

pytestmark = pytest.mark.invariant


def _make_mod_text(
    *,
    file_type: int = 36,
    comments: tuple[str, ...] = ("! note: initial lines can contain comments",),
    extra_headers: tuple[str, ...] = (),
    columns: tuple[str, ...] = (
        "lnd",
        "lnT",
        "lnR",
        "L",
        "dq",
        "mlt_vc",
        "h1",
        "he4",
    ),
    rows: list[tuple[int, list[str]]] | None = None,
    n_shells: int | None = None,
    previous_block: str = "",
    use_d_exp: bool = True,
) -> str:
    """Build a synthetic MESA-style ASCII ``.mod`` payload."""
    sep = "D" if use_d_exp else "E"
    if rows is None:
        rows = [
            (
                1,
                [
                    f"-2.1000000000000000{sep}+01",
                    f"9.8000000000000000{sep}+00",
                    f"2.6000000000000000{sep}+01",
                    f"1.1000000000000000{sep}+37",
                    f"5.0000000000000000{sep}-01",
                    f"0.0000000000000000{sep}+00",
                    f"7.0000000000000000{sep}-01",
                    f"2.8000000000000000{sep}-01",
                ],
            ),
            (
                2,
                [
                    f"-1.9000000000000000{sep}+01",
                    f"1.0200000000000000{sep}+01",
                    f"2.5500000000000000{sep}+01",
                    f"1.2000000000000000{sep}+37",
                    f"5.0000000000000000{sep}-01",
                    f"1.2500000000000000{sep}+03",
                    f"7.0000000000000000{sep}-01",
                    f"2.8000000000000000{sep}-01",
                ],
            ),
        ]
    eff_nz = len(rows) if n_shells is None else n_shells
    lines: list[str] = list(comments)
    lines.append(f"{file_type:14d} -- model for mesa/star, cgs units.")
    lines.append("")
    lines.extend(
        [
            "                  version_number   'r26.4.1'",
            f"                          M/Msun      1.0000000000000000{sep}+00",
            "                    model_number                            12",
            f"                        star_age      4.5000000000000000{sep}+09",
            f"                       initial_z      2.0000000000000000{sep}-02",
            f"                        n_shells      {eff_nz:26d}",
            "                        net_name   'basic.net'",
            "                         species                               2",
            *extra_headers,
            "",
        ]
    )
    lines.append("  ".join(columns))
    for k, vals in rows:
        lines.append(f"{k:5d}  " + "  ".join(vals))
    if previous_block:
        lines.append("")
        lines.append(previous_block)
    return "\n".join(lines) + "\n"


def test_identical_mod_and_fortran_d_vs_e_exponents_match_bitwise() -> None:
    """Equivalent ``D`` and ``E`` notation and comment diffs match bitwise."""
    prev_a = "\n".join(
        [
            "        previous model",
            "",
            "               previous n_shells                             2",
            "           previous mass (grams)      1.9884000000000000D+33",
            "              timestep (seconds)      3.1557600000000000D+10",
            "               dt_next (seconds)      6.3115200000000000D+10",
        ]
    )
    prev_b = prev_a.replace("D+", "E+")
    txt_a = _make_mod_text(
        comments=("! MESA original", "!"),
        previous_block=prev_a,
        use_d_exp=True,
    )
    txt_b = _make_mod_text(
        comments=("! FlexMESA math_backend: strict",),
        previous_block=prev_b,
        use_d_exp=False,
    )
    mod_a = mod_compare.parse_mod(txt_a)
    mod_b = mod_compare.parse_mod(txt_b)
    cmp = mod_compare.compare_mods(mod_a, mod_b)
    assert cmp.is_identical is True
    assert cmp.zones_diff.first_diff is None
    assert "bit-identical" in mod_compare.format_report(cmp)


def test_multi_pair_headers_inline_comments_and_bare_exponents() -> None:
    """Handle multi-pair headers, ``!`` comments, and missing-``E`` floats."""
    txt_a = _make_mod_text(
        extra_headers=(
            "   xmstar      1.20D+30  ! above core (g):  2.59D-01  5.15D+32",
            "   cumulative_error/total_energy     -4.0D-03  "
            "log_rel_run_E_err     -2.3D+00",
        ),
        rows=[
            (
                1,
                [
                    "-1.5000000000000000-102",
                    "9.8D+00",
                    "2.6D+01",
                    "1.1D+37",
                    "5.0D-01",
                    "2.5+101",
                    "7.0D-01",
                    "2.8D-01",
                ],
            )
        ],
    )
    mod_a = mod_compare.parse_mod(txt_a)
    assert math.isclose(
        mod_a.properties["xmstar"].float_val or 0.0, 1.2e30, rel_tol=0.0
    )
    assert "cumulative_error/total_energy" in mod_a.properties
    assert "log_rel_run_E_err" in mod_a.properties
    assert math.isclose(
        mod_a.properties["log_rel_run_E_err"].float_val or 0.0,
        -2.3,
        rel_tol=0.0,
    )
    assert mod_a.zones.values["lnd"][0] == -1.5e-102
    assert mod_a.zones.values["mlt_vc"][0] == 2.5e101


def test_signed_zero_bit_diff_and_allow_signed_zero_waiver() -> None:
    """Catch ``-0.0`` vs ``+0.0`` by default and waive cleanly on opt-in."""
    txt_pos = _make_mod_text(
        extra_headers=("   tau_factor      0.0000000000000000D+00",),
    )
    txt_neg = txt_pos.replace(
        "0.0000000000000000D+00", "-0.0000000000000000D+00"
    )

    ma = mod_compare.parse_mod(txt_pos)
    mb = mod_compare.parse_mod(txt_neg)

    strict_cmp = mod_compare.compare_mods(ma, mb, allow_signed_zero=False)
    assert strict_cmp.is_identical is False
    assert len(strict_cmp.header_diff.value_diffs) == 1
    assert strict_cmp.header_diff.value_diffs[0].signed_zero_only is True
    assert strict_cmp.header_diff.value_diffs[0].ulps == 1
    fd = strict_cmp.zones_diff.first_diff
    assert fd is not None
    assert (fd.zone, fd.column, fd.ulps) == (1, "mlt_vc", 1)
    assert fd.bits_a == 0
    assert fd.bits_b == (1 << 63)

    waived_cmp = mod_compare.compare_mods(ma, mb, allow_signed_zero=True)
    assert waived_cmp.is_identical is True
    assert waived_cmp.signed_zero_waived_total == 2
    assert "signed-zero waived" in mod_compare.format_report(waived_cmp)


def test_nan_diff_reports_none_ulps_and_valid_json() -> None:
    """``NaN`` differences produce valid RFC-8259 JSON with ``ulps=None``."""
    txt_a = _make_mod_text()
    txt_b = txt_a.replace("1.2500000000000000D+03", "NaN")
    cmp = mod_compare.compare_mods(
        mod_compare.parse_mod(txt_a), mod_compare.parse_mod(txt_b)
    )
    assert cmp.is_identical is False
    fd = cmp.zones_diff.first_diff
    assert fd is not None
    assert (fd.zone, fd.column, fd.ulps) == (2, "mlt_vc", None)
    assert cmp.zones_diff.column_diffs[0].has_nan is True
    payload = mod_compare.comparison_to_dict(cmp)
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["zones"]["first_diff"]["b"] == "NaN"
    assert decoded["zones"]["first_diff"]["ulps"] is None
    mod_nan = mod_compare.parse_mod(txt_b)
    assert mod_compare.compare_mods(mod_nan, mod_nan).is_identical is True


def test_one_ulp_localization_picks_earliest_zone_across_columns() -> None:
    """``first_diff`` selects the earliest differing 1-based zone row."""
    one = 9.8
    one_plus = math.nextafter(one, math.inf)
    two = -19.0
    two_plus = math.nextafter(two, math.inf)

    txt_a = _make_mod_text(
        rows=[
            (
                1,
                [
                    f"{two:.16e}",
                    f"{one:.16e}",
                    "2.6e+01",
                    "1.1e+37",
                    "0.3",
                    "0.0",
                    "0.7",
                    "0.3",
                ],
            ),
            (
                2,
                [
                    f"{two:.16e}",
                    f"{one:.16e}",
                    "2.5e+01",
                    "1.1e+37",
                    "0.3",
                    "0.0",
                    "0.7",
                    "0.3",
                ],
            ),
            (
                3,
                [
                    f"{two:.16e}",
                    f"{one:.16e}",
                    "2.4e+01",
                    "1.1e+37",
                    "0.4",
                    "0.0",
                    "0.7",
                    "0.3",
                ],
            ),
        ]
    )
    txt_b = _make_mod_text(
        rows=[
            (
                1,
                [
                    f"{two:.16e}",
                    f"{one:.16e}",
                    "2.6e+01",
                    "1.1e+37",
                    "0.3",
                    "0.0",
                    "0.7",
                    "0.3",
                ],
            ),
            (
                2,
                [
                    f"{two:.16e}",
                    f"{one_plus:.16e}",
                    "2.5e+01",
                    "1.1e+37",
                    "0.3",
                    "0.0",
                    "0.7",
                    "0.3",
                ],
            ),
            (
                3,
                [
                    f"{two_plus:.16e}",
                    f"{one:.16e}",
                    "2.4e+01",
                    "1.1e+37",
                    "0.4",
                    "0.0",
                    "0.7",
                    "0.3",
                ],
            ),
        ]
    )
    cmp = mod_compare.compare_mods(
        mod_compare.parse_mod(txt_a), mod_compare.parse_mod(txt_b)
    )
    fd = cmp.zones_diff.first_diff
    assert fd is not None
    assert (fd.zone, fd.column, fd.ulps) == (2, "lnT", 1)
    by_col = {cd.column: cd for cd in cmp.zones_diff.column_diffs}
    assert by_col["lnd"].first_zone == 3
    assert by_col["lnd"].max_ulps == 1
    assert by_col["lnT"].first_zone == 2


def test_non_lnd_leading_column_and_rsp_file_type_flags() -> None:
    """Parse models without leading ``lnd`` and decode ``file_type`` diffs."""
    txt_a = _make_mod_text(
        file_type=32776,
        columns=("rho", "T", "r", "et_RSP", "L", "dq", "h1", "he4"),
    )
    txt_b = _make_mod_text(
        file_type=32808,
        columns=("rho", "T", "r", "et_RSP", "L", "dq", "h1", "he4"),
    )
    mod_a = mod_compare.parse_mod(txt_a)
    assert mod_a.zones.columns[0] == "rho"
    assert mod_compare.decode_file_type_bits(32776) == ("v", "RSP")
    cmp = mod_compare.compare_mods(mod_a, mod_compare.parse_mod(txt_b))
    assert cmp.is_identical is False
    assert cmp.file_type_flag_diffs == ("+mlt_vc",)


def test_column_reorder_missing_extra_and_nz_mismatch() -> None:
    """Still compare shared columns cleanly when ``nz`` or columns differ."""
    txt_a = _make_mod_text(
        columns=("lnd", "lnT", "lnR", "L", "dq", "mlt_vc", "h1", "he4"),
        rows=[
            (1, ["1.0", "2.0", "3.0", "4.0", "0.5", "0.0", "0.7", "0.3"]),
            (2, ["1.1", "2.1", "3.1", "4.1", "0.5", "0.0", "0.7", "0.3"]),
        ],
    )
    txt_b = _make_mod_text(
        columns=("lnd", "lnR", "lnT", "L", "dq", "h1", "he4", "c12"),
        rows=[
            (1, ["1.0", "3.0", "2.5", "4.0", "0.5", "0.7", "0.3", "0.0"]),
        ],
    )
    cmp = mod_compare.compare_mods(
        mod_compare.parse_mod(txt_a), mod_compare.parse_mod(txt_b)
    )
    assert cmp.is_identical is False
    zd = cmp.zones_diff
    assert (zd.nz_a, zd.nz_b) == (2, 1)
    assert zd.columns_only_in_a == ("mlt_vc",)
    assert zd.columns_only_in_b == ("c12",)
    assert zd.columns_order_equal is False
    assert zd.first_diff is not None
    assert (zd.first_diff.zone, zd.first_diff.column) == (1, "lnT")


def test_structured_previous_model_properties_and_embedded_zones() -> None:
    """Compare structured ``previous model`` properties and zone tables."""
    prev_a = "\n".join(
        [
            "        previous model",
            "",
            "               previous n_shells                             2",
            "           previous mass (grams)      1.9884000000000000D+33",
            "              timestep (seconds)      1.0000000000000000D+10",
            "               dt_next (seconds)      2.0000000000000000D+10",
            "",
            "  lnd  lnT  h1",
            "    1  -1.7000000000000000E+01  8.5000000000000000E+00  7.0E-01",
            "    2  -1.6000000000000000E+01  8.6000000000000000E+00  7.0E-01",
        ]
    )
    prev_b = prev_a.replace(
        "1.0000000000000000D+10", "1.0000000000000002D+10"
    ).replace("-1.6000000000000000E+01", "-1.6000000000000004E+01")

    cmp = mod_compare.compare_mods(
        mod_compare.parse_mod(
            _make_mod_text(file_type=40, previous_block=prev_a)
        ),
        mod_compare.parse_mod(
            _make_mod_text(file_type=40, previous_block=prev_b)
        ),
    )
    assert cmp.is_identical is False
    assert cmp.zones_diff.first_diff is None
    assert cmp.previous_diff.present_a and cmp.previous_diff.present_b
    assert cmp.previous_diff.has_zones_a and cmp.previous_diff.has_zones_b
    assert len(cmp.previous_diff.header_diff.value_diffs) == 1
    assert (
        cmp.previous_diff.header_diff.value_diffs[0].key == "timestep (seconds)"
    )
    pzd = cmp.previous_diff.zones_diff
    assert pzd is not None and pzd.first_diff is not None
    assert (
        pzd.first_diff.section,
        pzd.first_diff.zone,
        pzd.first_diff.column,
    ) == (
        "previous",
        2,
        "lnd",
    )


def test_header_key_and_string_diffs_are_reported() -> None:
    """Missing/extra header keys and quoted string diffs set exit 2."""
    txt_a = _make_mod_text(
        extra_headers=("   tau_factor      1.5000000000000000D+00",)
    )
    txt_b = _make_mod_text(
        extra_headers=("   opacity_factor  2.0000000000000000D+00",)
    ).replace("'basic.net'", "'approx21.net'")
    cmp = mod_compare.compare_mods(
        mod_compare.parse_mod(txt_a), mod_compare.parse_mod(txt_b)
    )
    assert cmp.is_identical is False
    assert cmp.header_diff.only_in_a == ("tau_factor",)
    assert cmp.header_diff.only_in_b == ("opacity_factor",)
    assert [d.key for d in cmp.header_diff.value_diffs] == ["net_name"]


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "not_an_int -- model for mesa/star",
        _make_mod_text(n_shells=3),
        _make_mod_text(
            columns=("lnd", "lnd", "lnT", "L", "dq", "v", "h1", "he4")
        ),
    ],
)
def test_malformed_mod_raises_parse_error(bad_text: str) -> None:
    """Reject empty, non-integer ``file_type``, truncated, or dup-col inputs."""
    with pytest.raises(mod_compare.ModParseError):
        mod_compare.parse_mod(bad_text)


def test_cli_flexmesa_diff_mod_exit_codes_and_json_out(
    tmp_path: pathlib.Path,
) -> None:
    """Verify ``flexmesa diff mod`` exit codes ``0``, ``2``, ``1`` and JSON."""
    a_path = tmp_path / "a.mod"
    b_path = tmp_path / "b.mod"
    z_path = tmp_path / "neg_zero.mod"
    json_path = tmp_path / "report.json"

    txt_a = _make_mod_text()
    txt_z = txt_a.replace("0.0000000000000000D+00", "-0.0000000000000000D+00")
    txt_b = txt_a.replace("9.8000000000000000D+00", "9.8000000000000018D+00")

    a_path.write_text(txt_a, encoding="utf-8")
    z_path.write_text(txt_z, encoding="utf-8")
    b_path.write_text(txt_b, encoding="utf-8")

    assert cli.main(["diff", "mod", str(a_path), str(a_path)]) == 0
    assert (
        cli.main(
            [
                "diff",
                "mod",
                str(a_path),
                str(b_path),
                "--json-out",
                str(json_path),
            ]
        )
        == 2
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == "differs"
    assert payload["zones"]["first_diff"]["column"] == "lnT"

    assert cli.main(["diff", "mod", str(a_path), str(z_path)]) == 2
    assert (
        cli.main(
            ["diff", "mod", str(a_path), str(z_path), "--allow-signed-zero"]
        )
        == 0
    )
    assert cli.main(["diff", "mod", str(a_path), str(tmp_path / "no.mod")]) == 1


def test_module_entrypoint_runs_without_runtime_warning(
    tmp_path: pathlib.Path,
) -> None:
    """Verify ``python -m flexmesa.testing.mod_compare`` raises no warnings."""
    a_path = tmp_path / "a.mod"
    a_path.write_text(_make_mod_text(), encoding="utf-8")
    env = os.environ.copy()
    env["FLEXMESA_WORKER_RUST_ONLY"] = "1"
    repo_src = str(pathlib.Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = (
        f"{repo_src}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else repo_src
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "flexmesa.testing.mod_compare",
            str(a_path),
            str(a_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "bit-identical" in proc.stdout


def test_vectorized_ulp_matches_scalar_ulp_on_edge_patterns() -> None:
    """Vectorized ``uint64`` ULP math matches scalar :func:`ulp_distance`."""
    vals = [
        0.0,
        -0.0,
        5e-324,
        -5e-324,
        1.0,
        math.nextafter(1.0, math.inf),
        -1.0,
        sys.float_info.max,
        -sys.float_info.max,
        math.inf,
        -math.inf,
        math.nan,
    ]
    bits = [mod_compare.float_to_bits(v) for v in vals]
    a_values: list[int] = []
    b_values: list[int] = []
    for ba in bits:
        for bb in bits:
            a_values.append(ba)
            b_values.append(bb)
    pairs_a = np.array(a_values, dtype=np.uint64)
    pairs_b = np.array(b_values, dtype=np.uint64)
    vec_ulps, nan_mask = mod_compare._vectorized_ulp_distances(pairs_a, pairs_b)
    for idx, (ba, bb) in enumerate(zip(pairs_a, pairs_b, strict=True)):
        expected = mod_compare.ulp_distance(int(ba), int(bb))
        actual = None if bool(nan_mask[idx]) else int(vec_ulps[idx])
        assert actual == expected
