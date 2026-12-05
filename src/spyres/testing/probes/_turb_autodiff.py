# SPDX-License-Identifier: GPL-3.0-or-later
"""Level-2 hex probes for ``turb`` and ``auto_diff``."""

from __future__ import annotations

import itertools
import pathlib

from spyres import _rust, constants
from spyres.testing.probes import _hex_helpers


def _ad_div(a: float, b: float) -> float:
    """Match upstream `auto_diff_real_star_order1` division `x * powm1(y)`."""
    return a * (1.0 / b)


def _turb_mlt_gradr(
    p: float,
    opacity: float,
    lum: float,
    pi: float,
    boltz_sigma: float,
    t: float,
    grav: float,
    r: float,
) -> float:
    """Evaluate `gradr = (3 P kap L) / (64 pi sigma T^4 g r^2)`."""
    return _ad_div(
        3.0 * p * opacity * lum,
        64.0 * pi * boltz_sigma * (t * t * t * t) * grav * (r * r),
    )


def _make_turb_tdc_inputs() -> tuple[list[float], float, float, float]:
    cgrav = 6.6743000000000004e-8
    m = 5.8707400456875664e34
    scale = 5.0386519362246294e45
    r = 10314294541.567163
    p = 5.0581587249808894e20
    t = 613193666.5178368
    opacity = 9.075017123146995e-2
    l_val = 1.0941528815883500015 * (-scale)
    # Constants from the Rust crate, and `pow4(T)` as upstream's
    # `T*T*T*T` (`math/private/math_pown.f90:99`), so that no input of
    # the 0-ULP comparison depends on the Python layer or platform math.
    pi, _, boltz_sigma = _rust.const_probe_values()[:3]
    gradr = _ad_div(
        3.0 * p * opacity * l_val,
        64.0 * pi * boltz_sigma * (t * t * t * t) * cgrav * m,
    )
    # Order of `TdcInputs` in `crates/spyres-turb/src/tdc.rs`.
    tdc_inp = [
        1.0,  # chi_t
        1.0,  # chi_rho
        gradr,
        r,
        p,
        t,
        5204.573257474575,  # rho
        3.8256494463482604e-7,  # dv
        6628075118.460659,  # cp
        opacity,
        2638686602.006378,  # scale_height
        0.252075872673435,  # gradl
        0.2520469725687274,  # grada
        0.0,  # eq_div_w
        _ad_div(m * cgrav, r * r),  # grav
        0.0,  # energy
    ]
    return tdc_inp, cgrav, m, scale


def _probe_turb(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "turb")
    c = _rust.const_probe_values()
    pi, boltz_sigma = c[0], c[2]
    msun, rsun, lsun, mp, kerg = c[8], c[9], c[10], c[16], c[22]
    t, rho, grav, r = 1.0e5, 1.0e-5, 1.0e4, rsun
    cp = 2.5 * kerg / mp
    p = rho * t * kerg / mp
    lam = _ad_div(p, rho * grav)
    opacity, grada, gradl = 1.0, 0.4, 0.4
    ulps: list[int] = []

    # 1. `check_efficient_MLT_scaling` (`turb/test/src/test_turb.f90:27-80`)
    gradr1 = _turb_mlt_gradr(
        p, opacity, 1.0e5 * lsun, pi, boltz_sigma, t, grav, r
    )
    vc1 = _rust.set_mlt_f64(
        "Cox",
        1.0,
        0.0,
        0.0,
        1.0,
        1.0,
        cp,
        grav,
        lam,
        rho,
        p,
        t,
        opacity,
        gradr1,
        grada,
        gradl,
    )[0][3]
    gradr2 = _turb_mlt_gradr(
        p, opacity, 1.0e8 * lsun, pi, boltz_sigma, t, grav, r
    )
    vc2 = _rust.set_mlt_f64(
        "Cox",
        1.0,
        0.0,
        0.0,
        1.0,
        1.0,
        cp,
        grav,
        lam,
        rho,
        p,
        t,
        opacity,
        gradr2,
        grada,
        gradl,
    )[0][3]
    ulps.extend(
        (
            _hex_helpers.ulp_distance(vc1, rows[0]["raw_bits_hex"]),
            _hex_helpers.ulp_distance(vc2, rows[1]["raw_bits_hex"]),
            _hex_helpers.ulp_distance(vc2 / vc1, rows[2]["raw_bits_hex"]),
        )
    )

    # 2. `check_TDC` (`turb/test/src/test_turb.f90:168-235`, 62 outputs)
    inputs, cgrav, m, scale = _make_turb_tdc_inputs()
    for j in range(31):
        base = 3 + 4 * j
        # `dt` and `conv_vel_start` are read from the values MESA printed
        # (`turb/test/src/test_turb.f90:220-229`), not recomputed here.
        dt = _hex_helpers.raw_hex_to_float64(rows[base]["raw_bits_hex"])
        conv_vel_start = _hex_helpers.raw_hex_to_float64(
            rows[base + 2]["raw_bits_hex"]
        )
        params = [
            conv_vel_start,
            2.0,  # mixing_length_alpha
            1.0,  # TDC_alpha_D
            0.0,  # TDC_alpha_R
            0.0,  # TDC_alpha_Pt
            1.0,  # TDC_alpha_C
            1.0,  # TDC_alpha_S
            dt,
            cgrav,
            m,
            scale,
            1e99,  # max_conv_vel
        ]
        _, grad_t, _, conv_vel, _, _ = _rust.turb_set_tdc_f64(
            params, True, False, inputs
        )
        ulps.append(
            _hex_helpers.ulp_distance(grad_t, rows[base + 1]["raw_bits_hex"])
        )
        ulps.append(
            _hex_helpers.ulp_distance(conv_vel, rows[base + 3]["raw_bits_hex"])
        )

    # 3. `compare_TDC_and_Cox_MLT` (`turb/test/src/test_turb.f90:82-166`)
    alpha = 2.0
    cgrav_s = constants.STANDARD_CGRAV
    grav_s = _ad_div(msun * cgrav_s, r * r)
    hp_s = _ad_div(p, rho * grav_s)
    lam_s = alpha * hp_s
    l_s = 70.0 * lsun
    gr_s = _turb_mlt_gradr(p, opacity, l_s, pi, boltz_sigma, t, grav_s, r)
    l_s = l_s * (1.0 + 1.0e-5) * _ad_div(grada, gr_s)
    gr_s = _turb_mlt_gradr(p, opacity, l_s, pi, boltz_sigma, t, grav_s, r)
    ulps.append(
        _hex_helpers.ulp_distance(gr_s - grada, rows[127]["raw_bits_hex"])
    )
    _, _, tdc_y, tdc_vc, _, _ = _rust.turb_set_tdc_f64(
        [
            0.0,
            alpha,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0e40,
            cgrav_s,
            msun,
            l_s * 1.0e-3,
            1.0e99,
        ],
        True,
        False,
        [
            1.0,
            1.0,
            gr_s,
            r,
            p,
            t,
            rho,
            0.0,
            cp,
            opacity,
            hp_s,
            gradl,
            grada,
            0.0,
            grav_s,
            0.0,
        ],
    )
    ulps.append(_hex_helpers.ulp_distance(tdc_y, rows[128]["raw_bits_hex"]))
    ulps.append(_hex_helpers.ulp_distance(tdc_vc, rows[130]["raw_bits_hex"]))
    mlt_vals, _ = _rust.set_mlt_f64(
        "Cox",
        alpha,
        0.0,
        0.0,
        1.0,
        1.0,
        cp,
        grav_s,
        lam_s,
        rho,
        p,
        t,
        opacity,
        gr_s,
        grada,
        gradl,
    )
    ulps.extend(
        (
            _hex_helpers.ulp_distance(mlt_vals[2], rows[132]["raw_bits_hex"]),
            _hex_helpers.ulp_distance(mlt_vals[3], rows[134]["raw_bits_hex"]),
            _hex_helpers.ulp_distance(mlt_vals[0], rows[135]["raw_bits_hex"]),
        )
    )
    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (
        71,
        checked,
        zeros,
        max_u,
        "All 71 test_turb.f90 MLT and TDC outputs at 0 ULP.",
    )


def _probe_auto_diff(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "auto_diff")
    rhs_rows: list[dict[str, str]] = []
    for _, grp_iter in itertools.groupby(rows, key=lambda r: r["record_idx"]):
        grp = list(grp_iter)
        assert len(grp) % 2 == 0, f"expected even LHS/RHS pair, got {len(grp)}"
        rhs_rows.extend(grp[len(grp) // 2 :])
    actual = _rust.auto_diff_test_suite_values()
    ulps = [
        _hex_helpers.ulp_distance(a, r["raw_bits_hex"])
        for a, r in zip(actual, rhs_rows, strict=True)
    ]
    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (
        len(rhs_rows),
        checked,
        zeros,
        max_u,
        (
            "All 387 auto_diff RHS outputs at 0 ULP "
            "(paired with 387 analytical LHS values across 774 TSV entries)."
        ),
    )
