# SPDX-License-Identifier: GPL-3.0-or-later
"""Level-2 hex probes for ``interp_1d``, ``mtx``, and ``interp_2d``."""

from __future__ import annotations

import math
import pathlib

import numpy as np

from spyres import _rust, constants, interp_1d, interp_2d
from spyres.testing.probes import _hex_helpers

# 100-point bell profile from `interp_1d/test/src/test_interp_1d.f90`.
_INTERP_1D_TEST_U: tuple[float, ...] = (
    0.3691382918814334,
    0.3695899829574669,
    0.3699633032242006,
    0.3709860746618878,
    0.3724175838188959,
    0.3742482756438662,
    0.3764768199547272,
    0.3790910321656262,
    0.3820871425096383,
    0.3854500131142883,
    0.3891727128876379,
    0.3932377816410259,
    0.3976355585696444,
    0.4023461172079230,
    0.4073570798427897,
    0.4126461990878889,
    0.4181985492965749,
    0.4239897218739848,
    0.4300024071530404,
    0.4362102270543894,
    0.4425936978527515,
    0.4491247203356548,
    0.4557819260544076,
    0.4625358769752868,
    0.4693638888826394,
    0.4762362700345437,
    0.4831315999154387,
    0.4900124769496845,
    0.4968509249135122,
    0.5036231656397859,
    0.5102978108992456,
    0.5168503329341820,
    0.5232493058916751,
    0.5294708374154181,
    0.5354843215442489,
    0.5412671682413143,
    0.5467901937111218,
    0.5520326792853251,
    0.5569674077513700,
    0.5615760727117703,
    0.5658339305000317,
    0.5697255981615711,
    0.5732292848999179,
    0.5763330504836860,
    0.5790185013283228,
    0.5812774415045446,
    0.5830949206727917,
    0.5844671751637984,
    0.5853828024764719,
    0.5858432670435806,
    0.5858432670435451,
    0.5853828024764413,
    0.5844671751637710,
    0.5830949206727681,
    0.5812774415045240,
    0.5790185013283052,
    0.5763330504836706,
    0.5732292848999045,
    0.5697255981615594,
    0.5658339305000216,
    0.5615760727117616,
    0.5569674077513626,
    0.5520326792853185,
    0.5467901937111161,
    0.5412671682413093,
    0.5354843215442447,
    0.5294708374154145,
    0.5232493058916718,
    0.5168503329341793,
    0.5102978108992431,
    0.5036231656397836,
    0.4968509249135103,
    0.4900124769496828,
    0.4831315999154373,
    0.4762362700345427,
    0.4693638888826384,
    0.4625358769752859,
    0.4557819260544067,
    0.4491247203356541,
    0.4425936978527509,
    0.4362102270543888,
    0.4300024071530398,
    0.4239897218739841,
    0.4181985492965744,
    0.4126461990878886,
    0.4073570798427895,
    0.4023461172079228,
    0.3976355585696443,
    0.3932377816410258,
    0.3891727128876379,
    0.3854500131142883,
    0.3820871425096385,
    0.3790910321656264,
    0.3764768199547278,
    0.3742482756438669,
    0.3724175838188968,
    0.3709860746618886,
    0.3699633032242014,
    0.3695899829574676,
    0.3691382918814340,
)


def _eval_interp_1d_pm_branch(
    rows: list[dict[str, str]], u: np.ndarray, dx: float
) -> list[int]:
    ulps: list[int] = []
    for sign, off in ((1.0, 0), (-1.0, 4)):
        xs = sign * dx * np.arange(100, dtype=np.float64)
        fp = np.asarray(interp_1d.interp_pm(xs, u), dtype=np.float64)
        zp = np.asarray(
            interp_1d.interp_values(
                xs, fp, sign * np.array([10.0, 10.8], dtype=np.float64)
            ),
            dtype=np.float64,
        )
        vals = (float(fp[0, 1]), float(fp[1, 1]), float(zp[0]), float(zp[1]))
        ulps.extend(
            _hex_helpers.ulp_distance(a, rows[off + j]["raw_bits_hex"])
            for j, a in enumerate(vals)
        )
    return ulps


def _probe_interp_1d(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "interp_1d")
    u = np.asarray(_INTERP_1D_TEST_U, dtype=np.float64)
    dx = 60.0 / 101.0
    ulps = _eval_interp_1d_pm_branch(rows, u, dx)
    for sign, off in ((1.0, 8), (-1.0, 15)):
        xs = sign * dx * np.arange(100, dtype=np.float64)
        fq = np.asarray(interp_1d.interp_m3q(xs, u), dtype=np.float64)
        zq = np.asarray(
            interp_1d.interp_values(
                xs, fq, sign * np.array([10.0, 10.4, 10.8, 11.0])
            ),
            dtype=np.float64,
        )
        vals = (
            float(fq[0, 1]),
            float(fq[1, 1]),
            float(fq[2, 1]),
            float(zq[0]),
            float(zq[1]),
            float(zq[2]),
            float(zq[3]),
        )
        ulps.extend(
            _hex_helpers.ulp_distance(a, rows[off + j]["raw_bits_hex"])
            for j, a in enumerate(vals)
        )
    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (
        len(rows),
        checked,
        zeros,
        max_u,
        "test3 (interp_pm asc/desc) & test1 (interp_m3q asc/desc) values.",
    )


def _probe_mtx(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "mtx")
    a1 = np.array(
        [
            [1.80, 2.88, 2.05, 0.00],
            [5.25, -2.95, -0.95, -3.80],
            [0.00, 0.00, -2.90, -1.04],
            [-1.11, 0.00, -0.59, 0.80],
        ],
        dtype=np.float64,
    )
    b1 = np.array([4.35, 5.05, 3.04, -2.05], dtype=np.float64)
    x1 = np.asarray(
        _rust.mtx_solve_dense(4, np.ascontiguousarray(a1.ravel()), b1),
        dtype=np.float64,
    )
    a2 = np.array(
        [[3.14, 7.50, 0.00], [4.10, 3.20, 0.30], [0.00, 1.00, 4.10]],
        dtype=np.float64,
    )
    b2 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    x2 = np.asarray(
        _rust.mtx_solve_dense(3, np.ascontiguousarray(a2.ravel()), b2),
        dtype=np.float64,
    )
    actual = [*[float(v) for v in x1], *[float(v) for v in x2]]
    ulps = [
        _hex_helpers.ulp_distance(a, rows[j]["raw_bits_hex"])
        for j, a in enumerate(actual)
    ]
    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (
        len(rows),
        checked,
        zeros,
        max_u,
        "All 7 tested test_square1+2 entries at 0 ULP.",
    )


def _probe_interp_2d(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "interp_2d")
    dx = (constants.PI - (-constants.PI)) / 30.0
    dy = (constants.PI - (-constants.PI)) / 34.0
    x = np.array([-constants.PI + i * dx for i in range(31)], dtype=np.float64)
    y = np.array([-constants.PI + j * dy for j in range(35)], dtype=np.float64)
    r0 = constants.PI / 2.0
    z_grid = np.zeros((31, 35), dtype=np.float64)
    for i in range(31):
        xi = float(x[i])
        sx = float(_rust.crmath_sin(xi))
        for j in range(35):
            yj = float(y[j])
            r = math.sqrt(xi * xi + yj * yj)
            z_grid[i, j] = (
                float(_rust.crmath_exp(-r / r0))
                * sx
                * float(_rust.crmath_cos(yj))
            )
    coeffs, _, _ = interp_2d.interp_mkbicub_db(x, y, z_grid, backend="rust")
    c_mid = np.asarray(coeffs[14, 16], dtype=np.float64)
    ulps = [
        _hex_helpers.ulp_distance(float(v), rows[j]["raw_bits_hex"])
        for j, v in enumerate(c_mid)
    ]
    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (
        len(rows),
        checked,
        zeros,
        max_u,
        "All 4 midpoint bicubic spline coefficients at 0 ULP.",
    )
