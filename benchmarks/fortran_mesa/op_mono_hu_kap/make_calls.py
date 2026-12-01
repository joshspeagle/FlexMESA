# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the call sequence of the 'hu' OP mono opacity reference (#286, P3).

The sequence drives MESA 26.4.1's kap_lib 'hu' routines (get_op_mono_args,
op_mono_get_kap, kap_get_op_mono) and star's get_kap. Cell states come from
the starting model of star/radiative_levitation (sdb.mod, an sdB star with a
thin H envelope); the points where MESA's reference run printed "findne failed
because density is out of range" (out.txt) are included, and synthetic points
come from ``np.random.default_rng(286)``.

Every real is written as the 16-digit hexadecimal IEEE-754 bit pattern, so
the Fortran driver and the Rust test read identical doubles.

Usage: python make_calls.py <sdb.mod> <calls.tsv>
"""

import math
import struct
import sys

import numpy as np

SPECIES = (
    "h1",
    "he3",
    "he4",
    "c12",
    "n14",
    "o16",
    "ne20",
    "mg24",
    "fe56",
    "ni58",
)
Z = (1, 2, 2, 6, 7, 8, 10, 12, 26, 28)
A = (1, 3, 4, 12, 14, 16, 20, 24, 56, 58)
LN10 = math.log(10.0)

# (logT, logRho) of 14 of the 51 cells MESA's reference run of
# star/radiative_levitation reported as out of the OP density range
# (findne, kap/private/op_common.f:123-128), as printed (9 digits).
FINDNE_POINTS = (
    (5.48605585, 8.21548080),
    (5.49746752, -0.205206335),
    (5.32971048, -0.987093866),
    (5.31237268, -13.3421602),
    (5.32047510, -0.202249125),
    (5.26156855, -0.434193671),
    (4.89281082, -0.995730639),
    (4.80935287, -1.29765105),
    (4.79989147, -1.48735321),
    (4.84988117, -2.11580014),
    (5.01102543, -17.4010544),
    (6.27529907, -13.5848112),
    (5.71850777, -9.70700836),
    (5.17277956, -13.1622372),
)


def hx(x: float) -> str:
    """16-digit hexadecimal bit pattern of a double."""
    return f"{struct.unpack('<Q', struct.pack('<d', float(x)))[0]:016X}"


def read_model(path: str) -> list[tuple[float, float, list[float]]]:
    """(lnd, lnT, xa[10]) for every cell of a MESA saved model."""
    cells = []
    with open(path) as f:
        in_cells = False
        for line in f:
            parts = line.split()
            if not parts:
                if in_cells:
                    break
                continue
            if parts[0] == "lnd":
                in_cells = True
                continue
            if in_cells:
                vals = [float(p.replace("D", "E")) for p in parts[1:]]
                cells.append((vals[0], vals[1], vals[6:16]))
    return cells


def zbar_of(xa: list[float]) -> float:
    """Mean ionic charge of a mass-fraction vector."""
    num = sum(x * z / a for x, z, a in zip(xa, Z, A, strict=True))
    den = sum(x / a for x, a in zip(xa, A, strict=True))
    return num / den


def main() -> None:
    model_path, out_path = sys.argv[1], sys.argv[2]
    cells = read_model(model_path)
    nz = len(cells)
    rng = np.random.default_rng(286)
    lines: list[str] = []
    mixes: dict[tuple[float, ...], int] = {}

    def mix(xa: list[float]) -> int:
        key = tuple(xa)
        if key not in mixes:
            mixes[key] = len(mixes) + 1
            lines.append(
                "\t".join(
                    ["mix", str(mixes[key]), hx(zbar_of(xa))]
                    + [hx(x) for x in xa]
                )
            )
        return mixes[key]

    def call(
        k: int, log_t: float, log_rho: float, xa: list[float], fe: float = 1.0
    ) -> None:
        m = mix(xa)
        lines.append(
            "\t".join(["call", str(k), hx(log_t), hx(log_rho), str(m), hx(fe)])
        )

    surface = cells[0][2]
    # 1. Every model cell at its own state (logT spans the case's range,
    #    including cells outside 3.5-8 and above high_logT_op_mono_full_off).
    for k in range(1, nz + 1):
        lnd, ln_t, xa = cells[k - 1]
        call(k, ln_t / LN10, lnd / LN10, xa)
    # 2. Every fourth cell with the fe56 opacity factor of the inlist's
    #    commented alternative, x_ctrl(1) = 1.75 (fac /= 1 in rd).
    for k in range(1, nz + 1, 4):
        lnd, ln_t, xa = cells[k - 1]
        call(k, ln_t / LN10, lnd / LN10, xa, 1.75)
    # 3. The out-of-range points of MESA's run, with the surface mixture and
    #    with the mixture of a deep envelope cell.
    deep = cells[nz // 3][2]
    for lt, lr in FINDNE_POINTS:
        call(5, lt, lr, surface)
        call(6, lt, lr, deep)
    # 4. Random points over the OP domain and past its density edges, with
    #    the mixtures of random cells.
    for _ in range(700):
        lt = rng.uniform(3.45, 8.05)
        lr = rng.uniform(-14.0, 4.0)
        k = int(rng.integers(1, nz + 1))
        call(k, lt, lr, cells[k - 1][2])
    # 5. Near the logT edges of xindex (3.5, 8) and the blend limits.
    for lt in (3.4999, 3.5, 3.5001, 5.8, 6.05, 6.3, 7.9999, 8.0, 8.0001):
        for lr in (-9.0, -6.0, -3.0, 0.0):
            call(7, lt, lr, surface)
    # 6. Trace species below op_mono_min_X_to_include = 1d-10 (skipped) and
    #    just above it.
    tiny = list(surface)
    tiny[1] = 5.0e-11
    tiny[9] = 2.0e-10
    total = sum(tiny)
    tiny = [x / total for x in tiny]
    for lt in (4.5, 5.0, 5.5, 6.0):
        call(8, lt, -6.0, tiny)

    with open(out_path, "w") as f:
        f.write(
            "# Call sequence of the 'hu' OP mono opacity reference (#286, P3);"
            " written by make_calls.py\n"
        )
        f.write("# species: " + " ".join(SPECIES) + "\n")
        f.write(
            "# mix <id> <zbar> <xa(1:10)> | call <k> <logT> <logRho> <mix>"
            " <fe56 factor>; reals as IEEE-754 hex\n"
        )
        for line in lines:
            f.write(line + "\n")
    n_call = sum(1 for line in lines if line.startswith("call"))
    print(f"{n_call} calls, {len(mixes)} mixtures, nz = {nz}")


if __name__ == "__main__":
    main()
