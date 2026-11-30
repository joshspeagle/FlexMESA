# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the call sequence of the Mombarg opacity reference (#286, P2).

The sequence drives MESA 26.4.1's kap_lib Mombarg routines
(call_compute_kappa_grid_mombarg, call_compute_kappa_mombarg) through all
three branches of call_compute_kappa_mombarg (kap/public/kap_lib.f90:768-852):
compute_kappa, interpolate_kappa and compute_kappa_fast. Cell states come
from the starting model of star/1.4M_ms_op_mono (standard_1.4M_XC_0.5.mod);
synthetic points come from ``np.random.default_rng(286)``.

Every real is written as the 16-digit hexadecimal IEEE-754 bit pattern, so
the Fortran driver and the Rust test read identical doubles.

Usage: python make_calls.py <standard_1.4M_XC_0.5.mod> <calls.tsv>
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
        """Id of a mixture, written on first use with its zbar."""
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

    def call(k: int, log_t: float, log_rho: float, xa: list[float]) -> None:
        m = mix(xa)
        lines.append(
            "\t".join(["call", str(k), hx(log_t), hx(log_rho), str(m)])
        )

    def grid(xa: list[float]) -> None:
        lines.append(f"grid\t{mix(xa)}")

    centre = cells[nz - 1][2]
    surface = cells[0][2]
    # Centre mixture with 0.1 per cent of h1 burned into he4: a later grid.
    centre2 = list(centre)
    dx = 1.0e-3 * centre2[0]
    centre2[0] -= dx
    centre2[2] += dx

    # Model cells 2..nz with 3.5 < logT < 8 (kap_support.f90:309-313, :414).
    model_cells = []
    for k in range(2, nz + 1):
        lnd, ln_t, xa = cells[k - 1]
        log_t, log_rho = ln_t / LN10, lnd / LN10
        if 3.5 < log_t < 8.0:
            model_cells.append((k, log_t, log_rho, xa))

    # 1. Grid for the centre mixture, as micro.f90:136-141 on the first call.
    grid(centre)
    # 2. Every model cell at its own state: compute_kappa where the cell's
    #    mixture differs from the grid's, compute_kappa_fast where it agrees.
    for k, lt, lr, xa in model_cells:
        call(k, lt, lr, xa)
    # Later passes use every second model cell.
    half = model_cells[::2]
    # 3. Small moves: interpolate_kappa (|dlogT| <= 0.01, |dlogRho| <= 0.1).
    for k, lt, lr, xa in half:
        call(k, lt + 0.004, lr - 0.03, xa)
    # 4. A larger move in logT: compute_kappa again.
    for k, lt, lr, xa in half:
        call(k, lt + 0.015, lr, xa)
    # 5. A new grid for a burned centre (micro.f90:142-148), then every model
    #    cell at its original state.
    grid(centre2)
    for k, lt, lr, xa in half:
        call(k, lt, lr, centre2 if xa == centre else xa)
    # 6. Random points over the OP domain and past its density edges, with the
    #    grid mixture (fast branch), at random cells.
    for _ in range(400):
        lt = rng.uniform(3.55, 7.95)
        lr = rng.uniform(-12.0, 3.0)
        call(int(rng.integers(1, 3001)), lt, lr, centre2)
    # 7. Around the ragged edge at ite 224-232, jne 86-94, where the fast
    #    routine's "difficult points" sit (op_eval_mombarg.f90:1074-1077).
    for _ in range(300):
        lt = rng.uniform(0.025 * 222, 0.025 * 234)
        lr = rng.uniform(-3.5, 0.5)
        call(int(rng.integers(1, 3001)), lt, lr, centre2)
    # 8. Random points with the surface mixture at fresh cells 2001-2200
    #    (compute_kappa, including its give-up path).
    for k in range(2001, 2201):
        lt = rng.uniform(3.55, 7.95)
        lr = rng.uniform(-12.0, 3.0)
        call(k, lt, lr, surface)

    with open(out_path, "w") as f:
        f.write(
            "# Call sequence of the Mombarg opacity reference (#286, P2);"
            " written by make_calls.py\n"
        )
        f.write("# species: " + " ".join(SPECIES) + "\n")
        f.write(
            "# mix <id> <zbar> <xa(1:10)> | grid <mix> | "
            "call <k> <logT> <logRho> <mix>; reals as IEEE-754 hex\n"
        )
        for line in lines:
            f.write(line + "\n")
    n_call = sum(1 for line in lines if line.startswith("call"))
    print(
        f"{n_call} calls, {len(mixes)} mixtures, "
        f"{len(model_cells)} model cells, nz = {nz}"
    )


if __name__ == "__main__":
    main()
