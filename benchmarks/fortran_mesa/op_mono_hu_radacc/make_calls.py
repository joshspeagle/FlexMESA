# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the call sequence of the 'hu' radiative-acceleration reference
(#286, P4).

Two kinds of rows drive MESA 26.4.1's own routines:

- ``rcall``: kap_lib::op_mono_get_radacc at one point, for the nine
  diffusion classes of star/radiative_levitation (h1, he4, c12, n14, o16,
  ne20, mg24, fe56, ni58) with Fe and Ni selected, a class mass-fraction
  vector, a radiative flux and an iron opacity factor;
- ``srun``: diffusion_procs::setup_struct_info, then update_rad_accel_face,
  on the starting model sdb.mod of star/radiative_levitation with every
  density multiplied by a factor and an iron opacity factor.

Points come from the cells of sdb.mod (moved slightly) and from
``np.random.default_rng(286)``. Reals are written as IEEE-754 hex.

Usage: python make_calls.py <sdb.mod> <calls.tsv>
"""

import math
import struct
import sys

import numpy as np

CLASS_OF_SPECIES = (0, 1, 1, 2, 3, 4, 5, 6, 7, 8)  # he3 joins he4
NCLASS = 9
LN10 = math.log(10.0)


def hx(x: float) -> str:
    """16-digit hexadecimal bit pattern of a double."""
    return f"{struct.unpack('<Q', struct.pack('<d', float(x)))[0]:016X}"


def read_model(path: str) -> list[list[float]]:
    """(lnd, lnT, lnR, L, dq, conv_vel, xa[10]) for every cell."""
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
                cells.append([float(p.replace("D", "E")) for p in parts[1:]])
    return cells


def classes(xa: list[float]) -> list[float]:
    """Class mass fractions, normalised."""
    x = [0.0] * NCLASS
    for j, v in enumerate(xa):
        x[CLASS_OF_SPECIES[j]] += v
    tot = sum(x)
    return [v / tot for v in x]


def main() -> None:
    model_path, out_path = sys.argv[1], sys.argv[2]
    cells = read_model(model_path)
    nz = len(cells)
    rng = np.random.default_rng(286)
    lines: list[str] = []

    def rcall(lt: float, lr: float, flux: float, x: list[float], fe: float):
        lines.append(
            "\t".join(
                ["rcall", hx(lt), hx(lr), hx(flux), hx(fe)] + [hx(v) for v in x]
            )
        )

    # 1. Every fourth cell of the model, as a face would see it.
    for k in range(1, nz, 4):
        c = cells[k]
        lt, lr = c[1] / LN10, c[0] / LN10
        r = math.exp(c[2])
        flux = c[3] / (4.0 * math.pi * r * r)
        if lt <= 7.0:
            rcall(lt, lr, flux, classes(c[6:16]), 1.0)
    # 2. Random points over the OP domain and past its density edges.
    for _ in range(500):
        c = cells[int(rng.integers(0, nz))]
        lt = rng.uniform(3.45, 8.05)
        lr = rng.uniform(-14.0, 4.0)
        flux = 10.0 ** rng.uniform(8.0, 14.0)
        fe = 1.0 if rng.uniform() < 0.7 else 1.75
        rcall(lt, lr, flux, classes(c[6:16]), fe)
    # 3. Iron- and nickel-rich mixtures near the case's envelope.
    for _ in range(100):
        c = cells[int(rng.integers(0, nz // 2))]
        x = list(c[6:16])
        x[8] *= 10.0 ** rng.uniform(0.0, 2.0)
        x[9] *= 10.0 ** rng.uniform(0.0, 2.0)
        lt = rng.uniform(4.3, 7.0)
        lr = rng.uniform(-11.0, -1.0)
        rcall(lt, lr, 10.0 ** rng.uniform(10.0, 13.0), classes(x), 1.0)

    # setup_struct_info runs: (density factor, iron factor).
    for i, (rf, fe) in enumerate(((1.0, 1.0), (30.0, 1.75), (1.0e-3, 1.0))):
        lines.append("\t".join(["srun", str(i + 1), hx(rf), hx(fe)]))

    with open(out_path, "w") as f:
        f.write(
            "# Call sequence of the 'hu' radiative-acceleration reference"
            " (#286, P4); written by make_calls.py\n"
        )
        f.write(
            "# rcall <logT> <logRho> <flux> <fe56 factor> <X(1:9)> |"
            " srun <id> <density factor> <fe56 factor>; reals as IEEE-754 hex\n"
        )
        for line in lines:
            f.write(line + "\n")
    print(f"{sum(1 for x in lines if x.startswith('rcall'))} rcalls, nz = {nz}")


if __name__ == "__main__":
    main()
