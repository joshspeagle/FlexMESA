"""Write points.tsv: the (ke, n, m) points of the master-grid reference.

Corners, edges and middles of the (17, 1648, 10000) grid, the records whose
epatom field is negative zero or negative, and 240 points drawn with
np.random.default_rng(286). Indices are 1-based, as in upstream.
"""

import itertools

import numpy as np

NEL, NP, NPTOT = 17, 1648, 10000


def main() -> None:
    pts: list[tuple[int, int, int]] = []
    for ke, n, m in itertools.product(
        (1, 9, 17), (1, 824, 1648), (1, 5000, 10000)
    ):
        pts.append((ke, n, m))
    for m in (2, 3, 4999, 5001, 9998, 9999):
        pts.append((1, 1, m))
        pts.append((17, 1648, m))
    # The 23 element-1 records whose epatom field has a minus sign
    # ('-00.0000000000' and the like).
    for n in (
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        35,
        36,
        37,
        38,
        39,
        40,
        58,
        59,
        60,
        61,
        62,
        83,
        84,
        85,
        108,
        132,
    ):
        pts.append((1, n, 1))
    rng = np.random.default_rng(286)
    ke = rng.integers(1, NEL + 1, size=240)
    n = rng.integers(1, NP + 1, size=240)
    m = rng.integers(1, NPTOT + 1, size=240)
    pts.extend(zip(ke.tolist(), n.tolist(), m.tolist(), strict=True))
    with open("points.tsv", "w") as fh:
        fh.write("# ke n m (1-based); written by make_points.py\n")
        for p in pts:
            fh.write(f"{p[0]} {p[1]} {p[2]}\n")


if __name__ == "__main__":
    main()
