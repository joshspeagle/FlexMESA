"""Write points.tsv: the points of the OP4STARS loader reference.

Each line is ``kind i1 i2 i3 i4`` with 1-based upstream indices (``ne`` of
``fionp`` runs from -1) and unused indices 0:

- ``e3 n itt jnn 0``: the (17, 91, 25) arrays (epatom, oplnck, ne1p, ne2p,
  np, kp1, kp2, kp3, npp);
- ``fion ne n itt jnn``: fionp(-1:28, 28, 91, 25);
- ``yy2 k 0 0 0``: yy2(1:300000000);
- ``nxyx k 0 0 0``: nx and yx (1:19305000);
- ``mesh k 0 0 0``: umesh, semesh, AA, BB and IN (1:10000).

Corners, block edges and the ends of the filled parts of yy2 (295630000)
and nx/yx (19304643), then points from np.random.default_rng(286).
"""

import numpy as np

NPTOT, IPE, NT, NJ = 10000, 17, 91, 25
YY2_LEN, NX_LEN = 30000 * 10000, 19305000


def main() -> None:
    rng = np.random.default_rng(286)
    rows: list[tuple[str, int, int, int, int]] = []
    for p in ((1, 1, 1), (17, 91, 25), (1, 91, 1), (17, 1, 25), (16, 45, 12)):
        rows.append(("e3", *p, 0))
    for n, itt, jnn in zip(
        rng.integers(1, IPE + 1, 60).tolist(),
        rng.integers(1, NT + 1, 60).tolist(),
        rng.integers(1, NJ + 1, 60).tolist(),
        strict=True,
    ):
        rows.append(("e3", n, itt, jnn, 0))
    for p in ((-1, 1, 1, 1), (0, 1, 1, 1), (1, 3, 10, 5), (28, 17, 91, 25)):
        rows.append(("fion", *p))
    for ne, n, itt, jnn in zip(
        rng.integers(-1, 29, 80).tolist(),
        rng.integers(1, 29, 80).tolist(),
        rng.integers(1, NT + 1, 80).tolist(),
        rng.integers(1, NJ + 1, 80).tolist(),
        strict=True,
    ):
        rows.append(("fion", ne, n, itt, jnn))
    for k in (1, 2, 10000, 10001, 295630000, 295630001, YY2_LEN):
        rows.append(("yy2", k, 0, 0, 0))
    for k in rng.integers(1, YY2_LEN + 1, 400).tolist():
        rows.append(("yy2", k, 0, 0, 0))
    for k in (1, 2, 19304643, 19304644, NX_LEN):
        rows.append(("nxyx", k, 0, 0, 0))
    for k in rng.integers(1, NX_LEN + 1, 150).tolist():
        rows.append(("nxyx", k, 0, 0, 0))
    for k in (1, 2, 3, 100, 5000, 9999, NPTOT):
        rows.append(("mesh", k, 0, 0, 0))
    for k in rng.integers(1, NPTOT + 1, 60).tolist():
        rows.append(("mesh", k, 0, 0, 0))
    with open("points.tsv", "w") as fh:
        fh.write("# kind i1 i2 i3 i4 (1-based); written by make_points.py\n")
        for r in rows:
            fh.write(" ".join(str(x) for x in r) + "\n")


if __name__ == "__main__":
    main()
