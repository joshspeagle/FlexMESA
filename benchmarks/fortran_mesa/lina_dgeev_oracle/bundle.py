#!/usr/bin/env python3
"""Copy recorded DGEEV calls into data/ with a provenance header (#807).

Usage: bundle.py <case> <case_run_dir>

Reads <case_run_dir>/dgeev_tap/call_NNNN.txt (written by dgeev_tap_wrap.c in
a MESA 26.4.1 run of star/<case>) and writes data/<case>.dgeev_call_NNNN.txt
with the header below. Only the first call (the initial model's LINA) is
kept unless --all is given.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib

HEADER = [
    "# FlexMESA LINA DGEEV reference call (#807)",
    "# mesa_version: r26.4.1",
    "# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd",
    "# mesa_zenodo_record: 19722306",
    "# mesasdk_version: x86_64-linux-26.6.1",
    "# compiler: GCC version 15.2.0 (gfortran)",
    "# library: SDK crmath math slot liblapack.a / libblas.a"
    " (Reference LAPACK 3.12.0, gfortran -O2 -fPIC;",
    "#   dlanv2 and iparmq CRMATH-patched)",
    "# caller: star/private/rsp_lina.f90:935-936"
    " DGEEV('n','v',NZN3,LLL,LD_LLL,...,WORKx,4*NZN3,INFO)",
    "# recorder: benchmarks/fortran_mesa/lina_dgeev_oracle/dgeev_tap_wrap.c"
    " (-Wl,--wrap=dgeev_)",
    "# format: see dgeev_tap_wrap.c; reals are IEEE-754 binary64 bit"
    " patterns in hex, indices 1-based",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case")
    ap.add_argument("run_dir", type=pathlib.Path)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    calls = sorted((args.run_dir / "dgeev_tap").glob("call_*.txt"))
    if not calls:
        raise SystemExit(f"no recorded calls under {args.run_dir}/dgeev_tap")
    data = pathlib.Path(__file__).resolve().parent / "data"
    data.mkdir(exist_ok=True)
    for call in calls if args.all else calls[:1]:
        body = call.read_bytes()
        out = data / f"{args.case}.dgeev_{call.name}"
        head = [
            *HEADER,
            f"# case: star/{args.case}",
            f"# recorded_call: {call.name}",
            f"# body_sha256: {hashlib.sha256(body).hexdigest()}",
        ]
        out.write_bytes(("\n".join(head) + "\n").encode() + body)
        print(f"wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
