#!/usr/bin/env python3
"""Check a DGEEV replay against the call MESA recorded (#807).

Usage: compare_replay.py <call_NNNN.txt> <replay_out.txt>

Every output the tap recorded (INFO, WORK(1), WR, WI, the per-column XOR of
VR and the full VR columns it kept) must be bit-identical in the replay.
Exits 0 when they are, 1 otherwise.
"""

from __future__ import annotations

import sys


def _outputs(path: str, full_key: str) -> dict[tuple[str, ...], str]:
    out: dict[tuple[str, ...], str] = {}
    seen_info = False
    for line in open(path, encoding="ascii"):
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "info":
            seen_info = True
        if not seen_info:
            continue
        key = "VR" if parts[0] == full_key else parts[0]
        out[(key, *parts[1:-1])] = parts[-1]
    return out


def main() -> int:
    tap = _outputs(sys.argv[1], "VR")
    rep = _outputs(sys.argv[2], "VRFULL")
    bad = [k for k, v in tap.items() if rep.get(k) != v]
    print(
        f"{len(tap) - len(bad)} of {len(tap)} recorded outputs identical"
        f" in the replay"
    )
    for k in bad[:10]:
        print("differs:", " ".join(k), tap[k], rep.get(k))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
