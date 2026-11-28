#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate the GYRE and ADIPLS per-call measurement table (Stream G, G1).

Replays every GYRE and ADIPLS call MESA 26.4.1 made in the class-I cases
that reach them, through the FlexMESA ports, given MESA's captured inputs
(not the cases end to end), and counts per case and per quantity the records
that match MESA at 0 ULP:

* GYRE (``astero/fast_from_file``, ``star/gyre_in_mesa_wd``): the
  ``pulse_tap`` captures of the ``mesa-histories`` bundle, replayed by
  ``crates/flexmesa-gyre/examples/g1_measure_pulse_taps.rs``.
* ADIPLS (``astero/example_astero``, ``astero/fast_scan_grid``,
  ``astero/fast_simplex``, ``astero/astero_adipls``,
  ``astero/surface_effects``): the A0 glue-tap captures under
  ``mesa_adipls_captures`` bundle (``<case>/a0tap``; fetched under the
  FlexMESA data directory, or ``FLEXMESA_ADIPLS_CAPTURES`` to override),
  replayed by ``crates/flexmesa-adipls/examples/g1_measure_captures.rs``.
  Their provenance is read from the bundle's ``PROVENANCE.json``. Without
  the captures the ADIPLS rows read "captures pending".

Outputs ``notes/audit/gyre_adipls_measurement.json`` and ``.md``.

Usage:
    python scripts/audit/gyre_adipls_measurement.py         # run and write
    python scripts/audit/gyre_adipls_measurement.py --check # md == render(json)

The default mode builds and runs two cargo examples (``--profile ci``); run it
through the heavy slot. It sets ``FLEXMESA_REQUIRE_ZERO_SKIPS=1``, so a
missing GYRE capture fails instead of being skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tomllib
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "notes" / "audit" / "gyre_adipls_measurement.json"
OUT_MD = REPO_ROOT / "notes" / "audit" / "gyre_adipls_measurement.md"
GENERATOR = "scripts/audit/gyre_adipls_measurement.py"

GYRE_CASES = ("astero/fast_from_file", "star/gyre_in_mesa_wd")
ADIPLS_CASES = (
    "example_astero",
    "fast_scan_grid",
    "fast_simplex",
    "astero_adipls",
    "surface_effects",
)
CASE_ORDER = (
    "astero/fast_from_file",
    "star/gyre_in_mesa_wd",
    "astero/example_astero",
    "astero/fast_scan_grid",
    "astero/fast_simplex",
    "astero/astero_adipls",
    "astero/surface_effects",
)


def _histories_dir() -> pathlib.Path:
    """Resolve the bundle like ``flexmesa data`` (without importing the
    package, which needs the compiled extension)."""
    path = REPO_ROOT / "src" / "flexmesa" / "data" / "fetch.py"
    spec = importlib.util.spec_from_file_location("_g1_fetch", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return pathlib.Path(mod.resolve_mesa_histories_dir())


def _adipls_captures_dir() -> pathlib.Path | None:
    """The ``mesa_adipls_captures`` bundle root, or ``None`` if absent.

    ``FLEXMESA_ADIPLS_CAPTURES`` overrides; otherwise the bundle fetched
    under the FlexMESA data directory (``flexmesa data fetch --bundle
    mesa_adipls_captures``).
    """
    env = os.environ.get("FLEXMESA_ADIPLS_CAPTURES", "").strip()
    if env:
        return pathlib.Path(env)
    path = REPO_ROOT / "src" / "flexmesa" / "data" / "fetch.py"
    spec = importlib.util.spec_from_file_location("_g1_fetch", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    root = pathlib.Path(mod.resolve_data_dir()) / "mesa_adipls_captures"
    return root if (root / "PROVENANCE.json").is_file() else None


def _bundle_archive_sha256(name: str) -> str:
    """``archive_sha256`` of bundle ``name`` in ``bundles.toml``."""
    path = REPO_ROOT / "src" / "flexmesa" / "data" / "bundles.toml"
    for b in tomllib.loads(path.read_text())["bundles"]:
        if b["name"] == name:
            return str(b["archive_sha256"])
    raise SystemExit(f"bundle {name} not in bundles.toml")


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _run_example(
    package: str, example: str, env: dict[str, str]
) -> list[dict[str, Any]]:
    cmd = [
        "cargo",
        "run",
        "--profile",
        "ci",
        "-j",
        "4",
        "-q",
        "-p",
        package,
        "--example",
        example,
    ]
    out = subprocess.run(
        cmd, cwd=REPO_ROOT, env=env, check=True, capture_output=True, text=True
    ).stdout
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def _tsv_rows(path: pathlib.Path) -> tuple[list[str], list[list[str]]]:
    lines = path.read_text().splitlines()
    head = lines[0].split("\t")
    return head, [ln.split("\t") for ln in lines[1:] if ln.strip()]


def _gyre_facts(histories: pathlib.Path) -> dict[str, Any]:
    """Facts about the GYRE captures that bound what the table can show."""
    out: dict[str, Any] = {}
    for case in GYRE_CASES:
        head, rows = _tsv_rows(histories / f"runs/{case}/pulse_tap/modes.tsv")
        gi = head.index("growth_rate_rad_s_bits")
        mi = head.index("m")
        ei = head.index("eval_id")
        li = head.index("l")
        zero = int("0x" + "0" * 16, 16)
        out[case] = {
            "records": len(rows),
            "calls_in_modes_tsv": len({(r[ei], r[li]) for r in rows}),
            "records_growth_rate_nonzero": sum(
                int(r[gi], 16) != zero for r in rows
            ),
            "records_m_nonzero": sum(int(r[mi]) != 0 for r in rows),
        }
    return out


def _adipls_provenance(root: pathlib.Path) -> dict[str, Any] | None:
    """Read the bundle's ``PROVENANCE.json``; verify its hashes."""
    json_path = root / "PROVENANCE.json"
    if not json_path.is_file():
        return None
    prov = json.loads(json_path.read_text())
    cases: dict[str, Any] = {}
    for case in ADIPLS_CASES:
        rec = prov["cases"][case]
        _, calls = _tsv_rows(root / case / "a0tap" / "calls.tsv")
        _, modes = _tsv_rows(root / case / "a0tap" / "modes.tsv")
        with_modes = {r[0] for r in modes}
        for name in ("calls", "modes"):
            got = _sha256(root / case / "a0tap" / f"{name}.tsv")
            if got != rec[f"{name}_tsv_sha256"]:
                raise SystemExit(
                    f"{case}/a0tap/{name}.tsv does not match PROVENANCE.json"
                )
        cases[case] = {
            "calls_tsv_sha256": rec["calls_tsv_sha256"],
            "modes_tsv_sha256": rec["modes_tsv_sha256"],
            "calls_in_calls_tsv": len(calls),
            "calls_with_zero_modes": sum(r[0] not in with_modes for r in calls),
        }
    return {
        "bundle": prov["bundle"],
        "archive_sha256": _bundle_archive_sha256("mesa_adipls_captures"),
        "mesa_release": prov["mesa"]["release"],
        "mesa_git_commit": prov["mesa"]["git_commit"],
        "mesasdk_version": prov["sdk_and_compiler"]["mesasdk_version"],
        "compiler": prov["sdk_and_compiler"]["compiler"],
        "compiler_note": prov["sdk_and_compiler"]["compiler_note"],
        "build_recipe": prov["recipe"]["build"],
        "run_recipe": prov["recipe"]["run"],
        "omp_num_threads": prov["run_configuration"]["OMP_NUM_THREADS"],
        "mesa_skip_optional": prov["run_configuration"]["MESA_SKIP_OPTIONAL"],
        "date": prov["date"],
        "cases": cases,
    }


def _provenance(histories: pathlib.Path) -> dict[str, Any]:
    prov = json.loads((histories / "PROVENANCE.json").read_text())
    captures: dict[str, str] = {}
    for case in GYRE_CASES:
        rel = f"runs/{case}/pulse_tap/modes.tsv"
        captures[rel] = _sha256(histories / rel)
    adipls_root = _adipls_captures_dir()
    adipls = (
        _adipls_provenance(adipls_root) if adipls_root is not None else None
    )
    status = _git("status", "--porcelain", "--", "crates")
    return {
        "generator": GENERATOR,
        "gyre": {
            "bundle": prov["bundle_name"],
            "date": prov["date"],
            "mesa_release": prov["mesa"]["release"],
            "mesa_git_commit": prov["mesa"]["git_commit"],
            "mesasdk_version": prov["sdk_and_compiler"]["mesasdk_version"],
            "compiler": prov["sdk_and_compiler"]["compiler"],
            "math_backend": prov["sdk_and_compiler"]["math_backend"],
            "omp_num_threads": prov["run_configuration"]["OMP_NUM_THREADS"],
            "modes_tsv_sha256": captures,
            "facts": _gyre_facts(histories),
        },
        "adipls": adipls,
        "flexmesa_commit": _git("rev-parse", "HEAD"),
        "flexmesa_crates_dirty": bool(status),
        "require_zero_skips": True,
    }


def _fmt_int(v: int) -> str:
    return f"{v:,}"


def _fmt_gyre_prov(p: dict[str, Any]) -> list[str]:
    g = p["gyre"]
    return [
        f"- **GYRE provenance** (from the `PROVENANCE.json` of bundle "
        f"`{g['bundle']}`, {g['date'][:10]}): MESA {g['mesa_release']} "
        f"(`{g['mesa_git_commit'][:12]}`), SDK `{g['mesasdk_version']}`, "
        f"compiler {g['compiler']}, math backend {g['math_backend']}, "
        f"`OMP_NUM_THREADS={g['omp_num_threads']}`; `pulse_tap/modes.tsv` "
        "sha256 "
        + ", ".join(
            f"`{k.split('/', 2)[2].split('/pulse')[0]}` `{v[:12]}`"
            for k, v in sorted(g["modes_tsv_sha256"].items())
        )
        + "."
    ]


def _fmt_adipls_prov(p: dict[str, Any]) -> list[str]:
    a = p["adipls"]
    if a is None:
        return [
            "- **ADIPLS provenance:** captures not present "
            "(bundle `mesa_adipls_captures` not fetched and "
            "`FLEXMESA_ADIPLS_CAPTURES` unset); "
            "ADIPLS rows are not measured."
        ]
    hashes = ", ".join(
        f"`{c}` calls `{v['calls_tsv_sha256'][:12]}` modes "
        f"`{v['modes_tsv_sha256'][:12]}`"
        for c, v in sorted(a["cases"].items())
    )
    return [
        "- **ADIPLS provenance** (from the `PROVENANCE.json` of bundle "
        f"`{a['bundle']}`, archive sha256 `{a['archive_sha256']}`, "
        f"{a['date']}): MESA {a['mesa_release']} "
        f"(`{a['mesa_git_commit'][:12]}`), SDK `{a['mesasdk_version']}`, "
        f"compiler {a['compiler']} ({a['compiler_note']}); recipe "
        f"`{a['build_recipe']}` then `{a['run_recipe']}` with "
        f"`OMP_NUM_THREADS={a['omp_num_threads']}`, "
        f"`MESA_SKIP_OPTIONAL={a['mesa_skip_optional']}`; sha256 {hashes}."
    ]


def _fmt_limits(doc: dict[str, Any]) -> list[str]:
    """Gaps, disclosures and the cases not in the table."""
    p = doc["provenance"]
    g = p["gyre"]["facts"]
    a = p["adipls"]
    lines = [
        "",
        "## What the table does not show",
        "",
        "- **Zero-mode calls.** GYRE: the captured call list is rebuilt from "
        "`modes.tsv`, so a `get_modes` call that returned no modes has no "
        "row and is not replayed; the bundle holds no separate call list, so "
        "how many such calls MESA made is not known. ADIPLS: the call list is "
        "`calls.tsv` (one line per call), so every call is replayed; calls "
        "in `calls.tsv` with no row in `modes.tsv`: "
        + (
            ", ".join(
                f"`{c}` {v['calls_with_zero_modes']} of "
                f"{_fmt_int(v['calls_in_calls_tsv'])}"
                for c, v in sorted(a["cases"].items())
            )
            if a
            else "not counted (captures absent)"
        )
        + ".",
        "- **GYRE growth rates are zero in MESA's records.** Records with "
        "nonzero `growth_rate_rad_s` in `modes.tsv`: "
        + ", ".join(
            f"`{c}` {_fmt_int(v['records_growth_rate_nonzero'])} of "
            f"{_fmt_int(v['records'])}"
            for c, v in sorted(g.items())
        )
        + ". The 0 ULP match of the two growth-rate rows therefore does not "
        "test a nonzero value.",
        "- **GYRE `m` is not compared.** Records with `m` other than 0 in "
        "`modes.tsv`: "
        + ", ".join(
            f"`{c}` {_fmt_int(v['records_m_nonzero'])}"
            for c, v in sorted(g.items())
        )
        + ".",
        "- **ADIPLS control inputs.** The 14 controls `set_adipls_controls` "
        "writes are taken from the captured call row. The remaining "
        "captured inputs (`dfsig1`, `dfsig2`, `eltrw1/2`, `sgtrw1/2`, "
        "`nsig1`, `nsig2`, `istsig`, `inomd1`) come from the pruned ADIPLS "
        "input; the driver compares them with the captured row of every "
        'call (column "Control-input mismatches" above).',
        "",
        "## Cases with GYRE or ADIPLS calls that are not in the table",
        "",
        "- `astero/fast_newuoa` reaches only `init_gyre` (no `get_modes` "
        "call, `nl = 0`), so there is no call to replay.",
        "- `star/rsp_check_2nd_crossing` makes no GYRE or ADIPLS call.",
        "- `astero/astero_adipls` (ADIPLS through the MESA astero module) "
        "and `astero/surface_effects` (surface-effect corrections applied "
        "to ADIPLS frequencies) are ADIPLS-calling cases outside the seven "
        "class-I cases; they are in the table, replayed like the others.",
    ]
    return lines


def render_md(doc: dict[str, Any]) -> str:
    p = doc["provenance"]
    lines = [
        "<!-- Generated by scripts/audit/gyre_adipls_measurement.py; "
        "do not edit. -->",
        "",
        "# GYRE and ADIPLS: every captured call, bit for bit (G1)",
        "",
        "## Scope",
        "",
        "This table covers the GYRE and ADIPLS calls MESA made, replayed "
        "through the FlexMESA ports **given MESA's captured inputs** "
        "(MESA's own pulsation files for GYRE, MESA's own AMDL arrays and "
        "call controls for ADIPLS). It does not cover the cases end to end: "
        "GYRE and ADIPLS fed by FlexMESA's own star model (G14) are not "
        "measured. `--check` only re-renders this file from the committed "
        ".json; nothing is replayed in CI.",
        "",
        "## Provenance",
        "",
        f"- **Generator:** `{p['generator']}`, with "
        "`FLEXMESA_REQUIRE_ZERO_SKIPS=1`.",
        *_fmt_gyre_prov(p),
        *_fmt_adipls_prov(p),
        f"- **FlexMESA:** `{p['flexmesa_commit'][:12]}`"
        + (
            " with uncommitted crate changes"
            if p["flexmesa_crates_dirty"]
            else ""
        )
        + ".",
        "",
        "A call is one `get_modes(l)` (GYRE) or one per-model `adipls` call "
        "(ADIPLS). A call is fully bit-identical when it returns the same "
        "number of modes as MESA and every compared quantity of every mode "
        "has MESA's 64 bits. ULP distances are over binary64 bit patterns; "
        "for integer quantities the column gives the absolute difference.",
        "",
        "## Per case",
        "",
        "| Case | Code | Calls | Bit-identical calls | Mode-count mismatches | "
        "Errors | Control-input mismatches | Modes (MESA / FlexMESA) | "
        "First differing record |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    def ctl(r: dict[str, Any]) -> str:
        v = r.get("control_input_mismatch_calls")
        return "not checked" if v is None else _fmt_int(v)

    for r in doc["cases"]:
        if r["status"] != "measured":
            lines.append(
                f"| `{r['case']}` | {r['code']} | not measured | | | | | | "
                f"{r['status']}: {r.get('reason', '')} |"
            )
            continue
        first = r["first_differing_call"] or "none"
        lines.append(
            f"| `{r['case']}` | {r['code']} | {_fmt_int(r['calls'])} | "
            f"{_fmt_int(r['calls_identical'])} | "
            f"{_fmt_int(r['calls_mode_count_mismatch'])} | "
            f"{_fmt_int(r['calls_error'])} | "
            f"{ctl(r)} | "
            f"{_fmt_int(r['modes_mesa'])} / {_fmt_int(r['modes_flexmesa'])} | "
            f"{first} |"
        )
    lines += [
        "",
        "## Per quantity",
        "",
        "Records compared are the modes present in both MESA and FlexMESA "
        "for a call (times the number of words for `obs_st` and `csummm`).",
        "",
        "| Case | Quantity | Records compared | Match at 0 ULP | Differ | "
        "Max ULP | Median ULP (differing) | First difference |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in doc["cases"]:
        if r["status"] != "measured":
            continue
        for q in r["quantities"]:
            lines.append(
                f"| `{r['case']}` | `{q['name']}` | "
                f"{_fmt_int(q['compared'])} | "
                f"{_fmt_int(q['zero_ulp'])} | {_fmt_int(q['differ'])} | "
                f"{_fmt_int(q['max_ulp'])} | "
                f"{_fmt_int(q['median_ulp_of_differing'])} | "
                f"{q['first_difference'] or ''} |"
            )
    lines += _fmt_limits(doc)
    lines.append("")
    return "\n".join(lines)


def _order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: CASE_ORDER.index(r["case"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--check",
        action="store_true",
        help="confirm the committed .md is the rendering of the committed "
        ".json (no replay)",
    )
    args = ap.parse_args(argv)

    if args.check:
        doc = json.loads(OUT_JSON.read_text())
        if OUT_MD.read_text() != render_md(doc):
            print(
                f"{OUT_MD.relative_to(REPO_ROOT)} is stale; rerun {GENERATOR}"
            )
            return 1
        print("gyre_adipls_measurement: up to date")
        return 0

    histories = _histories_dir()
    env = dict(os.environ)
    env["FLEXMESA_REQUIRE_ZERO_SKIPS"] = "1"
    env["FLEXMESA_HISTORIES_DIR"] = str(histories)
    captures = _adipls_captures_dir()
    if captures is not None:
        env["FLEXMESA_ADIPLS_CAPTURES"] = str(captures)
    rows = _run_example("flexmesa-gyre", "g1_measure_pulse_taps", env)
    rows += _run_example("flexmesa-adipls", "g1_measure_captures", env)
    doc = {"provenance": _provenance(histories), "cases": _order(rows)}
    OUT_JSON.write_text(json.dumps(doc, indent=2) + "\n")
    OUT_MD.write_text(render_md(doc))
    print(f"wrote {OUT_JSON.relative_to(REPO_ROOT)} and .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
