#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tabulate the per-inlist counters of MESA 26.4.1's own ``testhub.yml``.

Every MESA ``test_suite`` run appends one entry per inlist to
``testhub.yml`` in the case directory. The ``- inlist: <name>`` line comes
from the test-suite driver, and the counters from ``test_suite_testhub_end``
(``star/job/test_suite_extras.inc:16-57``; the binary version,
``binary/job/binary_test_suite_extras.inc:16-81``, reports star 1's model
number and sums the counters of both stars when both evolve). Per inlist:

* ``model_number`` and ``num_retries``: the values in the saved model at the
  end of the inlist, cumulative across inlists that load an earlier model;
* ``steps`` (``total_steps_finished``), ``retries``, ``redos``,
  ``solver_calls_made``, ``solver_calls_failed`` and ``solver_iterations``:
  counters of the MESA process that ran the inlist;
* ``runtime_minutes``, ``star_age`` and ``log_rel_run_E_err`` (kept only in
  the verbatim file; the runtime is machine-dependent).

A reference run's file is committed verbatim beside its reference history as
``benchmarks/history_harness/reference_histories/<suite>/<case>.testhub.yml``
(the ``mesa-histories`` bundle does not carry it). This script turns those
files into ``benchmarks/history_harness/mesa_testhub_26_4_1.json``, so the
counters can be compared with FlexMESA's without a data download.

Each entry of a case's ``inlists`` list is one counter block, in file order,
with ``block`` its 1-based position under its inlist line. Most inlists have
one block. Two kinds of run write several, and the table records them as
written without interpreting them:

* a multi-star run (``do_run_multi_stars``, only ``star/twin_studies``)
  writes one block per star and then a copy of the last star's block
  (``star/job/multi_stars_extras.inc:91-105``);
* an ``astero`` search run writes one block per search track, and MESA does
  not reset every counter between tracks (in ``astero/fast_from_file`` the
  second block's ``steps`` is twice the first's while its
  ``solver_calls_made`` is not).

No case totals are formed, because neither kind of block can be summed.
A block that ends after its ``- inlist:`` line (the run printed no
``test_suite_after_evolve`` summary, as ``star/custom_colors``) is kept with
``complete = false`` and no counters.

Usage:
    python scripts/mesa_reference/extract_testhub.py            # rewrite
    python scripts/mesa_reference/extract_testhub.py --check
    python scripts/mesa_reference/extract_testhub.py --import RUNS_DIR
where ``RUNS_DIR`` holds ``<suite>/<case>/testhub.yml`` of the stored
MESA 26.4.1 runs; ``--import`` copies those files into the repository
(after checking that every line parses) and then rewrites the table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import tomllib
from typing import Any

#: One-line description for ``--help`` (``__doc__`` is ``None`` under
#: ``python -OO``).
_DESCRIPTION = (
    "Tabulate the per-inlist counters of MESA 26.4.1's own ``testhub.yml``."
)
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "benchmarks" / "history_harness"
REF_DIR = HARNESS_DIR / "reference_histories"
TABLE_PATH = HARNESS_DIR / "mesa_testhub_26_4_1.json"
STAGE_STEPS_PATH = HARNESS_DIR / "mesa_stage_steps.json"
MANIFEST_PATH = HARNESS_DIR / "case_manifest.toml"
SUFFIX = ".testhub.yml"

#: Integer counters written for every inlist, in file order.
INT_KEYS: tuple[str, ...] = (
    "model_number",
    "num_retries",
    "steps",
    "retries",
    "redos",
    "solver_calls_made",
    "solver_calls_failed",
    "solver_iterations",
)
#: Real-valued fields, kept verbatim in the file but not tabulated.
SKIPPED_KEYS: frozenset[str] = frozenset(
    {"runtime_minutes", "star_age", "log_rel_run_E_err"}
)
_LIST_KEYS = frozenset({"extra_testhub_names", "extra_testhub_vals"})

_INLIST_RE = re.compile(r"^    - inlist: (\S+)\s*$")
_FIELD_RE = re.compile(r"^      ([a-z_A-Z0-9]+):(?:\s+(\S+))?\s*$")
_ITEM_RE = re.compile(r"^            - +(\S+)\s*$")


def parse_testhub(text: str, label: str) -> list[dict[str, Any]]:
    """Parse one ``testhub.yml`` into its per-inlist entries.

    Args:
        text: File contents, in the fixed layout MESA writes.
        label: ``<suite>/<case>``, for error messages.

    Returns:
        One dict per inlist with ``inlist``, ``complete`` and, when complete,
        every key of :data:`INT_KEYS` (``int``) plus ``extra_testhub``
        (``{name: value}``, values as written).

    Raises:
        ValueError: If a line does not match MESA's layout, a field repeats
            or is unknown, a counter is not an integer, or the extra names
            and values differ in number.
    """
    entries: list[dict[str, Any]] = []
    fields: dict[str, Any] = {}
    lists: dict[str, list[str]] = {}
    current_list: str | None = None

    def close() -> None:
        if not entries:
            return
        entry = entries[-1]
        names = lists.get("extra_testhub_names", [])
        vals = lists.get("extra_testhub_vals", [])
        if len(names) != len(vals):
            raise ValueError(
                f"{label}: {entry['inlist']}: {len(names)} extra names, "
                f"{len(vals)} values"
            )
        present = [k for k in INT_KEYS if k in fields]
        if present and len(present) != len(INT_KEYS):
            missing = sorted(set(INT_KEYS) - set(present))
            raise ValueError(f"{label}: {entry['inlist']}: missing {missing}")
        entry["complete"] = bool(present)
        if present:
            entry.update({k: fields[k] for k in INT_KEYS})
            entry["extra_testhub"] = {
                n.strip("'"): v for n, v in zip(names, vals, strict=True)
            }

    for lineno, line in enumerate(text.splitlines(), start=1):
        where = f"{label}:{lineno}"
        if not line.strip():
            continue
        if m := _INLIST_RE.match(line):
            close()
            entries.append({"inlist": m.group(1)})
            fields, lists, current_list = {}, {}, None
            continue
        if not entries:
            raise ValueError(f"{where}: field before the first inlist")
        if m := _ITEM_RE.match(line):
            if current_list is None:
                raise ValueError(f"{where}: list item outside a list")
            lists[current_list].append(m.group(1))
            continue
        m = _FIELD_RE.match(line)
        if m is None:
            raise ValueError(f"{where}: unexpected line {line!r}")
        key, value = m.group(1), m.group(2)
        if key == "runtime_minutes" and (fields or lists):
            # A second block under the same inlist line (one per star of a
            # multi-star run, one per astero search track).
            close()
            entries.append({"inlist": entries[-1]["inlist"]})
            fields, lists, current_list = {}, {}, None
        if key in fields or key in lists:
            raise ValueError(f"{where}: {key} repeats")
        current_list = None
        if key in _LIST_KEYS and value is None:
            lists[key] = []
            current_list = key
        elif key in INT_KEYS and value is not None:
            try:
                fields[key] = int(value)
            except ValueError as exc:
                raise ValueError(f"{where}: {key} = {value!r}") from exc
        elif key in SKIPPED_KEYS and value is not None:
            fields[key] = value
        else:
            raise ValueError(f"{where}: unknown field {key!r}")
    close()
    if not entries:
        raise ValueError(f"{label}: no inlist entries")
    return entries


def case_row(text: str, label: str) -> dict[str, Any]:
    """Return the table row of one case from its ``testhub.yml`` text."""
    inlists = parse_testhub(text, label)
    seen: dict[str, int] = {}
    for prev, entry in zip([None, *inlists], inlists, strict=False):
        name = entry["inlist"]
        same = prev is not None and prev["inlist"] == name
        seen[name] = seen.get(name, 0) + 1 if same else 1
        entry["block"] = seen[name]
    return {
        "testhub_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "inlists": inlists,
        "complete": all(e["complete"] for e in inlists),
    }


def manifest_cases() -> list[tuple[str, str]]:
    """Return every ``(suite, case)`` of the case manifest, in its order."""
    with MANIFEST_PATH.open("rb") as fh:
        data = tomllib.load(fh)
    return [(str(c["suite"]), str(c["case"])) for c in data["cases"]]


def build_table(ref_dir: pathlib.Path = REF_DIR) -> dict[str, Any]:
    """Build the table from the committed ``<suite>/<case>.testhub.yml``.

    Args:
        ref_dir: Directory holding ``<suite>/<case>.testhub.yml``.

    Returns:
        ``{"provenance": ..., "cases": {"<suite>/<case>": row}}``.

    Raises:
        ValueError: If a manifest case has no file or a file does not parse.
    """
    cases: dict[str, Any] = {}
    for suite, case in manifest_cases():
        label = f"{suite}/{case}"
        path = ref_dir / suite / f"{case}{SUFFIX}"
        if not path.is_file():
            raise ValueError(f"{label}: no {path.name}")
        cases[label] = case_row(path.read_text(encoding="utf-8"), label)
    stage = json.loads(STAGE_STEPS_PATH.read_text(encoding="utf-8"))
    prov = stage["provenance"]
    return {
        "provenance": {
            "mesa_release": prov["mesa_release"],
            "mesa_git_tag": prov["mesa_git_tag"],
            "mesa_git_commit": prov["mesa_git_commit"],
            "mesasdk_version": prov["mesasdk_version"],
            "compiler": prov["compiler"],
            "source": (
                "benchmarks/history_harness/reference_histories/<suite>/"
                "<case>.testhub.yml, verbatim copies of the testhub.yml each "
                "stored MESA 26.4.1 reference run wrote (the same runs as "
                "the mesa-histories bundle)"
            ),
            "writer": (
                "star/job/test_suite_extras.inc:16-57 and "
                "binary/job/binary_test_suite_extras.inc:16-81"
            ),
            "script": "scripts/mesa_reference/extract_testhub.py",
        },
        "cases": cases,
    }


def render(table: dict[str, Any]) -> str:
    """Return the committed JSON text of ``table``."""
    return json.dumps(table, indent=2, sort_keys=True) + "\n"


def import_runs(runs_dir: pathlib.Path, ref_dir: pathlib.Path = REF_DIR) -> int:
    """Copy each manifest case's ``testhub.yml`` from ``runs_dir``.

    Args:
        runs_dir: Directory of ``<suite>/<case>/testhub.yml``.
        ref_dir: Destination of ``<suite>/<case>.testhub.yml``.

    Returns:
        The number of files copied.

    Raises:
        ValueError: If a manifest case has no file or a file does not parse.
    """
    n = 0
    for suite, case in manifest_cases():
        src = runs_dir / suite / case / "testhub.yml"
        if not src.is_file():
            raise ValueError(f"{suite}/{case}: no testhub.yml in {runs_dir}")
        text = src.read_text(encoding="utf-8")
        parse_testhub(text, f"{suite}/{case}")
        dest = ref_dir / suite / f"{case}{SUFFIX}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    """Write or check the testhub table (see module docstring)."""
    parser = argparse.ArgumentParser(description=_DESCRIPTION)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--import", dest="runs_dir", default=None)
    ns = parser.parse_args(argv)
    if ns.runs_dir is not None:
        n = import_runs(pathlib.Path(ns.runs_dir))
        print(f"copied {n} testhub.yml files")
    text = render(build_table())
    if ns.check:
        current = (
            TABLE_PATH.read_text(encoding="utf-8")
            if TABLE_PATH.is_file()
            else ""
        )
        if current != text:
            print(
                f"{TABLE_PATH.name} is stale; rerun "
                "scripts/mesa_reference/extract_testhub.py",
                file=sys.stderr,
            )
            return 1
        print(f"{TABLE_PATH.name} is up to date")
        return 0
    TABLE_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {TABLE_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
