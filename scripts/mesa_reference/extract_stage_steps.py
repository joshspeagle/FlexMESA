# SPDX-License-Identifier: GPL-3.0-or-later
"""Extract MESA 26.4.1 per-stage step counts from the stored real-MESA runs.

Each stage of a MESA ``test_suite`` case ends with a ``runtime (minutes),
retries, steps <min> <retries> <steps>`` line, written by
``test_suite_after_evolve`` (``star/job/test_suite_extras.inc:94-107``,
print at ``:102-103``) from ``extras_after_evolve``, which
``after_evolve_loop`` calls (``star/job/run_star_support.f90:880``).
``steps`` there is the model number at the end of the stage, so for a stage
that starts at model 0 it is the number of steps taken, and for a stage that
continues a loaded model it includes the models of the earlier stage. The
harness compares FlexMESA's final model number of each stage with this value.

Three kinds of run print these lines differently:

* A sequential ``star`` or ``astero`` run prints one line per stage, and
  every line is a stage.
* A multi-star run (``do_run_multi_stars``, ``star/job/multi_stars_extras.inc``;
  only ``star/twin_studies``) is recognised by the ``read
  inlist_multi_stars_job`` and ``num_stars N`` lines its ``read_controls``
  prints (``multi_stars_extras.inc:159,161``). After the evolve loop it calls
  ``after_evolve_loop`` once per star in star order
  (``multi_stars_extras.inc:91-101``), which prints one line per star, and
  then calls ``test_suite_after_evolve`` once more
  (``multi_stars_extras.inc:105``) with the pointer still on star ``N``,
  which prints star ``N``'s line again. Star ``i`` is stage ``i``; the
  trailing aggregate line is not a stage and is dropped.
* A ``binary`` run prints one line from ``binary/job/
  binary_test_suite_extras.inc:126-127``, which reports star 1's
  ``num_retries`` and ``model_number``. Star 1 can stop evolving before the
  binary does (``binary/double_bh`` turns it into a point mass at helium
  depletion, ``binary/test_suite/double_bh/src/run_binary_extras.f90:
  226-232``, at its model 888, and the binary runs on to model 1022), so the
  stage step count of a binary run is
  the binary model number at termination instead: the ``for model`` value of
  the last binary photo saved before the summary line
  (``binary/private/binary_photos.f90:68``), which
  ``binary/private/run_binary_support.f90:785-786`` saves at the end of every
  run. It is cross-checked against the last row of ``binary_history.data``,
  which ``run_binary_support.f90:749`` writes at termination. The retry count
  stays star 1's, as printed.

``stage_retries`` is MESA's ``num_retries`` at the end of each stage.
``stage_retries_continued`` says, per stage, whether that stage carried on
the count of the stage before it: MESA resets the counter at the start of a
stage only when ``set_initial_number_retries`` is true
(``star/job/run_star_support.f90:2009-2012``, default true in
``star/defaults/star_job.defaults:633``), and prints ``set_initial_number_
retries`` when it does. Otherwise the stage starts from the ``num_retries``
of the model it loads (``star/private/read_model.f90:280-288``, saved by
``star/private/write_model.f90:175``), which for a stage of a sequential run
is the model the stage before wrote. A stage after the first of a sequential
run whose part of ``out.txt`` has no such line is marked ``true``; the first
stage, every star of a multi-star run and a binary run are ``false``, as no
earlier stage of the same run feeds their count.

A completed run that prints no summary line (``star/custom_colors``) uses
the model number of the last row of its single ``history.data``, and the row
says so in ``stage_steps_source``: MESA saves the history of the final step.
A skipped, timed-out or failed run has no step count (empty list), so no
comparison is made for it.

The summary lines are cross-checked against the ``stage_runs`` of each run's
``case_result.json`` and the counts written, with the SHA-256 of every
``out.txt``, to ``benchmarks/history_harness/mesa_stage_steps.json``.

Usage:
    python scripts/mesa_reference/extract_stage_steps.py RUNS_DIR OUT_JSON
where ``RUNS_DIR`` is the ``runs`` directory of the ``mesa-histories``
bundle (``<suite>/<case>/out.txt``); the release, tag, commit, SDK and
compiler recorded in the bundle's ``PROVENANCE.json`` next to it are copied
into the output.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import pathlib
import re
import sys

_STEPS_RE = re.compile(
    r"runtime \(minutes\), retries, steps\s+\S+\s+(\d+)\s+(\d+)"
)
_TERM_RE = re.compile(r"^termination code:\s*(\S+)", re.MULTILINE)
_VERSION_RE = re.compile(r"version_number\s+(r\S+)")
_MULTI_RE = re.compile(r"^ read inlist_multi_stars_job\s*$", re.MULTILINE)
_NUM_STARS_RE = re.compile(r"^ num_stars\s+(\d+)\s*$", re.MULTILINE)
_RESET_RE = re.compile(
    r"^\s*set_initial_number_retries\s+-?\d+\s*$", re.MULTILINE
)
_BINARY_PHOTO_RE = re.compile(
    r"^\s*save \S*\bb_[^,\s]+.*\bfor model\s+(\d+)\s*$", re.MULTILINE
)


@dataclasses.dataclass(frozen=True)
class StageRows:
    """Per-stage counts read from one ``out.txt``.

    Attributes:
        summary_steps: ``steps`` of every summary line, in order, before any
            line is dropped (compared with ``case_result.json``).
        steps: Model number at the end of each stage.
        retries: ``num_retries`` at the end of each stage.
        continued: Whether each stage carried on the previous stage's count.
    """

    summary_steps: list[int]
    steps: list[int]
    retries: list[int]
    continued: list[bool]


def _last_model_number(history: pathlib.Path) -> int:
    """Return ``model_number`` of the last row of a MESA ``history.data``."""
    header: list[str] | None = None
    last = None
    for line in history.read_text(encoding="utf-8").splitlines():
        cols = line.split()
        if header is None:
            if cols and cols[0] == "model_number":
                header = cols
            continue
        if cols:
            last = int(cols[0])
    if header is None or last is None:
        raise ValueError(f"{history}: no model_number rows")
    return last


def stage_rows(suite: str, text: str, label: str = "") -> StageRows:
    """Split the summary lines of one ``out.txt`` into stages.

    Args:
        suite: ``"star"``, ``"binary"`` or ``"astero"``.
        text: Contents of the stored ``out.txt``.
        label: Case label for error messages.

    Returns:
        The per-stage counts (see the module docstring for the rules).

    Raises:
        ValueError: The summary lines do not have the structure the rule for
            this kind of run expects.
    """
    matches = list(_STEPS_RE.finditer(text))
    summary = [int(m.group(2)) for m in matches]
    retries = [int(m.group(1)) for m in matches]
    if not matches:
        return StageRows([], [], [], [])
    if suite == "binary":
        if len(matches) != 1:
            raise ValueError(
                f"{label}: binary run has {len(matches)} summary lines, "
                "expected 1"
            )
        photos = list(_BINARY_PHOTO_RE.finditer(text, 0, matches[0].start()))
        if not photos:
            raise ValueError(
                f"{label}: no binary photo line before the summary line"
            )
        steps = [int(photos[-1].group(1))]
        return StageRows(summary, steps, retries, [False])
    if _MULTI_RE.search(text):
        found = _NUM_STARS_RE.search(text)
        if found is None:
            raise ValueError(f"{label}: multi-star run prints no num_stars")
        n = int(found.group(1))
        if len(matches) != n + 1:
            raise ValueError(
                f"{label}: multi-star run with num_stars = {n} has "
                f"{len(matches)} summary lines, expected {n + 1}"
            )
        if (summary[-1], retries[-1]) != (summary[n - 1], retries[n - 1]):
            raise ValueError(
                f"{label}: trailing multi-star summary line does not repeat "
                f"star {n}'s"
            )
        return StageRows(summary, summary[:n], retries[:n], [False] * n)
    continued = [False]
    for prev, cur in itertools.pairwise(matches):
        segment = text[prev.end() : cur.start()]
        continued.append(_RESET_RE.search(segment) is None)
    return StageRows(summary, summary, retries, continued)


def extract(runs_dir: pathlib.Path) -> dict[str, object]:
    """Return the stage-step table of every case under ``runs_dir``."""
    cases: dict[str, object] = {}
    versions: set[str] = set()
    for out in sorted(runs_dir.glob("*/*/out.txt")):
        suite, case = out.parent.parent.name, out.parent.name
        label = f"{suite}/{case}"
        raw = out.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        versions.update(_VERSION_RE.findall(text))
        rows = stage_rows(suite, text, label)
        result = json.loads(
            (out.parent / "case_result.json").read_text(encoding="utf-8")
        )
        recorded = [int(s["steps"]) for s in result.get("stage_runs") or []]
        if recorded and recorded != rows.summary_steps:
            raise ValueError(
                f"{label}: out.txt summary steps {rows.summary_steps} differ "
                f"from case_result.json {recorded}"
            )
        bin_hist = out.parent / "binary_history.data"
        if suite == "binary" and rows.steps and bin_hist.is_file():
            last = _last_model_number(bin_hist)
            if last != rows.steps[0]:
                raise ValueError(
                    f"{label}: binary photo model {rows.steps[0]} differs "
                    f"from binary_history.data last row {last}"
                )
        source = "out.txt"
        steps, retries, continued = rows.steps, rows.retries, rows.continued
        if not steps:
            files = result.get("history_files") or []
            if result.get("status") == "ok" and len(files) == 1:
                steps = [_last_model_number(out.parent / files[0])]
                source = "history.data last row"
            else:
                source = "none (run not completed or skipped)"
            retries = []
            continued = []
        cases[label] = {
            "stage_steps_source": source,
            "stage_steps": steps,
            "stage_retries": retries,
            "stage_retries_continued": continued,
            "termination_codes": _TERM_RE.findall(text),
            "out_txt_sha256": hashlib.sha256(raw).hexdigest(),
        }
    bundle = runs_dir.parent / "PROVENANCE.json"
    meta = (
        json.loads(bundle.read_text(encoding="utf-8"))
        if bundle.is_file()
        else {}
    )
    mesa = meta.get("mesa", {})
    sdk = meta.get("sdk_and_compiler", {})
    return {
        "provenance": {
            "bundle": meta.get("bundle_name"),
            "mesa_release": mesa.get("release"),
            "mesa_git_tag": mesa.get("git_tag"),
            "mesa_git_commit": mesa.get("git_commit"),
            "mesasdk_version": sdk.get("mesasdk_version"),
            "compiler": sdk.get("compiler"),
            "mesa_version_number": sorted(versions),
            "source": (
                "runs/<suite>/<case>/out.txt of the mesa-histories bundle"
            ),
            "rule": (
                "steps of the 'runtime (minutes), retries, steps' line that "
                "ends each stage: the model number at the end of the stage; "
                "a multi-star run drops its trailing aggregate line "
                "(star/job/multi_stars_extras.inc:105) and has one stage per "
                "star; a binary run uses the binary model number of its "
                "final photo (binary/private/binary_photos.f90:68)"
            ),
            "script": "scripts/mesa_reference/extract_stage_steps.py",
        },
        "cases": cases,
    }


def main(argv: list[str]) -> int:
    """Write the stage-step table (see module docstring)."""
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    table = extract(pathlib.Path(argv[0]))
    pathlib.Path(argv[1]).write_text(
        json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
