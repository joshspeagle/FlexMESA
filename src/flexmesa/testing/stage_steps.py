# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-stage step counts of MESA 26.4.1 and FlexMESA, and their difference.

A faithful port takes the same steps as MESA, stage by stage, so the step
count of each stage is a fidelity signal in its own right (``DECISIONS
#69``). MESA prints, at the end of every stage, the model number reached
(``runtime (minutes), retries, steps``). For a stage that starts at model 0
that is the number of steps; for a stage that continues a loaded model it
includes the earlier models. FlexMESA reports the model number at the end of
each stage the same way, so the two are compared directly.

The MESA counts are read from
``benchmarks/history_harness/mesa_stage_steps.json``, written by
``scripts/mesa_reference/extract_stage_steps.py`` from the stored real-MESA
runs. The harness runs a case with its optional stages skipped, so FlexMESA
may report fewer stages than a full MESA run; the stages are aligned from the
end.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib

from flexmesa.testing import case_manifest

__all__ = [
    "StageDelta",
    "load_mesa_stage_steps",
    "stage_deltas",
    "stage_retries_taken",
    "step_bound",
]

_DATA = pathlib.Path("benchmarks") / "history_harness" / "mesa_stage_steps.json"


@dataclasses.dataclass(frozen=True)
class StageDelta:
    """Step counts of one aligned stage.

    Attributes:
        stage: 1-based stage index in FlexMESA's run.
        run: FlexMESA's model number at the end of the stage.
        mesa: MESA's model number at the end of the stage, or ``None`` when
            MESA reports no such stage.
    """

    stage: int
    run: int
    mesa: int | None

    @property
    def delta(self) -> int | None:
        """Return ``run - mesa``, or ``None`` when MESA has no such stage."""
        return None if self.mesa is None else self.run - self.mesa


def load_mesa_stage_steps(
    path: pathlib.Path | None = None,
) -> dict[tuple[str, str], tuple[int, ...]]:
    """Read the MESA per-stage step counts.

    Args:
        path: Optional path of ``mesa_stage_steps.json`` (default: the
            committed file).

    Returns:
        ``{(suite, case): stage steps}``; empty when the file is absent.
    """
    src = path or case_manifest.repo_root() / _DATA
    if not src.is_file():
        return {}
    raw = json.loads(src.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], tuple[int, ...]] = {}
    for label, row in raw["cases"].items():
        suite, _, case = label.partition("/")
        out[(suite, case)] = tuple(int(n) for n in row["stage_steps"])
    return out


def stage_retries_taken(
    retries: tuple[int, ...], continued: tuple[bool, ...]
) -> tuple[int, ...]:
    """Return the retries MESA took within each stage.

    MESA prints ``num_retries`` at the end of each stage. A stage that does
    not reset the counter (``set_initial_number_retries = .false.``,
    ``star/job/run_star_support.f90:2009-2012``) starts from the count saved
    in the model it loads (``star/private/read_model.f90:280-288``), which is
    the previous stage's final count, so its own retries are the difference.

    Args:
        retries: ``num_retries`` at the end of each stage.
        continued: Whether each stage carried on the previous stage's count
            (``False`` for the first stage).

    Returns:
        One value per stage: ``retries[k] - retries[k - 1]`` for a continued
        stage ``k >= 1``, else ``retries[k]``.

    Raises:
        ValueError: The two tuples differ in length, or the first stage is
            marked continued.
    """
    if len(retries) != len(continued):
        raise ValueError(
            f"{len(retries)} stage retries but {len(continued)} flags"
        )
    if continued and continued[0]:
        raise ValueError("the first stage has no previous stage to continue")
    return tuple(
        r - retries[k - 1] if continued[k] else r for k, r in enumerate(retries)
    )


def load_mesa_stage_retries(
    path: pathlib.Path | None = None,
) -> dict[tuple[str, str], tuple[int, ...]]:
    """Read the retries MESA took within each stage.

    The table records ``num_retries`` at the end of each stage and whether
    each stage carried on the previous stage's count
    (``stage_retries_continued``); :func:`stage_retries_taken` turns the two
    into per-stage retries, so their sum counts each retry once. A row
    without the flags is read as resetting at every stage.

    Args:
        path: Optional path of ``mesa_stage_steps.json`` (default: the
            committed file).

    Returns:
        ``{(suite, case): retries taken per stage}`` for cases that list one
        value per stage; empty when the file is absent.
    """
    src = path or case_manifest.repo_root() / _DATA
    if not src.is_file():
        return {}
    raw = json.loads(src.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], tuple[int, ...]] = {}
    for label, row in raw["cases"].items():
        retries = tuple(int(n) for n in row.get("stage_retries") or [])
        if len(retries) != len(row["stage_steps"]):
            continue
        continued = tuple(
            bool(c)
            for c in row.get("stage_retries_continued")
            or [False] * len(retries)
        )
        suite, _, case = label.partition("/")
        out[(suite, case)] = stage_retries_taken(retries, continued)
    return out


def stage_deltas(
    run: tuple[int, ...], mesa: tuple[int, ...]
) -> tuple[StageDelta, ...]:
    """Align FlexMESA's stages with MESA's from the end and pair them.

    Args:
        run: FlexMESA's model number at the end of each stage.
        mesa: MESA's model number at the end of each stage.

    Returns:
        One pair per FlexMESA stage. A run with more stages than MESA gets
        ``mesa=None`` for the extra leading stages.
    """
    offset = len(mesa) - len(run)
    return tuple(
        StageDelta(
            i + 1,
            n,
            mesa[i + offset] if 0 <= i + offset < len(mesa) else None,
        )
        for i, n in enumerate(run)
    )


def step_bound(mesa_steps: int, margin_abs: int, margin_frac: float) -> int:
    """Return the largest stage step count tolerated before a stop.

    Args:
        mesa_steps: MESA's model number at the end of the stage.
        margin_abs: Smallest margin, in steps.
        margin_frac: Margin as a fraction of ``mesa_steps``.

    Returns:
        ``mesa_steps + max(margin_abs, ceil(margin_frac * mesa_steps))``.
    """
    return mesa_steps + max(margin_abs, math.ceil(margin_frac * mesa_steps))
