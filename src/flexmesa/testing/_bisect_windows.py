# SPDX-License-Identifier: GPL-3.0-or-later
"""Windows, bounds and window choice of ``flexmesa trace bisect``.

The pure part of :mod:`flexmesa.testing.trace_bisect`: reading the window a
MESA step dump holds, finding the dumps of one case on disk, the bisection
interval and how one comparison narrows it, which dump to compare next or
which MESA window to make, and the closing report. Nothing here runs a
command.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
from collections.abc import Sequence

from flexmesa.testing import stepdump_compare


@dataclasses.dataclass(frozen=True)
class Window:
    """A MESA step-dump window of one case.

    Attributes:
        first_model: ``FLEXMESA_STEPDUMP_FIRST``, or ``None`` for a dump of
            the first models of the run.
        steps: Models per star.
        stage: 1-based stage (``./rn`` process that reaches the solver).
        occurrence: Crossing of ``first_model`` that opens the window.
        path: The MESA dump, or ``None`` for a window not made yet.
        source: Where the dump comes from (bundle name or ``work``).
    """

    first_model: int | None
    steps: int
    stage: int
    occurrence: int
    path: pathlib.Path | None = None
    source: str = "work"

    @property
    def window_id(self) -> str:
        """Returns ``s<stage>_k<occurrence>_m<first>_n<steps>``.

        The start-of-run window has ``m0``.
        """
        first = 0 if self.first_model is None else self.first_model
        return f"s{self.stage}_k{self.occurrence}_m{first}_n{self.steps}"


@dataclasses.dataclass(frozen=True)
class Probe:
    """The outcome of comparing one window.

    Attributes:
        window_id: :attr:`Window.window_id`.
        first: First MESA model number in the window.
        last: Last MESA model number in the window.
        div_model: Model of the first difference (MESA's number, FlexMESA's
            when MESA has no model there), or ``None`` when the window
            agrees.
        div_index: 0-based position of that model in the window.
        report: The comparison report.
    """

    window_id: str
    first: int
    last: int
    div_model: int | None
    div_index: int | None
    report: str


@dataclasses.dataclass
class Bounds:
    """The bisection interval.

    Attributes:
        lo: Last model known to agree (``run_first - 1`` or 0 at the start).
        hi: First model known or assumed to differ.
        hi_probe: The probe that showed the difference at ``hi``, or
            ``None`` while ``hi`` is the harness's bound.
        run_first: First model of the run, when a start-of-run dump says.
    """

    lo: int
    hi: int
    hi_probe: Probe | None = None
    run_first: int | None = None

    def found(self) -> bool:
        """Returns whether the first differing model is pinned down."""
        if self.hi_probe is None:
            return False
        return self.hi - 1 <= self.lo or self.hi == self.run_first

    def update(self, probe: Probe) -> None:
        """Narrows the interval with one probe.

        Args:
            probe: A finished probe.
        """
        if probe.div_model is None:
            self.lo = max(self.lo, probe.last)
            return
        if probe.div_index is not None and probe.div_index > 0:
            self.lo = max(self.lo, probe.div_model - 1)
        if self.hi_probe is None or probe.div_model <= self.hi:
            self.hi = probe.div_model
            self.hi_probe = probe


def dump_header(path: pathlib.Path) -> dict[str, str]:
    """Returns the ``# key: value`` header lines of a dump.

    Args:
        path: A ``.stepdump`` file.

    Returns:
        Header keys to values (the first value of a repeated key).
    """
    head: dict[str, str] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            key, _, val = line[1:].partition(":")
            head.setdefault(key.strip(), val.strip())
    return head


def dump_models(path: pathlib.Path) -> tuple[int, int] | None:
    """Returns the first and last model numbers of a dump's records.

    Only the first ``RUN`` section holding records counts, as in the
    comparison.

    Args:
        path: A ``.stepdump`` file.

    Returns:
        ``(first, last)`` over the ``CALL`` records, or ``None`` when the
        dump holds none.
    """
    first: int | None = None
    last = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("RUN") and first is not None:
                break
            if line.startswith("CALL "):
                model = int(line.split(maxsplit=3)[2])
                first = model if first is None else min(first, model)
                last = max(last, model)
    return None if first is None else (first, last)


def restart_evidence(
    path: pathlib.Path, stage: int | None = None
) -> str | None:
    """Returns where a dump shows a star's model numbers restarting.

    Two kinds of evidence count, in the first ``RUN`` section holding
    records: a ``RESTART id model previous stage`` record (FlexMESA writes
    one for every drop of the numbering within a dumped stage, before or
    inside the window), and a drop of the model number between consecutive
    ``CALL`` records of one star (visible in either side's dump, inside the
    window only).

    Args:
        path: A ``.stepdump`` file.
        stage: Count only ``RESTART`` records of this stage (a scan of a
            whole run); ``None`` counts every one.

    Returns:
        A description of the first restart, or ``None``.
    """
    last: dict[str, int] = {}
    seen_records = False
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("RUN"):
                if seen_records:
                    break
                continue
            if line.startswith("RESTART "):
                parts = line.split()
                _, r_star, r_model, r_prev = parts[:4]
                r_stage = int(parts[4]) if len(parts) > 4 else None
                if stage is not None and r_stage not in (None, stage):
                    continue
                where = "" if r_stage is None else f" in stage {r_stage}"
                return f"star {r_star} model {r_prev} -> {r_model}{where}"
            if line.startswith("CALL "):
                seen_records = True
                _, star, model_s = line.split(maxsplit=3)[:3]
                model = int(model_s)
                prev_m = last.get(star)
                if prev_m is not None and model < prev_m:
                    return f"star {star} model {prev_m} -> {model}"
                last[star] = model
    return None


def window_of_dump(path: pathlib.Path, source: str) -> Window | None:
    """Returns the window a MESA dump holds, from its header.

    Args:
        path: A ``.stepdump`` file.
        source: Label for the report.

    Returns:
        The window, or ``None`` when the header names no window size.
    """
    head = dump_header(path)
    try:
        steps = int(head["steps_per_star"])
    except (KeyError, ValueError):
        return None
    first_raw = head.get("first_model", "")
    first = int(first_raw) if first_raw.isdigit() else None
    m = re.match(r"\d+", head.get("stage", ""))
    # A dump of every stage compares its first RUN section with records.
    stage = int(m.group()) if m else 1
    occ_raw = head.get("occurrence", "1")
    occ = int(occ_raw) if occ_raw.isdigit() else 1
    return Window(first, steps, stage, occ, path, source)


def find_windows(
    suite: str,
    case: str,
    stage: int,
    occurrence: int,
    roots: Sequence[tuple[pathlib.Path, str]],
) -> list[Window]:
    """Returns the MESA windows on disk for one case, stage and occurrence.

    Args:
        suite: ``star``, ``binary`` or ``astero``.
        case: Case name.
        stage: Stage to bisect.
        occurrence: Occurrence of the window first model.
        roots: ``(directory, source label)`` pairs, each holding
            ``<suite>/<case>.stepdump`` directly or one level down
            (``<window id>/<suite>/<case>.stepdump``).

    Returns:
        Windows of that stage and occurrence, sorted by first model, steps
        and path. A start-of-run dump counts for stage 1, occurrence 1.
    """
    rel = pathlib.Path(suite) / f"{case}.stepdump"
    out: dict[pathlib.Path, Window] = {}
    for root, source in roots:
        if not root.is_dir():
            continue
        paths = [root / rel, *sorted(root.glob(f"*/{rel}"))]
        for path in paths:
            if not path.is_file() or path.resolve() in out:
                continue
            w = window_of_dump(path, source)
            if w is None or w.stage != stage:
                continue
            if w.first_model is None:
                if occurrence != 1:
                    continue
            elif w.occurrence != occurrence:
                continue
            out[path.resolve()] = w
    return sorted(
        out.values(),
        key=lambda w: (w.first_model or 0, w.steps, str(w.path)),
    )


def choose_known(
    windows: Sequence[tuple[Window, tuple[int, int]]],
    probed: set[str],
    bounds: Bounds,
) -> Window | None:
    """Returns the next dump on disk to probe, or ``None``.

    Args:
        windows: Windows with their ``(first, last)`` models.
        probed: Window ids already probed.
        bounds: Current interval.

    Returns:
        Among the unprobed windows that hold a model in ``(lo, hi]``
        (``hi`` included while it is only the harness's bound), the one whose
        models are nearest the middle of the interval.
    """
    top = bounds.hi if bounds.hi_probe is None else bounds.hi - 1
    cands = [
        (w, span)
        for w, span in windows
        if w.window_id not in probed and span[1] > bounds.lo and span[0] <= top
    ]
    if not cands:
        return None
    mid2 = bounds.lo + top
    cands.sort(
        key=lambda ws: (abs(ws[1][0] + ws[1][1] - mid2), ws[1][0], ws[0].steps)
    )
    return cands[0][0]


def plan_window(
    bounds: Bounds,
    stage: int,
    occurrence: int,
    max_window: int,
    probe_steps: int,
) -> Window:
    """Returns the MESA window to make when no dump on disk helps.

    Args:
        bounds: Current interval.
        stage: Stage to bisect.
        occurrence: Occurrence of the window first model.
        max_window: Most models a covering window may hold.
        probe_steps: Models of a midpoint window.

    Returns:
        A window over ``lo + 1 .. hi`` when that holds at most
        ``max_window`` models, else ``probe_steps`` models from the middle.
    """
    first = bounds.lo + 1
    span = bounds.hi - bounds.lo
    if bounds.hi_probe is not None:
        span -= 1  # hi itself is known to differ
    if span <= max_window:
        return Window(first, max(span, 1), stage, occurrence)
    mid = bounds.lo + (bounds.hi - bounds.lo) // 2
    return Window(mid, probe_steps, stage, occurrence)


def probe_of(
    window_id: str,
    mesa: pathlib.Path,
    flex: pathlib.Path,
    ignore: frozenset[str],
) -> Probe:
    """Compares a FlexMESA dump with a MESA window.

    Args:
        window_id: Id of the window.
        mesa: MESA dump.
        flex: FlexMESA dump of the same window.
        ignore: See :func:`stepdump_compare.first_divergence`.

    Returns:
        The probe.

    Raises:
        ValueError: If the MESA dump holds no records.
    """
    span = dump_models(mesa)
    if span is None:
        raise ValueError(f"{mesa}: no CALL records")
    a = stepdump_compare.parse_dump(mesa.read_text(encoding="utf-8"))
    b = stepdump_compare.parse_dump(flex.read_text(encoding="utf-8"))
    div = first_divergence_by_model(a, b, ignore)
    report = stepdump_compare.format_report(a, b, div)
    if ignore:
        report = f"ignored: {', '.join(sorted(ignore))}\n" + report
    if div is None:
        return Probe(window_id, span[0], span[1], None, None, report)
    report += _dt_line(a, b, div.star, div.model_index)
    model = div.mesa_model if div.mesa_model >= 0 else div.flex_model
    return Probe(window_id, span[0], span[1], model, div.model_index, report)


def _one_star(
    dump: stepdump_compare.StepDump, star: int
) -> stepdump_compare.StepDump:
    """Returns a copy of ``dump`` holding only the blocks of ``star``."""
    return dataclasses.replace(
        dump,
        blocks={star: dump.blocks[star]} if star in dump.blocks else {},
    )


def first_divergence_by_model(
    mesa: stepdump_compare.StepDump,
    flex: stepdump_compare.StepDump,
    ignore: frozenset[str] = frozenset(),
) -> stepdump_compare.Divergence | None:
    """Returns the first difference in model order over every star.

    :func:`stepdump_compare.first_divergence` reports the first difference
    of the lowest star id first; for a binary the bisect needs the earliest
    model at which either star differs, so each star is compared on its own
    and the lowest model wins (the lower star id on a tie).

    Args:
        mesa: MESA dump.
        flex: FlexMESA dump.
        ignore: See :func:`stepdump_compare.first_divergence`.

    Returns:
        The earliest divergence, or ``None`` when every star agrees.
    """
    best: tuple[int, int, stepdump_compare.Divergence] | None = None
    for star in sorted(set(mesa.blocks) | set(flex.blocks)):
        div = stepdump_compare.first_divergence(
            _one_star(mesa, star), _one_star(flex, star), ignore
        )
        if div is None:
            continue
        model = div.mesa_model if div.mesa_model >= 0 else div.flex_model
        if best is None or (model, star) < best[:2]:
            best = (model, star, div)
    return None if best is None else best[2]


def _dt_line(
    mesa: stepdump_compare.StepDump,
    flex: stepdump_compare.StepDump,
    star: int,
    index: int,
) -> str:
    """Returns a report line when the first ``CALL`` ``dt`` of a model differs.

    The zone records are compared before the solver records, so a different
    timestep shows first as different residuals; this line names it.

    Args:
        mesa: MESA dump.
        flex: FlexMESA dump.
        star: Star id.
        index: 0-based model position.

    Returns:
        The line, or an empty string when the ``dt`` bits agree or a side
        has no ``CALL`` record there.
    """
    a_blocks = mesa.blocks.get(star, [])
    b_blocks = flex.blocks.get(star, [])
    if index >= len(a_blocks) or index >= len(b_blocks):
        return ""
    calls = [
        next((r for r in blk.solver if r.tag == "CALL"), None)
        for blk in (a_blocks[index], b_blocks[index])
    ]
    ra, rb = calls
    if ra is None or rb is None or ra.bits[0] == rb.bits[0]:
        return ""
    fa = stepdump_compare.bits_to_float(ra.bits[0])
    fb = stepdump_compare.bits_to_float(rb.bits[0])
    return (
        f"  the timestep differs at this model: CALL dt MESA {fa:.17e} "
        f"({ra.bits[0]:016X}), FlexMESA {fb:.17e} ({rb.bits[0]:016X}), "
        f"ratio {fb / fa:.9f}\n"
    )


def first_diverging_model(report: pathlib.Path, suite: str, case: str) -> int:
    """Returns the harness's first diverging model of one case.

    Args:
        report: ``flexmesa harness run --json-out`` file.
        suite: Suite of the case.
        case: Case name.

    Returns:
        ``comparison.first_diverging_step`` of the case's row.

    Raises:
        ValueError: If the report has no such row or the row no diverging
            model.
    """
    data = json.loads(report.read_text(encoding="utf-8"))
    for row in data.get("cases", []):
        if row.get("suite") == suite and row.get("case") == case:
            comp = row.get("comparison") or {}
            step = comp.get("first_diverging_step")
            if step is None:
                raise ValueError(
                    f"{report}: {suite}/{case} has no diverging history row "
                    f"(status {row.get('status')}); pass --first-div-model"
                )
            return int(step)
    raise ValueError(f"{report}: no row for {suite}/{case}")


def format_result(bounds: Bounds, windows: dict[str, Window]) -> str:
    """Returns the closing report of a finished bisect.

    Args:
        bounds: The final interval (``found()`` true).
        windows: Window id to window.

    Returns:
        The model, the window, and the comparison report of the probe that
        found the difference.
    """
    probe = bounds.hi_probe
    assert probe is not None
    w = windows.get(probe.window_id)
    where = (
        "the first model of the run"
        if bounds.hi == bounds.run_first
        else f"model {bounds.hi - 1} agrees"
    )
    src = f"{w.source} {w.path}" if w is not None else probe.window_id
    return (
        f"first differing model: {bounds.hi} ({where}); window "
        f"{probe.window_id} (MESA models {probe.first}..{probe.last}, {src})\n"
        + probe.report
    )
