# SPDX-License-Identifier: GPL-3.0-or-later
"""Render the panels a MESA case's inlists enable (`#173`).

`enabled_panels` reads the `&pgstar` / `&pgbinary` settings of a case's inlist
files and lists every panel whose `<Panel>_win_flag` or `<Panel>_file_flag` is
`.true.`. `render_case_panels` draws each one from a run's history and profile
files with the existing `spyres.plotting` builders and returns one
`PanelResult` per panel. A panel that cannot be drawn (missing history or
profile file, missing column, or a panel family without a builder yet) is
reported with its reason and, when a figure is produced, carries a visible
note. Nothing is skipped silently, and `strict=True` raises instead.

Layout and styling are approximate: panels are drawn one per figure with the
`spyres.plotting` style, except `Grid<N>`, which keeps its row/column layout
through `plot_pgstar_grid`.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import tempfile
from collections.abc import Iterable, Sequence
from typing import Any

import matplotlib.axes as mpl_axes
import matplotlib.figure as mpl_figure
import matplotlib.pyplot as plt

from spyres.plotting import style
from spyres.plotting.pgstar import _grid_dispatch
from spyres.plotting.pgstar import grid as pgstar_grid
from spyres.schema import namelist

_FLAG_RE = re.compile(r"^(?P<stem>.+)_(?P<kind>win|file)_flag$")
_GRID_RE = re.compile(r"^grid(?P<idx>[1-9])$")
_PLOT_BLOCKS = frozenset({"pgstar", "pgbinary"})
_ERRORS = (ValueError, KeyError, FileNotFoundError)


class PanelUnavailableError(RuntimeError):
    """Raised in strict mode when an enabled panel cannot be drawn."""


@dataclasses.dataclass(frozen=True)
class EnabledPanel:
    """One panel enabled by a case's inlists.

    Attributes:
        name: Panel name as written upstream, without the flag suffix (for
            example `"Grid1"`, `"HR"`, or `"Profile_Panels2"`).
        namelist: Source block, `"pgstar"` or `"pgbinary"`.
        outputs: Enabled outputs, a sorted subset of `("file", "win")`.
        inlist: Last inlist file (in the order given) that sets any control
            of this panel, used to read its layout and column lists.
    """

    name: str
    namelist: str
    outputs: tuple[str, ...]
    inlist: pathlib.Path


@dataclasses.dataclass
class PanelResult:
    """Outcome of drawing one enabled panel.

    Attributes:
        panel: The enabled panel.
        status: `"rendered"`, `"partial"` (a `Grid<N>` whose other cells
            drew but some carry a note), `"unavailable"` (data or column
            missing), or `"unsupported"` (no builder for this family yet).
        reason: Empty when rendered, otherwise the explicit reason.
        figure: The figure, or `None` when nothing could be drawn at all.
        path: Saved image path when an output directory was given.
    """

    panel: EnabledPanel
    status: str
    reason: str = ""
    figure: mpl_figure.Figure | None = None
    path: pathlib.Path | None = None


def case_inlist_paths(case_dir: pathlib.Path | str) -> list[pathlib.Path]:
    """List the top-level `inlist*` files of a test-suite case, sorted.

    Args:
        case_dir: Case directory.

    Returns:
        Sorted inlist paths. Later files override earlier ones.
    """
    root = pathlib.Path(case_dir)
    return sorted(p for p in root.glob("inlist*") if p.is_file())


def enabled_panels(
    inlist_paths: Iterable[pathlib.Path | str],
) -> list[EnabledPanel]:
    """Find the panels whose window or file output is enabled.

    Args:
        inlist_paths: Inlist files. Within one file the last assignment of
            a flag wins; a panel is enabled when any file enables it. Files
            without a `&pgstar` or `&pgbinary` block are ignored.

    Returns:
        Panels in first-seen order.

    Raises:
        ValueError: If an inlist file cannot be parsed.
    """
    flags: dict[tuple[str, str, str], bool] = {}
    names: dict[tuple[str, str], str] = {}
    origin: dict[tuple[str, str], pathlib.Path] = {}
    seen: list[tuple[str, str, pathlib.Path]] = []
    for raw in inlist_paths:
        path = pathlib.Path(raw)
        file_flags: dict[tuple[str, str, str], bool] = {}
        for blk in namelist.parse_namelist_file(path):
            bname = blk.name.lower()
            if bname not in _PLOT_BLOCKS:
                continue
            for asg in blk.assignments:
                low = asg.name.lower()
                match = _FLAG_RE.match(low)
                if match and asg.subscript is None:
                    stem = match["stem"]
                    file_flags[(bname, stem, match["kind"])] = asg.value is True
                    names.setdefault((bname, stem), asg.name[: len(stem)])
                    origin.setdefault((bname, stem), path)
                seen.append((bname, low, path))
        for key, on in file_flags.items():
            flags[key] = flags.get(key, False) or on
    for bname, low, path in seen:
        for known_blk, known in names:
            if known_blk == bname and low.startswith(known + "_"):
                origin[(bname, known)] = path
    out: list[EnabledPanel] = []
    for (bname, stem), display in names.items():
        outputs = tuple(
            kind
            for kind in ("file", "win")
            if flags.get((bname, stem, kind), False)
        )
        if outputs:
            out.append(
                EnabledPanel(display, bname, outputs, origin[(bname, stem)])
            )
    return out


def _note_figure(panel: EnabledPanel, text: str) -> mpl_figure.Figure:
    """Build a figure that states why a panel could not be drawn."""
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.axis("off")
    ax.set_title(panel.name)
    ax.text(
        0.5,
        0.5,
        f"column or data not available\n{text}",
        ha="center",
        va="center",
        wrap=True,
        fontsize=8,
        transform=ax.transAxes,
    )
    return fig


def _cell_note(ax: mpl_axes.Axes, name: str, reason: str) -> None:
    """Replace a grid cell's content with an explicit unavailable note."""
    ax.clear()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(name, fontsize=8)
    ax.text(
        0.5,
        0.5,
        f"column or data not available\n{reason}",
        ha="center",
        va="center",
        fontsize=6,
        wrap=True,
        transform=ax.transAxes,
    )


def _draw_grid(
    panel: EnabledPanel,
    grid_index: int,
    paths: dict[str, Any],
) -> tuple[mpl_figure.Figure, list[str]]:
    """Draw a `Grid<N>` window, degrading cell by cell.

    Returns:
        The figure and one `"<cell>: <reason>"` string per cell that could
        not be drawn (each carries a visible note in the figure).
    """
    n_rows, n_cols, title, specs = pgstar_grid.parse_inlist_grid_spec(
        panel.inlist, grid_index=grid_index, namelist_name=panel.namelist
    )
    fig = plt.figure(figsize=(11.0, 7.5), constrained_layout=True)
    gs = fig.add_gridspec(n_rows, n_cols)
    failures: list[str] = []
    for spec in specs:
        cell = gs[
            spec.row : spec.row + spec.rowspan,
            spec.col : spec.col + spec.colspan,
        ]
        ax = fig.add_subplot(cell)
        before = set(fig.axes)
        try:
            _grid_dispatch.dispatch_grid_cell(
                ax, spec.name, inlist_path=panel.inlist, **paths
            )
        except _ERRORS as exc:
            for extra in set(fig.axes) - before:
                extra.remove()
            if ax not in fig.axes:
                ax = fig.add_subplot(cell)
            reason = f"{type(exc).__name__}: {exc}"
            failures.append(f"{spec.name}: {reason}")
            _cell_note(ax, spec.name, reason)
    if title:
        fig.suptitle(title, fontsize=9.8)
    return fig, failures


def _draw(
    panel: EnabledPanel, paths: dict[str, Any]
) -> tuple[mpl_figure.Figure, list[str]]:
    """Draw one panel with the existing builders.

    Returns:
        The figure and the per-cell failures (always empty for non-grid
        panels, whose failures raise).
    """
    grid = _GRID_RE.match(panel.name.lower())
    if grid:
        return _draw_grid(panel, int(grid["idx"]), paths)
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    try:
        _grid_dispatch.dispatch_grid_cell(
            ax, panel.name, inlist_path=panel.inlist, **paths
        )
    except BaseException:
        plt.close(fig)
        raise
    return fig, []


def render_case_panels(
    inlist_paths: Iterable[pathlib.Path | str],
    *,
    history_path: pathlib.Path | str | None = None,
    profile_path: pathlib.Path | str | None = None,
    profile_paths: Sequence[pathlib.Path | str] | None = None,
    binary_history_path: pathlib.Path | str | None = None,
    star1_history_path: pathlib.Path | str | None = None,
    star2_history_path: pathlib.Path | str | None = None,
    out_dir: pathlib.Path | str | None = None,
    strict: bool = False,
) -> list[PanelResult]:
    """Draw every panel the inlists enable from a run's output files.

    Args:
        inlist_paths: Inlist files in override order (see `enabled_panels`).
        history_path: Star `history.data`.
        profile_path: One `profile<N>.data` for single-profile panels.
        profile_paths: Profile files for panels that need a time series of
            profiles, such as `Kipp`.
        binary_history_path: `binary_history.data` for `pgbinary` panels.
        star1_history_path: Star 1 history inside a binary run.
        star2_history_path: Star 2 history inside a binary run.
        out_dir: When given, each figure is saved there as
            `<namelist>_<panel>.png` (created if missing).
        strict: Raise `PanelUnavailableError` on the first panel that cannot
            be drawn instead of recording it.

    Returns:
        One `PanelResult` per enabled panel, in inlist order. Callers own
        the figures and should close them.

    Raises:
        PanelUnavailableError: In strict mode, when a panel cannot be drawn.
    """
    style.use_mesa_plot_style()
    inlists = list(inlist_paths)
    results: list[PanelResult] = []
    out = pathlib.Path(out_dir) if out_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Any] = {
        "history_path": history_path,
        "ref_history_path": None,
        "profile_path": profile_path,
        "ref_profile_path": None,
        "profile_paths": profile_paths,
        "binary_history_path": binary_history_path,
        "ref_binary_history_path": None,
        "star1_history_path": star1_history_path,
        "star2_history_path": star2_history_path,
        "star1_profile_path": None,
        "star2_profile_path": None,
    }
    with tempfile.TemporaryDirectory() as tmp:
        merged = pathlib.Path(tmp) / "inlist_merged"
        merged.write_text(
            "\n".join(
                pathlib.Path(p).read_text(encoding="utf-8") for p in inlists
            ),
            encoding="utf-8",
        )
        for panel in enabled_panels(inlists):
            try:
                fig, cell_failures = _draw(
                    dataclasses.replace(panel, inlist=merged), paths
                )
                if cell_failures and strict:
                    plt.close(fig)
                    raise PanelUnavailableError(
                        f"{panel.name}: " + "; ".join(cell_failures)
                    )
                result = PanelResult(
                    panel,
                    "partial" if cell_failures else "rendered",
                    "; ".join(cell_failures),
                    fig,
                )
            except _ERRORS as exc:
                reason = f"{type(exc).__name__}: {exc}"
                if strict:
                    raise PanelUnavailableError(
                        f"{panel.name}: {reason}"
                    ) from exc
                unsupported = "unsupported pgstar/pgbinary grid panel" in str(
                    exc
                )
                result = PanelResult(
                    panel,
                    "unsupported" if unsupported else "unavailable",
                    reason,
                    _note_figure(panel, reason),
                )
            if out is not None and result.figure is not None:
                safe = re.sub(r"[^A-Za-z0-9_.-]", "_", panel.name)
                result.path = out / f"{panel.namelist}_{safe}.png"
                result.figure.savefig(result.path, dpi=110)
            results.append(result)
    return results
