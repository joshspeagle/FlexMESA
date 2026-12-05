# SPDX-License-Identifier: GPL-3.0-or-later
r"""Upstream ``pgstar``/``pgbinary`` ``History_Panels<N>`` and ``Grid<N>``.

Ports ``History_Panels<N>`` (`star/private/pgstar_history_panels.f90:31-240`,
`binary/private/pgbinary_history_panels.f90:31-240`) and the ``Grid<N>``
multi-window layout composer (`star/private/pgstar_grid.f90:50-260, 504-1018`,
`binary/private/pgbinary_grid.f90:32-260, 275-572`).
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
from collections.abc import Sequence
from typing import Any

import matplotlib.axes as mpl_axes
import matplotlib.figure as mpl_figure
import matplotlib.gridspec as mpl_gridspec
import matplotlib.pyplot as plt
import numpy as np

from spyres.plotting import _plot_support, style
from spyres.plotting.compare import _panels as _compare_panels
from spyres.plotting.pgstar import _grid_dispatch, _grid_namelist
from spyres.testing.compare import history_types


@dataclasses.dataclass(frozen=True)
class GridPanelSpec:
    """Zero-based ``GridSpec`` cell placement for ``plot_pgstar_grid``.

    Attributes:
        name: Panel identifier (such as ``"HR"``, ``"Kipp"``,
            ``"TRho_Profile"``, ``"Power"``, ``"Abundance"``, ``"Orbit"``,
            ``"Star1:HR"``, or ``"History_Track:star_age:log_L"``).
        row: Zero-based top row index.
        col: Zero-based left column index.
        rowspan: Vertical span in grid rows (default ``1``).
        colspan: Horizontal span in grid columns (default ``1``).
    """

    name: str
    row: int = 0
    col: int = 0
    rowspan: int = 1
    colspan: int = 1


def plot_history_panels(
    history_path: pathlib.Path | str,
    panels: Sequence[str | tuple[str, str | None]],
    *,
    ref_history_path: pathlib.Path | str | None = None,
    xaxis: str = "model_number",
    axes: Sequence[mpl_axes.Axes] | None = None,
    save_path: pathlib.Path | str | None = None,
) -> tuple[mpl_figure.Figure, np.ndarray]:
    r"""Plot stacked ``History_Panels<N>`` from arbitrary history columns.

    Implements ``History_Panels`` from
    ``star/private/pgstar_history_panels.f90:31-240`` and
    ``binary/private/pgbinary_history_panels.f90:31-240``.
    """
    if isinstance(panels, (str, bytes)):
        raise TypeError(
            "panels must be a sequence of column names or pairs, not a bare str"
        )
    if not panels:
        raise ValueError("panels must contain at least one history column")
    tbl = history_types.load_history_file(history_path)
    ref_tbl: history_types.HistoryTable | None = None
    ref_hdr: dict[str, Any] | None = None
    if ref_history_path is not None:
        ref_tbl, ref_hdr = _plot_support.load_history_with_header(
            ref_history_path
        )
    if xaxis not in tbl.columns:
        raise KeyError(f"xaxis column {xaxis!r} not found in history")

    def _resolve(name: str, role: str) -> str:
        actual = _plot_support.resolve_history_column(tbl.columns, name)
        if actual is None:
            raise KeyError(f"{role} {name!r} not found in history")
        return actual

    resolved: list[str | tuple[str, str | None]] = []
    for item in panels:
        y_col, y2_col = (item, None) if isinstance(item, str) else item
        y_act = _resolve(y_col, "history column")
        y2_act = (
            None
            if y2_col is None
            else _resolve(y2_col, "secondary history column")
        )
        resolved.append(y_act if isinstance(item, str) else (y_act, y2_act))
    panels = resolved

    x_raw = tbl.columns[xaxis]
    scale, x_lbl = style.age_scale_and_label(xaxis, style.max_finite_abs(x_raw))
    x_run = x_raw * scale
    x_ref = (
        ref_tbl.columns[xaxis] * scale
        if ref_tbl is not None and xaxis in ref_tbl.columns
        else None
    )

    n_rows = len(panels)
    standalone = axes is None
    if axes is not None:
        if len(axes) != n_rows:
            raise ValueError(f"expected {n_rows} target axes, got {len(axes)}")
        axes_arr = np.asarray(list(axes), dtype=object)
        fig_cand = axes[0].get_figure()
        if not isinstance(fig_cand, mpl_figure.Figure):
            raise TypeError("target axes must belong to a Figure")
        fig = fig_cand
    else:
        style.use_mesa_plot_style()
        fig, raw_axes = plt.subplots(
            n_rows,
            1,
            sharex=True,
            figsize=style.figsize("single", 0.48 * max(n_rows, 2)),
            constrained_layout=True,
        )
        axes_arr = np.atleast_1d(raw_axes)
    palette = tuple(style.OKABE_ITO.values())

    for idx, item in enumerate(panels):
        y_col, y2_col = (item, None) if isinstance(item, str) else item
        ax_i = axes_arr[idx]
        c_left = palette[idx % len(palette)]
        if (
            ref_tbl is not None
            and x_ref is not None
            and y_col in ref_tbl.columns
        ):
            _compare_panels._plot_series(
                ax_i,
                x_ref,
                ref_tbl.columns[y_col],
                label=f"{y_col} MESA",
                color=c_left,
                ls="--",
                lw=1.05,
                alpha=0.72,
            )
        _compare_panels._plot_series(
            ax_i, x_run, tbl.columns[y_col], label=y_col, color=c_left, lw=1.55
        )
        ax_i.set_ylabel(y_col)
        if y2_col is not None:
            ax_r = ax_i.twinx()
            c_right = palette[(idx + 1) % len(palette)]
            if (
                ref_tbl is not None
                and x_ref is not None
                and y2_col in ref_tbl.columns
            ):
                _compare_panels._plot_series(
                    ax_r,
                    x_ref,
                    ref_tbl.columns[y2_col],
                    label=f"{y2_col} MESA",
                    color=c_right,
                    ls="--",
                    lw=1.05,
                    alpha=0.72,
                )
            _compare_panels._plot_series(
                ax_r,
                x_run,
                tbl.columns[y2_col],
                label=y2_col,
                color=c_right,
                lw=1.45,
            )
            ax_r.set_ylabel(y2_col)
            style.merge_twinx_legend(
                ax_i, ax_r, loc="best", fontsize=6.6, ncol=2
            )
        else:
            ax_i.legend(loc="best", frameon=False, fontsize=6.8)
        if idx < n_rows - 1:
            ax_i.tick_params(labelbottom=False)

    axes_arr[-1].set_xlabel(
        "Model Number" if xaxis == "model_number" else x_lbl
    )
    if standalone:
        if ref_tbl is not None:
            prov = _plot_support.format_history_provenance(
                tbl, ref_tbl, ref_path=ref_history_path, ref_hdr=ref_hdr
            )
            fig.suptitle(f"History Panels\n{prov}", fontsize=8.6)
        else:
            fig.suptitle("History Panels", fontsize=9.0)
    else:
        _plot_support.set_history_panel_title(
            axes_arr[0],
            "History Panels",
            tbl,
            ref_tbl,
            ref_path=ref_history_path,
            ref_hdr=ref_hdr,
            standalone=False,
        )
    style.save_figure(fig, save_path)
    return fig, axes_arr


def parse_inlist_grid_spec(
    inlist_path: pathlib.Path | str,
    *,
    grid_index: int = 1,
    namelist_name: str | None = None,
) -> tuple[int, int, str, tuple[GridPanelSpec, ...]]:
    """Parse ``Grid<N>_*`` layout controls from an ``inlist`` file.

    Mirrors ``Grid_plot`` arguments in ``star/private/pgstar_grid.f90:50-79``
    and ``binary/private/pgbinary_grid.f90:32-56``.
    """
    r_cnt, c_cnt, title, raw_cells = _grid_namelist.parse_grid_namelist(
        inlist_path, grid_index=grid_index, namelist_name=namelist_name
    )
    specs = tuple(GridPanelSpec(*cell) for cell in raw_cells)
    return r_cnt, c_cnt, title, specs


def plot_pgstar_grid(
    panels: Sequence[GridPanelSpec | str] | None = None,
    *,
    num_rows: int | None = None,
    num_cols: int | None = None,
    inlist_path: pathlib.Path | str | None = None,
    grid_index: int = 1,
    namelist_name: str | None = None,
    history_path: pathlib.Path | str | None = None,
    ref_history_path: pathlib.Path | str | None = None,
    profile_path: pathlib.Path | str | None = None,
    ref_profile_path: pathlib.Path | str | None = None,
    profile_paths: Sequence[pathlib.Path | str] | None = None,
    binary_history_path: pathlib.Path | str | None = None,
    ref_binary_history_path: pathlib.Path | str | None = None,
    star1_history_path: pathlib.Path | str | None = None,
    star2_history_path: pathlib.Path | str | None = None,
    star1_profile_path: pathlib.Path | str | None = None,
    star2_profile_path: pathlib.Path | str | None = None,
    star1_profile_paths: Sequence[pathlib.Path | str] | None = None,
    star2_profile_paths: Sequence[pathlib.Path | str] | None = None,
    star1_inlist_path: pathlib.Path | str | None = None,
    star2_inlist_path: pathlib.Path | str | None = None,
    mesa_dir: pathlib.Path | str | None = None,
    title: str = "",
    save_path: pathlib.Path | str | None = None,
) -> tuple[mpl_figure.Figure, list[mpl_axes.Axes]]:
    r"""Compose a multi-panel ``Grid<N>`` dashboard (`pgstar` / `pgbinary`).

    Implements ``Grid_plot`` from ``star/private/pgstar_grid.f90:504-1018``
    and ``binary/private/pgbinary_grid.f90:275-572`` via
    ``matplotlib.gridspec``, supporting ``Text_Summary<N>``,
    ``Profile_Panels<N>``, ``History_Panels<N>``, ``Star1``/``Star2``, and
    nested ``Grid<N>`` cells.
    """
    inlist_title = ""
    resolved_specs: list[GridPanelSpec] = []
    if inlist_path is not None:
        r_cnt, c_cnt, inlist_title, parsed_specs = parse_inlist_grid_spec(
            inlist_path, grid_index=grid_index, namelist_name=namelist_name
        )
        eff_rows = r_cnt if num_rows is None else num_rows
        eff_cols = c_cnt if num_cols is None else num_cols
        resolved_specs = list(parsed_specs)
    else:
        if isinstance(panels, (str, bytes)):
            raise TypeError(
                "panels must be a sequence of panel names or GridPanelSpec "
                "objects, not a bare str or bytes"
            )
        if not panels:
            raise ValueError("provide either panels=... or inlist_path=...")
        if all(isinstance(p, str) for p in panels):
            n_tot = len(panels)
            eff_cols = (
                num_cols if num_cols is not None else (1 if n_tot == 1 else 2)
            )
            eff_rows = (
                num_rows
                if num_rows is not None
                else math.ceil(n_tot / eff_cols)
            )
            for idx, p_item in enumerate(panels):
                resolved_specs.append(
                    GridPanelSpec(
                        name=str(p_item),
                        row=idx // eff_cols,
                        col=idx % eff_cols,
                    )
                )
        else:
            for p_item in panels:
                if isinstance(p_item, GridPanelSpec):
                    resolved_specs.append(p_item)
                else:
                    raise TypeError(
                        "mixed str and GridPanelSpec sequences unsupported"
                    )
            eff_rows = (
                num_rows
                if num_rows is not None
                else max(s.row + s.rowspan for s in resolved_specs)
            )
            eff_cols = (
                num_cols
                if num_cols is not None
                else max(s.col + s.colspan for s in resolved_specs)
            )

    style.use_mesa_plot_style()
    min_col_frac = min(
        float(s.colspan) / float(eff_cols) for s in resolved_specs
    )
    min_row_frac = min(
        float(s.rowspan) / float(eff_rows) for s in resolved_specs
    )
    width_in = min(
        13.5, max(style.AASTEX_TEXT_WIDTH_IN, 2.65 / max(min_col_frac, 0.1))
    )
    height_in = min(11.0, max(4.2, 2.35 / max(min_row_frac, 0.1)))
    fig = plt.figure(figsize=(width_in, height_in), constrained_layout=True)
    gs = mpl_gridspec.GridSpec(eff_rows, eff_cols, figure=fig)

    created_axes: list[mpl_axes.Axes] = []
    for spec in resolved_specs:
        r_end, c_end = spec.row + spec.rowspan, spec.col + spec.colspan
        if spec.row < 0 or spec.col < 0 or r_end > eff_rows or c_end > eff_cols:
            plt.close(fig)
            raise ValueError(
                f"GridPanelSpec {spec!r} exceeds grid ({eff_rows}, {eff_cols})"
            )
        cell_ax = fig.add_subplot(gs[spec.row : r_end, spec.col : c_end])
        try:
            cell_axes = _grid_dispatch.dispatch_grid_cell(
                cell_ax,
                spec.name,
                history_path=history_path,
                ref_history_path=ref_history_path,
                profile_path=profile_path,
                ref_profile_path=ref_profile_path,
                profile_paths=profile_paths,
                binary_history_path=binary_history_path,
                ref_binary_history_path=ref_binary_history_path,
                star1_history_path=star1_history_path,
                star2_history_path=star2_history_path,
                star1_profile_path=star1_profile_path,
                star2_profile_path=star2_profile_path,
                star1_profile_paths=star1_profile_paths,
                star2_profile_paths=star2_profile_paths,
                inlist_path=inlist_path,
                star1_inlist_path=star1_inlist_path,
                star2_inlist_path=star2_inlist_path,
                mesa_dir=mesa_dir,
            )
        except Exception:
            plt.close(fig)
            raise
        created_axes.extend(cell_axes)

    eff_title = title or inlist_title
    if eff_title:
        fig.suptitle(eff_title, fontsize=9.8)
    style.save_figure(fig, save_path)
    return fig, created_axes
