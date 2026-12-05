# SPDX-License-Identifier: GPL-3.0-or-later
r"""Binary ``pgbinary`` orbit, summary history, and component star panels.

Ports ``binary/private/pgbinary_orbit.f90:63-296``,
``binary/private/pgbinary_summary_history.f90:55-282``, and
``binary/private/pgbinary_star.f90:93-615`` strictly from saved
``binary_history.data`` and component ``LOGS1``/``LOGS2`` ``history.data``
files (`#173`).
"""

from __future__ import annotations

import pathlib
from collections.abc import Sequence
from typing import Any, Literal

import matplotlib.axes as mpl_axes
import matplotlib.figure as mpl_figure
import matplotlib.pyplot as plt
import numpy as np

from spyres.plotting import _plot_support, style
from spyres.plotting.compare import _panels as _compare_panels
from spyres.plotting.pgbinary import _roche_orbit
from spyres.testing.compare import history_types

_DEFAULT_SUMMARY_COLS: tuple[tuple[str, str], ...] = (
    ("period_days", r"$P_{\mathrm{orb}}$"),
    ("binary_separation", r"$a$"),
    ("lg_mtransfer_rate", r"$\log|\dot{M}_{\mathrm{RLOF}}|$"),
    ("eccentricity", r"$e$"),
    ("J_orb", r"$J_{\mathrm{orb}}$"),
)

_PALETTE: tuple[str, ...] = (
    style.OKABE_ITO["blue"],
    style.OKABE_ITO["vermilion"],
    style.OKABE_ITO["bluish_green"],
    style.OKABE_ITO["orange"],
    style.OKABE_ITO["reddish_purple"],
    style.OKABE_ITO["sky_blue"],
)


def plot_pgbinary_orbit(
    binary_history: pathlib.Path | str,
    *,
    model_number: int | None = None,
    row_index: int = -1,
    eccentricity: float | None = None,
    mesa_binary_history: pathlib.Path | str | None = None,
    show_roche_lobes: bool = True,
    show_stars: bool = True,
    ax: mpl_axes.Axes | None = None,
    save_path: pathlib.Path | str | None = None,
) -> tuple[mpl_figure.Figure, mpl_axes.Axes]:
    r"""Plot 2D binary orbital paths and Roche geometry (`pgbinary_orbit.f90`).

    Implements ``orbit_panel`` from ``binary/private/pgbinary_orbit.f90:63-296``
    strictly from saved ``binary_history.data`` rows. When ``eccentricity`` is
    omitted from ``binary_history_columns.list``, recovers exact Keplerian
    eccentricity from ``J_orb``, ``star_1_mass``, ``star_2_mass``, and
    ``binary_separation`` (`binary/private/binary_utils.f90:190-191`).

    Args:
        binary_history: Path to ``binary_history.data``.
        model_number: Optional ``model_number`` selecting the snapshot row.
        row_index: Row index used when ``model_number`` is ``None`` (default
            ``-1``, terminal model).
        eccentricity: Optional explicit orbital eccentricity override in
            ``[0, 1)``.
        mesa_binary_history: Optional MESA ``26.4.1`` ``binary_history.data``
            for dashed reference overlay.
        show_roche_lobes: Draw critical Roche-lobe equipotential contours.
        show_stars: Draw hatched stellar equipotential surfaces (or compact
            markers when ``point_mass_index`` marks a point mass).
        ax: Optional target ``matplotlib.axes.Axes``.
        save_path: Optional output image path (`300 dpi`).

    Returns:
        Tuple ``(fig, ax)`` of ``Figure`` and equal-aspect ``Axes``.
    """
    run_tbl, _ = _plot_support.load_history_with_header(binary_history)
    r_idx = _roche_orbit.select_row_index(run_tbl, model_number, row_index)
    run_state = _roche_orbit.extract_orbit_state(
        run_tbl, r_idx, eccentricity=eccentricity
    )

    ref_tbl: history_types.HistoryTable | None = None
    ref_hdr: dict[str, Any] | None = None
    ref_state: dict[str, float] | None = None
    if mesa_binary_history is not None:
        ref_tbl, ref_hdr = _plot_support.load_history_with_header(
            mesa_binary_history
        )
        target_mod = (
            model_number
            if model_number is not None
            else round(run_state["model_number"])
        )
        m_idx = _roche_orbit.select_row_index(ref_tbl, target_mod, row_index)
        ref_state = _roche_orbit.extract_orbit_state(
            ref_tbl, m_idx, eccentricity=eccentricity
        )

    standalone = ax is None
    fig, ax = style.init_ax(ax, "single", 0.95)
    xmax = 0.6
    if ref_state is not None:
        xmax = max(
            xmax,
            _roche_orbit.draw_orbit_geometry(
                ax,
                ref_state,
                is_ref=True,
                show_roche_lobes=show_roche_lobes,
                show_stars=show_stars,
            ),
        )

    xmax = max(
        xmax,
        _roche_orbit.draw_orbit_geometry(
            ax,
            run_state,
            is_ref=False,
            show_roche_lobes=show_roche_lobes,
            show_stars=show_stars,
        ),
    )
    ax.scatter(
        [0.0],
        [0.0],
        color=style.OKABE_ITO["black"],
        marker="+",
        s=36,
        zorder=5,
        label="CoM",
    )
    lim = 1.15 * xmax
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(
        r"$x / a$ ($a = " + f"{run_state['sep']:.2f}" + r"\,R_\odot$)"
    )
    ax.set_ylabel(r"$y / a$")
    orbit_title = (
        f"Orbit & Roche Geometry (model {round(run_state['model_number'])})"
    )
    _plot_support.set_history_panel_title(
        ax,
        orbit_title,
        run_tbl,
        ref_tbl,
        ref_path=mesa_binary_history,
        ref_hdr=ref_hdr,
        standalone=standalone,
    )
    ax.legend(loc="upper right", frameon=False, fontsize=6.8)
    style.save_figure(fig, save_path)
    return fig, ax


def plot_pgbinary_summary_history(
    binary_history: pathlib.Path | str,
    *,
    mesa_binary_history: pathlib.Path | str | None = None,
    columns: Sequence[str] | None = None,
    xaxis: Literal["model_number", "age"] = "model_number",
    ax: mpl_axes.Axes | None = None,
    save_path: pathlib.Path | str | None = None,
) -> tuple[mpl_figure.Figure, mpl_axes.Axes]:
    r"""Plot min-max normalized ``Summary_History`` binary traces (`pgbinary`).

    Implements ``do_summary_history_plot`` from
    ``binary/private/pgbinary_summary_history.f90:55-282``
    (`binary/defaults/pgbinary.defaults:309-335`).

    Args:
        binary_history: Path to ``binary_history.data``.
        mesa_binary_history: Optional MESA ``26.4.1`` ``binary_history.data``
            reference to overplot using identical normalization bounds.
        columns: Optional sequence of column names overriding upstream defaults.
        xaxis: Horizontal coordinate (``"model_number"`` or ``"age"``).
        ax: Optional target ``matplotlib.axes.Axes``.
        save_path: Optional output image path (`300 dpi`).

    Returns:
        Tuple ``(fig, ax)`` with normalized trajectories in ``[0, 1]``.
    """
    standalone = ax is None
    fig, ax = style.init_ax(ax, "single", 0.80)
    run_tbl, _ = _plot_support.load_history_with_header(binary_history)
    ref_tbl: history_types.HistoryTable | None = None
    ref_hdr: dict[str, Any] | None = None
    if mesa_binary_history is not None:
        ref_tbl, ref_hdr = _plot_support.load_history_with_header(
            mesa_binary_history
        )

    x_run = run_tbl.columns.get(
        xaxis, np.arange(1, run_tbl.num_rows + 1, dtype=np.float64)
    )
    scale, x_lbl = style.age_scale_and_label(xaxis, style.max_finite_abs(x_run))
    x_ref = (
        ref_tbl.columns.get(
            xaxis, np.arange(1, ref_tbl.num_rows + 1, dtype=np.float64)
        )
        * scale
        if ref_tbl is not None
        else None
    )

    col_specs = (
        tuple((c, c) for c in columns)
        if columns is not None
        else _DEFAULT_SUMMARY_COLS
    )
    for idx, (col, lbl) in enumerate(col_specs):
        if col not in run_tbl.columns:
            continue
        y_raw = run_tbl.columns[col]
        valid = style.finite_mask(y_raw)
        if col == "lg_mtransfer_rate":
            valid = valid & (y_raw > -98.5)
        if int(np.sum(valid)) < 2:
            continue
        vmin = float(np.min(y_raw[valid]))
        vmax = float(np.max(y_raw[valid]))
        if vmax <= vmin:
            continue
        c_hex = _PALETTE[idx % len(_PALETTE)]
        y_scaled = np.where(valid, (y_raw - vmin) / (vmax - vmin), np.nan)
        _compare_panels._plot_series(
            ax, x_run * scale, y_scaled, label=lbl, color=c_hex, lw=1.55
        )
        if ref_tbl is not None and x_ref is not None and col in ref_tbl.columns:
            yr = ref_tbl.columns[col]
            vr = style.finite_mask(yr)
            if col == "lg_mtransfer_rate":
                vr = vr & (yr > -98.5)
            yr_scaled = np.where(vr, (yr - vmin) / (vmax - vmin), np.nan)
            _compare_panels._plot_series(
                ax,
                x_ref,
                yr_scaled,
                label=f"{lbl} MESA",
                color=c_hex,
                ls="--",
                lw=1.1,
                alpha=0.75,
            )

    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel("Model Number" if xaxis == "model_number" else x_lbl)
    ax.set_ylabel(r"Scaled $(y - y_{\min}) / (y_{\max} - y_{\min})$")
    _plot_support.set_history_panel_title(
        ax,
        "Binary Summary History",
        run_tbl,
        ref_tbl,
        ref_path=mesa_binary_history,
        ref_hdr=ref_hdr,
        standalone=standalone,
    )
    ax.legend(loc="best", frameon=False, fontsize=6.8, ncol=2)
    style.save_figure(fig, save_path)
    return fig, ax


def _discover_component_history(
    explicit: pathlib.Path | str | None,
    base_dir: pathlib.Path | None,
    star_idx: int,
) -> pathlib.Path | None:
    if explicit is not None:
        p = pathlib.Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"missing Star {star_idx} history: {p}")
        return p
    if base_dir is None:
        return None
    cand = base_dir / f"LOGS{star_idx}" / "history.data"
    return cand if cand.is_file() else None


def _role_tag(bin_tbl: history_types.HistoryTable, star_idx: int) -> str:
    """Classify Star ``star_idx`` role (`pgbinary_star.f90:167-178`)."""
    if "lg_mtransfer_rate" in bin_tbl.columns:
        mdot = bin_tbl.columns["lg_mtransfer_rate"]
        valid = style.finite_mask(mdot) & (mdot > -90.0)
        if np.any(valid):
            if "donor_index" in bin_tbl.columns:
                d_last = round(float(bin_tbl.columns["donor_index"][valid][-1]))
                return "Donor" if d_last == star_idx else "Accretor"
            return "Active RLOF"
    return "Detached"


def plot_pgbinary_star(
    star_number: Literal[1, 2],
    panel_name: str = "HR",
    *,
    binary_history: pathlib.Path | str | None = None,
    star_history: pathlib.Path | str | None = None,
    star_profile: pathlib.Path | str | None = None,
    star_profile_paths: Sequence[pathlib.Path | str] | None = None,
    inlist_path: pathlib.Path | str | None = None,
    mesa_dir: pathlib.Path | str | None = None,
    title: str = "",
    ax: mpl_axes.Axes | None = None,
    save_path: pathlib.Path | str | None = None,
) -> tuple[mpl_figure.Figure, list[mpl_axes.Axes]]:
    r"""Embed any supported ``pgstar`` window for binary component ``Star<N>``.

    Implements ``do_star_plot`` (`binary/private/pgbinary_star.f90:93-615`),
    showing component donor/accretor/detached status when ``binary_history`` is
    provided and rendering upstream's point-mass notice when
    ``point_mass_index == star_number``.

    Args:
        star_number: Binary component index (``1`` or ``2``).
        panel_name: Any ``pgstar`` window identifier supported by
            :func:`spyres.plotting.plot_pgstar_grid` (for example ``"HR"``,
            ``"TRho_Profile"``, ``"Kipp"``, ``"Dynamo"``, ``"Network"``,
            ``"Text_Summary1"``, ``"Profile_Panels1"``, or ``"Grid1"``).
        binary_history: Optional ``binary_history.data`` providing component
            donor/accretor status and ``point_mass_index``.
        star_history: Optional component ``LOGS<N>/history.data``.
        star_profile: Optional component ``LOGS<N>/profile*.data``.
        star_profile_paths: Optional sequence of component profiles (for
            profile Kippenhahn or ``rti`` panels).
        inlist_path: Optional ``&pgstar`` inlist configuring custom panels.
        mesa_dir: Optional MESA ``26.4.1`` root for ``plot_info/*.data``.
        title: Optional custom title prefix overriding ``Star <N>``.
        ax: Optional target ``matplotlib.axes.Axes``.
        save_path: Optional output image path (`300 dpi`).

    Returns:
        Tuple ``(fig, axes)`` where ``axes`` lists the rendered ``Axes``.
    """
    from spyres.plotting.pgstar import _grid_dispatch

    if star_number not in (1, 2):
        raise ValueError(f"star_number must be 1 or 2, got {star_number!r}")

    role_suffix = ""
    if binary_history is not None:
        b_tbl, _ = _plot_support.load_history_with_header(binary_history)
        role_suffix = f" ({_role_tag(b_tbl, star_number)})"

    standalone = ax is None
    fig, target_ax = style.init_ax(ax, "double", 0.72)
    try:
        rendered = _grid_dispatch.dispatch_grid_cell(
            target_ax,
            f"Star{star_number}:{panel_name}",
            history_path=None,
            ref_history_path=None,
            profile_path=None,
            ref_profile_path=None,
            profile_paths=None,
            binary_history_path=binary_history,
            ref_binary_history_path=None,
            star1_history_path=star_history if star_number == 1 else None,
            star2_history_path=star_history if star_number == 2 else None,
            star1_profile_path=star_profile if star_number == 1 else None,
            star2_profile_path=star_profile if star_number == 2 else None,
            star1_profile_paths=(
                star_profile_paths if star_number == 1 else None
            ),
            star2_profile_paths=(
                star_profile_paths if star_number == 2 else None
            ),
            inlist_path=inlist_path,
            star1_inlist_path=inlist_path if star_number == 1 else None,
            star2_inlist_path=inlist_path if star_number == 2 else None,
            mesa_dir=mesa_dir,
        )
    except Exception:
        if standalone:
            plt.close(fig)
        raise

    if title or role_suffix:
        if standalone and len(rendered) > 1:
            fig.suptitle(
                f"{title or f'Star {star_number}'}{role_suffix}", fontsize=9.4
            )
        elif rendered:
            cur_t = rendered[0].get_title()
            if title:
                rendered[0].set_title(f"{title}{role_suffix}", fontsize=8.8)
            elif role_suffix and role_suffix not in cur_t:
                rendered[0].set_title(f"{cur_t}{role_suffix}", fontsize=8.8)

    style.save_figure(fig, save_path)
    return fig, rendered
