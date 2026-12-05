# SPDX-License-Identifier: GPL-3.0-or-later
r"""Upstream ``pgstar`` evolutionary tracks and ``Summary_History`` builders.

Ports ``History_Track<N>`` and all named two-column evolutionary track windows
(`star/private/pgstar_hist_track.f90:53-280`, `pgstar_tmaxrho.f90:57-105`,
`pgstar_logg_teff.f90:55-88`, `pgstar_logg_logt.f90:58-88`,
`pgstar_logl_r.f90:55-96`, `pgstar_logl_v.f90:55-93`,
`pgstar_l_teff.f90:57-87`, `pgstar_l_r.f90:57-87`, `pgstar_l_v.f90:57-87`,
`pgstar_r_teff.f90:57-87`, `pgstar_r_l.f90:57-87`) and ``Summary_History``
(`star/private/pgstar_summary_history.f90:54-265`).
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Sequence
from typing import Any

import matplotlib.axes as mpl_axes
import matplotlib.figure as mpl_figure
import numpy as np

from spyres.plotting import _plot_support, style
from spyres.plotting.compare import _panels as _compare_panels
from spyres.testing.compare import history_types


@dataclasses.dataclass(frozen=True)
class TrackPreset:
    """Column and axis specification for an upstream ``pgstar`` track window."""

    x_candidates: tuple[str, ...]
    y_candidates: tuple[str, ...]
    xlabel: str
    ylabel: str
    reverse_x: bool = False
    reverse_y: bool = False
    degeneracy_guide: bool = False


TRACK_PRESETS: dict[str, TrackPreset] = {
    "hr": TrackPreset(
        ("log_Teff",),
        ("log_L",),
        r"$\log_{10}(T_{\mathrm{eff}} / \mathrm{K})$",
        r"$\log_{10}(L / L_\odot)$",
        reverse_x=True,
    ),
    "logl_teff": TrackPreset(
        ("log_Teff",),
        ("log_L",),
        r"$\log_{10}(T_{\mathrm{eff}} / \mathrm{K})$",
        r"$\log_{10}(L / L_\odot)$",
        reverse_x=True,
    ),
    "trho": TrackPreset(
        ("log_center_Rho",),
        ("log_center_T",),
        r"$\log_{10}(\rho_c / \mathrm{g\,cm^{-3}})$",
        r"$\log_{10}(T_c / \mathrm{K})$",
        degeneracy_guide=True,
    ),
    "tmaxrho": TrackPreset(
        ("log_center_Rho",),
        ("log_max_T",),
        r"$\log_{10}(\rho_c / \mathrm{g\,cm^{-3}})$",
        r"$\log_{10}(T_{\max} / \mathrm{K})$",
        degeneracy_guide=True,
    ),
    "logg_teff": TrackPreset(
        ("effective_T", "Teff"),
        ("log_g",),
        r"$T_{\mathrm{eff}}$ [$\mathrm{K}$]",
        r"$\log_{10}(g / \mathrm{cm\,s^{-2}})$",
        reverse_x=True,
        reverse_y=True,
    ),
    "logg_logt": TrackPreset(
        ("log_Teff",),
        ("log_g",),
        r"$\log_{10}(T_{\mathrm{eff}} / \mathrm{K})$",
        r"$\log_{10}(g / \mathrm{cm\,s^{-2}})$",
        reverse_x=True,
        reverse_y=True,
    ),
    "logl_r": TrackPreset(
        ("radius", "photosphere_r", "log_R"),
        ("log_L",),
        r"$R / R_\odot$",
        r"$\log_{10}(L / L_\odot)$",
    ),
    "logl_v": TrackPreset(
        ("v_surf_km_s", "photosphere_v_km_s"),
        ("log_L",),
        r"$v_{\mathrm{surf}}$ [$\mathrm{km\,s^{-1}}$]",
        r"$\log_{10}(L / L_\odot)$",
    ),
    "l_teff": TrackPreset(
        ("effective_T", "Teff"),
        ("luminosity",),
        r"$T_{\mathrm{eff}}$ [$\mathrm{K}$]",
        r"$L / L_\odot$",
        reverse_x=True,
    ),
    "l_r": TrackPreset(
        ("radius", "photosphere_r"),
        ("luminosity",),
        r"$R / R_\odot$",
        r"$L / L_\odot$",
    ),
    "l_v": TrackPreset(
        ("v_surf_km_s",),
        ("luminosity",),
        r"$v_{\mathrm{surf}}$ [$\mathrm{km\,s^{-1}}$]",
        r"$L / L_\odot$",
    ),
    "r_teff": TrackPreset(
        ("effective_T", "Teff"),
        ("radius", "photosphere_r"),
        r"$T_{\mathrm{eff}}$ [$\mathrm{K}$]",
        r"$R / R_\odot$",
        reverse_x=True,
    ),
    "r_l": TrackPreset(
        ("luminosity",),
        ("radius", "photosphere_r"),
        r"$L / L_\odot$",
        r"$R / R_\odot$",
    ),
    "dpg_dnu": TrackPreset(
        ("delta_nu",),
        ("delta_Pg",),
        r"$\Delta\nu$ [$\mu\mathrm{Hz}$]",
        r"$\Delta\Pi_g$ [$\mathrm{s}$]",
    ),
}

_STAR_SUMMARY_HISTORY_COLS: tuple[tuple[str, str, str], ...] = (
    ("log_center_T", r"$\log T_c$ rel", "rel"),
    ("log_center_Rho", r"$\log\rho_c$ rel", "rel"),
    ("log_L", r"$\log L$ rel", "rel"),
    ("log_Teff", r"$\log T_{\mathrm{eff}}$ rel", "rel"),
    ("log_R", r"$\log R$ rel", "rel"),
    ("center_h1", r"$X_c$", "raw"),
    ("center_he4", r"$Y_c$", "raw"),
)


def _pick_column(
    tbl: history_types.HistoryTable, cands: Sequence[str], role: str
) -> str:
    for col in cands:
        if col in tbl.columns:
            return col
    raise KeyError(
        f"none of {list(cands)} ({role}) found in history columns "
        f"{sorted(tbl.columns)}"
    )


def plot_history_track(
    history_path: pathlib.Path | str,
    x_col: str | None = None,
    y_col: str | None = None,
    *,
    preset: str | None = None,
    ref_history_path: pathlib.Path | str | None = None,
    reverse_xaxis: bool | None = None,
    reverse_yaxis: bool | None = None,
    show_degeneracy_line: bool | None = None,
    mesa_dir: pathlib.Path | str | None = None,
    ax: mpl_axes.Axes | None = None,
    save_path: pathlib.Path | str | None = None,
) -> tuple[mpl_figure.Figure, mpl_axes.Axes]:
    r"""Plot a 2D evolutionary ``History_Track`` or named ``pgstar`` track.

    Implements ``do_Hist_Track`` (`star/private/pgstar_hist_track.f90:53-280`)
    and named ``pgstar`` track presets (`HR`, `TRho`, `TmaxRho`, `logg_Teff`,
    `logg_logT`, `logL_R`, `logL_v`, `L_Teff`, `L_R`, `L_v`, `R_Teff`, `R_L`,
    `dPg_dnu`).

    Args:
        history_path: Path to ``history.data`` or ``binary_history.data``.
        x_col: Horizontal column name when ``preset`` is ``None``.
        y_col: Vertical column name when ``preset`` is ``None``.
        preset: Case-insensitive ``pgstar`` preset name overriding ``x_col``
            and ``y_col``.
        ref_history_path: Optional MESA ``26.4.1`` reference history overlay.
        reverse_xaxis: Optional axis-inversion override.
        reverse_yaxis: Optional axis-inversion override.
        show_degeneracy_line: Draw ``psi4.data`` degeneracy guide line
            (`star/private/pgstar_tmaxrho.f90:90-105`).
        mesa_dir: Optional MESA ``26.4.1`` root for ``psi4.data``.
        ax: Optional target ``matplotlib.axes.Axes``.
        save_path: Optional output image path (`300 dpi`).

    Returns:
        Tuple ``(fig, ax)``.
    """
    tbl = history_types.load_history_file(history_path)
    ref_tbl: history_types.HistoryTable | None = None
    ref_hdr: dict[str, Any] | None = None
    if ref_history_path is not None:
        ref_tbl, ref_hdr = _plot_support.load_history_with_header(
            ref_history_path
        )

    if preset is not None:
        key = preset.strip().lower()
        if key not in TRACK_PRESETS:
            raise ValueError(
                f"unknown track preset {preset!r}; expected one of "
                f"{sorted(TRACK_PRESETS)}"
            )
        spec = TRACK_PRESETS[key]
        eff_x = _pick_column(tbl, spec.x_candidates, "x")
        eff_y = _pick_column(tbl, spec.y_candidates, "y")
        xlabel = (
            r"$\log_{10}(R / R_\odot)$"
            if key == "logl_r" and eff_x == "log_R"
            else spec.xlabel
        )
        ylabel = spec.ylabel
        rev_x = spec.reverse_x if reverse_xaxis is None else reverse_xaxis
        rev_y = spec.reverse_y if reverse_yaxis is None else reverse_yaxis
        do_psi = (
            spec.degeneracy_guide
            if show_degeneracy_line is None
            else show_degeneracy_line
        )
        title = preset
    else:
        if x_col is None or y_col is None:
            raise ValueError(
                "pass preset=... or both x_col and y_col to plot_history_track"
            )
        eff_x = _pick_column(tbl, (x_col,), "x")
        eff_y = _pick_column(tbl, (y_col,), "y")
        xlabel, ylabel = eff_x, eff_y
        rev_x, rev_y = bool(reverse_xaxis), bool(reverse_yaxis)
        do_psi = bool(show_degeneracy_line)
        title = f"{eff_y} vs. {eff_x}"

    standalone = ax is None
    fig, ax = style.init_ax(ax, "single", 0.84)
    xv, yv = tbl.columns[eff_x], tbl.columns[eff_y]
    valid = style.finite_mask(xv) & style.finite_mask(yv)

    if do_psi:
        psi_rho, psi_t = _plot_support.load_plot_info_curve(
            "psi4.data", mesa_dir=mesa_dir
        )
        ax.plot(
            psi_rho,
            psi_t,
            color=style.OKABE_ITO["grey"],
            ls="--",
            lw=0.9,
            alpha=0.72,
            label=r"$\epsilon_{\mathrm{F}}/k_{\mathrm{B}}T \approx 4$",
            zorder=1,
        )

    if (
        ref_tbl is not None
        and eff_x in ref_tbl.columns
        and eff_y in ref_tbl.columns
    ):
        ref_lbl = _plot_support.format_ref_label(
            ref_tbl.mesa_version_number
            or (str(ref_hdr.get("version_number", "")) if ref_hdr else "")
        )
        _compare_panels._plot_series(
            ax,
            ref_tbl.columns[eff_x],
            ref_tbl.columns[eff_y],
            label=ref_lbl,
            color=style.OKABE_ITO["black"],
            ls="--",
            lw=1.2,
            zorder=2,
        )
    _compare_panels._plot_series(
        ax,
        xv,
        yv,
        label="SPYRES" if ref_tbl is not None else "Track",
        color=style.OKABE_ITO["blue"],
        lw=1.65,
        zorder=3,
    )
    if np.any(valid):
        ax.scatter(
            [xv[valid][-1]],
            [yv[valid][-1]],
            color=style.OKABE_ITO["vermilion"],
            s=24,
            zorder=4,
            label="Current",
        )
        if do_psi:
            x_lo, x_hi = (
                float(np.min(xv[valid])) - 0.6,
                float(np.max(xv[valid])) + 0.6,
            )
            y_lo, y_hi = (
                float(np.min(yv[valid])) - 0.35,
                float(np.max(yv[valid])) + 0.35,
            )
            ax.set_xlim(min(x_lo, x_hi - 0.5), max(x_hi, x_lo + 0.5))
            ax.set_ylim(min(y_lo, y_hi - 0.3), max(y_hi, y_lo + 0.3))

    if rev_x and not ax.xaxis_inverted():
        ax.invert_xaxis()
    if rev_y and not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _plot_support.set_history_panel_title(
        ax,
        title,
        tbl,
        ref_tbl,
        ref_path=ref_history_path,
        ref_hdr=ref_hdr,
        standalone=standalone,
    )
    ax.legend(loc="best", frameon=False, fontsize=7.0)
    style.save_figure(fig, save_path)
    return fig, ax


def plot_summary_history(
    history_path: pathlib.Path | str,
    *,
    ref_history_path: pathlib.Path | str | None = None,
    xaxis: str = "model_number",
    ax: mpl_axes.Axes | None = None,
    save_path: pathlib.Path | str | None = None,
) -> tuple[mpl_figure.Figure, mpl_axes.Axes]:
    r"""Plot normalized ``[0, 1]`` ``Summary_History`` (`pgstar`).

    Implements ``do_summary_history_plot`` from
    ``star/private/pgstar_summary_history.f90:54-265``.
    """
    standalone = ax is None
    fig, ax = style.init_ax(ax, "single", 0.80)
    tbl = history_types.load_history_file(history_path)
    ref_tbl: history_types.HistoryTable | None = None
    ref_hdr: dict[str, Any] | None = None
    if ref_history_path is not None:
        ref_tbl, ref_hdr = _plot_support.load_history_with_header(
            ref_history_path
        )
    x_run = tbl.columns.get(
        xaxis, np.arange(1, tbl.num_rows + 1, dtype=np.float64)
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

    colors = tuple(style.OKABE_ITO.values())
    for idx, (col, lbl, mode) in enumerate(_STAR_SUMMARY_HISTORY_COLS):
        if col not in tbl.columns:
            continue
        yr = tbl.columns[col]
        valid = style.finite_mask(yr)
        if int(np.sum(valid)) < 2:
            continue
        vmin, vmax = float(np.min(yr[valid])), float(np.max(yr[valid]))
        if mode == "rel" and vmax <= vmin:
            continue
        yp = (
            np.where(valid, (yr - vmin) / (vmax - vmin), np.nan)
            if mode == "rel"
            else np.where(valid, yr, np.nan)
        )
        c_hex = colors[idx % len(colors)]
        _compare_panels._plot_series(
            ax, x_run * scale, yp, label=lbl, color=c_hex, lw=1.5
        )
        if ref_tbl is not None and x_ref is not None and col in ref_tbl.columns:
            rr = ref_tbl.columns[col]
            vr = style.finite_mask(rr)
            rp = (
                np.where(vr, (rr - vmin) / (vmax - vmin), np.nan)
                if mode == "rel"
                else np.where(vr, rr, np.nan)
            )
            _compare_panels._plot_series(
                ax,
                x_ref,
                rp,
                label=f"{lbl} MESA",
                color=c_hex,
                ls="--",
                lw=1.0,
                alpha=0.72,
            )

    ax.set_ylim(-0.04, 1.05)
    ax.set_xlabel("Model Number" if xaxis == "model_number" else x_lbl)
    ax.set_ylabel("Mass Fraction / Scaled Value")
    _plot_support.set_history_panel_title(
        ax,
        "Summary History",
        tbl,
        ref_tbl,
        ref_path=ref_history_path,
        ref_hdr=ref_hdr,
        standalone=standalone,
    )
    ax.legend(loc="best", frameon=False, fontsize=6.6, ncol=2)
    style.save_figure(fig, save_path)
    return fig, ax
