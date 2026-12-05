# SPDX-License-Identifier: GPL-3.0-or-later
r"""Upstream ``pgstar`` ``Dynamo`` and ``dPg_dnu`` diagnostic panels.

Ports ``Dyn_plot`` (`star/private/pgstar_dynamo.f90:57-315`) and
``do_dPg_dnu_Plot`` (`star/private/pgstar_dpg_dnu.f90:55-84`) strictly from
saved MESA ``profileN.data`` and ``history.data`` files (`#173`).
"""

from __future__ import annotations

import pathlib

import matplotlib.axes as mpl_axes
import matplotlib.figure as mpl_figure
import numpy as np

from spyres.plotting import _plot_support, compare, style
from spyres.plotting.pgstar import tracks as pgstar_tracks
from spyres.plotting.pgstar import trho_power


def _extract_log_profile_col(
    prof: compare.ProfileTable, log_col: str, lin_col: str
) -> tuple[str, bool] | None:
    """Return ``(col_name, is_linear)`` for a log/linear profile pair."""
    if log_col in prof.columns:
        return log_col, False
    if lin_col in prof.columns:
        return lin_col, True
    return None


def plot_dynamo_profile(
    profile_path: pathlib.Path | str,
    *,
    ref_profile_path: pathlib.Path | str | None = None,
    xaxis: str = "mass",
    ymin_left: float | None = None,
    ymax_left: float | None = None,
    ymin_right: float | None = None,
    ymax_right: float | None = None,
    ax: mpl_axes.Axes | None = None,
    save_path: pathlib.Path | str | None = None,
) -> tuple[mpl_figure.Figure, mpl_axes.Axes]:
    r"""Plot radial ``Dynamo`` magnetic/rotation profiles (`pgstar_dynamo.f90`).

    Implements ``Dyn_plot`` (`star/private/pgstar_dynamo.f90:99-312`), drawing
    $\log_{10}(B_\phi/\mathrm{G})$ and $\log_{10}(B_r/\mathrm{G})$ on the left
    axis and $\log_{10}(\Omega/\mathrm{rad\,s^{-1}})$ plus
    $\log_{10}(j_{\mathrm{rot}} / 10^{20}\,\mathrm{cm^2\,s^{-1}})$ on the right
    axis, paired with the bottom mixing-region bar.

    Args:
        profile_path: Path to ``profileN.data``.
        ref_profile_path: Optional MESA ``26.4.1`` ``profileN.data`` overlay.
        xaxis: Radial profile coordinate (default ``"mass"``).
        ymin_left: Optional lower left-axis bound ($\log_{10}(B / \mathrm{G})$).
        ymax_left: Optional upper left-axis bound.
        ymin_right: Optional lower right-axis bound.
        ymax_right: Optional upper right-axis bound.
        ax: Optional target ``matplotlib.axes.Axes``.
        save_path: Optional output image path (`300 dpi`).

    Returns:
        Tuple ``(fig, ax)`` (primary left ``Axes``).

    Raises:
        KeyError: If no magnetic-field columns (``dynamo_log_B_phi`` /
            ``dynamo_B_phi`` or ``dynamo_log_B_r`` / ``dynamo_B_r``) exist in
            ``profileN.data``.
    """
    prof = compare.load_profile_file(profile_path)
    bphi_col = _extract_log_profile_col(
        prof, "dynamo_log_B_phi", "dynamo_B_phi"
    )
    br_col = _extract_log_profile_col(prof, "dynamo_log_B_r", "dynamo_B_r")
    if bphi_col is None and br_col is None:
        raise KeyError(
            "Dynamo panel requires magnetic profile columns "
            "'dynamo_log_B_phi'/'dynamo_B_phi' or "
            "'dynamo_log_B_r'/'dynamo_B_r' in profileN.data"
        )
    ref_prof = (
        compare.load_profile_file(ref_profile_path)
        if ref_profile_path is not None
        else None
    )
    x_run, x_label, rev_x = _plot_support.profile_xaxis(prof, xaxis)
    x_ref = (
        _plot_support.profile_xaxis(ref_prof, xaxis)[0]
        if ref_prof is not None
        else None
    )

    standalone = ax is None
    fig, ax = style.init_ax(ax, "single", 0.82)

    left_vals: list[np.ndarray] = []
    for spec_col, lbl, c_hex in (
        (bphi_col, r"$\log B_\phi$", style.OKABE_ITO["bluish_green"]),
        (br_col, r"$\log B_r$", style.OKABE_ITO["vermilion"]),
    ):
        if spec_col is None:
            continue
        col_name, is_lin = spec_col
        tf = trho_power.safe_log10_pos if is_lin else None
        _plot_support.plot_profile_pair(
            ax,
            prof,
            x_run,
            ref_prof,
            x_ref,
            col_name,
            label=lbl,
            color=c_hex,
            lw=1.55,
            transform=tf,
        )
        yv = (
            tf(prof.columns[col_name])
            if tf is not None
            else prof.columns[col_name]
        )
        fin = yv[style.finite_mask(yv) & (yv > -20.0)]
        if fin.size > 0:
            left_vals.append(fin)

    # star/private/pgstar_dynamo.f90:187-215
    lo_l = -2.0 if ymin_left is None else float(ymin_left)
    hi_l = 10.0 if ymax_left is None else float(ymax_left)
    if left_vals and ymin_left is None and ymax_left is None:
        cat_l = np.concatenate(left_vals)
        lo_l = min(lo_l, float(np.min(cat_l)))
        hi_l = max(hi_l, float(np.max(cat_l)))
    dy_l = max(hi_l - lo_l, 1.0)
    ax.set_ylim(lo_l - 0.1 * dy_l, hi_l + 0.1 * dy_l)
    ax.set_ylabel(r"Magnetic Field [$\log_{10}(B / \mathrm{G})$]")

    omega_col = _extract_log_profile_col(prof, "log_omega", "omega")
    jrot_col = _extract_log_profile_col(prof, "log_j_rot", "j_rot")
    if omega_col is not None or jrot_col is not None:
        ax_r = ax.twinx()
        right_vals: list[np.ndarray] = []
        if omega_col is not None:
            o_name, o_lin = omega_col
            tf_o = trho_power.safe_log10_pos if o_lin else None
            _plot_support.plot_profile_pair(
                ax_r,
                prof,
                x_run,
                ref_prof,
                x_ref,
                o_name,
                label=r"$\log\Omega$",
                color=style.OKABE_ITO["blue"],
                ls="--",
                lw=1.4,
                transform=tf_o,
            )
            ov = (
                tf_o(prof.columns[o_name])
                if tf_o is not None
                else prof.columns[o_name]
            )
            fin_o = ov[style.finite_mask(ov) & (ov > -30.0)]
            if fin_o.size > 0:
                right_vals.append(fin_o)
        if jrot_col is not None:
            j_name, j_lin = jrot_col

            def _shift_j(arr: np.ndarray, lin: bool = j_lin) -> np.ndarray:
                base = trho_power.safe_log10_pos(arr) if lin else arr
                return base - 20.0

            _plot_support.plot_profile_pair(
                ax_r,
                prof,
                x_run,
                ref_prof,
                x_ref,
                j_name,
                label=r"$\log(j / 10^{20})$",
                color=style.OKABE_ITO["orange"],
                ls="-.",
                lw=1.4,
                transform=_shift_j,
            )
            jv = _shift_j(prof.columns[j_name])
            fin_j = jv[style.finite_mask(jv) & (jv > -30.0)]
            if fin_j.size > 0:
                right_vals.append(fin_j)
        # star/private/pgstar_dynamo.f90:241-269
        lo_r = -10.0 if ymin_right is None else float(ymin_right)
        hi_r = 0.0 if ymax_right is None else float(ymax_right)
        if right_vals and ymin_right is None and ymax_right is None:
            cat_r = np.concatenate(right_vals)
            lo_r = min(lo_r, float(np.min(cat_r)))
            hi_r = max(hi_r, float(np.max(cat_r)))
        dy_r = max(hi_r - lo_r, 1.0)
        ax_r.set_ylim(lo_r - 0.1 * dy_r, hi_r + 0.1 * dy_r)
        ax_r.set_ylabel(
            r"$\log\Omega$ [$\mathrm{rad\,s^{-1}}$] / "
            r"$\log(j/10^{20}\,\mathrm{cm^2\,s^{-1}})$"
        )
        style.merge_twinx_legend(ax, ax_r, loc="best", fontsize=6.5, ncol=2)
    else:
        ax.legend(loc="best", frameon=False, fontsize=6.8)

    if rev_x and not ax.xaxis_inverted():
        ax.invert_xaxis()
    _plot_support.draw_xaxis_mixing_bar(ax, x_run, prof)
    ax.set_xlabel(x_label)
    _plot_support.set_profile_panel_title(
        ax, "Dynamo", prof, ref_prof, standalone=standalone
    )
    style.save_figure(fig, save_path)
    return fig, ax


def plot_dpg_dnu(
    history_path: pathlib.Path | str,
    *,
    ref_history_path: pathlib.Path | str | None = None,
    xmin: float | None = None,
    xmax: float | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
    ax: mpl_axes.Axes | None = None,
    save_path: pathlib.Path | str | None = None,
) -> tuple[mpl_figure.Figure, mpl_axes.Axes]:
    r"""Plot gravity-mode period spacing ``dPg_dnu`` (`pgstar_dpg_dnu.f90`).

    Implements ``do_dPg_dnu_Plot`` (`star/private/pgstar_dpg_dnu.f90:55-84`),
    plotting ``delta_Pg`` ($\Delta\Pi_1$ in seconds) against ``delta_nu``
    ($\Delta\nu$ in $\mu\mathrm{Hz}$) strictly from saved ``history.data``.

    Args:
        history_path: Path to ``history.data``.
        ref_history_path: Optional MESA ``26.4.1`` reference history overlay.
        xmin: Optional lower $\Delta\nu$ limit ($\mu\mathrm{Hz}$).
        xmax: Optional upper $\Delta\nu$ limit ($\mu\mathrm{Hz}$).
        ymin: Optional lower $\Delta\Pi_g$ limit ($\mathrm{s}$).
        ymax: Optional upper $\Delta\Pi_g$ limit ($\mathrm{s}$).
        ax: Optional target ``matplotlib.axes.Axes``.
        save_path: Optional output image path (`300 dpi`).

    Returns:
        Tuple ``(fig, ax)``.
    """
    fig, out_ax = pgstar_tracks.plot_history_track(
        history_path,
        preset="dPg_dnu",
        ref_history_path=ref_history_path,
        ax=ax,
    )
    if xmin is not None or xmax is not None:
        cur_lo, cur_hi = out_ax.get_xlim()
        out_ax.set_xlim(
            cur_lo if xmin is None else float(xmin),
            cur_hi if xmax is None else float(xmax),
        )
    if ymin is not None or ymax is not None:
        cur_lo, cur_hi = out_ax.get_ylim()
        out_ax.set_ylim(
            cur_lo if ymin is None else float(ymin),
            cur_hi if ymax is None else float(ymax),
        )
    style.save_figure(fig, save_path)
    return fig, out_ax
