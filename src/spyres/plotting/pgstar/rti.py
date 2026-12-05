# SPDX-License-Identifier: GPL-3.0-or-later
r"""Upstream ``pgstar`` Rayleigh-Taylor Instability (``rti``) evolution panel.

Ports ``do_rti_Plot`` (`star/private/pgstar_rti.f90:55-481`) strictly from
saved MESA ``history.data`` and ``profileN.data`` files (`#173`).
"""

from __future__ import annotations

import pathlib
import re
from collections.abc import Sequence
from typing import Any, Literal

import matplotlib.axes as mpl_axes
import matplotlib.collections as mpl_collections
import matplotlib.figure as mpl_figure
import numpy as np

from spyres import constants
from spyres.plotting import _plot_support, compare, style
from spyres.plotting.compare import _panels as _compare_panels
from spyres.testing.compare import history_types

_RTI_INDEX_RE = re.compile(r"^rti_type_(\d+)$")
_MIX_INDEX_RE = re.compile(r"^mix_type_(\d+)$")

_RTI_CORE_SPECS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("he_core_mass",), r"$M_{\mathrm{He}}$", style.OKABE_ITO["bluish_green"]),
    (
        ("c_core_mass", "co_core_mass"),
        r"$M_{\mathrm{C}}$",
        style.OKABE_ITO["orange"],
    ),
    (("o_core_mass",), r"$M_{\mathrm{O}}$", style.OKABE_ITO["sky_blue"]),
    (
        ("si_core_mass",),
        r"$M_{\mathrm{Si}}$",
        style.OKABE_ITO["reddish_purple"],
    ),
    (("fe_core_mass",), r"$M_{\mathrm{Fe}}$", style.OKABE_ITO["vermilion"]),
    (("shock_mass",), r"$M_{\mathrm{shock}}$", style.OKABE_ITO["black"]),
)


def _transform_rti_xaxis_array(
    raw_x: np.ndarray,
    xaxis: Literal["model_number", "star_age"],
    *,
    age_units: Literal["yr", "Myr", "s"],
    time_from_present: bool,
    log_xaxis: bool,
    t_now_raw: float | None = None,
) -> tuple[np.ndarray, str]:
    """Transform raw ``model_number`` or ``star_age`` values and build label."""
    xv = np.array(raw_x, dtype=np.float64, copy=True)
    if xaxis == "model_number":
        return xv, "Model Number"
    scale = 1.0
    unit_tag = "yr"
    if age_units == "s":
        scale = constants.SECYER
        unit_tag = "s"
    elif age_units == "Myr":
        scale = 1.0e-6
        unit_tag = "Myr"
    xv = xv * scale
    if time_from_present:
        t_now = (
            float(t_now_raw) * scale
            if t_now_raw is not None
            else (float(xv[-1]) if xv.size > 0 else 0.0)
        )
        xv = np.abs(t_now - xv) if log_xaxis else (xv - t_now)
    if log_xaxis:
        xv = np.log10(np.maximum(np.abs(xv), 1.0e-50))
        if time_from_present:
            lbl = (
                r"$\log_{10}((t_{\mathrm{final}} - t) / "
                rf"\mathrm{{{unit_tag}}})$"
            )
        else:
            lbl = rf"$\log_{{10}}(\mathrm{{Age}} / \mathrm{{{unit_tag}}})$"
        return xv, lbl
    lbl = (
        f"Age from Final Model [{unit_tag}]"
        if time_from_present
        else f"Stellar Age [{unit_tag}]"
    )
    return xv, lbl


def _rti_xaxis_values(
    tbl: history_types.HistoryTable,
    xaxis: Literal["model_number", "star_age"],
    *,
    age_units: Literal["yr", "Myr", "s"],
    time_from_present: bool,
    log_xaxis: bool,
) -> tuple[np.ndarray, str]:
    if xaxis not in tbl.columns:
        raise KeyError(f"rti panel requires {xaxis!r} column in history.data")
    return _transform_rti_xaxis_array(
        tbl.columns[xaxis],
        xaxis,
        age_units=age_units,
        time_from_present=time_from_present,
        log_xaxis=log_xaxis,
    )


def _collect_rti_segments_from_history(
    tbl: history_types.HistoryTable,
    x_vals: np.ndarray,
    star_mass: np.ndarray,
    m_center: np.ndarray,
    *,
    rti_interval: int,
) -> tuple[list[np.ndarray], bool]:
    """Extract vertical RTI mass spans from ``rti_type_*`` or ``mix_type_*``."""
    rti_pairs: list[tuple[int, str, str]] = []
    for col in tbl.columns:
        m = _RTI_INDEX_RE.match(col)
        if m:
            idx = int(m.group(1))
            q_col = f"rti_qtop_{idx}"
            if q_col in tbl.columns:
                rti_pairs.append((idx, col, q_col))
    rti_pairs.sort(key=lambda item: item[0])

    mix_pairs: list[tuple[int, str, str]] = []
    if not rti_pairs:
        for col in tbl.columns:
            m = _MIX_INDEX_RE.match(col)
            if m:
                idx = int(m.group(1))
                q_col = f"mix_qtop_{idx}"
                if q_col in tbl.columns:
                    mix_pairs.append((idx, col, q_col))
        mix_pairs.sort(key=lambda item: item[0])

    if not rti_pairs and not mix_pairs:
        return [], False

    use_rti = bool(rti_pairs)
    pairs = rti_pairs if use_rti else mix_pairs
    step_inc = max(int(rti_interval), 1)
    segs: list[np.ndarray] = []

    for r_i in range(0, tbl.num_rows, step_inc):
        xv = float(x_vals[r_i])
        mc = float(m_center[r_i])
        xmass = float(star_mass[r_i]) - mc
        if not (np.isfinite(xv) and np.isfinite(xmass) and xmass > 0.0):
            continue
        qbot = 0.0
        for _k, t_col, q_col in pairs:
            t_val = round(float(tbl.columns[t_col][r_i]))
            if t_val < 0:
                break
            qtop = float(tbl.columns[q_col][r_i])
            is_active = (t_val > 0) if use_rti else (t_val == 6)
            if is_active and np.isfinite(qtop) and qtop > qbot:
                mbot = mc + xmass * qbot
                mtop = mc + xmass * qtop
                if mtop > 1.0e-50:
                    segs.append(
                        np.array([[xv, mbot], [xv, mtop]], dtype=np.float64)
                    )
            if np.isfinite(qtop):
                qbot = max(qbot, qtop)
    return segs, True


def _collect_rti_segments_from_profiles(
    profile_paths: Sequence[pathlib.Path | str],
    xaxis: Literal["model_number", "star_age"],
    *,
    age_units: Literal["yr", "Myr", "s"],
    time_from_present: bool,
    log_xaxis: bool,
    t_now_raw: float | None = None,
) -> tuple[list[np.ndarray], list[float], list[float], str]:
    """Extract RTI spans from profiles (`mixing_type == 6` or `alpha_RTI`)."""
    loaded: list[tuple[float, float, list[tuple[float, float]]]] = []
    for p_path in profile_paths:
        prof = compare.load_profile_file(p_path)
        if "mass" not in prof.columns:
            raise KeyError(f"rti profile {p_path} requires 'mass' column")
        raw_x = (
            float(prof.header.get("model_number", 0.0))
            if xaxis == "model_number"
            else float(prof.header.get("star_age", 0.0))
        )
        m_arr = prof.columns["mass"]
        has_mt = "mixing_type" in prof.columns
        has_arti = "alpha_RTI" in prof.columns
        if not (has_mt or has_arti):
            raise KeyError(
                f"rti profile {p_path} requires 'mixing_type' or 'alpha_RTI'"
            )
        active = np.zeros(m_arr.size, dtype=bool)
        if has_mt:
            active |= np.rint(prof.columns["mixing_type"]).astype(np.int64) == 6
        if has_arti:
            active |= prof.columns["alpha_RTI"] > 0.0
        order = np.argsort(m_arr, kind="mergesort")
        ms, acts = m_arr[order], active[order]
        spans: list[tuple[float, float]] = []
        in_run = False
        run_bot = 0.0
        for idx in range(ms.size):
            if acts[idx] and not in_run:
                in_run = True
                run_bot = float(ms[idx])
            elif not acts[idx] and in_run:
                in_run = False
                run_top = float(ms[idx - 1])
                if run_top > run_bot:
                    spans.append((run_bot, run_top))
        if in_run and float(ms[-1]) > run_bot:
            spans.append((run_bot, float(ms[-1])))
        loaded.append((raw_x, float(ms[-1]), spans))

    raw_arr = np.asarray([item[0] for item in loaded], dtype=np.float64)
    eff_t_now = (
        t_now_raw
        if t_now_raw is not None
        else (float(np.nanmax(raw_arr)) if raw_arr.size > 0 else 0.0)
    )
    x_trans, x_lbl = _transform_rti_xaxis_array(
        raw_arr,
        xaxis,
        age_units=age_units,
        time_from_present=time_from_present,
        log_xaxis=log_xaxis,
        t_now_raw=eff_t_now,
    )
    segs: list[np.ndarray] = []
    xs_all: list[float] = []
    m_max_all: list[float] = []
    for xv_f, (_rx, m_top, spans) in zip(x_trans, loaded, strict=True):
        xv = float(xv_f)
        xs_all.append(xv)
        m_max_all.append(m_top)
        for run_bot, run_top in spans:
            segs.append(
                np.array([[xv, run_bot], [xv, run_top]], dtype=np.float64)
            )
    return segs, xs_all, m_max_all, x_lbl


def plot_rti_history(
    history_path: pathlib.Path | str | None = None,
    *,
    profile_paths: Sequence[pathlib.Path | str] | None = None,
    ref_history_path: pathlib.Path | str | None = None,
    xaxis: Literal["model_number", "star_age"] = "model_number",
    age_units: Literal["yr", "Myr", "s"] = "yr",
    log_xaxis: bool = False,
    time_from_present: bool = False,
    xaxis_reversed: bool | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
    rti_interval: int = 1,
    ax: mpl_axes.Axes | None = None,
    save_path: pathlib.Path | str | None = None,
) -> tuple[mpl_figure.Figure, mpl_axes.Axes]:
    r"""Plot Rayleigh-Taylor Instability (``rti``) evolution (`pgstar_rti.f90`).

    Implements ``do_rti_Plot`` from ``star/private/pgstar_rti.f90:55-481``
    (`star/defaults/pgstar.defaults:1346-1439`), rendering vertical RTI regions
    from ``rti_type_*``/``rti_qtop_*`` (or ``mix_type_* == 6`` / profile
    ``mixing_type == 6`` / ``alpha_RTI``) alongside total, core, and shock mass
    boundaries.

    Args:
        history_path: Path to ``history.data`` containing ``star_mass`` and
            ``rti_type_*``/``rti_qtop_*`` (or ``mix_type_*``/``mix_qtop_*``).
        profile_paths: Optional sequence of ``profileN.data`` files supplying
            RTI zones when history region columns are absent.
        ref_history_path: Optional MESA ``26.4.1`` reference history overlay.
        xaxis: Horizontal coordinate (``"model_number"`` or ``"star_age"``).
        age_units: Units when ``xaxis == "star_age"`` (``"yr"``, ``"Myr"``,
            ``"s"``).
        log_xaxis: Apply $\log_{10}$ to ``star_age``.
        time_from_present: Plot time relative to the terminal model.
        xaxis_reversed: Optional axis-reversal override.
        ymin: Optional lower mass bound ($M_\odot$).
        ymax: Optional upper mass bound ($M_\odot$).
        rti_interval: Model stride between drawn vertical RTI segments.
        ax: Optional target ``matplotlib.axes.Axes``.
        save_path: Optional output image path (`300 dpi`).

    Returns:
        Tuple ``(fig, ax)``.
    """
    if history_path is None and not profile_paths:
        raise ValueError("provide history_path and/or profile_paths for rti")

    tbl: history_types.HistoryTable | None = None
    ref_tbl: history_types.HistoryTable | None = None
    ref_hdr: dict[str, Any] | None = None
    if history_path is not None:
        tbl, _ = _plot_support.load_history_with_header(history_path)
    if ref_history_path is not None:
        ref_tbl, ref_hdr = _plot_support.load_history_with_header(
            ref_history_path
        )

    segs: list[np.ndarray] = []
    has_rti_src = False
    x_run: np.ndarray | None = None
    x_lbl = "Model Number"
    star_mass: np.ndarray | None = None
    m_center: np.ndarray | None = None

    if tbl is not None:
        if "star_mass" not in tbl.columns:
            raise KeyError("rti panel requires 'star_mass' in history.data")
        x_run, x_lbl = _rti_xaxis_values(
            tbl,
            xaxis,
            age_units=age_units,
            time_from_present=time_from_present,
            log_xaxis=log_xaxis,
        )
        star_mass = tbl.columns["star_mass"]
        if "log_xmstar" in tbl.columns:
            m_center = np.maximum(
                star_mass
                - np.power(10.0, tbl.columns["log_xmstar"]) / constants.MSUN,
                0.0,
            )
        else:
            m_center = np.zeros(tbl.num_rows, dtype=np.float64)
        segs, has_rti_src = _collect_rti_segments_from_history(
            tbl, x_run, star_mass, m_center, rti_interval=rti_interval
        )

    prof_xs: list[float] = []
    prof_mmax: list[float] = []
    if profile_paths:
        t_anchor = (
            float(tbl.columns["star_age"][-1])
            if tbl is not None
            and xaxis == "star_age"
            and "star_age" in tbl.columns
            and tbl.num_rows > 0
            else None
        )
        p_segs, prof_xs, prof_mmax, prof_xlbl = (
            _collect_rti_segments_from_profiles(
                profile_paths,
                xaxis,
                age_units=age_units,
                time_from_present=time_from_present,
                log_xaxis=log_xaxis,
                t_now_raw=t_anchor,
            )
        )
        if tbl is None:
            x_lbl = prof_xlbl
        segs.extend(p_segs)
        has_rti_src = True

    if not has_rti_src:
        raise KeyError(
            "rti panel requires 'rti_type_*'/'rti_qtop_*' or "
            "'mix_type_*'/'mix_qtop_*' in history.data (or profile_paths)"
        )

    standalone = ax is None
    fig, ax = style.init_ax(ax, "single", 0.78)
    if segs:
        lc = mpl_collections.LineCollection(
            segs,
            colors=style.OKABE_ITO["blue"],
            linewidths=2.0,
            alpha=0.82,
            zorder=2,
            label="RTI",
        )
        ax.add_collection(lc)

    y_hi = (
        float(np.nanmax(star_mass))
        if star_mass is not None
        else max(prof_mmax, default=1.0)
    )
    y_lo = float(np.nanmin(m_center)) if m_center is not None else 0.0
    if tbl is not None and x_run is not None and star_mass is not None:
        _compare_panels._plot_series(
            ax,
            x_run,
            star_mass,
            label=r"$M_{\mathrm{total}}$",
            color=style.OKABE_ITO["grey"],
            lw=1.5,
            zorder=3,
        )
        x_ref = (
            _rti_xaxis_values(
                ref_tbl,
                xaxis,
                age_units=age_units,
                time_from_present=time_from_present,
                log_xaxis=log_xaxis,
            )[0]
            if ref_tbl is not None and xaxis in ref_tbl.columns
            else None
        )
        if (
            ref_tbl is not None
            and x_ref is not None
            and "star_mass" in ref_tbl.columns
        ):
            _compare_panels._plot_series(
                ax,
                x_ref,
                ref_tbl.columns["star_mass"],
                label=r"$M_{\mathrm{total}}$ MESA",
                color=style.OKABE_ITO["grey"],
                ls="--",
                lw=1.0,
                alpha=0.72,
                zorder=2,
            )
        for cands, lbl, c_hex in _RTI_CORE_SPECS:
            hit = next((c for c in cands if c in tbl.columns), None)
            if hit is None:
                continue
            yv = tbl.columns[hit]
            fin = style.finite_mask(yv)
            if np.any(fin) and float(np.max(yv[fin])) > 1.0e-2 * y_hi:
                _compare_panels._plot_series(
                    ax, x_run, yv, label=lbl, color=c_hex, lw=1.35, zorder=4
                )
            if (
                ref_tbl is not None
                and x_ref is not None
                and hit in ref_tbl.columns
            ):
                rv = ref_tbl.columns[hit]
                rfin = style.finite_mask(rv)
                if np.any(rfin) and float(np.max(rv[rfin])) > 1.0e-2 * y_hi:
                    _compare_panels._plot_series(
                        ax,
                        x_ref,
                        rv,
                        label="_nolegend_",
                        color=c_hex,
                        ls="--",
                        lw=0.95,
                        alpha=0.72,
                        zorder=3,
                    )
    elif prof_xs:
        ax.set_xlim(min(prof_xs) - 0.5, max(prof_xs) + 0.5)

    eff_ymin = y_lo if ymin is None else float(ymin)
    eff_ymax = y_hi * 1.04 if ymax is None else float(ymax)
    ax.set_ylim(eff_ymin, max(eff_ymax, eff_ymin + 0.1))

    do_rev = (
        (time_from_present and log_xaxis)
        if xaxis_reversed is None
        else xaxis_reversed
    )
    if do_rev and not ax.xaxis_inverted():
        ax.invert_xaxis()

    ax.set_xlabel(x_lbl)
    ax.set_ylabel(r"Enclosed Mass [$M / M_\odot$]")
    if tbl is not None:
        _plot_support.set_history_panel_title(
            ax,
            "Rayleigh-Taylor Instability",
            tbl,
            ref_tbl,
            ref_path=ref_history_path,
            ref_hdr=ref_hdr,
            standalone=standalone,
        )
    else:
        ax.set_title("Rayleigh-Taylor Instability")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", frameon=False, fontsize=6.6, ncol=2)
    style.save_figure(fig, save_path)
    return fig, ax
