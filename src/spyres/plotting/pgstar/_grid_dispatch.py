# SPDX-License-Identifier: GPL-3.0-or-later
"""Internal cell dispatcher for ``pgstar_grid`` (`#173`)."""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Sequence
from typing import Any

import matplotlib.axes as mpl_axes
import numpy as np

from spyres import constants
from spyres.plotting import _plot_support, compare, kippenhahn, stellar_plots
from spyres.plotting.pgbinary import orbit_summary as pgbinary_orbit
from spyres.plotting.pgstar import (
    _grid_namelist,
    abundance_mixing,
    cmd,
    dynamo_astero,
    nucleosyn,
    rti,
    summary,
    text,
    tracks,
    trho_power,
)


def _alloc_stacked_axes(ax: mpl_axes.Axes, n_rows: int) -> list[mpl_axes.Axes]:
    """Return single ``[ax]`` or stacked share-x sub-axes inside cell."""
    if n_rows == 1:
        return [ax]
    fig, sub_gs = _grid_namelist._split_cell_subgrid(ax, n_rows, 1)
    out: list[mpl_axes.Axes] = []
    for r_i in range(n_rows):
        share_ax = out[0] if out else None
        out.append(fig.add_subplot(sub_gs[r_i, 0], sharex=share_ax))
    return out


def dispatch_grid_cell(
    ax: mpl_axes.Axes,
    panel_name: str,
    *,
    history_path: pathlib.Path | str | None,
    ref_history_path: pathlib.Path | str | None,
    profile_path: pathlib.Path | str | None,
    ref_profile_path: pathlib.Path | str | None,
    profile_paths: Sequence[pathlib.Path | str] | None,
    binary_history_path: pathlib.Path | str | None,
    ref_binary_history_path: pathlib.Path | str | None,
    star1_history_path: pathlib.Path | str | None,
    star2_history_path: pathlib.Path | str | None,
    star1_profile_path: pathlib.Path | str | None,
    star2_profile_path: pathlib.Path | str | None,
    star1_profile_paths: Sequence[pathlib.Path | str] | None = None,
    star2_profile_paths: Sequence[pathlib.Path | str] | None = None,
    inlist_path: pathlib.Path | str | None = None,
    star1_inlist_path: pathlib.Path | str | None = None,
    star2_inlist_path: pathlib.Path | str | None = None,
    mesa_dir: pathlib.Path | str | None = None,
    _depth: int = 0,
) -> list[mpl_axes.Axes]:
    """Render one named ``pgstar``/``pgbinary`` panel into ``ax``."""
    from spyres.plotting.pgstar import grid as _pg_grid

    raw = panel_name.strip()
    low = raw.lower()

    if low.startswith(("star1", "star2")):
        star_no = 1 if low.startswith("star1") else 2
        if binary_history_path is not None:
            b_tbl, _ = _plot_support.load_history_with_header(
                binary_history_path
            )
            pm_idx = (
                round(float(b_tbl.columns["point_mass_index"][-1]))
                if "point_mass_index" in b_tbl.columns
                else 0
            )
            if pm_idx == star_no:
                m_col = f"star_{star_no}_mass"
                m_val = (
                    float(b_tbl.columns[m_col][-1])
                    if m_col in b_tbl.columns
                    else float("nan")
                )
                return _grid_namelist._render_point_mass_star_cell(
                    ax, star_no, m_val
                )
        sub_name = raw.split(":", 1)[1].strip() if ":" in raw else "HR"
        s_hist = star1_history_path if star_no == 1 else star2_history_path
        s_prof = star1_profile_path if star_no == 1 else star2_profile_path
        s_profs = star1_profile_paths if star_no == 1 else star2_profile_paths
        s_inlist = (
            star1_inlist_path if star_no == 1 else star2_inlist_path
        ) or inlist_path
        child_axes = dispatch_grid_cell(
            ax,
            sub_name,
            history_path=s_hist,
            ref_history_path=None,
            profile_path=s_prof,
            ref_profile_path=None,
            profile_paths=s_profs,
            binary_history_path=None,
            ref_binary_history_path=None,
            star1_history_path=None,
            star2_history_path=None,
            star1_profile_path=None,
            star2_profile_path=None,
            inlist_path=s_inlist,
            mesa_dir=mesa_dir,
            _depth=_depth + 1,
        )
        if child_axes:
            old_t = child_axes[0].get_title()
            child_axes[0].set_title(
                f"Star {star_no}: {old_t}" if old_t else f"Star {star_no}",
                fontsize=8.8,
            )
        return child_axes

    if low in tracks.TRACK_PRESETS:
        h_src = history_path or binary_history_path
        if h_src is None:
            raise ValueError(f"panel {raw!r} requires history_path")
        r_src = (
            ref_history_path
            if history_path is not None
            else (ref_history_path or ref_binary_history_path)
        )
        tracks.plot_history_track(
            h_src,
            preset=raw,
            ref_history_path=r_src,
            mesa_dir=mesa_dir,
            ax=ax,
        )
        return [ax]

    if low.startswith("history_track:"):
        parts = raw.split(":")
        if len(parts) != 3:
            raise ValueError(
                f"expected 'History_Track:<x_col>:<y_col>', got {raw!r}"
            )
        h_src = history_path or binary_history_path
        if h_src is None:
            raise ValueError(f"panel {raw!r} requires history_path")
        r_src = (
            ref_history_path
            if history_path is not None
            else (ref_history_path or ref_binary_history_path)
        )
        tracks.plot_history_track(
            h_src,
            parts[1],
            parts[2],
            ref_history_path=r_src,
            mesa_dir=mesa_dir,
            ax=ax,
        )
        return [ax]

    if low == "kipp":
        kippenhahn.plot_history_kippenhahn(
            history_path=history_path,
            profile_paths=profile_paths,
            ax=ax,
        )
        return [ax]
    if low == "trho_profile":
        if profile_path is None:
            raise ValueError("TRho_Profile requires profile_path")
        trho_power.plot_trho_profile(
            profile_path,
            ref_profile_path=ref_profile_path,
            mesa_dir=mesa_dir,
            ax=ax,
        )
        return [ax]

    prof_map: dict[str, Callable[..., Any]] = {
        "power": trho_power.plot_power_profile,
        "abundance": abundance_mixing.plot_abundance_profile,
        "mixing": abundance_mixing.plot_mixing_profile,
        "dynamo": dynamo_astero.plot_dynamo_profile,
        "production": nucleosyn.plot_production_profile,
        "summary_profile": summary.plot_summary_profile,
        "summary_burn": summary.plot_summary_burn_profile,
    }
    if low in prof_map:
        if profile_path is None:
            raise ValueError(f"{raw} requires profile_path")
        prof_map[low](profile_path, ref_profile_path=ref_profile_path, ax=ax)
        return [ax]

    if low == "network":
        if profile_path is None:
            raise ValueError("Network requires profile_path")
        nucleosyn.plot_network_chart(profile_path, ax=ax)
        return [ax]

    if low == "rti":
        if history_path is None and not profile_paths:
            raise ValueError("rti requires history_path or profile_paths")
        rti.plot_rti_history(
            history_path=history_path,
            profile_paths=profile_paths,
            ref_history_path=ref_history_path,
            ax=ax,
        )
        return [ax]

    if low == "mode_prop":
        if profile_path is None:
            raise ValueError("Mode_Prop requires profile_path")
        pt = compare.load_profile_file(profile_path)
        r_rsun = pt.columns["radius"]
        r_max = max(float(np.nanmax(r_rsun)), 1.0e-30)
        r_cm = pt.columns.get("radius_cm")
        if r_cm is None:
            r_cm = r_rsun * float(pt.header.get("rsun", constants.RSUN))
        stellar_plots.plot_propagation_diagram(
            r_rsun / r_max,
            pt.columns["brunt_N2"],
            pt.columns["csound"],
            r_cm,
            ax=ax,
        )
        return [ax]

    if low == "summary_history":
        if binary_history_path is not None and history_path is None:
            pgbinary_orbit.plot_pgbinary_summary_history(
                binary_history_path,
                mesa_binary_history=ref_binary_history_path,
                ax=ax,
            )
            return [ax]
        if history_path is None:
            raise ValueError("Summary_History requires history_path")
        tracks.plot_summary_history(
            history_path, ref_history_path=ref_history_path, ax=ax
        )
        return [ax]

    if low == "orbit":
        b_src = binary_history_path or history_path
        if b_src is None:
            raise ValueError("Orbit requires binary_history_path")
        pgbinary_orbit.plot_pgbinary_orbit(
            b_src, mesa_binary_history=ref_binary_history_path, ax=ax
        )
        return [ax]

    # Numbered panel families: Text_Summary<N>, Profile_Panels<N>,
    # History_Panels<N>, History_Track<N>, Grid<N>.
    num_match = _grid_namelist._NUMBERED_PANEL_RE.match(low)
    fam_stem = num_match.group(1) if num_match else low
    fam_idx = int(num_match.group(2)) if num_match else 1
    is_bin_ctx = binary_history_path is not None and history_path is None
    target_nl = "pgbinary" if is_bin_ctx else "pgstar"

    if fam_stem == "text_summary":
        h_src = (
            binary_history_path
            if is_bin_ctx
            else (history_path or binary_history_path)
        )
        if h_src is None:
            raise ValueError(f"{raw} requires history_path or binary_history")
        r_src = ref_binary_history_path if is_bin_ctx else ref_history_path
        ts_layout: Sequence[Sequence[str]] | None = None
        ts_title = ""
        if inlist_path is not None:
            try:
                ts_spec = text.parse_inlist_text_summary_spec(
                    inlist_path,
                    summary_index=fam_idx,
                    namelist_name=target_nl,
                )
                ts_layout = ts_spec.layout
                ts_title = ts_spec.title
            except ValueError:
                ts_layout = None
        text.plot_text_summary(
            h_src,
            layout=ts_layout,
            is_binary=is_bin_ctx,
            ref_history_path=r_src,
            title=ts_title,
            ax=ax,
        )
        return [ax]

    if fam_stem == "history_track":
        h_src = (
            binary_history_path
            if is_bin_ctx
            else (history_path or binary_history_path)
        )
        if h_src is None:
            raise ValueError(f"{raw} requires history_path")
        r_src = ref_binary_history_path if is_bin_ctx else ref_history_path
        x_col, y_col, rev_x, rev_y = _grid_namelist._parse_history_track_spec(
            inlist_path, fam_idx, is_binary=is_bin_ctx
        )
        tracks.plot_history_track(
            h_src,
            x_col,
            y_col,
            ref_history_path=r_src,
            reverse_xaxis=rev_x,
            reverse_yaxis=rev_y,
            mesa_dir=mesa_dir,
            ax=ax,
        )
        return [ax]

    if fam_stem == "profile_panels" or low.startswith("profile_panels:"):
        if profile_path is None:
            raise ValueError(f"{raw} requires profile_path")
        pt = compare.load_profile_file(profile_path)
        p_xaxis = "mass"
        p_rows: list[tuple[str, str | None]] = []
        if ":" in raw:
            p_rows = [
                (tok.strip(), None)
                for tok in raw.split(":", 1)[1].split(",")
                if tok.strip()
            ]
        else:
            parsed_x, parsed_rows = _grid_namelist._parse_stacked_panel_spec(
                inlist_path, f"profile_panels{fam_idx}_", is_binary=False
            )
            if parsed_x is not None:
                p_xaxis = parsed_x
            p_rows = parsed_rows or _grid_namelist._filter_available_pairs(
                _grid_namelist._DEFAULT_PROFILE_PANELS, set(pt.columns)
            )
        if not p_rows:
            raise ValueError(
                f"{raw}: no configured or default profile columns found"
            )
        p_axes = _alloc_stacked_axes(ax, len(p_rows))
        summary.plot_profile_custom_panels(
            profile_path,
            p_rows,
            ref_profile_path=ref_profile_path,
            xaxis=p_xaxis,
            axes=p_axes,
        )
        return p_axes

    if fam_stem == "history_panels" or low.startswith("history_panels:"):
        h_src = (
            binary_history_path
            if is_bin_ctx
            else (history_path or binary_history_path)
        )
        if h_src is None:
            raise ValueError(f"{raw} requires history_path")
        r_src = ref_binary_history_path if is_bin_ctx else ref_history_path
        h_tbl, _ = _plot_support.load_history_with_header(h_src)
        h_xaxis = "model_number"
        h_rows: list[tuple[str, str | None]] = []
        if ":" in raw:
            h_rows = [
                (tok.strip(), None)
                for tok in raw.split(":", 1)[1].split(",")
                if tok.strip()
            ]
        else:
            parsed_x, parsed_rows = _grid_namelist._parse_stacked_panel_spec(
                inlist_path,
                f"history_panels{fam_idx}_",
                is_binary=is_bin_ctx,
            )
            if parsed_x is not None:
                h_xaxis = parsed_x
            defaults_hp = (
                _grid_namelist._DEFAULT_BINARY_HISTORY_PANELS
                if is_bin_ctx
                else _grid_namelist._DEFAULT_STAR_HISTORY_PANELS
            )
            h_rows = parsed_rows or _grid_namelist._filter_available_pairs(
                defaults_hp, set(h_tbl.columns)
            )
        if not h_rows:
            raise ValueError(
                f"{raw}: no configured or default history columns found"
            )
        h_axes = _alloc_stacked_axes(ax, len(h_rows))
        _pg_grid.plot_history_panels(
            h_src,
            h_rows,
            ref_history_path=r_src,
            xaxis=h_xaxis,
            axes=h_axes,
        )
        return h_axes

    if fam_stem == "color_magnitude" or low.startswith("color_magnitude:"):
        h_src = history_path or binary_history_path
        if h_src is None:
            raise ValueError(f"{raw} requires history_path")
        r_src = (
            ref_history_path
            if history_path is not None
            else (ref_history_path or ref_binary_history_path)
        )
        if ":" in raw:
            parts = raw.split(":")
            if len(parts) != 3:
                raise ValueError(
                    "expected 'Color_magnitude:<x1[-x2]>:<y1[-y2],...>', "
                    f"got {raw!r}"
                )
            x_toks = [t.strip() for t in parts[1].split("-", 1)]
            cx1 = x_toks[0]
            cx2 = x_toks[1] if len(x_toks) == 2 and x_toks[1] else None
            c_rows: list[tuple[str, str | None]] = []
            for r_tok in parts[2].split(","):
                r_clean = r_tok.strip()
                if not r_clean:
                    continue
                y_toks = [t.strip() for t in r_clean.split("-", 1)]
                c_rows.append(
                    (
                        y_toks[0],
                        y_toks[1] if len(y_toks) == 2 and y_toks[1] else None,
                    )
                )
            if not c_rows:
                raise ValueError(f"{raw}: no y columns specified")
            c_axes = _alloc_stacked_axes(ax, len(c_rows))
            cmd.plot_color_magnitude(
                h_src,
                cx1,
                cx2,
                c_rows,
                ref_history_path=r_src,
                axes=c_axes,
            )
            return c_axes

        n_cmd_rows = 1
        use_inlist: pathlib.Path | str | None = None
        if inlist_path is not None:
            try:
                cmd_spec = cmd.parse_inlist_cmd_spec(
                    inlist_path, panel_index=fam_idx
                )
                n_cmd_rows = len(cmd_spec.panels)
                use_inlist = inlist_path
            except ValueError:
                use_inlist = None
        c2_axes = _alloc_stacked_axes(ax, n_cmd_rows)
        cmd.plot_color_magnitude(
            h_src,
            ref_history_path=r_src,
            inlist_path=use_inlist,
            panel_index=fam_idx,
            axes=c2_axes,
        )
        return c2_axes

    if fam_stem == "grid":
        if _depth >= 2:
            raise ValueError(
                f"nested Grid recursion depth exceeded while rendering {raw!r}"
            )
        if inlist_path is not None:
            try:
                sr, sc, _st, s_cells = _grid_namelist.parse_grid_namelist(
                    inlist_path,
                    grid_index=fam_idx,
                    namelist_name=target_nl,
                )
            except ValueError:
                d_key = ("pgbinary" if is_bin_ctx else "pgstar", fam_idx)
                if d_key not in _grid_namelist._DEFAULT_GRID_LAYOUTS:
                    raise
                sr, sc, d_cells = _grid_namelist._DEFAULT_GRID_LAYOUTS[d_key]
                s_cells = list(d_cells)
        else:
            d_key = ("pgbinary" if is_bin_ctx else "pgstar", fam_idx)
            if d_key not in _grid_namelist._DEFAULT_GRID_LAYOUTS:
                raise ValueError(
                    f"{raw} has no default layout; supply inlist_path"
                )
            sr, sc, d_cells = _grid_namelist._DEFAULT_GRID_LAYOUTS[d_key]
            s_cells = list(d_cells)
        fig, sub_gs = _grid_namelist._split_cell_subgrid(ax, sr, sc)
        nested_axes: list[mpl_axes.Axes] = []
        for s_name, s_row, s_col, s_rspan, s_cspan in s_cells:
            c_ax = fig.add_subplot(
                sub_gs[s_row : s_row + s_rspan, s_col : s_col + s_cspan]
            )
            nested_axes.extend(
                dispatch_grid_cell(
                    c_ax,
                    s_name,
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
                    _depth=_depth + 1,
                )
            )
        return nested_axes

    raise ValueError(f"unsupported pgstar/pgbinary grid panel {raw!r}")
