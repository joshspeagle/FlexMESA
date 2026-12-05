# SPDX-License-Identifier: GPL-3.0-or-later
r"""Publication diagnostic plotting package (`spyres.plotting`).

Provides publication-styled `matplotlib` replacements for `pgstar` and
`pgbinary`, including HR diagrams, $\log T_c$-$\log \rho_c$ trajectories,
Kippenhahn diagrams, radial profile panels (`TRho_Profile`, `Power`,
`Abundance`, `Mixing`, `Summary_Profile`, `Summary_Burn`), binary orbital/RLOF
evolution and Roche geometry plots, multi-panel `Grid` composers, asteroseismic
propagation and echelle diagrams, separation ratio plots, and MESA `26.4.1`
trajectory comparison figures.
"""

from __future__ import annotations

from spyres.plotting import (
    astero_binary_plots,
    compare,
    kippenhahn,
    live,
    pgbinary,
    pgstar,
    stellar_plots,
    style,
)
from spyres.plotting.pgbinary import orbit_summary as pgbinary_orbit
from spyres.plotting.pgbinary import panels as pgbinary_panels
from spyres.plotting.pgstar import abundance_mixing as pgstar_abun
from spyres.plotting.pgstar import case as pgstar_case
from spyres.plotting.pgstar import cmd as pgstar_cmd
from spyres.plotting.pgstar import dynamo_astero as pgstar_dyn
from spyres.plotting.pgstar import grid as pgstar_grid
from spyres.plotting.pgstar import nucleosyn as pgstar_nucleosyn
from spyres.plotting.pgstar import rti as pgstar_rti
from spyres.plotting.pgstar import summary as pgstar_summary
from spyres.plotting.pgstar import text as pgstar_text
from spyres.plotting.pgstar import tracks as pgstar_tracks
from spyres.plotting.pgstar import trho_power as pgstar_trho

AASTEX_COLUMN_WIDTH_IN = style.AASTEX_COLUMN_WIDTH_IN
AASTEX_TEXT_WIDTH_IN = style.AASTEX_TEXT_WIDTH_IN
ColorMagnitudeSpec = pgstar_cmd.ColorMagnitudeSpec
EnabledPanel = pgstar_case.EnabledPanel
GridPanelSpec = pgstar_grid.GridPanelSpec
LiveEvolutionPlotter = live.LiveEvolutionPlotter
LiveFrameRecord = live.LiveFrameRecord
OKABE_ITO = style.OKABE_ITO
PanelResult = pgstar_case.PanelResult
ProfileTable = compare.ProfileTable
TextSummarySpec = pgstar_text.TextSummarySpec
case_inlist_paths = pgstar_case.case_inlist_paths
enabled_panels = pgstar_case.enabled_panels
figsize = style.figsize
format_cmd_label = pgstar_cmd.format_cmd_label
load_profile_file = compare.load_profile_file
mesa_rc_params = style.mesa_rc_params
parse_inlist_cmd_spec = pgstar_cmd.parse_inlist_cmd_spec
parse_inlist_grid_spec = pgstar_grid.parse_inlist_grid_spec
parse_inlist_text_summary_spec = pgstar_text.parse_inlist_text_summary_spec
plot_abundance_profile = pgstar_abun.plot_abundance_profile
plot_binary_evolution = astero_binary_plots.plot_binary_evolution
plot_case_comparison = compare.plot_case_comparison
plot_color_magnitude = pgstar_cmd.plot_color_magnitude
plot_dpg_dnu = pgstar_dyn.plot_dpg_dnu
plot_dynamo_profile = pgstar_dyn.plot_dynamo_profile
plot_echelle_diagram = astero_binary_plots.plot_echelle_diagram
plot_history_kippenhahn = kippenhahn.plot_history_kippenhahn
plot_history_panels = pgstar_grid.plot_history_panels
plot_history_track = pgstar_tracks.plot_history_track
plot_hr_diagram = stellar_plots.plot_hr_diagram
plot_kippenhahn = stellar_plots.plot_kippenhahn
plot_mixing_profile = pgstar_abun.plot_mixing_profile
plot_network_chart = pgstar_nucleosyn.plot_network_chart
plot_pgbinary_orbit = pgbinary_orbit.plot_pgbinary_orbit
plot_pgbinary_panels = pgbinary_panels.plot_pgbinary_panels
plot_pgbinary_star = pgbinary_orbit.plot_pgbinary_star
plot_pgbinary_summary_history = pgbinary_orbit.plot_pgbinary_summary_history
plot_pgbinary_text_summary = pgstar_text.plot_pgbinary_text_summary
plot_pgstar_grid = pgstar_grid.plot_pgstar_grid
plot_power_profile = pgstar_trho.plot_power_profile
plot_production_profile = pgstar_nucleosyn.plot_production_profile
plot_profile_custom_panels = pgstar_summary.plot_profile_custom_panels
plot_profile_kippenhahn = compare.plot_profile_kippenhahn
plot_profile_panels = compare.plot_profile_panels
plot_propagation_diagram = stellar_plots.plot_propagation_diagram
plot_rti_history = pgstar_rti.plot_rti_history
plot_separation_ratios = astero_binary_plots.plot_separation_ratios
plot_summary_burn_profile = pgstar_summary.plot_summary_burn_profile
plot_summary_history = pgstar_tracks.plot_summary_history
plot_summary_profile = pgstar_summary.plot_summary_profile
plot_tc_rhoc_diagram = stellar_plots.plot_tc_rhoc_diagram
plot_text_summary = pgstar_text.plot_text_summary
render_case_panels = pgstar_case.render_case_panels
plot_trho_profile = pgstar_trho.plot_trho_profile
resolve_case_entry = compare.resolve_case_entry
use_mesa_plot_style = style.use_mesa_plot_style
watch_logs = live.watch_logs

__all__ = [
    "AASTEX_COLUMN_WIDTH_IN",
    "AASTEX_TEXT_WIDTH_IN",
    "OKABE_ITO",
    "ColorMagnitudeSpec",
    "EnabledPanel",
    "GridPanelSpec",
    "LiveEvolutionPlotter",
    "LiveFrameRecord",
    "PanelResult",
    "ProfileTable",
    "TextSummarySpec",
    "astero_binary_plots",
    "case_inlist_paths",
    "compare",
    "enabled_panels",
    "figsize",
    "format_cmd_label",
    "kippenhahn",
    "live",
    "load_profile_file",
    "mesa_rc_params",
    "parse_inlist_cmd_spec",
    "parse_inlist_grid_spec",
    "parse_inlist_text_summary_spec",
    "pgbinary",
    "pgstar",
    "plot_abundance_profile",
    "plot_binary_evolution",
    "plot_case_comparison",
    "plot_color_magnitude",
    "plot_dpg_dnu",
    "plot_dynamo_profile",
    "plot_echelle_diagram",
    "plot_history_kippenhahn",
    "plot_history_panels",
    "plot_history_track",
    "plot_hr_diagram",
    "plot_kippenhahn",
    "plot_mixing_profile",
    "plot_network_chart",
    "plot_pgbinary_orbit",
    "plot_pgbinary_panels",
    "plot_pgbinary_star",
    "plot_pgbinary_summary_history",
    "plot_pgbinary_text_summary",
    "plot_pgstar_grid",
    "plot_power_profile",
    "plot_production_profile",
    "plot_profile_custom_panels",
    "plot_profile_kippenhahn",
    "plot_profile_panels",
    "plot_propagation_diagram",
    "plot_rti_history",
    "plot_separation_ratios",
    "plot_summary_burn_profile",
    "plot_summary_history",
    "plot_summary_profile",
    "plot_tc_rhoc_diagram",
    "plot_text_summary",
    "plot_trho_profile",
    "render_case_panels",
    "resolve_case_entry",
    "stellar_plots",
    "style",
    "use_mesa_plot_style",
    "watch_logs",
]
