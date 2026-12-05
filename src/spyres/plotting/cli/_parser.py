# SPDX-License-Identifier: GPL-3.0-or-later
"""Argument parser builder for ``spyres plot`` diagnostic subcommands."""

from __future__ import annotations

import argparse

from spyres import _dispatch

_PROFILE_MODES: tuple[str, ...] = (
    "summary4",
    "trho",
    "power",
    "abundance",
    "mixing",
    "dynamo",
    "network",
    "production",
    "summary",
    "summary_burn",
)


def _build_plot_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spyres plot",
        description=(
            "Render publication-styled comparison, Kippenhahn, radial profile, "
            "binary, track, and multi-panel grid figures from stored SPYRES "
            "and MESA 26.4.1 outputs."
        ),
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_cmp = sub.add_parser(
        "compare",
        help="Compare a SPYRES run against a stored MESA 26.4.1 history.",
    )
    p_cmp.add_argument(
        "case",
        help="Manifest case name or '<suite>/<case>' identifier.",
    )
    p_cmp.add_argument(
        "--suite",
        default=None,
        choices=("star", "binary", "astero"),
        help="Optional suite disambiguation.",
    )
    p_cmp.add_argument(
        "--spyres-history",
        default=None,
        help="Direct path to SPYRES history.data or binary_history.data.",
    )
    p_cmp.add_argument(
        "--spyres-dir",
        default=None,
        help=(
            "Output root directory containing SPYRES LOGS/ or "
            "binary_history.data."
        ),
    )
    p_cmp.add_argument(
        "--mesa-history",
        default=None,
        help="Optional explicit path overriding the stored MESA reference.",
    )
    p_cmp.add_argument(
        "--mesa-dir",
        default=None,
        help="Optional MESA test-suite root when auto-running trace.",
    )
    p_cmp.add_argument(
        "--manifest",
        default=None,
        help="Optional override path to case_manifest.toml.",
    )
    p_cmp.add_argument(
        "--out",
        default=None,
        help="Output figure path (defaults to '<case>_compare.png').",
    )
    p_cmp.add_argument(
        "--profile",
        default=None,
        help="Optional SPYRES profileN.data to plot alongside history.",
    )
    p_cmp.add_argument(
        "--mesa-profile",
        default=None,
        help="Optional reference MESA profileN.data to overlay on --profile.",
    )
    p_cmp.add_argument(
        "--profile-out",
        default=None,
        help=(
            "Output path when --profile is set "
            "(defaults to '<case>_profile.png')."
        ),
    )
    p_cmp.add_argument(
        "--numerics-mode",
        choices=_dispatch.VALID_NUMERICS_MODES,
        default=None,
        help="Arithmetic mode when running tracer automatically.",
    )
    p_cmp.add_argument(
        "--allow-unsupported-controls",
        action="store_true",
        help="Bypass strict #147 rejection when running tracer automatically.",
    )
    p_cmp.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional per-stage step cap when running tracer automatically.",
    )
    p_cmp.add_argument(
        "--timeout-sec",
        type=float,
        default=300.0,
        help="Wall-clock timeout in seconds when auto-running (default 300).",
    )
    p_cmp.add_argument(
        "--max-rss-gb",
        type=float,
        default=5.5,
        help="Resident-memory ceiling in GB when auto-running (default 5.5).",
    )

    p_prof = sub.add_parser(
        "profile",
        help="Plot radial structure or individual pgstar profile panels.",
    )
    p_prof.add_argument("profile_path", help="Path to SPYRES profileN.data.")
    p_prof.add_argument(
        "--mesa-profile",
        default=None,
        help="Optional reference MESA profileN.data to overlay.",
    )
    p_prof.add_argument(
        "--panel",
        choices=_PROFILE_MODES,
        default="summary4",
        help="Profile panel builder (default 'summary4').",
    )
    p_prof.add_argument(
        "--xaxis",
        default=None,
        help="Optional radial coordinate override (mass, q, radius, logRho).",
    )
    p_prof.add_argument(
        "--out",
        default="profile_panels.png",
        help="Output figure path (default 'profile_panels.png').",
    )

    p_kipp = sub.add_parser(
        "kipp",
        help="Plot a Kippenhahn convective/burning diagram from outputs.",
    )
    p_kipp.add_argument(
        "--history",
        default=None,
        help="Path to history.data providing mix/burn regions or core masses.",
    )
    p_kipp.add_argument(
        "--profiles",
        nargs="*",
        default=None,
        help="Optional sequence of profileN.data files.",
    )
    p_kipp.add_argument(
        "--xaxis",
        choices=("model_number", "star_age"),
        default="model_number",
        help="Horizontal axis variable (default 'model_number').",
    )
    p_kipp.add_argument(
        "--yaxis",
        choices=("mass", "q", "radius"),
        default="mass",
        help="Vertical structure coordinate (default 'mass').",
    )
    p_kipp.add_argument(
        "--show-luminosities",
        action="store_true",
        help="Overlay log_L, log_LH, log_LHe, and log_Lneu on right axis.",
    )
    p_kipp.add_argument(
        "--out",
        default="kippenhahn.png",
        help="Output figure path (default 'kippenhahn.png').",
    )

    p_bin = sub.add_parser(
        "binary",
        help="Plot pgbinary orbital, RLOF, mdot, and component HR panels.",
    )
    p_bin.add_argument(
        "--binary-history",
        default=None,
        help="Path to SPYRES binary_history.data.",
    )
    p_bin.add_argument(
        "--spyres-dir",
        default=None,
        help="Run output directory containing binary_history.data and LOGS1/2.",
    )
    p_bin.add_argument(
        "--case",
        default=None,
        help="Optional manifest binary case name for reference lookup.",
    )
    p_bin.add_argument(
        "--mesa-history",
        default=None,
        help="Optional MESA 26.4.1 binary_history.data reference.",
    )
    p_bin.add_argument(
        "--star1-history",
        default=None,
        help="Optional Star 1 history.data path.",
    )
    p_bin.add_argument(
        "--star2-history",
        default=None,
        help="Optional Star 2 history.data path.",
    )
    p_bin.add_argument(
        "--mesa-star1-history",
        default=None,
        help="Optional MESA reference Star 1 history.data.",
    )
    p_bin.add_argument(
        "--mesa-star2-history",
        default=None,
        help="Optional MESA reference Star 2 history.data.",
    )
    p_bin.add_argument(
        "--orbit-only",
        action="store_true",
        help="Render standalone 2D Orbit and Roche equipotential figure.",
    )
    p_bin.add_argument(
        "--model-number",
        type=int,
        default=None,
        help="Optional model_number snapshot for 2D Orbit geometry.",
    )
    p_bin.add_argument(
        "--out",
        default="binary_panels.png",
        help="Output figure path (default 'binary_panels.png').",
    )

    p_trk = sub.add_parser(
        "track",
        help="Plot a named pgstar track preset or custom History_Track.",
    )
    p_trk.add_argument("history_path", help="Path to history.data.")
    p_trk.add_argument(
        "--preset",
        default=None,
        help="Named pgstar track preset (HR, TRho, TmaxRho, dPg_dnu, ...).",
    )
    p_trk.add_argument("--x", default=None, help="Horizontal column name.")
    p_trk.add_argument("--y", default=None, help="Vertical column name.")
    p_trk.add_argument(
        "--mesa-history",
        default=None,
        help="Optional MESA 26.4.1 reference history overlay.",
    )
    p_trk.add_argument(
        "--out",
        default="history_track.png",
        help="Output figure path (default 'history_track.png').",
    )

    p_grd = sub.add_parser(
        "grid",
        help="Compose a multi-panel pgstar/pgbinary Grid figure.",
    )
    p_grd.add_argument(
        "--panels",
        default=None,
        help="Comma-separated panel list (e.g. 'HR,TRho,Kipp,TRho_Profile').",
    )
    p_grd.add_argument(
        "--inlist",
        default=None,
        help="Optional &pgstar or &pgbinary namelist defining Grid<N>_*.",
    )
    p_grd.add_argument(
        "--grid-index",
        type=int,
        default=1,
        help="1-based Grid<N> index when reading --inlist (default 1).",
    )
    p_grd.add_argument(
        "--namelist",
        default=None,
        choices=("pgstar", "pgbinary"),
        help="Optional namelist group override ('pgstar' or 'pgbinary').",
    )
    p_grd.add_argument("--rows", type=int, default=None, help="Grid row count.")
    p_grd.add_argument(
        "--cols", type=int, default=None, help="Grid column count."
    )
    p_grd.add_argument(
        "--history", default=None, help="Path to star history.data."
    )
    p_grd.add_argument(
        "--mesa-history", default=None, help="Optional reference history.data."
    )
    p_grd.add_argument(
        "--profile", default=None, help="Path to star profileN.data."
    )
    p_grd.add_argument(
        "--profiles",
        nargs="*",
        default=None,
        help="Optional sequence of profileN.data files for Kipp/rti cells.",
    )
    p_grd.add_argument(
        "--mesa-profile", default=None, help="Optional reference profileN.data."
    )
    p_grd.add_argument(
        "--binary-history", default=None, help="Path to binary_history.data."
    )
    p_grd.add_argument(
        "--mesa-binary-history",
        default=None,
        help="Optional reference binary_history.data.",
    )
    p_grd.add_argument(
        "--star1-history", default=None, help="Optional Star 1 history.data."
    )
    p_grd.add_argument(
        "--star2-history", default=None, help="Optional Star 2 history.data."
    )
    p_grd.add_argument(
        "--star1-profile", default=None, help="Optional Star 1 profileN.data."
    )
    p_grd.add_argument(
        "--star2-profile", default=None, help="Optional Star 2 profileN.data."
    )
    p_grd.add_argument(
        "--title", default="", help="Optional grid figure title."
    )
    p_grd.add_argument(
        "--out",
        default="pgstar_grid.png",
        help="Output figure path (default 'pgstar_grid.png').",
    )

    p_rti = sub.add_parser(
        "rti",
        help="Plot Rayleigh-Taylor Instability (rti) evolution panel.",
    )
    p_rti.add_argument(
        "--history",
        default=None,
        help="Path to history.data with rti_type_*/mix_type_* columns.",
    )
    p_rti.add_argument(
        "--profiles",
        nargs="*",
        default=None,
        help="Optional sequence of profileN.data files.",
    )
    p_rti.add_argument(
        "--mesa-history",
        default=None,
        help="Optional MESA 26.4.1 reference history.data.",
    )
    p_rti.add_argument(
        "--xaxis",
        choices=("model_number", "star_age"),
        default="model_number",
        help="Horizontal axis variable (default 'model_number').",
    )
    p_rti.add_argument(
        "--age-units",
        choices=("yr", "Myr", "s"),
        default="yr",
        help="Units when --xaxis star_age (default 'yr').",
    )
    p_rti.add_argument(
        "--log-xaxis",
        action="store_true",
        help="Use log10(star_age) on horizontal axis.",
    )
    p_rti.add_argument(
        "--time-from-present",
        action="store_true",
        help="Measure age relative to final model.",
    )
    p_rti.add_argument(
        "--out",
        default="rti.png",
        help="Output figure path (default 'rti.png').",
    )

    p_cmd = sub.add_parser(
        "cmd",
        help="Plot photometric Color_magnitude<N> diagram from history.data.",
    )
    p_cmd.add_argument("history_path", help="Path to history.data.")
    p_cmd.add_argument(
        "--x1", default=None, help="Primary horizontal magnitude/BC column."
    )
    p_cmd.add_argument(
        "--x2", default=None, help="Subtracted horizontal column for color."
    )
    p_cmd.add_argument(
        "--y",
        default=None,
        help="Comma-separated vertical panels ('y1' or 'y1-y2').",
    )
    p_cmd.add_argument(
        "--inlist",
        default=None,
        help="Optional &pgstar namelist defining Color_magnitude<N>_*.",
    )
    p_cmd.add_argument(
        "--panel-index",
        type=int,
        default=1,
        help="1-based Color_magnitude<N> index (default 1).",
    )
    p_cmd.add_argument(
        "--mesa-history",
        default=None,
        help="Optional reference history.data overlay.",
    )
    p_cmd.add_argument(
        "--out",
        default="color_magnitude.png",
        help="Output figure path (default 'color_magnitude.png').",
    )

    p_txt = sub.add_parser(
        "text-summary",
        help="Render a Text_Summary<N> diagnostic table from history output.",
    )
    p_txt.add_argument(
        "history_path", help="Path to history.data or binary_history.data."
    )
    p_txt.add_argument(
        "--binary",
        action="store_true",
        help="Use pgbinary Text_Summary default layout.",
    )
    p_txt.add_argument(
        "--inlist",
        default=None,
        help="Optional &pgstar or &pgbinary namelist defining Text_Summary<N>.",
    )
    p_txt.add_argument(
        "--summary-index",
        type=int,
        default=1,
        help="1-based Text_Summary<N> index (default 1).",
    )
    p_txt.add_argument(
        "--mesa-history",
        default=None,
        help="Optional reference history.data for provenance label.",
    )
    p_txt.add_argument(
        "--title", default="", help="Optional summary panel title."
    )
    p_txt.add_argument(
        "--out",
        default="text_summary.png",
        help="Output figure path (default 'text_summary.png').",
    )

    p_w = sub.add_parser(
        "watch",
        help="Watch a live LOGS/ run directory and emit updated frames.",
    )
    p_w.add_argument(
        "logs_dir",
        help="Directory holding history.data (or LOGS/ / binary_history.data).",
    )
    p_w.add_argument(
        "--out-dir",
        default="live_frames",
        help="Output directory for live frames (default 'live_frames').",
    )
    p_w.add_argument(
        "--panels",
        default="HR,TRho",
        help="Comma-separated panel list when --inlist is omitted.",
    )
    p_w.add_argument(
        "--inlist",
        default=None,
        help="Optional &pgstar or &pgbinary namelist defining Grid<N>_*.",
    )
    p_w.add_argument(
        "--grid-index",
        type=int,
        default=1,
        help="1-based Grid<N> index when reading --inlist (default 1).",
    )
    p_w.add_argument(
        "--binary",
        action="store_true",
        help="Watch binary_history.data and LOGS1/LOGS2 outputs.",
    )
    p_w.add_argument(
        "--poll-interval",
        type=float,
        default=0.5,
        help="Polling interval in seconds (default 0.5).",
    )
    p_w.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on emitted frames before exiting.",
    )
    p_w.add_argument(
        "--max-wait",
        type=float,
        default=None,
        help="Optional wall-clock timeout in seconds.",
    )
    p_w.add_argument(
        "--prefix",
        default="frame_",
        help="Filename prefix for emitted frames (default 'frame_').",
    )
    p_w.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Raster resolution for live frames (default 150).",
    )
    p_w.add_argument("--title", default="", help="Optional figure title.")
    return parser
