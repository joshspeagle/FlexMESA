# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared SPYRES brand styling and figure layout helpers for doc figures.

Loads ``docs/assets/brand/spyres.mplstyle`` first so every documentation
figure preserves the warm light ground (``#FAF8F5``), brand ember/ink/semantic
palette, open top/right spines, and tight 300 dpi PNG output defined by
``scripts/docs/brand.py``, while layering serif/Computer Modern math typography
and inward lower/left ticks without clobbering brand colors or spine rules.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import figure, font_manager

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
BRAND_STYLE_PATH = _REPO_ROOT / "docs" / "assets" / "brand" / "spyres.mplstyle"
OUT_DIR = _REPO_ROOT / "docs" / "assets" / "figures"

PT_PER_INCH = 72.27
COLUMN_WIDTH = 242.26653 / PT_PER_INCH
TEXT_WIDTH = 513.11743 / PT_PER_INCH

# Semantic light-theme tokens matching docs/design/brand.md and tokens.css.
BG = "#FAF8F5"
SURFACE = "#F3EFE9"
RULE = "#E4DDD3"
INK = "#1A1B2E"
INK_2 = "#5A5C72"
BRAND = "#A24A0C"
CORE = "#C9651D"
COOL = "#3A5BA0"
TIP = "#0E7C86"
WARN = "#9A6200"
DANGER = "#B42318"
CAT: tuple[str, ...] = (
    "#A24A0C",
    "#3A5BA0",
    "#0E7C86",
    "#8F2E74",
    "#5E8A1C",
)


def register_latin_modern() -> None:
    """Register TeX Live Latin Modern Roman fonts with Matplotlib if present."""
    known = {entry.name for entry in font_manager.fontManager.ttflist}
    if known & {"CMU Serif", "Latin Modern Roman"}:
        return
    kpsewhich = shutil.which("kpsewhich")
    if kpsewhich is None:
        return
    for name in (
        "lmroman10-regular.otf",
        "lmroman10-italic.otf",
        "lmroman10-bold.otf",
        "lmroman10-bolditalic.otf",
    ):
        found = subprocess.run(
            [kpsewhich, name], capture_output=True, text=True, check=False
        ).stdout.strip()
        if found:
            font_manager.fontManager.addfont(found)


def configure_brand_style(*, legend_fontsize: float = 8.5) -> None:
    """Load ``spyres.mplstyle`` and layer serif typography cleanly."""
    plt.style.use(str(BRAND_STYLE_PATH))
    register_latin_modern()
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "CMU Serif",
                "Latin Modern Roman",
                "cmr10",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 10.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": legend_fontsize,
            "legend.title_fontsize": 10.0,
            "figure.titlesize": 12.0,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
        }
    )


def two_panel_fig(
    *, wspace: float = 0.36, height_ratio: float = 0.38
) -> tuple[figure.Figure, np.ndarray[Any, Any]]:
    """Create a two-panel text-width documentation figure."""
    fig, ax = plt.subplots(
        1, 2, figsize=(TEXT_WIDTH, height_ratio * TEXT_WIDTH)
    )
    fig.subplots_adjust(wspace=wspace)
    return fig, np.asarray(ax)


def save_fig(fig: figure.Figure, path: pathlib.Path) -> None:
    """Save ``fig`` using brand stylesheet defaults and close it."""
    fig.savefig(str(path))
    plt.close(fig)
