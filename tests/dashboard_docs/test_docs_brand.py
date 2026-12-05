# SPDX-License-Identifier: GPL-3.0-or-later
"""Verification suite for SPYRES brand assets, CSS tokens, and design doc."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import os
import pathlib
import re
import sys
import xml.etree.ElementTree as ET
from typing import Any

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.style as mstyle
import numpy as np
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BRAND_SCRIPT = _REPO_ROOT / "scripts" / "docs" / "brand.py"


def _load_brand_module() -> Any:
    spec = importlib.util.spec_from_file_location("spyres_brand", _BRAND_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_brand_check_passes_offline_without_writes() -> None:
    """``scripts/docs/brand.py --check`` passes with zero local MESA logs."""
    brand = _load_brand_module()
    assert brand.main(["--check"]) == 0


def test_brand_check_detects_missing_or_stale_asset(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``check_all()`` fails when a generated asset is missing or stale."""
    brand = _load_brand_module()
    fake_brand_dir = tmp_path / "assets" / "brand"
    fake_fonts_dir = fake_brand_dir / "fonts"
    fake_fonts_dir.mkdir(parents=True)
    for item in (brand.FONTS_DIR).iterdir():
        (fake_fonts_dir / item.name).write_bytes(item.read_bytes())

    fake_brand_md = tmp_path / "design" / "brand.md"
    fake_brand_md.parent.mkdir(parents=True)
    fake_brand_md.write_text(
        brand.BRAND_MD.read_text(encoding="utf-8"), encoding="utf-8"
    )
    fake_css = tmp_path / "stylesheets" / "spyres.css"
    fake_css.parent.mkdir(parents=True)
    fake_css.write_text(
        brand.CSS_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )

    monkeypatch.setattr(brand, "BRAND_DIR", fake_brand_dir)
    monkeypatch.setattr(brand, "FONTS_DIR", fake_fonts_dir)
    monkeypatch.setattr(brand, "BRAND_MD", fake_brand_md)
    monkeypatch.setattr(brand, "CSS_PATH", fake_css)

    assert brand.write_all()
    assert brand.check_all() == []

    # Mutate one generated SVG and ensure --check flags it as stale.
    stale_target = fake_brand_dir / "mark-full-light.svg"
    stale_target.write_text("<svg/>", encoding="utf-8")
    issues = brand.check_all()
    assert any("mark-full-light.svg" in msg for msg in issues)


def test_all_brand_svgs_are_valid_xml_with_unique_clip_ids() -> None:
    """All 15 exported SVG files parse cleanly with unique clipPath IDs."""
    brand = _load_brand_module()
    expected = [
        "favicon.svg",
        "wordmark-light.svg",
        "wordmark-dark.svg",
        "lockup-light.svg",
        "lockup-dark.svg",
        "lockup-large-light.svg",
        "lockup-large-dark.svg",
        "mark-tile-light.svg",
        "mark-tile-dark.svg",
        *(
            f"mark-{cut}-{theme}.svg"
            for cut in ("full", "mid", "tiny")
            for theme in ("light", "dark")
        ),
    ]
    seen_clip_ids: set[str] = set()
    svg_ns = "{http://www.w3.org/2000/svg}"
    for name in expected:
        path = brand.BRAND_DIR / name
        assert path.is_file(), f"Missing brand SVG: {name}"
        root = ET.fromstring(path.read_text(encoding="utf-8"))
        assert root.tag == f"{svg_ns}svg"
        vb = root.attrib.get("viewBox", "").split()
        assert len(vb) == 4
        assert float(vb[2]) > 0.0 and float(vb[3]) > 0.0
        circles = root.findall(f".//{svg_ns}circle")
        paths = root.findall(f".//{svg_ns}path")
        assert circles or paths
        for clip in root.findall(f".//{svg_ns}clipPath"):
            cid = clip.attrib["id"]
            assert cid not in seen_clip_ids, f"Duplicate clipPath id {cid!r}"
            seen_clip_ids.add(cid)


def test_color_tokens_meet_wcag_aa_and_ramps_are_monotonic() -> None:
    """Tokens satisfy WCAG contrast bounds and sequential ramps are ordered."""
    brand = _load_brand_module()
    assert brand.check_contrasts() == []

    # Check luminance monotonicity for sequential ramp in both themes.
    light_lums = [brand._lum(c) for c in brand.RAMP_MAP["seq"].light]
    dark_lums = [brand._lum(c) for c in brand.RAMP_MAP["seq"].dark]
    assert light_lums == sorted(light_lums, reverse=True)
    assert dark_lums == sorted(dark_lums)


def test_wordmark_y_kerning_has_clear_balanced_spacing() -> None:
    """Polished kerning around `y` avoids overlaps and keeps letter order."""
    brand = _load_brand_module()
    _, metrics = brand.build_wordmark_elements(
        dark=False, clip_id="test-clip-p"
    )
    horiz_left = metrics.y_top_left_bead_left_x - metrics.p_shell_right_x
    assert horiz_left > 0.0, f"1D p->y projection overlaps: {horiz_left:.2f}"
    assert metrics.min_clearance_py > 5.0, (
        f"2D p->y ring clearance too tight: {metrics.min_clearance_py:.2f}"
    )
    assert metrics.min_clearance_yr > 1.5, (
        f"2D y->r serif clearance too tight: {metrics.min_clearance_yr:.2f}"
    )

    order = ["s", "p", "y", "r", "e", "s5"]
    left_edges = [metrics.glyph_x_ranges[k][0] for k in order]
    assert left_edges == sorted(left_edges)
    assert len(set(left_edges)) == len(order)


def test_embedded_mesa_track_provenance_and_optional_history_match() -> None:
    """Embedded 1M_pre_ms_to_wd samples match cut counts and MESA provenance."""
    brand = _load_brand_module()
    assert brand.MESA_TRACK_PROVENANCE["mesa_version"] == "26.4.1"
    assert brand.MESA_TRACK_PROVENANCE["case"] == "star/1M_pre_ms_to_wd"

    expected_sizes = {
        "ms_7": 7,
        "gb_3": 3,
        "gb_4": 4,
        "gb_6": 6,
        "gb_8": 8,
        "wd_8": 8,
    }
    for key, count in expected_sizes.items():
        pts = brand.TRACK_SAMPLES[key]
        assert len(pts) == count

    gb_lums = [lum for _, lum in brand.TRACK_SAMPLES["gb_6"]]
    wd_lums = [lum for _, lum in brand.TRACK_SAMPLES["wd_8"]]
    assert gb_lums == sorted(gb_lums)
    assert wd_lums == sorted(wd_lums, reverse=True)
    assert all(lt > 4.0 for lt, _ in brand.TRACK_SAMPLES["wd_8"])

    # Verify against raw MESA 26.4.1 histories when available locally.
    hist_env = os.environ.get("SPYRES_HISTORIES_DIR")
    if not hist_env:
        return
    case_dir = pathlib.Path(hist_env) / "runs" / "star" / "1M_pre_ms_to_wd"
    if not case_dir.is_dir():
        return

    def _read_stage(stage: str) -> Any:
        fpath = case_dir / stage / "history.data"
        prefix = hashlib.sha256(fpath.read_bytes()).hexdigest()[:16]
        expected_meta = brand.MESA_TRACK_PROVENANCE["stages"][stage]
        assert prefix == expected_meta["history_sha256_prefix"]
        cols = fpath.read_text(encoding="utf-8").splitlines()[5].split()
        arr = np.atleast_1d(np.genfromtxt(fpath, skip_header=6, names=cols))
        assert len(arr) == expected_meta["rows"]
        return arr

    ms = _read_stage("LOGS_to_end_core_h_burn")
    he = _read_stage("LOGS_to_end_core_he_burn")
    agb = _read_stage("LOGS_to_end_agb")
    wd = _read_stage("LOGS_to_wd")

    gb = np.concatenate([he[["log_Teff", "log_L"]], agb[["log_Teff", "log_L"]]])
    gb = gb[np.argsort(gb["log_L"])]
    wd_cool = wd[np.argsort(-wd["log_L"])]
    wd_cool = wd_cool[wd_cool["log_Teff"] > 4.0]

    def _pick(arr: Any, n: int) -> list[tuple[float, float]]:
        idx = np.linspace(0, len(arr) - 1, n).round().astype(int)
        return [
            (float(arr["log_Teff"][i]), float(arr["log_L"][i])) for i in idx
        ]

    checks = [
        ("ms_7", _pick(ms, 7)),
        ("gb_3", _pick(gb, 3)),
        ("gb_4", _pick(gb, 4)),
        ("gb_6", _pick(gb, 6)),
        ("gb_8", _pick(gb, 8)),
        ("wd_8", _pick(wd_cool, 8)),
    ]
    for key, live_pts in checks:
        for (elt, ell), (llt, lll) in zip(
            brand.TRACK_SAMPLES[key], live_pts, strict=True
        ):
            assert abs(elt - llt) < 1e-5
            assert abs(ell - lll) < 1e-5


def test_css_tokens_self_hosted_fonts_and_brand_doc_hygiene() -> None:
    """CSS vars resolve to tokens.css, fonts stay local, and brand.md passes."""
    brand = _load_brand_module()
    assert brand.check_fonts() == []

    tokens_text = (brand.BRAND_DIR / "tokens.css").read_text(encoding="utf-8")
    css_text = brand.CSS_PATH.read_text(encoding="utf-8")
    fonts_css = (brand.FONTS_DIR / "fonts.css").read_text(encoding="utf-8")

    # Zero external CDN links in brand CSS assets and vendored KaTeX CSS.
    katex_dir = brand.DOCS_DIR / "assets" / "vendor" / "katex"
    katex_css = (katex_dir / "katex.min.css").read_text(encoding="utf-8")
    for blob in (tokens_text, css_text, fonts_css, katex_css):
        assert "http://" not in blob and "https://" not in blob

    # Verify vendored KaTeX .woff2 font URLs resolve locally.
    for url in re.findall(r"url\(([^)]+\.woff2)\)", katex_css):
        target = katex_dir / url.strip("'\"")
        assert target.is_file(), f"Missing KaTeX font in katex.min.css: {url}"

    # Zero CDN URLs inside mkdocs.yml extra_css / extra_javascript sections.
    mkdocs_lines = (
        (_REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8").splitlines()
    )
    for section in ("extra_css:", "extra_javascript:"):
        assert section in mkdocs_lines, f"Missing {section} in mkdocs.yml"
        idx = mkdocs_lines.index(section) + 1
        entries: list[str] = []
        while idx < len(mkdocs_lines):
            ln = mkdocs_lines[idx]
            stripped = ln.strip()
            if ln and not ln[0].isspace():
                break
            if stripped.startswith("- "):
                entries.append(stripped[2:].strip().strip("'\""))
            idx += 1
        assert entries, f"Empty {section} list in mkdocs.yml"
        for entry in entries:
            assert "http://" not in entry and "https://" not in entry
            assert (brand.DOCS_DIR / entry).is_file(), (
                f"Missing {section} asset under docs/: {entry}"
            )

    # Every var(--s-*) referenced in spyres.css must be defined in tokens.css
    # (or inside spyres.css itself, e.g. --s-measure).
    defined = set(
        re.findall(r"(--s-[a-z0-9-]+)\s*:", tokens_text + "\n" + css_text)
    )
    referenced = set(re.findall(r"var\((--s-[a-z0-9-]+)\)", css_text))
    missing = sorted(referenced - defined)
    assert not missing, f"Undefined CSS vars in spyres.css: {missing}"

    # Verify font URLs in fonts.css resolve to local files.
    for url in re.findall(r"url\(([^)]+)\)", fonts_css):
        target = brand.FONTS_DIR / url.strip("'\"")
        assert target.is_file(), f"Missing font referenced in fonts.css: {url}"

    # Basic hygiene check matching tests/dashboard_docs/test_docs_snippets.py.
    md_text = brand.BRAND_MD.read_text(encoding="utf-8")
    assert (
        "Stellar Physics in pYthon and\nRust for Evolution Simulations"
        in (md_text)
        or "Stellar Physics in pYthon and Rust for Evolution Simulations"
        in md_text
    )
    assert "\u2014" not in md_text
    for bad in (
        "/" + "home/",
        "/" + "mnt/d/",
        "/" + "tmp/",
        "." + "venvs/",
        "file" + "://",
    ):
        assert bad not in md_text


def test_matplotlib_style_parses_cleanly_without_hash_truncation() -> None:
    """``spyres.mplstyle`` loads via Matplotlib with zero stderr errors."""
    brand = _load_brand_module()
    style_path = brand.BRAND_DIR / "spyres.mplstyle"
    assert style_path.is_file()

    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        rc = dict(
            mpl.rc_params_from_file(str(style_path), use_default_template=False)
        )
    assert buf.getvalue() == "", (
        f"Matplotlib style load warnings:\n{buf.getvalue()}"
    )

    expected = {
        "figure.facecolor": "bg",
        "axes.facecolor": "bg",
        "savefig.facecolor": "bg",
        "text.color": "ink",
        "axes.labelcolor": "ink",
        "axes.edgecolor": "ink-2",
        "xtick.color": "ink-2",
        "ytick.color": "ink-2",
        "grid.color": "rule",
    }
    for rc_key, token_name in expected.items():
        want = brand.TOKEN_MAP[token_name].light.upper()
        assert rc_key in rc, f"Missing {rc_key} in parsed spyres.mplstyle"
        assert str(rc[rc_key]).upper() == want

    with mstyle.context(str(style_path)):
        bg_hex = mcolors.to_hex(mpl.rcParams["figure.facecolor"]).upper()
        assert bg_hex == brand.TOKEN_MAP["bg"].light.upper()
