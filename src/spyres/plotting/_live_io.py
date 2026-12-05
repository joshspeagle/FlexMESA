# SPDX-License-Identifier: GPL-3.0-or-later
"""Internal log-discovery, progress inspection, and atomic save helpers."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re
import shutil
import tempfile

import matplotlib.figure as mpl_figure

from spyres.testing.compare import history_types

_PROFILE_FILE_RE = re.compile(r"^profile(\d+)\.data$")


@dataclasses.dataclass(frozen=True)
class _DiscoveredLogs:
    """Resolved history and profile files discovered under a run directory."""

    history_path: pathlib.Path | None
    binary_history_path: pathlib.Path | None
    star1_history_path: pathlib.Path | None
    star2_history_path: pathlib.Path | None
    profile_paths: tuple[pathlib.Path, ...]
    star1_profile_paths: tuple[pathlib.Path, ...]
    star2_profile_paths: tuple[pathlib.Path, ...]


def _sorted_profiles(directory: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """Return ``profileN.data`` files in ``directory`` ordered by ``N``."""
    if not directory.is_dir():
        return ()
    found: list[tuple[int, pathlib.Path]] = []
    for entry in directory.iterdir():
        if not entry.is_file():
            continue
        m = _PROFILE_FILE_RE.match(entry.name)
        if m:
            found.append((int(m.group(1)), entry))
    found.sort(key=lambda item: item[0])
    return tuple(path for _, path in found)


def _discover_log_paths(
    logs_dir: pathlib.Path, *, is_binary: bool
) -> _DiscoveredLogs:
    """Locate ``history.data``, ``binary_history.data``, and profiles."""
    bin_hist: pathlib.Path | None = None
    for cand in (
        logs_dir / "binary_history.data",
        logs_dir.parent / "binary_history.data",
    ):
        if cand.is_file():
            bin_hist = cand
            break

    star_hist: pathlib.Path | None = None
    star_log_dir = logs_dir
    if not is_binary:
        if (logs_dir / "history.data").is_file():
            star_hist = logs_dir / "history.data"
            star_log_dir = logs_dir
        elif (logs_dir / "LOGS" / "history.data").is_file():
            star_hist = logs_dir / "LOGS" / "history.data"
            star_log_dir = logs_dir / "LOGS"

    s1_dir = logs_dir / "LOGS1"
    s2_dir = logs_dir / "LOGS2"
    s1_hist = (
        s1_dir / "history.data" if (s1_dir / "history.data").is_file() else None
    )
    s2_hist = (
        s2_dir / "history.data" if (s2_dir / "history.data").is_file() else None
    )

    return _DiscoveredLogs(
        history_path=star_hist,
        binary_history_path=bin_hist if is_binary else None,
        star1_history_path=s1_hist,
        star2_history_path=s2_hist,
        profile_paths=_sorted_profiles(star_log_dir) if not is_binary else (),
        star1_profile_paths=_sorted_profiles(s1_dir),
        star2_profile_paths=_sorted_profiles(s2_dir),
    )


def _inspect_history_progress(path: pathlib.Path) -> tuple[int, int]:
    """Return ``(num_rows, latest_model_number)`` for a MESA history file."""
    if not path.is_file() or path.stat().st_size == 0:
        return 0, 0
    try:
        tbl = history_types.load_history_file(path)
    except (OSError, ValueError):
        return 0, 0
    if tbl.num_rows <= 0:
        return 0, 0
    if "model_number" in tbl.columns:
        latest_m = round(float(tbl.columns["model_number"][-1]))
    else:
        latest_m = tbl.num_rows
    return tbl.num_rows, latest_m


def _atomic_save_figure(
    fig: mpl_figure.Figure,
    target_path: pathlib.Path,
    latest_path: pathlib.Path | None,
    *,
    dpi: int,
) -> None:
    """Save ``fig`` atomically via temporary file + ``os.replace``."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = target_path.suffix or ".png"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.stem}_",
        suffix=suffix,
    )
    os.close(fd)
    tmp_path = pathlib.Path(tmp_name)
    try:
        fig.savefig(tmp_path, dpi=dpi, bbox_inches="tight")
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    if latest_path is not None:
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        fd2, tmp_latest_name = tempfile.mkstemp(
            dir=str(latest_path.parent),
            prefix=f".{latest_path.stem}_",
            suffix=latest_path.suffix or suffix,
        )
        os.close(fd2)
        tmp_latest = pathlib.Path(tmp_latest_name)
        try:
            shutil.copyfile(target_path, tmp_latest)
            os.replace(tmp_latest, latest_path)
        except Exception:
            if tmp_latest.exists():
                tmp_latest.unlink()
            raise


def _logs_signature(
    logs_dir: pathlib.Path, *, is_binary: bool
) -> tuple[int, int, str, int]:
    """Compute a lightweight progress signature for ``watch_logs`` polling."""
    logs = _discover_log_paths(logs_dir, is_binary=is_binary)
    primary = logs.binary_history_path if is_binary else logs.history_path
    num_rows, latest_m = (
        _inspect_history_progress(primary) if primary is not None else (0, 0)
    )
    prof_name = ""
    prof_mtime = 0
    cand_profs = logs.profile_paths or logs.star1_profile_paths
    if cand_profs:
        newest = cand_profs[-1]
        prof_name = newest.name
        try:
            prof_mtime = newest.stat().st_mtime_ns
        except OSError:
            prof_mtime = 0
    return num_rows, latest_m, prof_name, prof_mtime
