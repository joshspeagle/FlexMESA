# SPDX-License-Identifier: GPL-3.0-or-later
"""Bundle integrity verification and runtime derived-cache cleanup."""

from __future__ import annotations

import pathlib
import shutil
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spyres.data import _archive, fetch
elif __package__:
    from spyres.data import _archive, fetch
else:
    _data_dir = str(pathlib.Path(__file__).resolve().parent)
    if _data_dir not in sys.path:
        sys.path.insert(0, _data_dir)
    import _archive
    import fetch


def clean_runtime_cache(
    *,
    cache_dir: str | pathlib.Path | None = None,
    data_dir: str | pathlib.Path | None = None,
    purge_legacy_in_data: bool = False,
    quiet: bool = False,
) -> list[pathlib.Path]:
    """Remove versioned runtime caches and optional legacy data-dir caches."""
    removed: list[pathlib.Path] = []
    c_root = fetch._resolve_cache_path_unconditional(
        cache_dir, data_dir=data_dir
    )
    if c_root.exists():
        if c_root.is_dir():
            shutil.rmtree(c_root)
        else:
            c_root.unlink()
        removed.append(c_root)
        if not quiet:
            print(f"[spyres-data] removed runtime cache: {c_root}")

    if purge_legacy_in_data:
        d_root = fetch.resolve_data_dir(data_dir)
        for name in _archive._LEGACY_DATA_CACHE_ENTRIES:
            target = d_root / name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
                removed.append(target)
                if not quiet:
                    print(f"[spyres-data] removed legacy cache: {target}")
    return removed


def is_bundle_ready(root: pathlib.Path, bundle: fetch.ReleaseBundle) -> bool:
    """Return ``True`` when ``bundle`` is already unpacked and stamped."""
    if not _archive._stamp_path(root, bundle).is_file():
        return False
    if not all((root / rel).exists() for rel in bundle.sentinel_relpaths):
        return False
    target = root / bundle.target_relpath
    if bundle.kind in _archive.SINGLE_FILE_KINDS:
        return (
            target.is_file()
            and target.stat().st_size == bundle.unpacked_size_bytes
        )
    return target.is_dir()


def verify_bundles(
    *,
    dest: str | pathlib.Path | None = None,
    include_test_inputs: bool = False,
    mesa_test_dest: str | pathlib.Path | None = None,
    manifest_path: pathlib.Path | None = None,
    quiet: bool = False,
    names: Sequence[str] | None = None,
) -> bool:
    """Verify unpacked ``data-v1`` bundles and per-file SHA-256 manifests.

    With ``names``, only those bundles are verified (see
    :func:`spyres.data.fetch.select_bundles`) and the scan for unexpected files
    is skipped, since the other bundles' files share the directory. Without it,
    files of an installed ``on_demand`` bundle are expected, not reported.
    """
    data_root = fetch.resolve_data_dir(dest)
    test_root = fetch.resolve_mesa_test_inputs_dir(
        mesa_test_dest, data_dir=data_root
    )
    _, _, bundles = fetch.load_bundles_manifest(manifest_path)
    manifest_dir = (
        manifest_path.parent
        if manifest_path is not None
        else pathlib.Path(__file__).with_name("bundles.toml").parent
    )
    if not quiet:
        try:
            ref = fetch.load_upstream_reference(manifest_path)
            print(
                f"[spyres-data] reference: {ref.summary_line()}",
                flush=True,
            )
        except (KeyError, OSError):
            pass
    all_ok = True
    expected_by_root: dict[pathlib.Path, set[str]] = {}
    selected = fetch.select_bundles(
        bundles, include_test_inputs=include_test_inputs, names=names
    )
    for b in bundles:
        if b.on_demand and b not in selected:
            od_root = fetch._resolve_bundle_target_root(b, data_root, test_root)
            od_allowed = expected_by_root.setdefault(od_root, set())
            od_allowed.add(
                _archive._stamp_path(od_root, b).relative_to(od_root).as_posix()
            )
            od_ok, od_entries = _archive._collect_manifest_relpaths(
                b.manifest_file, pathlib.Path(b.manifest_dir or manifest_dir)
            )
            if od_ok:
                od_allowed.update(rel for _, _, rel in od_entries)
    for b in selected:
        root = fetch._resolve_bundle_target_root(b, data_root, test_root)
        allowed = expected_by_root.setdefault(root, set())
        stamp_rel = _archive._stamp_path(root, b).relative_to(root).as_posix()
        allowed.add(stamp_rel)
        ok = is_bundle_ready(root, b)
        if ok and b.kind in _archive.SINGLE_FILE_KINDS and b.unpacked_sha256:
            ok = (
                _archive._sha256_file(root / b.target_relpath)
                == b.unpacked_sha256
            )
        if b.manifest_file:
            mdir = (
                pathlib.Path(b.manifest_dir) if b.manifest_dir else manifest_dir
            )
            parsed_ok, entries = _archive._collect_manifest_relpaths(
                b.manifest_file, mdir
            )
            if parsed_ok:
                allowed.update(rel for _, _, rel in entries)
            if ok:
                ok = _archive._verify_per_file_manifest(
                    root, b.manifest_file, mdir
                )
        elif b.kind in _archive.SINGLE_FILE_KINDS:
            allowed.add(pathlib.PurePosixPath(b.target_relpath).as_posix())
        if not quiet:
            status = "VERIFIED" if ok else "FAILED"
            print(f"[spyres-data] {b.name:18s} {status} ({root})", flush=True)
        all_ok = all_ok and ok

    if data_root in expected_by_root:
        expected_by_root[data_root].update(
            _archive._load_valid_safetensors_relpaths(data_root, manifest_dir)
        )
    for root, allowed in sorted(expected_by_root.items()):
        if names:
            break
        extra = _archive._find_unexpected_entries(root, allowed)
        if extra:
            all_ok = False
            if not quiet:
                sample = ", ".join(extra[:5])
                more = f" (+{len(extra) - 5} more)" if len(extra) > 5 else ""
                print(
                    f"[spyres-data] UNEXPECTED files in {root}: {sample}{more}",
                    flush=True,
                )
    return all_ok
