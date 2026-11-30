# SPDX-License-Identifier: GPL-3.0-or-later
"""Download, SHA-256-verify, and unpack ``data-v1`` physics and test bundles.

Can run either through the installed ``flexmesa data`` CLI or directly via
``python3 src/flexmesa/data/fetch.py`` in clean Rust-only CI jobs prior to
building ``flexmesa._rust``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import hashlib
import lzma
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
from collections.abc import Iterator, Sequence
from typing import IO, Any


@dataclasses.dataclass(frozen=True, slots=True)
class UpstreamReference:
    """Machine-readable provenance record for the pinned MESA release."""

    name: str
    version_number: str
    git_tag: str
    git_commit: str
    release_date: str
    zenodo_record: str
    zenodo_doi: str
    archive: str
    archive_md5: str
    sdk_version: str
    sdk_zenodo_record: str
    compiler: str
    math_backend: str

    def summary_line(self) -> str:
        """Return a concise single-line provenance summary."""
        short = self.git_commit[:7]
        return (
            f"{self.name} (tag {self.git_tag}, commit {short}, "
            f"DOI {self.zenodo_doi}, SDK {self.sdk_version}, "
            f"{self.compiler}, {self.math_backend})"
        )


@dataclasses.dataclass(frozen=True, slots=True)
class ReleaseBundle:
    """Metadata and checksum record for one ``data-v1`` release archive."""

    name: str
    archive: str
    kind: str
    target_relpath: str
    archive_sha256: str
    archive_size_bytes: int
    unpacked_sha256: str
    unpacked_size_bytes: int
    test_only: bool
    description: str
    sentinel_relpaths: tuple[str, ...] = ()
    bundle_root: str = "data"
    manifest_file: str = ""
    manifest_dir: str = ""
    on_demand: bool = False
    environment_variable: str = ""
    environment_relpath: str = ""
    source_doi: str = ""
    license: str = ""
    citation: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class EmbeddedIonizationAsset:
    """Provenance and grid metadata for embedded ``ion_tables_full.bin``."""

    name: str
    format: str
    crate_relpath: str
    manifest_relpath: str
    builder_script: str
    make_target: str
    source_dir: str
    source_tarball: str
    file_prefix: str
    z1_suffix: str
    z1_suffix_choices: tuple[str, ...]
    sha256: str
    size_bytes: int
    ion_version: int
    min_version: int
    num_tables: int
    num_vals: int
    num_log_qs: int
    log_q_min: float
    log_q_max: float
    del_log_q: float
    num_log_ts: int
    log_t_min: float
    log_t_max: float
    del_log_t: float
    value_scale: int
    description: str


RUNTIME_CACHE_SCHEMA_VERSION: int = 1
# Bundle kinds: one compressed file, or a tar archive, compressed with
# Zstandard (FlexMESA release archives) or xz (verbatim upstream archives
# such as the OP monochromatic opacity data on Zenodo).
SINGLE_FILE_KINDS: frozenset[str] = frozenset({"single_zst", "single_xz"})
TAR_KINDS: frozenset[str] = frozenset({"tar_zst", "tar_xz"})
_LEGACY_DATA_CACHE_ENTRIES: tuple[str, ...] = (
    "eos_4d_slices",
    "ionization_full.bin",
    "aesopus_section.bin",
)


def is_runtime_cache_disabled() -> bool:
    """Return ``True`` when ``FLEXMESA_DISABLE_RUNTIME_CACHE`` is enabled."""
    raw = os.environ.get("FLEXMESA_DISABLE_RUNTIME_CACHE", "")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _paths_overlap(a: pathlib.Path, b: pathlib.Path) -> bool:
    """Return ``True`` when resolved paths ``a`` and ``b`` equal or nest."""
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _resolve_cache_path_unconditional(
    explicit: str | pathlib.Path | None = None,
    *,
    data_dir: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the versioned ``v1`` runtime cache path even when disabled.

    Appends ``v{RUNTIME_CACHE_SCHEMA_VERSION}`` unless the target directory
    already ends with that version segment, and raises ``ValueError`` if the
    resolved cache path overlaps ``resolve_data_dir(data_dir)`` (`N1-11`).
    """
    ver = f"v{RUNTIME_CACHE_SCHEMA_VERSION}"
    if explicit is not None:
        base = pathlib.Path(explicit).expanduser()
    elif env_dir := os.environ.get("FLEXMESA_CACHE_DIR", "").strip():
        base = pathlib.Path(env_dir).expanduser()
    elif xdg := os.environ.get("XDG_CACHE_HOME", "").strip():
        base = pathlib.Path(xdg).expanduser() / "flexmesa" / "derived"
    else:
        base = pathlib.Path.home() / ".cache" / "flexmesa" / "derived"
    target = base if base.name == ver else base / ver
    c_root = target.resolve()
    d_root = resolve_data_dir(data_dir)
    if _paths_overlap(c_root, d_root):
        msg = (
            f"Runtime cache directory {c_root} overlaps physics data directory "
            f"{d_root}; set FLEXMESA_CACHE_DIR to a separate path."
        )
        raise ValueError(msg)
    return c_root


def resolve_cache_dir(
    explicit: str | pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Resolve the separate, versioned runtime derived-cache directory.

    Returns ``None`` when ``FLEXMESA_DISABLE_RUNTIME_CACHE`` is enabled, and
    raises ``ValueError`` if ``FLEXMESA_CACHE_DIR`` (or ``explicit``) overlaps
    ``resolve_data_dir()`` (`N1-11`).
    """
    if is_runtime_cache_disabled():
        return None
    return _resolve_cache_path_unconditional(explicit)


def resolve_data_dir(
    explicit: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the canonical FlexMESA physics table directory.

    Precedence:
    1. ``explicit`` argument if provided.
    2. ``$FLEXMESA_DATA_DIR`` if set and non-empty.
    3. ``$XDG_CACHE_HOME/flexmesa/data`` if ``XDG_CACHE_HOME`` is set.
    4. ``~/.cache/flexmesa/data``.

    Args:
        explicit: Optional directory override.

    Returns:
        Resolved ``pathlib.Path`` to the physics data directory.
    """
    if explicit is not None:
        return pathlib.Path(explicit).expanduser().resolve()
    if env_dir := os.environ.get("FLEXMESA_DATA_DIR", "").strip():
        return pathlib.Path(env_dir).expanduser().resolve()
    if xdg := os.environ.get("XDG_CACHE_HOME", "").strip():
        return (pathlib.Path(xdg).expanduser() / "flexmesa" / "data").resolve()
    return (pathlib.Path.home() / ".cache" / "flexmesa" / "data").resolve()


def _resolve_sibling_bundle_dir(
    explicit: str | pathlib.Path | None,
    env_var: str,
    subdir: str,
    data_dir: pathlib.Path | None,
) -> pathlib.Path:
    if explicit is not None:
        return pathlib.Path(explicit).expanduser().resolve()
    if raw := os.environ.get(env_var, "").strip():
        return pathlib.Path(raw).expanduser().resolve()
    base = data_dir if data_dir is not None else resolve_data_dir()
    return (base.parent / subdir).resolve()


def resolve_mesa_test_inputs_dir(
    explicit: str | pathlib.Path | None = None,
    data_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the extraction root for ``mesa-test-inputs-v2.tar.zst``."""
    return _resolve_sibling_bundle_dir(
        explicit, "MESA_DIR", "mesa_test_inputs", data_dir
    )


def resolve_mesa_histories_dir(
    explicit: str | pathlib.Path | None = None,
    data_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the extraction root for ``mesa-histories-v3.tar.zst``."""
    return _resolve_sibling_bundle_dir(
        explicit, "FLEXMESA_HISTORIES_DIR", "mesa_histories", data_dir
    )


def resolve_mesa_module_hex_dir(
    explicit: str | pathlib.Path | None = None,
    data_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the extraction root for ``mesa-module-hex-v1.tar.zst``."""
    return _resolve_sibling_bundle_dir(
        explicit, "FLEXMESA_MODULE_HEX_DIR", "mesa_module_hex", data_dir
    )


@functools.lru_cache(maxsize=4)
def _read_bundles_toml(resolved_path: pathlib.Path) -> dict[str, Any]:
    return tomllib.loads(resolved_path.read_text(encoding="utf-8"))


def load_upstream_reference(
    manifest_path: pathlib.Path | None = None,
) -> UpstreamReference:
    """Load ``[upstream_reference]`` metadata from ``bundles.toml``."""
    path = (
        manifest_path
        if manifest_path is not None
        else pathlib.Path(__file__).with_name("bundles.toml")
    ).resolve()
    raw = _read_bundles_toml(path)
    ref = raw["upstream_reference"]
    return UpstreamReference(
        name=str(ref["name"]),
        version_number=str(ref["version_number"]),
        git_tag=str(ref["git_tag"]),
        git_commit=str(ref["git_commit"]),
        release_date=str(ref["release_date"]),
        zenodo_record=str(ref["zenodo_record"]),
        zenodo_doi=str(ref["zenodo_doi"]),
        archive=str(ref["archive"]),
        archive_md5=str(ref["archive_md5"]),
        sdk_version=str(ref["sdk_version"]),
        sdk_zenodo_record=str(ref["sdk_zenodo_record"]),
        compiler=str(ref["compiler"]),
        math_backend=str(ref["math_backend"]),
    )


def load_bundles_manifest(
    manifest_path: pathlib.Path | None = None,
) -> tuple[str, str, tuple[ReleaseBundle, ...]]:
    """Parse ``bundles.toml`` into ``(repo, tag, bundles)``."""
    path = (
        manifest_path
        if manifest_path is not None
        else pathlib.Path(__file__).with_name("bundles.toml")
    ).resolve()
    raw = _read_bundles_toml(path)
    rel = raw["release"]
    repo = str(rel["repo"])
    tag = str(rel["tag"])
    items: list[ReleaseBundle] = []
    for entry in raw["bundles"]:
        sentinels = tuple(str(p) for p in entry.get("sentinel_relpaths", ()))
        test_only = bool(entry.get("test_only", False))
        default_root = "mesa_test_inputs" if test_only else "data"
        items.append(
            ReleaseBundle(
                name=str(entry["name"]),
                archive=str(entry["archive"]),
                kind=str(entry["kind"]),
                target_relpath=str(entry["target_relpath"]),
                archive_sha256=str(entry["archive_sha256"]).lower(),
                archive_size_bytes=int(entry["archive_size_bytes"]),
                unpacked_sha256=str(entry.get("unpacked_sha256", "")).lower(),
                unpacked_size_bytes=int(entry["unpacked_size_bytes"]),
                test_only=test_only,
                description=str(entry.get("description", "")),
                sentinel_relpaths=sentinels,
                bundle_root=str(entry.get("bundle_root", default_root)),
                manifest_file=str(entry.get("manifest_file", "")),
                manifest_dir=str(path.parent),
                on_demand=bool(entry.get("on_demand", False)),
                environment_variable=str(entry.get("environment_variable", "")),
                environment_relpath=str(entry.get("environment_relpath", "")),
                source_doi=str(entry.get("source_doi", "")),
                license=str(entry.get("license", "")),
                citation=str(entry.get("citation", "")),
            )
        )
    return repo, tag, tuple(items)


def load_embedded_ionization_asset(
    manifest_path: pathlib.Path | None = None,
) -> EmbeddedIonizationAsset:
    """Load ``[embedded_ionization]`` provenance from ``bundles.toml``."""
    path = (
        manifest_path
        if manifest_path is not None
        else pathlib.Path(__file__).with_name("bundles.toml")
    ).resolve()
    raw = _read_bundles_toml(path)
    ion = raw["embedded_ionization"]
    return EmbeddedIonizationAsset(
        name=str(ion["name"]),
        format=str(ion["format"]),
        crate_relpath=str(ion["crate_relpath"]),
        manifest_relpath=str(ion["manifest_relpath"]),
        builder_script=str(ion["builder_script"]),
        make_target=str(ion["make_target"]),
        source_dir=str(ion["source_dir"]),
        source_tarball=str(ion["source_tarball"]),
        file_prefix=str(ion["file_prefix"]),
        z1_suffix=str(ion["z1_suffix"]),
        z1_suffix_choices=tuple(str(s) for s in ion["z1_suffix_choices"]),
        sha256=str(ion["sha256"]).lower(),
        size_bytes=int(ion["size_bytes"]),
        ion_version=int(ion["ion_version"]),
        min_version=int(ion["min_version"]),
        num_tables=int(ion["num_tables"]),
        num_vals=int(ion["num_vals"]),
        num_log_qs=int(ion["num_log_qs"]),
        log_q_min=float(ion["log_q_min"]),
        log_q_max=float(ion["log_q_max"]),
        del_log_q=float(ion["del_log_q"]),
        num_log_ts=int(ion["num_log_ts"]),
        log_t_min=float(ion["log_t_min"]),
        log_t_max=float(ion["log_t_max"]),
        del_log_t=float(ion["del_log_t"]),
        value_scale=int(ion["value_scale"]),
        description=str(ion.get("description", "")),
    )


def resolve_mesa_astero_tracks_dir(
    data_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the unpacked ``mesa-astero-tracks-v1.tar.zst`` root (``#430``).

    Args:
        data_dir: Optional physics data directory; defaults to
            :func:`resolve_data_dir`.

    Returns:
        ``<data_dir>/mesa_astero_tracks``, holding
        ``astero/<case>/track_NNNN.data``.
    """
    base = data_dir if data_dir is not None else resolve_data_dir()
    return (base / "mesa_astero_tracks").resolve()


def _resolve_bundle_target_root(
    bundle: ReleaseBundle,
    data_root: pathlib.Path,
    test_root: pathlib.Path,
) -> pathlib.Path:
    if bundle.bundle_root == "mesa_test_inputs":
        return test_root
    if bundle.bundle_root == "mesa_histories":
        return resolve_mesa_histories_dir(data_dir=data_root)
    if bundle.bundle_root == "mesa_module_hex":
        return resolve_mesa_module_hex_dir(data_dir=data_root)
    return data_root


def bundle_environment(
    data_dir: str | pathlib.Path | None = None,
    manifest_path: pathlib.Path | None = None,
) -> dict[str, str]:
    """Environment variables that point upstream's data controls at bundles.

    Some upstream data is not shipped with MESA and is located through an
    environment variable read when the control is blank, such as
    ``$MESA_OP_MONO_DATA_PATH`` for ``op_mono_data_path``
    (``star/job/run_star_support.f90:407-417``). A bundle that declares
    ``environment_variable`` maps it to ``environment_relpath`` inside its
    install root once the bundle is installed.

    Args:
        data_dir: Physics data directory (defaults to
            :func:`resolve_data_dir`).
        manifest_path: Optional ``bundles.toml`` path.

    Returns:
        ``{variable: absolute path}`` for every installed bundle that
        declares an environment variable.
    """
    data_root = resolve_data_dir(data_dir)
    test_root = resolve_mesa_test_inputs_dir(data_dir=data_root)
    out: dict[str, str] = {}
    for b in load_bundles_manifest(manifest_path)[2]:
        if not b.environment_variable:
            continue
        root = _resolve_bundle_target_root(b, data_root, test_root)
        if is_bundle_ready(root, b):
            out[b.environment_variable] = str(root / b.environment_relpath)
    return out


def select_bundles(
    bundles: Sequence[ReleaseBundle],
    *,
    include_test_inputs: bool = False,
    names: Sequence[str] | None = None,
) -> tuple[ReleaseBundle, ...]:
    """Choose the bundles an operation acts on.

    Args:
        bundles: Every declared bundle.
        include_test_inputs: Include ``test_only`` bundles. Ignored when
            ``names`` is given.
        names: Explicit bundle names. Only these are selected, whether or
            not they are ``test_only`` or ``on_demand``.

    Returns:
        The selected bundles in declaration order. Without ``names``,
        ``on_demand`` bundles are never selected.

    Raises:
        ValueError: If a name in ``names`` is not a declared bundle.
    """
    if names:
        known = {b.name for b in bundles}
        unknown = sorted(set(names) - known)
        if unknown:
            raise ValueError(
                f"Unknown bundle name(s) {', '.join(unknown)}; "
                f"declared bundles: {', '.join(sorted(known))}"
            )
        return tuple(b for b in bundles if b.name in set(names))
    return tuple(
        b
        for b in bundles
        if not b.on_demand and (include_test_inputs or not b.test_only)
    )


def _sha256_file(path: pathlib.Path) -> str:
    """Compute the lowercase 64-character SHA-256 hex digest of ``path``."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _collect_manifest_relpaths(
    manifest_relpath: str,
    manifest_dir: pathlib.Path | None = None,
) -> tuple[bool, list[tuple[str, int, str]]]:
    """Parse ``(sha256, size_bytes, relpath)`` entries from a bundle TSV."""
    base_dir = (
        manifest_dir
        if manifest_dir is not None
        else pathlib.Path(__file__).with_name("bundles.toml").parent
    )
    mpath = base_dir / manifest_relpath
    if not mpath.is_file():
        return False, []
    entries: list[tuple[str, int, str]] = []
    for raw in mpath.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            return False, []
        entries.append((parts[0].lower(), int(parts[1]), parts[2]))
    return True, entries


def _verify_per_file_manifest(
    root: pathlib.Path,
    manifest_relpath: str,
    manifest_dir: pathlib.Path | None = None,
) -> bool:
    """Verify every unpacked file listed in ``manifest_relpath`` (`N1-10`)."""
    parsed_ok, entries = _collect_manifest_relpaths(
        manifest_relpath, manifest_dir
    )
    if not parsed_ok:
        return False
    for exp_sha, exp_sz, rel in entries:
        fpath = root / rel
        if not fpath.is_file():
            return False
        if fpath.stat().st_size != exp_sz:
            return False
        if _sha256_file(fpath) != exp_sha:
            return False
    return True


def _load_valid_safetensors_relpaths(
    root: pathlib.Path, manifest_dir: pathlib.Path
) -> set[str]:
    """Return relative paths of valid Wave 0 ``.safetensors`` under ``root``."""
    allowed: set[str] = set()
    st_toml = manifest_dir / "manifest.toml"
    if not st_toml.is_file():
        return allowed
    raw = tomllib.loads(st_toml.read_text(encoding="utf-8"))
    for entry in raw.get("tables", ()):
        fname = str(entry.get("filename", ""))
        exp_sha = str(entry.get("sha256", "")).lower()
        exp_sz = int(entry.get("size_bytes", -1))
        fp = root / fname
        if (
            fname
            and fp.is_file()
            and fp.stat().st_size == exp_sz
            and _sha256_file(fp) == exp_sha
        ):
            allowed.add(pathlib.PurePosixPath(fname).as_posix())
    return allowed


def _find_unexpected_entries(
    root: pathlib.Path,
    expected_relpaths: set[str],
) -> list[str]:
    """Scan ``root`` for any files or legacy cache folders outside manifests."""
    unexpected: list[str] = []
    if not root.exists():
        return unexpected
    for legacy in _LEGACY_DATA_CACHE_ENTRIES:
        if (root / legacy).exists():
            unexpected.append(legacy)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        p_dir = pathlib.Path(dirpath)
        rel_dir = p_dir.relative_to(root)
        # Do not double-report inside already flagged legacy folders
        if rel_dir.parts and rel_dir.parts[0] in _LEGACY_DATA_CACHE_ENTRIES:
            dirnames[:] = []
            continue
        for fname in filenames:
            rel_posix = (rel_dir / fname).as_posix()
            if rel_posix not in expected_relpaths:
                unexpected.append(rel_posix)
    return unexpected


def clean_runtime_cache(
    *,
    cache_dir: str | pathlib.Path | None = None,
    data_dir: str | pathlib.Path | None = None,
    purge_legacy_in_data: bool = False,
    quiet: bool = False,
) -> list[pathlib.Path]:
    """Remove versioned runtime caches and optional legacy data-dir caches."""
    removed: list[pathlib.Path] = []
    c_root = _resolve_cache_path_unconditional(cache_dir, data_dir=data_dir)
    if c_root.exists():
        if c_root.is_dir():
            shutil.rmtree(c_root)
        else:
            c_root.unlink()
        removed.append(c_root)
        if not quiet:
            print(f"[flexmesa-data] removed runtime cache: {c_root}")

    if purge_legacy_in_data:
        d_root = resolve_data_dir(data_dir)
        for name in _LEGACY_DATA_CACHE_ENTRIES:
            target = d_root / name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
                removed.append(target)
                if not quiet:
                    print(f"[flexmesa-data] removed legacy cache: {target}")
    return removed


@contextlib.contextmanager
def _open_zstd_reader(path: pathlib.Path) -> Iterator[IO[bytes]]:
    """Open a streaming binary reader for a ``.zst`` archive."""
    try:
        from compression import zstd as std_zstd

        with std_zstd.open(path, "rb") as reader:
            yield reader
        return
    except ImportError:
        pass

    try:
        import zstandard

        with path.open("rb") as fh:
            dctx = zstandard.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                yield reader
        return
    except ImportError:
        pass

    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        msg = (
            "Neither stdlib 'compression.zstd' (Python >=3.14), 'zstandard', "
            "nor the 'zstd' CLI is available to decompress .zst bundles."
        )
        raise RuntimeError(msg)
    proc = subprocess.Popen(
        [zstd_bin, "-dc", str(path)],
        stdout=subprocess.PIPE,
    )
    completed = False
    try:
        assert proc.stdout is not None
        yield proc.stdout
        proc.stdout.close()
        completed = True
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"zstd decompression exited with status {rc}")
    finally:
        if not completed:
            if proc.stdout is not None:
                proc.stdout.close()
            proc.wait()


@contextlib.contextmanager
def _open_decompressed(path: pathlib.Path, kind: str) -> Iterator[IO[bytes]]:
    """Open a streaming reader of the decompressed bytes of an archive.

    Args:
        path: Archive on disk.
        kind: Bundle kind; ``*_zst`` archives are Zstandard and ``*_xz``
            archives are xz.

    Raises:
        ValueError: If ``kind`` is not a known bundle kind.
    """
    if kind in {"single_zst", "tar_zst"}:
        with _open_zstd_reader(path) as reader:
            yield reader
    elif kind in {"single_xz", "tar_xz"}:
        with lzma.open(path, "rb") as reader:
            yield reader
    else:
        raise ValueError(f"Unsupported bundle kind: {kind!r}")


def _stamp_path(root: pathlib.Path, bundle: ReleaseBundle) -> pathlib.Path:
    short = bundle.archive_sha256[:16]
    return root / ".stamps" / f"{bundle.name}.{short}.ready"


def is_bundle_ready(root: pathlib.Path, bundle: ReleaseBundle) -> bool:
    """Return ``True`` when ``bundle`` is already unpacked and stamped."""
    if not _stamp_path(root, bundle).is_file():
        return False
    if not all((root / rel).exists() for rel in bundle.sentinel_relpaths):
        return False
    target = root / bundle.target_relpath
    if bundle.kind in SINGLE_FILE_KINDS:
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
    :func:`select_bundles`) and the scan for unexpected files is skipped,
    since the other bundles' files share the directory. Without it, files
    of an installed ``on_demand`` bundle are expected, not reported.
    """
    data_root = resolve_data_dir(dest)
    test_root = resolve_mesa_test_inputs_dir(mesa_test_dest, data_dir=data_root)
    _, _, bundles = load_bundles_manifest(manifest_path)
    manifest_dir = (
        manifest_path.parent
        if manifest_path is not None
        else pathlib.Path(__file__).with_name("bundles.toml").parent
    )
    if not quiet:
        try:
            ref = load_upstream_reference(manifest_path)
            print(
                f"[flexmesa-data] reference: {ref.summary_line()}",
                flush=True,
            )
        except (KeyError, OSError):
            pass
    all_ok = True
    expected_by_root: dict[pathlib.Path, set[str]] = {}
    selected = select_bundles(
        bundles, include_test_inputs=include_test_inputs, names=names
    )
    for b in bundles:
        if b.on_demand and b not in selected:
            od_root = _resolve_bundle_target_root(b, data_root, test_root)
            od_allowed = expected_by_root.setdefault(od_root, set())
            od_allowed.add(
                _stamp_path(od_root, b).relative_to(od_root).as_posix()
            )
            od_ok, od_entries = _collect_manifest_relpaths(
                b.manifest_file, pathlib.Path(b.manifest_dir or manifest_dir)
            )
            if od_ok:
                od_allowed.update(rel for _, _, rel in od_entries)
    for b in selected:
        root = _resolve_bundle_target_root(b, data_root, test_root)
        allowed = expected_by_root.setdefault(root, set())
        stamp_rel = _stamp_path(root, b).relative_to(root).as_posix()
        allowed.add(stamp_rel)
        ok = is_bundle_ready(root, b)
        if ok and b.kind in SINGLE_FILE_KINDS and b.unpacked_sha256:
            ok = _sha256_file(root / b.target_relpath) == b.unpacked_sha256
        if b.manifest_file:
            mdir = (
                pathlib.Path(b.manifest_dir) if b.manifest_dir else manifest_dir
            )
            parsed_ok, entries = _collect_manifest_relpaths(
                b.manifest_file, mdir
            )
            if parsed_ok:
                allowed.update(rel for _, _, rel in entries)
            if ok:
                ok = _verify_per_file_manifest(root, b.manifest_file, mdir)
        elif b.kind in SINGLE_FILE_KINDS:
            allowed.add(pathlib.PurePosixPath(b.target_relpath).as_posix())
        if not quiet:
            status = "VERIFIED" if ok else "FAILED"
            print(f"[flexmesa-data] {b.name:18s} {status} ({root})", flush=True)
        all_ok = all_ok and ok

    if data_root in expected_by_root:
        expected_by_root[data_root].update(
            _load_valid_safetensors_relpaths(data_root, manifest_dir)
        )
    for root, allowed in sorted(expected_by_root.items()):
        if names:
            break
        extra = _find_unexpected_entries(root, allowed)
        if extra:
            all_ok = False
            if not quiet:
                sample = ", ".join(extra[:5])
                more = f" (+{len(extra) - 5} more)" if len(extra) > 5 else ""
                print(
                    f"[flexmesa-data] UNEXPECTED files in {root}: "
                    f"{sample}{more}",
                    flush=True,
                )
    return all_ok


def _download_archive(url: str, dst: pathlib.Path, expected_size: int) -> None:
    """Stream ``url`` to ``dst`` with optional ``GITHUB_TOKEN`` header."""
    headers = {"User-Agent": "FlexMESA-Data-Fetch/1.0"}
    token = (
        os.environ.get("GITHUB_TOKEN", "").strip()
        or os.environ.get("GH_TOKEN", "").strip()
    )
    if token and "github.com/" in url:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(f".part.{os.getpid()}")
    try:
        with (
            urllib.request.urlopen(req, timeout=120) as resp,
            tmp.open("wb") as out,
        ):
            while chunk := resp.read(4 * 1024 * 1024):
                out.write(chunk)
        actual_size = tmp.stat().st_size
        if expected_size > 0 and actual_size != expected_size:
            raise ValueError(
                f"Downloaded size mismatch for {dst.name}: "
                f"expected {expected_size} B, got {actual_size} B"
            )
        tmp.replace(dst)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _install_archive(
    archive_path: pathlib.Path,
    dest_root: pathlib.Path,
    bundle: ReleaseBundle,
) -> None:
    """Verify ``archive_path`` SHA-256 and unpack it into ``dest_root``."""
    actual_arc_sha = _sha256_file(archive_path)
    if actual_arc_sha != bundle.archive_sha256:
        raise ValueError(
            f"Archive SHA-256 mismatch for {bundle.archive}: "
            f"expected {bundle.archive_sha256}, got {actual_arc_sha}"
        )

    dest_root.mkdir(parents=True, exist_ok=True)
    if bundle.kind in SINGLE_FILE_KINDS:
        out_path = dest_root / bundle.target_relpath
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_suffix(f".tmp.{os.getpid()}")
        h_raw = hashlib.sha256()
        raw_sz = 0
        try:
            with (
                _open_decompressed(archive_path, bundle.kind) as zin,
                tmp_out.open("wb") as fout,
            ):
                while chunk := zin.read(8 * 1024 * 1024):
                    h_raw.update(chunk)
                    raw_sz += len(chunk)
                    fout.write(chunk)
            if raw_sz != bundle.unpacked_size_bytes:
                raise ValueError(
                    f"Unpacked size mismatch for {out_path.name}: "
                    f"expected {bundle.unpacked_size_bytes}, got {raw_sz}"
                )
            if (
                bundle.unpacked_sha256
                and h_raw.hexdigest() != bundle.unpacked_sha256
            ):
                raise ValueError(
                    f"Unpacked SHA-256 mismatch for {out_path.name}: "
                    f"expected {bundle.unpacked_sha256}, "
                    f"got {h_raw.hexdigest()}"
                )
            tmp_out.replace(out_path)
        except BaseException:
            if tmp_out.exists():
                tmp_out.unlink()
            raise
    elif bundle.kind in TAR_KINDS:
        extracted_bytes = 0
        with _open_decompressed(archive_path, bundle.kind) as zin:
            with tarfile.open(fileobj=zin, mode="r|") as tf:
                for member in tf:
                    if member.isfile():
                        extracted_bytes += member.size
                    tf.extract(member, path=dest_root, filter="data")
        if (
            bundle.unpacked_size_bytes > 0
            and extracted_bytes != bundle.unpacked_size_bytes
        ):
            raise ValueError(
                f"Unpacked byte sum mismatch for {bundle.archive}: "
                f"expected {bundle.unpacked_size_bytes}, got {extracted_bytes}"
            )
    else:
        raise ValueError(f"Unsupported bundle kind: {bundle.kind!r}")

    stamp = _stamp_path(dest_root, bundle)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(f"{bundle.archive_sha256}\n", encoding="utf-8")


def fetch_bundles(
    *,
    dest: str | pathlib.Path | None = None,
    include_test_inputs: bool = False,
    mesa_test_dest: str | pathlib.Path | None = None,
    source_dir: str | pathlib.Path | None = None,
    base_url: str | None = None,
    quiet: bool = False,
    names: Sequence[str] | None = None,
) -> pathlib.Path:
    """Ensure all required ``data-v1`` bundles are verified and unpacked.

    Args:
        dest: Physics table destination directory (defaults to
            ``resolve_data_dir()``).
        include_test_inputs: Also fetch MESA 26.4.1 test-input, history, and
            module-hex verification bundles.
        mesa_test_dest: Destination directory for ``mesa_test_inputs``.
        source_dir: Optional local directory containing pre-downloaded
            archives (``.zst``, or ``.xz`` for verbatim upstream archives) for
            offline/staging installation.
        base_url: Optional override for the GitHub Release download base URL.
        quiet: Suppress progress lines when ``True``.
        names: Explicit bundle names to fetch instead of the default
            selection. This is the only way to fetch an ``on_demand``
            bundle (see :func:`select_bundles`).

    Returns:
        Resolved physics data directory ``pathlib.Path``.
    """
    data_root = resolve_data_dir(dest)
    test_root = resolve_mesa_test_inputs_dir(mesa_test_dest, data_dir=data_root)
    repo, tag, bundles = load_bundles_manifest()
    release_base = (
        base_url.rstrip("/")
        if base_url
        else os.environ.get(
            "FLEXMESA_DATA_URL",
            f"https://github.com/{repo}/releases/download/{tag}",
        ).rstrip("/")
    )
    local_src = (
        pathlib.Path(source_dir).expanduser().resolve()
        if source_dir is not None
        else None
    )

    if not quiet:
        try:
            ref = load_upstream_reference()
            print(
                f"[flexmesa-data] reference: {ref.summary_line()}",
                flush=True,
            )
        except (KeyError, OSError):
            pass

    for bundle in select_bundles(
        bundles, include_test_inputs=include_test_inputs, names=names
    ):
        target_root = _resolve_bundle_target_root(bundle, data_root, test_root)
        if is_bundle_ready(target_root, bundle):
            if not quiet:
                print(
                    f"[flexmesa-data] {bundle.name}: ready ({target_root})",
                    flush=True,
                )
            continue

        if local_src is not None and (local_src / bundle.archive).is_file():
            arc_path = local_src / bundle.archive
            remove_after = False
            if not quiet:
                print(
                    f"[flexmesa-data] {bundle.name}: unpacking from "
                    f"local archive {arc_path.name} ...",
                    flush=True,
                )
        else:
            url = f"{release_base}/{bundle.archive}"
            dl_dir = target_root / ".downloads"
            arc_path = dl_dir / bundle.archive
            remove_after = True
            mb = bundle.archive_size_bytes / 1.0e6
            if not quiet:
                print(
                    f"[flexmesa-data] {bundle.name}: downloading "
                    f"{bundle.archive} ({mb:.1f} MB) ...",
                    flush=True,
                )
            _download_archive(url, arc_path, bundle.archive_size_bytes)

        _install_archive(arc_path, target_root, bundle)
        if remove_after and arc_path.exists():
            arc_path.unlink()
        if not quiet:
            print(
                f"[flexmesa-data] {bundle.name}: verified & unpacked",
                flush=True,
            )

    return data_root


def _add_dir_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--dest",
        "--data-dir",
        dest="dest",
        type=pathlib.Path,
        default=None,
        help=(
            "Physics data directory "
            "($FLEXMESA_DATA_DIR or ~/.cache/flexmesa/data)."
        ),
    )
    p.add_argument(
        "--mesa-test-dest",
        type=pathlib.Path,
        default=None,
        help="Upstream MESA test inputs directory.",
    )


def build_parser(
    prog: str = "flexmesa data",
) -> argparse.ArgumentParser:
    """Construct the ``argparse.ArgumentParser`` for ``flexmesa data``."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Manage SHA-256-verified FlexMESA physics & test bundles.",
    )
    sub = parser.add_subparsers(dest="subcommand")

    p_fetch = sub.add_parser(
        "fetch",
        help="Download, SHA-256-verify, and unpack data-v1 bundles.",
    )
    _add_dir_args(p_fetch)
    p_fetch.add_argument(
        "--include-test-inputs",
        action="store_true",
        help=(
            "Also fetch and unpack MESA 26.4.1 test-input, history, and "
            "module-hex bundles."
        ),
    )
    p_fetch.add_argument(
        "--bundle",
        action="append",
        dest="bundle",
        metavar="NAME",
        default=None,
        help=(
            "Fetch only this bundle (repeatable), including opt-in "
            "on-demand bundles such as mesa_replay. Replaces the default "
            "selection."
        ),
    )
    p_fetch.add_argument(
        "--source-dir",
        type=pathlib.Path,
        default=None,
        help="Optional local directory containing release archives.",
    )
    p_fetch.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress messages.",
    )

    p_status = sub.add_parser(
        "status",
        help="Report installation status of all data-v1 bundles.",
    )
    _add_dir_args(p_status)

    p_verify = sub.add_parser(
        "verify",
        help="Verify stamps, sentinel files, byte sizes, and unpacked SHA-256.",
    )
    _add_dir_args(p_verify)
    p_verify.add_argument(
        "--include-test-inputs",
        action="store_true",
        help="Also verify MESA 26.4.1 test-input, history, and hex bundles.",
    )
    p_verify.add_argument(
        "--bundle",
        action="append",
        dest="bundle",
        metavar="NAME",
        default=None,
        help=(
            "Verify only this bundle (repeatable), including opt-in "
            "on-demand bundles such as mesa_replay."
        ),
    )
    p_verify.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-bundle verification lines.",
    )

    p_path = sub.add_parser(
        "path",
        help="Print the resolved physics data (or --test-inputs) directory.",
    )
    _add_dir_args(p_path)
    p_path.add_argument(
        "--test-inputs",
        action="store_true",
        help="Print the resolved MESA test inputs directory instead.",
    )

    p_clean = sub.add_parser(
        "clean-cache",
        help="Remove runtime derived caches and optional legacy data caches.",
    )
    _add_dir_args(p_clean)
    p_clean.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=None,
        help="Runtime derived-cache root to remove ($FLEXMESA_CACHE_DIR/v1).",
    )
    p_clean.add_argument(
        "--purge-legacy-in-data",
        action="store_true",
        help=(
            "Also remove legacy eos_4d_slices/, ionization_full.bin, and "
            "aesopus_section.bin inside FLEXMESA_DATA_DIR."
        ),
    )
    p_clean.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress removal lines.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python -m flexmesa.data``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "bundle", None):
        try:
            select_bundles(load_bundles_manifest()[2], names=args.bundle)
        except ValueError as exc:
            parser.error(str(exc))
    if args.subcommand == "fetch":
        fetch_bundles(
            dest=args.dest,
            include_test_inputs=bool(args.include_test_inputs),
            mesa_test_dest=args.mesa_test_dest,
            source_dir=args.source_dir,
            quiet=bool(args.quiet),
            names=args.bundle,
        )
        return 0
    if args.subcommand == "status":
        data_root = resolve_data_dir(args.dest)
        test_root = resolve_mesa_test_inputs_dir(
            args.mesa_test_dest, data_dir=data_root
        )
        _, tag, bundles = load_bundles_manifest()
        try:
            ref = load_upstream_reference()
            print(f"Upstream ref:    {ref.summary_line()}")
        except (KeyError, OSError):
            pass
        print(f"Release tag:     {tag}")
        print(f"Data directory:  {data_root}")
        c_root = resolve_cache_dir()
        print(
            f"Cache directory: {c_root if c_root is not None else '(disabled)'}"
        )
        print(f"Test inputs dir: {test_root}")
        print(
            f"Histories dir:   {resolve_mesa_histories_dir(data_dir=data_root)}"
        )
        print(
            f"Module hex dir:  "
            f"{resolve_mesa_module_hex_dir(data_dir=data_root)}"
        )
        for b in bundles:
            root = _resolve_bundle_target_root(b, data_root, test_root)
            ready = is_bundle_ready(root, b)
            if b.on_demand:
                state = "PRESENT" if ready else "ABSENT"
                kind_tag = (
                    f" [optional, on demand: "
                    f"flexmesa data fetch --bundle {b.name}]"
                )
            else:
                state = "READY" if ready else "MISSING"
                kind_tag = " [test-only]" if b.test_only else ""
            print(f"  - {b.name:18s} {state:8s} ({b.archive}){kind_tag}")
        return 0
    if args.subcommand == "verify":
        ok = verify_bundles(
            dest=args.dest,
            include_test_inputs=bool(args.include_test_inputs),
            mesa_test_dest=args.mesa_test_dest,
            quiet=bool(args.quiet),
            names=args.bundle,
        )
        return 0 if ok else 1
    if args.subcommand == "path":
        data_root = resolve_data_dir(args.dest)
        if args.test_inputs:
            print(
                resolve_mesa_test_inputs_dir(
                    args.mesa_test_dest, data_dir=data_root
                )
            )
        else:
            print(data_root)
        return 0
    if args.subcommand == "clean-cache":
        clean_runtime_cache(
            cache_dir=args.cache_dir,
            data_dir=args.dest,
            purge_legacy_in_data=bool(args.purge_legacy_in_data),
            quiet=bool(args.quiet),
        )
        return 0
    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
