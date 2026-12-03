# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for MESA 26.4.1 phase-tap overlay patching (#747, #961)."""

from __future__ import annotations

import difflib
import importlib.util
import os
import pathlib
import sys
from types import ModuleType

import pytest

from flexmesa.data import fetch
from flexmesa.testing import known_gaps_gate

REPO = pathlib.Path(__file__).resolve().parents[1]
STEPDUMPS = REPO / "benchmarks" / "fortran_mesa" / "stepdumps"


def _load(name: str, path: pathlib.Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ptp = _load("phase_tap_patch", STEPDUMPS / "phase_tap_patch.py")
rs = _load("run_stepdumps_phasetap", STEPDUMPS / "run_stepdumps.py")


def _build_synthetic_tree(root: pathlib.Path) -> None:
    """Create minimal synthetic Fortran fixtures matching every patch anchor."""
    files: dict[str, str] = {}
    for rel, edits in ptp.FILE_TARGETS:
        chunks = [f"! synthetic {rel}"]
        for idx, (anchor, _) in enumerate(edits):
            # Preserve surrounding structure without colliding with inner text.
            if idx > 0 and anchor in "\n".join(chunks):
                continue
            chunks.append(f"! anchor {idx}\n{anchor}")
        files[rel] = "\n\n".join(chunks) + "\n"
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def test_patch_tree_applies_cleanly_and_is_idempotent(
    tmp_path: pathlib.Path,
) -> None:
    _build_synthetic_tree(tmp_path)
    ptp.patch_tree(tmp_path)
    first = {
        rel: (tmp_path / rel).read_text(encoding="utf-8")
        for rel, _ in ptp.FILE_TARGETS
    }
    for rel, text in first.items():
        assert ptp.MARKER in text, f"missing marker in {rel}"
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.lstrip().startswith("!"):
                assert len(line) <= 132, (
                    f"{rel}:{lineno} exceeds 132-col Fortran limit"
                )
    ptp.patch_tree(tmp_path)
    second = {
        rel: (tmp_path / rel).read_text(encoding="utf-8")
        for rel, _ in ptp.FILE_TARGETS
    }
    assert first == second


def test_star_utils_procedures_are_output_only_and_openmp_guarded() -> None:
    assert "!$OMP CRITICAL(fm_phase_tap_lock)" in ptp.STAR_UTILS_PROCS
    assert "!$OMP END CRITICAL(fm_phase_tap_lock)" in ptp.STAR_UTILS_PROCS
    assert "if (fm_tap_inited .and. .not. fm_tap_enabled) return" in (
        ptp.STAR_UTILS_PROCS
    )
    assert "ieor(ishftc(h, 1)" in ptp.STAR_UTILS_PROCS


def test_apply_edits_raises_when_anchor_is_missing() -> None:
    with pytest.raises(ValueError, match="expected 1 match"):
        ptp.apply_edits("empty file\n", ptp.ADJUST_MESH_EDITS, "adjust_mesh")


def test_patch_tree_requires_all_overlay_targets(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="Missing overlay target"):
        ptp.patch_tree(tmp_path)


def test_all_file_edits_are_strictly_insert_only() -> None:
    for rel, edits in ptp.FILE_TARGETS:
        for old, new in edits:
            opcodes = difflib.SequenceMatcher(
                None, old.splitlines(), new.splitlines()
            ).get_opcodes()
            bad = [op for op in opcodes if op[0] not in ("equal", "insert")]
            assert not bad, f"{rel}: non-insertion edit detected: {bad}"


def test_patch_tree_unified_diff_has_no_deleted_lines(
    tmp_path: pathlib.Path,
) -> None:
    _build_synthetic_tree(tmp_path)
    before = {
        rel: (tmp_path / rel).read_text(encoding="utf-8")
        for rel, _ in ptp.FILE_TARGETS
    }
    ptp.patch_tree(tmp_path)
    for rel, orig in before.items():
        after = (tmp_path / rel).read_text(encoding="utf-8")
        diff = difflib.unified_diff(
            orig.splitlines(), after.splitlines(), lineterm=""
        )
        deleted = [
            ln for ln in diff if ln.startswith("-") and not ln.startswith("---")
        ]
        assert not deleted, f"{rel} removed or rewrote lines: {deleted}"

    explicit_dir = (
        os.environ.get("FLEXMESA_MESA_DIR", "").strip()
        or os.environ.get("MESA_DIR", "").strip()
    )
    if explicit_dir:
        mesa_root: pathlib.Path | None = pathlib.Path(explicit_dir)
    else:
        mesa_root = known_gaps_gate.require_mesa_test_inputs_dir()
    if mesa_root is not None:
        for rel, edits in ptp.FILE_TARGETS:
            target = mesa_root / rel
            if explicit_dir:
                assert target.is_file(), (
                    f"Missing configured upstream MESA target: {target}"
                )
            elif not known_gaps_gate.require_upstream_file(
                target, label=f"MESA Fortran overlay target {rel}"
            ):
                continue
            src = target.read_text(encoding="utf-8")
            patched = ptp.apply_edits(src, edits, rel)
            diff = difflib.unified_diff(
                src.splitlines(), patched.splitlines(), lineterm=""
            )
            deleted = [
                ln
                for ln in diff
                if ln.startswith("-") and not ln.startswith("---")
            ]
            assert not deleted, f"MESA {rel} removed or rewrote lines"


def test_split_merge_and_relax_edits_preserve_upstream_state() -> None:
    split_merge_joined = "\n".join(new for _, new in ptp.SPLIT_MERGE_EDITS)
    assert "old_J = 0d0" not in split_merge_joined
    assert "new_J = 0d0" not in split_merge_joined
    assert "tap_old_j" in split_merge_joined
    assert "tap_new_j" in split_merge_joined

    # Check ENTER vs early-return ordering directly in each routine's hunk.
    by_enter: dict[str, tuple[str, str]] = {}
    for old, new in ptp.RELAX_EDITS:
        for kind in ("tau_factor", "core", "mass_scale", "m_center", "z"):
            if f"fm_phase_tap_relax_enter(s, '{kind}')" in new:
                by_enter[kind] = (old, new)

    for kind in ("tau_factor", "core", "mass_scale", "m_center"):
        _, new = by_enter[kind]
        end_if_pos = new.index("end if\n         call fm_phase_tap_relax_enter")
        enter_pos = new.index(f"fm_phase_tap_relax_enter(s, '{kind}')")
        assert end_if_pos < enter_pos, (
            f"{kind} ENTER placed before no-op early return"
        )
        assert f"fm_phase_tap_relax_exit(s, '{kind}')" not in new

    _, z_new = by_enter["z"]
    z_noop = z_new.index("if (abs(new_z - z) <= 1d-6*z) return")
    z_enter = z_new.index("fm_phase_tap_relax_enter(s, 'z')")
    z_set = z_new.index("call set_z(s, new_z, 1, s% nz, ierr)")
    assert z_noop < z_enter < z_set

    # Verify Rust `relax_mass_comp.rs` keeps matching ENTER placement.
    rust_relax = (
        REPO / "crates" / "flexmesa-star" / "src" / "relax_mass_comp.rs"
    ).read_text(encoding="utf-8")
    for fn_name, kind, noop_ret in (
        ("fn do_relax_mass_scale", "mass_scale", "return Ok(());"),
        ("fn do_relax_core", "core", "return Ok(());"),
        ("fn do_relax_m_center", "m_center", "return Ok(());"),
        ("fn do_relax_tau_factor", "tau_factor", "return Ok(());"),
    ):
        start = rust_relax.index(fn_name)
        body = rust_relax[start : start + 800]
        noop_pos = body.index(noop_ret)
        enter_pos = body.index(
            f'crate::phase_tap::RelaxScope::enter("{kind}", model)'
        )
        assert noop_pos < enter_pos, (
            f"Rust {fn_name} enters '{kind}' before early return"
        )
    z_start = rust_relax.index("fn do_relax_z")
    z_body = rust_relax[z_start : z_start + 900]
    assert (
        z_body.index("return Ok(());")
        < z_body.index('crate::phase_tap::RelaxScope::enter("z", model)')
        < z_body.index("set_z(model, new_z")
    )


def test_patch_tree_upstream_respects_zero_skip_policy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FLEXMESA_MESA_DIR", raising=False)
    monkeypatch.delenv("MESA_DIR", raising=False)
    monkeypatch.setenv("FLEXMESA_REQUIRE_ZERO_SKIPS", "1")
    monkeypatch.setattr(
        fetch,
        "resolve_mesa_test_inputs_dir",
        lambda: tmp_path / "missing_mesa",
    )
    with pytest.raises(AssertionError, match="FLEXMESA_REQUIRE_ZERO_SKIPS=0"):
        test_patch_tree_unified_diff_has_no_deleted_lines(tmp_path)

    monkeypatch.setenv("FLEXMESA_REQUIRE_ZERO_SKIPS", "0")
    with pytest.warns(RuntimeWarning, match="NOT RUN"):
        test_patch_tree_unified_diff_has_no_deleted_lines(tmp_path)

    bad_dir = tmp_path / "explicit_missing"
    bad_dir.mkdir()
    monkeypatch.setenv("FLEXMESA_MESA_DIR", str(bad_dir))
    with pytest.raises(AssertionError, match="Missing configured upstream"):
        test_patch_tree_unified_diff_has_no_deleted_lines(tmp_path)


def test_reuse_overlay_requires_phase_tap_marker(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesa_dir = tmp_path / "mesa"
    mesa_dir.mkdir()
    scratch = tmp_path / "scratch"
    overlay = scratch / "mesa_overlay"
    lib_dir = overlay / "lib"
    lib_dir.mkdir(parents=True)
    libstar = lib_dir / "libstar.a"
    libstar.write_bytes(b"FLEXMESA_STEPDUMP_ONLY\n")

    with pytest.raises(SystemExit, match="FLEXMESA_PHASE_TAP"):
        rs.verify_reused_overlay(overlay, phase_taps=True)
    # Without phase taps, a non-tap reused overlay stays allowed.
    rs.verify_reused_overlay(overlay, phase_taps=False)

    monkeypatch.setattr(rs, "sdk_env", lambda _sdk, ovl: {"MESA_DIR": str(ovl)})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_stepdumps.py",
            "--mesa-dir",
            str(mesa_dir),
            "--mesasdk-root",
            str(tmp_path / "sdk"),
            "--scratch",
            str(scratch),
            "--out",
            str(tmp_path / "out"),
            "--reuse-overlay",
            "--phase-taps",
        ],
    )
    with pytest.raises(SystemExit, match="FLEXMESA_PHASE_TAP"):
        rs.main()

    libstar.write_bytes(b"FLEXMESA_PHASE_TAP\n")
    rs.verify_reused_overlay(overlay, phase_taps=True)
