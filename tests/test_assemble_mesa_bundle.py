# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for MESA 26.4.1 full bundle assembly and gap-capture helpers."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys
import tarfile
import tomllib
import types
from typing import Any

import pytest

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSEMBLE_SCRIPT = (
    REPO_ROOT / "scripts" / "mesa_reference" / "assemble_mesa_bundle.py"
)
CAPTURE_SCRIPT = (
    REPO_ROOT / "scripts" / "mesa_reference" / "capture_gap_cases.py"
)
HELPER_SH = REPO_ROOT / "scripts" / "mesa_reference" / "stage_logs_helper.sh"

FULL_STAR_COLS = [
    "model_number",
    "num_zones",
    "star_age",
    "log_dt",
    "star_mass",
    "log_LH",
    "log_LHe",
    "log_L",
    "log_Teff",
    "log_R",
    "log_g",
    "log_center_T",
    "log_center_Rho",
    "center_h1",
    "center_he4",
    "center_c12",
    "extra_col_17",
]
FULL_BIN_COLS = [
    "model_number",
    "age",
    "period_days",
    "binary_separation",
    "star_1_mass",
    "star_2_mass",
    "jdot",
    "num_tries",
]


def _load_mod(name: str, path: pathlib.Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


asm = _load_mod("assemble_mesa_bundle", ASSEMBLE_SCRIPT)
cap = _load_mod("capture_gap_cases", CAPTURE_SCRIPT)


def _mesa_history_text(
    models: list[int],
    cols: list[str] = FULL_STAR_COLS,
    *,
    date: str = "20261116",
    scale: float = 1.0,
) -> str:
    h_idx = " ".join(f"{i:>10d}" for i in range(1, 5))
    h_key = " ".join(
        f"{k:>10s}" for k in ("version_number", "compiler", "build", "date")
    )
    h_val = " ".join(
        f"{v:>10s}"
        for v in ('"r26.4.1"', '"gfortran"', '"15.2.0"', f'"{date}"')
    )
    c_idx = " ".join(f"{i:>10d}" for i in range(1, len(cols) + 1))
    c_nam = " ".join(f"{n:>10s}" for n in cols)
    rows: list[str] = []
    for m in models:
        vals: list[str] = []
        for cname in cols:
            if cname == "model_number":
                vals.append(f"{m:>10d}")
            elif cname == "num_zones":
                vals.append(f"{150:>10d}")
            elif cname == "num_tries":
                vals.append(f"{1:>10d}")
            else:
                vals.append(f"{(m * 0.1 * scale):>10.4f}")
        rows.append(" ".join(vals))
    return "\n".join([h_idx, h_key, h_val, "", c_idx, c_nam, *rows]) + "\n"


def _write_mini_repo(root: pathlib.Path) -> pathlib.Path:
    """Create a synthetic repo covering single, multi-stage, binary, astero."""
    harness = root / "benchmarks" / "history_harness"
    harness.mkdir(parents=True)
    refs = harness / "reference_histories"
    (root / "scripts" / "data").mkdir(parents=True)
    # Symlink or copy real build_mesa_histories.py into mini repo.
    src_bmh = REPO_ROOT / "scripts" / "data" / "build_mesa_histories.py"
    (root / "scripts" / "data" / "build_mesa_histories.py").write_text(
        src_bmh.read_text(encoding="utf-8"), encoding="utf-8"
    )

    manifest_txt = """[metadata]
mesa_release = "26.4.1"

[[cases]]
suite = "star"
case = "1.3M_ms_high_Z"
reference_status = "mesa_26_4_1"
reference_path = "runs/star/1.3M_ms_high_Z/LOGS/history.data"
required_termination = "log_L_upper_limit"

[[cases]]
suite = "star"
case = "ns_h"
reference_status = "mesa_26_4_1"
reference_path = "runs/star/ns_h/LOGS/history.data"
required_termination = "max_model_number"

[[cases]]
suite = "star"
case = "rsp_check_2nd_crossing"
reference_status = "mesa_26_4_1"
reference_path = "runs/star/rsp_check_2nd_crossing/7B_2nd_crossing.data"
required_termination = "other_rsp_build_model"
[cases.artifact]
file = "7B_2nd_crossing.data"

[[cases]]
suite = "binary"
case = "double_bh"
reference_status = "mesa_26_4_1"
reference_path = "runs/binary/double_bh/binary_history.data"
required_termination = "max_model_number"

[[cases]]
suite = "astero"
case = "example_astero"
reference_status = "mesa_26_4_1"
reference_path = "runs/astero/example_astero/LOGS/history.data"
track_reference_dir = "astero/example_astero"
required_termination = "xtra1"

[[cases]]
suite = "astero"
case = "fast_from_file"
reference_status = "mesa_26_4_1"
reference_path = "runs/astero/fast_from_file/LOGS/history.data"
track_reference_dir = "astero/fast_from_file"
required_termination = "limit_num_chi2_too_big"
"""
    (harness / "case_manifest.toml").write_text(manifest_txt, encoding="utf-8")

    testhub = {
        "cases": {
            "star/1.3M_ms_high_Z": {
                "complete": True,
                "inlists": [{"block": 1, "inlist": "inlist_high_Z_header"}],
            },
            "star/ns_h": {
                "complete": True,
                "inlists": [
                    {"block": 1, "inlist": "inlist_add_he_layer_header"},
                    {"block": 2, "inlist": "inlist_to_steady_h_burn_header"},
                ],
            },
            "star/rsp_check_2nd_crossing": {
                "complete": True,
                "inlists": [{"block": 1, "inlist": "inlist_rsp_check"}],
            },
            "binary/double_bh": {
                "complete": True,
                "inlists": [{"block": 1, "inlist": "inlist_project"}],
            },
            "astero/example_astero": {
                "complete": True,
                "inlists": [{"block": 1, "inlist": "inlist_example_astero"}],
            },
            "astero/fast_from_file": {
                "complete": True,
                "inlists": [
                    {"block": 1, "inlist": "inlist_fast_from_file"},
                    {"block": 2, "inlist": "inlist_fast_from_file"},
                ],
            },
        }
    }
    (harness / "mesa_testhub_26_4_1.json").write_text(
        json.dumps(testhub, indent=2), encoding="utf-8"
    )
    stage_steps = {
        "cases": {
            "star/1.3M_ms_high_Z": {"stage_steps": [10]},
            "star/ns_h": {"stage_steps": [5, 12]},
            "star/rsp_check_2nd_crossing": {"stage_steps": [0]},
            "binary/double_bh": {"stage_steps": [20]},
            "astero/example_astero": {"stage_steps": [10]},
            "astero/fast_from_file": {"stage_steps": [10, 15]},
        }
    }
    (harness / "mesa_stage_steps.json").write_text(
        json.dumps(stage_steps, indent=2), encoding="utf-8"
    )

    for suite, case in (
        ("star", "1.3M_ms_high_Z"),
        ("star", "ns_h"),
        ("star", "rsp_check_2nd_crossing"),
        ("binary", "double_bh"),
        ("astero", "example_astero"),
        ("astero", "fast_from_file"),
    ):
        tp = refs / suite / f"{case}.testhub.yml"
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(f"    - inlist: inlist_{case}\n", encoding="utf-8")

    return root


def _write_mini_runs(
    runs_root: pathlib.Path,
    cap_root: pathlib.Path,
    *,
    with_gap_captures: bool = True,
) -> None:
    """Populate synthetic v3 runs and optional gap captures."""
    cases: dict[tuple[str, str], dict[str, Any]] = {
        ("star", "1.3M_ms_high_Z"): {
            "history_files": ["LOGS/history.data"],
            "steps": 10,
            "termination_code": "log_L_upper_limit",
            "models": [1, 10],
        },
        ("star", "ns_h"): {
            "history_files": ["LOGS/history.data"],
            "steps": 12,
            "termination_code": "max_model_number",
            "models": [1, 12],
        },
        ("star", "rsp_check_2nd_crossing"): {
            "history_files": [],
            "steps": 0,
            "termination_code": "done",
            "models": [],
        },
        ("binary", "double_bh"): {
            "history_files": [
                "LOGS1/history.data",
                "LOGS2/history.data",
                "binary_history.data",
            ],
            "steps": 20,
            "termination_code": "max_model_number",
            "models": [5, 20],
            "omp_num_threads": 2,
        },
        ("astero", "example_astero"): {
            "history_files": ["LOGS/history.data"],
            "steps": 10,
            "termination_code": "xtra1",
            "models": [1, 10],
        },
        ("astero", "fast_from_file"): {
            "history_files": ["LOGS/history.data"],
            "steps": 15,
            "termination_code": "limit_num_chi2_too_big",
            "models": [1, 15],
        },
    }

    for idx, ((suite, case), info) in enumerate(cases.items(), 1):
        cdir = runs_root / suite / case
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "inlist").write_text("&star_job\n/\n", encoding="utf-8")
        (cdir / "rn").write_text(
            "#!/usr/bin/env bash\ndo_one\n", encoding="utf-8"
        )
        (cdir / "out.txt").write_text(
            "running in $MESA_DIR or "
            + "/ho"
            + "me/builder/mesa-26.04.1/star\n",
            encoding="utf-8",
        )
        (cdir / "mk.log").write_text("ok\n", encoding="utf-8")
        case_payload: dict[str, Any] = {
            "suite": suite,
            "case": case,
            "order_in_suite": idx,
            "status": "ok",
            "termination_code": info["termination_code"],
            "steps": info["steps"],
            "retries": 0,
            "wall_minutes": 0.5,
            "history_files": info["history_files"],
            "produced_mods": [],
        }
        if "omp_num_threads" in info:
            case_payload["omp_num_threads"] = info["omp_num_threads"]
        (cdir / "case_result.json").write_text(
            json.dumps(case_payload, indent=2),
            encoding="utf-8",
        )
        for hrel in info["history_files"]:
            hp = cdir / hrel
            hp.parent.mkdir(parents=True, exist_ok=True)
            cols = (
                FULL_BIN_COLS
                if hrel == "binary_history.data"
                else FULL_STAR_COLS
            )
            hp.write_text(
                _mesa_history_text(info["models"], cols=cols), encoding="utf-8"
            )
        if case == "rsp_check_2nd_crossing":
            (cdir / "7B_2nd_crossing.data").write_text(
                "0.5 1.0\n", encoding="utf-8"
            )

    if with_gap_captures:
        # Capture for star/ns_h: 2 stages in stage_logs/.
        ns_cap = cap_root / "star" / "ns_h"
        for part_i, (pname, mods) in enumerate(
            [
                ("part_01_inlist_add_he_layer_header", [1, 5]),
                ("part_02_inlist_to_steady_h_burn_header", [1, 12]),
            ],
            1,
        ):
            pdir = ns_cap / "stage_logs" / pname
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "history.data").write_text(
                _mesa_history_text(mods, date="20261202"), encoding="utf-8"
            )
            assert part_i >= 1
        (ns_cap / "capture_meta.json").write_text(
            json.dumps(
                {
                    "omp_num_threads": 2,
                    "capture_mode": "stage_logs",
                    "command": "run_mesa_case_26_4_1.sh star ns_h",
                }
            ),
            encoding="utf-8",
        )

        # Capture for astero/fast_from_file: 2 full tracks in history_tap/.
        ast_cap = cap_root / "astero" / "fast_from_file" / "history_tap"
        ast_cap.mkdir(parents=True, exist_ok=True)
        (ast_cap / "track_0001.data").write_text(
            _mesa_history_text([1, 10], date="20261202", scale=2.0),
            encoding="utf-8",
        )
        (ast_cap / "track_0002.data").write_text(
            _mesa_history_text([1, 15], date="20261202"), encoding="utf-8"
        )
        (
            cap_root / "astero" / "fast_from_file" / "capture_meta.json"
        ).write_text(
            json.dumps(
                {
                    "omp_num_threads": 2,
                    "capture_mode": "history_tap",
                    "command": "run_mesa_case_26_4_1.sh astero fast_from_file",
                }
            ),
            encoding="utf-8",
        )


def test_assemble_complete_bundle_writes_valid_archive_manifest_and_toml(
    tmp_path: pathlib.Path,
) -> None:
    """Complete bundle assembly packs parts, tracks, provenance, and TOML."""
    from flexmesa.data.fetch import _open_zstd_reader

    repo = _write_mini_repo(tmp_path / "repo")
    runs_root = tmp_path / "runs"
    cap_root = tmp_path / "captures"
    _write_mini_runs(runs_root, cap_root, with_gap_captures=True)

    out_dir = tmp_path / "dist"
    manifest_out = tmp_path / "mesa_histories.sha256.tsv"
    draft_toml = tmp_path / "bundles_v4.draft.toml"
    bundles_toml = tmp_path / "bundles.toml"
    bundles_toml.write_text(
        '[[bundles]]\nname = "mesa_histories"\narchive = "old.tar.zst"\n\n'
        '[[bundles]]\nname = "sibling_bundle"\narchive = "keep.tar.zst"\n',
        encoding="utf-8",
    )

    res = asm.assemble_bundle(
        repo_root=repo,
        runs_roots=[runs_root],
        capture_roots=[cap_root],
        version="v4",
        out_dir=out_dir,
        manifest_out=manifest_out,
        draft_toml_out=draft_toml,
        bundles_toml_out=bundles_toml,
        include_thinned=True,
        allow_partial_stages=False,
    )

    assert res.archive_name == "mesa-histories-v4.tar.zst"
    assert res.archive_path is not None and res.archive_path.is_file()
    assert res.missing_gaps == {}
    assert hashlib.sha256(res.archive_path.read_bytes()).hexdigest() == (
        res.archive_sha256
    )

    # Verify manifest rows sum to unpacked_size_bytes.
    rows = [
        ln.split("\t")
        for ln in manifest_out.read_text(encoding="utf-8").splitlines()
        if ln and not ln.startswith("#")
    ]
    assert sum(int(r[1]) for r in rows) == res.unpacked_size_bytes
    names = {r[2] for r in rows}
    assert "PROVENANCE.json" in names
    assert "SHA256SUMS.tsv" in names
    assert "thinned/star/1.3M_ms_high_Z.data" in names
    assert "runs/star/ns_h/stage_logs/stages.tsv" in names
    assert (
        "runs/star/ns_h/stage_logs/part_01_inlist_add_he_layer_header/"
        "history.data"
    ) in names
    assert "runs/star/ns_h/testhub.yml" in names
    assert "runs/star/ns_h/inlists/inlist" in names
    assert "runs/star/ns_h/command.txt" in names
    assert "runs/astero/example_astero/tracks/track_0001.data" in names
    assert "runs/astero/fast_from_file/tracks/track_0001.data" in names
    assert "runs/astero/fast_from_file/tracks/track_0002.data" in names
    assert "runs/astero/fast_from_file/tracks/tracks.tsv" in names
    assert "runs/binary/double_bh/LOGS2/history.data" in names
    assert "runs/star/rsp_check_2nd_crossing/7B_2nd_crossing.data" in names

    # Extract and verify zero machine paths in sanitized text files.
    prov_raw: bytes | None = None
    tsv_raw: bytes | None = None
    with _open_zstd_reader(res.archive_path) as raw_fh:
        with tarfile.open(fileobj=raw_fh, mode="r|") as tf:
            for member in tf:
                payload = tf.extractfile(member)
                assert payload is not None
                data = payload.read()
                if member.name == "PROVENANCE.json":
                    prov_raw = data
                elif member.name == "summary_table.tsv":
                    tsv_raw = data
                if member.name == "runs/star/1.3M_ms_high_Z/out.txt":
                    assert (b"/" + b"home/builder") not in data
                    assert b"$MESA_DIR" in data
                assert (b"/" + b"home/") not in data

    assert prov_raw is not None and tsv_raw is not None
    prov = json.loads(prov_raw.decode("utf-8"))
    assert prov["cases"]["star/ns_h"]["omp_num_threads"] == 2
    assert prov["cases"]["star/ns_h"]["v3_omp_num_threads"] == 4
    assert prov["cases"]["star/ns_h"]["provenance_source"] == "gap_capture"
    assert prov["cases"]["star/ns_h"]["v3_final_stage_byte_identical"] is True
    assert prov["cases"]["star/ns_h"]["v3_final_stage_check"][
        "header_diff_lines"
    ] == [2]
    assert prov["cases"]["astero/fast_from_file"]["omp_num_threads"] == 2
    assert (
        prov["cases"]["astero/fast_from_file"]["v3_final_stage_byte_identical"]
        is True
    )
    assert prov["cases"]["star/1.3M_ms_high_Z"]["omp_num_threads"] == 4
    assert (
        prov["cases"]["star/1.3M_ms_high_Z"]["provenance_source"] == "reused_v3"
    )
    assert prov["cases"]["binary/double_bh"]["omp_num_threads"] == 2
    assert "omp_num_threads" in tsv_raw.decode("utf-8").splitlines()[0]

    toml_txt = draft_toml.read_text(encoding="utf-8")
    assert 'archive = "mesa-histories-v4.tar.zst"' in toml_txt
    assert res.archive_sha256 in toml_txt

    parsed_bundles = tomllib.loads(bundles_toml.read_text(encoding="utf-8"))
    by_name = {b["name"]: b for b in parsed_bundles["bundles"]}
    assert by_name["mesa_histories"]["archive"] == "mesa-histories-v4.tar.zst"
    assert by_name["mesa_histories"]["archive_sha256"] == res.archive_sha256
    assert (
        by_name["mesa_histories"]["unpacked_size_bytes"]
        == res.unpacked_size_bytes
    )
    assert by_name["sibling_bundle"]["archive"] == "keep.tar.zst"


def test_assemble_rejects_missing_stages_unless_partial_allowed(
    tmp_path: pathlib.Path,
) -> None:
    """Strict assembly raises on missing stage_logs; partial records gaps."""
    repo = _write_mini_repo(tmp_path / "repo")
    runs_root = tmp_path / "runs"
    cap_root = tmp_path / "captures"
    _write_mini_runs(runs_root, cap_root, with_gap_captures=False)

    with pytest.raises(asm.BundleAssemblyError, match="missing stage_logs"):
        asm.assemble_bundle(
            repo_root=repo,
            runs_roots=[runs_root],
            audit_only=True,
            allow_partial_stages=False,
        )

    res = asm.assemble_bundle(
        repo_root=repo,
        runs_roots=[runs_root],
        audit_only=True,
        allow_partial_stages=True,
    )
    assert set(res.missing_gaps) == {"star/ns_h", "astero/fast_from_file"}


def test_assemble_rejects_v3_row_mismatch_and_thinned_tracks(
    tmp_path: pathlib.Path,
) -> None:
    """Mismatched captured final stage or thinned track fails loudly."""
    repo = _write_mini_repo(tmp_path / "repo")
    runs_root = tmp_path / "runs"
    cap_root = tmp_path / "captures"
    _write_mini_runs(runs_root, cap_root, with_gap_captures=True)

    # Corrupt final stage of star/ns_h relative to v3 runs.
    bad_final = (
        cap_root
        / "star"
        / "ns_h"
        / "stage_logs"
        / "part_02_inlist_to_steady_h_burn_header"
        / "history.data"
    )
    bad_final.write_text(
        _mesa_history_text([1, 12], scale=9.0), encoding="utf-8"
    )
    with pytest.raises(asm.BundleAssemblyError, match="differ from base v3"):
        asm.assemble_bundle(
            repo_root=repo,
            runs_roots=[runs_root],
            capture_roots=[cap_root],
            audit_only=True,
        )

    # Restore valid ns_h, corrupt astero track_0001 to <=15 cols (thinned).
    bad_final.write_text(_mesa_history_text([1, 12]), encoding="utf-8")
    thinned_cols = FULL_STAR_COLS[:10]
    (
        cap_root
        / "astero"
        / "fast_from_file"
        / "history_tap"
        / "track_0001.data"
    ).write_text(
        _mesa_history_text([1, 10], cols=thinned_cols), encoding="utf-8"
    )
    with pytest.raises(asm.BundleAssemblyError, match="looks thinned"):
        asm.assemble_bundle(
            repo_root=repo,
            runs_roots=[runs_root],
            capture_roots=[cap_root],
            audit_only=True,
        )


def test_stage_logs_helper_snapshots_multistage_bash_do_one(
    tmp_path: pathlib.Path,
) -> None:
    """``stage_logs_helper.sh`` captures every shared-LOGS stage in order."""
    mock_mesa = tmp_path / "mesa"
    helpers_dir = mock_mesa / "star" / "test_suite"
    helpers_dir.mkdir(parents=True)
    (helpers_dir / "test_suite_helpers").write_text(
        """
function do_one {
    echo "stage=$1" > LOGS/history.data
    echo "    - inlist: ${1:-inlist}" >> testhub.yml
}
""",
        encoding="utf-8",
    )
    workdir = tmp_path / "case_work"
    (workdir / "LOGS").mkdir(parents=True)
    script = (
        f'export MESA_DIR="{mock_mesa}"\n'
        'source "${MESA_DIR}/star/test_suite/test_suite_helpers"\n'
        f'source "{HELPER_SH}"\n'
        "do_one inlist_stage1_header s1.mod\n"
        "do_one inlist_stage2_header final.mod\n"
    )
    proc = subprocess.run(
        ["bash", "-eu", "-c", script],
        cwd=workdir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    p1 = (
        workdir / "stage_logs" / "part_01_inlist_stage1_header" / "history.data"
    )
    p2 = (
        workdir / "stage_logs" / "part_02_inlist_stage2_header" / "history.data"
    )
    assert p1.read_text(encoding="utf-8") == "stage=inlist_stage1_header\n"
    assert p2.read_text(encoding="utf-8") == "stage=inlist_stage2_header\n"
    raw_tsv = (workdir / "stage_logs" / "stages.raw.tsv").read_text(
        encoding="utf-8"
    )
    assert "inlist_stage1_header\tLOGS\ts1.mod" in raw_tsv
    assert "inlist_stage2_header\tLOGS\tfinal.mod" in raw_tsv


def test_gap_capture_case_ordering_and_v3_row_match_helper(
    tmp_path: pathlib.Path,
) -> None:
    """Gap case ordering keeps heavy star cases last and detects diffs."""
    assert len(cap.GAP_CASES) == 16
    assert cap.GAP_CASES[-2:] == (
        ("star", "15M_dynamo", "stage_logs"),
        ("star", "make_co_wd", "stage_logs"),
    )
    assert len(cap._select_cases("short14")) == 14
    assert len(cap._select_cases("heavy2")) == 2

    a = tmp_path / "a.data"
    b = tmp_path / "b.data"
    a.write_text(_mesa_history_text([1, 5], date="20261116"), encoding="utf-8")
    b.write_text(_mesa_history_text([1, 5], date="20261202"), encoding="utf-8")
    assert (
        cap._first_mismatch(
            cap._rows_below_header(a), cap._rows_below_header(b)
        )
        is None
    )
    c = tmp_path / "c.data"
    c.write_text(
        _mesa_history_text([1, 5], date="20261202", scale=2.0), encoding="utf-8"
    )
    assert (
        cap._first_mismatch(
            cap._rows_below_header(a), cap._rows_below_header(c)
        )
        is not None
    )


def test_repo_bundles_toml_mesa_histories_v4_manifest_consistency() -> None:
    """Committed ``bundles.toml`` and SHA-256 manifest match ``v4`` layout."""
    data_dir = REPO_ROOT / "src" / "flexmesa" / "data"
    parsed = tomllib.loads(
        (data_dir / "bundles.toml").read_text(encoding="utf-8")
    )
    hist_entry = next(
        b for b in parsed["bundles"] if b["name"] == "mesa_histories"
    )
    assert hist_entry["archive"] == "mesa-histories-v4.tar.zst"
    manifest_path = data_dir / str(hist_entry["manifest_file"])
    assert manifest_path.is_file()

    rows = [
        ln.split("\t")
        for ln in manifest_path.read_text(encoding="utf-8").splitlines()
        if ln and not ln.startswith("#")
    ]
    assert sum(int(r[1]) for r in rows) == hist_entry["unpacked_size_bytes"]
    relpaths = {r[2] for r in rows}
    for sentinel in hist_entry["sentinel_relpaths"]:
        assert str(sentinel) in relpaths

    specs = asm.load_expected_cases(REPO_ROOT)
    assert len(specs) == 106
    for spec in specs:
        assert f"runs/{spec.suite}/{spec.case}/testhub.yml" in relpaths
        assert f"runs/{spec.suite}/{spec.case}/command.txt" in relpaths
    for case in (
        "15M_dynamo",
        "gyre_in_mesa_envelope",
        "irradiated_planet",
        "magnetic_braking",
        "make_co_wd",
        "make_he_wd",
        "make_o_ne_wd",
        "make_planets",
        "ns_h",
        "rsp_save_and_load_file",
        "tzo",
        "wd_nova_burst",
    ):
        assert f"runs/star/{case}/stage_logs/stages.tsv" in relpaths
    for case in (
        "example_astero",
        "fast_from_file",
        "fast_newuoa",
        "fast_scan_grid",
        "fast_simplex",
    ):
        assert f"runs/astero/{case}/tracks/tracks.tsv" in relpaths
