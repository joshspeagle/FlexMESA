# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the W1 window-snapshot overlay patch and planner (#684)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import sys
from types import ModuleType

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
STEPDUMPS = REPO / "benchmarks" / "fortran_mesa" / "stepdumps"
PLANNER = REPO / "scripts" / "windows" / "plan_windows.py"


def _load(name: str, path: pathlib.Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sp = _load("snapshot_patch", STEPDUMPS / "snapshot_patch.py")
pw = _load("plan_windows", PLANNER)


def _mod_text(
    model: int, net: str, mass: str = "1.0000000000000000D+00"
) -> str:
    """Return a minimal ``.mod`` header with the given model number."""
    return (
        "\n".join(
            [
                "! synthetic",
                "            4 -- model for mesa/star",
                "",
                "   version_number   'r26.4.1'",
                f"           M/Msun     {mass}",
                f"     model_number     {model}",
                "         star_age     0.0000000000000000D+00",
                "        initial_z     2.0000000000000000D-02",
                "         n_shells                        100",
                f"         net_name   '{net}'",
                "          species                          8",
                "",
            ]
        )
        + "\n"
    )


def _fake_mesa(
    tmp_path: pathlib.Path,
    case: str,
    rn_lines: list[str],
    inlists: dict[str, str] | None = None,
) -> pathlib.Path:
    """Write a MESA tree stub with one test-suite case's ``rn`` and inlists.

    Args:
        tmp_path: Directory to hold the stub.
        case: Test-suite case name.
        rn_lines: ``do_one`` lines of the case's ``rn``.
        inlists: Inlist name to text; each ``do_one`` inlist without an
            entry is written empty.

    Returns:
        The stub's ``MESA_DIR``.
    """
    mesa = tmp_path / "mesa"
    case_dir = mesa / "star" / "test_suite" / case
    case_dir.mkdir(parents=True)
    (case_dir / "rn").write_text("\n".join(rn_lines) + "\n", encoding="utf-8")
    texts = dict(inlists or {})
    for ln in rn_lines:
        name = ln.split()[1]
        (case_dir / name).write_text(texts.get(name, ""), encoding="utf-8")
    return mesa


def _synthetic_run_star_support() -> str:
    edits: list[tuple[str, str, str]] = sp.EDITS
    end_anchor: str = sp.END_ANCHOR
    return "".join(anchor for anchor, _, _ in edits) + end_anchor


def test_snapshot_patch_is_output_only_and_idempotent_guarded() -> None:
    src = _synthetic_run_star_support()
    out = sp.patch_text(src)
    assert out.count("call flexmesa_snap_hook(id, 1, ierr)") == 1
    assert out.count("call flexmesa_snap_hook(id, 2, ierr)") == 1
    assert out.count("call flexmesa_snap_hook(id, 3, ierr)") == 1
    # Hook mode 1 (m0, before the first step) and mode 2 (after a step).
    assert out.count("call star_write_model(id, trim(snap_path), ierr)") == 2
    mode1 = out.split("if (mode == 1) then", 1)[1].split("mode == 2", 1)[0]
    assert "call star_set_vars(id, 0d0, ierr)" in mode1
    assert "call star_write_model(id, trim(snap_path), ierr)" in mode1
    # The early stop is opt-in and only fires once no request is left.
    assert "'FLEXMESA_SNAPSHOT_STOP_WHEN_DONE'" in out
    assert "if (.not. stop_when_done) return" in out
    added = [x for x in out.splitlines() if x not in src.splitlines()]
    assign = re.compile(r"^\s*s%\s*\w+(\([^)]*\))?\s*=[^=]")
    assert not [x for x in added if assign.match(x)]
    try:
        sp.patch_text(out)
    except ValueError as exc:
        assert "already patched" in str(exc)
    else:
        raise AssertionError("expected ValueError on double-patch")


def test_short_stage_and_seeded_points_follow_window_rules() -> None:
    short = pw.candidate_points_for_stage("T_tau_gradr", 1, 0, 50)
    assert len(short) == 1
    assert short[0].kind == "short_stage"
    assert short[0].start_model == 0
    assert short[0].seed == pw.stage_seed("T_tau_gradr", 1)

    pts_a = pw.candidate_points_for_stage("accreted_material_j", 1, 0, 452)
    pts_b = pw.candidate_points_for_stage("accreted_material_j", 1, 0, 452)
    assert pts_a == pts_b
    assert [p.kind for p in pts_a] == [
        "start",
        "frac_25",
        "frac_50",
        "frac_75",
        "tail_95",
    ]
    # Rule 2.1: point 1 is m0 itself, before the first step.
    assert pts_a[0].start_model == 0
    assert pts_a[0].needs_overlay_snapshot
    assert 90 <= pts_a[1].start_model <= 136
    assert 203 <= pts_a[2].start_model <= 249
    assert 316 <= pts_a[3].start_model <= 362
    assert pts_a[4].start_model == round(0.95 * 452)


def test_point1_of_a_clean_load_needs_no_snapshot_and_other_points_do() -> None:
    pts = pw.candidate_points_for_stage(
        "x", 2, 100, 552, loads_prev_stage_cleanly=True
    )
    assert pts[0].start_model == 100
    assert not pts[0].needs_overlay_snapshot
    assert all(p.needs_overlay_snapshot for p in pts[1:])
    assert all(101 <= p.start_model <= 551 for p in pts[1:])


def test_compute_window_w_clamps_and_deduplicates() -> None:
    steps = [
        pw.StepRecord(
            stage=1,
            star_id=1,
            model_number=m,
            dt_wall=1.0,
            nz=100,
            nz_old=100,
            generations=2,
            prev_flag=True,
        )
        for m in range(1, 501)
    ]
    w, m_steps, mean_s = pw.compute_window_w(steps, 10)
    assert w == 60
    assert m_steps == 60
    assert abs(mean_s - 1.0) < 1e-9

    fast = [
        pw.StepRecord(1, 1, m, 0.05, 100, 100, 2, True) for m in range(1, 501)
    ]
    w_fast, m_fast, _ = pw.compute_window_w(fast, 1)
    assert w_fast == 300
    assert m_fast == 300

    slow = [
        pw.StepRecord(1, 1, m, 10.0, 100, 100, 2, True) for m in range(1, 100)
    ]
    w_slow, m_slow, _ = pw.compute_window_w(slow, 85)
    assert w_slow == 20
    assert m_slow == 14

    cands = [
        (pw.CandidatePoint(1, "start", 1, 1, True), 60),
        (pw.CandidatePoint(1, "frac_25", 40, 1, True), 60),
        (pw.CandidatePoint(1, "frac_50", 61, 1, True), 60),
    ]
    kept = pw.deduplicate_stage_candidates(cands)
    assert [c.start_model for c, _ in kept] == [1, 61]


def test_parse_mod_header_extracts_prev_model_and_rule43_fields(
    tmp_path: pathlib.Path,
) -> None:
    mod = tmp_path / "sample.mod"
    # bit 2 (4) + bit 4 (16) -> prev_model=True, rotation_flag=True
    mod.write_text(
        "\n".join(
            [
                "! comment",
                "            20 -- model for mesa/star",
                "",
                "   version_number   'r26.4.1'",
                "           M/Msun     1.0000000000000000D+00",
                "     model_number                         42",
                "         star_age     1.2340000000000000D+08",
                "        initial_z     2.0000000000000000D-02",
                "         n_shells                        500",
                "         net_name   'basic.net'",
                "          species                          8",
                "",
                "1 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    hdr = pw.parse_mod_header(mod)
    assert hdr.file_type == 20
    assert hdr.prev_model is True
    assert hdr.rotation_flag is True
    assert hdr.v_flag is False
    assert hdr.net_name == "basic.net"
    assert abs(hdr.mass_msun - 1.0) < 1e-15
    assert abs(hdr.initial_z - 0.02) < 1e-15
    assert hdr.model_number == 42
    assert len(hdr.sha256) == 64


def test_prune_case_snapshots_keeps_dedup_and_avoids_prefix_collisions(
    tmp_path: pathlib.Path,
) -> None:
    clock_dir = tmp_path / "clocks"
    snap_dir = tmp_path / "snaps"
    clock_dir.mkdir()
    snap_dir.mkdir()

    # 120 fast steps (0.1s each -> W=300): point 1 (m0 = 0) keeps all others
    # inside W, so only model 0 is retained after Rule-2 deduplication.
    lines = [
        "# case: star/make_zams",
        *(f"STEP\t1\t1\t{m}\t0.1\t100\t100\t2\tT" for m in range(1, 121)),
        "STAGE_END\t1\t1\t120\tmax_model_number\tok",
    ]
    clock_path = clock_dir / "make_zams.clock.tsv"
    clock_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cands = pw.candidate_points_for_stage("make_zams", 1, 0, 120)
    assert len(cands) == 5
    for cand in cands:
        (snap_dir / f"make_zams_1_{cand.start_model}.mod").write_text("m")
    sibling = snap_dir / "make_zams_low_mass_1_1.mod"
    sibling.write_text("sibling")

    kept, deleted = pw.prune_case_snapshots("make_zams", clock_path, snap_dir)
    assert kept == ["make_zams_1_0.mod"]
    assert len(deleted) == 4
    assert (snap_dir / "make_zams_1_0.mod").is_file()
    assert sibling.is_file()


def test_prune_case_snapshots_requires_kept_points_after_point1(
    tmp_path: pathlib.Path,
) -> None:
    # 400 steps of 1 s (W = 60): every seeded point survives deduplication.
    clock_path = tmp_path / "c.clock.tsv"
    clock_path.write_text(
        "\n".join(
            [f"STEP\t1\t1\t{m}\t1.0\t100\t100\t2\tT" for m in range(1, 401)]
        )
        + "\n",
        encoding="utf-8",
    )
    cands = pw.candidate_points_for_stage("c", 1, 0, 400)
    later = [c.start_model for c in cands[1:]]
    for m in later:
        (tmp_path / f"c_1_{m}.mod").write_text("m")
    # Point 1 (m0 = 0) may be absent: a clean load has no snapshot there.
    kept, deleted = pw.prune_case_snapshots("c", clock_path, tmp_path)
    assert kept == sorted(["c_1_0.mod", *(f"c_1_{m}.mod" for m in later)])
    assert deleted == []
    # A missing later point raises before deleting any extra snapshot.
    (tmp_path / f"c_1_{later[0]}.mod").unlink()
    extra = tmp_path / "c_1_399.mod"
    extra.write_text("extra")
    with pytest.raises(FileNotFoundError):
        pw.prune_case_snapshots("c", clock_path, tmp_path)
    assert extra.is_file()


def test_empty_stage_steps_recorded_with_v9_reason(
    tmp_path: pathlib.Path,
) -> None:
    stage_steps_file = tmp_path / "stage_steps.json"
    stage_steps_file.write_text(
        json.dumps(
            {
                "cases": {
                    "star/1.4M_ms_op_mono": {"stage_steps": []},
                    "star/short_ok": {"stage_steps": [30]},
                }
            }
        ),
        encoding="utf-8",
    )
    clock_dir = tmp_path / "clocks"
    snap_dir = tmp_path / "snaps"
    clock_dir.mkdir()
    snap_dir.mkdir()
    (clock_dir / "short_ok.clock.tsv").write_text(
        "\n".join(
            [
                "# case: star/short_ok",
                "# mesa_version: r26.4.1",
                "# compiler: gfortran 15.2.0",
                "# mesa_sdk_version: x86_64-linux-26.6.1",
                *(
                    f"STEP\t1\t1\t{m}\t0.2\t100\t100\t2\tT"
                    for m in range(1, 31)
                ),
                "SNAP\t1\t0\tT\tshort_ok_1_0.mod",
                "STAGE_END\t1\t1\t30\tmax_model_number\tok",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (snap_dir / "short_ok_1_0.mod").write_text(_mod_text(0, "basic.net"))

    mesa_dir = _fake_mesa(tmp_path, "short_ok", ["do_one inlist_a"])
    wins, skipped, hdr, not_built = pw.build_windows_from_clocks(
        stage_steps_file, mesa_dir, clock_dir, snap_dir
    )
    assert len(wins) == 1
    assert wins[0].start_model == 0
    assert wins[0].start_source == "snapshot"
    assert not_built == []
    assert skipped == [
        ("1.4M_ms_op_mono", "window not built (no MESA stage steps)")
    ]
    out_toml = tmp_path / "windows_e2e.toml"
    out_toml.write_text(
        pw.render_windows_toml(wins, skipped, hdr), encoding="utf-8"
    )
    n_wins, n_skip = pw.check_committed_toml(out_toml)
    assert (n_wins, n_skip) == (1, 1)


def test_twin_studies_row_plans_two_stars_without_an_override() -> None:
    """The committed twin_studies row lists its two stars (#693)."""
    rows = json.loads(
        (
            REPO / "benchmarks" / "history_harness" / "mesa_stage_steps.json"
        ).read_text(encoding="utf-8")
    )["cases"]
    assert "twin_studies" not in pw.STAGE_STEPS_OVERRIDES
    row = rows["star/twin_studies"]
    assert pw.case_stage_steps("twin_studies", row) == [80, 80]


def test_stage_steps_override_applies_only_to_its_recorded_out_txt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An override replaces its row while the row's out.txt hash matches."""
    ovr = pw.StageStepsOverride(
        stage_steps=(5, 9),
        out_txt_sha256="a" * 64,
        source="synthetic out.txt",
        source_lines=("runtime (minutes), retries, steps  1.0  0  9",),
    )
    monkeypatch.setitem(pw.STAGE_STEPS_OVERRIDES, "demo", ovr)
    row = {"stage_steps": [5, 9, 9], "out_txt_sha256": ovr.out_txt_sha256}
    assert pw.case_stage_steps("demo", row) == [5, 9]
    assert pw.case_stage_steps("other", {"stage_steps": [5, 9]}) == [5, 9]
    stale = {"stage_steps": [5, 9, 9], "out_txt_sha256": "0" * 64}
    with pytest.raises(SystemExit, match="review the override"):
        pw.case_stage_steps("demo", stale)
    text = pw.render_windows_toml([], [], {}, {"demo": ovr})
    (entry,) = pw.tomllib.loads(text)["stage_steps_overrides"]
    assert entry["stage_steps"] == [5, 9]
    assert entry["source_lines"] == list(ovr.source_lines)


def _clock_lines(
    stage: int, m0: int, m_last: int, dt: float, loaded: str = "undefined"
) -> list[str]:
    """Clock records of one stage: STAGE_START, STEPs and STAGE_END."""
    flag = "F" if loaded == "undefined" else "T"
    return [
        f"STAGE_START\t{stage}\t1\t{m0}\t100\t100\t1\t{flag}\t{loaded}\tinlist",
        *(
            f"STEP\t{stage}\t1\t{m}\t{dt}\t100\t100\t2\tT"
            for m in range(m0 + 1, m_last + 1)
        ),
        f"STAGE_END\t{stage}\t1\t{m_last}\tmax_model_number\tnormal",
    ]


def test_rule43_net_mismatch_records_window_not_built_instead_of_aborting(
    tmp_path: pathlib.Path,
) -> None:
    stage_steps_file = tmp_path / "stage_steps.json"
    stage_steps_file.write_text(
        json.dumps({"cases": {"star/netcase": {"stage_steps": [30]}}}),
        encoding="utf-8",
    )
    clock_dir = tmp_path / "clocks"
    snap_dir = tmp_path / "snaps"
    clock_dir.mkdir()
    snap_dir.mkdir()
    (clock_dir / "netcase.clock.tsv").write_text(
        "\n".join(["# case: star/netcase", *_clock_lines(1, 0, 30, 1.0)])
        + "\n",
        encoding="utf-8",
    )
    (snap_dir / "netcase_1_0.mod").write_text(_mod_text(0, "approx21.net"))
    mesa_dir = _fake_mesa(
        tmp_path,
        "netcase",
        ["do_one inlist_a"],
        {
            "inlist_a": "change_initial_net = .true.\n"
            "new_net_name = 'co_burn.net'\nauto_extend_net = .false.\n"
        },
    )
    wins, skipped, hdr, not_built = pw.build_windows_from_clocks(
        stage_steps_file, mesa_dir, clock_dir, snap_dir
    )
    assert wins == [] and skipped == []
    (nb,) = not_built
    assert nb.window_id == "netcase_s1_m0"
    assert nb.reason == (
        "window not built (Rule 4.3: net_name 'approx21.net' != 'co_burn.net')"
    )
    text = pw.render_windows_toml(wins, skipped, hdr, None, not_built)
    parsed = pw.tomllib.loads(text)
    assert parsed["metadata"]["not_built_window_count"] == 1
    assert parsed["windows_not_built"][0]["snapshot_file"] == "netcase_1_0.mod"


def test_pass2_without_mesa_dir_errors_instead_of_writing_unchecked_rule43(
    tmp_path: pathlib.Path,
) -> None:
    """#147: no stage inlists means no Rule 4.3 check, so no manifest."""
    stage_steps_file = tmp_path / "stage_steps.json"
    stage_steps_file.write_text(
        json.dumps({"cases": {"star/c": {"stage_steps": [30]}}}),
        encoding="utf-8",
    )
    (tmp_path / "c.clock.tsv").write_text(
        "\n".join(_clock_lines(1, 0, 30, 1.0)) + "\n", encoding="utf-8"
    )
    (tmp_path / "c_1_0.mod").write_text(_mod_text(0, "basic.net"))
    with pytest.raises(ValueError, match="--mesa-dir"):
        pw.build_windows_from_clocks(stage_steps_file, None, tmp_path, tmp_path)
    out = tmp_path / "w.toml"
    for extra in (["--write-toml"], ["--check"], []):
        with pytest.raises(SystemExit) as exc:
            pw.main(
                [
                    "--stage-steps",
                    str(stage_steps_file),
                    "--clock-dir",
                    str(tmp_path),
                    "--snapshot-dir",
                    str(tmp_path),
                    "--out",
                    str(out),
                    *extra,
                ]
            )
        assert exc.value.code == 2
    assert not out.exists()
    # A --mesa-dir without the case's inlists is an error too.
    with pytest.raises(SystemExit, match="no test-suite case directory"):
        pw.build_windows_from_clocks(
            stage_steps_file, tmp_path / "mesa", tmp_path, tmp_path
        )


def test_rule21_point1_loads_previous_model_or_uses_mode1_snapshot(
    tmp_path: pathlib.Path,
) -> None:
    """Stage 2 loads stage 1's saved model: point 1 is that file at m0.

    Stage 1 is created (no load), stage 3 loads stage 2's model but relaxes
    it, and stage 5 loads stage 4's model but resets the model number, so
    all three start from a hook-mode-1 snapshot at m0. Stage 4's copy of
    the loaded model has another model number (a later stage overwrote the
    file), so its point 1 is not built.
    """
    stage_steps_file = tmp_path / "stage_steps.json"
    stage_steps_file.write_text(
        json.dumps(
            {"cases": {"star/r21": {"stage_steps": [30, 70, 90, 110, 20]}}}
        ),
        encoding="utf-8",
    )
    clock_dir = tmp_path / "clocks"
    clock_dir.mkdir()
    full = tmp_path / "full"
    m0dir = tmp_path / "m0"
    full.mkdir()
    m0dir.mkdir()
    (clock_dir / "r21.clock.tsv").write_text(
        "\n".join(
            [
                *_clock_lines(1, 0, 30, 1.0),
                *_clock_lines(2, 30, 70, 1.0, "a.mod"),
                *_clock_lines(3, 70, 90, 1.0, "b.mod"),
                *_clock_lines(4, 90, 110, 1.0, "c.mod"),
                *_clock_lines(5, 0, 20, 1.0, "d.mod"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    load = "load_saved_model = .true.\nload_model_filename = '{}'\n"
    mesa_dir = _fake_mesa(
        tmp_path,
        "r21",
        [
            "do_one inlist_1 a.mod",
            "do_one inlist_2 b.mod",
            "do_one inlist_3 c.mod",
            "do_one inlist_4 d.mod",
            "do_one inlist_5",
        ],
        {
            "inlist_2": load.format("a.mod"),
            "inlist_3": load.format("b.mod") + "relax_mass = .true.\n",
            "inlist_4": load.format("c.mod"),
            "inlist_5": load.format("d.mod")
            + "set_initial_model_number = .true.\ninitial_model_number = 0\n",
        },
    )
    (m0dir / "r21_1_0.mod").write_text(_mod_text(0, "basic.net"))
    (m0dir / "r21_2_loaded.mod").write_text(_mod_text(30, "basic.net"))
    (m0dir / "r21_3_70.mod").write_text(_mod_text(70, "basic.net"))
    (m0dir / "r21_4_loaded.mod").write_text(_mod_text(50, "basic.net"))
    (m0dir / "r21_5_0.mod").write_text(_mod_text(0, "basic.net"))
    wins, _, _, not_built = pw.build_windows_from_clocks(
        stage_steps_file, mesa_dir, clock_dir, [full, m0dir]
    )
    by_stage = {w.stage: w for w in wins}
    assert sorted(by_stage) == [1, 2, 3, 5]
    assert by_stage[1].snapshot_file == "r21_1_0.mod"
    assert by_stage[1].start_source == "snapshot"
    assert by_stage[2].start_model == 30
    assert by_stage[2].snapshot_file == "r21_2_loaded.mod"
    assert by_stage[2].start_source == "loaded_model"
    assert by_stage[2].loaded_model_file == "a.mod"
    assert by_stage[3].snapshot_file == "r21_3_70.mod"
    assert by_stage[3].start_source == "snapshot"
    assert by_stage[5].snapshot_file == "r21_5_0.mod"
    (nb,) = not_built
    assert nb.window_id == "r21_s4_m90"
    assert nb.reason == (
        "window not built (Rule 2.1: loaded model c.mod has model_number "
        "50, stage starts at 90)"
    )
    text = pw.render_windows_toml(wins, [], {}, None, not_built)
    out = tmp_path / "w.toml"
    out.write_text(text, encoding="utf-8")
    assert pw.check_committed_toml(out) == (4, 0)
    parsed = pw.tomllib.loads(text)
    assert parsed["windows"][1]["loaded_model_file"] == "a.mod"
    assert "loaded_model_file" not in parsed["windows"][0]
    # The same name in two directories must be the same file.
    (full / "r21_1_0.mod").write_text(_mod_text(0, "other.net"))
    with pytest.raises(SystemExit, match="differs between snapshot"):
        pw.build_windows_from_clocks(
            stage_steps_file, mesa_dir, clock_dir, [full, m0dir]
        )


def test_stage_start_model_checks_first_step() -> None:
    lines = _clock_lines(1, 5, 9, 1.0)
    path_text = "\n".join(lines)
    cdata = pw.ClockData(
        header={},
        steps={
            1: [
                pw.StepRecord(1, 1, m, 1.0, 100, 100, 2, True)
                for m in range(6, 10)
            ]
        },
        snaps={},
        stage_ends={},
        stage_starts={1: pw.StageStartRecord(1, 1, 5, False, "undefined")},
    )
    assert "STAGE_START\t1\t1\t5" in path_text
    assert pw.stage_start_model(cdata, 1) == 5
    bad = pw.dataclasses.replace(
        cdata, stage_starts={1: pw.StageStartRecord(1, 1, 3, False, "x")}
    )
    with pytest.raises(SystemExit, match="is not STAGE_START"):
        pw.stage_start_model(bad, 1)


_CHAIN = ("basic.net", "co_burn.net", "approx21.net")


def test_rule43a_reachable_net_passes_check() -> None:
    """co_burn.net -> approx21.net with auto_extend_net on is accepted."""
    st = pw.StagePlanInput(
        case="star/x",
        stage=1,
        m0=0,
        m_last=30,
        stage_len=30,
        loads_prev_stage_cleanly=False,
        has_relax=False,
        inlist_name="inlist",
        expected_net_name="co_burn.net",
        net_chain=_CHAIN,
    )
    hdr = pw.ModHeader(
        file_type=4,
        prev_model=False,
        v_flag=False,
        u_flag=False,
        rotation_flag=False,
        rti_flag=False,
        version_number="r26.4.1",
        mass_msun=1.0,
        model_number=1,
        star_age=0.0,
        initial_z=0.02,
        n_shells=100,
        net_name="approx21.net",
        species=21,
        sha256="0" * 64,
    )
    assert pw.check_rule43(hdr, st) == (True, [])
    off = pw.dataclasses.replace(st, net_chain=())
    ok, issues = pw.check_rule43(hdr, off)
    assert not ok and "net_name 'approx21.net'" in issues[0]
    back = pw.dataclasses.replace(st, expected_net_name="approx21.net")
    shrunk = pw.dataclasses.replace(hdr, net_name="co_burn.net")
    ok, _ = pw.check_rule43(shrunk, back)
    assert not ok
    ok, _ = pw.check_rule43(pw.dataclasses.replace(hdr, net_name="x.net"), st)
    assert not ok


def test_rule43a_chain_is_the_same_in_both_scripts() -> None:
    """The planner and the W2 constructor define one net chain."""
    import importlib.util

    path = REPO / "scripts" / "windows" / "make_window_inlist.py"
    spec = importlib.util.spec_from_file_location("mw_chain", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mw_chain"] = mod
    spec.loader.exec_module(mod)
    assert pw._NET_CHAIN_DEFAULTS == mod._NET_CHAIN_DEFAULTS


def test_clean_load_excludes_one_time_model_edits(
    tmp_path: pathlib.Path,
) -> None:
    """A loaded model that a one-time removal edits needs an m0 snapshot.

    Rule 4.2 turns the removal off in the window because the start model
    already reflects it; the previous stage's file does not, so only a
    snapshot at m0 (after the removal) is a valid point 1.
    """
    load = "load_saved_model = .true.\nload_model_filename = 'a.mod'\n"
    mesa_dir = _fake_mesa(
        tmp_path,
        "edit",
        ["do_one inlist_1 a.mod", "do_one inlist_2", "do_one inlist_3"],
        {
            "inlist_2": load + "remove_initial_center_by_temperature = 2d6\n",
            "inlist_3": load + "remove_initial_center_by_temperature = 0\n"
            "remove_fallback_at_each_step = .true.\n",
        },
    )
    stages = pw.plan_case_stages("edit", [30, 60, 90], mesa_dir)
    assert not stages[1].loads_prev_stage_cleanly
    assert stages[1].loaded_model_file is None
    # A zero threshold is off, and per-step fallback removal is not a
    # one-time edit.
    assert stages[2].loads_prev_stage_cleanly
    assert stages[2].loaded_model_file == "a.mod"


rsd = _load("run_stepdumps_w1", STEPDUMPS / "run_stepdumps.py")


def test_snapshot_run_failure_flags_runs_that_did_not_finish() -> None:
    """The reference runner exits 0 even when rn fails; the check does not.

    The make_co_wd capture of 2026-11-28 is the second case: stage 4 was
    killed, rn printed ``failed to create co_wd.mod`` and ``rn exit 1``,
    and the runner still reported ``rc=0``.
    """
    snaps = ["SNAP\t2\t0\tF\tx_2_0.mod", "SNAP\t4\t828\tF\tx_4_828.mod"]
    good_out = "termination code: max_age\nfinished inlist\nwall_s=9\n"
    reqs = [(2, 0), (4, 828)]
    # A full run that terminated normally.
    assert rsd.snapshot_run_failure("rc=0", snaps, reqs, good_out) is None
    # rn failed: a stage was killed and its output model never written.
    killed = (
        "./rn1: line 6: 26592 Killed ./star\n"
        "failed to create co_wd.mod when running inlist_remove_env_header\n"
        "rn exit 1\nwall_s=1515\n"
    )
    reason = rsd.snapshot_run_failure("rc=0", snaps, [*reqs, (5, 2607)], killed)
    assert reason == "requested snapshot(s) not written: 5/2607"
    reason = rsd.snapshot_run_failure("rc=0", snaps, reqs, killed)
    assert reason == (
        "failed to create co_wd.mod when running inlist_remove_env_header"
    )
    only_exit = "termination code: max_age\nrn exit 1\n"
    reason = rsd.snapshot_run_failure("rc=0", snaps, reqs, only_exit)
    assert reason == "rn failed (rn exit 1)"
    # No termination record, no out.txt, or a runner timeout.
    assert (
        rsd.snapshot_run_failure("rc=0", snaps, reqs, "wall_s=3\n")
        == "out.txt records no termination code"
    )
    assert rsd.snapshot_run_failure("rc=0", snaps, reqs, None) == "no out.txt"
    assert (
        rsd.snapshot_run_failure("timeout", snaps, reqs, good_out)
        == "runner status timeout"
    )
    # A deliberate early stop: rn's failure on the stopped stage is expected,
    # but only once every request has a SNAP record.
    stopped = [*snaps, "STOP\t4\t828"]
    assert rsd.snapshot_run_failure("rc=0", stopped, reqs, killed) is None
    assert rsd.snapshot_run_failure(
        "rc=0", stopped, [*reqs, (5, 1)], killed
    ) == ("requested snapshot(s) not written: 5/1")


def test_committed_windows_e2e_manifest_is_valid() -> None:
    """Verify committed benchmarks/history_harness/windows_e2e.toml passes."""
    checked, skipped = pw.check_committed_toml(pw.DEFAULT_OUT_TOML)
    assert checked > 0
    assert skipped >= 0
