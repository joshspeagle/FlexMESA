# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for upstream inputs replaced by regenerated MESA models (#866)."""

from __future__ import annotations

import hashlib
import pathlib
import tempfile

import pytest

from spyres.testing.harness import (
    case_manifest,
    harness_runner,
    regenerated_inputs,
)

_SHA_A = "a" * 64


def _rep(**kw: str) -> dict[str, str]:
    base = {
        "file": "standard_x.mod",
        "path": "models/x.mod",
        "sha256": _SHA_A,
        "issue": "#866",
    }
    base.update(kw)
    return base


def _case(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    case = tmp_path / "inputs" / "star" / "test_suite" / "demo"
    (case / "src").mkdir(parents=True)
    (case / "rn").write_text("#!/bin/bash\n", encoding="utf-8")
    (case / "src" / "run.f90").write_text("program run\n", encoding="utf-8")
    (case / "standard_x.mod").write_text("shipped\n", encoding="utf-8")
    repo = tmp_path / "repo"
    (repo / "models").mkdir(parents=True)
    (repo / "models" / "x.mod").write_text("regenerated\n", encoding="utf-8")
    return case, repo


def _spec(repo: pathlib.Path) -> regenerated_inputs.RegeneratedInput:
    sha = hashlib.sha256((repo / "models" / "x.mod").read_bytes()).hexdigest()
    return regenerated_inputs.RegeneratedInput(
        "standard_x.mod", "models/x.mod", sha, "#866"
    )


def test_absent_table_parses_to_no_replacements() -> None:
    assert regenerated_inputs.parse_regenerated_inputs(None, "s/c") == ()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ([_rep(file="")], "file is required"),
        ([_rep(file="sub/standard_x.mod")], "file name in the case"),
        ([_rep(sha256="ABC")], "64 lower-case"),
        ([_rep(issue="866")], "must be '#N'"),
        ([_rep(), _rep()], "replaced twice"),
        (_rep(), "list of tables"),
    ],
)
def test_malformed_table_is_rejected(raw: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        regenerated_inputs.parse_regenerated_inputs(raw, "s/c")


def test_no_replacements_returns_the_upstream_directory(
    tmp_path: pathlib.Path,
) -> None:
    case, repo = _case(tmp_path)
    assert regenerated_inputs.stage_case_dir("star", case, (), repo) == case


def test_staged_copy_replaces_only_the_declared_file(
    tmp_path: pathlib.Path,
) -> None:
    case, repo = _case(tmp_path)
    cache = tmp_path / "cache"
    staged = regenerated_inputs.stage_case_dir(
        "star", case, (_spec(repo),), repo, cache_root=cache
    )
    assert staged.name == "demo"
    assert "mesa_test_inputs" in staged.parts
    assert (staged / "standard_x.mod").read_text() == "regenerated\n"
    assert (staged / "src" / "run.f90").read_text() == "program run\n"
    assert (case / "standard_x.mod").read_text() == "shipped\n"
    again = regenerated_inputs.stage_case_dir(
        "star", case, (_spec(repo),), repo, cache_root=cache
    )
    assert again == staged
    assert [p.name for p in cache.iterdir()] == [staged.parents[3].name]


def test_changed_upstream_input_builds_a_new_copy(
    tmp_path: pathlib.Path,
) -> None:
    case, repo = _case(tmp_path)
    cache = tmp_path / "cache"
    first = regenerated_inputs.stage_case_dir(
        "star", case, (_spec(repo),), repo, cache_root=cache
    )
    (case / "rn").write_text("#!/bin/bash\necho changed\n", encoding="utf-8")
    second = regenerated_inputs.stage_case_dir(
        "star", case, (_spec(repo),), repo, cache_root=cache
    )
    assert second != first
    assert (second / "rn").read_text().endswith("changed\n")


def test_sha256_mismatch_fails_loudly(tmp_path: pathlib.Path) -> None:
    case, repo = _case(tmp_path)
    bad = regenerated_inputs.RegeneratedInput(
        "standard_x.mod", "models/x.mod", _SHA_A, "#866"
    )
    with pytest.raises(ValueError, match="SHA-256"):
        regenerated_inputs.stage_case_dir(
            "star", case, (bad,), repo, cache_root=tmp_path / "c"
        )


def test_missing_regenerated_model_fails_loudly(
    tmp_path: pathlib.Path,
) -> None:
    case, repo = _case(tmp_path)
    spec = _spec(repo)
    (repo / "models" / "x.mod").unlink()
    with pytest.raises(FileNotFoundError, match="is missing"):
        regenerated_inputs.stage_case_dir(
            "star", case, (spec,), repo, cache_root=tmp_path / "c"
        )


def test_target_the_case_does_not_ship_fails_loudly(
    tmp_path: pathlib.Path,
) -> None:
    case, repo = _case(tmp_path)
    (case / "standard_x.mod").unlink()
    with pytest.raises(FileNotFoundError, match="does not ship"):
        regenerated_inputs.stage_case_dir(
            "star", case, (_spec(repo),), repo, cache_root=tmp_path / "c"
        )


def test_committed_regenerated_models_match_the_manifest() -> None:
    """Every declared regenerated model is committed with its SHA-256."""
    root = case_manifest.repo_root()
    declared = [
        (e, r)
        for e in case_manifest.load_case_manifest().cases
        for r in e.regenerated_inputs
    ]
    assert [(e.suite, e.case) for e, _ in declared] == [
        ("star", "make_pre_ccsn_13bvn")
    ]
    for _, rep in declared:
        got = hashlib.sha256((root / rep.path).read_bytes()).hexdigest()
        assert got == rep.sha256


def _inputs_root(tmp_path: pathlib.Path, case: str) -> pathlib.Path:
    root = tmp_path / "inputs"
    cdir = root / "star" / "test_suite" / case
    cdir.mkdir(parents=True)
    (cdir / "rn").write_text("#!/bin/bash\n", encoding="utf-8")
    (cdir / "standard_after_si_burn.mod").write_text(
        "shipped\n", encoding="utf-8"
    )
    return root


def test_case_name_without_a_manifest_fails_loudly(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _inputs_root(tmp_path, "make_pre_ccsn_13bvn")
    monkeypatch.setattr(
        case_manifest,
        "default_manifest_path",
        lambda: tmp_path / "absent" / "case_manifest.toml",
    )
    with pytest.raises(FileNotFoundError, match="case manifest not found"):
        harness_runner.resolve_case_dir(
            "star", "make_pre_ccsn_13bvn", mesa_dir=root
        )


def test_case_name_with_regenerated_inputs_resolves_to_the_staged_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _inputs_root(tmp_path, "make_pre_ccsn_13bvn")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    entry = case_manifest.load_case_manifest().by_key()[
        ("star", "make_pre_ccsn_13bvn")
    ]
    (rep,) = entry.regenerated_inputs
    staged = harness_runner.resolve_case_dir(
        "star", "make_pre_ccsn_13bvn", mesa_dir=root
    )
    assert staged.is_relative_to(tmp_path / "tmp")
    got = (staged / rep.file).read_bytes()
    assert hashlib.sha256(got).hexdigest() == rep.sha256
    shipped = root / "star" / "test_suite" / "make_pre_ccsn_13bvn" / rep.file
    assert shipped.read_text(encoding="utf-8") == "shipped\n"
