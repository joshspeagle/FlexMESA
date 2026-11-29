# SPDX-License-Identifier: GPL-3.0-or-later
"""Coverage of upstream extras routines by the test-side handlers (`#231`).

Every routine of a case's upstream `run_star_extras.f90` or
`run_binary_extras.f90` that differs from the template or the testhub
skeleton must be declared by the attached handler, either as implemented by
one of its methods or as output-only, restart-only or inert
(`DECISIONS #32`).
"""

from __future__ import annotations

import collections
import importlib
import importlib.util
import inspect
import pathlib
import pkgutil
from typing import Any, ClassVar

import tests.case_extras as case_extras
from flexmesa.testing import case_manifest, harness_runner
from tests.case_extras import routine_diff

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _handler_classes() -> dict[str, type[Any]]:
    """Return every class in `tests.case_extras` that declares routines."""
    out: dict[str, type[Any]] = {}
    for info in pkgutil.iter_modules(case_extras.__path__):
        mod = importlib.import_module(f"tests.case_extras.{info.name}")
        for name, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__ == mod.__name__ and "upstream_routines" in vars(
                cls
            ):
                out[name] = cls
    return out


def _attached_cases() -> list[tuple[str, str, pathlib.Path, Any]]:
    """Return `(suite, case, case_dir, handler)` for every attached handler."""
    manifest = case_manifest.load_case_manifest()
    rows: list[tuple[str, str, pathlib.Path, Any]] = []
    for entry in manifest.cases:
        case_dir = harness_runner.resolve_case_dir(entry.suite, entry.case)
        handler = case_extras.resolve_case_extras(entry.suite, case_dir)
        if handler is not None:
            rows.append((entry.suite, entry.case, case_dir, handler))
    return rows


def test_routine_ledger_matches_upstream_sources_and_handlers() -> None:
    """The committed custom-routine ledger is regenerated from the sources."""
    spec = importlib.util.spec_from_file_location(
        "render_extras_routines",
        REPO_ROOT / "scripts" / "audit" / "render_extras_routines.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--check"]) == 0


def test_declared_routine_targets_are_handler_methods_or_roles() -> None:
    """Each declaration names a method of the handler or a non-executed role."""
    classes = _handler_classes()
    assert classes
    for name, cls in classes.items():
        for routine, target in cls.upstream_routines.items():
            if target in case_extras.NON_EXECUTED_ROUTINE_ROLES:
                continue
            assert callable(getattr(cls, target, None)), (
                f"{name}.upstream_routines[{routine!r}] = {target!r} is "
                "neither a method of the handler nor a declared role"
            )


def test_attached_handlers_declare_every_custom_routine() -> None:
    """No attached handler leaves a custom upstream routine undeclared."""
    for suite, case, case_dir, handler in _attached_cases():
        assert case_extras.uncovered_routines(suite, case_dir, handler) == (), (
            f"{suite}/{case}: {type(handler).__name__} does not declare "
            "these upstream routines"
        )


def test_declarations_name_only_custom_routines_of_matched_cases() -> None:
    """A declared routine is custom in at least one case the handler serves."""
    custom_by_class: dict[str, set[str]] = collections.defaultdict(set)
    for suite, _case, case_dir, handler in _attached_cases():
        for names in routine_diff.custom_routines(suite, case_dir).values():
            custom_by_class[type(handler).__name__].update(names)
    for name, cls in _handler_classes().items():
        stale = set(cls.upstream_routines) - custom_by_class[name]
        assert not stale, f"{name} declares routines no case has: {stale}"


_TEMPLATE = """\
module run_star_extras
use star_lib
implicit none
contains
include 'standard_run_star_extras.inc'
end module run_star_extras
"""

_STANDARD_INC = """\
subroutine extras_controls(id, ierr)
   integer, intent(in) :: id
   integer, intent(out) :: ierr
   ierr = 0
end subroutine extras_controls
integer function extras_check_model(id)
   integer, intent(in) :: id
   extras_check_model = keep_going
end function extras_check_model
"""


def _case_source(extra_check: str = "", extra_routine: str = "") -> str:
    return f"""\
module run_star_extras
contains
subroutine extras_controls(id, ierr)
   integer, intent(in) :: id
   integer, intent(out) :: ierr
   ierr = 0
   s%  extras_check_model => extras_check_model   ! skeleton pointer
end subroutine extras_controls
integer function extras_check_model(id)
   integer, intent(in) :: id
   real(dp) :: unused_local
   extras_check_model = keep_going
{extra_check}
end function extras_check_model
{extra_routine}
end module run_star_extras
"""


def test_custom_routines_flag_logic_but_not_skeleton_or_declarations(
    tmp_path: pathlib.Path,
) -> None:
    """Skeleton lines, whitespace and declarations are not custom; logic is."""
    root = tmp_path / "mesa"
    (root / "star" / "work" / "src").mkdir(parents=True)
    (root / "star" / "job").mkdir(parents=True)
    (root / "star" / "work" / "src" / "run_star_extras.f90").write_text(
        _TEMPLATE, encoding="utf-8"
    )
    (root / "star" / "job" / "standard_run_star_extras.inc").write_text(
        _STANDARD_INC, encoding="utf-8"
    )
    suite_dir = root / "star" / "test_suite"
    for i in range(4):
        src = suite_dir / f"skeleton_{i}" / "src"
        src.mkdir(parents=True)
        spacing = "s%extras_check_model=>extras_check_model"
        text = _case_source().replace(
            "s%  extras_check_model => extras_check_model", spacing
        )
        (src / "run_star_extras.f90").write_text(text, encoding="utf-8")
    logic = suite_dir / "with_logic" / "src"
    logic.mkdir(parents=True)
    (logic / "run_star_extras.f90").write_text(
        _case_source(
            extra_check="   if (s% star_age > 1d9) "
            "extras_check_model = terminate",
            extra_routine="subroutine my_hook(id)\n"
            "   integer, intent(in) :: id\n"
            "end subroutine my_hook",
        ),
        encoding="utf-8",
    )

    assert routine_diff.custom_routines("star", suite_dir / "skeleton_0") == {
        "run_star_extras.f90": ()
    }
    custom = routine_diff.custom_routines("star", suite_dir / "with_logic")
    assert custom == {"run_star_extras.f90": ("extras_check_model", "my_hook")}

    class _Partial:
        upstream_routines: ClassVar[dict[str, str]] = {
            "extras_check_model": "extras_check_model"
        }

    assert case_extras.uncovered_routines(
        "star", suite_dir / "with_logic", _Partial()
    ) == ("my_hook",)
