# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream extras routines that differ from the template or skeleton.

A MESA test case's `src/run_star_extras.f90` (and, for binaries,
`src/run_binary_extras.f90`) starts from a template and adds case logic. This
module finds the routines that carry such logic, so each attached handler can
be checked to declare every one of them (`DECISIONS #32`).

A routine is *custom* when its normalized body has at least one line that is
neither boilerplate nor in the template's version of the same routine:

- The template is `<suite>/work/src/<file>` with `include` files from
  `<suite>/job` and `star/job` inlined (`standard_run_star_extras.inc`).
- Declaration lines (`use`, `implicit`, `include`, and type declarations
  without an initializer) are ignored.
- A skeleton routine is one the template defines or that at least
  `SKELETON_FRACTION` of the suite's cases define. For a skeleton routine, a
  line counts as boilerplate when at least `SKELETON_FRACTION` of the cases
  that define the routine contain it (the testhub skeleton every test case
  copies: pointer assignments, `star_ptr` calls, `test_suite_startup` and so
  on). Lines of any other routine are never boilerplate, so a helper routine
  shared by a few cases is always custom.

Only `include` files from the case's own `src/` directory are inlined into a
case, as `tests.case_extras.load_fortran_source` does. Standard helpers
included from `star/job` (`test_suite_extras.inc`,
`gyre_in_mesa_extras_finish_step.inc`) are therefore not routines of the case;
a routine that calls one is custom because of the call line.
"""

from __future__ import annotations

import collections
import functools
import pathlib
import re

SKELETON_FRACTION = 0.6

EXTRAS_FILES: dict[str, tuple[str, ...]] = {
    "star": ("run_star_extras.f90",),
    "astero": ("run_star_extras.f90",),
    "binary": ("run_binary_extras.f90", "run_star_extras.f90"),
}

_INCLUDE_RE = re.compile(
    r"""^\s*include\s+['"]([^'"]+)['"]\s*$""", re.IGNORECASE | re.MULTILINE
)
_START_RE = re.compile(
    r"^(?:(?:integer|logical|real\(dp\)|recursive)\s+)*"
    r"(subroutine|function)\s+(\w+)"
)
_END_RE = re.compile(r"^end\s+(subroutine|function)\b")
# Lines that declare rather than act: type declarations, `use`, `implicit`
# and `include 'formats'`. A routine that differs only in these is not custom.
_DECL_RE = re.compile(
    r"^(?:use\b|implicit\b|include\b|"
    r"(?:integer|real|logical|character|complex|double precision|type)\b"
    r".*::[^=]*$)"
)


def _key(line: str) -> str:
    """Comparison key of a normalized line: all whitespace removed."""
    return re.sub(r"\s+", "", line)


def _normalized_lines(text: str) -> list[str]:
    """Return lowercased, comment-free, whitespace-collapsed nonblank lines."""
    out: list[str] = []
    for line in text.splitlines():
        masked = re.sub(
            r"'[^']*'", lambda m: m.group(0).replace("!", "\x00"), line
        )
        code = masked.split("!")[0].replace("\x00", "!")
        norm = " ".join(code.lower().split())
        if norm:
            out.append(norm)
    return out


def _inline(path: pathlib.Path, dirs: tuple[pathlib.Path, ...]) -> str:
    """Read `path` and inline `include` files found in `dirs` (depth 4)."""

    def expand(text: str, depth: int) -> str:
        if depth > 4:
            return text

        def rep(m: re.Match[str]) -> str:
            for d in dirs:
                cand = d / m.group(1)
                if cand.is_file():
                    return expand(
                        cand.read_text(encoding="utf-8", errors="replace"),
                        depth + 1,
                    )
            return m.group(0)

        return _INCLUDE_RE.sub(rep, text)

    return expand(path.read_text(encoding="utf-8", errors="replace"), 0)


def split_routines(text: str) -> dict[str, tuple[str, ...]]:
    """Split Fortran source into top-level routines.

    Args:
        text: Fortran source text.

    Returns:
        Normalized body lines of each top-level subroutine or function, keyed
        by lowercased name. Routines contained in another routine stay part
        of their host.
    """
    routines: dict[str, tuple[str, ...]] = {}
    name: str | None = None
    buf: list[str] = []
    depth = 0
    for ln in _normalized_lines(text):
        start = _START_RE.match(ln)
        if start and not ln.startswith("end"):
            if name is None:
                name, buf, depth = start.group(2), [ln], 1
                continue
            depth += 1
        if name is not None:
            buf.append(ln)
            if _END_RE.match(ln):
                depth -= 1
                if depth == 0:
                    routines[name] = tuple(buf)
                    name = None
    return routines


def _case_routines(
    case_dir: pathlib.Path, fname: str
) -> dict[str, tuple[str, ...]]:
    path = case_dir / "src" / fname
    if not path.is_file():
        return {}
    return split_routines(_inline(path, (case_dir / "src",)))


@functools.cache
def _template(root: str, suite: str, fname: str) -> dict[str, tuple[str, ...]]:
    base = pathlib.Path(root)
    path = base / suite / "work" / "src" / fname
    dirs = (path.parent, base / suite / "job", base / "star" / "job")
    return split_routines(_inline(path, dirs))


@functools.cache
def _boilerplate(
    root: str, suite: str, fname: str
) -> dict[str, frozenset[str]]:
    """Boilerplate line sets of the skeleton routines of one extras file."""
    template = _template(root, suite, fname)
    suite_dir = pathlib.Path(root) / suite / "test_suite"
    n_files = 0
    defined: collections.Counter[str] = collections.Counter()
    line_counts: dict[str, collections.Counter[str]] = {}
    for case_dir in sorted(p for p in suite_dir.iterdir() if p.is_dir()):
        routines = _case_routines(case_dir, fname)
        if not routines:
            continue
        n_files += 1
        for rname, body in routines.items():
            defined[rname] += 1
            line_counts.setdefault(rname, collections.Counter()).update(
                {_key(ln) for ln in body}
            )
    skeleton = set(template) | {
        r for r, k in defined.items() if k >= SKELETON_FRACTION * n_files
    }
    out: dict[str, frozenset[str]] = {}
    for rname in skeleton:
        lines = {_key(ln) for ln in template.get(rname, ())}
        counts = line_counts.get(rname, collections.Counter())
        need = max(3.0, SKELETON_FRACTION * defined[rname])
        lines |= {ln for ln, k in counts.items() if k >= need}
        out[rname] = frozenset(lines)
    return out


def _reference_root(case_path: pathlib.Path, suite: str) -> pathlib.Path:
    """Return the MESA root that holds the templates and the suite's cases.

    A case inside a MESA tree (`<root>/<suite>/test_suite/<case>`) is judged
    against that tree. A relocated case directory is judged against the
    configured MESA test-input bundle, so moving a case never changes its
    custom routines.
    """
    if len(case_path.parents) > 2:
        root = case_path.parents[2]
        if (root / suite / "work" / "src").is_dir() and case_path.parent == (
            root / suite / "test_suite"
        ):
            return root
    from flexmesa.testing.harness_runner import resolve_mesa_test_root

    return pathlib.Path(resolve_mesa_test_root(None))


def custom_routines(
    suite: str, case_dir: pathlib.Path | str
) -> dict[str, tuple[str, ...]]:
    """Return the custom routines of a case's upstream extras files.

    Args:
        suite: Suite identifier (`"star"`, `"binary"`, or `"astero"`).
        case_dir: Case directory. Inside a MESA tree
            (`<root>/<suite>/test_suite/<case>`) the templates and skeleton
            come from that `<root>`; otherwise from the configured MESA
            test-input bundle.

    Returns:
        Sorted custom routine names keyed by extras file name, for every
        extras file the case has.
    """
    case_path = pathlib.Path(case_dir)
    root = str(_reference_root(case_path, suite))
    out: dict[str, tuple[str, ...]] = {}
    for fname in EXTRAS_FILES.get(suite, ()):
        routines = _case_routines(case_path, fname)
        if not routines:
            continue
        boiler = _boilerplate(root, suite, fname)
        names = sorted(
            rname
            for rname, body in routines.items()
            if any(
                _key(ln) not in boiler.get(rname, frozenset())
                and not _DECL_RE.match(ln)
                for ln in body
            )
        )
        out[fname] = tuple(names)
    return out
