# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream's photo-restart check and its status for each harness case.

MESA's test suite runs each case twice (``star/test_suite/each_test_run``,
the same script for ``binary`` and ``astero``). ``check_run`` (lines
208-278) runs ``./rn`` and records ``md5sum`` of the final model named by
the third ``do_one`` argument of ``do1_test_source`` in ``checks.md5``.
``check_restart`` (lines 131-205) then reads the fourth argument, the
restart photo:

* ``skip``: no restart;
* ``auto``: the antepenultimate photo, the third newest file in
  ``photos/`` by modification time (``antepenultimate_photo``, lines
  118-129; for ``binary`` the third newest ``b_*`` file without its
  ``b_`` prefix);
* any other value (for example ``x150``): that photo.

It deletes the final model, runs ``./re <photo>``, which restarts the last
``do_one`` inlist (the ``inlist`` the last stage copied) from the photo,
and runs ``./ck``, which requires ``md5sum -c checks.md5`` to pass
(``star/test_suite/test_suite_helpers``, ``check_one``): the restarted
run's final model must be byte for byte the uninterrupted run's.

FlexMESA's check (:func:`compare_restart`) is that comparison plus one on
the histories: the restarted run's final model file must equal the
uninterrupted run's byte for byte, and its history rows must be, line for
line and byte for byte, the uninterrupted run's rows after the photo's
model number.

FlexMESA writes photos during a run (``photo_interval``,
``save_photo_when_terminate``) and reads them
(``flexmesa_star::photo_io::read_photo_bytes``), but its stage runner has no
restart path: every stage starts from its inlist's model, with
``restart = false`` (``crates/flexmesa-star/src/star_job_init.rs``), so
there is no counterpart of ``./re``. The ``verify_restart`` option of
``star.run_test_suite_case`` is not one either: after the first stage that
ends normally it serializes the in-memory model, reloads it, takes one
``star_evolve_step`` with each copy (no stage loop, extras or termination
checks) and compares the two serialized states
(``verify_photo_restart_parity``); it never reads a photo the run wrote.
Until a restart runner exists, every case upstream restarts is reported
``unsupported`` (:data:`UNSUPPORTED_REASON`), and nothing is run.
"""

from __future__ import annotations

import dataclasses
import pathlib
import shlex

__all__ = [
    "UNSUPPORTED_REASON",
    "RestartCheck",
    "RestartDirective",
    "antepenultimate_photo",
    "check_status",
    "compare_restart",
    "load_restart_directives",
    "parse_do1_test_source",
]

#: Why no case's restart check runs in FlexMESA yet.
UNSUPPORTED_REASON = (
    "FlexMESA has no restart-from-photo stage runner (the counterpart of "
    "upstream's ./re): every stage starts from its inlist's model with "
    "restart = false"
)


@dataclasses.dataclass(frozen=True)
class RestartDirective:
    """One ``do_one`` line of a suite's ``do1_test_source``.

    Attributes:
        case: Case directory name.
        final_model: Model whose checksum the restart must reproduce, or
            ``"skip"``.
        photo: Restart photo: ``"auto"``, ``"skip"``, a photo name, or
            ``""`` when the line gives none (upstream then prints a warning
            and does not restart).
    """

    case: str
    final_model: str
    photo: str

    @property
    def restarts(self) -> bool:
        """Return whether upstream restarts this case from a photo."""
        return self.photo not in ("", "skip")


@dataclasses.dataclass(frozen=True)
class RestartCheck:
    """Result of the photo-restart check of one case.

    Attributes:
        status: ``"unknown"``, ``"not restarted upstream"``,
            ``"unsupported"``, ``"pass"`` or ``"fail"``.
        photo: The photo upstream restarts from (``do1_test_source``).
        reason: Why the check did not pass, or did not run.
    """

    status: str
    photo: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, str]:
        """Return the JSON form written to ``case_result`` rows."""
        out = {"status": self.status, "photo": self.photo}
        if self.reason:
            out["reason"] = self.reason
        return out


def parse_do1_test_source(text: str) -> dict[str, RestartDirective]:
    """Parse the ``do_one`` lines of a ``do1_test_source`` file.

    Args:
        text: File contents. Comment lines and lines other than ``do_one``
            calls are ignored.

    Returns:
        ``{case: directive}``.
    """
    out: dict[str, RestartDirective] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("do_one "):
            continue
        words = shlex.split(stripped)
        args = [*words[1:], "", "", ""]
        out[args[0]] = RestartDirective(
            case=args[0], final_model=args[2], photo=args[3]
        )
    return out


def load_restart_directives(
    mesa_dir: pathlib.Path, suite: str
) -> dict[str, RestartDirective]:
    """Read ``<mesa_dir>/<suite>/test_suite/do1_test_source``.

    Returns:
        ``{case: directive}``.

    Raises:
        FileNotFoundError: The suite has no ``do1_test_source``, so which
            cases upstream restarts is not known.
    """
    path = mesa_dir / suite / "test_suite" / "do1_test_source"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: upstream's restart photos are unknown"
        )
    return parse_do1_test_source(path.read_text(encoding="utf-8"))


def antepenultimate_photo(
    photo_dir: pathlib.Path, *, binary: bool = False
) -> str | None:
    """Return the photo upstream's ``auto`` restarts from.

    Args:
        photo_dir: The case's ``photos/`` directory.
        binary: Pick among ``b_*`` files and drop the prefix, as upstream
            does for the ``binary`` suite.

    Returns:
        The third newest file by modification time (``ls -t * | head -3 |
        tail -1``), the oldest one when there are fewer than three, or
        ``None`` when there is none.
    """
    if not photo_dir.is_dir():
        return None
    files = [
        p
        for p in photo_dir.iterdir()
        if p.is_file() and (not binary or p.name.startswith("b_"))
    ]
    if not files:
        return None
    files.sort(key=lambda p: (-p.stat().st_mtime_ns, p.name))
    name = files[min(2, len(files) - 1)].name
    return name.removeprefix("b_") if binary else name


def compare_restart(
    full_model: pathlib.Path,
    restart_model: pathlib.Path,
    full_history: pathlib.Path,
    restart_history: pathlib.Path,
    photo_model_number: int,
) -> RestartCheck:
    """Compare a restarted run with the uninterrupted run.

    Args:
        full_model: Final model of the uninterrupted run.
        restart_model: Final model of the restarted run.
        full_history: ``history.data`` of the uninterrupted run's last stage.
        restart_history: ``history.data`` the restarted run wrote.
        photo_model_number: Model number of the photo the run restarted from.

    Returns:
        ``pass`` when the two final models are identical bytes and the
        restarted run's data rows are exactly the uninterrupted run's rows
        whose model number exceeds ``photo_model_number``, in order and
        byte for byte; otherwise ``fail`` with the first difference.
    """
    if not restart_model.is_file():
        return RestartCheck("fail", reason="restart wrote no final model")
    if full_model.read_bytes() != restart_model.read_bytes():
        return RestartCheck(
            "fail", reason=f"final model {full_model.name} differs"
        )
    want = _rows_after(full_history, photo_model_number)
    got = _rows_after(restart_history, photo_model_number)
    for idx, (a, b) in enumerate(zip(want, got, strict=False)):
        if a != b:
            return RestartCheck(
                "fail",
                reason=f"history row {idx + 1} after the photo differs",
            )
    if len(want) != len(got):
        return RestartCheck(
            "fail",
            reason=(
                f"restart wrote {len(got)} history rows after the photo, "
                f"the uninterrupted run {len(want)}"
            ),
        )
    return RestartCheck("pass")


def _rows_after(path: pathlib.Path, model_number: int) -> list[bytes]:
    """Return the data rows of a MESA history file after ``model_number``.

    The column names are on line 6 and the data start on line 7 (MESA's
    ``history.data`` layout: three header lines, a blank line, the column
    numbers, the column names); a row is kept when its ``model_number`` column
    exceeds ``model_number``.
    """
    lines = path.read_bytes().splitlines()
    if len(lines) < 6:
        return []
    col = lines[5].split().index(b"model_number")
    return [
        row
        for row in lines[6:]
        if row.split() and int(row.split()[col]) > model_number
    ]


def check_status(directive: RestartDirective | None) -> RestartCheck:
    """Return the restart-check result FlexMESA can give a case today.

    Args:
        directive: The case's ``do1_test_source`` line, or ``None`` when the
            file does not list the case.

    Returns:
        ``unknown`` when the case has no line (upstream's choice is not
        known), ``not restarted upstream`` for a ``skip`` or empty photo,
        else ``unsupported`` with :data:`UNSUPPORTED_REASON`.
    """
    if directive is None:
        return RestartCheck("unknown", reason="case not in do1_test_source")
    if not directive.restarts:
        return RestartCheck("not restarted upstream", photo=directive.photo)
    return RestartCheck(
        "unsupported", photo=directive.photo, reason=UNSUPPORTED_REASON
    )
