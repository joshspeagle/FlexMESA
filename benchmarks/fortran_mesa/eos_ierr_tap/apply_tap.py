# SPDX-License-Identifier: GPL-3.0-or-later
"""Adds the write-only ``ierr`` tap to ``eosdt_eval.f90`` and ``eos_lib.f90``.

Applies the same edits as ``eos_ierr_tap.patch`` by exact string
replacement; each anchor must match exactly once.

Usage::

    python apply_tap.py <overlay>/eos
"""

from __future__ import annotations

import pathlib
import sys

_DECL_ANCHOR = (
    "      logical, parameter :: return_ierr_beyond_table_bounds = .true.\n"
)
_DECL = _DECL_ANCHOR + (
    "\n"
    "      ! EOS_IERR_TAP: write-only diagnostic, see eosdt_ierr_tap_summary\n"
    "      integer(8), save :: ierr_tap_calls = 0, ierr_tap_nonzero = 0\n"
    "      integer, save :: ierr_tap_unit = -1\n"
)
_CALL_ANCHOR = (
    "               res, d_dlnd, d_dlnT, d_dxa, ierr)\n"
    "         end if\n"
    "\n"
    "         if (eos_test_partials) then\n"
)
_TAP = (
    "               res, d_dlnd, d_dlnT, d_dxa, ierr)\n"
    "!$omp critical (eos_ierr_tap)\n"
    "            ierr_tap_calls = ierr_tap_calls + 1\n"
    "            if (ierr /= 0) then\n"
    "               ierr_tap_nonzero = ierr_tap_nonzero + 1\n"
    "               if (ierr_tap_nonzero <= 50) then\n"
    "                  if (ierr_tap_unit < 0) open(newunit=ierr_tap_unit, &\n"
    "                     file='eos_ierr_tap.txt', position='append', "
    "action='write')\n"
    "                  write(ierr_tap_unit,'(a,i0,a,i0)') 'NONZERO call=', &\n"
    "                     ierr_tap_calls, ' ierr=', ierr\n"
    "                  flush(ierr_tap_unit)\n"
    "               end if\n"
    "            end if\n"
    "!$omp end critical (eos_ierr_tap)\n"
    "         end if\n"
    "\n"
    "         if (eos_test_partials) then\n"
)
_END_ANCHOR = "      end module eosDT_eval"
_SUMMARY = (
    "      subroutine eosdt_ierr_tap_summary()\n"
    "         if (ierr_tap_unit < 0) open(newunit=ierr_tap_unit, &\n"
    "            file='eos_ierr_tap.txt', position='append', action='write')\n"
    "         write(ierr_tap_unit,'(a,i0,a,i0)') 'SUMMARY calls=', &\n"
    "            ierr_tap_calls, ' nonzero=', ierr_tap_nonzero\n"
    "         close(ierr_tap_unit)\n"
    "         ierr_tap_unit = -1\n"
    "      end subroutine eosdt_ierr_tap_summary\n\n"
)
_LIB_ANCHOR = (
    "         use helm_alloc,only:free_helm_table\n"
    "         if (associated(eos_ht)) call free_helm_table(eos_ht)\n"
)
_LIB = (
    "         use helm_alloc,only:free_helm_table\n"
    "         use eosDT_eval, only: eosdt_ierr_tap_summary\n"
    "         call eosdt_ierr_tap_summary()\n"
    "         if (associated(eos_ht)) call free_helm_table(eos_ht)\n"
)


def _replace_once(text: str, anchor: str, new: str) -> str:
    """Replace the single occurrence of `anchor` in `text` with `new`."""
    if text.count(anchor) != 1:
        raise ValueError(f"anchor must match once: {anchor!r}")
    return text.replace(anchor, new)


def main(argv: list[str]) -> int:
    """Patch the ``eos`` module tree at ``argv[0]`` in place.

    Args:
        argv: ``[eos_dir]``, the overlay's ``eos`` directory.

    Returns:
        Exit code ``0``.
    """
    eos = pathlib.Path(argv[0])
    p = eos / "private" / "eosdt_eval.f90"
    s = p.read_text()
    s = _replace_once(s, _DECL_ANCHOR, _DECL)
    s = _replace_once(s, _CALL_ANCHOR, _TAP)
    s = _replace_once(s, _END_ANCHOR, _SUMMARY + _END_ANCHOR)
    p.write_text(s)
    q = eos / "public" / "eos_lib.f90"
    q.write_text(_replace_once(q.read_text(), _LIB_ANCHOR, _LIB))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
